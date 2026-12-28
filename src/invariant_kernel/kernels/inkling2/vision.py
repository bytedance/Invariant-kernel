# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Unified 0-ULP SM100 Perception Encoder ViT forward core for Inkling-2-Small.

Shared identically by vLLM rollout and HF/VeOmni training. The Inkling-2-Small
Perception Encoder ViT (``23L, H=1024, 16H, D=64``, ``mlp_ratio=4.0``,
``native_patch_size=20``, ``temporal_patch_size=2``, ``adapter_merge_size=2``,
``posemb_grid_size=32``, ``layer_norm_eps=1e-5``, ``4096 -> 4096 -> 4608``
bias-free projector) is 100% frozen in RL, so this module provides a clean
forward-only ``@torch.no_grad()`` execution path with zero-copy weight adapters
for both HF ``Inkling2VisionModel`` (split ``q/k/v``) and vLLM
``Inkling2VisionEncoder`` (fused ``qkv_proj``).

All four HF-vs-vLLM 0-ULP divergences are eliminated here:

1. **Pixel normalization:** Canonical direct ``bf16((v - 127.5) / 127.5)``,
   which is 0-ULP bit-identical in BF16 to ``bf16(2 * (v / 255) - 1)`` and to
   HF ``Inkling2ImageProcessor`` across all ``v in {-1, 0..255}``, eliminating
   vLLM's CLIP->BF16->un-CLIP round-trip.
2. **Patch token ordering:** Canonical ``2x2`` spatial-merge-block order
   ``(CLS, then (bh, bw, ih, iw))`` before Layer 0 for both stacks so
   bidirectional attention reduces identical KV sequences and the post-Layer-23
   ``2x2`` merge needs only CLS stripping (zero gather permutation).
3. **2D axial interleaved pairwise RoPE:** Single frozen CPU-FP32 ``inv_freq``
   (``1.0 / (10000.0 ** (arange(0, 32, 2, fp32) / 32))`` — unifying the 4
   formerly 1-ULP entries at indices ``5, 6, 10, 14``) and deterministic pairwise
   FP32->BF16 rotation.
4. **Deterministic ViT operators:** Fixed 1024-wide ``LayerNorm(eps=1e-5)``,
   fixed-order ``sm100_core`` BF16 linears (split ``q/k/v`` == fused
   ``qkv_proj`` bit-identically, with exact FP32->BF16 bias add), deterministic
   bidirectional per-image varlen attention (``B=1 == B=N`` packed ``0-ULP``),
   exact ``erf`` GELU via ATen ``F.gelu(..., approximate="none")`` (immune to
   ``TRITON_LIBDEVICE_PATH`` drift between vLLM and VeOmni), and exact LayerScale
   residual add ``bf16(h.f32 + bf16(x.f32 * gamma.f32).f32)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ..common.arch import is_sm100
from ..common.linear.deep_gemm_loader import (
    DEFAULT_DEEP_GEMM_VERSION,
    make_deep_gemm_loader,
)
from ..common.linear.sm100_core import (
    DEFAULT_SPEC,
    INF_M,
    Sm100LinearDispatcher,
    run_sm100_spec_into,
)
from ..common.training_vision import matmul_persistent
from ..common.triton_ptx_math import tl_cvt_bf16_round
from ..common.vit_fa4 import (
    can_use_sm100_vit_fa4,
    compute_vit_rope_inv_freq_cpu_fp32,
    prewarm_sm100_vit_fa4,
    sm100_vit_fa4_varlen_forward,
)


# ---------------------------------------------------------------------------
# Frozen Inkling-2-Small Perception Encoder ViT constants
# ---------------------------------------------------------------------------

INKLING2_VIT_HIDDEN_SIZE: int = 1024
INKLING2_VIT_NUM_LAYERS: int = 23
INKLING2_VIT_NUM_HEADS: int = 16
INKLING2_VIT_HEAD_DIM: int = 64
INKLING2_VIT_MLP_RATIO: float = 4.0
INKLING2_VIT_INTERMEDIATE_SIZE: int = 4096
INKLING2_VIT_PATCH_SIZE: int = 20
INKLING2_VIT_TEMPORAL_PATCH_SIZE: int = 2
INKLING2_VIT_MERGE_SIZE: int = 2
INKLING2_VIT_NUM_CHANNELS: int = 3
INKLING2_VIT_PATCH_DIM: int = (
    INKLING2_VIT_PATCH_SIZE * INKLING2_VIT_PATCH_SIZE * INKLING2_VIT_NUM_CHANNELS
)  # 1200
INKLING2_VIT_POSEMB_GRID_SIZE: int = 32
INKLING2_VIT_LAYER_NORM_EPS: float = 1e-5
INKLING2_VIT_ROPE_THETA: float = 10000.0
INKLING2_VIT_PROJECTION_HIDDEN_DIM: int = 4096
INKLING2_VIT_TEXT_HIDDEN_SIZE: int = 4608
INKLING2_VIT_PROJECTOR_BIAS: bool = False
INKLING2_VIT_SOFTMAX_SCALE: float = INKLING2_VIT_HEAD_DIM**-0.5  # 0.125 exact

_LOG2E: float = 1.4426950408889634
_INV_SQRT2: float = 0.7071067811865475

_VIT_ATTN_BLOCK_M: int = 64
_VIT_ATTN_BLOCK_N: int = 64
_VIT_LN_BLOCK_DIM: int = 1024
_VIT_ELEM_BLOCK_N: int = 256


# ---------------------------------------------------------------------------
# SM100 BF16 dense linear dispatcher (0-ULP UMMA_K=16 chain via sm100_core)
# ---------------------------------------------------------------------------

# All 7 production Inkling-2 ViT linear shapes (N, K) satisfy N % 128 == 0 and
# K % 16 == 0, so DeepGEMM / sm100_core executes the exact same sequential
# UMMA_K=16 BF16->FP32 TMEM chain across all M and across split (1024, 1024)
# vs fused (3072, 1024) QKV layouts.
INKLING2_VIT_SM100_DISPATCH: dict[tuple[int, int], tuple[tuple[int, str], ...]] = {
    (1024, 1200): ((INF_M, DEFAULT_SPEC),),  # patch_embedding
    (1024, 1024): ((INF_M, DEFAULT_SPEC),),  # q/k/v_proj (HF split) & out_proj
    (3072, 1024): ((INF_M, DEFAULT_SPEC),),  # qkv_proj (vLLM fused)
    (4096, 1024): ((INF_M, DEFAULT_SPEC),),  # mlp fc1 / c_fc
    (1024, 4096): ((INF_M, DEFAULT_SPEC),),  # mlp fc2 / c_proj
    (4096, 4096): ((INF_M, DEFAULT_SPEC),),  # projector proj_in / linear_1
    (4608, 4096): ((INF_M, DEFAULT_SPEC),),  # projector proj_out / linear_2
}

_load_deep_gemm = make_deep_gemm_loader(
    required_version=DEFAULT_DEEP_GEMM_VERSION,
    consumer_label="Inkling-2 ViT SM100 linear",
    allow_vllm_vendored=True,
    require_bf16_gemm_nt=True,
    track_sys_modules=True,
)

_VIT_LINEAR_DISPATCHER = Sm100LinearDispatcher(
    model_name="Inkling-2 ViT",
    dispatch_by_nk=INKLING2_VIT_SM100_DISPATCH,
    default_spec=DEFAULT_SPEC,
    default_load_deep_gemm_fn=_load_deep_gemm,
)


# ---------------------------------------------------------------------------
# Weight & metadata containers (zero-copy views over HF or vLLM parameters)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Inkling2VisionLayerWeights:
    """Zero-copy parameter bundle for one Inkling-2 ViT encoder layer.

    Supports either fused vLLM ``qkv_weight``/``qkv_bias`` (``[3*H, H]``) OR
    split HF ``q_weight``/``k_weight``/``v_weight`` (three ``[H, H]`` tensors).
    """

    ln_1_weight: torch.Tensor
    ln_1_bias: torch.Tensor
    ln_2_weight: torch.Tensor
    ln_2_bias: torch.Tensor
    out_weight: torch.Tensor
    out_bias: torch.Tensor | None
    ls_1_gamma: torch.Tensor
    fc1_weight: torch.Tensor
    fc1_bias: torch.Tensor | None
    fc2_weight: torch.Tensor
    fc2_bias: torch.Tensor | None
    ls_2_gamma: torch.Tensor
    qkv_weight: torch.Tensor | None = None
    qkv_bias: torch.Tensor | None = None
    q_weight: torch.Tensor | None = None
    q_bias: torch.Tensor | None = None
    k_weight: torch.Tensor | None = None
    k_bias: torch.Tensor | None = None
    v_weight: torch.Tensor | None = None
    v_bias: torch.Tensor | None = None

    def __post_init__(self) -> None:
        has_fused = self.qkv_weight is not None
        has_split = (
            self.q_weight is not None
            and self.k_weight is not None
            and self.v_weight is not None
        )
        if has_fused == has_split:
            raise ValueError(
                "Inkling2VisionLayerWeights requires either fused qkv_weight "
                "or split (q_weight, k_weight, v_weight), but not both."
            )

    @property
    def has_fused_qkv(self) -> bool:
        return self.qkv_weight is not None

    def iter_tensors(self) -> tuple[torch.Tensor, ...]:
        tensors: list[torch.Tensor] = [
            self.ln_1_weight,
            self.ln_1_bias,
            self.ln_2_weight,
            self.ln_2_bias,
            self.out_weight,
            self.ls_1_gamma,
            self.fc1_weight,
            self.fc2_weight,
            self.ls_2_gamma,
        ]
        for opt in (
            self.out_bias,
            self.fc1_bias,
            self.fc2_bias,
            self.qkv_weight,
            self.qkv_bias,
            self.q_weight,
            self.q_bias,
            self.k_weight,
            self.k_bias,
            self.v_weight,
            self.v_bias,
        ):
            if opt is not None:
                tensors.append(opt)
        return tuple(tensors)


@dataclass(frozen=True)
class Inkling2VisionWeights:
    """Zero-copy parameter bundle for the full Inkling-2 Perception Encoder ViT."""

    patch_embed_weight: torch.Tensor
    position_embedding: torch.Tensor
    class_embedding: torch.Tensor
    cls_position_embedding: torch.Tensor
    ln_pre_weight: torch.Tensor
    ln_pre_bias: torch.Tensor
    layers: tuple[Inkling2VisionLayerWeights, ...]
    proj_in_weight: torch.Tensor
    proj_in_bias: torch.Tensor | None
    proj_out_weight: torch.Tensor
    proj_out_bias: torch.Tensor | None
    hidden_size: int = INKLING2_VIT_HIDDEN_SIZE
    num_heads: int = INKLING2_VIT_NUM_HEADS
    head_dim: int = INKLING2_VIT_HEAD_DIM
    patch_size: int = INKLING2_VIT_PATCH_SIZE
    merge_size: int = INKLING2_VIT_MERGE_SIZE
    posemb_grid_size: int = INKLING2_VIT_POSEMB_GRID_SIZE
    layer_norm_eps: float = INKLING2_VIT_LAYER_NORM_EPS
    rope_theta: float = INKLING2_VIT_ROPE_THETA

    def __post_init__(self) -> None:
        if self.hidden_size != self.num_heads * self.head_dim:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must equal "
                f"num_heads * head_dim ({self.num_heads} * {self.head_dim})."
            )
        if self.head_dim % 4 != 0:
            raise ValueError(
                f"2D axial RoPE requires head_dim % 4 == 0, got head_dim={self.head_dim}."
            )

    def backbone_any_requires_grad(self) -> bool:
        """Return True if any frozen ViT backbone tensor (excluding projector) requires grad."""
        base = (
            self.patch_embed_weight,
            self.position_embedding,
            self.class_embedding,
            self.cls_position_embedding,
            self.ln_pre_weight,
            self.ln_pre_bias,
        )
        if any(t.requires_grad for t in base):
            return True
        return any(
            t.requires_grad
            for layer in self.layers
            for t in layer.iter_tensors()
        )

    def projector_any_requires_grad(self) -> bool:
        """Return True if any 2-layer projector (``merger``) tensor requires grad."""
        if self.proj_in_weight.requires_grad or self.proj_out_weight.requires_grad:
            return True
        if self.proj_in_bias is not None and self.proj_in_bias.requires_grad:
            return True
        if self.proj_out_bias is not None and self.proj_out_bias.requires_grad:
            return True
        return False

    def any_requires_grad(self) -> bool:
        return self.backbone_any_requires_grad() or self.projector_any_requires_grad()


@dataclass(frozen=True)
class Inkling2VisionMetadata:
    """Precomputed packed-image metadata in canonical 2x2 spatial-merge order.

    Every tensor lives on the target execution device so ``inkling2_vision_encode``
    performs zero host synchronizations and is CUDA-Graph safe.
    """

    # int32 [T, 4]: (y, x, H_p, W_p) in native patches; CLS rows have y = x = -1.
    token_meta: torch.Tensor
    # int32 [T]: row index into patch_embeds [total_patches, H]; -1 on CLS rows.
    token_patch_rows: torch.Tensor
    # int64 [total_patches]: token indices of non-CLS patches in 2x2 merge order.
    patch_index: torch.Tensor
    # int32 [num_images + 1]: cumulative per-image sequence lengths (incl. CLS).
    cu_seqlens: torch.Tensor
    # int32 [T, 2]: 1-indexed (pos_h, pos_w) RoPE coords; CLS rows are (0, 0).
    pos_hw: torch.Tensor
    # float32 [T, head_dim // 2]: precomputed axial RoPE cos/sin per channel pair.
    rope_cos: torch.Tensor
    rope_sin: torch.Tensor
    max_seqlen: int
    num_images: int
    num_tokens: int
    num_patches: int
    num_image_tokens: int


# ---------------------------------------------------------------------------
# Canonical frozen RoPE inv_freq & 2x2-merge metadata helpers (Traps 2 & 3)
# ---------------------------------------------------------------------------


def compute_inkling2_vit_rope_inv_freq(
    *,
    head_dim: int = INKLING2_VIT_HEAD_DIM,
    rope_theta: float = INKLING2_VIT_ROPE_THETA,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Compute the single frozen FP32 2D axial RoPE ``inv_freq`` vector.

    Delegates to :func:`compute_vit_rope_inv_freq_cpu_fp32` on CPU in FP32 before moving
    to ``device``, matching HF ``Inkling2VisionRotaryEmbedding.compute_axial_rope_parameters``
    bit-for-bit (eliminating the 1-ULP FP64->FP32 discrepancy on indices ``5, 6, 10, 14``
    in stock vLLM and preventing CPU-vs-CUDA ``powf`` drift).
    """
    if head_dim <= 0 or head_dim % 4 != 0:
        raise ValueError(f"head_dim must be positive and divisible by 4, got {head_dim}")
    return compute_vit_rope_inv_freq_cpu_fp32(
        rope_dim=head_dim // 2,
        rope_theta=rope_theta,
        device=device,
    )


def _normalize_grid_thw_rows(
    grid_thw: torch.Tensor | Sequence[Sequence[int]],
) -> list[tuple[int, int, int]]:
    """Validate and convert ``grid_thw`` ``[num_images, 3]`` into host tuples."""
    if isinstance(grid_thw, torch.Tensor):
        if grid_thw.ndim != 2 or grid_thw.shape[1] != 3:
            raise ValueError(
                f"image_grid_thw must have shape [num_images, 3], got {tuple(grid_thw.shape)}"
            )
        raw_rows = grid_thw.detach().cpu().tolist()  # host-sync-ok: tiny [num_images, 3] grid metadata
    else:
        raw_rows = [list(r) for r in grid_thw]
    rows: list[tuple[int, int, int]] = []
    for row_cpu in raw_rows:
        if len(row_cpu) != 3:
            raise ValueError(f"Each grid_thw entry must have 3 ints, got {row_cpu!r}")
        t, h_tok, w_tok = int(row_cpu[0]), int(row_cpu[1]), int(row_cpu[2])
        if t != 1:
            raise ValueError(
                f"Inkling-2 ViT expects still-image temporal dim t=1, got t={t}"
            )
        if h_tok <= 0 or w_tok <= 0:
            raise ValueError(
                f"Inkling-2 ViT requires positive (h_tok, w_tok), got {(h_tok, w_tok)}"
            )
        rows.append((t, h_tok, w_tok))
    return rows


def merge_order_to_raster_indices(
    grid_thw: torch.Tensor | Sequence[Sequence[int]],
    *,
    merge_size: int = INKLING2_VIT_MERGE_SIZE,
    include_cls: bool = True,
) -> torch.Tensor:
    """Return permutation ``perm`` mapping canonical ``2x2``-merge tokens to raster order.

    For tokens ``x_merge`` laid out in canonical ``(CLS, (bh, bw, ih, iw))`` order
    (or patch-only ``(bh, bw, ih, iw)`` if ``include_cls=False``),
    ``x_merge[perm]`` is laid out in vLLM's row-major raster order
    ``(CLS, (y, x))``.
    """
    rows = _normalize_grid_thw_rows(grid_thw)
    m = int(merge_size)
    parts: list[np.ndarray] = []
    offset = 0
    for _, h_tok, w_tok in rows:
        height, width = h_tok * m, w_tok * m
        n_patches = height * width
        y, x = np.divmod(np.arange(n_patches, dtype=np.int64), width)
        # Merge index of patch (y, x): ((y//m)*w_tok + (x//m))*(m*m) + (y%m)*m + (x%m).
        merge_idx = (
            (y // m) * (w_tok * m * m)
            + (x // m) * (m * m)
            + (y % m) * m
            + (x % m)
        )
        if include_cls:
            img_perm = np.empty(n_patches + 1, dtype=np.int64)
            img_perm[0] = offset
            img_perm[1:] = offset + 1 + merge_idx
            parts.append(img_perm)
            offset += n_patches + 1
        else:
            parts.append(offset + merge_idx)
            offset += n_patches
    if not parts:
        return torch.empty((0,), dtype=torch.int64)
    return torch.from_numpy(np.concatenate(parts))


def raster_order_to_merge_indices(
    grid_thw: torch.Tensor | Sequence[Sequence[int]],
    *,
    merge_size: int = INKLING2_VIT_MERGE_SIZE,
    include_cls: bool = True,
) -> torch.Tensor:
    """Return inverse permutation mapping raster-order tokens to canonical ``2x2``-merge order.

    For tokens ``x_raster`` laid out in vLLM's ``(CLS, (y, x))`` order,
    ``x_raster[perm]`` is laid out in canonical ``(CLS, (bh, bw, ih, iw))`` order.
    """
    rows = _normalize_grid_thw_rows(grid_thw)
    m = int(merge_size)
    parts: list[np.ndarray] = []
    offset = 0
    for _, h_tok, w_tok in rows:
        height, width = h_tok * m, w_tok * m
        n_patches = height * width
        bh = np.arange(h_tok, dtype=np.int64)[:, None, None, None]
        bw = np.arange(w_tok, dtype=np.int64)[None, :, None, None]
        ih = np.arange(m, dtype=np.int64)[None, None, :, None]
        iw = np.arange(m, dtype=np.int64)[None, None, None, :]
        y = np.broadcast_to(bh * m + ih, (h_tok, w_tok, m, m)).reshape(-1)
        x = np.broadcast_to(bw * m + iw, (h_tok, w_tok, m, m)).reshape(-1)
        raster_idx = y * width + x
        if include_cls:
            img_perm = np.empty(n_patches + 1, dtype=np.int64)
            img_perm[0] = offset
            img_perm[1:] = offset + 1 + raster_idx
            parts.append(img_perm)
            offset += n_patches + 1
        else:
            parts.append(offset + raster_idx)
            offset += n_patches
    if not parts:
        return torch.empty((0,), dtype=torch.int64)
    return torch.from_numpy(np.concatenate(parts))


def compute_inkling2_vit_rope_cos_sin_from_pos_hw(
    pos_hw: torch.Tensor,
    inv_freq: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure device-side 2D axial RoPE ``(cos, sin)`` from ``pos_hw [T, 2]`` (zero host sync).

    Pairs ``0 .. head_dim//4 - 1`` rotate by width ``pos_hw[:, 1]`` (``x + 1``,
    CLS ``0``); pairs ``head_dim//4 .. head_dim//2 - 1`` rotate by height
    ``pos_hw[:, 0]`` (``y + 1``, CLS ``0``).
    """
    if pos_hw.ndim != 2 or pos_hw.shape[1] != 2:
        raise ValueError(f"pos_hw must have shape [T, 2], got {tuple(pos_hw.shape)}")
    inv_f = inv_freq.to(device=pos_hw.device, dtype=torch.float32)
    pos_f = pos_hw.to(dtype=torch.float32)
    angles_w = pos_f[:, 1:2] * inv_f[None, :]
    angles_h = pos_f[:, 0:1] * inv_f[None, :]
    angles = torch.cat((angles_w, angles_h), dim=-1)
    return torch.cos(angles), torch.sin(angles)


def compute_inkling2_vit_rope_cos_sin(
    grid_thw: torch.Tensor | Sequence[Sequence[int]],
    device: torch.device | str | None = None,
    *,
    head_dim: int = INKLING2_VIT_HEAD_DIM,
    merge_size: int = INKLING2_VIT_MERGE_SIZE,
    rope_theta: float = INKLING2_VIT_ROPE_THETA,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute canonical 2D axial interleaved pairwise RoPE ``(cos, sin)`` on ``device``.

    Returns ``(cos, sin)`` each of shape ``[total_tokens, head_dim // 2]`` in
    FP32, ordered in canonical ``2x2`` spatial-merge-block token order
    ``(CLS, then (bh, bw, ih, iw))`` per image.

    - Pairs ``0..15`` (dims ``0..31`` for ``D=64``) encode width ``x + 1`` (CLS: ``0``).
    - Pairs ``16..31`` (dims ``32..63`` for ``D=64``) encode height ``y + 1`` (CLS: ``0``).
    """
    target_device = (
        torch.device("cpu")
        if device is None
        else torch.device(device)
    )
    rows = _normalize_grid_thw_rows(grid_thw)
    m = int(merge_size)
    pos_parts: list[np.ndarray] = []
    for _, h_tok, w_tok in rows:
        height, width = h_tok * m, w_tok * m
        n_patches = height * width
        bh = np.arange(h_tok, dtype=np.int32)[:, None, None, None]
        bw = np.arange(w_tok, dtype=np.int32)[None, :, None, None]
        ih = np.arange(m, dtype=np.int32)[None, None, :, None]
        iw = np.arange(m, dtype=np.int32)[None, None, None, :]
        y = np.broadcast_to(bh * m + ih, (h_tok, w_tok, m, m)).reshape(-1)
        x = np.broadcast_to(bw * m + iw, (h_tok, w_tok, m, m)).reshape(-1)
        pos_img = np.zeros((n_patches + 1, 2), dtype=np.int32)
        pos_img[1:, 0] = y + 1
        pos_img[1:, 1] = x + 1
        pos_parts.append(pos_img)

    if not pos_parts:
        empty = torch.empty((0, head_dim // 2), dtype=torch.float32, device=target_device)
        return empty, empty.clone()

    pos_hw = torch.from_numpy(np.concatenate(pos_parts, axis=0)).to(
        device=target_device, non_blocking=target_device.type == "cuda"
    )
    inv_freq = compute_inkling2_vit_rope_inv_freq(
        head_dim=head_dim, rope_theta=rope_theta, device=target_device
    )
    return compute_inkling2_vit_rope_cos_sin_from_pos_hw(pos_hw, inv_freq)


def build_inkling2_vit_metadata(
    grid_thw: torch.Tensor | Sequence[Sequence[int]],
    device: torch.device | str,
    *,
    merge_size: int = INKLING2_VIT_MERGE_SIZE,
    head_dim: int = INKLING2_VIT_HEAD_DIM,
    rope_theta: float = INKLING2_VIT_ROPE_THETA,
) -> Inkling2VisionMetadata:
    """Build packed-image metadata in canonical ``2x2`` spatial-merge token order."""
    target_device = torch.device(device)
    rows = _normalize_grid_thw_rows(grid_thw)
    m = int(merge_size)
    num_images = len(rows)

    if num_images == 0:
        empty_meta = torch.empty((0, 4), dtype=torch.int32, device=target_device)
        empty_i32 = torch.empty((0,), dtype=torch.int32, device=target_device)
        empty_i64 = torch.empty((0,), dtype=torch.int64, device=target_device)
        cu = torch.zeros((1,), dtype=torch.int32, device=target_device)
        empty_pos = torch.empty((0, 2), dtype=torch.int32, device=target_device)
        empty_cs = torch.empty((0, head_dim // 2), dtype=torch.float32, device=target_device)
        return Inkling2VisionMetadata(
            token_meta=empty_meta,
            token_patch_rows=empty_i32,
            patch_index=empty_i64,
            cu_seqlens=cu,
            pos_hw=empty_pos,
            rope_cos=empty_cs,
            rope_sin=empty_cs.clone(),
            max_seqlen=0,
            num_images=0,
            num_tokens=0,
            num_patches=0,
            num_image_tokens=0,
        )

    meta_parts: list[np.ndarray] = []
    patch_row_parts: list[np.ndarray] = []
    patch_idx_parts: list[np.ndarray] = []
    pos_hw_parts: list[np.ndarray] = []
    lengths: list[int] = []
    num_tokens = 0
    num_patches = 0
    num_image_tokens = 0

    for _, h_tok, w_tok in rows:
        height, width = h_tok * m, w_tok * m
        n_patches = height * width
        seq_len = n_patches + 1
        bh = np.arange(h_tok, dtype=np.int32)[:, None, None, None]
        bw = np.arange(w_tok, dtype=np.int32)[None, :, None, None]
        ih = np.arange(m, dtype=np.int32)[None, None, :, None]
        iw = np.arange(m, dtype=np.int32)[None, None, None, :]
        y = np.broadcast_to(bh * m + ih, (h_tok, w_tok, m, m)).reshape(-1)
        x = np.broadcast_to(bw * m + iw, (h_tok, w_tok, m, m)).reshape(-1)

        img_meta = np.empty((seq_len, 4), dtype=np.int32)
        img_meta[0, 0] = -1
        img_meta[0, 1] = -1
        img_meta[1:, 0] = y
        img_meta[1:, 1] = x
        img_meta[:, 2] = height
        img_meta[:, 3] = width
        meta_parts.append(img_meta)

        img_patch_rows = np.empty(seq_len, dtype=np.int32)
        img_patch_rows[0] = -1
        img_patch_rows[1:] = num_patches + np.arange(n_patches, dtype=np.int32)
        patch_row_parts.append(img_patch_rows)

        patch_idx_parts.append(
            num_tokens + 1 + np.arange(n_patches, dtype=np.int64)
        )

        img_pos_hw = np.zeros((seq_len, 2), dtype=np.int32)
        img_pos_hw[1:, 0] = y + 1
        img_pos_hw[1:, 1] = x + 1
        pos_hw_parts.append(img_pos_hw)

        lengths.append(seq_len)
        num_tokens += seq_len
        num_patches += n_patches
        num_image_tokens += h_tok * w_tok

    cu_np = np.cumsum([0, *lengths], dtype=np.int64)
    if int(cu_np[-1]) >= 2**31:
        raise ValueError(f"Packed ViT token count overflows int32 cu_seqlens: {int(cu_np[-1])}")

    meta_np = np.concatenate(meta_parts, axis=0)
    patch_rows_np = np.concatenate(patch_row_parts, axis=0)
    patch_idx_np = np.concatenate(patch_idx_parts, axis=0)
    pos_hw_np = np.concatenate(pos_hw_parts, axis=0)
    cu_i32_np = cu_np.astype(np.int32)

    non_blocking = target_device.type == "cuda"
    # Pack int32 metadata into one H2D transfer on CUDA.
    packed_i32_parts = [
        meta_np.ravel(),
        patch_rows_np,
        pos_hw_np.ravel(),
        cu_i32_np,
    ]
    packed_i32_sizes = [p.size for p in packed_i32_parts]
    packed_i32_t = torch.from_numpy(np.concatenate(packed_i32_parts))
    if non_blocking:
        packed_i32_t = packed_i32_t.pin_memory().to(target_device, non_blocking=True)
    else:
        packed_i32_t = packed_i32_t.to(target_device)
    meta_t, patch_rows_t, pos_hw_t, cu_t = packed_i32_t.split(packed_i32_sizes)
    meta_t = meta_t.view(num_tokens, 4)
    pos_hw_t = pos_hw_t.view(num_tokens, 2)

    patch_idx_t = torch.from_numpy(patch_idx_np)
    if non_blocking:
        patch_idx_t = patch_idx_t.pin_memory().to(target_device, non_blocking=True)
    else:
        patch_idx_t = patch_idx_t.to(target_device)

    inv_freq = compute_inkling2_vit_rope_inv_freq(
        head_dim=head_dim, rope_theta=rope_theta, device=target_device
    )
    rope_cos, rope_sin = compute_inkling2_vit_rope_cos_sin_from_pos_hw(pos_hw_t, inv_freq)

    return Inkling2VisionMetadata(
        token_meta=meta_t,
        token_patch_rows=patch_rows_t,
        patch_index=patch_idx_t,
        cu_seqlens=cu_t,
        pos_hw=pos_hw_t,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        max_seqlen=max(lengths),
        num_images=num_images,
        num_tokens=num_tokens,
        num_patches=num_patches,
        num_image_tokens=num_image_tokens,
    )


# ---------------------------------------------------------------------------
# Deterministic Triton device kernels (SM100 & general CUDA, 0-ULP batch-invar)
# ---------------------------------------------------------------------------


@triton.jit
def _vit_layernorm_f32_row(
    x_f32,
    w_ptr,
    b_ptr,
    cols,
    mask,
    DIM: tl.constexpr,
    eps,
):
    """Fixed 1024-wide FP32 LayerNorm on a resident row (``x_f32`` zero outside mask)."""
    mean = tl.div_rn(tl.sum(x_f32, axis=0), float(DIM))
    diff = tl.where(mask, x_f32 - mean, 0.0)
    var = tl.div_rn(tl.sum(diff * diff, axis=0), float(DIM))
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    return (diff * rstd) * w + b


@triton.jit
def _normalize_pixels_kernel(
    in_ptr,
    out_ptr,
    n_elems,
    BLOCK: tl.constexpr,
):
    """Canonical direct ``bf16((v - 127.5) / 127.5)`` == ``bf16(2 * (v / 255) - 1)``."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n_elems
    val = tl.load(in_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    normed = tl.div_rn(val - 127.5, 127.5)
    tl.store(out_ptr + offs, normed.to(tl.bfloat16), mask=mask)


@triton.jit
def _extract_patches_merge_order_kernel(
    pixels_ptr,
    out_ptr,
    PATCH_SIZE: tl.constexpr,
    MERGE_SIZE: tl.constexpr,
    CHANNELS: tl.constexpr,
    PATCH_DIM: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    NORMALIZE_RAW: tl.constexpr,
):
    """Extract ``[N_tok, side, side, C]`` into ``[N_tok * m^2, p*p*C]`` BF16 merge order.

    Each program handles one native patch ``patch_idx = tok * m^2 + ih * m + iw``.
    """
    patch_idx = tl.program_id(0).to(tl.int64)
    m2: tl.constexpr = MERGE_SIZE * MERGE_SIZE
    side: tl.constexpr = MERGE_SIZE * PATCH_SIZE
    tok = patch_idx // m2
    rem = patch_idx - tok * m2
    ih = rem // MERGE_SIZE
    iw = rem - ih * MERGE_SIZE

    feat = tl.arange(0, BLOCK_DIM).to(tl.int64)
    mask = feat < PATCH_DIM
    row_stride_px: tl.constexpr = PATCH_SIZE * CHANNELS
    py = feat // row_stride_px
    px_c = feat - py * row_stride_px
    px = px_c // CHANNELS
    c = px_c - px * CHANNELS

    src_y = ih * PATCH_SIZE + py
    src_x = iw * PATCH_SIZE + px
    src_offset = ((tok * side + src_y) * side + src_x) * CHANNELS + c
    val = tl.load(pixels_ptr + src_offset, mask=mask, other=0.0).to(tl.float32)
    if NORMALIZE_RAW:
        val = tl.div_rn(val - 127.5, 127.5)
    tl.store(out_ptr + patch_idx * PATCH_DIM + feat, val.to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["eps"])
def _embed_and_ln_pre_kernel(
    patch_embeds_ptr,
    patch_rows_ptr,
    pos_grid_ptr,
    token_meta_ptr,
    class_emb_ptr,
    cls_pos_emb_ptr,
    ln_pre_w_ptr,
    ln_pre_b_ptr,
    ln_next_w_ptr,
    ln_next_b_ptr,
    hidden_ptr,
    normed_ptr,
    eps,
    POSEMB_GRID: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    HAS_NEXT_LN: tl.constexpr,
):
    """Fused 2D bilinear pos-embed + CLS prepend + ``ln_pre`` (+ Layer 0 ``ln_1``).

    Preserves every intermediate BF16 rounding boundary via ``tl_cvt_bf16_round``
    and uses exact left-to-right 4-tap bilinear summation matching HF
    ``get_vision_interpolation_indices_and_weights`` bit-for-bit.
    """
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_DIM).to(tl.int64)
    mask = cols < DIM
    meta_base = token_meta_ptr + row * 4
    y = tl.load(meta_base)
    if y < 0:
        cls_e = tl.load(class_emb_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        cls_p = tl.load(cls_pos_emb_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        hidden = tl.where(mask, tl_cvt_bf16_round(cls_e + cls_p), 0.0)
    else:
        x = tl.load(meta_base + 1).to(tl.float32)
        height = tl.load(meta_base + 2).to(tl.float32)
        width = tl.load(meta_base + 3).to(tl.float32)
        y_coord = tl.div_rn((y.to(tl.float32) + 0.5) * float(POSEMB_GRID), height) - 0.5
        y_coord = tl.maximum(0.0, tl.minimum(y_coord, float(POSEMB_GRID - 1)))
        x_coord = tl.div_rn((x + 0.5) * float(POSEMB_GRID), width) - 0.5
        x_coord = tl.maximum(0.0, tl.minimum(x_coord, float(POSEMB_GRID - 1)))

        y0 = tl.floor(y_coord).to(tl.int64)
        x0 = tl.floor(x_coord).to(tl.int64)
        y1 = tl.minimum(y0 + 1, POSEMB_GRID - 1)
        x1 = tl.minimum(x0 + 1, POSEMB_GRID - 1)
        wy1 = y_coord - y0.to(tl.float32)
        wy0 = 1.0 - wy1
        wx1 = x_coord - x0.to(tl.float32)
        wx0 = 1.0 - wx1

        v00 = tl.load(pos_grid_ptr + (y0 * POSEMB_GRID + x0) * DIM + cols, mask=mask, other=0.0).to(tl.float32)
        v01 = tl.load(pos_grid_ptr + (y0 * POSEMB_GRID + x1) * DIM + cols, mask=mask, other=0.0).to(tl.float32)
        v10 = tl.load(pos_grid_ptr + (y1 * POSEMB_GRID + x0) * DIM + cols, mask=mask, other=0.0).to(tl.float32)
        v11 = tl.load(pos_grid_ptr + (y1 * POSEMB_GRID + x1) * DIM + cols, mask=mask, other=0.0).to(tl.float32)

        t00 = v00 * (wy0 * wx0)
        t01 = v01 * (wy0 * wx1)
        t10 = v10 * (wy1 * wx0)
        t11 = v11 * (wy1 * wx1)
        pos_f32 = ((t00 + t01) + t10) + t11
        pos_bf16 = tl_cvt_bf16_round(pos_f32)

        patch_row = tl.load(patch_rows_ptr + row).to(tl.int64)
        pe = tl.load(patch_embeds_ptr + patch_row * DIM + cols, mask=mask, other=0.0).to(tl.float32)
        hidden = tl.where(mask, tl_cvt_bf16_round(pe + pos_bf16), 0.0)

    hidden = _vit_layernorm_f32_row(hidden, ln_pre_w_ptr, ln_pre_b_ptr, cols, mask, DIM, eps)
    hidden = tl.where(mask, tl_cvt_bf16_round(hidden), 0.0)
    tl.store(hidden_ptr + row * DIM + cols, hidden.to(tl.bfloat16), mask=mask)
    if HAS_NEXT_LN:
        normed = _vit_layernorm_f32_row(hidden, ln_next_w_ptr, ln_next_b_ptr, cols, mask, DIM, eps)
        tl.store(normed_ptr + row * DIM + cols, normed.to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["eps"])
def _vit_layernorm_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    y_ptr,
    stride_x,
    stride_y,
    eps,
    DIM: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    """Batch-size-invariant fixed-width FP32-stats LayerNorm (1024-wide slices)."""
    row = tl.program_id(0).to(tl.int64)
    if DIM <= BLOCK_DIM:
        cols = tl.arange(0, BLOCK_DIM).to(tl.int64)
        mask = cols < DIM
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        y = _vit_layernorm_f32_row(x, w_ptr, b_ptr, cols, mask, DIM, eps)
        tl.store(y_ptr + row * stride_y + cols, y.to(tl.bfloat16), mask=mask)
    else:
        sum_x = 0.0
        for c0 in range(0, DIM, BLOCK_DIM):
            cols = c0 + tl.arange(0, BLOCK_DIM).to(tl.int64)
            mask = cols < DIM
            x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            sum_x += tl.sum(x, axis=0)
        mean = tl.div_rn(sum_x, float(DIM))
        sum_sq = 0.0
        for c0 in range(0, DIM, BLOCK_DIM):
            cols = c0 + tl.arange(0, BLOCK_DIM).to(tl.int64)
            mask = cols < DIM
            x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            diff = tl.where(mask, x - mean, 0.0)
            sum_sq += tl.sum(diff * diff, axis=0)
        rstd = tl.math.rsqrt(tl.div_rn(sum_sq, float(DIM)) + eps)
        for c0 in range(0, DIM, BLOCK_DIM):
            cols = c0 + tl.arange(0, BLOCK_DIM).to(tl.int64)
            mask = cols < DIM
            x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = ((x - mean) * rstd) * w + b
            tl.store(y_ptr + row * stride_y + cols, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _vit_bias_add_kernel(
    x_ptr,
    bias_ptr,
    out_ptr,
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
    mask = (row < M) & (cols < N)
    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(bias_ptr + cols, mask=cols < N, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * stride_om + cols, (x + b).to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["eps"])
def _vit_bias_scaled_residual_ln_kernel(
    hidden_ptr,
    update_ptr,
    bias_ptr,
    gamma_ptr,
    ln_w_ptr,
    ln_b_ptr,
    normed_ptr,
    eps,
    DIM: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_NORM: tl.constexpr,
):
    """Fused ``hidden = bf16(h + bf16(bf16(u + bias) * gamma))`` + optional ``LayerNorm``.

    Every intermediate BF16 boundary matches the standalone operators 0-ULP.
    """
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_DIM).to(tl.int64)
    mask = cols < DIM
    u = tl.load(update_ptr + row * DIM + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        ub = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl_cvt_bf16_round(u + ub)
    gamma = tl.load(gamma_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    scaled = tl_cvt_bf16_round(u * gamma)
    h = tl.load(hidden_ptr + row * DIM + cols, mask=mask, other=0.0).to(tl.float32)
    h = tl.where(mask, tl_cvt_bf16_round(h + scaled), 0.0)
    tl.store(hidden_ptr + row * DIM + cols, h.to(tl.bfloat16), mask=mask)
    if HAS_NORM:
        normed = _vit_layernorm_f32_row(h, ln_w_ptr, ln_b_ptr, cols, mask, DIM, eps)
        tl.store(normed_ptr + row * DIM + cols, normed.to(tl.bfloat16), mask=mask)


@triton.jit
def _vit_qkv_bias_rope_kernel(
    q_in_ptr,
    k_in_ptr,
    v_in_ptr,
    bq_ptr,
    bk_ptr,
    bv_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    stride_qin_t,
    stride_kin_t,
    stride_vin_t,
    stride_cos_t,
    stride_sin_t,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    BLOCK_PAIRS: tl.constexpr,
    HAS_BQ: tl.constexpr,
    HAS_BK: tl.constexpr,
    HAS_BV: tl.constexpr,
):
    """Fused Q/K/V bias add + 2D axial pairwise FP32->BF16 RoPE + contiguous pack.

    Supports both fused ``qkv_proj`` (``stride_*_t = 3 * H``) and split
    ``q/k/v_proj`` (``stride_*_t = H``) with 0-ULP bit-identical outputs.
    """
    token = tl.program_id(0).to(tl.int64)
    head = (
        tl.program_id(1).to(tl.int64) * BLOCK_HEADS
        + tl.arange(0, BLOCK_HEADS)[:, None].to(tl.int64)
    )
    pair = tl.arange(0, BLOCK_PAIRS)[None, :].to(tl.int64)
    half_dim: tl.constexpr = HEAD_DIM // 2
    pair_mask = pair < half_dim
    mask = (head < NUM_HEADS) & pair_mask

    col_even = head * HEAD_DIM + 2 * pair
    col_odd = col_even + 1
    out_row_stride: tl.constexpr = NUM_HEADS * HEAD_DIM
    out_even = token * out_row_stride + col_even
    out_odd = token * out_row_stride + col_odd

    cos = tl.load(cos_ptr + token * stride_cos_t + pair, mask=pair_mask, other=1.0).to(tl.float32)
    sin = tl.load(sin_ptr + token * stride_sin_t + pair, mask=pair_mask, other=0.0).to(tl.float32)

    # Q
    q_in_base = q_in_ptr + token * stride_qin_t
    q_even = tl.load(q_in_base + col_even, mask=mask, other=0.0).to(tl.float32)
    q_odd = tl.load(q_in_base + col_odd, mask=mask, other=0.0).to(tl.float32)
    if HAS_BQ:
        bq_e = tl.load(bq_ptr + col_even, mask=mask, other=0.0).to(tl.float32)
        bq_o = tl.load(bq_ptr + col_odd, mask=mask, other=0.0).to(tl.float32)
        q_even = tl_cvt_bf16_round(q_even + bq_e)
        q_odd = tl_cvt_bf16_round(q_odd + bq_o)
    q_rot_e = q_even * cos - q_odd * sin
    q_rot_o = q_odd * cos + q_even * sin
    tl.store(q_out_ptr + out_even, q_rot_e.to(tl.bfloat16), mask=mask)
    tl.store(q_out_ptr + out_odd, q_rot_o.to(tl.bfloat16), mask=mask)

    # K
    k_in_base = k_in_ptr + token * stride_kin_t
    k_even = tl.load(k_in_base + col_even, mask=mask, other=0.0).to(tl.float32)
    k_odd = tl.load(k_in_base + col_odd, mask=mask, other=0.0).to(tl.float32)
    if HAS_BK:
        bk_e = tl.load(bk_ptr + col_even, mask=mask, other=0.0).to(tl.float32)
        bk_o = tl.load(bk_ptr + col_odd, mask=mask, other=0.0).to(tl.float32)
        k_even = tl_cvt_bf16_round(k_even + bk_e)
        k_odd = tl_cvt_bf16_round(k_odd + bk_o)
    k_rot_e = k_even * cos - k_odd * sin
    k_rot_o = k_odd * cos + k_even * sin
    tl.store(k_out_ptr + out_even, k_rot_e.to(tl.bfloat16), mask=mask)
    tl.store(k_out_ptr + out_odd, k_rot_o.to(tl.bfloat16), mask=mask)

    # V (bias add + contiguous pack; no RoPE)
    v_in_base = v_in_ptr + token * stride_vin_t
    v_even = tl.load(v_in_base + col_even, mask=mask, other=0.0).to(tl.float32)
    v_odd = tl.load(v_in_base + col_odd, mask=mask, other=0.0).to(tl.float32)
    if HAS_BV:
        bv_e = tl.load(bv_ptr + col_even, mask=mask, other=0.0).to(tl.float32)
        bv_o = tl.load(bv_ptr + col_odd, mask=mask, other=0.0).to(tl.float32)
        v_even = tl_cvt_bf16_round(v_even + bv_e)
        v_odd = tl_cvt_bf16_round(v_odd + bv_o)
    tl.store(v_out_ptr + out_even, v_even.to(tl.bfloat16), mask=mask)
    tl.store(v_out_ptr + out_odd, v_odd.to(tl.bfloat16), mask=mask)


@triton.jit
def _vit_rope_qk_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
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
    BLOCK_PAIRS: tl.constexpr,
):
    """Standalone deterministic 2D axial pairwise FP32->BF16 RoPE on ``[T, H, D]`` Q & K."""
    token = tl.program_id(0).to(tl.int64)
    head = (
        tl.program_id(1).to(tl.int64) * BLOCK_HEADS
        + tl.arange(0, BLOCK_HEADS)[:, None].to(tl.int64)
    )
    pair = tl.arange(0, BLOCK_PAIRS)[None, :].to(tl.int64)
    pair_mask = pair < (HEAD_DIM // 2)
    mask = (head < NUM_HEADS) & pair_mask

    cos = tl.load(cos_ptr + token * stride_cos_t + pair, mask=pair_mask, other=1.0).to(tl.float32)
    sin = tl.load(sin_ptr + token * stride_sin_t + pair, mask=pair_mask, other=0.0).to(tl.float32)

    q_base = q_ptr + token * stride_qt + head * stride_qh + 2 * pair
    q_even = tl.load(q_base, mask=mask, other=0.0).to(tl.float32)
    q_odd = tl.load(q_base + 1, mask=mask, other=0.0).to(tl.float32)
    q_rot_e = q_even * cos - q_odd * sin
    q_rot_o = q_odd * cos + q_even * sin
    qo_base = q_out_ptr + token * stride_qot + head * stride_qoh + 2 * pair
    tl.store(qo_base, q_rot_e.to(tl.bfloat16), mask=mask)
    tl.store(qo_base + 1, q_rot_o.to(tl.bfloat16), mask=mask)

    k_base = k_ptr + token * stride_kt + head * stride_kh + 2 * pair
    k_even = tl.load(k_base, mask=mask, other=0.0).to(tl.float32)
    k_odd = tl.load(k_base + 1, mask=mask, other=0.0).to(tl.float32)
    k_rot_e = k_even * cos - k_odd * sin
    k_rot_o = k_odd * cos + k_even * sin
    ko_base = k_out_ptr + token * stride_kot + head * stride_koh + 2 * pair
    tl.store(ko_base, k_rot_e.to(tl.bfloat16), mask=mask)
    tl.store(ko_base + 1, k_rot_o.to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["qk_scale_log2"])
def _vit_attn_varlen_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    cu_seqlens_ptr,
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
    """Deterministic bidirectional per-image varlen attention (``causal=False``).

    Grid is ``(cdiv(max_seqlen, BLOCK_M), num_heads, num_images)``. Each CTA
    indexes strictly from its own image's origin ``seq_start`` and traverses KV
    tiles ``0, BLOCK_N, 2*BLOCK_N, ...`` in fixed ascending order with compile-time
    constant ``BLOCK_M=64, BLOCK_N=64, num_warps=4`` and zero Split-KV, guaranteeing
    0-ULP invariance between ``B=1`` single-image and ``B=N`` multi-image packed
    batches across all arbitrary ``4k + 1`` lengths.
    """
    q_tile = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    img_idx = tl.program_id(2).to(tl.int64)

    seq_start = tl.load(cu_seqlens_ptr + img_idx).to(tl.int64)
    seq_end = tl.load(cu_seqlens_ptr + img_idx + 1).to(tl.int64)
    seq_len = seq_end - seq_start

    q_start = q_tile * BLOCK_M
    if q_start >= seq_len:
        return

    offs_m = q_start + tl.arange(0, BLOCK_M).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
    m_valid = offs_m < seq_len
    d_valid = offs_d < HEAD_DIM
    q_mask = m_valid[:, None] & d_valid[None, :]

    q_ptrs = (
        q_ptr
        + (seq_start + offs_m)[:, None] * stride_qt
        + head * stride_qh
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptrs, mask=q_mask, other=0.0)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    offs_n_base = tl.arange(0, BLOCK_N).to(tl.int64)
    for kv_start in range(0, seq_len, BLOCK_N):
        offs_n = kv_start + offs_n_base
        n_valid = offs_n < seq_len
        kv_mask = n_valid[:, None] & d_valid[None, :]

        k_ptrs = (
            k_ptr
            + (seq_start + offs_n)[:, None] * stride_kt
            + head * stride_kh
            + offs_d[None, :] * stride_kd
        )
        k = tl.load(k_ptrs, mask=kv_mask, other=0.0)

        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
        qk = tl.where(n_valid[None, :], qk * qk_scale_log2, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        l_ij = tl.sum(p, axis=1)
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]

        v_ptrs = (
            v_ptr
            + (seq_start + offs_n)[:, None] * stride_vt
            + head * stride_vh
            + offs_d[None, :] * stride_vd
        )
        v = tl.load(v_ptrs, mask=kv_mask, other=0.0)
        acc = tl.dot(p.to(tl.bfloat16), v, acc, out_dtype=tl.float32)
        m_i = m_ij

    out = tl.div_rn(acc, l_i[:, None]).to(tl.bfloat16)
    out_ptrs = (
        out_ptr
        + (seq_start + offs_m)[:, None] * stride_ot
        + head * stride_oh
        + offs_d[None, :] * stride_od
    )
    tl.store(out_ptrs, out, mask=q_mask)


# ---------------------------------------------------------------------------
# Composable deterministic operator wrappers (CUDA + exact CPU reference)
# ---------------------------------------------------------------------------


def normalize_inkling2_pixels(pixels: torch.Tensor) -> torch.Tensor:
    """Canonical direct ``bf16((v - 127.5) / 127.5)`` == ``bf16(2 * (v / 255) - 1)``.

    Bit-identical in BF16 to HF ``Inkling2ImageProcessor`` across all raw
    ``v in {-1, 0..255}`` values, eliminating vLLM's CLIP->BF16->un-CLIP drift.
    """
    if pixels.numel() == 0:
        return pixels.to(torch.bfloat16).contiguous()
    if pixels.is_cuda:
        src = pixels.contiguous()
        out = torch.empty_like(src, dtype=torch.bfloat16)
        n_elems = src.numel()
        with torch.cuda.device(src.device):
            _normalize_pixels_kernel[(triton.cdiv(n_elems, 1024),)](
                src,
                out,
                n_elems,
                BLOCK=1024,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return out
    return ((pixels.to(torch.float32) - 127.5) / 127.5).to(torch.bfloat16)


def extract_inkling2_patches(
    pixel_values: torch.Tensor,
    *,
    patch_size: int = INKLING2_VIT_PATCH_SIZE,
    merge_size: int = INKLING2_VIT_MERGE_SIZE,
    pixels_are_raw: bool = False,
) -> torch.Tensor:
    """Rearrange ``[N_tok, side, side, 3]`` pixels to ``[N_tok * m^2, p*p*3]`` BF16 merge order.

    When ``pixels_are_raw=True`` (vLLM raw ``[-1, 0..255]`` input), fuses
    canonical direct ``bf16((v - 127.5) / 127.5)`` normalization into patch
    extraction with 0-ULP parity against HF ``Inkling2ImageProcessor``.
    """
    side = patch_size * merge_size
    if pixel_values.ndim != 4 or tuple(pixel_values.shape[1:]) != (side, side, 3):
        raise ValueError(
            f"pixel_values must have shape [N_tok, {side}, {side}, 3], "
            f"got {tuple(pixel_values.shape)}"
        )
    num_image_tokens = int(pixel_values.shape[0])
    num_patches = num_image_tokens * merge_size * merge_size
    patch_dim = patch_size * patch_size * 3
    if num_patches == 0:
        return torch.empty(
            (0, patch_dim), device=pixel_values.device, dtype=torch.bfloat16
        )

    if pixel_values.is_cuda:
        src = pixel_values.contiguous()
        out = torch.empty((num_patches, patch_dim), device=src.device, dtype=torch.bfloat16)
        with torch.cuda.device(src.device):
            _extract_patches_merge_order_kernel[(num_patches,)](
                src,
                out,
                PATCH_SIZE=patch_size,
                MERGE_SIZE=merge_size,
                CHANNELS=3,
                PATCH_DIM=patch_dim,
                BLOCK_DIM=triton.next_power_of_2(patch_dim),
                NORMALIZE_RAW=pixels_are_raw,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return out

    if pixels_are_raw:
        pv = normalize_inkling2_pixels(pixel_values)
    else:
        pv = pixel_values.to(torch.bfloat16)
    return (
        pv.reshape(num_image_tokens, merge_size, patch_size, merge_size, patch_size, 3)
        .transpose(2, 3)
        .reshape(num_patches, patch_dim)
        .contiguous()
    )


def inkling2_vit_add_bias_inplace(
    tensor: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """In-place exact FP32->BF16 bias add ``bf16(x.f32 + bias.f32)``."""
    if tensor.ndim != 2 or bias.ndim != 1 or tensor.shape[1] != bias.shape[0]:
        raise ValueError(
            f"Incompatible shapes for bias add: tensor={tuple(tensor.shape)}, "
            f"bias={tuple(bias.shape)}"
        )
    m, n = int(tensor.shape[0]), int(tensor.shape[1])
    if m == 0 or n == 0:
        return tensor
    if tensor.is_cuda:
        b = bias.to(device=tensor.device, dtype=torch.bfloat16).contiguous()
        with torch.cuda.device(tensor.device):
            _vit_bias_add_kernel[(m, triton.cdiv(n, _VIT_ELEM_BLOCK_N))](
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
    updated = (tensor.to(torch.float32) + bias.to(torch.float32)).to(torch.bfloat16)
    tensor.copy_(updated)
    return tensor


def inkling2_vit_linear(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    spec_override: str | None = None,
) -> torch.Tensor:
    """Fixed-order SM100 BF16 linear via ``sm100_core`` + exact FP32->BF16 bias add.

    Guarantees 0-ULP parity across arbitrary batch sizes ``M`` and across split
    ``q/k/v`` ``(1024, 1024)`` vs fused ``qkv_proj`` ``(3072, 1024)`` layouts.
    """
    orig_shape = hidden_states.shape
    k = int(hidden_states.shape[-1])
    n, w_k = int(weight.shape[0]), int(weight.shape[1])
    if k != w_k:
        raise ValueError(f"Linear K mismatch: input K={k}, weight K={w_k}")
    x_2d = hidden_states.reshape(-1, k)
    m = int(x_2d.shape[0])
    if m == 0:
        return torch.empty(
            (*orig_shape[:-1], n),
            device=hidden_states.device,
            dtype=torch.bfloat16,
        )

    if x_2d.is_cuda:
        x_bf16 = x_2d.to(torch.bfloat16).contiguous()
        w_bf16 = weight.to(device=x_bf16.device, dtype=torch.bfloat16).contiguous()
        if is_sm100(x_bf16.device) and (n % 8 == 0) and (k % 16 == 0):
            out = torch.empty((m, n), device=x_bf16.device, dtype=torch.bfloat16)
            if (n, k) in INKLING2_VIT_SM100_DISPATCH:
                _VIT_LINEAR_DISPATCHER.run_validated_into(
                    x_bf16, w_bf16, out, spec_override=spec_override
                )
            else:
                run_sm100_spec_into(
                    x_bf16,
                    w_bf16,
                    out,
                    spec=DEFAULT_SPEC if spec_override is None else spec_override,
                    load_deep_gemm_fn=_load_deep_gemm,
                )
        else:
            out = matmul_persistent(x_bf16, w_bf16.t())
        if bias is not None:
            inkling2_vit_add_bias_inplace(out, bias)
        return out.reshape(*orig_shape[:-1], n)

    # Exact CPU deterministic BF16->FP32->BF16 reference.
    x_f32 = x_2d.to(torch.bfloat16).to(torch.float32)
    w_f32 = weight.to(torch.bfloat16).to(torch.float32)
    out = F.linear(x_f32, w_f32).to(torch.bfloat16)
    if bias is not None:
        b_f32 = bias.to(torch.bfloat16).to(torch.float32)
        out = (out.to(torch.float32) + b_f32).to(torch.bfloat16)
    return out.reshape(*orig_shape[:-1], n)


class _Inkling2VitLinearAutogradFn(torch.autograd.Function):
    """Autograd wrapper over 0-ULP ``inkling2_vit_linear`` for trainable ``merger`` SFT."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        k = orig_shape[-1]
        x_2d = hidden_states.reshape(-1, k)
        out = inkling2_vit_linear(hidden_states, weight, bias=bias)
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
            elif x_2d.is_cuda:
                x_bf16 = x_2d.to(torch.bfloat16).contiguous()
                g_bf16 = g_2d.to(device=x_bf16.device, dtype=torch.bfloat16).contiguous()
                if need_x:
                    w_bf16 = weight.to(device=x_bf16.device, dtype=torch.bfloat16).contiguous()
                    dx_2d = torch.mm(g_bf16, w_bf16)
                    if dx_2d.dtype is not ctx.x_dtype:
                        dx_2d = dx_2d.to(ctx.x_dtype)
                    dx = dx_2d.reshape(ctx.x_shape)
                if need_w:
                    dw_2d = torch.mm(g_bf16.t(), x_bf16)
                    if dw_2d.dtype is not ctx.w_dtype:
                        dw_2d = dw_2d.to(ctx.w_dtype)
                    dw = dw_2d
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
            else:
                db = g_2d.to(torch.float32).sum(dim=0).to(ctx.b_dtype)

        return dx, dw, db


def inkling2_vit_linear_autograd(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """0-ULP BF16 ViT linear with autograd backward when inputs/weights require grad."""
    if torch.is_grad_enabled() and (
        hidden_states.requires_grad
        or weight.requires_grad
        or (bias is not None and bias.requires_grad)
    ):
        return _Inkling2VitLinearAutogradFn.apply(hidden_states, weight, bias)
    return inkling2_vit_linear(hidden_states, weight, bias=bias)


def inkling2_vit_projector_forward(
    pooled: torch.Tensor,
    proj_in_weight: torch.Tensor,
    proj_in_bias: torch.Tensor | None,
    proj_out_weight: torch.Tensor,
    proj_out_bias: torch.Tensor | None,
) -> torch.Tensor:
    """Run the 2-layer Inkling-2 vision projector (``linear_1 -> exact GELU -> linear_2``).

    Preserves 0-ULP forward parity with the frozen ``inkling2_vision_encode`` path while
    enabling exact autograd gradients on ``linear_1`` and ``linear_2`` when trainable.
    """
    device_type = pooled.device.type
    with torch.autocast(device_type=device_type, enabled=False):
        proj_h = inkling2_vit_linear_autograd(pooled, proj_in_weight, bias=None)
        proj_h = inkling2_vit_bias_gelu_exact(proj_h, proj_in_bias)
        return inkling2_vit_linear_autograd(proj_h, proj_out_weight, bias=proj_out_bias)


def inkling2_vit_layernorm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = INKLING2_VIT_LAYER_NORM_EPS,
) -> torch.Tensor:
    """Deterministic 1024-wide ``LayerNorm`` (FP32 stats, BF16 output, 0-ULP batch-invariant)."""
    orig_shape = hidden_states.shape
    dim = int(hidden_states.shape[-1])
    if tuple(weight.shape) != (dim,) or tuple(bias.shape) != (dim,):
        raise ValueError(
            f"LayerNorm weight/bias must have shape ({dim},), got "
            f"weight={tuple(weight.shape)}, bias={tuple(bias.shape)}"
        )
    x_2d = hidden_states.reshape(-1, dim)
    m = int(x_2d.shape[0])
    if m == 0:
        return torch.empty(orig_shape, device=hidden_states.device, dtype=torch.bfloat16)

    if x_2d.is_cuda:
        x_bf16 = x_2d.to(torch.bfloat16).contiguous()
        w_bf16 = weight.to(device=x_bf16.device, dtype=torch.bfloat16).contiguous()
        b_bf16 = bias.to(device=x_bf16.device, dtype=torch.bfloat16).contiguous()
        out = torch.empty_like(x_bf16)
        with torch.cuda.device(x_bf16.device):
            _vit_layernorm_kernel[(m,)](
                x_bf16,
                w_bf16,
                b_bf16,
                out,
                x_bf16.stride(0),
                out.stride(0),
                float(eps),
                DIM=dim,
                BLOCK_DIM=_VIT_LN_BLOCK_DIM,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return out.reshape(orig_shape)

    x_f32 = x_2d.to(torch.bfloat16).to(torch.float32)
    w_f32 = weight.to(torch.bfloat16).to(torch.float32)
    b_f32 = bias.to(torch.bfloat16).to(torch.float32)
    mean = x_f32.sum(dim=-1, keepdim=True) / float(dim)
    diff = x_f32 - mean
    var = (diff * diff).sum(dim=-1, keepdim=True) / float(dim)
    rstd = torch.rsqrt(var + float(eps))
    out = ((diff * rstd) * w_f32 + b_f32).to(torch.bfloat16)
    return out.reshape(orig_shape)


def inkling2_vit_gelu_exact(hidden_states: torch.Tensor) -> torch.Tensor:
    """Exact ``erf`` GELU (``approximate="none"``) via ATen ``F.gelu``."""
    return inkling2_vit_bias_gelu_exact(hidden_states, bias=None)


def inkling2_vit_bias_gelu_exact(
    hidden_states: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Optional exact FP32->BF16 bias add + exact ``erf`` GELU (``approximate="none"``).

    Uses ATen ``F.gelu(..., approximate="none")`` in FP32 rather than Triton's
    ``libdevice.erf`` so rollout (where vLLM sets ``TRITON_LIBDEVICE_PATH`` to
    CUDA toolkit's ``libdevice.10.bc``) and training (which uses Triton's
    bundled ``libdevice.10.bc``) execute the exact same ``erff`` binary at 0-ULP.
    """
    orig_shape = hidden_states.shape
    n = int(hidden_states.shape[-1])
    x_2d = hidden_states.reshape(-1, n)
    m = int(x_2d.shape[0])
    if m == 0:
        return torch.empty(orig_shape, device=hidden_states.device, dtype=torch.bfloat16)
    if bias is not None and tuple(bias.shape) != (n,):
        raise ValueError(f"Bias shape {tuple(bias.shape)} does not match N={n}")

    val = x_2d.to(torch.bfloat16).to(torch.float32)
    if bias is not None:
        b_f32 = bias.to(device=val.device, dtype=torch.bfloat16).to(torch.float32)
        val = (val + b_f32).to(torch.bfloat16).to(torch.float32)
    out = F.gelu(val, approximate="none").to(torch.bfloat16)
    return out.reshape(orig_shape)


def inkling2_vit_layerscale_residual_add(
    hidden: torch.Tensor,
    update: torch.Tensor,
    gamma: torch.Tensor,
) -> torch.Tensor:
    """Exact LayerScale residual add ``bf16(h.f32 + bf16(x.f32 * gamma.f32).f32)``."""
    if hidden.shape != update.shape:
        raise ValueError(
            f"hidden {tuple(hidden.shape)} and update {tuple(update.shape)} shapes differ"
        )
    dim = int(hidden.shape[-1])
    if tuple(gamma.shape) != (dim,):
        raise ValueError(f"gamma shape {tuple(gamma.shape)} does not match dim={dim}")
    orig_shape = hidden.shape
    h_2d = hidden.reshape(-1, dim)
    u_2d = update.reshape(-1, dim)
    m = int(h_2d.shape[0])
    if m == 0:
        return torch.empty(orig_shape, device=hidden.device, dtype=torch.bfloat16)

    if h_2d.is_cuda:
        out = h_2d.to(torch.bfloat16).contiguous().clone()
        u_bf16 = u_2d.to(device=out.device, dtype=torch.bfloat16).contiguous()
        g_bf16 = gamma.to(device=out.device, dtype=torch.bfloat16).contiguous()
        if dim <= _VIT_LN_BLOCK_DIM:
            with torch.cuda.device(out.device):
                _vit_bias_scaled_residual_ln_kernel[(m,)](
                    out,
                    u_bf16,
                    out,
                    g_bf16,
                    out,
                    out,
                    out,
                    0.0,
                    DIM=dim,
                    BLOCK_DIM=_VIT_LN_BLOCK_DIM,
                    HAS_BIAS=False,
                    HAS_NORM=False,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            return out.reshape(orig_shape)
        scaled = (u_bf16.to(torch.float32) * g_bf16.to(torch.float32)).to(torch.bfloat16)
        return (out.to(torch.float32) + scaled.to(torch.float32)).to(torch.bfloat16).reshape(orig_shape)

    h_f32 = h_2d.to(torch.bfloat16).to(torch.float32)
    u_f32 = u_2d.to(torch.bfloat16).to(torch.float32)
    g_f32 = gamma.to(torch.bfloat16).to(torch.float32)
    scaled = (u_f32 * g_f32).to(torch.bfloat16).to(torch.float32)
    return (h_f32 + scaled).to(torch.bfloat16).reshape(orig_shape)


def apply_inkling2_vit_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply deterministic 2D axial interleaved pairwise FP32->BF16 RoPE to Q & K.

    Args:
        q, k: ``[T, num_heads, head_dim]`` BF16 tensors.
        cos, sin: ``[T, head_dim // 2]`` FP32 tensors from
            :func:`compute_inkling2_vit_rope_cos_sin`.
    """
    if q.ndim != 3 or q.shape != k.shape:
        raise ValueError(
            f"q and k must be matching [T, H, D] tensors, got {tuple(q.shape)} and {tuple(k.shape)}"
        )
    t, num_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    if head_dim % 4 != 0:
        raise ValueError(f"head_dim must be divisible by 4, got {head_dim}")
    expected_cs = (t, head_dim // 2)
    if tuple(cos.shape) != expected_cs or tuple(sin.shape) != expected_cs:
        raise ValueError(
            f"cos/sin must have shape {expected_cs}, got {tuple(cos.shape)} and {tuple(sin.shape)}"
        )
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
        grid = (t, triton.cdiv(num_heads, block_heads))
        with torch.cuda.device(q_bf16.device):
            _vit_rope_qk_kernel[grid](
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
                BLOCK_PAIRS=triton.next_power_of_2(head_dim // 2),
                num_warps=4,
                enable_fp_fusion=False,
            )
        return q_out, k_out

    def _rot_cpu(x: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.bfloat16).to(torch.float32).reshape(t, num_heads, head_dim // 2, 2)
        xe, xo = xf[..., 0], xf[..., 1]
        c = cos.to(torch.float32)[:, None, :]
        s = sin.to(torch.float32)[:, None, :]
        re = xe * c - xo * s
        ro = xo * c + xe * s
        return torch.stack((re, ro), dim=-1).reshape(t, num_heads, head_dim).to(torch.bfloat16)

    return _rot_cpu(q), _rot_cpu(k)


def _apply_qkv_bias_and_rope_pack(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    q_bias: torch.Tensor | None,
    k_bias: torch.Tensor | None,
    v_bias: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Q/K/V bias add + 2D RoPE + contiguous ``[T, H, D]`` pack."""
    t = int(q_raw.shape[0])
    if q_raw.is_cuda:
        device = q_raw.device
        q_out = torch.empty((t, num_heads, head_dim), device=device, dtype=torch.bfloat16)
        k_out = torch.empty((t, num_heads, head_dim), device=device, dtype=torch.bfloat16)
        v_out = torch.empty((t, num_heads, head_dim), device=device, dtype=torch.bfloat16)
        if t == 0:
            return q_out, k_out, v_out
        bq = None if q_bias is None else q_bias.to(device=device, dtype=torch.bfloat16).contiguous()
        bk = None if k_bias is None else k_bias.to(device=device, dtype=torch.bfloat16).contiguous()
        bv = None if v_bias is None else v_bias.to(device=device, dtype=torch.bfloat16).contiguous()
        cos_f32 = cos.to(device=device, dtype=torch.float32).contiguous()
        sin_f32 = sin.to(device=device, dtype=torch.float32).contiguous()
        block_heads = min(4, triton.next_power_of_2(num_heads))
        grid = (t, triton.cdiv(num_heads, block_heads))
        with torch.cuda.device(device):
            _vit_qkv_bias_rope_kernel[grid](
                q_raw,
                k_raw,
                v_raw,
                q_out if bq is None else bq,
                k_out if bk is None else bk,
                v_out if bv is None else bv,
                cos_f32,
                sin_f32,
                q_out,
                k_out,
                v_out,
                q_raw.stride(0),
                k_raw.stride(0),
                v_raw.stride(0),
                cos_f32.stride(0),
                sin_f32.stride(0),
                NUM_HEADS=num_heads,
                HEAD_DIM=head_dim,
                BLOCK_HEADS=block_heads,
                BLOCK_PAIRS=triton.next_power_of_2(head_dim // 2),
                HAS_BQ=bq is not None,
                HAS_BK=bk is not None,
                HAS_BV=bv is not None,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return q_out, k_out, v_out

    q_b = (
        q_raw.to(torch.bfloat16)
        if q_bias is None
        else (q_raw.to(torch.float32) + q_bias.to(torch.bfloat16).to(torch.float32)).to(torch.bfloat16)
    )
    k_b = (
        k_raw.to(torch.bfloat16)
        if k_bias is None
        else (k_raw.to(torch.float32) + k_bias.to(torch.bfloat16).to(torch.float32)).to(torch.bfloat16)
    )
    v_b = (
        v_raw.to(torch.bfloat16)
        if v_bias is None
        else (v_raw.to(torch.float32) + v_bias.to(torch.bfloat16).to(torch.float32)).to(torch.bfloat16)
    )
    q_rot, k_rot = apply_inkling2_vit_rope(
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


def prewarm_inkling2_vit_sm100_fa4(
    device: torch.device | str,
    *,
    num_heads: int = INKLING2_VIT_NUM_HEADS,
    head_dim: int = INKLING2_VIT_HEAD_DIM,
) -> tuple[int, ...]:
    """Pre-compile both SM100 CuTe FA4 ViT varlen regimes (``B <= 256`` and ``B > 256``)."""
    return prewarm_sm100_vit_fa4(
        device,
        num_heads=num_heads,
        head_dim=head_dim,
        can_use_fn=_can_use_sm100_vit_fa4,
        attn_fn=inkling2_vit_attention_varlen,
    )


def inkling2_vit_attention_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    max_seqlen: int | None = None,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Deterministic bidirectional per-image varlen attention (``causal=False``).

    Args:
        q, k, v: ``[T, num_heads, head_dim]`` BF16 tensors.
        cu_seqlens: ``[num_images + 1]`` int32 cumulative sequence offsets.
        max_seqlen: Optional upper bound on per-image sequence length (when
            omitted, uses ``T`` with zero host sync).
        softmax_scale: Defaults to ``head_dim ** -0.5`` (``0.125`` for ``D=64``).

    Returns:
        ``[T, num_heads, head_dim]`` BF16 tensor. Guaranteed ``0-ULP`` identical
        between ``B=1`` single-image and ``B=N`` multi-image packed batches.
    """
    if q.ndim != 3 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError(
            f"q, k, v must be matching [T, H, D] tensors, got "
            f"{tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    if cu_seqlens.ndim != 1 or int(cu_seqlens.shape[0]) < 1:
        raise ValueError(
            f"cu_seqlens must be 1D [num_images + 1], got {tuple(cu_seqlens.shape)}"
        )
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
        q_len_bound = t if max_seqlen is None else int(max_seqlen)
        if q_len_bound <= 0:
            return out
        if _can_use_sm100_vit_fa4(q_bf16, k_bf16, v_bf16, head_dim=head_dim):
            return sm100_vit_fa4_varlen_forward(
                q_bf16,
                k_bf16,
                v_bf16,
                cu_i32,
                max_seqlen=q_len_bound,
                softmax_scale=scale,
                out=out,
            )
        block_d = max(16, triton.next_power_of_2(head_dim))
        grid = (triton.cdiv(q_len_bound, _VIT_ATTN_BLOCK_M), num_heads, num_images)
        with torch.cuda.device(q_bf16.device):
            _vit_attn_varlen_kernel[grid](
                q_bf16,
                k_bf16,
                v_bf16,
                out,
                cu_i32,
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
                num_stages=3,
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
        qb = q[s:e].to(torch.bfloat16).to(torch.float32).transpose(0, 1)  # [H, L, D]
        kb = k[s:e].to(torch.bfloat16).to(torch.float32).transpose(0, 1)  # [H, L, D]
        vb = v[s:e].to(torch.bfloat16).to(torch.float32).transpose(0, 1)  # [H, L, D]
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
            p_bf16 = p.to(torch.bfloat16).to(torch.float32)
            acc = acc + torch.matmul(p_bf16, vt)
            m_i = m_ij
        out[s:e] = (acc / l_i.unsqueeze(-1)).to(torch.bfloat16).transpose(0, 1)
    return out


# ---------------------------------------------------------------------------
# Internal fused stage helpers (embed+ln_pre & bias+layerscale+residual+ln)
# ---------------------------------------------------------------------------


def _embed_tokens_and_ln_pre(
    patch_embeds: torch.Tensor,
    metadata: Inkling2VisionMetadata,
    weights: Inkling2VisionWeights,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Bilinear 2D pos-embed + CLS prepend + ``ln_pre`` (+ Layer 0 ``ln_1``)."""
    num_tokens = metadata.num_tokens
    dim = weights.hidden_size
    grid = weights.posemb_grid_size
    has_next_ln = len(weights.layers) > 0
    pos_grid = weights.position_embedding.to(
        device=patch_embeds.device, dtype=torch.bfloat16
    ).reshape(grid, grid, dim).contiguous()

    if patch_embeds.is_cuda and dim <= _VIT_LN_BLOCK_DIM:
        device = patch_embeds.device
        hidden = torch.empty((num_tokens, dim), device=device, dtype=torch.bfloat16)
        normed = (
            torch.empty((num_tokens, dim), device=device, dtype=torch.bfloat16)
            if has_next_ln
            else None
        )
        cls_e = weights.class_embedding.to(device=device, dtype=torch.bfloat16).contiguous()
        cls_p = weights.cls_position_embedding.to(device=device, dtype=torch.bfloat16).contiguous()
        pre_w = weights.ln_pre_weight.to(device=device, dtype=torch.bfloat16).contiguous()
        pre_b = weights.ln_pre_bias.to(device=device, dtype=torch.bfloat16).contiguous()
        next_w = (
            weights.layers[0].ln_1_weight.to(device=device, dtype=torch.bfloat16).contiguous()
            if has_next_ln
            else pre_w
        )
        next_b = (
            weights.layers[0].ln_1_bias.to(device=device, dtype=torch.bfloat16).contiguous()
            if has_next_ln
            else pre_b
        )
        with torch.cuda.device(device):
            _embed_and_ln_pre_kernel[(num_tokens,)](
                patch_embeds.contiguous(),
                metadata.token_patch_rows,
                pos_grid,
                metadata.token_meta,
                cls_e,
                cls_p,
                pre_w,
                pre_b,
                next_w,
                next_b,
                hidden,
                hidden if normed is None else normed,
                float(weights.layer_norm_eps),
                POSEMB_GRID=grid,
                DIM=dim,
                BLOCK_DIM=_VIT_LN_BLOCK_DIM,
                HAS_NEXT_LN=has_next_ln,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return hidden, normed

    # Exact CPU / >1024-width reference path (identical left-to-right 4-tap bilinear).
    meta = metadata.token_meta
    y = meta[:, 0]
    x = meta[:, 1]
    is_cls = y < 0
    hidden = torch.empty((num_tokens, dim), device=patch_embeds.device, dtype=torch.bfloat16)

    cls_emb = (
        weights.class_embedding.to(device=patch_embeds.device, dtype=torch.bfloat16).to(torch.float32)
        + weights.cls_position_embedding.to(device=patch_embeds.device, dtype=torch.bfloat16).to(torch.float32)
    ).to(torch.bfloat16)
    hidden[is_cls] = cls_emb

    patch_mask = ~is_cls
    if patch_mask.any():
        yp = y[patch_mask].to(torch.float32)
        xp = x[patch_mask].to(torch.float32)
        hp = meta[patch_mask, 2].to(torch.float32)
        wp = meta[patch_mask, 3].to(torch.float32)

        yc = ((yp + 0.5) * float(grid) / hp - 0.5).clamp(0.0, float(grid - 1))
        xc = ((xp + 0.5) * float(grid) / wp - 0.5).clamp(0.0, float(grid - 1))
        y0 = torch.floor(yc).to(torch.int64)
        x0 = torch.floor(xc).to(torch.int64)
        y1 = (y0 + 1).clamp(max=grid - 1)
        x1 = (x0 + 1).clamp(max=grid - 1)
        wy1 = (yc - y0.to(torch.float32))[:, None]
        wy0 = 1.0 - wy1
        wx1 = (xc - x0.to(torch.float32))[:, None]
        wx0 = 1.0 - wx1

        v00 = pos_grid[y0, x0].to(torch.float32)
        v01 = pos_grid[y0, x1].to(torch.float32)
        v10 = pos_grid[y1, x0].to(torch.float32)
        v11 = pos_grid[y1, x1].to(torch.float32)
        pos_f32 = (((v00 * (wy0 * wx0)) + (v01 * (wy0 * wx1))) + (v10 * (wy1 * wx0))) + (
            v11 * (wy1 * wx1)
        )
        pos_bf16 = pos_f32.to(torch.bfloat16).to(torch.float32)
        patch_rows = metadata.token_patch_rows[patch_mask].to(torch.int64)
        pe_f32 = patch_embeds.index_select(0, patch_rows).to(torch.bfloat16).to(torch.float32)
        hidden[patch_mask] = (pe_f32 + pos_bf16).to(torch.bfloat16)

    hidden = inkling2_vit_layernorm(
        hidden, weights.ln_pre_weight, weights.ln_pre_bias, eps=weights.layer_norm_eps
    )
    normed = (
        inkling2_vit_layernorm(
            hidden,
            weights.layers[0].ln_1_weight,
            weights.layers[0].ln_1_bias,
            eps=weights.layer_norm_eps,
        )
        if has_next_ln
        else None
    )
    return hidden, normed


def _bias_scaled_residual_and_next_ln_(
    hidden: torch.Tensor,
    update: torch.Tensor,
    update_bias: torch.Tensor | None,
    gamma: torch.Tensor,
    next_ln_weight: torch.Tensor | None,
    next_ln_bias: torch.Tensor | None,
    eps: float,
) -> torch.Tensor | None:
    """In-place ``hidden = bf16(hidden + bf16(bf16(update + bias) * gamma))`` + optional ``LayerNorm``."""
    m, dim = int(hidden.shape[0]), int(hidden.shape[1])
    has_norm = next_ln_weight is not None and next_ln_bias is not None
    if hidden.is_cuda and dim <= _VIT_LN_BLOCK_DIM:
        device = hidden.device
        u_bf16 = update.to(device=device, dtype=torch.bfloat16).contiguous()
        ub_bf16 = (
            None
            if update_bias is None
            else update_bias.to(device=device, dtype=torch.bfloat16).contiguous()
        )
        g_bf16 = gamma.to(device=device, dtype=torch.bfloat16).contiguous()
        normed = (
            torch.empty((m, dim), device=device, dtype=torch.bfloat16)
            if has_norm
            else None
        )
        ln_w = (
            next_ln_weight.to(device=device, dtype=torch.bfloat16).contiguous()
            if has_norm
            else hidden
        )
        ln_b = (
            next_ln_bias.to(device=device, dtype=torch.bfloat16).contiguous()
            if has_norm
            else hidden
        )
        with torch.cuda.device(device):
            _vit_bias_scaled_residual_ln_kernel[(m,)](
                hidden,
                u_bf16,
                hidden if ub_bf16 is None else ub_bf16,
                g_bf16,
                ln_w,
                ln_b,
                hidden if normed is None else normed,
                float(eps),
                DIM=dim,
                BLOCK_DIM=_VIT_LN_BLOCK_DIM,
                HAS_BIAS=ub_bf16 is not None,
                HAS_NORM=has_norm,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return normed

    u_b = update if update_bias is None else (
        update.to(torch.float32) + update_bias.to(torch.bfloat16).to(torch.float32)
    ).to(torch.bfloat16)
    updated = inkling2_vit_layerscale_residual_add(hidden, u_b, gamma)
    hidden.copy_(updated)
    if has_norm:
        return inkling2_vit_layernorm(hidden, next_ln_weight, next_ln_bias, eps=eps)
    return None


# ---------------------------------------------------------------------------
# Unified 0-ULP ViT encoder core (CUDA-Graph safe, zero host sync)
# ---------------------------------------------------------------------------


def inkling2_vision_backbone_encode(
    pixel_values: torch.Tensor,
    metadata: Inkling2VisionMetadata,
    weights: Inkling2VisionWeights,
    *,
    pixels_are_raw: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ONLY the frozen ViT backbone under ``@torch.no_grad()``, returning ``(pooled, hidden)``.

    ``pooled`` has shape ``[num_image_tokens, merge_size**2 * hidden_size]`` BF16
    (ready for the 2-layer ``merger`` projector) and ``hidden`` has shape
    ``[num_tokens, hidden_size]`` BF16 (``last_hidden_state``).
    """
    if torch.is_grad_enabled() and (
        pixel_values.requires_grad or weights.backbone_any_requires_grad()
    ):
        raise RuntimeError(
            "Inkling-2 invariant ViT core is forward-only for a frozen vision tower "
            "(found requires_grad=True on input or vision backbone weights)."
        )

    pooled_dim = weights.merge_size * weights.merge_size * weights.hidden_size
    if metadata.num_image_tokens == 0:
        empty_pooled = torch.empty(
            (0, pooled_dim), device=pixel_values.device, dtype=torch.bfloat16
        )
        empty_h = torch.empty(
            (0, weights.hidden_size), device=pixel_values.device, dtype=torch.bfloat16
        )
        return empty_pooled, empty_h

    if int(pixel_values.shape[0]) != metadata.num_image_tokens:
        raise ValueError(
            f"pixel_values count ({int(pixel_values.shape[0])}) does not match "
            f"metadata.num_image_tokens ({metadata.num_image_tokens})"
        )

    device_type = pixel_values.device.type
    with torch.no_grad(), torch.autocast(device_type=device_type, enabled=False):
        # 1. Extract patches in canonical 2x2 spatial-merge-block order (Traps 1 & 2).
        patches = extract_inkling2_patches(
            pixel_values,
            patch_size=weights.patch_size,
            merge_size=weights.merge_size,
            pixels_are_raw=pixels_are_raw,
        )

        # 2. Patch embedding linear (1200 -> 1024, bias=False).
        patch_embeds = inkling2_vit_linear(patches, weights.patch_embed_weight, bias=None)

        # 3. 2D bilinear pos-embed + CLS prepend + ln_pre (+ Layer 0 ln_1).
        hidden, normed = _embed_tokens_and_ln_pre(patch_embeds, metadata, weights)

        # 4. 23 Encoder Layers.
        num_layers = len(weights.layers)
        h_dim = weights.hidden_size
        num_heads = weights.num_heads
        head_dim = weights.head_dim
        scale = head_dim**-0.5

        for layer_idx, layer in enumerate(weights.layers):
            assert normed is not None
            if layer.has_fused_qkv:
                assert layer.qkv_weight is not None
                qkv = inkling2_vit_linear(normed, layer.qkv_weight, bias=None)
                q_raw = qkv[:, 0:h_dim]
                k_raw = qkv[:, h_dim : 2 * h_dim]
                v_raw = qkv[:, 2 * h_dim : 3 * h_dim]
                if layer.qkv_bias is not None:
                    q_bias = layer.qkv_bias[0:h_dim]
                    k_bias = layer.qkv_bias[h_dim : 2 * h_dim]
                    v_bias = layer.qkv_bias[2 * h_dim : 3 * h_dim]
                else:
                    q_bias = k_bias = v_bias = None
            else:
                assert (
                    layer.q_weight is not None
                    and layer.k_weight is not None
                    and layer.v_weight is not None
                )
                q_raw = inkling2_vit_linear(normed, layer.q_weight, bias=None)
                k_raw = inkling2_vit_linear(normed, layer.k_weight, bias=None)
                v_raw = inkling2_vit_linear(normed, layer.v_weight, bias=None)
                q_bias, k_bias, v_bias = layer.q_bias, layer.k_bias, layer.v_bias

            q, k, v = _apply_qkv_bias_and_rope_pack(
                q_raw,
                k_raw,
                v_raw,
                q_bias,
                k_bias,
                v_bias,
                metadata.rope_cos,
                metadata.rope_sin,
                num_heads=num_heads,
                head_dim=head_dim,
            )

            attn_ctx = inkling2_vit_attention_varlen(
                q,
                k,
                v,
                metadata.cu_seqlens,
                max_seqlen=metadata.max_seqlen,
                softmax_scale=scale,
            ).reshape(metadata.num_tokens, h_dim)

            attn_proj = inkling2_vit_linear(attn_ctx, layer.out_weight, bias=None)
            normed = _bias_scaled_residual_and_next_ln_(
                hidden,
                attn_proj,
                layer.out_bias,
                layer.ls_1_gamma,
                layer.ln_2_weight,
                layer.ln_2_bias,
                weights.layer_norm_eps,
            )
            assert normed is not None

            mlp_h = inkling2_vit_linear(normed, layer.fc1_weight, bias=None)
            mlp_h = inkling2_vit_bias_gelu_exact(mlp_h, layer.fc1_bias)
            mlp_out = inkling2_vit_linear(mlp_h, layer.fc2_weight, bias=None)

            next_layer = weights.layers[layer_idx + 1] if layer_idx + 1 < num_layers else None
            normed = _bias_scaled_residual_and_next_ln_(
                hidden,
                mlp_out,
                layer.fc2_bias,
                layer.ls_2_gamma,
                None if next_layer is None else next_layer.ln_1_weight,
                None if next_layer is None else next_layer.ln_1_bias,
                weights.layer_norm_eps,
            )

        # Drop CLS (patches already in 2x2 merge order).
        patch_states = hidden.index_select(0, metadata.patch_index)
        pooled = patch_states.reshape(metadata.num_image_tokens, pooled_dim)

    return pooled, hidden


def inkling2_vision_encode(
    pixel_values: torch.Tensor,
    metadata: Inkling2VisionMetadata,
    weights: Inkling2VisionWeights,
    *,
    pixels_are_raw: bool = False,
    return_last_hidden_state: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run the Inkling-2 ViT core with precomputed metadata (zero host sync).

    The 23-layer ViT backbone always runs under ``torch.no_grad()``. When the
    2-layer ``merger`` projector has any ``requires_grad=True`` parameter under
    an active autograd context, the projector runs with autograd enabled via
    :func:`inkling2_vit_projector_forward` (0-ULP forward parity + exact
    gradients on ``linear_1`` and ``linear_2``); when frozen (RL/inference
    default), the entire pipeline executes under ``torch.no_grad()`` bit-identically.

    Args:
        pixel_values: ``[num_image_tokens, 40, 40, 3]`` pixels (raw ``[-1, 0..255]``
            if ``pixels_are_raw=True``, or pre-normalized ``[-1.008, 1.0]`` if
            ``pixels_are_raw=False``).
        metadata: Prebuilt :class:`Inkling2VisionMetadata` on ``pixel_values.device``.
        weights: Zero-copy :class:`Inkling2VisionWeights` from HF or vLLM.
        pixels_are_raw: Normalize raw ``[-1, 0..255]`` pixels directly via
            ``bf16((v - 127.5) / 127.5)``.
        return_last_hidden_state: If True, returns ``(pooler_output, last_hidden_state)``
            matching HF ``BaseModelOutputWithPooling``.

    Returns:
        ``pooler_output`` ``[num_image_tokens, text_hidden_size]`` BF16 (no
        ``embed_norm``), or ``(pooler_output, last_hidden_state)``.
    """
    if torch.is_grad_enabled() and (
        pixel_values.requires_grad or weights.backbone_any_requires_grad()
    ):
        raise RuntimeError(
            "Inkling-2 invariant ViT core is forward-only for a frozen vision tower "
            "(found requires_grad=True on input or vision backbone weights)."
        )

    projector_trainable = torch.is_grad_enabled() and weights.projector_any_requires_grad()
    text_hidden_size = int(weights.proj_out_weight.shape[0])
    if metadata.num_image_tokens == 0 and not projector_trainable:
        empty_pool = torch.empty(
            (0, text_hidden_size), device=pixel_values.device, dtype=torch.bfloat16
        )
        if return_last_hidden_state:
            empty_h = torch.empty(
                (0, weights.hidden_size), device=pixel_values.device, dtype=torch.bfloat16
            )
            return empty_pool, empty_h
        return empty_pool

    pooled, hidden = inkling2_vision_backbone_encode(
        pixel_values,
        metadata,
        weights,
        pixels_are_raw=pixels_are_raw,
    )

    if projector_trainable:
        pooler_output = inkling2_vit_projector_forward(
            pooled,
            weights.proj_in_weight,
            weights.proj_in_bias,
            weights.proj_out_weight,
            weights.proj_out_bias,
        )
    else:
        device_type = pixel_values.device.type
        with torch.no_grad(), torch.autocast(device_type=device_type, enabled=False):
            proj_h = inkling2_vit_linear(pooled, weights.proj_in_weight, bias=None)
            proj_h = inkling2_vit_bias_gelu_exact(proj_h, weights.proj_in_bias)
            pooler_output = inkling2_vit_linear(
                proj_h, weights.proj_out_weight, bias=weights.proj_out_bias
            )

    if return_last_hidden_state:
        return pooler_output, hidden
    return pooler_output


def inkling2_vision_forward(
    pixel_values: torch.Tensor,
    image_grid_thw: torch.Tensor | Sequence[Sequence[int]],
    weights: Inkling2VisionWeights,
    *,
    pixels_are_raw: bool = False,
    metadata: Inkling2VisionMetadata | None = None,
    return_last_hidden_state: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Pure tensor-arg unified 0-ULP Inkling-2 Perception Encoder ViT forward."""
    resolved_meta = (
        build_inkling2_vit_metadata(
            image_grid_thw,
            device=pixel_values.device,
            merge_size=weights.merge_size,
            head_dim=weights.head_dim,
            rope_theta=weights.rope_theta,
        )
        if metadata is None
        else metadata
    )
    return inkling2_vision_encode(
        pixel_values,
        resolved_meta,
        weights,
        pixels_are_raw=pixels_are_raw,
        return_last_hidden_state=return_last_hidden_state,
    )


# ---------------------------------------------------------------------------
# Zero-copy HF & vLLM module weight adapters
# ---------------------------------------------------------------------------


__all__ = [
    "INKLING2_VIT_HEAD_DIM",
    "INKLING2_VIT_HIDDEN_SIZE",
    "INKLING2_VIT_INTERMEDIATE_SIZE",
    "INKLING2_VIT_LAYER_NORM_EPS",
    "INKLING2_VIT_MERGE_SIZE",
    "INKLING2_VIT_MLP_RATIO",
    "INKLING2_VIT_NUM_CHANNELS",
    "INKLING2_VIT_NUM_HEADS",
    "INKLING2_VIT_NUM_LAYERS",
    "INKLING2_VIT_PATCH_DIM",
    "INKLING2_VIT_PATCH_SIZE",
    "INKLING2_VIT_POSEMB_GRID_SIZE",
    "INKLING2_VIT_PROJECTION_HIDDEN_DIM",
    "INKLING2_VIT_PROJECTOR_BIAS",
    "INKLING2_VIT_ROPE_THETA",
    "INKLING2_VIT_SM100_DISPATCH",
    "INKLING2_VIT_SOFTMAX_SCALE",
    "INKLING2_VIT_TEMPORAL_PATCH_SIZE",
    "INKLING2_VIT_TEXT_HIDDEN_SIZE",
    "Inkling2VisionLayerWeights",
    "Inkling2VisionMetadata",
    "Inkling2VisionWeights",
    "apply_inkling2_vit_rope",
    "build_inkling2_vit_metadata",
    "compute_inkling2_vit_rope_cos_sin",
    "compute_inkling2_vit_rope_cos_sin_from_pos_hw",
    "compute_inkling2_vit_rope_inv_freq",
    "extract_inkling2_patches",
    "inkling2_vision_backbone_encode",
    "inkling2_vision_encode",
    "inkling2_vision_forward",
    "inkling2_vit_add_bias_inplace",
    "inkling2_vit_attention_varlen",
    "inkling2_vit_bias_gelu_exact",
    "inkling2_vit_gelu_exact",
    "inkling2_vit_layernorm",
    "inkling2_vit_layerscale_residual_add",
    "inkling2_vit_linear",
    "inkling2_vit_linear_autograd",
    "inkling2_vit_projector_forward",
    "merge_order_to_raster_indices",
    "normalize_inkling2_pixels",
    "prewarm_inkling2_vit_sm100_fa4",
    "raster_order_to_merge_indices",
]
