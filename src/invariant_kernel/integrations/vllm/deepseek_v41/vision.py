# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Batch-invariant 0-ULP Vision Tower, Aligner & Multimodal Processor for DeepSeek-V4.1-Flash.

Reuses upstream vLLM 0.35's exact DeepSeek-V4.1 multimodal preprocessing contract
(``vllm.models.deepseek_v41.common.mm_preprocess``: ``DeepseekV4VLMultiModalProcessor``,
``DeepseekV4VLProcessingInfo``, ``DeepseekV4VLDummyInputsBuilder``,
``IMAGE_PLACEHOLDER``, ``IMAGE_SENTINEL_BASE_ID = 129264``, ``types`` role tensor)
while executing the 32-layer 2D-RoPE ViT + 3x3 spatial-merge Aligner + learned
delimiter span assembly through our unified ``0-ULP`` SM100 vision kernels
(``kernels/deepseek_v41/vision.py``).

Sleep / VeRL refit contract:
* ``vision.*`` (32L 2D-RoPE ViT) is **frozen** in RL, replicated across TP ranks,
  and snapshotted to CPU so ``sleep(level=2)`` / ``wake_up()`` restores it
  losslessly in place without requiring the trainer to re-publish frozen ViT.
* ``aligner.*`` and ``image_start`` / ``image_newline`` / ``image_end`` are
  **trainable** in RL and refreshed in place by VeRL ``export_trainable_only=True``
  live weight publication.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import math
from typing import Annotated

import torch
from torch import nn

from vllm.models.deepseek_v41.common.mm_preprocess import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_PLACEHOLDER,
    IMAGE_SENTINEL_BASE_ID,
    IMAGE_START,
    DeepseekV4VLDummyInputsBuilder,
    DeepseekV4VLMultiModalProcessor,
    DeepseekV4VLProcessingInfo,
    image_sentinel_mask,
    num_image_tokens,
)
from vllm.utils.tensor_schema import TensorSchema, TensorShape

from invariant_kernel.kernels.deepseek_v41.spec import DeepseekV41ModelSpec


class DeepseekV41VLImagePixelInputs(TensorSchema):
    """Validated ViT patch inputs for one batched set of DeepSeek-V4.1 images."""

    patches: Annotated[
        torch.Tensor, TensorShape("np", 3, "p", "p", dynamic_dims={"np"})
    ]
    vit_grid: Annotated[torch.Tensor, TensorShape("ni", 2)]
    llm_grid: Annotated[torch.Tensor, TensorShape("ni", 2)]
    types: Annotated[torch.Tensor, TensorShape("ns", dynamic_dims={"ns"})]


def _make_bf16_linear(
    in_features: int, out_features: int, *, bias: bool = True
) -> nn.Linear:
    layer = nn.Linear(in_features, out_features, bias=bias, dtype=torch.bfloat16)
    layer.weight.requires_grad_(False)
    if layer.bias is not None:
        layer.bias.requires_grad_(False)
    return layer


class _Dsv41VitRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(
            torch.ones((int(dim),), dtype=torch.bfloat16), requires_grad=False
        )


class _Dsv41VitPatchEmbed(nn.Module):
    def __init__(self, patch_size: int, hidden_size: int) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.proj = _make_bf16_linear(
            3 * self.patch_size * self.patch_size, int(hidden_size), bias=True
        )


class _Dsv41VitAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(hidden_size) // self.num_heads
        self.wqkv = _make_bf16_linear(hidden_size, 3 * hidden_size, bias=True)
        self.wo = _make_bf16_linear(hidden_size, hidden_size, bias=True)


class _Dsv41VitMLP(nn.Module):
    """Packed ``SiluAndMul`` MLP (``w1`` is ``[2 * inter, dim]``, ``w2`` is ``[dim, inter]``)."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.w1 = _make_bf16_linear(hidden_size, 2 * intermediate_size, bias=False)
        self.w2 = _make_bf16_linear(intermediate_size, hidden_size, bias=False)


class _Dsv41VitBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        intermediate_size: int,
        eps: float,
    ) -> None:
        super().__init__()
        self.norm1 = _Dsv41VitRMSNorm(hidden_size, eps)
        self.attn = _Dsv41VitAttention(hidden_size, num_heads)
        self.norm2 = _Dsv41VitRMSNorm(hidden_size, eps)
        self.mlp = _Dsv41VitMLP(hidden_size, intermediate_size)


class DeepseekV41InvariantVisionTower(nn.Module):
    """Frozen 32L 2D-RoPE ViT matching DeepSeek-V4.1 checkpoint layout (``vision.*``).

    Holds a CPU snapshot of its frozen weights so ``sleep(level=2)`` / ``wake_up()``
    restores them losslessly in place without VeRL re-publishing frozen ViT parameters.
    """

    def __init__(self, spec: DeepseekV41ModelSpec) -> None:
        super().__init__()
        self.hidden_size = int(spec.vision_dim)
        self.num_layers = int(spec.vision_layers)
        self.num_heads = int(spec.vision_heads)
        self.head_dim = int(spec.vision_head_dim)
        self.intermediate_size = int(spec.vision_inter)
        self.patch_size = int(spec.patch_size)
        self.rope_theta = float(spec.vision_rope_theta)
        self.rms_norm_eps = float(getattr(spec, "vision_rms_norm_eps", 1e-6))
        self.downsample_ratio = int(spec.downsample_ratio)

        self.patch_embed = _Dsv41VitPatchEmbed(self.patch_size, self.hidden_size)
        self.blocks = nn.ModuleList(
            _Dsv41VitBlock(
                self.hidden_size,
                self.num_heads,
                self.intermediate_size,
                self.rms_norm_eps,
            )
            for _ in range(self.num_layers)
        )
        self.norm = _Dsv41VitRMSNorm(self.hidden_size, self.rms_norm_eps)
        self._frozen_cpu_backup: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def snapshot_frozen_weights_to_cpu(self, *, force: bool = False) -> int:
        """Cache frozen ``vision.*`` parameters on CPU for lossless ``sleep(level=2)``."""
        if self._frozen_cpu_backup and not force:
            return len(self._frozen_cpu_backup)
        backup: dict[str, torch.Tensor] = {}
        for name, param in self.named_parameters():
            if not param.is_meta:
                backup[name] = param.detach().to(device="cpu", dtype=param.dtype).clone()
        self._frozen_cpu_backup = backup
        return len(backup)

    @torch.no_grad()
    def restore_frozen_weights_from_cpu(self) -> int:
        """Restore frozen ``vision.*`` parameters in place into fixed GPU addresses."""
        if not self._frozen_cpu_backup:
            return 0
        restored = 0
        params = dict(self.named_parameters())
        for name, cpu_tensor in self._frozen_cpu_backup.items():
            param = params.get(name)
            if param is None or param.is_meta:
                continue
            param.data.copy_(cpu_tensor.to(device=param.device, dtype=param.dtype))
            restored += 1
        return restored

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load ``vision.*`` tensors (prefix stripped) and refresh frozen CPU backup."""
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, tensor in weights:
            if name not in params:
                raise KeyError(f"Unexpected DeepSeek-V4.1 vision weight {name!r}")
            param = params[name]
            if not param.is_meta:
                src = tensor
                if name == "patch_embed.proj.weight" and src.ndim == 4:
                    src = src.reshape(param.shape)
                param.data.copy_(src.to(device=param.device, dtype=param.dtype))
            loaded.add(name)
        if loaded:
            self.snapshot_frozen_weights_to_cpu(force=True)
        return loaded


class DeepseekV41InvariantAligner(nn.Module):
    """Trainable ``3x3`` spatial-merge MLP projector (``aligner.*``, ``9216 -> 5120 -> 5120``)."""

    def __init__(self, spec: DeepseekV41ModelSpec) -> None:
        super().__init__()
        self.downsample_ratio = int(spec.downsample_ratio)
        self.in_dim = int(spec.vision_aligner_in_dim)
        self.out_dim = int(spec.hidden_size)
        self.w1 = _make_bf16_linear(self.in_dim, self.out_dim, bias=True)
        self.w2 = _make_bf16_linear(self.out_dim, self.out_dim, bias=True)

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, tensor in weights:
            if name not in params:
                raise KeyError(f"Unexpected DeepSeek-V4.1 aligner weight {name!r}")
            param = params[name]
            if not param.is_meta:
                param.data.copy_(tensor.to(device=param.device, dtype=param.dtype))
            loaded.add(name)
        return loaded


# ---------------------------------------------------------------------------
# Exact 0-ULP Vision Forward
# ---------------------------------------------------------------------------


def encode_deepseek_v41_images(
    vision: DeepseekV41InvariantVisionTower,
    aligner: DeepseekV41InvariantAligner,
    patches: torch.Tensor,
    vit_grid: Sequence[Sequence[int]],
) -> list[torch.Tensor]:
    """Encode a batch of images via unified 0-ULP ``kernels/deepseek_v41/vision.py``."""
    grids = [(int(h), int(w)) for h, w in vit_grid]
    if not grids:
        return []
    r = int(aligner.downsample_ratio)
    out_sizes = [math.ceil(h / r) * math.ceil(w / r) for h, w in grids]

    from invariant_kernel.kernels.deepseek_v41.vision import (
        DeepseekV41VisionLayerWeights,
        DeepseekV41VisionWeights,
        dsv41_vision_forward,
    )

    layer_weights = tuple(
        DeepseekV41VisionLayerWeights(
            norm1_weight=blk.norm1.weight,
            wqkv_weight=blk.attn.wqkv.weight,
            wqkv_bias=blk.attn.wqkv.bias,
            wo_weight=blk.attn.wo.weight,
            wo_bias=blk.attn.wo.bias,
            norm2_weight=blk.norm2.weight,
            w1_weight=blk.mlp.w1.weight,
            w2_weight=blk.mlp.w2.weight,
        )
        for blk in vision.blocks
    )
    bundle = DeepseekV41VisionWeights(
        patch_embed_weight=vision.patch_embed.proj.weight,
        patch_embed_bias=vision.patch_embed.proj.bias,
        layers=layer_weights,
        norm_weight=vision.norm.weight,
        aligner_w1_weight=aligner.w1.weight,
        aligner_w1_bias=aligner.w1.bias,
        aligner_w2_weight=aligner.w2.weight,
        aligner_w2_bias=aligner.w2.bias,
        hidden_size=vision.hidden_size,
        num_heads=vision.num_heads,
        head_dim=vision.head_dim,
        intermediate_size=vision.intermediate_size,
        patch_size=vision.patch_size,
        rms_norm_eps=vision.rms_norm_eps,
        rope_theta=vision.rope_theta,
        downsample_ratio=aligner.downsample_ratio,
    )
    packed_out = dsv41_vision_forward(patches, grids, bundle)
    assert isinstance(packed_out, torch.Tensor)
    return list(packed_out.split(out_sizes, dim=0))


def build_deepseek_v41_image_span(
    image_embeds: torch.Tensor,
    types: torch.Tensor,
    image_start: torch.Tensor,
    image_newline: torch.Tensor,
    image_end: torch.Tensor,
) -> torch.Tensor:
    """Assemble full image span: aligner rows at ``IMAGE`` slots and learned delimiters."""
    n_rows = int(image_embeds.shape[0])
    types_t = types.to(device=image_embeds.device)
    is_image = types_t == IMAGE
    src_idx = torch.where(
        is_image,
        is_image.cumsum(0) - 1,
        n_rows + (types_t == IMAGE_NEW_LINE).long() + 2 * (types_t == IMAGE_END).long(),
    )
    delims = torch.stack(
        [
            image_start.to(device=image_embeds.device, dtype=image_embeds.dtype),
            image_newline.to(device=image_embeds.device, dtype=image_embeds.dtype),
            image_end.to(device=image_embeds.device, dtype=image_embeds.dtype),
        ],
        dim=0,
    )
    src = torch.cat([image_embeds, delims], dim=0)
    return src[src_idx]


__all__ = [
    "DeepseekV41InvariantAligner",
    "DeepseekV41InvariantVisionTower",
    "DeepseekV41VLImagePixelInputs",
    "DeepseekV4VLDummyInputsBuilder",
    "DeepseekV4VLMultiModalProcessor",
    "DeepseekV4VLProcessingInfo",
    "IMAGE",
    "IMAGE_END",
    "IMAGE_NEW_LINE",
    "IMAGE_PLACEHOLDER",
    "IMAGE_SENTINEL_BASE_ID",
    "IMAGE_START",
    "build_deepseek_v41_image_span",
    "encode_deepseek_v41_images",
    "image_sentinel_mask",
    "num_image_tokens",
]
