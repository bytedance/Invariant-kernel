# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Hugging Face ``Inkling2VisionModel`` weight extractors and 0-ULP ViT forward wrappers.

Lives in ``integrations/transformers/inkling2/`` so ``kernels/inkling2/vision.py``
stays pure tensor arithmetic with zero HF/vLLM module-attribute coupling.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

import torch

from invariant_kernel.kernels.inkling2.vision import (
    INKLING2_VIT_LAYER_NORM_EPS,
    INKLING2_VIT_MERGE_SIZE,
    INKLING2_VIT_ROPE_THETA,
    Inkling2VisionLayerWeights,
    Inkling2VisionMetadata,
    Inkling2VisionWeights,
    build_inkling2_vit_metadata,
    inkling2_vision_backbone_encode,
    inkling2_vision_forward,
)


def extract_inkling2_vit_weights_from_hf_module(
    vision_model: torch.nn.Module,
) -> Inkling2VisionWeights:
    """Extract zero-copy :class:`Inkling2VisionWeights` from HF ``Inkling2VisionModel``."""
    cfg = getattr(vision_model, "config", None)
    embeddings = vision_model.embeddings
    pos_emb_obj = embeddings.position_embedding
    pos_emb = pos_emb_obj.weight if hasattr(pos_emb_obj, "weight") else pos_emb_obj

    pre_ln = vision_model.pre_layernorm
    hidden_size = int(embeddings.patch_embedding.weight.shape[0])
    patch_dim = int(embeddings.patch_embedding.weight.shape[1])
    patch_size = (
        int(getattr(cfg, "patch_size", getattr(embeddings, "patch_size", 0)))
        if cfg is not None
        else int(getattr(embeddings, "patch_size", math.isqrt(patch_dim // 3)))
    )
    merge_size = (
        int(getattr(cfg, "spatial_merge_size", getattr(embeddings, "merge_size", INKLING2_VIT_MERGE_SIZE)))
        if cfg is not None
        else int(getattr(embeddings, "merge_size", INKLING2_VIT_MERGE_SIZE))
    )
    posemb_grid_size = (
        int(getattr(cfg, "posemb_grid_size", getattr(embeddings, "grid_size", 0)))
        if cfg is not None
        else int(getattr(embeddings, "grid_size", math.isqrt(int(pos_emb.shape[0]))))
    )
    if posemb_grid_size <= 0:
        posemb_grid_size = math.isqrt(int(pos_emb.shape[0]))
    if patch_size <= 0:
        patch_size = math.isqrt(patch_dim // 3)

    num_heads = (
        int(cfg.num_attention_heads)
        if cfg is not None and hasattr(cfg, "num_attention_heads")
        else int(vision_model.layers[0].self_attn.num_heads)
    )
    head_dim = hidden_size // num_heads
    eps = float(getattr(pre_ln, "eps", getattr(cfg, "layer_norm_eps", INKLING2_VIT_LAYER_NORM_EPS)))
    rope_params = getattr(cfg, "rope_parameters", None) if cfg is not None else None
    rope_theta = (
        float(rope_params.get("rope_theta", INKLING2_VIT_ROPE_THETA))
        if isinstance(rope_params, dict)
        else INKLING2_VIT_ROPE_THETA
    )

    layer_weights: list[Inkling2VisionLayerWeights] = []
    for layer in vision_model.layers:
        attn = layer.self_attn
        mlp = layer.mlp
        if hasattr(attn, "qkv_proj"):
            qkv_kwargs: dict[str, torch.Tensor | None] = {
                "qkv_weight": attn.qkv_proj.weight,
                "qkv_bias": attn.qkv_proj.bias,
            }
        else:
            qkv_kwargs = {
                "q_weight": attn.q_proj.weight,
                "q_bias": attn.q_proj.bias,
                "k_weight": attn.k_proj.weight,
                "k_bias": attn.k_proj.bias,
                "v_weight": attn.v_proj.weight,
                "v_bias": attn.v_proj.bias,
            }
        layer_weights.append(
            Inkling2VisionLayerWeights(
                ln_1_weight=layer.layernorm_before.weight,
                ln_1_bias=layer.layernorm_before.bias,
                ln_2_weight=layer.layernorm_after.weight,
                ln_2_bias=layer.layernorm_after.bias,
                out_weight=attn.out_proj.weight,
                out_bias=attn.out_proj.bias,
                ls_1_gamma=layer.lambda_1,
                fc1_weight=mlp.fc1.weight,
                fc1_bias=mlp.fc1.bias,
                fc2_weight=mlp.fc2.weight,
                fc2_bias=mlp.fc2.bias,
                ls_2_gamma=layer.lambda_2,
                **qkv_kwargs,
            )
        )

    merger = vision_model.merger
    return Inkling2VisionWeights(
        patch_embed_weight=embeddings.patch_embedding.weight,
        position_embedding=pos_emb,
        class_embedding=embeddings.class_embedding,
        cls_position_embedding=embeddings.cls_position_embedding,
        ln_pre_weight=pre_ln.weight,
        ln_pre_bias=pre_ln.bias,
        layers=tuple(layer_weights),
        proj_in_weight=merger.linear_1.weight,
        proj_in_bias=merger.linear_1.bias,
        proj_out_weight=merger.linear_2.weight,
        proj_out_bias=merger.linear_2.bias,
        hidden_size=hidden_size,
        num_heads=num_heads,
        head_dim=head_dim,
        patch_size=patch_size,
        merge_size=merge_size,
        posemb_grid_size=posemb_grid_size,
        layer_norm_eps=eps,
        rope_theta=rope_theta,
    )


def inkling2_vit_backbone_forward_from_hf_module(
    vision_model: torch.nn.Module,
    pixel_values: torch.Tensor,
    image_grid_thw: torch.Tensor | Sequence[Sequence[int]],
    *,
    pixels_are_raw: bool = False,
    metadata: Inkling2VisionMetadata | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy frozen ViT backbone forward directly over an HF ``Inkling2VisionModel``.

    Returns ``(pooled, last_hidden_state)`` strictly under ``@torch.no_grad()``,
    allowing the caller to invoke ``vision_model.merger(pooled)`` natively under
    FSDP2 with autograd enabled when ``train_vision_projector=True``.
    """
    weights = extract_inkling2_vit_weights_from_hf_module(vision_model)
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
    return inkling2_vision_backbone_encode(
        pixel_values,
        resolved_meta,
        weights,
        pixels_are_raw=pixels_are_raw,
    )


def inkling2_vit_forward_from_hf_module(
    vision_model: torch.nn.Module,
    pixel_values: torch.Tensor,
    image_grid_thw: torch.Tensor | Sequence[Sequence[int]],
    *,
    pixels_are_raw: bool = False,
    metadata: Inkling2VisionMetadata | None = None,
    return_last_hidden_state: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy unified 0-ULP ViT forward directly over an HF ``Inkling2VisionModel``."""
    weights = extract_inkling2_vit_weights_from_hf_module(vision_model)
    return inkling2_vision_forward(
        pixel_values,
        image_grid_thw,
        weights,
        pixels_are_raw=pixels_are_raw,
        metadata=metadata,
        return_last_hidden_state=return_last_hidden_state,
    )


__all__ = [
    "extract_inkling2_vit_weights_from_hf_module",
    "inkling2_vit_backbone_forward_from_hf_module",
    "inkling2_vit_forward_from_hf_module",
]
