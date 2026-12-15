# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen3.5 HF vision frontend aligned with the vLLM Qwen3-VL route.

The official HF and vLLM model implementations own the same checkpoint
Parameters but spell the vision computation differently.  In particular,
the rollout route uses vLLM's invariant Linear, linearized patch projection,
BF16 rotary, Triton position interpolation, and FA2 varlen attention.  Bind
those operator semantics onto the official HF modules without replacing any
Parameter or changing the public state dict.
"""

from __future__ import annotations

import contextlib
from types import MethodType
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


QWEN35_VISION_BLOCKS = 27
QWEN35_VISION_ATTENTIONS = 27
QWEN35_VISION_LINEARS = 110
QWEN35_VISION_LAYER_NORMS = 55
QWEN35_VISION_GELU_TANH = 27
QWEN35_VISION_GELU_EXACT = 1


class _VllmVisionLinear(torch.autograd.Function):
    """vLLM invariant Linear forward with the ordinary Linear backward."""

    @staticmethod
    def forward(ctx: Any, hidden_states, weight, bias):
        from vllm.model_executor.determinism.batch_invariant import (
            linear_batch_invariant,
        )

        shape = hidden_states.shape
        x = hidden_states.reshape(-1, shape[-1]).contiguous()
        w = weight.to(device=x.device, dtype=x.dtype).contiguous()
        b = (
            None
            if bias is None
            else bias.to(device=x.device, dtype=x.dtype).contiguous()
        )
        output = linear_batch_invariant(x, w, b)
        saved_bias = (
            bias
            if bias is not None
            else torch.empty(0, device=weight.device, dtype=weight.dtype)
        )
        ctx.save_for_backward(x, weight, saved_bias)
        ctx.input_shape = shape
        ctx.has_bias = bias is not None
        return output.view(*shape[:-1], output.shape[-1])

    @staticmethod
    def backward(ctx: Any, grad_output):
        x, weight, bias = ctx.saved_tensors
        grad = (
            grad_output.reshape(-1, grad_output.shape[-1])
            .to(device=x.device, dtype=x.dtype)
            .contiguous()
        )
        w = weight.to(device=x.device, dtype=x.dtype).contiguous()
        grad_input = grad_weight = grad_bias = None
        if ctx.needs_input_grad[0]:
            grad_input = torch.mm(grad, w).view(ctx.input_shape)
        if ctx.needs_input_grad[1]:
            grad_weight = torch.mm(grad.transpose(0, 1), x).to(weight.dtype)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_bias = grad.sum(0).to(bias.dtype)
        return grad_input, grad_weight, grad_bias


def _vision_linear_forward(self, hidden_states):
    return _VllmVisionLinear.apply(hidden_states, self.weight, self.bias)


def _patch_embed_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Match vLLM Conv3dLayer's SM100 linearized patch projection."""
    target_dtype = self.proj.weight.dtype
    hidden_states = hidden_states.to(dtype=target_dtype)
    weight = self.proj.weight.view(self.embed_dim, -1)
    # The rollout runs this exact F.linear (vLLM Conv3dLayer._forward_mulmat),
    # which adds the bias in the FP32 accumulator and rounds once. The Triton
    # training_vision.linear_batch_invariant rounds the product to BF16 before
    # adding the bias, so it differs on every image row (Qwen3.8 hit the same
    # regression on 2026-09-20; knob-stress h14b).
    return F.linear(hidden_states, weight, self.proj.bias)


def _vision_attention_forward(
    self,
    hidden_states: torch.Tensor,
    cu_seqlens: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    **_kwargs,
) -> torch.Tensor:
    """Match Qwen2_5_VisionAttention as used by vLLM Qwen3-VL."""
    if position_embeddings is None:
        raise RuntimeError("Qwen3.5 invariant vision requires rotary embeddings")
    from vllm.v1.attention.ops.vit_attn_wrappers import (
        vit_flash_attn_wrapper,
    )
    from vllm.vllm_flash_attn.layers.rotary import apply_rotary_emb

    seq_len, batch_size = hidden_states.shape[:2]
    if batch_size != 1:
        raise RuntimeError("Qwen3.5 packed ViT expects one packed token stream")
    qkv = self.qkv(hidden_states).view(
        seq_len,
        batch_size,
        3,
        self.num_heads,
        self.head_dim,
    )
    qkv = qkv.permute(1, 0, 2, 3, 4)
    qk = qkv[:, :, :2]
    value = qkv[:, :, 2]
    qk = qk.permute(2, 0, 1, 3, 4).reshape(
        2 * batch_size,
        seq_len,
        self.num_heads,
        self.head_dim,
    ).contiguous()
    cos, sin = position_embeddings
    qk = apply_rotary_emb(qk, cos, sin, False)
    query, key = qk.view(
        2,
        batch_size,
        seq_len,
        self.num_heads,
        self.head_dim,
    ).unbind(0)
    max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max().to("cpu")
    context = vit_flash_attn_wrapper(
        query,
        key,
        value,
        batch_size=batch_size,
        is_rocm_aiter=False,
        fa_version=2,
        scale=self.scaling,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
    )
    context = context.permute(1, 0, 2, 3).reshape(
        seq_len, batch_size, self.dim
    ).contiguous()
    return self.proj(context)


def _vision_position_state(self, grid_thw: torch.Tensor):
    from vllm.model_executor.models.qwen3_vl import (
        Qwen3_VisionTransformer,
        triton_pos_embed_interpolate,
    )

    grids = [[int(value) for value in row] for row in grid_thw.tolist()]
    if not grids or any(
        temporal < 1
        or height % self.spatial_merge_size
        or width % self.spatial_merge_size
        for temporal, height, width in grids
    ):
        label = getattr(self, "_vision_model_label", "Qwen3.5")
        raise RuntimeError(f"{label} invariant ViT received an invalid grid")
    position_outputs = []
    position_ids = []
    for temporal, height, width in grids:
        position_outputs.append(
            triton_pos_embed_interpolate(
                self.pos_embed.weight,
                temporal,
                height,
                width,
                self.num_grid_per_side,
                self.spatial_merge_size,
                self.patch_embed.proj.weight.dtype,
            )
        )
        if not hasattr(self, "_rot_pos_ids_cache"):
            self._rot_pos_ids_cache = {}
        ids = Qwen3_VisionTransformer.rot_pos_ids(
            self, height, width, self.spatial_merge_size
        )
        position_ids.append(ids if temporal == 1 else ids.repeat(temporal, 1))

    pos_embeds = torch.cat(position_outputs, dim=0)
    ids = torch.cat(position_ids, dim=0).to(
        device=self.pos_embed.weight.device,
        non_blocking=True,
    )
    max_grid_size = max(max(height, width) for _, height, width in grids)
    cos_sin_cache = ensure_qwen_vllm_vision_cos_sin_cache(
        self,
        target_device=self.pos_embed.weight.device,
        max_position=max_grid_size,
    )
    cos_sin = cos_sin_cache[:max_grid_size]
    cos, sin = cos_sin.chunk(2, dim=-1)
    cos = cos[ids].flatten(1)
    sin = sin[ids].flatten(1)

    grid_array = np.asarray(grids, dtype=np.int32)
    patches_per_frame = grid_array[:, 1] * grid_array[:, 2]
    cumulative = np.repeat(patches_per_frame, grid_array[:, 0]).cumsum(
        dtype=np.int32
    )
    cumulative = np.concatenate(
        [np.zeros(1, dtype=np.int32), cumulative]
    )
    cu_seqlens = torch.from_numpy(cumulative).to(
        device=self.pos_embed.weight.device,
        non_blocking=True,
    )
    return pos_embeds, (cos, sin), cu_seqlens


def _vision_forward(
    self,
    hidden_states: torch.Tensor,
    grid_thw: torch.Tensor,
    **kwargs,
):
    from transformers.modeling_outputs import BaseModelOutputWithPooling

    # veRL wraps the complete HF forward in CUDA autocast.  CUDA LayerNorm
    # promotes its output to FP32 in that context, while the admitted vLLM
    # vision route (and the independent model gate) executes the frozen BF16
    # tower without autocast.  Keep this frontend on that exact operator/dtype
    # route; the surrounding trainable language model remains under veRL's
    # mixed-precision policy.
    with torch.autocast(device_type=hidden_states.device.type, enabled=False):
        pos_embeds, position_embeddings, cu_seqlens = _vision_position_state(
            self, grid_thw
        )
        hidden_states = self.patch_embed(hidden_states)
        hidden_states = (hidden_states + pos_embeds).unsqueeze(1)
        for block in self.blocks:
            hidden_states = block(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        merged = self.merger(hidden_states)
    return BaseModelOutputWithPooling(
        last_hidden_state=hidden_states.squeeze(1),
        pooler_output=merged,
    )


def build_qwen_vllm_vision_cos_sin_cache(
    rotary_dim: int,
    *,
    device: torch.device | str,
    max_position: int = 8192,
    base: float = 10000.0,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Build vLLM's training-aligned vision rotary cos/sin cache (0-ULP).

    Matches ``vllm.model_executor.layers.rotary_embedding.base.RotaryEmbeddingBase``
    under ``register_training_aligned_rope()``:
    1. Compute ``inv_freq`` on CPU in FP32 (``arange(..., int64).to(float32)``)
       so ``base ** (idx / rotary_dim)`` uses CPU libm rather than CUDA
       libdevice (which differs by 1 FP32 ULP at ``inv_freq[1]`` and flips BF16
       ``cos`` starting at grid position ``76``, e.g. Geo3K ``1604x440``).
    2. Transfer ``inv_freq`` to ``device`` and evaluate ``einsum`` +
       ``cos``/``sin`` on ``device`` before casting to ``dtype``, matching
       vLLM's device-side cache materialization across all ``0..8191``
       positions (including ``pos=1052`` where CPU vs CUDA trig differs by 1 bit).
    """
    target_device = torch.device(device)
    with torch.no_grad():
        with torch.device("cpu"):
            inv_freq_cpu = 1.0 / (
                base
                ** (
                    torch.arange(0, rotary_dim, 2, dtype=torch.int64).to(
                        dtype=torch.float32
                    )
                    / rotary_dim
                )
            )
        autocast_ctx = (
            torch.autocast(device_type=target_device.type, enabled=False)
            if target_device.type != "meta"
            else contextlib.nullcontext()
        )
        with torch.device(target_device), autocast_ctx:
            inv_freq = inv_freq_cpu.to(device=target_device)
            positions = torch.arange(max_position, dtype=torch.float32)
            frequencies = torch.einsum("i,j->ij", positions, inv_freq)
            return torch.cat(
                (frequencies.cos(), frequencies.sin()), dim=-1
            ).to(dtype)


def ensure_qwen_vllm_vision_cos_sin_cache(
    visual: torch.nn.Module,
    *,
    target_device: torch.device | None = None,
    max_position: int = 8192,
) -> torch.Tensor:
    """Materialize or refresh ``visual._qwen35_vllm_cos_sin_cache`` in BF16 on ``target_device``."""
    resolved_device = (
        visual.pos_embed.weight.device
        if target_device is None
        else torch.device(target_device)
    )
    cache = getattr(visual, "_qwen35_vllm_cos_sin_cache", None)
    computed_on = getattr(
        visual, "_qwen35_vllm_cos_sin_cache_compute_device", None
    )
    needs_rebuild = (
        cache is None
        or cache.is_meta
        or (
            resolved_device.type != "meta"
            and computed_on != resolved_device.type
        )
        or cache.shape[0] < max_position
    )
    if needs_rebuild:
        rotary_dim = (
            visual.config.hidden_size // visual.config.num_heads
        ) // 2
        cache = build_qwen_vllm_vision_cos_sin_cache(
            rotary_dim,
            device=resolved_device,
            max_position=max(8192, int(max_position)),
            dtype=torch.bfloat16,
        )
        visual.register_buffer(
            "_qwen35_vllm_cos_sin_cache",
            cache,
            persistent=False,
        )
        visual._qwen35_vllm_cos_sin_cache_compute_device = resolved_device.type
    elif cache.device != resolved_device or cache.dtype is not torch.bfloat16:
        cache = cache.to(device=resolved_device, dtype=torch.bfloat16)
        visual._qwen35_vllm_cos_sin_cache = cache
    return cache


def install_qwen35_vllm_vision_frontend(
    model: torch.nn.Module,
    *,
    strict: bool = True,
) -> dict[str, int]:
    """Bind the real Qwen3.5 vision tower to vLLM's operator contract."""
    root = getattr(model, "model", model)
    visual = getattr(root, "visual", None)
    if visual is None:
        if strict:
            raise RuntimeError("Qwen3.5 multimodal model has no visual tower")
        return {
            "vision_blocks": 0,
            "vision_attentions": 0,
            "vision_linears": 0,
        }

    blocks = list(visual.blocks)
    attentions = [block.attn for block in blocks]
    linears = [
        module for module in visual.modules() if isinstance(module, torch.nn.Linear)
    ]
    layer_norms = [
        module
        for module in visual.modules()
        if isinstance(module, torch.nn.LayerNorm)
    ]
    gelu_tanh = [block.mlp.act_fn for block in blocks]
    gelu_exact = [visual.merger.act_fn]
    census = {
        "vision_blocks": len(blocks),
        "vision_attentions": len(attentions),
        "vision_linears": len(linears),
        "vision_layer_norms": len(layer_norms),
        "vision_gelu_tanh": len(gelu_tanh),
        "vision_gelu_exact": len(gelu_exact),
        "vision_deepstack_mergers": len(visual.deepstack_merger_list)
        if hasattr(visual, "deepstack_merger_list")
        else 0,
    }
    expected = {
        "vision_blocks": QWEN35_VISION_BLOCKS,
        "vision_attentions": QWEN35_VISION_ATTENTIONS,
        "vision_linears": QWEN35_VISION_LINEARS,
        "vision_layer_norms": QWEN35_VISION_LAYER_NORMS,
        "vision_gelu_tanh": QWEN35_VISION_GELU_TANH,
        "vision_gelu_exact": QWEN35_VISION_GELU_EXACT,
        "vision_deepstack_mergers": 0,
    }
    if strict and census != expected:
        raise RuntimeError(
            f"Qwen3.5 vision census mismatch: {census}, expected {expected}"
        )
    bad_norms = [
        module
        for module in layer_norms
        if tuple(module.normalized_shape) != (1152,) or float(module.eps) != 1e-6
    ]
    bad_tanh = [
        module
        for module in gelu_tanh
        if module.__class__.__name__ != "GELUTanh"
    ]
    bad_exact = [
        module
        for module in gelu_exact
        if not isinstance(module, torch.nn.GELU) or module.approximate != "none"
    ]
    if strict and (bad_norms or bad_tanh or bad_exact):
        raise RuntimeError(
            "Qwen3.5 native row-local ViT operator contract changed: "
            f"norms={len(bad_norms)}, tanh_gelu={len(bad_tanh)}, "
            f"exact_gelu={len(bad_exact)}"
        )

    # vLLM's training-aligned RoPE computes inv_freq on CPU in FP32 and then
    # materializes the cos/sin cache on the active model device in BF16.
    # Reproduce those exact tensor operations without instantiating a vLLM
    # engine-owned CustomOp.
    ensure_qwen_vllm_vision_cos_sin_cache(
        visual,
        target_device=visual.pos_embed.weight.device,
    )

    for linear in linears:
        linear.forward = MethodType(_vision_linear_forward, linear)
        linear._qwen35_invariant_vision_linear = True
    visual.patch_embed.forward = MethodType(
        _patch_embed_forward, visual.patch_embed
    )
    visual.patch_embed._qwen35_vllm_patch_embed = True
    for attention in attentions:
        attention.forward = MethodType(_vision_attention_forward, attention)
        attention._qwen35_vllm_vision_attention = True
    visual.forward = MethodType(_vision_forward, visual)
    visual._qwen35_vllm_vision_frontend = True
    model._qwen35_invariant_vision_patch_stats = census
    return census


VllmVisionLinear = _VllmVisionLinear

__all__ = [
    "QWEN35_VISION_ATTENTIONS",
    "QWEN35_VISION_BLOCKS",
    "QWEN35_VISION_LINEARS",
    "QWEN35_VISION_LAYER_NORMS",
    "VllmVisionLinear",
    "build_qwen_vllm_vision_cos_sin_cache",
    "ensure_qwen_vllm_vision_cos_sin_cache",
    "install_qwen35_vllm_vision_frontend",
]
