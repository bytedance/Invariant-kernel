# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared frozen-vision attention selection for HF/FSDP and native vLLM.

The named Transformers interface changes only the vision config. It does not
replace the global SDPA implementation or the text attention backend.
"""

import torch

VISION_ATTENTION = "batch_invariant_gemma4_vision_fa4"
# Bound transient encoder/patch-embedding workspace on co-batched videos.
# A complete ordinary 45-frame video fits in one call.
VISION_FRAME_CHUNK = 64


def vision_key_lengths(*, batch_size, q_length, kv_length, q_offset, kv_offset,
                       mask_function, attention_mask, device,
                       allow_is_bidirectional_skip, use_vmap, **kwargs):
    """Translate a validated right-padding mask once, outside encoder capture.

    The encoder passes this compact mask unchanged to all 27 attention layers.
    A dense/custom or causal mask is deliberately not interpreted as lengths.
    """
    from transformers.masking_utils import bidirectional_mask_function

    if (q_length != kv_length or q_offset != 0 or kv_offset != 0
            or mask_function is not bidirectional_mask_function
            or not allow_is_bidirectional_skip or use_vmap):
        raise ValueError("Gemma 4 vision FA4 requires noncausal self-attention")
    if attention_mask is None:
        return torch.full((batch_size,), kv_length, device=device, dtype=torch.int32)
    if attention_mask.dtype != torch.bool or attention_mask.shape != (batch_size, kv_length):
        raise ValueError("Gemma 4 vision FA4 requires a 2D boolean patch mask")
    lengths = attention_mask.sum(-1, dtype=torch.int32)
    expected = torch.arange(kv_length, device=device)[None, :] < lengths[:, None]
    if not bool((attention_mask == expected).all() & (lengths > 0).all()):
        raise ValueError("Gemma 4 vision FA4 supports nonempty right-padded frames only")
    return lengths


def vision_attention(module, query, key, value, attention_mask,
                     dropout=0.0, scaling=None, is_causal=None, **kwargs):
    from invariant_kernel.kernels.gemma4.vision.attention import vision_attention_forward

    if dropout != 0.0 or scaling != 1.0 or is_causal or module.is_causal:
        raise ValueError("Gemma 4 vision FA4 requires dropout=0, scale=1, noncausal attention")
    if kwargs.get("output_attentions", False):
        raise ValueError("Gemma 4 vision FA4 does not materialize attention weights")
    if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 1:
        raise ValueError("Gemma 4 vision FA4 requires its registered key-length mask")
    return vision_attention_forward(query, key, value, attention_mask), None


def install_vision_attention(tower, *, strict=True):
    """Bind the same pinned provider during construction in both engines."""
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    # Resolve the pinned implementation before any model forward/graph capture.
    from invariant_kernel.kernels.gemma4.vision.attention import vision_attention_forward  # noqa: F401

    attentions = [m for m in tower.modules() if type(m).__name__ == "Gemma4VisionAttention"]
    if strict and len(attentions) != 27:
        raise RuntimeError(f"Gemma 4 vision FA4 expected 27 attention layers, found {len(attentions)}")
    for attention in attentions:
        if (attention.head_dim != 72 or attention.num_key_value_groups != 1
                or attention.config.num_attention_heads != 16
                or attention.scaling != 1.0 or attention.attention_dropout != 0.0
                or attention.is_causal):
            raise RuntimeError("Gemma 4 vision FA4 configuration is outside the supported contract")
    ALL_ATTENTION_FUNCTIONS.register(VISION_ATTENTION, vision_attention)
    ALL_MASK_ATTENTION_FUNCTIONS.register(VISION_ATTENTION, vision_key_lengths)
    for module in tower.modules():
        if hasattr(module, "config"):
            module.config._attn_implementation = VISION_ATTENTION
    return len(attentions)
