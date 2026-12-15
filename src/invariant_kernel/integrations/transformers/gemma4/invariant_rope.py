# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Training adapter for the rollout-qualified shared Gemma 4 RoPE."""

from __future__ import annotations

from collections.abc import Callable
from types import MethodType
from typing import Any

import torch

_ORIGINAL_APPLY_ROTARY: Callable[..., torch.Tensor] | None = None
GEMMA4_TEXT_ROTARY_COUNT = 1


def _load_shared_rope_api() -> Callable[..., torch.Tensor]:
    from invariant_kernel.kernels.gemma4.rope.rope import gemma4_rope_apply
    return gemma4_rope_apply


class _InvariantRoPE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        value: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        shared_apply = _load_shared_rope_api()
        batch, tokens, heads, head_dim = value.shape
        value_3d = value.reshape(batch * tokens, heads, head_dim).contiguous()
        # HF duplicates each half-frequency across the full head dimension and
        # may broadcast a single batch row across all batch items; the rollout
        # cache stores one cos half followed by one sin half.
        cos_batch = cos.shape[0]
        cache = torch.cat(
            (cos[..., : head_dim // 2], sin[..., : head_dim // 2]), dim=-1
        ).reshape(cos_batch * tokens, head_dim).contiguous()
        if cos_batch == 1 and batch > 1:
            positions = torch.arange(tokens, device=value.device, dtype=torch.int64).repeat(batch)
        else:
            positions = torch.arange(batch * tokens, device=value.device, dtype=torch.int64)
        output = shared_apply(value_3d, positions, cache)
        ctx.save_for_backward(positions, cache)
        ctx.input_shape = value.shape
        return output.view(value.shape)

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, None, None]:
        positions, cache = ctx.saved_tensors
        shared_apply = _load_shared_rope_api()
        grad_3d = grad_output.reshape(
            -1, grad_output.shape[-2], grad_output.shape[-1]
        ).contiguous()
        grad_input = shared_apply(grad_3d, positions, cache, inverse=True)
        return grad_input.view(ctx.input_shape), None, None


def _gemma4_invariant_apply_rotary_pos_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> torch.Tensor:
    if (
        x.is_cuda
        and x.dtype is torch.bfloat16
        and x.ndim == 4
        and x.shape[-1] in (256, 512)
        and unsqueeze_dim == 2
        and cos.ndim == 3
        and cos.shape[0] in (1, x.shape[0])
        and cos.shape[1] == x.shape[1]
        and cos.shape[2] == x.shape[-1]
        and sin.shape == cos.shape
    ):
        return _InvariantRoPE.apply(x, cos, sin)
    if _ORIGINAL_APPLY_ROTARY is None:
        raise RuntimeError("Gemma 4 original RoPE callable was not retained")
    return _ORIGINAL_APPLY_ROTARY(x, cos, sin, unsqueeze_dim=unsqueeze_dim)


def _restore_text_rotary_fp32_buffers(module: torch.nn.Module) -> None:
    """Rebuild text RoPE state after lossy whole-model dtype transitions.

    Gemma4TextRotaryEmbedding computes frequencies in FP32, but its
    non-persistent inverse-frequency buffers still participate in ``Module._apply``.
    Once a BF16 lifecycle move rounds those constants, the forward's later
    ``.float()`` cannot recover the official checkpoint arithmetic.  Recreate
    every concrete layer-type buffer with the same CPU/FP32 initialization
    order as Transformers, then transfer it to the current execution device.
    """
    layer_types = getattr(module, "layer_types", None)
    rope_init_fns = getattr(module, "rope_init_fns", None)
    rope_types = getattr(module, "rope_type", None)
    config = getattr(module, "config", None)
    if (
        not isinstance(layer_types, (set, list, tuple))
        or not isinstance(rope_init_fns, dict)
        or config is None
    ):
        raise RuntimeError(
            "Gemma 4 text rotary module does not expose the qualified "
            "layer-type/config reconstruction contract"
        )

    per_layer_config = getattr(config, "per_layer_config", None)
    rebuilt = 0
    for layer_type in sorted(set(layer_types)):
        rope_init_fn = rope_init_fns.get(layer_type)
        inv_freq = getattr(module, f"{layer_type}_inv_freq", None)
        if rope_init_fn is None or not isinstance(inv_freq, torch.Tensor):
            continue
        kwargs: dict[str, Any] = {
            "device": torch.device("cpu"),
            "layer_type": layer_type,
        }
        rope_config = None
        if per_layer_config is not None:
            try:
                rope_config = per_layer_config[layer_type]
            except (KeyError, TypeError, IndexError):
                rope_config = None
        if rope_config is None:
            rope_config = config
            rope_type = (
                None if not isinstance(rope_types, dict) else rope_types.get(layer_type)
            )
            if layer_type == "full_attention" and rope_type == "proportional":
                kwargs["head_dim_key"] = "global_head_dim"
        canonical, attention_scaling = rope_init_fn(rope_config, **kwargs)
        canonical = canonical.float().to(device=inv_freq.device)
        setattr(module, f"{layer_type}_inv_freq", canonical)
        setattr(module, f"{layer_type}_original_inv_freq", canonical.clone())
        setattr(module, f"{layer_type}_attention_scaling", attention_scaling)
        rebuilt += 1
    if rebuilt == 0:
        raise RuntimeError("Gemma 4 text rotary reconstruction found no concrete buffers")


def _text_rotary_fp32_apply(self, fn, recurse=True):
    """Preserve canonical FP32 text-RoPE buffers across FSDP lifecycle moves."""
    result = self._gemma4_original_apply(fn, recurse=recurse)
    _restore_text_rotary_fp32_buffers(self)
    return result


def install_gemma4_invariant_rope(
    model: torch.nn.Module | None = None,
    *,
    strict: bool = False,
) -> dict[str, int]:
    """Patch only target text-head shapes; vision/multidimensional RoPE falls back."""
    global _ORIGINAL_APPLY_ROTARY
    try:
        _load_shared_rope_api()
    except ImportError as exc:
        if strict:
            raise RuntimeError(
                "Gemma 4 invariant training requires shared RoPE provider"
            ) from exc
        return {
            "installed_rope_callable": 0,
            "already_installed_rope_callable": 0,
            "target_text_rotaries": 0,
            "installed_text_rotary_guards": 0,
            "already_installed_text_rotary_guards": 0,
        }

    from transformers.models.gemma4 import modeling_gemma4

    installed_callable = 0
    already_installed_callable = 0
    if modeling_gemma4.apply_rotary_pos_emb is _gemma4_invariant_apply_rotary_pos_emb:
        already_installed_callable = 1
    else:
        if _ORIGINAL_APPLY_ROTARY is None:
            _ORIGINAL_APPLY_ROTARY = modeling_gemma4.apply_rotary_pos_emb
        modeling_gemma4.apply_rotary_pos_emb = _gemma4_invariant_apply_rotary_pos_emb
        installed_callable = 1

    rotaries = [] if model is None else [
        module
        for module in model.modules()
        if module.__class__.__name__ == "Gemma4TextRotaryEmbedding"
    ]
    if strict and model is not None and len(rotaries) != GEMMA4_TEXT_ROTARY_COUNT:
        raise RuntimeError(
            "Gemma 4 invariant text-RoPE graph mismatch for the qualified "
            f"26B-A4B checkpoint: rotaries={len(rotaries)}"
        )

    installed_guards = 0
    already_installed_guards = 0
    for module in rotaries:
        if getattr(module, "_gemma4_text_rotary_fp32_installed", False):
            already_installed_guards += 1
            continue
        module._gemma4_original_apply = module._apply
        module._apply = MethodType(_text_rotary_fp32_apply, module)
        _restore_text_rotary_fp32_buffers(module)
        module._gemma4_text_rotary_fp32_installed = True
        installed_guards += 1

    return {
        "installed_rope_callable": installed_callable,
        "already_installed_rope_callable": already_installed_callable,
        "target_text_rotaries": len(rotaries),
        "installed_text_rotary_guards": installed_guards,
        "already_installed_text_rotary_guards": already_installed_guards,
    }


__all__ = ["install_gemma4_invariant_rope"]
