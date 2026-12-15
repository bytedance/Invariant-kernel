# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Explicit, process-wide direct RoPE selection at the existing HF hook.

The original invariant adapter remains the fallback and owns reconstruction of
FP32 rotary buffers. This installer changes neither model methods nor Parameters.
Training/FSDP and rollout admission remain separate from leaf-kernel evidence.
"""
from __future__ import annotations
from invariant_kernel.kernels.common.arch import is_sm100

import torch

from . import invariant_rope
from ._installation import modules_before_fsdp


_DIRECT_ROPE_SELECTED = False


def _load_direct_rope_api():
    from invariant_kernel.kernels.gemma4.rope.direct import gemma4_rope_direct
    return gemma4_rope_direct


def gemma4_direct_rope_is_selected() -> bool:
    """Whether this process has opted in, including after an external overwrite.

The prepare entry must reject a later disabled request while this is true.
This state is deliberately not an assertion that the live HF hook is intact;
``gemma4_direct_rope_route_is_active`` inspects that independently.
"""
    return _DIRECT_ROPE_SELECTED


def gemma4_direct_rope_route_is_active() -> bool:
    from transformers.models.gemma4 import modeling_gemma4
    return modeling_gemma4.apply_rotary_pos_emb is _gemma4_direct_apply_rotary_pos_emb


def _supports_direct(x, cos, sin, unsqueeze_dim):
    return (
        type(x) is torch.Tensor and type(cos) is torch.Tensor and type(sin) is torch.Tensor
        and x.is_cuda and x.dtype is torch.bfloat16 and x.ndim == 4
        and (x.shape[-2], x.shape[-1]) in ((16, 256), (8, 256), (16, 512), (2, 512))
        and unsqueeze_dim == 2
        and cos.ndim == 3
        and cos.shape[0] in (1, x.shape[0])
        and cos.shape[1] == x.shape[1]
        and cos.shape[2] == x.shape[-1]
        and sin.shape == cos.shape
        and cos.dtype is x.dtype and sin.dtype is x.dtype
        and cos.device == x.device and sin.device == x.device
        and is_sm100(x.device)
    )


def _gemma4_direct_apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=1):
    if _supports_direct(x, cos, sin, unsqueeze_dim):
        if (
            type(x) is torch.Tensor
            and type(cos) is torch.Tensor
            and type(sin) is torch.Tensor
            and cos.shape[0] == 1
            and x.shape[0] > 1
        ):
            cos = cos.expand(x.shape[0], -1, -1)
            sin = sin.expand(x.shape[0], -1, -1)
        return _load_direct_rope_api()(x, cos, sin)
    return invariant_rope._gemma4_invariant_apply_rotary_pos_emb(
        x, cos, sin, unsqueeze_dim=unsqueeze_dim,
    )


def install_gemma4_direct_rope(model: torch.nn.Module | None = None, *, strict: bool = False):
    """Opt in after/beside the existing invariant hook, before FSDP wrapping.

Selection is process-wide because Transformers resolves one module-global
callable. Availability failure is never silently ignored, even with relaxed
model-count validation. Repeated installation preserves the existing canonical
buffer guards and returns counts for the actual selected callable.
"""
    global _DIRECT_ROPE_SELECTED
    if model is not None:
        modules_before_fsdp(model, "install Gemma direct RoPE")
    try:
        _load_direct_rope_api()
    except ImportError as exc:
        raise RuntimeError("Gemma direct RoPE explicitly requested but provider is unavailable") from exc
    was_active = gemma4_direct_rope_route_is_active()
    stats = invariant_rope.install_gemma4_invariant_rope(model, strict=strict)
    if not (stats["installed_rope_callable"] or stats["already_installed_rope_callable"]):
        raise RuntimeError("Gemma direct RoPE requires the existing invariant fallback")
    from transformers.models.gemma4 import modeling_gemma4
    modeling_gemma4.apply_rotary_pos_emb = _gemma4_direct_apply_rotary_pos_emb
    _DIRECT_ROPE_SELECTED = True
    return {
        **stats,
        "installed_direct_rope_callable": int(not was_active),
        "already_installed_direct_rope_callable": int(was_active),
        "direct_rope_process_wide": 1,
        "direct_rope_route_active": int(gemma4_direct_rope_route_is_active()),
    }


__all__ = ["install_gemma4_direct_rope", "gemma4_direct_rope_is_selected",
           "gemma4_direct_rope_route_is_active"]
