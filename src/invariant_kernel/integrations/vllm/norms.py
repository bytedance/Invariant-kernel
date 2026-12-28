# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Gemma 4 weightless RMSNorm state owned by the vLLM plugin."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def _promote_weight_to_nonpersistent_buffer(module: nn.Module) -> None:
    """Make an existing identity scale follow module device lifecycle.

    Public vLLM 0.28 stores ``RMSNorm(has_weight=False).weight`` as a plain
    tensor.  A plain tensor is absent from both the Parameter inventory and the
    buffer lifecycle, so model device moves and level-2 sleep/wake can leave it
    on the wrong device or restore zeroed storage.  The target checkpoint does
    not own this identity scale, so it must be a non-persistent buffer rather
    than a Parameter or state-dict entry.
    """

    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor):
        raise TypeError("weightless RMSNorm must expose a Tensor identity scale")
    if isinstance(weight, nn.Parameter):
        raise TypeError("weightless RMSNorm identity scale must not be a Parameter")

    delattr(module, "weight")
    module.register_buffer("weight", weight, persistent=False)


def make_gemma4_weightless_rms_norm(
    hidden_size: int,
    *,
    eps: float,
    dtype: torch.dtype | None = None,
) -> Any:
    """Construct vLLM RMSNorm with plugin-local lifecycle-safe identity state."""

    from vllm.model_executor.layers.layernorm import RMSNorm

    norm = RMSNorm(
        hidden_size,
        eps=eps,
        dtype=dtype,
        has_weight=False,
    )
    _promote_weight_to_nonpersistent_buffer(norm)
    return norm


def apply_gemma4_rms_norm(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Apply RMSNorm without exposing its user-Triton launch to Inductor.

    The operator boundary is candidate-scoped.  The ordinary vLLM path keeps
    the module's native dispatch and therefore remains untouched.
    """
    import vllm.envs as envs

    if not envs.VLLM_BATCH_INVARIANT:
        output = module(x)
        if not isinstance(output, torch.Tensor):
            raise RuntimeError("unfused Gemma 4 RMSNorm must return one Tensor")
        return output

    from .operators import gemma4_invariant_rms_norm

    pass_weight = bool(getattr(module, "pass_weight", True))
    weight = getattr(module, "weight", None) if pass_weight else None
    if isinstance(weight, nn.Parameter):
        weight = weight.data
    if weight is not None and not isinstance(weight, torch.Tensor):
        raise TypeError("Gemma 4 RMSNorm weight must be a Tensor or None")
    eps = float(getattr(module, "variance_epsilon"))
    return gemma4_invariant_rms_norm(x, weight, eps)


__all__ = ["apply_gemma4_rms_norm", "make_gemma4_weightless_rms_norm"]
