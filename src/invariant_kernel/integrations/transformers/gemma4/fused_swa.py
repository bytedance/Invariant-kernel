# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Explicit causal SWA opt-in retaining the existing HF attention autograd edge."""

from __future__ import annotations

from typing import Any

import torch

from . import invariant_attention


_original_shared_attention_api = invariant_attention._load_shared_attention_api


def gemma4_swa_training_forward(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any
) -> tuple[torch.Tensor, torch.Tensor, Any]:
    """Select fusion only for its causal contiguous envelope.

    A supplied workspace or single query retains the existing provider,
    including its validation. No backward, Parameters, or saved tensor layout
    changes here. Call through the existing HF autograd adapter when gradients
    are required.
    """
    from invariant_kernel.kernels.gemma4.swa.triton import (
        gemma4_swa_contiguous_forward,
    )

    causal = (
        q.ndim == 4
        and q.shape[2] >= 2
        and kwargs.get("workspace") is None
        and kwargs.get("scale", 1.0) == 1.0
    )
    if not causal:
        return gemma4_swa_contiguous_forward(q, k, v, **kwargs)
    from invariant_kernel.kernels.gemma4.swa.fused import (
        gemma4_swa_contiguous_fused_forward,
    )

    fused_kwargs = {key: value for key, value in kwargs.items() if key != "workspace"}
    return gemma4_swa_contiguous_fused_forward(q, k, v, **fused_kwargs)


def _fused_shared_attention_api():
    _, full_forward, backward_owner = _original_shared_attention_api()
    return gemma4_swa_training_forward, full_forward, backward_owner


def install_gemma4_fused_swa() -> dict[str, int]:
    """Opt in process-wide before model execution or CUDA Graph capture.

    The shared Gemma HF attention frontend owns its provider loader at process
    scope. Replacing only that loader preserves the original forward wrapper,
    right-padding translation, full attention and backward.
    This function is never called automatically.
    """
    current = invariant_attention._load_shared_attention_api
    if current is _fused_shared_attention_api:
        return {"installed": 0, "already_installed": 1}
    if current is not _original_shared_attention_api:
        raise RuntimeError("Gemma attention provider loader has an incompatible override")
    invariant_attention._load_shared_attention_api = _fused_shared_attention_api
    return {"installed": 1, "already_installed": 0}


__all__ = ["gemma4_swa_training_forward", "install_gemma4_fused_swa"]
