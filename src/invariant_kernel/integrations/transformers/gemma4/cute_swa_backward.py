# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Explicit SWA backward opt-in with the existing HF forward intact.

This process-wide installer must run before model execution/capture. Aggregate
preparation must check ownership before modifying any model bindings. The
inherited backward handles sequences below 16 and unsupported routes.
"""
from __future__ import annotations

import torch
from pathlib import Path
from types import FunctionType

from . import invariant_attention
from ._installation import modules_before_fsdp


_original_backward = invariant_attention._InvariantFrontierAttention.backward
_original_forward = invariant_attention._InvariantFrontierAttention.forward


def _eligible(ctx, grad_output):
    # Do not inspect saved_tensors here. Non-reentrant checkpoint hooks allow
    # each saved value to be unpacked once; fallback must delegate that unpack.
    return (
        ctx.causal and ctx.slide_size == 1024 and ctx.scale == 1.0
        and ctx.softmax_exp2 and ctx.sequence_length >= 16
        and ctx.output_layout_bnhd
        and type(grad_output) is torch.Tensor and grad_output.is_cuda
        and grad_output.dtype == torch.bfloat16 and grad_output.ndim == 4
        and tuple(grad_output.shape[1:]) == (ctx.sequence_length, 16, 256)
    )


def _cute_swa_backward(ctx, grad_output):
    if not _eligible(ctx, grad_output):
        return _original_backward(ctx, grad_output)
    # The unchanged SWA forward already validates the Q/K/V ABI. This is the
    # only unpack in this branch, including under activation checkpointing.
    query, key, value, output, lse = ctx.saved_tensors
    from invariant_kernel.kernels.gemma4.swa.backward_cute import (
        gemma4_swa_backward_cute,
    )

    gradients = gemma4_swa_backward_cute(
        query, key, value, output, lse, grad_output.transpose(1, 2),
    )
    # Match the original first-order backward: compute all three gradients,
    # and let autograd discard inputs whose needs_input_grad flag is false.
    return gradients[0], gradients[1], gradients[2], None, None


def validate_gemma4_cute_swa_backward(
    model: torch.nn.Module | None = None, *, enabled: bool = True,
) -> None:
    """Check process ownership without changing methods or tensor state.

    Capturing an already overridden method during import must not make it an
    accepted fallback. Runtime manifests independently bind the file contents;
    these checks establish the original Python method's ownership and origin.
    """
    if type(enabled) is not bool:
        raise TypeError("Gemma CuTe SWA backward selection must be a bool")
    source = Path(invariant_attention.__file__).resolve()
    for name, original in (("forward", _original_forward),
                           ("backward", _original_backward)):
        if (type(original) is not FunctionType
                or original.__module__ != invariant_attention.__name__
                or original.__qualname__ != f"_InvariantFrontierAttention.{name}"
                or Path(original.__code__.co_filename).resolve() != source):
            raise RuntimeError(f"Gemma attention {name} had an incompatible override before import")
    if enabled and model is not None:
        modules_before_fsdp(model, "install Gemma CuTe SWA backward")
    owner = invariant_attention._InvariantFrontierAttention
    if owner.forward is not _original_forward:
        raise RuntimeError("Gemma attention forward has an incompatible override")
    if not enabled:
        if owner.backward is not _original_backward:
            raise RuntimeError("Gemma optimized attention backward is process-wide; use a fresh process for the current route")
        return
    if owner.backward is not _original_backward and owner.backward is not _cute_swa_backward:
        raise RuntimeError("Gemma attention backward has an incompatible override")


def install_gemma4_cute_swa_backward(model: torch.nn.Module | None = None):
    """Install before FSDP wrapping, preserving Parameters and forward identity."""
    validate_gemma4_cute_swa_backward(model)
    owner = invariant_attention._InvariantFrontierAttention
    if owner.backward is _cute_swa_backward:
        return {"installed": 0, "already_installed": 1}
    owner.backward = staticmethod(_cute_swa_backward)
    return {"installed": 1, "already_installed": 0}


__all__ = ["install_gemma4_cute_swa_backward", "validate_gemma4_cute_swa_backward"]
