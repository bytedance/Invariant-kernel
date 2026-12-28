# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared gradient-checkpointing helper for instance-patched decoder layers.

In ``transformers >= 5.23`` (including ``5.27.1``), ``GradientCheckpointingLayer``
moved checkpoint wrapping from ``__call__`` to ``__init_subclass__`` (patching
``cls.forward`` with ``forward_with_checkpointing`` while checking
``type(self).forward is forward_with_checkpointing``).

Assigning an instance-level ``layer.forward = MethodType(...)`` shadows
``cls.forward`` (and any dynamic ``FSDP<Layer>.forward`` created by FSDP2),
silently disabling activation checkpointing unless the instance wrapper invokes
``self._gradient_checkpointing_func`` itself. Conversely, stacking multiple
instance wrappers (e.g. VeOmni/HF row metadata around a fused decoder-layer
forward, or around a saved ``forward_with_checkpointing``) must neither
double-checkpoint nor drop row metadata during backward recomputation.

This module provides the single shared trampoline used by all instance-patched
decoder layers across ``integrations/transformers/`` and ``integrations/veomni/``:
- Keeps ``nn.Module.__call__`` hooks (such as FSDP2 all-gather/free) strictly
  outside the checkpoint boundary.
- Invokes ``self._gradient_checkpointing_func`` at most once per layer call,
  even when multiple wrappers are nested or after FSDP2 dynamic subclassing.
- Preserves ``functools.partial(..., **cleaned_kwargs)`` as the checkpointed
  callable so custom checkpoint hooks (e.g. QSA selective checkpointing
  inspecting ``function.keywords.get("hidden_states")``) work unchanged.
- Executes row-metadata ``ContextVar`` setup inside the checkpointed callable
  so both forward (Pass 1) and backward recomputation (Pass 2) observe active
  row metadata and active non-reentrant ``_CheckpointFrame`` hooks.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
import threading
import types
from typing import Any

import torch

_ACTIVE_CHECKPOINT_LAYERS = threading.local()


def _active_layer_ids() -> set[int]:
    ids: set[int] | None = getattr(_ACTIVE_CHECKPOINT_LAYERS, "ids", None)
    if ids is None:
        ids = set()
        _ACTIVE_CHECKPOINT_LAYERS.ids = ids
    return ids


def unwrap_gradient_checkpointing_forward(fn: Any) -> Any:
    """Strip ``transformers.modeling_layers`` ``forward_with_checkpointing`` wrappers.

    Preserves bound-method binding when ``fn`` is a ``types.MethodType``. Used
    when an instance-level wrapper saves the previous ``layer.forward`` and
    drives checkpointing via :func:`call_with_gradient_checkpointing` so a saved
    base-class ``forward_with_checkpointing`` cannot trigger double-checkpointing.
    """
    is_bound = isinstance(fn, types.MethodType)
    self_obj = fn.__self__ if is_bound else None
    func = fn.__func__ if is_bound else fn
    while (
        getattr(getattr(func, "__code__", None), "co_name", None)
        == "forward_with_checkpointing"
        and getattr(func, "__globals__", None) is not None
        and func.__globals__.get("__name__") == "transformers.modeling_layers"
        and hasattr(func, "__wrapped__")
    ):
        func = func.__wrapped__
    if is_bound:
        return types.MethodType(func, self_obj)
    return func


def _sanitize_checkpoint_kwargs(
    layer: torch.nn.Module,
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Mirror ``GradientCheckpointingLayer`` cache-kwarg stripping before checkpointing."""
    cleaned = kwargs
    copied = False
    if cleaned.get("use_cache"):
        cleaned = dict(cleaned)
        copied = True
        cleaned["use_cache"] = False
    if not getattr(layer, "_can_checkpoint_with_cache", False):
        if cleaned.get("cache") is not None:
            if not copied:
                cleaned = dict(cleaned)
                copied = True
            cleaned["cache"] = None
        if cleaned.get("layer_past") is not None:
            if not copied:
                cleaned = dict(cleaned)
                copied = True
            cleaned["layer_past"] = None
    return cleaned


def _checkpoint_body_trampoline(
    layer: torch.nn.Module,
    body_fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Execute ``body_fn`` while suppressing nested checkpointing for ``layer``."""
    layer_id = id(layer)
    active = _active_layer_ids()
    active.add(layer_id)
    try:
        return body_fn(layer, *args, **kwargs)
    finally:
        active.discard(layer_id)


def call_with_gradient_checkpointing(
    layer: torch.nn.Module,
    body_fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Invoke ``body_fn(layer, *args, **kwargs)`` honoring ``GradientCheckpointingLayer``."""
    active = _active_layer_ids()
    if (
        id(layer) not in active
        and getattr(layer, "gradient_checkpointing", False)
        and layer.training
        and torch.is_grad_enabled()
    ):
        ckpt_fn = getattr(layer, "_gradient_checkpointing_func", None)
        if ckpt_fn is not None:
            cleaned_kwargs = _sanitize_checkpoint_kwargs(layer, kwargs)
            return ckpt_fn(
                partial(_checkpoint_body_trampoline, layer, body_fn, **cleaned_kwargs),
                *args,
            )
    return body_fn(layer, *args, **kwargs)


__all__ = [
    "call_with_gradient_checkpointing",
    "unwrap_gradient_checkpointing_forward",
]
