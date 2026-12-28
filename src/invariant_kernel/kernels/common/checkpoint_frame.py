# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared PyTorch ``torch.utils.checkpoint`` Pass-1 / Pass-2 phase & frame detector.

Strictly acyclic ``kernels/common/`` utility shared across kernels
(``deepseek_v41/router_rope.py``, ``glm5/sparse_mla.py``, ``common/moe/ep_all2all.py``)
and HF/VeOmni model wrappers (``integrations/transformers/glm5/modeling.py``):

- :func:`active_checkpoint_frame`: inspect the top saved-tensor hook to return
  ``(mode, frame)`` where ``mode == 0`` outside non-reentrant activation checkpointing,
  ``mode == 1`` during Pass 1 (``_checkpoint_hook``), and ``mode == 2`` during Pass 2
  recomputation (``_recomputation_hook``), together with the underlying
  ``_CheckpointFrame`` object (for weak-keyed Pass-1 -> Pass-2 metadata reuse).
- :func:`detect_checkpoint_phase`: return ``0`` (normal forward), ``1`` (checkpoint Pass 1),
  or ``2`` (recomputation Pass 2, optionally including reentrant backward graph tasks).

Zero environment variables are read or mutated inside this module (Decision 0011).
"""

from __future__ import annotations

import inspect
from typing import Any
import weakref

import torch


def active_checkpoint_frame() -> tuple[int, Any | None]:
    """Return ``(mode, frame)`` for active non-reentrant ``torch.utils.checkpoint``.

    Returns:
        ``(1, frame)`` during Pass 1 (``_checkpoint_hook``), ``(2, frame)`` during
        Pass 2 recomputation (``_recomputation_hook``), or ``(0, None)`` outside
        non-reentrant activation checkpointing.
    """
    try:
        hooks = torch._C._autograd._top_saved_tensors_default_hooks(True)  # type: ignore[attr-defined]
    except Exception:
        return 0, None
    if not hooks or hooks[0] is None:
        return 0, None
    pack_hook = hooks[0]
    if getattr(pack_hook, "__module__", "") != "torch.utils.checkpoint":
        return 0, None
    qn = getattr(pack_hook, "__qualname__", "")
    if "_checkpoint_hook" in qn:
        mode = 1
    elif "_recomputation_hook" in qn:
        mode = 2
    else:
        return 0, None
    try:
        from torch.utils.checkpoint import _CheckpointFrame
    except Exception:
        return mode, None
    fn = inspect.unwrap(pack_hook)
    for cell in getattr(fn, "__closure__", None) or ():
        try:
            val = cell.cell_contents
        except ValueError:
            continue
        if isinstance(val, _CheckpointFrame):
            return mode, val
        if isinstance(val, weakref.ReferenceType):
            obj = val()
            if isinstance(obj, _CheckpointFrame):
                return mode, obj
    return mode, None


def detect_checkpoint_phase(*, include_reentrant_graph_task: bool = True) -> int:
    """Detect PyTorch activation-checkpointing phase without environment switches.

    Returns:
        ``0``: normal forward (outside activation checkpointing).
        ``1``: non-reentrant checkpoint Pass 1 (``_checkpoint_hook``).
        ``2``: checkpoint recomputation Pass 2 (``_recomputation_hook``, or an active
        reentrant autograd backward graph task when ``include_reentrant_graph_task=True``).
    """
    try:
        hooks = torch._C._autograd._top_saved_tensors_default_hooks(True)  # type: ignore[attr-defined]
    except Exception:
        hooks = None
    if hooks is not None:
        pack_hook = hooks[0]
        if getattr(pack_hook, "__module__", "") == "torch.utils.checkpoint":
            qn = getattr(pack_hook, "__qualname__", "")
            if "_checkpoint_hook" in qn:
                return 1
            if "_recomputation_hook" in qn:
                return 2
        return 0
    if include_reentrant_graph_task:
        try:
            if torch._C._current_graph_task_id() != -1:  # type: ignore[attr-defined]
                return 2
        except Exception:
            pass
    return 0


__all__ = [
    "active_checkpoint_frame",
    "detect_checkpoint_phase",
]
