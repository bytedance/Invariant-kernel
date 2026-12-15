# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared vLLM engine aux-stream resolution and 2-stream overlap helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterable
import os
from typing import Any, TypeVar

import torch

_MainT = TypeVar("_MainT")
_AuxT = TypeVar("_AuxT")


def resolve_aux_stream(
    hidden_states: torch.Tensor,
    *,
    default_threshold: int | None = None,
) -> torch.cuda.Stream | None:
    """Resolve vLLM's engine-owned aux stream eagerly (CUDA Graph capture safe).

    When ``default_threshold`` is ``None`` (default), enforces vLLM's native
    ``envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD`` (``256``). Callers with
    a model-specific measured envelope (e.g. Qwen3.5's ``512``) may pass
    ``default_threshold`` while still deferring to an explicit engine setting.
    """
    if not hidden_states.is_cuda or int(hidden_states.shape[0]) == 0:
        return None
    from vllm import envs
    from vllm.utils.torch_utils import aux_stream

    if getattr(envs, "VLLM_DISABLE_SHARED_EXPERTS_STREAM", False):
        return None
    # Eagerly resolve the engine-owned stream even for large warmup batches so
    # stream creation is never deferred into a later small-batch CUDA Graph capture.
    stream = aux_stream()
    if default_threshold is None:
        threshold = int(getattr(envs, "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD", 256))
    else:
        threshold = (
            int(envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD)
            if "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD" in os.environ
            else int(default_threshold)
        )
    if int(hidden_states.shape[0]) > threshold:
        return None
    return stream


def run_on_aux_stream(
    trigger_tensor: torch.Tensor,
    *,
    main_fn: Callable[[], _MainT],
    aux_fn: Callable[[], _AuxT],
    aux_inputs: Iterable[torch.Tensor],
    clone_aux_outputs: bool = False,
    default_threshold: int | None = None,
) -> tuple[_MainT, _AuxT]:
    """Overlap ``aux_fn`` on vLLM's aux stream against ``main_fn`` on current stream.

    Maintains CUDA Graph capture/replay lifetime safety via ``wait_stream`` and
    ``record_stream`` on all cross-stream tensors. When ``clone_aux_outputs``
    is True, returned aux tensors are cloned onto the current stream so no
    aux-stream-owned storage escapes PIECEWISE CUDA Graph / Inductor boundaries.
    """
    s_aux = resolve_aux_stream(trigger_tensor, default_threshold=default_threshold)
    if s_aux is not None and s_aux.device == trigger_tensor.device:
        cur = torch.cuda.current_stream(trigger_tensor.device)
        s_aux.wait_stream(cur)
        for tensor in aux_inputs:
            tensor.record_stream(s_aux)
        aux_out: Any = None
        try:
            with torch.cuda.stream(s_aux):
                aux_out = aux_fn()
            main_out = main_fn()
        finally:
            cur.wait_stream(s_aux)
        if isinstance(aux_out, torch.Tensor):
            aux_out.record_stream(cur)
            if clone_aux_outputs:
                aux_out = aux_out.clone()
        elif isinstance(aux_out, tuple):
            for tensor in aux_out:
                if isinstance(tensor, torch.Tensor):
                    tensor.record_stream(cur)
            if clone_aux_outputs:
                aux_out = tuple(
                    tensor.clone() if isinstance(tensor, torch.Tensor) else tensor
                    for tensor in aux_out
                )
        return main_out, aux_out

    main_out = main_fn()
    aux_out = aux_fn()
    return main_out, aux_out


def qwen35_shared_expert_stream(hidden_states: torch.Tensor) -> torch.cuda.Stream | None:
    """Reuse vLLM's shared-expert stream with the measured Qwen3.5 512-token envelope."""
    return resolve_aux_stream(hidden_states, default_threshold=512)


__all__ = [
    "qwen35_shared_expert_stream",
    "resolve_aux_stream",
    "run_on_aux_stream",
]
