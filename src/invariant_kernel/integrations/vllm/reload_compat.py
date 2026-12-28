# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Compatibility guards for vLLM >= 0.35 ``layerwise`` weight reloading.

When ``cpu_offload_gb > 0`` (e.g. Qwen3.8 / Qwen4-35B CPU-offloaded PLE
``ngram_embedding``), ``VLLM_RELOAD_MODE=auto`` selects vLLM's ``layerwise``
reloader instead of ``direct`` reload. Under VeRL's ``BucketedWeightReceiver``,
incoming GPU tensors are views into a single reused 2048 MB IPC transfer buffer
that is overwritten by the next bucket and freed before ``finish_reload()``.

Upstream ``layerwise.make_online_process_loader`` appends ``(param_name, bound_args)``
to ``info.loaded_weights`` without cloning. Any layer that does not immediately
flush inside ``online_process_loader`` (multi-tensor layers split across buckets,
padded layers, or deferred attention layers finalized in ``finish_reload``)
otherwise retains dangling/overwritten views into the IPC bucket buffer and
corrupts live model weights on reload.

This module wraps ``make_online_process_loader`` idempotently so ONLY tensors
retained in ``info.loaded_weights`` after ``orig_loader(...)`` returns (i.e. not
immediately flushed and reset by ``_layerwise_process``) are detached & cloned.
Single-tensor layers flush immediately with zero clones and zero extra HBM.
"""

from __future__ import annotations

from functools import wraps
from typing import Any

import torch


def _clone_deferred_value(val: Any) -> Any:
    """Detach and clone non-meta tensors (preserving custom Python attributes)."""
    if isinstance(val, torch.Tensor):
        if val.is_meta:
            return val
        cloned = val.detach().clone()
        if val.__dict__:
            cloned.__dict__.update(val.__dict__)
        return cloned
    if isinstance(val, tuple):
        new_items = tuple(_clone_deferred_value(item) for item in val)
        return val if all(a is b for a, b in zip(new_items, val)) else new_items
    if isinstance(val, list):
        new_items = [_clone_deferred_value(item) for item in val]
        return val if all(a is b for a, b in zip(new_items, val)) else new_items
    if isinstance(val, dict):
        changed = False
        new_dict: dict[Any, Any] = {}
        for k, v in val.items():
            nv = _clone_deferred_value(v)
            if nv is not v:
                changed = True
            new_dict[k] = nv
        return new_dict if changed else val
    return val


def patch_vllm_layerwise_reload_module(layerwise_mod: Any) -> bool:
    """Idempotently patch ``vllm.model_executor.model_loader.reload.layerwise``."""
    orig_make = getattr(layerwise_mod, "make_online_process_loader", None)
    if orig_make is None:
        return False
    if getattr(orig_make, "_batch_invariant_deferred_clone_patched", False):
        return True

    @wraps(orig_make)
    def _make_online_process_loader(
        layer: torch.nn.Module, param_name: str
    ) -> Any:
        orig_loader = orig_make(layer, param_name)

        # Keep exact __name__ == "online_process_loader" and __wrapped__ chain so
        # vLLM's _wrap_parameters_weight_loader (checks __name__) and
        # _get_original_loader (unwraps while __name__ == "online_process_loader")
        # continue to work identically.
        @wraps(orig_loader, assigned=("__doc__", "__annotations__"))
        def online_process_loader(*args: Any, **kwargs: Any) -> Any:
            info = layerwise_mod.get_layerwise_info(layer)
            before_len = len(info.loaded_weights)
            ret = orig_loader(*args, **kwargs)
            after_len = len(info.loaded_weights)
            if after_len > before_len:
                for idx in range(before_len, after_len):
                    _pname, bound_args = info.loaded_weights[idx]
                    for arg_key, arg_val in list(bound_args.arguments.items()):
                        if arg_key == "param":
                            continue
                        cloned_val = _clone_deferred_value(arg_val)
                        if cloned_val is not arg_val:
                            bound_args.arguments[arg_key] = cloned_val
            return ret

        return online_process_loader

    _make_online_process_loader._batch_invariant_deferred_clone_patched = True  # type: ignore[attr-defined]
    layerwise_mod.make_online_process_loader = _make_online_process_loader
    return True


def install_layerwise_reload_clone_guard() -> bool:
    """Install the deferred-tensor clone guard on vLLM's layerwise reloader if available."""
    try:
        from vllm.model_executor.model_loader.reload import layerwise
    except (ImportError, ModuleNotFoundError):
        return False
    return patch_vllm_layerwise_reload_module(layerwise)


__all__ = [
    "install_layerwise_reload_clone_guard",
    "patch_vllm_layerwise_reload_module",
]
