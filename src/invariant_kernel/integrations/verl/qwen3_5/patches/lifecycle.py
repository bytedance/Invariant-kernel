# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen3.5 actor placement around colocated vLLM weight publication.

This is the public, Qwen-scoped extraction of the preflight-offload seam.  It
changes only VeRL's placement order:
the actor model, gradients, and optimizer state move to CPU before vLLM remaps
sleeping weight and KV-cache storage, then return to CUDA after publication.
Model arithmetic is unchanged.
"""

from __future__ import annotations

import os
import gc
from functools import wraps
from typing import Any

from invariant_kernel.integrations.verl._common import (
    unwrap_ray_actor_class as _unwrap_ray_actor_class,
)
from .fsdp import (
    _qwen35_a_log_parameters,
    _validate_qwen35_a_log_parameters,
)


def _config_get(config: Any, key: str, default: Any = None) -> Any:
    getter = getattr(config, "get", None)
    if callable(getter):
        return getter(key, default)
    return getattr(config, key, default)


def _preflight_actor_offload_enabled(
    worker: Any, enabled: bool | None = None
) -> bool:
    if enabled is not None:
        return bool(enabled)
    config = getattr(worker, "config", None)
    rollout = getattr(config, "rollout", None) if config is not None else None
    if rollout is None:
        return False
    return bool(_config_get(rollout, "preflight_actor_offload", False))


def _preflight_scratch_release_enabled(
    worker: Any, enabled: bool | None = None
) -> bool:
    if enabled is not None:
        return bool(enabled)
    config = getattr(worker, "config", None)
    rollout = getattr(config, "rollout", None) if config is not None else None
    if rollout is None:
        return False
    return bool(_config_get(rollout, "preflight_release_scratch", False))


def _resolve_update_mode(
    worker: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> str:
    mode = kwargs.get("mode")
    if mode is None and len(args) >= 2:
        mode = args[1]
    if mode is None:
        mode = "auto"
    if mode != "auto":
        return str(mode)
    checkpoint_engine = _config_get(worker.config.rollout, "checkpoint_engine")
    return str(_config_get(checkpoint_engine, "backend", "naive"))


def _is_actor_rollout_ref_worker_class(cls: Any) -> bool:
    cls = _unwrap_ray_actor_class(cls)
    return any(
        base.__name__ == "ActorRolloutRefWorker"
        for base in getattr(cls, "__mro__", (cls,))
    )


def _is_patched(method: Any) -> bool:
    method = getattr(method, "__func__", method)
    return bool(getattr(method, "_qwen35_preflight_actor_offload_patched", False))


def _validate_actor_placement(worker: Any, device_type: str) -> None:
    from torch.distributed.tensor import DTensor

    module = worker.actor.engine.module
    parameters = _qwen35_a_log_parameters(module)
    _validate_qwen35_a_log_parameters(parameters)
    devices = {parameter.device.type for parameter in parameters}
    if devices != {device_type}:
        raise RuntimeError(
            "Qwen3.5 preflight actor placement expected all sharded A_log "
            f"Parameters on {device_type}, got {sorted(devices)}"
        )
    if not all(isinstance(parameter, DTensor) for parameter in parameters):
        raise RuntimeError(
            "Qwen3.5 preflight actor placement requires native FSDP A_log DTensors"
        )


def _validate_optimizer_placement(worker: Any, device_type: str) -> int:
    """Require every materialized optimizer-state tensor on one device."""
    import torch

    optimizer = getattr(worker.actor.engine, "optimizer", None)
    if optimizer is None:
        return 0
    tensors = [
        (key, value)
        for state in optimizer.state.values()
        for key, value in state.items()
        if isinstance(value, torch.Tensor)
    ]
    # Stock non-capturable AdamW may keep its scalar step counter on CPU even
    # while both moment tensors are CUDA-resident.  This consumes no relevant
    # device memory and is a valid pre-offload state.  VeRL's restore helper
    # subsequently moves all tensor state, including step, to CUDA.
    def _valid(key: str, value: torch.Tensor) -> bool:
        if value.device.type == device_type:
            return True
        return (
            device_type == "cuda"
            and key == "step"
            and value.numel() == 1
            and value.device.type == "cpu"
        )

    invalid = [
        (key, value.device.type) for key, value in tensors if not _valid(key, value)
    ]
    if invalid:
        raise RuntimeError(
            "Qwen3.5 preflight optimizer placement expected all materialized "
            f"state tensors on {device_type}, got invalid entries {invalid[:8]}"
        )
    return len(tensors)


def _release_hf_attention_frontend_cache() -> tuple[int, int]:
    """Drop phase-local HF attention state before colocated vLLM wakes.

    The contiguous attention frontend is process-global because actor and ref
    share it. Its cached plans are not reached by ``FSDPEngine.to``. At
    publication there is no live HF forward, so discard the sole cached
    frontend and let the next HF phase recreate it after vLLM sleeps again.
    The returned byte count is the scratch the frontend reported holding.
    """
    from invariant_kernel.kernels.qwen35 import attention as qwen35_attention

    cache = getattr(qwen35_attention, "_RAGGED", None)
    if not isinstance(cache, dict):
        raise RuntimeError("Qwen3.5 HF attention frontend cache is unavailable")
    if len(cache) > 1:
        raise RuntimeError(
            "Qwen3.5 VeRL expected at most one process-local HF attention "
            f"frontend, got {len(cache)}"
        )
    count = len(cache)
    workspace_bytes = sum(getattr(frontend, "workspace_bytes", 0) for frontend in cache.values())
    cache.clear()
    gc.collect()
    return count, workspace_bytes


def maybe_preflight_actor_offload(
    worker: Any, *, mode: str = "auto", enabled: bool | None = None
) -> bool:
    """Make room for vLLM's level-1 weight and KV-cache remap."""
    if mode != "naive" or not _preflight_actor_offload_enabled(worker, enabled):
        return False
    rollout_config = worker.config.rollout
    if not _config_get(rollout_config, "free_cache_engine", False):
        raise RuntimeError(
            "Qwen3.5 preflight actor offload requires rollout.free_cache_engine=true"
        )
    if getattr(worker.actor.engine, "_uses_fsdp2_cpu_offload_policy", False):
        raise RuntimeError(
            "Qwen3.5 preflight actor offload cannot be combined with FSDP2 "
            "CPUOffloadPolicy"
        )

    from verl.utils.device import set_expandable_segments
    from verl.utils.memory_utils import aggressive_empty_cache

    module = worker.actor.engine.module
    parameter_ids = {id(parameter) for parameter in _qwen35_a_log_parameters(module)}
    _validate_actor_placement(worker, "cuda")
    optimizer_state_tensors = _validate_optimizer_placement(worker, "cuda")
    set_expandable_segments(False)
    worker.actor.engine.to("cpu", model=True, optimizer=True, grad=True)
    hf_frontends, hf_workspace_bytes = _release_hf_attention_frontend_cache()
    aggressive_empty_cache(force_sync=True)
    if parameter_ids != {
        id(parameter) for parameter in _qwen35_a_log_parameters(module)
    }:
        raise RuntimeError(
            "Qwen3.5 preflight actor offload replaced an A_log Parameter identity"
        )
    _validate_actor_placement(worker, "cpu")
    _validate_optimizer_placement(worker, "cpu")
    if os.environ.get("RANK", "0") == "0":
        print(
            "QWEN35_PREFLIGHT_ACTOR_OFFLOAD model=cpu optimizer=cpu "
            f"optimizer_state_tensors={optimizer_state_tensors} "
            f"hf_attention_frontends_released={hf_frontends} "
            f"hf_attention_workspace_bytes={hf_workspace_bytes} sharded_A_log=30",
            flush=True,
        )
    return True


def restore_preflight_actor_offload(worker: Any) -> None:
    """Restore the manually offloaded actor after weight publication."""
    from verl.utils.device import get_device_name

    module = worker.actor.engine.module
    parameter_ids = {id(parameter) for parameter in _qwen35_a_log_parameters(module)}
    worker.actor.engine.to(
        get_device_name(), model=True, optimizer=True, grad=True
    )
    if parameter_ids != {
        id(parameter) for parameter in _qwen35_a_log_parameters(module)
    }:
        raise RuntimeError(
            "Qwen3.5 preflight actor restore replaced an A_log Parameter identity"
        )
    _validate_actor_placement(worker, "cuda")
    optimizer_state_tensors = _validate_optimizer_placement(worker, "cuda")
    if os.environ.get("RANK", "0") == "0":
        print(
            "QWEN35_PREFLIGHT_ACTOR_RESTORE model=cuda optimizer=cuda "
            f"optimizer_state_tensors={optimizer_state_tensors} sharded_A_log=30",
            flush=True,
        )


def maybe_preflight_scratch_release(
    worker: Any, *, mode: str = "auto", enabled: bool | None = None
) -> bool:
    """Release HF scratch and idle allocator blocks before native vLLM wake.

    This opt-in path leaves model, gradient and optimizer placement alone.
    CuMem remaps cannot reclaim another process's PyTorch allocator cache, so
    the cleanup must precede ``resume(weights)``, not follow publication.
    """
    if mode != "naive" or not _preflight_scratch_release_enabled(worker, enabled):
        return False
    if not _config_get(worker.config.rollout, "free_cache_engine", False):
        raise RuntimeError("Qwen3.5 scratch preflight requires rollout.free_cache_engine=true")

    from verl.utils.device import set_expandable_segments
    from verl.utils.memory_utils import aggressive_empty_cache
    from verl.utils.profiler.performance import log_gpu_memory_usage

    log_gpu_memory_usage("QWEN35_SCRATCH_PREFLIGHT before")
    set_expandable_segments(False)
    frontends, workspace_bytes = _release_hf_attention_frontend_cache()
    aggressive_empty_cache(force_sync=True)
    log_gpu_memory_usage("QWEN35_SCRATCH_PREFLIGHT after")
    if os.environ.get("RANK", "0") == "0":
        print(
            "QWEN35_PREFLIGHT_SCRATCH_RELEASE "
            f"hf_attention_frontends_released={frontends} "
            f"hf_attention_workspace_bytes={workspace_bytes} placement=unchanged",
            flush=True,
        )
    return True


def _patch_actor_rollout_ref_worker_class(worker_cls: Any) -> None:
    worker_cls = _unwrap_ray_actor_class(worker_cls)
    if _is_patched(worker_cls.update_weights):
        return
    original = worker_cls.update_weights

    @wraps(original)
    async def _wrapped(self, *args, **kwargs):
        mode = _resolve_update_mode(self, args, kwargs)
        offloaded = maybe_preflight_actor_offload(
            self, mode=mode
        )
        if not offloaded:
            maybe_preflight_scratch_release(self, mode=mode)
        result = await original(self, *args, **kwargs)
        if offloaded:
            restore_preflight_actor_offload(self)
        return result

    _wrapped.__dict__.update(getattr(original, "__dict__", {}))
    _wrapped._qwen35_preflight_actor_offload_patched = True
    _wrapped._original_update_weights = original
    worker_cls.update_weights = _wrapped


def _patch_bound_role_method(parent_cls: Any, key: str, role_cls: Any) -> bool:
    if not _is_actor_rollout_ref_worker_class(role_cls):
        return False
    parent_cls = _unwrap_ray_actor_class(parent_cls)
    method_name = f"{key}_update_weights"
    original = getattr(parent_cls, method_name, None)
    if original is None or _is_patched(original):
        return False

    @wraps(original)
    async def _wrapped(self, *args, **kwargs):
        worker = self.worker_dict[key]
        if _is_patched(getattr(worker, "update_weights", None)):
            return await original(self, *args, **kwargs)
        offloaded = maybe_preflight_actor_offload(
            worker, mode=_resolve_update_mode(worker, args, kwargs)
        )
        result = await original(self, *args, **kwargs)
        if offloaded:
            restore_preflight_actor_offload(worker)
        return result

    _wrapped.__dict__.update(getattr(original, "__dict__", {}))
    _wrapped._qwen35_preflight_actor_offload_patched = True
    _wrapped._original_update_weights = original
    setattr(parent_cls, method_name, _wrapped)
    return True


def _patch_colocated_worker_bootstrap() -> None:
    from verl.single_controller.ray import base as ray_base
    from verl.trainer.ppo.v1 import trainer_base as v1_trainer_base

    current_bind = ray_base._bind_workers_method_to_parent
    if not getattr(current_bind, "_qwen35_preflight_bind_patched", False):

        @wraps(current_bind)
        def _wrapped_bind(parent_cls, key, role_cls):
            result = current_bind(parent_cls, key, role_cls)
            _patch_bound_role_method(parent_cls, key, role_cls)
            return result

        _wrapped_bind._qwen35_preflight_bind_patched = True
        _wrapped_bind._original_bind = current_bind
        ray_base._bind_workers_method_to_parent = _wrapped_bind

    current_create = ray_base.create_colocated_worker_cls
    if getattr(current_create, "_qwen35_preflight_bootstrap_patched", False):
        return

    @wraps(current_create)
    def _wrapped_create(class_dict):
        for cls_with_init in class_dict.values():
            if _is_actor_rollout_ref_worker_class(cls_with_init.cls):
                _patch_actor_rollout_ref_worker_class(cls_with_init.cls)
        result = current_create(class_dict)
        parent_cls = _unwrap_ray_actor_class(result.cls)
        for key, cls_with_init in class_dict.items():
            _patch_bound_role_method(parent_cls, key, cls_with_init.cls)
        return result

    _wrapped_create._qwen35_preflight_bootstrap_patched = True
    _wrapped_create._original_create = current_create
    ray_base.create_colocated_worker_cls = _wrapped_create
    v1_trainer_base.create_colocated_worker_cls = _wrapped_create


def patch_verl_qwen35_preflight_actor_offload() -> None:
    from verl.workers import engine_workers

    _patch_actor_rollout_ref_worker_class(engine_workers.ActorRolloutRefWorker)
    _patch_colocated_worker_bootstrap()


__all__ = [
    "maybe_preflight_actor_offload",
    "patch_verl_qwen35_preflight_actor_offload",
    "restore_preflight_actor_offload",
]
