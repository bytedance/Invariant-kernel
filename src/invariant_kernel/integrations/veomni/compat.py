# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Runtime compatibility bridge between pinned VeRL 0.10.0 and VeOmni.

Bridges API/signature deltas between ``verl==0.10.0`` and ``veomni@abfbaa4e00``:

1. ``ep_sharded_stream_load`` (passed by ``verl==0.10.0``'s ``VeOmniEngine``) ->
   ``extra_parallel_stream_load`` (renamed in VeOmni ``v0.1.15``/``main`` so
   ``ep_sharded_stream_load=True`` would otherwise silently degrade to full-weight
   loads and OOM on large MoE models), plus ``enable_full_shard`` ->
   ``enable_reshard_after_forward`` for legacy callers.
2. ``veomni.models.checkpoint_tensor_loading`` -> ``veomni.models.checkpoint``
   and ``veomni.distributed.parallel_state.init_parallel_state`` ->
   ``_init_parallel_state`` idempotent aliases for legacy callers/tools.
3. FSDP2 pinned non-blocking CPU offload, async activation offload reset,
   optimizer override forwarding (``SwapAdamW`` / CPU AdamW), and lazy FSDP2
   ``get_per_tensor_param`` export.

This bridge changes zero model arithmetic and is intended for **both** the
default (native FA/FLA/Quack) and invariant ``model_engine: veomni`` arms so
both arms execute on the exact same FSDP2 engine.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from functools import wraps
import gc
import importlib
import logging
import sys
from typing import Any

from .fsdp2_cpu_offload_opt import (
    configure_cpu_offload_adamw,
    deferred_cpu_grad_clip,
    drain_async_cpu_grad_acc,
    drain_forward_pipelined_cpu_adamw,
    install_fsdp2_cpu_offload_opt,
    release_async_cpu_grad_acc_buffers,
)

logger = logging.getLogger(__name__)


def _wrap_veomni_stream_load_bridge(fn):
    """Bridge legacy ``ep_sharded_stream_load`` / ``enable_full_shard`` kwargs to VeOmni >=0.1.15."""
    if getattr(fn, "_veomni_stream_load_bridge_patched", False):
        return fn

    @wraps(fn)
    def _bridged(*args, **kwargs):
        ep_stream_load = kwargs.pop("ep_sharded_stream_load", None)
        if ep_stream_load is not None and "extra_parallel_stream_load" not in kwargs:
            kwargs["extra_parallel_stream_load"] = bool(ep_stream_load)
        legacy_full_shard = kwargs.pop("enable_full_shard", None)
        if legacy_full_shard is not None and "enable_reshard_after_forward" not in kwargs:
            kwargs["enable_reshard_after_forward"] = bool(legacy_full_shard)
        return fn(*args, **kwargs)

    _bridged._veomni_stream_load_bridge_patched = True
    _bridged._original_parallelize_fn = fn
    return _bridged


def _patch_veomni_extra_parallel_stream_load_bridge() -> bool:
    """Ensure ``verl 0.10.0``'s ``ep_sharded_stream_load=True`` triggers VeOmni's ``extra_parallel_stream_load``."""
    bridged = False
    try:
        tp_mod = importlib.import_module("veomni.distributed.torch_parallelize")
    except ModuleNotFoundError:
        return False

    for attr in ("build_parallelize_model", "parallelize_model_fsdp2"):
        orig = getattr(tp_mod, attr, None)
        if callable(orig):
            wrapped = _wrap_veomni_stream_load_bridge(orig)
            if wrapped is not orig:
                setattr(tp_mod, attr, wrapped)
            bridged = True

    veomni_ti = sys.modules.get("verl.workers.engine.veomni.transformer_impl")
    if veomni_ti is not None:
        orig_ti = getattr(veomni_ti, "build_parallelize_model", None)
        if callable(orig_ti):
            wrapped_ti = _wrap_veomni_stream_load_bridge(orig_ti)
            if wrapped_ti is not orig_ti:
                veomni_ti.build_parallelize_model = wrapped_ti
            bridged = True
    return bridged


def _count_media_items(media) -> int:
    """Count media items in a single-sample or 1-batch nested list/tuple."""
    if media is None:
        return 0
    if isinstance(media, (list, tuple)):
        if len(media) == 0:
            return 0
        if len(media) == 1 and isinstance(media[0], (list, tuple)):
            return len(media[0])
        return len(media)
    return 1


def patch_verl_multimodal_processor_placeholder_compat() -> bool:
    """Recover stripped special media placeholders in VeRL ``build_multimodal_processor_inputs``.

    ``verl.experimental.agent_loop.agent_loop.AgentLoopWorker._compute_multi_modal_inputs``
    decodes prompt token IDs with ``skip_special_tokens=True`` before calling
    ``build_multimodal_processor_inputs`` and immediately discards ``input_ids`` /
    ``attention_mask``. Under ``transformers>=5.25`` (``5.27.1``), ``ProcessorMixin.validate_inputs``
    and custom processors (``Qwen3VLProcessor``, ``Qwen4VLProcessor``, ``Inkling2Processor``)
    raise ``ValueError: Found total 0 <|image_pad|> tokens and N images`` whenever
    ``skip_special_tokens=True`` stripped special media placeholder tokens.

    When ``images`` or ``videos`` are non-empty and the processor declares a special
    ``image_token`` / ``video_token`` that is completely absent from a single-sample
    ``text`` argument, inject the exact missing placeholder count before delegating
    (leaving already-tagged prompts and text-only prompts untouched).
    """
    try:
        import verl.utils  # noqa: F401
        import verl.utils.tokenizer  # noqa: F401
        import verl.utils.tokenizer.tokenizer as verl_tok_mod
    except ModuleNotFoundError as exc:
        if not (exc.name and exc.name.startswith("verl")):
            raise
        return False

    current = getattr(verl_tok_mod, "build_multimodal_processor_inputs", None)
    if current is None:
        return False

    if getattr(current, "_verl_mm_inputs_placeholder_patched", False):
        patched = current
    else:
        original_build_mm = getattr(current, "_original_build_mm", current)

        @wraps(original_build_mm)
        def _wrapped_build_multimodal_processor_inputs(
            processor,
            *,
            text,
            images=None,
            videos=None,
            audio=None,
            mm_processor_kwargs=None,
            return_tensors: str = "pt",
        ):
            if processor is not None and (images is not None or videos is not None):
                n_images = _count_media_items(images)
                n_videos = _count_media_items(videos)
                image_token = getattr(processor, "image_token", None)
                video_token = getattr(processor, "video_token", None)

                sample_text: str | None = None
                is_singleton_seq = False
                if isinstance(text, str):
                    sample_text = text
                elif (
                    isinstance(text, (list, tuple))
                    and len(text) == 1
                    and isinstance(text[0], str)
                ):
                    sample_text = text[0]
                    is_singleton_seq = True

                if sample_text is not None:
                    missing_parts: list[str] = []
                    if (
                        n_images > 0
                        and isinstance(image_token, str)
                        and image_token
                        and image_token not in sample_text
                    ):
                        missing_parts.append(image_token * n_images)
                    if (
                        n_videos > 0
                        and isinstance(video_token, str)
                        and video_token
                        and video_token not in sample_text
                    ):
                        missing_parts.append(video_token * n_videos)
                    if missing_parts:
                        injected = "".join(missing_parts)
                        text = [injected] if is_singleton_seq else injected

            return original_build_mm(
                processor,
                text=text,
                images=images,
                videos=videos,
                audio=audio,
                mm_processor_kwargs=mm_processor_kwargs,
                return_tensors=return_tensors,
            )

        _wrapped_build_multimodal_processor_inputs._verl_mm_inputs_placeholder_patched = True
        _wrapped_build_multimodal_processor_inputs._inkling2_mm_inputs_patched = True
        _wrapped_build_multimodal_processor_inputs._original_build_mm = original_build_mm
        verl_tok_mod.build_multimodal_processor_inputs = _wrapped_build_multimodal_processor_inputs
        patched = _wrapped_build_multimodal_processor_inputs

    for mod_name in (
        "verl.utils.tokenizer",
        "verl.utils",
        "verl.experimental.agent_loop.agent_loop",
        "verl.workers.rollout.schemas",
        "verl.utils.dataset.rl_dataset",
        "verl.utils.tokenizer.continuous_token",
    ):
        reexport_mod = sys.modules.get(mod_name)
        if reexport_mod is not None and hasattr(reexport_mod, "build_multimodal_processor_inputs"):
            reexport_mod.build_multimodal_processor_inputs = patched
    return True


def install_veomni_verl_compat() -> dict[str, bool]:
    """Install non-invasive import/API shims required by ``verl==0.10.0`` on VeOmni."""
    status = {
        "checkpoint_tensor_loading_aliased": False,
        "init_parallel_state_aliased": False,
        "extra_parallel_stream_load_bridged": False,
        "verl_engine_registered": False,
        "fsdp2_cpu_offload_opt_installed": False,
        "verl_mm_placeholder_compat_installed": False,
    }

    checkpoint_mod = importlib.import_module("veomni.models.checkpoint")
    if "veomni.models.checkpoint_tensor_loading" not in sys.modules:
        try:
            importlib.import_module("veomni.models.checkpoint_tensor_loading")
        except ModuleNotFoundError:
            sys.modules["veomni.models.checkpoint_tensor_loading"] = checkpoint_mod
            status["checkpoint_tensor_loading_aliased"] = True

    parallel_state = importlib.import_module("veomni.distributed.parallel_state")
    if not hasattr(parallel_state, "init_parallel_state"):
        private_init = getattr(parallel_state, "_init_parallel_state", None)
        if not callable(private_init):
            raise RuntimeError(
                "Installed VeOmni exposes neither parallel_state.init_parallel_state "
                "nor parallel_state._init_parallel_state"
            )
        parallel_state.init_parallel_state = private_init
        status["init_parallel_state_aliased"] = True

    status["extra_parallel_stream_load_bridged"] = (
        _patch_veomni_extra_parallel_stream_load_bridge()
    )

    # If verl.workers.engine was already imported before the compat shim ran,
    # its optional VeOmni import silently caught ModuleNotFoundError and left
    # VeOmniEngineWithLMHead unregistered. Import it explicitly now.
    try:
        from verl.workers.engine import EngineRegistry

        engines = getattr(EngineRegistry, "_engines", {})
        if "veomni" not in engines.get("language_model", {}):
            importlib.import_module("verl.workers.engine.veomni")
        status["verl_engine_registered"] = "veomni" in getattr(
            EngineRegistry, "_engines", {}
        ).get("language_model", {})
        if _patch_veomni_extra_parallel_stream_load_bridge():
            status["extra_parallel_stream_load_bridged"] = True
        _patch_veomni_offload_multi_param_group()
    except ModuleNotFoundError:
        pass

    try:
        from invariant_kernel.integrations.veomni.glm5 import (
            patch_veomni_glm_moe_dsa_mask_abi,
        )

        patch_veomni_glm_moe_dsa_mask_abi()
    except ModuleNotFoundError:
        pass
    except Exception as exc:
        logger.warning(
            "[veomni-compat] failed to install GLM-5.3 DSA mask ABI patch: %s", exc
        )

    try:
        from invariant_kernel.integrations.veomni.inkling2_modeling import (
            register_inkling2_veomni_modeling,
        )

        register_inkling2_veomni_modeling()
    except ModuleNotFoundError:
        pass
    except Exception as exc:
        logger.warning(
            "[veomni-compat] failed to register Inkling-2 VeOmni modeling: %s", exc
        )

    opt_status = install_fsdp2_cpu_offload_opt()
    status["fsdp2_cpu_offload_opt_installed"] = any(opt_status.values())
    status["verl_mm_placeholder_compat_installed"] = (
        patch_verl_multimodal_processor_placeholder_compat()
    )

    return status


def _has_non_cpu_tensor(model) -> bool:
    for param in model.parameters():
        if param.device.type != "cpu":
            return True
        if param.grad is not None and param.grad.device.type != "cpu":
            return True
    for buf in model.buffers():
        if buf.device.type != "cpu":
            return True
    return False


def _sync_current_stream(device_mod) -> None:
    if not device_mod.is_available():
        return
    if hasattr(device_mod, "current_stream"):
        device_mod.current_stream().synchronize()
    elif hasattr(device_mod, "synchronize"):
        device_mod.synchronize()


def _iter_veomni_optimizers(optimizer):
    if getattr(optimizer, "_is_multi_optimizer", False):
        return list(optimizer.optimizers_dict.values())
    return [optimizer]


def _is_host_resident_optimizer(opt) -> bool:
    """Return True for optimizers (e.g. VeOmni ``SwapAdamW``) whose states stay on host."""
    return type(opt).__name__ == "SwapAdamW" or (
        hasattr(opt, "_host_states") and hasattr(opt, "_device_states")
    )


def _reset_veomni_async_activation_offload(
    model,
    *,
    sync_streams: bool = False,
    clear_host_pool: bool = False,
) -> int:
    """Reset any VeOmni async activation offload managers attached to ``model``.

    VeRL's ``VeOmniEngine`` attaches ``apply_async_activation_offload`` during
    model init but never calls ``reset_async_activation_offload`` between RL
    steps, micro-batches, or CPU offloads. Synchronizing ``swap_stream`` before
    offload/``empty_cache``, resetting managers, and draining idle pooled host
    buffers when offloading the actor to CPU guarantees zero leaked queues,
    pinned events, or cross-step pinned host RAM growth during rollout wake-up.
    """
    if model is None or not hasattr(model, "modules"):
        return 0
    managers: dict[int, object] = {}
    for submod in model.modules():
        manager = getattr(submod, "_veomni_offload_manager", None)
        if manager is not None:
            managers[id(manager)] = manager
    if not managers:
        return 0

    if sync_streams:
        for manager in managers.values():
            stream = getattr(manager, "swap_stream", None)
            if stream is not None and hasattr(stream, "synchronize"):
                stream.synchronize()

    try:
        from veomni.distributed.async_offload import reset_async_activation_offload

        reset_async_activation_offload(model)
    except ModuleNotFoundError:
        for manager in managers.values():
            reset_fn = getattr(manager, "reset", None)
            if callable(reset_fn):
                reset_fn()
    except Exception as exc:
        logger.warning(
            "[veomni-compat] reset_async_activation_offload failed (%s); falling back to manager.reset()",
            exc,
        )
        for manager in managers.values():
            reset_fn = getattr(manager, "reset", None)
            if callable(reset_fn):
                reset_fn()

    if clear_host_pool:
        pools: dict[int, object] = {}
        for manager in managers.values():
            pool = getattr(manager, "host_buffer_pool", None)
            if pool is not None:
                pools[id(pool)] = pool
        for pool in pools.values():
            free_buffers = getattr(pool, "_free_buffers", None)
            if free_buffers is None:
                continue
            lock = getattr(pool, "_lock", None)
            if lock is not None:
                with lock:
                    free_buffers.clear()
                    if hasattr(pool, "_cached_bytes"):
                        pool._cached_bytes = 0
            else:
                free_buffers.clear()
                if hasattr(pool, "_cached_bytes"):
                    pool._cached_bytes = 0
    return len(managers)


def _device_matches(tensor_device, target_device) -> bool:
    if tensor_device.type != target_device.type:
        return False
    return target_device.index is None or tensor_device.index == target_device.index


def _all_movable_tensors_on_device(model, target_device) -> bool:
    """Return True iff model has >=1 movable tensor and all already live on ``target_device``."""
    saw_tensor = False
    for param in model.parameters():
        if getattr(param, "_qwen38_ple_cpu_offloaded", False):
            continue
        saw_tensor = True
        local = param.to_local() if hasattr(param, "to_local") else param
        if not _device_matches(local.device, target_device):
            return False
        if param.grad is not None:
            grad_local = param.grad.to_local() if hasattr(param.grad, "to_local") else param.grad
            if not _device_matches(grad_local.device, target_device):
                return False
    for buf in model.buffers():
        saw_tensor = True
        local = buf.to_local() if hasattr(buf, "to_local") else buf
        if not _device_matches(local.device, target_device):
            return False
    return saw_tensor


def _reclaim_training_caches() -> dict[str, int | bool]:
    """Release training-side RoPE tables, FP8 stream scratch, and pinned host grad buffers."""
    rope_cleared = 0
    glm5_mod = sys.modules.get("invariant_kernel.integrations.transformers.glm5.modeling")
    if glm5_mod is not None:
        clear_rope = getattr(glm5_mod, "clear_glm5_rope_cache", None)
        if callable(clear_rope):
            rope_cleared = int(clear_rope() or 0)

    dsv41_rope_cleared = 0
    dsv41_mod = sys.modules.get("invariant_kernel.integrations.transformers.deepseek_v41.modeling")
    if dsv41_mod is not None:
        clear_dsv41 = getattr(dsv41_mod, "clear_deepseek_v41_rope_cache", None)
        if callable(clear_dsv41):
            dsv41_rope_cleared = int(clear_dsv41() or 0)
        else:
            dsv41_cache = getattr(dsv41_mod, "_ROPE_CACHE", None)
            if isinstance(dsv41_cache, dict):
                lock = getattr(dsv41_mod, "_ROPE_CACHE_LOCK", None)
                if lock is not None:
                    with lock:
                        dsv41_rope_cleared = len(dsv41_cache)
                        dsv41_cache.clear()
                else:
                    dsv41_rope_cleared = len(dsv41_cache)
                    dsv41_cache.clear()

    fp8_cleared = False
    fp8_quant_mod = sys.modules.get("invariant_kernel.kernels.common.fp8.quant")
    if fp8_quant_mod is not None:
        clear_fp8 = getattr(fp8_quant_mod, "clear_fp8_stream_scratch", None)
        if callable(clear_fp8):
            clear_fp8()
            fp8_cleared = True

    grad_acc_released = bool(release_async_cpu_grad_acc_buffers())
    return {
        "glm5_rope_cleared": rope_cleared,
        "deepseek_v41_rope_cleared": dsv41_rope_cleared,
        "fp8_scratch_cleared": fp8_cleared,
        "async_grad_acc_released": grad_acc_released,
    }


def _reclaim_veomni_actor_hbm(module=None) -> None:
    """Release actor async buffers, training caches, GC cycles, and CUDA cache/IPC slabs before rollout wake-up.

    Under FSDP2 ``CPUOffloadPolicy`` (``enable_fsdp_offload=true, param_offload=false``),
    VeRL's ``ActorRolloutRefWorker.update_weights`` skips ``actor.engine.to("cpu")`` and
    calls ``empty_cache()`` without ``gc.collect()`` or ``ipc_collect()`` before
    ``rollout.resume(tags=["kv_cache"])``. Flushing actor state, resharding FSDP2, releasing
    training caches, running ``gc.collect()``, and calling ``synchronize`` / ``empty_cache`` /
    ``ipc_collect`` on every rank prevents stale caching-allocator slabs from OOMing vLLM's
    ``CuMemAllocator`` during colocated ``wake_up``.
    """
    drain_async_cpu_grad_acc()
    drain_forward_pipelined_cpu_adamw()
    if module is not None:
        _reset_veomni_async_activation_offload(
            module,
            sync_streams=True,
            clear_host_pool=True,
        )
        if getattr(module, "_glm5_fp8_all_gather_enabled", False) or getattr(
            module, "_fp8_all_gather_enabled", False
        ):
            fp8_ag = sys.modules.get("invariant_kernel.integrations.veomni.fp8_all_gather")
            if fp8_ag is not None:
                release_fp8_cache = getattr(fp8_ag, "release_glm5_fp8_weight_cache", None)
                if callable(release_fp8_cache):
                    release_fp8_cache(module, gpu_only=True)
        if hasattr(module, "reshard"):
            module.reshard()
    _reclaim_training_caches()
    gc.collect()
    try:
        verl_dev_mod = importlib.import_module("verl.utils.device")
        device_mod = verl_dev_mod.get_torch_device()
    except ModuleNotFoundError:
        return
    except Exception as exc:
        logger.warning(
            "[veomni-compat] failed to resolve VeRL device during HBM reclaim: %s", exc
        )
        return
    if device_mod.is_available():
        if hasattr(device_mod, "synchronize"):
            device_mod.synchronize()
        if hasattr(device_mod, "empty_cache"):
            device_mod.empty_cache()
        if hasattr(device_mod, "ipc_collect"):
            device_mod.ipc_collect()


def _pre_update_weights_veomni(worker) -> None:
    actor = getattr(worker, "actor", None)
    engine = getattr(actor, "engine", None) if actor is not None else None
    veomni_ti_mod = importlib.import_module("verl.workers.engine.veomni.transformer_impl")
    if isinstance(engine, veomni_ti_mod.VeOmniEngine):
        _reclaim_veomni_actor_hbm(getattr(engine, "module", None))


def _post_update_weights_veomni(worker) -> None:
    actor = getattr(worker, "actor", None)
    engine = getattr(actor, "engine", None) if actor is not None else None
    veomni_ti_mod = importlib.import_module("verl.workers.engine.veomni.transformer_impl")
    if isinstance(engine, veomni_ti_mod.VeOmniEngine):
        verl_dev_mod = importlib.import_module("verl.utils.device")
        device_mod = verl_dev_mod.get_torch_device()
        if device_mod.is_available():
            verl_dev_mod.set_expandable_segments(False)


def _run_compute_log_prob_keep_actor_on_gpu(orig_clp, worker, data):
    keep_on_gpu = False
    extra = getattr(data, "extra_info", None)
    if isinstance(extra, dict):
        keep_on_gpu = bool(extra.pop("keep_model_on_device", False))
    elif isinstance(data, dict):
        keep_on_gpu = bool(data.pop("keep_model_on_device", False))
    elif hasattr(data, "pop"):
        tu = importlib.import_module("verl.utils.tensordict_utils")
        keep_on_gpu = bool(tu.pop(data, key="keep_model_on_device", default=False))
    actor = getattr(worker, "actor", None)
    engine = getattr(actor, "engine", None) if actor is not None else None
    veomni_ti_mod = importlib.import_module("verl.workers.engine.veomni.transformer_impl")
    if keep_on_gpu and isinstance(engine, veomni_ti_mod.VeOmniEngine):
        engine._veomni_skip_next_eval_exit_offload = True
    try:
        return orig_clp(worker, data)
    finally:
        if engine is not None:
            engine._veomni_skip_next_eval_exit_offload = False


def _patch_veomni_worker_and_trainer_lifecycle(veomni_ti) -> None:
    """Keep expandable_segments=False and avoid old_log_prob->update_actor CPU ping-pong."""
    try:
        engine_workers = importlib.import_module("verl.workers.engine_workers")
        verl_device = importlib.import_module("verl.utils.device")
    except ModuleNotFoundError:
        engine_workers = None
        verl_device = None
    except Exception as exc:
        logger.warning(
            "[veomni-compat] failed to import VeRL engine workers for lifecycle hooks: %s",
            exc,
        )
        engine_workers = None
        verl_device = None

    worker_cls = getattr(engine_workers, "ActorRolloutRefWorker", None) if engine_workers else None
    if worker_cls is not None and verl_device is not None:
        orig_uw = getattr(worker_cls, "update_weights", None)
        if callable(orig_uw) and not getattr(orig_uw, "_veomni_disable_expandable_segments_patched", False):

            @wraps(orig_uw)
            async def _update_weights_disable_expandable(self, *args, **kwargs):
                _pre_update_weights_veomni(self)
                result = await orig_uw(self, *args, **kwargs)
                _post_update_weights_veomni(self)
                return result

            _update_weights_disable_expandable._veomni_disable_expandable_segments_patched = True
            worker_cls.update_weights = _update_weights_disable_expandable

        orig_clp = getattr(worker_cls, "compute_log_prob", None)
        if callable(orig_clp) and not getattr(orig_clp, "_veomni_keep_actor_on_gpu_patched", False):

            @wraps(orig_clp)
            def _compute_log_prob_keep_actor_on_gpu(self, data):
                return _run_compute_log_prob_keep_actor_on_gpu(orig_clp, self, data)

            _compute_log_prob_keep_actor_on_gpu._veomni_keep_actor_on_gpu_patched = True
            worker_cls.compute_log_prob = _compute_log_prob_keep_actor_on_gpu

    eval_ctx_cls = getattr(veomni_ti, "EngineEvalModeCtx", None)
    if eval_ctx_cls is not None:
        orig_eval_exit = getattr(eval_ctx_cls, "__exit__", None)
        if callable(orig_eval_exit) and not getattr(
            orig_eval_exit, "_veomni_skip_eval_exit_offload_patched", False
        ):

            @wraps(orig_eval_exit)
            def _eval_exit_skip_offload_when_marked(self, exc_type, exc_value, traceback):
                engine = getattr(self, "engine", None)
                skip = exc_type is None and bool(
                    getattr(engine, "_veomni_skip_next_eval_exit_offload", False)
                )
                if engine is not None:
                    engine._veomni_skip_next_eval_exit_offload = False
                if not skip:
                    return orig_eval_exit(self, exc_type, exc_value, traceback)
                prev_disable = self.disable_auto_offload
                self.disable_auto_offload = True
                try:
                    return orig_eval_exit(self, exc_type, exc_value, traceback)
                finally:
                    self.disable_auto_offload = prev_disable

            _eval_exit_skip_offload_when_marked._veomni_skip_eval_exit_offload_patched = True
            _eval_exit_skip_offload_when_marked._original_eval_exit = orig_eval_exit
            eval_ctx_cls.__exit__ = _eval_exit_skip_offload_when_marked

    try:
        v1_trainer_base = importlib.import_module("verl.trainer.ppo.v1.trainer_base")
    except ModuleNotFoundError:
        v1_trainer_base = None
    except Exception as exc:
        logger.warning(
            "[veomni-compat] failed to import VeRL v1 trainer_base for lifecycle hooks: %s",
            exc,
        )
        v1_trainer_base = None

    trainer_cls = (
        (
            getattr(v1_trainer_base, "PPOTrainer", None)
            or getattr(v1_trainer_base, "BasePPOTrainer", None)
        )
        if v1_trainer_base
        else None
    )
    if trainer_cls is not None:
        orig_old_lp = getattr(trainer_cls, "_compute_old_log_prob", None)
        if callable(orig_old_lp) and not getattr(
            orig_old_lp, "_veomni_keep_actor_on_gpu_patched", False
        ):

            @wraps(orig_old_lp)
            def _compute_old_log_prob_keep_on_gpu(self, batch, *args, **kwargs):
                keep_on_gpu = (
                    not getattr(self, "use_reference_policy", True)
                    and not getattr(self, "use_critic", True)
                    and not getattr(self, "ref_in_actor", False)
                    and int(getattr(getattr(self.config, "trainer", None), "critic_warmup", 0) or 0)
                    <= int(getattr(self, "global_steps", 0) or 0)
                )
                extra = getattr(batch, "extra_info", None)
                injected = bool(
                    keep_on_gpu
                    and isinstance(extra, dict)
                    and "keep_model_on_device" not in extra
                )
                if injected:
                    extra["keep_model_on_device"] = True

                # Honor actor.calculate_entropy=false & entropy_coeff==0.0 during old_log_prob so
                # chunked LM-head scoring stays on the fused SM100 selected-logprob fast path
                # instead of computing unused full-vocab softmax entropy.
                metrics_arg = args[0] if args else kwargs.get("metrics")
                actor_rollout_ref = getattr(getattr(self, "config", None), "actor_rollout_ref", None)
                actor_cfg = getattr(actor_rollout_ref, "actor", None)
                rollout_cfg = getattr(actor_rollout_ref, "rollout", None)
                algo_cfg = getattr(getattr(self, "config", None), "algorithm", None)
                rollout_corr_cfg = (
                    algo_cfg.get("rollout_correction", None)
                    if hasattr(algo_cfg, "get")
                    else getattr(algo_cfg, "rollout_correction", None)
                )
                bypass_recompute = bool(
                    rollout_corr_cfg
                    and (
                        rollout_corr_cfg.get("bypass_mode", False)
                        if hasattr(rollout_corr_cfg, "get")
                        else getattr(rollout_corr_cfg, "bypass_mode", False)
                    )
                )
                skip_old_lp_entropy = bool(
                    actor_cfg is not None
                    and rollout_cfg is not None
                    and not bypass_recompute
                    and hasattr(self, "actor_rollout_wg")
                    and isinstance(extra, dict)
                    and isinstance(metrics_arg, dict)
                    and (len(args) + len(kwargs) == 1)
                    and not bool(getattr(actor_cfg, "calculate_entropy", True))
                    and float(getattr(actor_cfg, "entropy_coeff", 0.0) or 0.0) == 0.0
                )
                try:
                    if not skip_old_lp_entropy:
                        return orig_old_lp(self, batch, *args, **kwargs)

                    extra.update(
                        {
                            "calculate_entropy": False,
                            "compute_loss": False,
                            "temperature": rollout_cfg.temperature,
                        }
                    )
                    output = self.actor_rollout_wg.compute_log_prob(batch)
                    assert len(output) == len(batch)

                    fields = ["log_probs", "response_mask"]
                    calc_rollout_lp = bool(getattr(rollout_cfg, "calculate_log_probs", False))
                    if calc_rollout_lp:
                        fields.extend(["responses", "rollout_log_probs"])
                    data = v1_trainer_base.tq.kv_batch_get(
                        keys=batch.keys, partition_id=batch.partition_id, select_fields=fields
                    )
                    data["old_log_probs"] = v1_trainer_base.response_from_nested(
                        data.pop("log_probs"), data["response_mask"]
                    )
                    batch = v1_trainer_base.tq.kv_batch_put(
                        keys=batch.keys,
                        partition_id=batch.partition_id,
                        fields=data.select("old_log_probs"),
                    )
                    if calc_rollout_lp:
                        data_proto = v1_trainer_base.DataProto(batch=data.to_padded_tensor())
                        metrics_arg.update(v1_trainer_base.calculate_debug_metrics(data_proto))
                    return batch
                finally:
                    if injected:
                        extra.pop("keep_model_on_device", None)

            _compute_old_log_prob_keep_on_gpu._veomni_keep_actor_on_gpu_patched = True
            _compute_old_log_prob_keep_on_gpu._original_compute_old_log_prob = orig_old_lp
            trainer_cls._compute_old_log_prob = _compute_old_log_prob_keep_on_gpu


def _patch_swap_adamw_stream_hygiene() -> None:
    """Flush cross-stream allocator cache around SwapAdamW.step and reuse scalar step tensors."""
    try:
        import torch

        swap_mod = importlib.import_module("veomni.optim.swap_adamw")
        SwapAdamW = swap_mod.SwapAdamW
        _to_local = swap_mod._to_local
    except ModuleNotFoundError:
        return
    except Exception as exc:
        logger.warning(
            "[veomni-compat] failed to install SwapAdamW stream hygiene hook: %s", exc
        )
        return

    def _maybe_empty_cuda_cache(opt) -> None:
        if getattr(opt, "_device_type", None) != "cuda" or not torch.cuda.is_available():
            return
        if torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > (512 << 20):
            torch.cuda.empty_cache()

    orig_step = getattr(SwapAdamW, "step", None)
    if callable(orig_step) and not getattr(orig_step, "_veomni_stream_hygiene_patched", False):

        @wraps(orig_step)
        def _swap_adamw_step_clean(self, closure=None):
            _maybe_empty_cuda_cache(self)
            try:
                return orig_step(self, closure=closure)
            finally:
                cache = getattr(self, "_veomni_cached_step_tensors", None)
                if cache:
                    cache.clear()
                _maybe_empty_cuda_cache(self)

        _swap_adamw_step_clean._veomni_stream_hygiene_patched = True
        _swap_adamw_step_clean._original_step = orig_step
        SwapAdamW.step = _swap_adamw_step_clean

    orig_bucket = getattr(SwapAdamW, "_fused_adamw_bucket", None)
    if callable(orig_bucket) and not getattr(orig_bucket, "_veomni_cached_step_patched", False):

        @wraps(orig_bucket)
        def _fused_adamw_bucket_cached_steps(self, params, group):
            amsgrad = bool(group["amsgrad"])
            beta1, beta2 = group["betas"]
            device = _to_local(params[0]).device
            cache = getattr(self, "_veomni_cached_step_tensors", None)
            if cache is None:
                cache = {}
                self._veomni_cached_step_tensors = cache
            elif len(cache) > 8:
                cache.clear()
            steps = []
            for p in params:
                step = int(self._bump_step(p))
                key = (device, step)
                step_tensor = cache.get(key)
                if step_tensor is None:
                    step_tensor = torch.tensor(step, dtype=torch.float32, device=device)
                    cache[key] = step_tensor
                steps.append(step_tensor)
            torch._fused_adamw_(
                [_to_local(p) for p in params],
                [_to_local(p.grad) for p in params],
                [self._device_states[p]["exp_avg"] for p in params],
                [self._device_states[p]["exp_avg_sq"] for p in params],
                [self._device_states[p]["max_exp_avg_sq"] for p in params] if amsgrad else [],
                steps,
                lr=group["lr"],
                beta1=beta1,
                beta2=beta2,
                weight_decay=group["weight_decay"],
                eps=group["eps"],
                amsgrad=amsgrad,
                maximize=group.get("maximize", False),
            )

        _fused_adamw_bucket_cached_steps._veomni_cached_step_patched = True
        _fused_adamw_bucket_cached_steps._original_fused_adamw_bucket = orig_bucket
        SwapAdamW._fused_adamw_bucket = _fused_adamw_bucket_cached_steps


def _load_veomni_model_to_gpu_fast_factory(get_device_id, get_torch_device):
    import torch

    @torch.no_grad()
    def _load_veomni_model_to_gpu_fast(model):
        device = get_device_id()
        target = torch.device(device)
        if target.type != "cpu" and _all_movable_tensors_on_device(model, target):
            return
        model.to(device, non_blocking=True)
        _sync_current_stream(get_torch_device())

    _load_veomni_model_to_gpu_fast._fast_pinned_load_patched = True
    return _load_veomni_model_to_gpu_fast


def _patch_veomni_offload_multi_param_group() -> None:
    """Fix VeRL 0.9.1 VeOmni FSDP2 offload/reload, async activation reset, optimizer overrides, and export.

    Applies symmetrically to both default and invariant ``model_engine: veomni``
    arms (zero model arithmetic change):

    1. Resets ``_training_state = TrainingState.IDLE`` across all PyTorch 2.13
       FSDP2 ``state._fsdp_param_groups`` (e.g. multi-group FP32 ``A_log``).
    2. Replaces synchronous pageable ``model.cpu()`` / ``model.to(device)`` with
       ``non_blocking=True`` transfers backed by PyTorch's ``CachingHostAllocator``
       pinned host pool plus a single stream synchronization at phase boundaries,
       eliminating repeated host ``mmap``/page-fault/``munmap`` stalls (~1.7 -> 56 GB/s).
    3. Synchronizes and resets VeOmni async activation offload managers on CPU
       offload and after every ``forward_backward_batch`` call so pinned buffers
       and offload queues never leak across RL steps or rollout wake-up.
    4. Forwards ``VeOmniOptimizerConfig.override_optimizer_config`` (e.g.
       ``state_offload: "cpu"`` -> VeOmni ``SwapAdamW``) into VeOmni's
       ``build_optimizer`` and skips host-resident optimizers during manual
       optimizer offload/reload.
    5. Skips the redundant whole-model GPU load + offload round-trip in
       ``VeOmniEngine.get_per_tensor_param`` for FSDP2 models without custom
       checkpoint converters (matching ``FSDPEngine.get_per_tensor_param``),
       streaming pinned CPU shards lazily per tensor while skipping frozen
       CPU-offloaded PLE n-gram tables.
    """
    try:
        import torch
        from torch.distributed.tensor import DTensor
        from verl.utils.device import get_device_id, get_torch_device
        import verl.workers.engine.veomni.utils as veomni_utils
        import verl.workers.engine.veomni.transformer_impl as veomni_ti
    except ModuleNotFoundError:
        return
    except Exception as exc:
        logger.warning(
            "[veomni-compat] failed to install VeOmni offload/export hooks: %s", exc
        )
        return

    if not getattr(veomni_utils.offload_veomni_model_to_cpu, "_fast_pinned_offload_patched", False):

        @torch.no_grad()
        def _offload_veomni_model_to_cpu_fast(model, empty_cache: bool = True):
            from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
            from torch.distributed.fsdp._fully_shard._fsdp_state import _get_module_fsdp_state

            drain_async_cpu_grad_acc()
            drain_forward_pipelined_cpu_adamw()

            _reset_veomni_async_activation_offload(
                model,
                sync_streams=True,
                clear_host_pool=True,
            )
            if getattr(model, "_glm5_fp8_all_gather_enabled", False) or getattr(
                model, "_fp8_all_gather_enabled", False
            ):
                fp8_ag = sys.modules.get("invariant_kernel.integrations.veomni.fp8_all_gather")
                if fp8_ag is not None:
                    release_fp8_cache = getattr(fp8_ag, "release_glm5_fp8_weight_cache", None)
                    if callable(release_fp8_cache):
                        release_fp8_cache(model, gpu_only=True)
            _reclaim_training_caches()

            for module in model.modules():
                state = _get_module_fsdp_state(module)
                if state is None:
                    continue
                groups = getattr(state, "_fsdp_param_groups", None)
                if groups is None:
                    single = getattr(state, "_fsdp_param_group", None)
                    groups = (single,) if single is not None else ()
                for fsdp_param_group in groups:
                    if fsdp_param_group is not None:
                        fsdp_param_group._training_state = TrainingState.IDLE

            if hasattr(model, "reshard"):
                model.reshard()

            device_mod = get_torch_device()
            moved = _has_non_cpu_tensor(model)
            if moved:
                model.to("cpu", non_blocking=True)
            if moved or empty_cache:
                _sync_current_stream(device_mod)
            if empty_cache:
                gc.collect()
                if device_mod.is_available():
                    device_mod.empty_cache()
                    if hasattr(device_mod, "ipc_collect"):
                        device_mod.ipc_collect()

        _offload_veomni_model_to_cpu_fast._multi_group_patched = True
        _offload_veomni_model_to_cpu_fast._fast_pinned_offload_patched = True
        veomni_utils.offload_veomni_model_to_cpu = _offload_veomni_model_to_cpu_fast
        veomni_ti.offload_veomni_model_to_cpu = _offload_veomni_model_to_cpu_fast

    if not getattr(veomni_utils.load_veomni_model_to_gpu, "_fast_pinned_load_patched", False):
        _load_veomni_model_to_gpu_fast = _load_veomni_model_to_gpu_fast_factory(
            get_device_id, get_torch_device
        )
        veomni_utils.load_veomni_model_to_gpu = _load_veomni_model_to_gpu_fast
        veomni_ti.load_veomni_model_to_gpu = _load_veomni_model_to_gpu_fast

    if not getattr(veomni_utils.offload_veomni_optimizer, "_fast_pinned_opt_offload_patched", False):

        @torch.no_grad()
        def _offload_veomni_optimizer_fast(optimizer):
            if optimizer is None:
                return
            moved = False
            released_host_resident = False
            for opt in _iter_veomni_optimizers(optimizer):
                if _is_host_resident_optimizer(opt):
                    release_fn = getattr(opt, "_release_pending_storages", None)
                    if callable(release_fn):
                        release_fn()
                        released_host_resident = True
                    continue
                if not opt.state:
                    continue
                for param_group in opt.param_groups:
                    for param in param_group["params"]:
                        state = opt.state.get(param)
                        if not state:
                            continue
                        for key, value in state.items():
                            if isinstance(value, torch.Tensor) and value.device.type != "cpu":
                                state[key] = value.to("cpu", non_blocking=True)
                                moved = True
                        value = None
            if moved or released_host_resident:
                device_mod = get_torch_device()
                _sync_current_stream(device_mod)
                if device_mod.is_available():
                    device_mod.empty_cache()

        _offload_veomni_optimizer_fast._fast_pinned_opt_offload_patched = True
        veomni_utils.offload_veomni_optimizer = _offload_veomni_optimizer_fast
        veomni_ti.offload_veomni_optimizer = _offload_veomni_optimizer_fast

    if not getattr(veomni_utils.load_veomni_optimizer, "_fast_pinned_opt_load_patched", False):

        @torch.no_grad()
        def _load_veomni_optimizer_fast(optimizer, device_id):
            if optimizer is None:
                return
            moved = False
            for opt in _iter_veomni_optimizers(optimizer):
                if _is_host_resident_optimizer(opt):
                    continue
                if not opt.state:
                    continue
                for param_group in opt.param_groups:
                    for param in param_group["params"]:
                        state = opt.state.get(param)
                        if not state:
                            continue
                        for key, value in state.items():
                            if isinstance(value, torch.Tensor):
                                state[key] = value.to(device_id, non_blocking=True)
                                moved = True
            if moved:
                _sync_current_stream(get_torch_device())

        _load_veomni_optimizer_fast._fast_pinned_opt_load_patched = True
        veomni_utils.load_veomni_optimizer = _load_veomni_optimizer_fast
        veomni_ti.load_veomni_optimizer = _load_veomni_optimizer_fast

    engine_cls = getattr(veomni_ti, "VeOmniEngine", None)

    orig_build_opt = (
        getattr(engine_cls, "_build_optimizer", None) if engine_cls is not None else None
    )
    if orig_build_opt is not None and not getattr(orig_build_opt, "_veomni_override_opt_patched", False):

        @wraps(orig_build_opt)
        def _build_optimizer_with_overrides(self, module):
            override = getattr(self.optimizer_config, "override_optimizer_config", None)
            if not override:
                optimizer = orig_build_opt(self, module)
            else:
                from dataclasses import fields as dataclass_fields
                from veomni.arguments import OptimizerConfig

                override_dict = dict(override)
                build_kwargs: dict[str, Any] = {
                    "lr": self.optimizer_config.lr,
                    "betas": self.optimizer_config.betas,
                    "weight_decay": self.optimizer_config.weight_decay,
                    "optimizer_type": self.optimizer_config.optimizer,
                }
                for key in ("fused", "eps"):
                    if key in override_dict:
                        build_kwargs[key] = override_dict.pop(key)
                valid_fields = {f.name for f in dataclass_fields(OptimizerConfig)}
                unknown = sorted(set(override_dict) - valid_fields)
                if unknown:
                    raise ValueError(
                        f"Unknown VeOmni OptimizerConfig override key(s) {unknown}; "
                        f"valid keys include {sorted(valid_fields | {'fused', 'eps'})}"
                    )
                if override_dict:
                    opt_cfg_kwargs = {
                        "type": self.optimizer_config.optimizer,
                        "lr": self.optimizer_config.lr,
                        "betas": tuple(self.optimizer_config.betas),
                        "weight_decay": self.optimizer_config.weight_decay,
                        **override_dict,
                    }
                    if "betas" in opt_cfg_kwargs:
                        opt_cfg_kwargs["betas"] = tuple(opt_cfg_kwargs["betas"])
                    opt_cfg = OptimizerConfig(**opt_cfg_kwargs)
                    build_kwargs["optimizer_config"] = opt_cfg
                    for key in ("lr", "betas", "weight_decay"):
                        if key in override_dict:
                            build_kwargs[key] = override_dict[key]
                if bool(
                    getattr(getattr(self, "engine_config", None), "enable_fsdp_offload", False)
                ):
                    build_kwargs.setdefault("fused", True)
                optimizer = veomni_ti.build_optimizer(module, **build_kwargs)
                get_optimizer_pre_hook = getattr(module, "get_optimizer_pre_hook", None)
                if get_optimizer_pre_hook is not None:
                    optimizer_pre_hook = get_optimizer_pre_hook(
                        module, module.config, self.data_parallel_mode
                    )
                    optimizer.register_step_pre_hook(optimizer_pre_hook)

            if bool(getattr(getattr(self, "engine_config", None), "enable_fsdp_offload", False)):
                configure_cpu_offload_adamw(optimizer)
            return optimizer

        _build_optimizer_with_overrides._veomni_override_opt_patched = True
        _build_optimizer_with_overrides._original_build_optimizer = orig_build_opt
        engine_cls._build_optimizer = _build_optimizer_with_overrides

    orig_opt_step = (
        getattr(engine_cls, "optimizer_step", None) if engine_cls is not None else None
    )
    if orig_opt_step is not None and not getattr(
        orig_opt_step, "_deferred_cpu_grad_clip_patched", False
    ):

        @wraps(orig_opt_step)
        def _optimizer_step_with_deferred_clip(self, *args, **kwargs):
            if bool(getattr(getattr(self, "engine_config", None), "enable_fsdp_offload", False)):
                with deferred_cpu_grad_clip(getattr(self, "optimizer", None)):
                    return orig_opt_step(self, *args, **kwargs)
            return orig_opt_step(self, *args, **kwargs)

        _optimizer_step_with_deferred_clip._deferred_cpu_grad_clip_patched = True
        _optimizer_step_with_deferred_clip._original_optimizer_step = orig_opt_step
        engine_cls.optimizer_step = _optimizer_step_with_deferred_clip

    orig_fb = (
        getattr(engine_cls, "forward_backward_batch", None) if engine_cls is not None else None
    )
    if orig_fb is not None and not getattr(orig_fb, "_async_offload_reset_patched", False):

        @wraps(orig_fb)
        def _forward_backward_batch_with_async_reset(self, *args, **kwargs):
            try:
                return orig_fb(self, *args, **kwargs)
            finally:
                _reset_veomni_async_activation_offload(
                    getattr(self, "module", None),
                    sync_streams=False,
                )

        _forward_backward_batch_with_async_reset._async_offload_reset_patched = True
        _forward_backward_batch_with_async_reset._original_forward_backward_batch = orig_fb
        engine_cls.forward_backward_batch = _forward_backward_batch_with_async_reset

    orig_export = getattr(engine_cls, "get_per_tensor_param", None) if engine_cls is not None else None
    if orig_export is not None and not getattr(orig_export, "_fast_fsdp2_export_patched", False):

        @wraps(orig_export)
        def _fast_get_per_tensor_param(self, **kwargs):
            converter = veomni_ti.get_checkpoint_tensor_converter(self.module)
            if converter is not None and hasattr(converter, "export_weights"):
                return orig_export(self, **kwargs)

            if veomni_ti.fsdp_version(self.module) != 2:
                return orig_export(self, **kwargs)

            if (
                self._is_offload_param
                and not getattr(self, "_uses_fsdp2_cpu_offload_policy", False)
                and _has_non_cpu_tensor(self.module)
            ):
                veomni_ti.offload_veomni_model_to_cpu(self.module)

            params = self.module.state_dict()
            params = veomni_ti.convert_weight_keys(
                params, getattr(self.module, "_fsdp_wrapped_module", self.module)
            )
            frozen_cpu_ple = {
                name
                for name, p in self.module.named_parameters()
                if getattr(p, "_qwen38_ple_cpu_offloaded", False) and not p.requires_grad
            }

            ps = veomni_ti.parallel_state.get_parallel_state()
            model_type = getattr(self.module.config, "model_type", "default")
            process_func = veomni_utils.get_moe_param_handler(model_type, ps.ep_enabled)
            device = veomni_ti.get_device_id()

            def param_generator():
                nonlocal params
                unsharded_tensor = None
                tensor = None
                try:
                    for name, param in params.items():
                        if name in frozen_cpu_ple:
                            continue
                        if isinstance(param, DTensor):
                            unsharded_tensor = param.to(device, non_blocking=True).full_tensor()
                        else:
                            unsharded_tensor = param.to(device, non_blocking=True)

                        is_expert_layer = "mlp.experts." in name
                        is_proj = any(
                            p in name for p in ("down_proj", "gate_proj", "up_proj", "gate_up_proj")
                        )

                        if is_expert_layer and is_proj and ps.ep_enabled:
                            ep_rank, ep_size = ps.ep_rank, ps.ep_size
                            for src_ep_rank in range(ep_size):
                                tensor = (
                                    unsharded_tensor
                                    if src_ep_rank == ep_rank
                                    else torch.empty_like(unsharded_tensor)
                                )
                                torch.distributed.broadcast(
                                    tensor, group_src=src_ep_rank, group=ps.ep_group
                                )
                                yield from process_func(
                                    name, tensor, expert_id_base=src_ep_rank * tensor.size(0)
                                )
                                tensor = None
                        elif is_expert_layer:
                            yield from process_func(name, unsharded_tensor, expert_id_base=0)
                        else:
                            yield name, unsharded_tensor
                        unsharded_tensor = None
                finally:
                    params = None
                    unsharded_tensor = None
                    tensor = None
                    _reclaim_veomni_actor_hbm(self.module)

            stream = param_generator()
            if getattr(self, "_rollout_weight_quantizer", None) is not None:
                stream = self._quantize_for_rollout(stream)
            return stream, None

        _fast_get_per_tensor_param._fast_fsdp2_export_patched = True
        _fast_get_per_tensor_param._original_get_per_tensor_param = orig_export
        engine_cls.get_per_tensor_param = _fast_get_per_tensor_param

    _patch_veomni_worker_and_trainer_lifecycle(veomni_ti)
    _patch_swap_adamw_stream_hygiene()


@contextmanager
def temporarily_exclude_no_split_modules(
    module: Any,
    excluded_class_names: Sequence[str],
) -> Iterator[None]:
    """Strip ``excluded_class_names`` from ``_no_split_modules`` on ``module`` and submodels during FSDP2 wrap.

    VeOmni's ``parallelize_model_fsdp2`` takes the union
    ``set(model._no_split_modules) | set(basic_modules)``, so omitting a frozen
    vision encoder layer from ``basic_modules`` alone is a no-op unless
    ``_no_split_modules`` is also filtered around wrapping.
    """
    excluded = frozenset(excluded_class_names)
    if not excluded:
        yield
        return

    import torch

    targets: list[torch.nn.Module] = [module]
    inner = getattr(module, "model", None)
    if isinstance(inner, torch.nn.Module):
        targets.append(inner)
        vt = getattr(inner, "vision_tower", None)
        if isinstance(vt, torch.nn.Module):
            targets.append(vt)
    vt_top = getattr(module, "vision_tower", None)
    if isinstance(vt_top, torch.nn.Module):
        targets.append(vt_top)

    saved: list[tuple[torch.nn.Module, bool, Any]] = []
    seen_ids: set[int] = set()
    for target in targets:
        tid = id(target)
        if tid in seen_ids:
            continue
        seen_ids.add(tid)
        cur = getattr(target, "_no_split_modules", None)
        if isinstance(cur, (list, tuple, set)):
            has_own = "_no_split_modules" in target.__dict__
            saved.append((target, has_own, cur))
            filtered = [name for name in cur if name not in excluded]
            target._no_split_modules = filtered
    try:
        yield
    finally:
        for target, has_own, orig in saved:
            if has_own:
                target._no_split_modules = orig
            else:
                try:
                    delattr(target, "_no_split_modules")
                except AttributeError:
                    target._no_split_modules = orig


__all__ = [
    "_is_host_resident_optimizer",
    "_reset_veomni_async_activation_offload",
    "install_veomni_verl_compat",
    "patch_verl_multimodal_processor_placeholder_compat",
    "temporarily_exclude_no_split_modules",
]
