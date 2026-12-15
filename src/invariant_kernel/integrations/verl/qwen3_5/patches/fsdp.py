# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""FSDP construction contract for the multimodal Qwen3.5 RL candidate."""

from __future__ import annotations

import json
from typing import Any

import torch

from ..._common import is_qwen35_config, native_fp32_param_groups


def _print_rank0(message: str) -> None:
    import os

    if os.environ.get("RANK", "0") == "0":
        print(message, flush=True)


class _Qwen35VeRLModelFactory:
    """Construct the model-gate-qualified full multimodal HF candidate."""

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs):
        from invariant_kernel.integrations.transformers.qwen3_5.modeling import (
            load_qwen35_hf_multimodal_forward_model,
        )

        config = kwargs.pop("config", None)
        if getattr(config, "model_type", None) != "qwen3_5_moe":
            raise RuntimeError(
                "Qwen3.5 VeRL candidate requires the official qwen3_5_moe "
                "multimodal config"
            )
        dtype = kwargs.pop("torch_dtype", kwargs.pop("dtype", torch.bfloat16))
        if dtype not in (torch.bfloat16, torch.float32):
            raise RuntimeError(
                "Qwen3.5 VeRL parameter storage requires BF16 or FP32"
            )
        # Load persistent state directly in its requested dtype: checkpoint
        # GDN norm weights contain FP32 values that must not be rounded before
        # optimizer accumulation. Native FSDP owns BF16 forward materialization.
        model = load_qwen35_hf_multimodal_forward_model(
            pretrained_model_name_or_path,
            config=config,
            dtype=dtype,
            **kwargs,
        )
        visual = getattr(getattr(model, "model", None), "visual", None)
        if visual is None:
            visual = getattr(model, "visual", None)
        if visual is None:
            raise RuntimeError("Qwen3.5 VeRL candidate could not resolve the visual tower")
        visual.requires_grad_(False)
        model._qwen35_verl_frozen_visual_parameters = sum(
            parameter.numel() for parameter in visual.parameters()
        )
        return model


def _patch_verl_qwen35_auto_model_class() -> None:
    from verl.utils import model as model_utils

    current = model_utils.get_hf_auto_model_class
    if getattr(current, "_qwen35_invariant_patched", False):
        return

    def _wrapped_get_hf_auto_model_class(hf_config):
        if is_qwen35_config(hf_config):
            return _Qwen35VeRLModelFactory
        return current(hf_config)

    _wrapped_get_hf_auto_model_class._qwen35_invariant_patched = True
    _wrapped_get_hf_auto_model_class._original_get_hf_auto_model_class = current
    model_utils.get_hf_auto_model_class = _wrapped_get_hf_auto_model_class


def _resolve_model_precision(engine_config: Any) -> None:
    from verl.utils.torch_dtypes import PrecisionType

    configured = getattr(engine_config, "model_dtype", None)
    if configured is None:
        configured = "bf16" if engine_config.forward_only else "fp32"
        object.__setattr__(engine_config, "model_dtype", configured)
        _print_rank0(f"Configured Qwen3.5 VeRL model_dtype={configured}")
    if PrecisionType.to_dtype(configured) not in (torch.bfloat16, torch.float32):
        raise RuntimeError(
            "Qwen3.5 invariant VeRL parameter storage requires BF16 or FP32"
        )
    mixed = getattr(engine_config, "mixed_precision", None) or {}
    if PrecisionType.to_dtype(mixed.get("param_dtype", "bf16")) is not torch.bfloat16:
        raise RuntimeError("Qwen3.5 invariant VeRL requires BF16 forward materialization")
    if PrecisionType.to_dtype(mixed.get("reduce_dtype", "fp32")) is not torch.float32:
        raise RuntimeError("Qwen3.5 invariant VeRL requires FP32 gradient reduction")


def _qwen35_a_log_parameters(module: torch.nn.Module) -> set[torch.nn.Parameter]:
    return {
        parameter
        for name, parameter in module.named_parameters()
        if name.endswith(".A_log")
    }


def _validate_qwen35_a_log_parameters(
    parameters: set[torch.nn.Parameter],
) -> None:
    if len(parameters) != 30 or sum(parameter.numel() for parameter in parameters) != 960:
        raise RuntimeError(
            "Qwen3.5 VeRL expected exactly 30 FP32 A_log Parameters / 960 scalars"
        )
    if any(parameter.dtype is not torch.float32 for parameter in parameters):
        raise RuntimeError("Qwen3.5 VeRL A_log Parameters must remain FP32")


def _qwen35_visual_module(module: torch.nn.Module) -> torch.nn.Module:
    visual = getattr(getattr(module, "model", None), "visual", None)
    if visual is None:
        visual = getattr(module, "visual", None)
    if not isinstance(visual, torch.nn.Module):
        raise RuntimeError("Qwen3.5 VeRL candidate could not resolve the visual tower")
    return visual


def _qwen35_visual_parameters(
    module: torch.nn.Module,
) -> set[torch.nn.Parameter]:
    return set(_qwen35_visual_module(module).parameters())


def _restore_qwen35_compute_buffers(module: torch.nn.Module) -> None:
    # Native module.to(model_dtype) also casts buffers. FSDP2's param_dtype
    # only controls Parameters, while vLLM's vision rotary requires its
    # non-persistent cos/sin cache to match the BF16 query/key dtype. This cache
    # was constructed in BF16, so undoing the FP32 promotion is byte-exact.
    visual = _qwen35_visual_module(module)
    cache = visual._qwen35_vllm_cos_sin_cache
    visual._qwen35_vllm_cos_sin_cache = cache.to(dtype=torch.bfloat16)


def _qwen35_direct_weight_fsdp_children(
    module: torch.nn.Module,
) -> set[torch.nn.Module]:
    """Modules whose Parameters are read without invoking their forward hook.

    The invariant ViT passes ``visual.pos_embed.weight`` directly to vLLM's
    Triton interpolation kernel.  VeRL's generic FSDP2 selector independently
    wraps every ``nn.Embedding``; doing that here leaves the weight sharded
    because ``pos_embed.forward`` is never called to trigger its unshard hook.
    Keep this one child under the root FSDP unit instead.
    """
    visual = _qwen35_visual_module(module)
    pos_embed = getattr(visual, "pos_embed", None)
    if not isinstance(pos_embed, torch.nn.Module):
        raise RuntimeError("Qwen3.5 VeRL candidate has no visual pos_embed module")
    return {pos_embed}


def _configure_qwen35_module(module: torch.nn.Module, engine_config: Any) -> None:
    from invariant_kernel.kernels.gdn.fla_backward import (
        validate_fla_backward_source,
    )
    from invariant_kernel.integrations.transformers.qwen3_5.modeling import (
        install_qwen35_hf_forward,
        preserve_qwen35_a_log_across_module_to,
    )

    preserve_qwen35_a_log_across_module_to(module)
    _restore_qwen35_compute_buffers(module)
    census = install_qwen35_hf_forward(module, strict=True)
    module.config.use_cache = False
    fla_revision = None
    if not bool(getattr(engine_config, "forward_only", False)):
        fla_source = validate_fla_backward_source()
        fla_revision = fla_source["revision"]
    a_log_parameters = _qwen35_a_log_parameters(module)
    _validate_qwen35_a_log_parameters(a_log_parameters)
    visual_parameters = _qwen35_visual_parameters(module)
    if not visual_parameters or any(parameter.requires_grad for parameter in visual_parameters):
        raise RuntimeError("Qwen3.5 VeRL visual Parameters must be present and frozen")
    # A_log stays in native FSDP with a separate FP32 parameter group.
    # The frozen visual tower remains managed, with unchanged checkpoint keys.
    module._qwen35_native_fsdp_precision = True
    audit = {
        "candidate": "qwen3.5-35b-a3b-multimodal",
        "census": census,
        "fsdp_strategy": getattr(engine_config, "strategy", None),
        "frozen_visual_parameters": int(
            getattr(module, "_qwen35_verl_frozen_visual_parameters", 0)
        ),
        "fsdp_managed_fp32_parameters": len(a_log_parameters),
        "fsdp_managed_fp32_scalars": sum(p.numel() for p in a_log_parameters),
        "fsdp_managed_frozen_visual_parameters": sum(p.numel() for p in visual_parameters),
        "gradient_sync": "native_fsdp2",
        "selected_logprob_provider": "qwen35_fixed_dag_selected_logprobs",
        "gdn_backward": (
            {"provider": "fla_chunk_vjp", "source_revision": fla_revision}
            if fla_revision is not None
            else {"provider": "forward_only"}
        ),
    }
    module._qwen35_invariant_training_route_audit = audit
    _print_rank0(
        "QWEN35_INVARIANT_TRAINING_ROUTE "
        + json.dumps(audit, sort_keys=True, separators=(",", ":"))
    )


def _config_flag(config, key: str, default: bool = False) -> bool:
    value = config.get(key, None) if hasattr(config, "get") else getattr(config, key, None)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _disable_forced_ref_cpu_offload(model, fsdp_kwargs, config):
    """Honour ``ref.fsdp_config.param_offload=False`` on the reference engine.

    veRL's FSDP2 engine attaches ``CPUOffloadPolicy`` whenever ``forward_only``
    is set, and clears its own ``_is_offload_param``/``_is_offload_optimizer``
    while doing so, which silently overrides the declared setting: a reference
    tower configured to stay resident is offloaded anyway. Drop the policy when
    nothing actually asked for it, and mark the model so the state-dict load
    below does not push the parameters back to CPU.
    """
    if fsdp_kwargs.get("offload_policy") is None:
        return fsdp_kwargs
    if not _config_flag(config, "forward_only", default=False):
        return fsdp_kwargs
    if _config_flag(config, "param_offload", default=False) or _config_flag(
            config, "offload_policy", default=False):
        return fsdp_kwargs

    fsdp_kwargs = dict(fsdp_kwargs)
    fsdp_kwargs["offload_policy"] = None
    model._qwen35_disable_load_cpu_offload = True
    _print_rank0("Disabled veRL FSDP2 forced ref CPU offload because "
                 "ref.fsdp_config.param_offload=False")
    return fsdp_kwargs


def _patch_verl_qwen35_fsdp2_apply() -> None:
    from verl.utils import fsdp_utils
    from verl.workers.engine.fsdp import transformer_impl

    current = transformer_impl.apply_fsdp2
    if getattr(current, "_qwen35_invariant_patched", False):
        return

    if not getattr(transformer_impl.fsdp2_load_full_state_dict,
                   "_qwen35_invariant_patched", False):
        original_load_full_state_dict = transformer_impl.fsdp2_load_full_state_dict

        def _wrapped_load_full_state_dict(model, full_state, device_mesh=None, cpu_offload=None):
            if getattr(model, "_qwen35_disable_load_cpu_offload", False):
                cpu_offload = None
            return original_load_full_state_dict(model, full_state, device_mesh, cpu_offload)

        _wrapped_load_full_state_dict._qwen35_invariant_patched = True
        _wrapped_load_full_state_dict._original_fsdp2_load_full_state_dict = (
            original_load_full_state_dict)
        transformer_impl.fsdp2_load_full_state_dict = _wrapped_load_full_state_dict

    def _wrapped_apply_fsdp2(model, fsdp_kwargs, config):
        fsdp_kwargs = _disable_forced_ref_cpu_offload(model, fsdp_kwargs, config)
        if not getattr(model, "_qwen35_native_fsdp_precision", False):
            return current(model, fsdp_kwargs, config)

        a_logs = _qwen35_a_log_parameters(model)
        _validate_qwen35_a_log_parameters(a_logs)
        if fsdp_kwargs.get("ignored_params"):
            raise RuntimeError("Qwen3.5 native FSDP must own every Parameter")
        default_names = getattr(model, "_no_split_modules", None)
        class_names = config.get("wrap_policy", {}).get(
            "transformer_layer_cls_to_wrap", default_names)
        if isinstance(class_names, (str, set)):
            class_names = [class_names] if isinstance(class_names, str) else list(class_names)
        modules = fsdp_utils._select_fsdp2_wrap_targets(model, class_names)
        direct_weight_children = _qwen35_direct_weight_fsdp_children(model)
        wrapped = []
        with native_fp32_param_groups(a_logs):
            for child in modules:
                if child in direct_weight_children:
                    continue
                with fsdp_utils.maybe_patch_fsdp_module(child):
                    fsdp_utils.fully_shard(child, **fsdp_kwargs)
                wrapped.append(child)
            with fsdp_utils.maybe_patch_fsdp_module(model):
                fsdp_utils.fully_shard(model, **fsdp_kwargs)
        if config.get("forward_prefetch", False):
            for child, following in zip(wrapped, wrapped[1:]):
                if hasattr(child, "set_modules_to_forward_prefetch"):
                    child.set_modules_to_forward_prefetch([following])
        _print_rank0("Configured Qwen3.5 native FSDP2 ownership for all Parameters; "
                     "30 A_log Parameters use native FP32 groups")

    _wrapped_apply_fsdp2._qwen35_invariant_patched = True
    _wrapped_apply_fsdp2._original_apply_fsdp2 = current
    transformer_impl.apply_fsdp2 = _wrapped_apply_fsdp2


def _patch_verl_qwen35_activation_offload() -> None:
    """Group veRL activation offload by the Qwen3.5 text decoder layers only.

    veRL's ``enable_activation_offloading`` wraps every FSDP unit except
    ``nn.Embedding`` and sizes its offload windows by that count, assuming each
    unit commits once per forward. On the multimodal candidate the list also
    holds the frozen vision blocks, which text-only RL never calls, and the
    separately sharded ``lm_head``. The chunked scoring head returns a dict of
    log-probs. Under gradient checkpointing veRL runs each unit in reentrant
    ``torch.utils.checkpoint``, which drops autograd for non-tensor outputs, so
    the loss has no grad_fn. The dict also skips its group commit's backward.
    This builds veRL's own handler over the decoder layers, which are exactly
    the per-forward commits. The head keeps its own block checkpointing
    (``chunked_output``), and the frozen vision tower saves no activations.
    """
    from verl.workers.engine.fsdp import transformer_impl

    current = transformer_impl.enable_activation_offloading
    if getattr(current, "_qwen35_invariant_patched", False):
        return

    def _wrapped_enable_activation_offloading(model, strategy, enable_ckpt=False):
        if not getattr(model, "_qwen35_chunked_output_installed", False):
            return current(model, strategy, enable_ckpt)
        from torch.distributed.fsdp import FSDPModule
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from verl.utils.activation_offload import (
            ActivationHandler,
            FSDPParameterFilter,
            get_activation_offload_context,
        )

        from invariant_kernel.integrations.transformers.qwen3_5.modeling import _text_model

        if strategy not in ("fsdp", "fsdp2"):
            raise RuntimeError("activation offloading only supports fsdp strategy")
        layers = list(_text_model(model).layers)
        if len(layers) < 3 or not all(isinstance(layer, FSDP | FSDPModule) for layer in layers):
            raise RuntimeError("Qwen3.5 activation offload requires FSDP-wrapped text decoder layers")
        tensor_filter = FSDPParameterFilter()
        context, sync_func = get_activation_offload_context(len(layers) - 1, len(layers), tensor_filter)
        if enable_ckpt:
            # As in veRL: its checkpoint replaces the Transformers one.
            for module in model.modules():
                if hasattr(module, "gradient_checkpointing_disable"):
                    module.gradient_checkpointing_disable()
        handler = ActivationHandler(context, sync_func, tensor_filter, enable_ckpt)
        for layer in layers:
            handler.wrap_module_forward_method(
                layer._fsdp_wrapped_module if isinstance(layer, FSDP) else layer)
        _print_rank0(f"Qwen3.5 activation offload groups: {len(layers)} text decoder layers")

    _wrapped_enable_activation_offloading._qwen35_invariant_patched = True
    _wrapped_enable_activation_offloading._original_enable_activation_offloading = current
    transformer_impl.enable_activation_offloading = _wrapped_enable_activation_offloading


def _patch_verl_qwen35_fsdp_build_module() -> None:
    from verl.workers.engine.fsdp import transformer_impl
    from .publication import _patch_verl_qwen35_parameter_export

    _patch_verl_qwen35_parameter_export()
    _patch_verl_qwen35_auto_model_class()
    _patch_verl_qwen35_fsdp2_apply()
    _patch_verl_qwen35_activation_offload()
    engine_cls = transformer_impl.FSDPEngine
    current = engine_cls._build_module
    if getattr(current, "_qwen35_invariant_patched", False):
        return

    def _wrapped_build_module(self):
        hf_config = getattr(getattr(self, "model_config", None), "hf_config", None)
        if not is_qwen35_config(hf_config):
            return current(self)

        engine_config = getattr(self, "engine_config", None)
        if getattr(engine_config, "strategy", None) != "fsdp2":
            raise RuntimeError("Qwen3.5 invariant VeRL currently admits FSDP2 only")
        _resolve_model_precision(engine_config)
        # Admits both dense right-padded batches and use_remove_padding=True
        # packed [1, T_packed] batches isolated by per-subsequence cu_seqlens.
        if int(getattr(self, "ulysses_sequence_parallel_size", 1)) != 1:
            raise RuntimeError("Qwen3.5 invariant VeRL does not admit sequence parallelism")
        model_config = getattr(self, "model_config", None)
        if bool(getattr(model_config, "use_liger", False)):
            raise RuntimeError("Qwen3.5 invariant VeRL requires model.use_liger=false")
        if bool(getattr(model_config, "use_fused_kernels", False)):
            raise RuntimeError(
                "Qwen3.5 invariant VeRL requires model.use_fused_kernels=false"
            )

        module = current(self)
        _configure_qwen35_module(module, engine_config)
        return module

    _wrapped_build_module._qwen35_invariant_patched = True
    _wrapped_build_module._original_build_module = current
    engine_cls._build_module = _wrapped_build_module


__all__ = ["_patch_verl_qwen35_fsdp_build_module"]
