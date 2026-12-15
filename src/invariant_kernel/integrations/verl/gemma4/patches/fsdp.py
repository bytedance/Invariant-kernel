# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Gemma4 zero-safe wrapper and FSDP2 patches for veRL."""

from invariant_kernel.integrations.transformers.gemma4.attention import apply_gemma4_attention_backend

from invariant_kernel.integrations.verl.gemma4.patches.common import *  # noqa: F403


def _load_json_file(path: str) -> dict:
    import json

    with open(path) as f:
        return json.load(f)


def _gemma4_vision_param_name(name: str) -> bool:
    return "vision_model" in name or "vision_tower" in name or "image_encoder" in name

def _freeze_gemma4_vision_tower(module, *, fp32_storage=False) -> tuple[int, int]:
    import torch

    frozen_params = 0
    bf16_params = 0
    for name, parameter in module.named_parameters():
        if not _gemma4_vision_param_name(name):
            continue
        parameter.requires_grad = False
        frozen_params += parameter.numel()
        if not fp32_storage and torch.is_floating_point(parameter) and parameter.dtype != torch.bfloat16:
            parameter.data = parameter.data.to(torch.bfloat16)
            bf16_params += 1
    return frozen_params, bf16_params


def _validate_fp32_storage(module) -> None:
    import torch

    wrong = [(name, str(parameter.dtype)) for name, parameter in module.named_parameters()
             if parameter.is_floating_point() and parameter.dtype is not torch.float32]
    if wrong:
        raise RuntimeError(f"Gemma4 FP32 persistent storage has non-FP32 Parameters: {wrong[:8]}")

def _upcast_trainable_floating_parameters(module) -> dict[str, int]:
    from collections import Counter

    import torch

    counts = Counter()
    for parameter in module.parameters():
        if not parameter.requires_grad or not torch.is_floating_point(parameter):
            continue
        before = str(parameter.dtype)
        if parameter.dtype != torch.float32:
            parameter.data = parameter.data.float()
        counts[f"{before}->torch.float32"] += 1
    return dict(counts)

def _gemma4_frozen_vision_params(module) -> set:
    return {
        parameter
        for name, parameter in module.named_parameters()
        if _gemma4_vision_param_name(name) and not parameter.requires_grad
    }

def _dtensor_full_tensor_with_all_gather(dtensor):
    """Fallback for DTensor.full_tensor() when NCCL lacks functional coalesced all-gather."""
    import torch
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("torch.distributed is not initialized")

    local_tensor = dtensor.to_local().contiguous()
    mesh = dtensor.device_mesh
    placements = tuple(dtensor.placements)
    current_tensor = local_tensor

    for mesh_dim, placement in enumerate(placements):
        if placement.is_replicate():
            continue
        if not placement.is_shard() or not hasattr(placement, "_maybe_pad_tensor"):
            raise RuntimeError(f"Unsupported DTensor placement for NCCL fallback: {placement!r}")

        shard_dim = placement.dim
        if shard_dim < 0:
            shard_dim += len(dtensor.shape)

        group_size = mesh.size(mesh_dim=mesh_dim)
        logical_dim_size = int(dtensor.shape[shard_dim])
        padded_tensor = placement._maybe_pad_tensor(current_tensor, logical_dim_size, group_size).contiguous()
        gathered = [torch.empty_like(padded_tensor) for _ in range(group_size)]
        dist.all_gather(gathered, padded_tensor, group=mesh.get_group(mesh_dim=mesh_dim))
        current_tensor = torch.cat(gathered, dim=shard_dim)
        current_tensor = placement._maybe_unpad_tensor(current_tensor, logical_dim_size, group_size).contiguous()

    return current_tensor

def _patch_dtensor_full_tensor_nccl_fallback() -> None:
    from torch.distributed.tensor import DTensor

    if getattr(DTensor.full_tensor, "_gemma4_nccl_all_gather_fallback_patched", False):
        return

    original_full_tensor = DTensor.full_tensor

    def _wrapped_full_tensor(self, *args, **kwargs):
        try:
            return original_full_tensor(self, *args, **kwargs)
        except RuntimeError as error:
            message = str(error)
            if "allgather_into_tensor_coalesced" not in message:
                raise
            if kwargs.get("grad_placements") is not None:
                raise
            local_tensor = getattr(self, "_local_tensor", None)
            if getattr(local_tensor, "requires_grad", False):
                raise
            try:
                return _dtensor_full_tensor_with_all_gather(self)
            except Exception as fallback_error:
                raise RuntimeError("DTensor.full_tensor NCCL all_gather fallback failed") from fallback_error

    _wrapped_full_tensor._gemma4_nccl_all_gather_fallback_patched = True
    _wrapped_full_tensor._original_full_tensor = original_full_tensor
    DTensor.full_tensor = _wrapped_full_tensor

class _Gemma4VeRLModelFactory:
    """Verify the official checkpoint and use a construction-only SDPA frontend."""

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs):
        from invariant_kernel.integrations.transformers.gemma4.modeling import (
            Gemma4ForConditionalGenerationWithSparseSFTLoss,
        )
        from invariant_kernel.models.gemma4_26b_a4b import verify_checkpoint

        verify_checkpoint(pretrained_model_name_or_path)
        requested_attention = kwargs.pop("attn_implementation", "sdpa")
        if requested_attention != "sdpa":
            raise RuntimeError(
                "Gemma4 invariant VeRL requires attn_implementation='sdpa' "
                "during construction; triton_gqa owns the installed arithmetic"
            )
        return Gemma4ForConditionalGenerationWithSparseSFTLoss.from_pretrained(
            pretrained_model_name_or_path,
            attn_implementation="sdpa",
            **kwargs,
        )


def _patch_verl_gemma4_auto_model_class() -> None:
    from verl.utils import model as model_utils

    if getattr(model_utils.get_hf_auto_model_class, "_gemma4_zero_safe_patched", False):
        return

    original_get_hf_auto_model_class = model_utils.get_hf_auto_model_class

    def _wrapped_get_hf_auto_model_class(hf_config):
        if _is_gemma4_config(hf_config):
            return _Gemma4VeRLModelFactory
        return original_get_hf_auto_model_class(hf_config)

    _wrapped_get_hf_auto_model_class._gemma4_zero_safe_patched = True
    _wrapped_get_hf_auto_model_class._original_get_hf_auto_model_class = original_get_hf_auto_model_class
    model_utils.get_hf_auto_model_class = _wrapped_get_hf_auto_model_class


def _patch_verl_fsdp_checkpoint_world_size_remap() -> None:
    from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager

    if getattr(FSDPCheckpointManager.load_checkpoint, "_gemma4_world_size_remap_patched", False):
        return

    original_load_checkpoint = FSDPCheckpointManager.load_checkpoint

    def _is_model_only_load(self) -> bool:
        return bool(self.should_load_model and not self.should_load_optimizer and not self.should_load_extra)

    def _saved_world_size(local_path: str) -> int | None:
        import os

        config_path = os.path.join(local_path, "fsdp_config.json")
        if not os.path.exists(config_path):
            return None
        try:
            return int(_load_json_file(config_path).get("world_size", 0))
        except Exception:
            return None

    def _load_remapped_dtensor_state_dict_for_current_rank(self, local_path: str, saved_world_size: int) -> None:
        import os

        import torch
        from torch.distributed.tensor import DTensor
        from verl.utils.fs import copy_to_local

        current_world_size = int(self.world_size)
        rank = int(self.rank)
        if saved_world_size <= current_world_size or saved_world_size % current_world_size != 0:
            raise RuntimeError(
                "Gemma4 FSDP checkpoint world-size remap currently supports model-only loads "
                f"from a larger divisible world size, got saved={saved_world_size}, current={current_world_size}"
            )

        shards_per_rank = saved_world_size // current_world_size
        old_rank_start = rank * shards_per_rank
        old_rank_end = old_rank_start + shards_per_rank

        # Current model state gives the target DTensor mesh/placements for this worker world-size.
        target_state = self.model.state_dict()
        loaded_by_old_rank: dict[int, dict] = {}

        for old_rank in range(old_rank_start, old_rank_end):
            old_path = os.path.join(local_path, f"model_world_size_{saved_world_size}_rank_{old_rank}.pt")
            loaded_by_old_rank[old_rank] = torch.load(copy_to_local(old_path), map_location="cpu", weights_only=False)

        with torch.no_grad():
            for key, target_value in target_state.items():
                old_values = [loaded_by_old_rank[old_rank][key] for old_rank in range(old_rank_start, old_rank_end)]
                first = old_values[0]
                if isinstance(first, DTensor):
                    placement = tuple(first.placements)
                    if len(placement) != 1 or not placement[0].is_shard():
                        raise RuntimeError(f"Unsupported DTensor placement for {key}: {placement!r}")
                    shard_dim = int(placement[0].dim)
                    if shard_dim < 0:
                        shard_dim += len(first.shape)
                    source_tensor = torch.cat([value.to_local() for value in old_values], dim=shard_dim).contiguous()
                    target_tensor = target_value.to_local()
                else:
                    source_tensor = first
                    target_tensor = target_value
                if tuple(source_tensor.shape) != tuple(target_tensor.shape):
                    raise RuntimeError(
                        f"Checkpoint shard shape mismatch for {key}: "
                        f"source={tuple(source_tensor.shape)}, target={tuple(target_tensor.shape)}"
                    )
                target_tensor.copy_(
                    source_tensor.to(device=target_tensor.device, dtype=target_tensor.dtype, non_blocking=True)
                )

    def _wrapped_load_checkpoint(self, local_path: str, hdfs_path: str = None, del_local_after_load=False):
        import os

        if local_path is None:
            return original_load_checkpoint(self, local_path, hdfs_path, del_local_after_load)

        expected_model_path = os.path.join(local_path, f"model_world_size_{self.world_size}_rank_{self.rank}.pt")
        saved_world_size = _saved_world_size(local_path)
        if (
            _is_model_only_load(self)
            and saved_world_size
            and saved_world_size != self.world_size
            and not os.path.exists(expected_model_path)
        ):
            import torch.distributed

            _load_remapped_dtensor_state_dict_for_current_rank(self, local_path, saved_world_size)
            _print_rank0(  # noqa: F405
                "Loaded Gemma4 FSDP model checkpoint with world-size remap: "
                f"saved_world_size={saved_world_size}, current_world_size={self.world_size}, local_path={local_path}"
            )
            torch.distributed.barrier()
            return

        return original_load_checkpoint(self, local_path, hdfs_path, del_local_after_load)

    _wrapped_load_checkpoint._gemma4_world_size_remap_patched = True
    _wrapped_load_checkpoint._original_load_checkpoint = original_load_checkpoint
    FSDPCheckpointManager.load_checkpoint = _wrapped_load_checkpoint


def _patch_verl_fsdp2_apply() -> None:
    from verl.utils import fsdp_utils
    from verl.workers.engine.fsdp import transformer_impl

    if not getattr(transformer_impl.fsdp2_load_full_state_dict, "_gemma4_fsdp2_load_contract_patched", False):
        original_load_full_state_dict = transformer_impl.fsdp2_load_full_state_dict

        def _wrapped_fsdp2_load_full_state_dict(model, full_state, device_mesh=None, cpu_offload=None):
            if not _is_gemma4_config(getattr(model, "config", None)):
                if getattr(model, "_gemma4_verl_fsdp2_disable_load_cpu_offload", False):
                    cpu_offload = None
                return original_load_full_state_dict(model, full_state, device_mesh, cpu_offload)

            import torch
            import torch.distributed as dist
            from packaging import version
            from verl.utils.device import get_device_id

            if version.parse(torch.__version__) >= version.parse("2.7.0"):
                from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
            else:
                from verl.third_party.torch.distributed.checkpoint.state_dict import (
                    StateDictOptions,
                    set_model_state_dict,
                )

            if getattr(model, "_gemma4_verl_fsdp2_disable_load_cpu_offload", False):
                cpu_offload = None

            if dist.get_rank() == 0:
                model = model.to(device=get_device_id(), non_blocking=True)
            else:
                model = model.to_empty(device=get_device_id())

            should_cpu_offload = cpu_offload is not None
            options = StateDictOptions(full_state_dict=True, cpu_offload=should_cpu_offload, broadcast_from_rank0=True)
            set_model_state_dict(model, full_state, options=options)

            # Gemma4 rotary buffers are registered from set(config.layer_types) in
            # Transformers; sort by name so every rank uses the same broadcast order.
            named_buffers = sorted(model.named_buffers(), key=lambda item: item[0])
            for name, buf in named_buffers:
                dist.broadcast(buf, src=0)
            _print_rank0(f"Configured Gemma4 veRL FSDP2 deterministic buffer broadcast: {len(named_buffers)} buffers")

            if should_cpu_offload:
                model.to("cpu", non_blocking=True)
                for buf in model.buffers():
                    buf.data = buf.data.to(get_device_id())

        _wrapped_fsdp2_load_full_state_dict._gemma4_fsdp2_load_contract_patched = True
        _wrapped_fsdp2_load_full_state_dict._original_fsdp2_load_full_state_dict = original_load_full_state_dict
        transformer_impl.fsdp2_load_full_state_dict = _wrapped_fsdp2_load_full_state_dict
        fsdp_utils.fsdp2_load_full_state_dict = _wrapped_fsdp2_load_full_state_dict

    if getattr(transformer_impl.apply_fsdp2, "_gemma4_fsdp2_contract_patched", False):
        return

    original_apply_fsdp2 = transformer_impl.apply_fsdp2

    def _cuda_memory_summary() -> str:
        try:
            import torch

            if not torch.cuda.is_available():
                return ""
            device = torch.cuda.current_device()
            allocated_gb = torch.cuda.memory_allocated(device) / (1024**3)
            reserved_gb = torch.cuda.memory_reserved(device) / (1024**3)
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(device)
            except TypeError:
                free_bytes, total_bytes = torch.cuda.mem_get_info()
            free_gb = free_bytes / (1024**3)
            total_gb = total_bytes / (1024**3)
            return (
                f" allocated_gb={allocated_gb:.2f} reserved_gb={reserved_gb:.2f}"
                f" free_gb={free_gb:.2f} total_gb={total_gb:.2f}"
            )
        except Exception as error:
            return f" memory_summary_error={error.__class__.__name__}"

    def _patched_mp_policy(policy, config):
        if policy is None:
            return policy

        cast_forward_inputs = _config_bool(
            config,
            "cast_forward_inputs",
            default=False,
        )
        output_dtype = getattr(policy, "output_dtype", None) or getattr(policy, "param_dtype", None)
        if (
            getattr(policy, "cast_forward_inputs", None) == cast_forward_inputs
            and getattr(policy, "output_dtype", None) == output_dtype
        ):
            return policy

        patched = fsdp_utils.MixedPrecisionPolicy(
            param_dtype=getattr(policy, "param_dtype", None),
            reduce_dtype=getattr(policy, "reduce_dtype", None),
            output_dtype=output_dtype,
            cast_forward_inputs=cast_forward_inputs,
        )
        _print_rank0(
            "Configured Gemma4 veRL FSDP2 mixed precision: "
            f"param_dtype={patched.param_dtype}, reduce_dtype={patched.reduce_dtype}, "
            f"output_dtype={patched.output_dtype}, cast_forward_inputs={patched.cast_forward_inputs}"
        )
        return patched

    def _disable_forced_ref_cpu_offload(model, fsdp_kwargs, config):
        if fsdp_kwargs.get("offload_policy") is None:
            return fsdp_kwargs
        if not _config_flag(config, "forward_only", default=False):
            return fsdp_kwargs
        if _config_flag(config, "param_offload", default=False) or _config_flag(config, "offload_policy", default=False):
            return fsdp_kwargs

        fsdp_kwargs = dict(fsdp_kwargs)
        fsdp_kwargs["offload_policy"] = None
        model._gemma4_verl_fsdp2_disable_load_cpu_offload = True
        _print_rank0("Disabled veRL FSDP2 forced ref CPU offload because ref.fsdp_config.param_offload=False")
        return fsdp_kwargs

    def _wrapped_apply_fsdp2(model, fsdp_kwargs, config):
        fsdp_kwargs = dict(fsdp_kwargs)
        fsdp_kwargs = _disable_forced_ref_cpu_offload(model, fsdp_kwargs, config)
        fsdp_kwargs["mp_policy"] = _patched_mp_policy(fsdp_kwargs.get("mp_policy"), config)

        ignored_params = getattr(model, "_gemma4_verl_fsdp2_ignored_params", None)
        chunked_output = getattr(model, "_gemma4_chunked_output_installed", False)
        if not ignored_params and not chunked_output:
            return original_apply_fsdp2(model, fsdp_kwargs, config)

        default_transformer_cls_names_to_wrap = getattr(model, "_no_split_modules", None)
        fsdp_transformer_layer_cls_to_wrap = config.get("wrap_policy", {}).get(
            "transformer_layer_cls_to_wrap", default_transformer_cls_names_to_wrap
        )
        if isinstance(fsdp_transformer_layer_cls_to_wrap, str):
            fsdp_transformer_layer_cls_to_wrap = [fsdp_transformer_layer_cls_to_wrap]
        if isinstance(fsdp_transformer_layer_cls_to_wrap, set):
            fsdp_transformer_layer_cls_to_wrap = list(fsdp_transformer_layer_cls_to_wrap)

        modules = fsdp_utils._select_fsdp2_wrap_targets(model, fsdp_transformer_layer_cls_to_wrap)
        ignored_params = set(ignored_params or ())
        child_kwargs = dict(fsdp_kwargs)
        child_kwargs.pop("ignored_params", None)
        for module in modules:
            if any(parameter in ignored_params for parameter in module.parameters()):
                continue
            with fsdp_utils.maybe_patch_fsdp_module(module):
                fsdp_utils.fully_shard(module, **child_kwargs)

        root_kwargs = dict(fsdp_kwargs)
        root_kwargs["ignored_params"] = ignored_params
        if chunked_output:
            # The root now returns FP32 selected scores, whereas decoder/head
            # activations remain BF16. Casting the scores back to BF16 here
            # would destroy rollout/old-logprob equality. Preserve child policy
            # and use the native no-output-cast policy only at the root.
            policy = root_kwargs.get("mp_policy")
            if policy is not None:
                root_kwargs["mp_policy"] = fsdp_utils.MixedPrecisionPolicy(
                    param_dtype=policy.param_dtype,
                    reduce_dtype=policy.reduce_dtype,
                    output_dtype=None,
                    cast_forward_inputs=policy.cast_forward_inputs,
                )
        with fsdp_utils.maybe_patch_fsdp_module(model):
            fsdp_utils.fully_shard(model, **root_kwargs)
        _print_rank0(f"Configured Gemma4 veRL FSDP2 ignored frozen vision params: {len(ignored_params)}")

    _wrapped_apply_fsdp2._gemma4_fsdp2_contract_patched = True
    _wrapped_apply_fsdp2._original_apply_fsdp2 = original_apply_fsdp2
    transformer_impl.apply_fsdp2 = _wrapped_apply_fsdp2

def _gemma4_training_optimizations_enabled(engine_config=None) -> bool:
    if engine_config is None or not hasattr(engine_config, "enable_training_optimizations"):
        return True
    value = getattr(engine_config, "enable_training_optimizations")
    if not isinstance(value, bool):
        raise ValueError(f"enable_training_optimizations must be a bool, got {value!r}")
    return value


def _gemma4_training_optimization_routes(module) -> dict:
    """Inspect configured methods, not installation counters or GPU execution."""
    from invariant_kernel.integrations.transformers.gemma4 import (
        cute_swa_backward,
        direct_rope,
        fused_head,
        fused_mlp_activation,
        fused_swa,
        gather_moe,
        memory_efficient_moe,
        native_schedule_moe,
        rms_norm_backward,
        stable_router_install,
    )
    from invariant_kernel.integrations.transformers.gemma4.invariant_router import _invariant_router_forward
    from invariant_kernel.integrations.transformers.gemma4.chunked_output import _head_forward
    from invariant_kernel.integrations.transformers.gemma4.gemma4_vision_rms import _fused_hf_forward

    methods = [getattr(item.forward, "__func__", None) for item in module.modules()]
    native_experts = methods.count(native_schedule_moe._native_schedule_experts_forward)
    head = getattr(getattr(module, "lm_head", None), "forward", None)
    head_method = getattr(head, "__func__", None)
    if head_method is fused_head._fused_head_forward:
        head_provider = "controlled_streaming_selected_head"
    elif head_method is _head_forward:
        head_provider = "shared_fixed_dag_log_softmax"
    else:
        head_provider = "unrecognized_head_forward"
    return {
        "scope": "configured bindings, not an executed GPU route receipt",
        "rms_backward": methods.count(rms_norm_backward._candidate_forward),
        "gelu": methods.count(fused_mlp_activation._fused_activation_forward),
        "moe": methods.count(memory_efficient_moe._candidate_forward) + methods.count(gather_moe._gather_experts_forward) + native_experts,
        "moe_gather": methods.count(gather_moe._gather_experts_forward) + native_experts,
        "moe_native_schedule": native_experts,
        "router_invariant": methods.count(_invariant_router_forward),
        "router_stable": methods.count(stable_router_install._stable_router_forward),
        "head": int(head_method is fused_head._fused_head_forward),
        "vision_fused": methods.count(_fused_hf_forward),
        "selected_logprob_provider": head_provider,
        "swa": int(fused_swa.invariant_attention._load_shared_attention_api is fused_swa._fused_shared_attention_api),
        "swa_backward_cute": int(cute_swa_backward.invariant_attention._InvariantFrontierAttention.backward
                                 is cute_swa_backward._cute_swa_backward),
        "swa_scope": "process-wide",
        "rope": int(direct_rope.gemma4_direct_rope_route_is_active()),
        "rope_selected": direct_rope.gemma4_direct_rope_is_selected(),
        "rope_scope": "process-wide; actual HF callable, not an executed GPU receipt",
        "whole_mlp_remat": sum(hasattr(item, "_gemma4_before_mlp_remat") for item in module.modules()),
    }


def _validate_gemma4_fused_frozen_vision(module) -> None:
    """Check actual methods after preparation or FSDP wrapping without rebinding."""
    from invariant_kernel.integrations.transformers.gemma4.gemma4_vision_rms import _fused_hf_forward

    tower = getattr(getattr(module, "model", module), "vision_tower", None)
    if tower is None or any(parameter.requires_grad for parameter in tower.parameters()):
        raise RuntimeError("Gemma fused vision requires the existing frozen tower")
    selected = [item for item in tower.modules()
                if getattr(item.forward, "__func__", None) is _fused_hf_forward]
    if (len(selected) != 189 or any(getattr(item, "_gemma4_fused_vision_rms_target", None) != "hf"
                                    for item in selected)
            or _gemma4_training_optimization_routes(module)["vision_fused"] != 189):
        raise RuntimeError("Gemma fused vision requires exactly the 189 HF tower norm bindings")


def _configure_zero_safe_gemma4_module(
    module,
    model_name_or_path: str,
    engine_config=None,
    *,
    enable_training_optimizations: bool | None = None,
) -> None:
    from invariant_kernel.integrations.transformers.gemma4.modeling import (
        Gemma4ForConditionalGenerationWithSparseSFTLoss,
        prepare_gemma4_model_for_training,
        restore_gemma4_checkpoint_buffers,
    )

    if enable_training_optimizations is None:
        optimize = _gemma4_training_optimizations_enabled(engine_config)
    else:
        if not isinstance(enable_training_optimizations, bool):
            raise ValueError(
                f"enable_training_optimizations must be a bool, got {enable_training_optimizations!r}"
            )
        optimize = enable_training_optimizations
    if not isinstance(module, Gemma4ForConditionalGenerationWithSparseSFTLoss):
        if optimize:
            raise TypeError("Gemma training optimizations require the existing sparse HF training wrapper")
        return
    freeze_vision = _route_flag("freeze_vision_tower", config=engine_config, default=True)
    if optimize and not freeze_vision:
        raise RuntimeError("Gemma training optimizations require freeze_vision_tower=True")
    if getattr(module, "_gemma4_verl_zero_safe_configured", False):
        if optimize != bool(getattr(module, "_gemma4_training_optimization_stats", {}).get("enabled")):
            raise RuntimeError("Gemma training optimization selection changed after model preparation")
        if optimize:
            if "vision_fused" not in module._gemma4_training_optimization_stats:
                raise RuntimeError("Gemma fused vision installation record is missing")
            _validate_gemma4_fused_frozen_vision(module)
        return

    strategy = getattr(engine_config, "strategy", None)
    forward_only = bool(getattr(engine_config, "forward_only", False))
    param_offload = _config_flag(engine_config, "param_offload", default=False)
    # Load FP32 directly through the native model_dtype setting. Do not recover
    # checkpoint master values by rounding to BF16 and then promoting them.
    import torch
    from verl.utils.torch_dtypes import PrecisionType
    storage = getattr(engine_config, "model_dtype", None)
    fp32_storage = storage is not None and PrecisionType.to_dtype(storage) is torch.float32
    if fp32_storage:
        _validate_fp32_storage(module)
        module._gemma4_fp32_storage = True

    no_split_modules = getattr(module, "_no_split_modules", None)
    if no_split_modules:
        from transformers.trainer_pt_utils import get_module_class_from_name

        available_no_split_modules = [
            cls_name for cls_name in no_split_modules if get_module_class_from_name(module, cls_name) is not None
        ]
        if len(available_no_split_modules) != len(no_split_modules):
            print(
                "Filtered Gemma4 FSDP no-split modules for veRL: "
                f"{list(no_split_modules)} -> {available_no_split_modules}"
            )
            module._no_split_modules = available_no_split_modules

    module.config.use_cache = False
    module.config.get_text_config().use_cache = False
    restore_gemma4_checkpoint_buffers(module, model_name_or_path)
    module.set_dummy_vision(
        enabled=True,
        mode="missing_branch",
        only_training=False,
        dummy_video_num_frames=1,
    )
    module.set_sparse_training_loss(True)
    module.set_global_token_weighted_loss(False)
    require_vision = _route_flag("require_invariant_vision", config=engine_config, default=False)
    prepare_gemma4_model_for_training(
        module,
        enable_training_optimizations=optimize,
        require_invariant_router=_route_flag(
            "require_invariant_router",
            config=engine_config,
            default=False,
        ),
        require_invariant_rms_norm=_route_flag(
            "require_invariant_rms_norm",
            config=engine_config,
            default=False,
        ),
        require_invariant_output_projection=_route_flag(
            "require_invariant_o_proj",
            config=engine_config,
            default=False,
        ),
        require_invariant_rope=_route_flag(
            "require_invariant_rope",
            config=engine_config,
            default=False,
        ),
        require_invariant_logprobs=_route_flag(
            "require_invariant_logprobs",
            config=engine_config,
            default=False,
        ),
        require_invariant_moe=_route_flag(
            "require_invariant_moe",
            config=engine_config,
            default=False,
        ),
        require_invariant_vision=require_vision,
    )
    router_stats = getattr(module, "_gemma4_invariant_router_patch_stats", None)
    if router_stats:
        _print_rank0(f"Configured Gemma4 training router operator: {router_stats}")
    rms_norm_stats = getattr(module, "_gemma4_invariant_rms_norm_patch_stats", None)
    if rms_norm_stats:
        _print_rank0(
            f"Configured Gemma4 training RMSNorm operators: {rms_norm_stats}"
        )
    o_proj_stats = getattr(module, "_gemma4_invariant_o_proj_patch_stats", None)
    if o_proj_stats:
        _print_rank0(
            "Configured Gemma4 training output projections: "
            f"{o_proj_stats}"
        )
    rope_stats = getattr(module, "_gemma4_invariant_rope_patch_stats", None)
    if rope_stats:
        _print_rank0(f"Configured Gemma4 training RoPE operator: {rope_stats}")
    logprob_stats = getattr(module, "_gemma4_invariant_logprob_patch_stats", None)
    if logprob_stats:
        _print_rank0(
            f"Configured Gemma4 training selected-logprob operator: {logprob_stats}"
        )
    experts_stats = getattr(module, "_gemma4_invariant_experts_patch_stats", None)
    if experts_stats:
        _print_rank0(
            "Configured Gemma4 training complete-expert operator: "
            f"{experts_stats}"
        )
    vision_stats = getattr(module, "_gemma4_invariant_vision_patch_stats", None)
    if vision_stats:
        _print_rank0(
            "Configured Gemma4 training vLLM vision frontend: "
            f"{vision_stats}"
        )

    if freeze_vision:
        frozen_params, bf16_params = _freeze_gemma4_vision_tower(module, fp32_storage=fp32_storage)
        _print_rank0(
            "Configured Gemma4 veRL frozen vision tower: "
            f"frozen_params={frozen_params}, bf16_param_tensors={bf16_params}"
        )
        if require_vision:
            from invariant_kernel.integrations.transformers.gemma4.invariant_vision import (
                require_frozen_gemma4_vision_tower,
            )

            require_frozen_gemma4_vision_tower(module)
        if optimize:
            from invariant_kernel.integrations.transformers.gemma4.gemma4_vision_rms import install_gemma4_frozen_hf_vision_rms

            # The existing worker policy owns freezing. Generic preparation
            # precedes it and must not install a forward-only tower provider.
            module._gemma4_training_optimization_stats["vision_fused"] = install_gemma4_frozen_hf_vision_rms(module)
            _validate_gemma4_fused_frozen_vision(module)
    elif require_vision:
        raise RuntimeError(
            "Gemma 4 vLLM vision frontend requires freeze_vision_tower=True"
        )

    if strategy == "fsdp2":
        if not forward_only and _route_flag("fsdp2_upcast_trainable_params", config=engine_config, default=True):
            upcast_counts = _upcast_trainable_floating_parameters(module)
            if upcast_counts:
                _print_rank0(
                    "Upcasted Gemma4 veRL FSDP2 trainable floating parameters "
                    f"before optimizer creation: {upcast_counts}"
                )
        # FP32 persistent vision weights need native FSDP's BF16 forward
        # materialization too. Keeping them ignored would execute vision FP32.
        can_ignore_frozen_vision = not fp32_storage and not (forward_only and param_offload)
        ignore_frozen = _route_flag("fsdp2_ignore_frozen_vision", config=engine_config, default=True)
        if ignore_frozen and can_ignore_frozen_vision:
            ignored_params = _gemma4_frozen_vision_params(module)
            if ignored_params:
                module._gemma4_verl_fsdp2_ignored_params = ignored_params
        elif ignore_frozen and not can_ignore_frozen_vision:
            _print_rank0(
                "Keeping frozen vision params under FSDP2 for FP32 storage / "
                "BF16 materialization or forward-only parameter offload."
            )

    from invariant_kernel.integrations.transformers.gemma4.chunked_output import install_chunked_output
    install_chunked_output(module)
    if optimize:
        _print_rank0(f"Configured Gemma4 training optimizations: {module._gemma4_training_optimization_stats}")
    module._gemma4_verl_zero_safe_configured = True
    _print_rank0(f"Using zero-safe Gemma4 wrapper for veRL FSDP: {module.__class__.__name__}")


def _audit_gemma4_invariant_training_route(module, engine_config=None) -> None:
    if not _route_flag("require_invariant_attention", config=engine_config, default=False):
        return

    import json

    from invariant_kernel.integrations.transformers.gemma4.invariant_attention import gemma4_invariant_frontier_attention
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    required_flags = (
        "require_invariant_attention",
        "require_invariant_router",
        "require_invariant_rms_norm",
        "require_invariant_o_proj",
        "require_invariant_rope",
        "require_invariant_logprobs",
        "require_invariant_moe",
        "require_invariant_vision",
    )
    disabled = [name for name in required_flags if not _route_flag(name, config=engine_config, default=False)]
    if disabled:
        raise RuntimeError(
            "Gemma 4 invariant training route requires every actor/ref provider; "
            f"disabled={disabled}"
        )

    registry_provider = ALL_ATTENTION_FUNCTIONS["triton_gqa"]
    if registry_provider is not gemma4_invariant_frontier_attention:
        raise RuntimeError(
            "Gemma 4 actor/ref attention would not use the invariant frontier provider"
        )

    expectations = {
        "_gemma4_invariant_router_patch_stats": ("target_routers", 30),
        "_gemma4_invariant_rms_norm_patch_stats": ("target_rms_norms", 331),
        "_gemma4_invariant_o_proj_patch_stats": ("target_output_projections", 30),
        "_gemma4_invariant_split_qkv_patch_stats": (
            "target_split_qkv_projections",
            85,
        ),
        "_gemma4_invariant_experts_patch_stats": ("target_experts", 30),
        "_gemma4_invariant_vision_patch_stats": (
            "target_vision_linears",
            191,
        ),
    }
    audited = {}
    for attribute, (count_key, expected) in expectations.items():
        stats = getattr(module, attribute, None)
        actual = None if stats is None else stats.get(count_key)
        if actual != expected:
            raise RuntimeError(
                f"Gemma 4 actor/ref invariant route audit failed for {attribute}: "
                f"expected {count_key}={expected}, got {stats}"
            )
        audited[count_key] = actual

    vision_stats = getattr(module, "_gemma4_invariant_vision_patch_stats", None) or {}
    if vision_stats.get("target_vision_rms_norms") != 190:
        raise RuntimeError(
            "Gemma 4 actor/ref invariant vision route audit failed: "
            f"{vision_stats}"
        )
    audited["target_vision_rms_norms"] = 190

    rope_stats = getattr(module, "_gemma4_invariant_rope_patch_stats", None) or {}
    if rope_stats.get("target_text_rotaries") != 1:
        raise RuntimeError(
            "Gemma 4 invariant text-RoPE lifecycle guard was not installed: "
            f"{rope_stats}"
        )
    if sum(rope_stats.values()) < 1:
        raise RuntimeError(f"Gemma 4 invariant RoPE was not installed: {rope_stats}")
    logprob_stats = getattr(module, "_gemma4_invariant_logprob_patch_stats", None) or {}
    if sum(logprob_stats.values()) < 1:
        raise RuntimeError(
            f"Gemma 4 invariant selected-logprob was not installed: {logprob_stats}"
        )

    text_config = module.config.get_text_config()
    if getattr(text_config, "_attn_implementation", None) != "triton_gqa":
        raise RuntimeError(
            "Gemma 4 actor/ref model config did not select triton_gqa after binding"
        )

    optimization_routes = _gemma4_training_optimization_routes(module)
    optimization_enabled = _gemma4_training_optimizations_enabled()
    if optimization_enabled:
        expected = {"rms_backward": 331, "swa": 1, "swa_backward_cute": 0, "gelu": 30, "moe": 30,
                    "moe_gather": 30, "moe_native_schedule": 30, "router_invariant": 30, "router_stable": 0,
                    "head": 1, "rope": 1, "vision_fused": 189, "whole_mlp_remat": 0}
        if any(optimization_routes[key] != value for key, value in expected.items()):
            raise RuntimeError(f"Gemma training optimization route audit failed: {optimization_routes}")
        _validate_gemma4_fused_frozen_vision(module)
    elif any(optimization_routes[key] for key in ("rms_backward", "swa", "swa_backward_cute", "gelu", "moe", "moe_gather", "moe_native_schedule",
                                                "router_stable", "head", "rope", "rope_selected", "vision_fused")):
        raise RuntimeError("Gemma training optimizations are active without the explicit worker selection")

    forward_only = bool(getattr(engine_config, "forward_only", False))
    role = "reference" if forward_only else "actor"
    audit = {
        "attention_provider": "gemma4_invariant_frontier_attention",
        "counts": audited,
        "forward_only": forward_only,
        "role": role,
        "selected_logprob_provider": optimization_routes["selected_logprob_provider"],
        "training_optimizations_enabled": optimization_enabled,
        "training_optimization_routes": optimization_routes,
        "text_attention_mask": "causal",
    }
    module._gemma4_invariant_training_route_audit = audit
    _print_rank0(
        "GEMMA4_INVARIANT_TRAINING_ROUTE "
        + json.dumps(audit, sort_keys=True, separators=(",", ":"))
    )

def _patch_verl_fsdp_build_module() -> None:
    from verl.workers.engine.fsdp import transformer_impl

    _patch_verl_fsdp_checkpoint_world_size_remap()
    _patch_verl_fsdp2_apply()
    _patch_verl_gemma4_auto_model_class()

    fsdp_engine_cls = transformer_impl.FSDPEngine
    if getattr(fsdp_engine_cls._build_module, "_gemma4_triton_patched", False):
        return

    original_build_module = fsdp_engine_cls._build_module

    def _wrapped_build_module(self):
        model_config = getattr(self, "model_config", None)
        hf_config = getattr(model_config, "hf_config", None)
        model_type = getattr(hf_config, "model_type", None)
        if model_type == "gemma4":
            if type(getattr(self, "use_remove_padding", False)) is not bool:
                raise RuntimeError(
                    "Gemma4 invariant VeRL requires explicit bool model.use_remove_padding"
                )
            if int(getattr(self, "ulysses_sequence_parallel_size", 1)) != 1:
                raise RuntimeError(
                    "Gemma4 invariant VeRL does not admit sequence parallelism"
                )
            if bool(getattr(model_config, "use_liger", False)):
                raise RuntimeError(
                    "Gemma4 invariant VeRL requires model.use_liger=false"
                )
            if bool(getattr(model_config, "use_fused_kernels", False)):
                raise RuntimeError(
                    "Gemma4 invariant VeRL requires model.use_fused_kernels=false"
                )

        module = original_build_module(self)
        if model_type == "gemma4":
            model_name_or_path = getattr(model_config, "local_path", None)
            if model_name_or_path is None:
                model_name_or_path = getattr(model_config, "path", "")
            engine_config = getattr(self, "engine_config", None)
            _configure_zero_safe_gemma4_module(module, str(model_name_or_path), engine_config)
            apply_gemma4_attention_backend(module, "triton_gqa")
            _audit_gemma4_invariant_training_route(module, engine_config)
        return module

    _wrapped_build_module._gemma4_triton_patched = True
    _wrapped_build_module._original_build_module = original_build_module
    fsdp_engine_cls._build_module = _wrapped_build_module

__all__ = [name for name in globals() if name.startswith("_") and not name.startswith("__")]
