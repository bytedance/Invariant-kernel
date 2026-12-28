# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Thin VeOmni adapter binding DeepSeek-V4.1-Flash (``deepseek_v41``) onto 0-ULP SM100 cores.

Connects VeOmni FSDP2 x EP x ``emb_parallel`` training and VeRL RL onto our Stage-1
0-ULP SM100 DeepSeek-V4.1 kernels without forking ``veomni`` or ``transformers``:

- **Model registration** (:func:`register_deepseek_v41_veomni_modeling`): registers
  ``DeepseekV41Config`` and ``VeOmniDeepseekV41ForCausalLM`` / ``VeOmniDeepseekV41Model``
  across HF ``AutoConfig``, VeOmni ``MODEL_CONFIG_REGISTRY`` / ``MODELING_REGISTRY``,
  and VeRL ``VL_TYPE2INDEX``, with ``ParallelPlan`` ``Shard(0)`` on
  ``model.layers.*.ffn.experts.{gate_up_proj,down_proj}``, FSDP x EP per-expert
  MXFP4 streaming load, ``32x32`` FP8 dense dequantization, and zero-OOM sliced
  ``emb_parallel`` Engram loading.
- **Invariant training route** (:func:`install_deepseek_v41_veomni_forward`,
  :func:`apply_deepseek_v41_veomni_verl_patches`): activates exact 0-ULP mHC,
  CSA2 Sparse MQA + Two-Level Lightning Indexer + Pass-1/Pass-2 checkpoint cache,
  Pure-FP8 W8A8 UE8M0 ``swiglu_limit=10.0`` MoE with 4-wave SymmP2P EP-tree +
  overlapped shared expert, sharded ``emb_parallel`` frozen FP8 Engram lookup + gate,
  frozen 32L 2D-RoPE ViT + trainable Aligner, and bounded-memory chunked LM-head.
- **FSDP2, FP8 AllGather, CPU offload & VeRL refit hygiene**: preserves FP32-contract
  parameters/buffers (``attn_sink``, ``hc_*``, ``gate.{weight,bias,bias_vl}``) via
  ``native_fp32_param_groups``, installs ``fp8_all_gather`` + BF16 D2H grad offload +
  CPU AdamW cache invalidation, skips frozen ``vision.*`` and ``*.engram.embed.*``
  during ``export_trainable_only=True`` VeRL refits (while supporting colocated 3D EP
  P2P refit and per-expert EP broadcast for ``ffn.experts.*``), and preserves both
  ``vision.*`` and ``*.engram.embed.*`` across vLLM ``sleep(level=2)``.
"""

from __future__ import annotations

from collections.abc import Iterable
import dataclasses
from dataclasses import replace
from functools import partial, wraps
import os
from pathlib import Path
import sys
from typing import Any

import torch
from torch.distributed.tensor import DTensor

from invariant_kernel.integrations.transformers.deepseek_v41.chunked_output import (
    DEEPSEEK_V41_DEFAULT_OUTPUT_CHUNK_SIZE,
    DEEPSEEK_V41_VOCAB_SIZE,
    ScoringRequest,
    install_chunked_output,
    install_deepseek_v41_invariant_logprobs,
)
from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
    ACTIVE_ROWS,
    DEEPSEEK_V41_FULL_LAYERS,
    DEEPSEEK_V41_FULL_ROUTED_EXPERTS,
    attach_deepseek_v41_engram_token_map,
    deepseek_v41_fp32_parameters,
    deepseek_v41_frozen_vit_backbone_parameters,
    deepseek_v41_right_padded_lengths,
    deepseek_v41_text_model,
    ensure_meta_deepseek_v41_fp32_params,
    install_deepseek_v41_hf_forward,
    is_deepseek_v41_config,
    is_deepseek_v41_fp32_param_name,
    is_deepseek_v41_fp32_state_name,
    is_deepseek_v41_frozen_param_name,
    prepare_rows,
    preserve_deepseek_v41_fp32_params,
)
from invariant_kernel.integrations.verl._common import (
    patch_verl_padding_without_flash_attn,
    patch_verl_vllm_reserved_ports,
)
from invariant_kernel.integrations.verl._output_policy_base import (
    install_chunked_output_policy,
)
from invariant_kernel.integrations.verl.deepseek_v41.compat import (
    deepseek_v41_sleep_preserve_patterns,
    patch_verl_deepseek_v41_agent_loop_mm_inputs,
    patch_verl_deepseek_v41_dedup_image_tokens,
)

from ._common import (
    ColocatedRolloutEpConfig,
    VeOmniModelSpec,
    _COLOCATED_ROLLOUT_EP_ATTR,
    _resolve_colocated_ep_group_owners,
    build_veomni_eager_ops_config,
    build_veomni_fp8_extra_audit,
    gather_colocated_ep_expert_tensor,
    install_veomni_row_metadata,
    patch_verl_model_veomni_engine,
    resolve_colocated_rollout_ep_config,
    resolve_veomni_ep_state,
    run_veomni_fp8_post_optimizer,
    run_veomni_fp8_post_parallelize,
    verify_veomni_ep_local_experts,
)
from .compat import _reclaim_veomni_actor_hbm, install_veomni_verl_compat
from .deepseek_v41_modeling import (
    DEEPSEEK_V41_MODEL_TYPE,
    DEEPSEEK_V41_TEXT_MODEL_TYPE,
    configure_deepseek_v41_emb_parallel,
    freeze_deepseek_v41_vision_and_engram,
    register_deepseek_v41_veomni_modeling,
    relocate_deepseek_v41_engram_buffers_to_device,
)
from .fast_stream_load import install_veomni_fast_ep_stream_load

_DEEPSEEK_V41_MASK_KEYS: tuple[str, ...] = ("full_attention", "sliding_attention")
_DEEPSEEK_V41_EXCLUDED_VIT_NO_SPLIT: frozenset[str] = frozenset(
    {"DeepseekV41VisionBlock", "VisionBlock"}
)


def _text_config(config: Any) -> Any:
    if config is None:
        return None
    if hasattr(config, "get_text_config"):
        try:
            return config.get_text_config()
        except Exception:
            pass
    text_cfg = getattr(config, "text_config", None)
    return text_cfg if text_cfg is not None else config


def build_deepseek_v41_veomni_eager_ops_config() -> Any:
    """Build VeOmni ``OpsImplementationConfig`` for DeepSeek-V4.1 (all eager, zero hidden fused swaps)."""
    cfg = build_veomni_eager_ops_config()
    updates: dict[str, Any] = {"attn_implementation": "eager"}
    for field in dataclasses.fields(cfg):
        if field.name in (
            "dsa_attention_implementation",
            "dsa_indexer_implementation",
            "mhc_implementation",
            "linear_implementation",
            "gated_mlp_implementation",
            "moe_implementation",
        ):
            updates[field.name] = "eager"
    return dataclasses.replace(cfg, **updates)


def _freeze_deepseek_v41_before_forward(
    module: torch.nn.Module,
    is_ref: bool = False,
) -> dict[str, int]:
    """Freeze 32L ViT backbone + Engram tables and strip ViT blocks from FSDP2 ``_no_split_modules``.

    ``DeepseekV41Model._merge_vision_and_aligner`` reads ``vision.*`` parameters directly via
    ``self.vision.extract_weights(self.aligner)`` without invoking per-block ``forward``.
    Stripping ``DeepseekV41VisionBlock`` from instance ``_no_split_modules`` (before
    ``_common.py`` collects ``basic_modules``) together with
    :func:`_prepare_deepseek_v41_frozen_vit_exclusion` guarantees FSDP2 never wraps or
    CPU-offloads the frozen 32L ViT backbone.
    """
    raw_no_split = getattr(module, "_no_split_modules", None)
    if raw_no_split:
        filtered = [m for m in raw_no_split if m not in _DEEPSEEK_V41_EXCLUDED_VIT_NO_SPLIT]
        if len(filtered) != len(raw_no_split):
            module._no_split_modules = filtered
    return freeze_deepseek_v41_vision_and_engram(
        module, train_vision_projector=not bool(is_ref)
    )


def _prepare_deepseek_v41_frozen_vit_exclusion(
    module: torch.nn.Module,
    _weights_path: str | None,
) -> tuple[list[torch.nn.Parameter], set[str], dict[str, Any]]:
    """Exclude frozen 32L ViT backbone (``vision.*``) from FSDP2 while keeping disk load intact."""
    vit_params = list(deepseek_v41_frozen_vit_backbone_parameters(module))
    for param in vit_params:
        param.requires_grad_(False)
    audit = {
        "excluded_frozen_vit_parameters": len(vit_params),
        "excluded_frozen_vit_elements": sum(int(p.numel()) for p in vit_params),
    }
    return vit_params, set(), audit


def _relocate_deepseek_v41_frozen_vit_to_device_bf16(
    module: torch.nn.Module,
    device: torch.device | None,
) -> dict[str, int]:
    """Verify frozen 32L ViT backbone is unsharded (zero DTensors) and relocate to GPU BF16."""
    vit_params = list(deepseek_v41_frozen_vit_backbone_parameters(module))
    for param in vit_params:
        if isinstance(param, DTensor):
            raise RuntimeError(
                "DeepSeek-V4.1 frozen 32L ViT parameter must stay excluded from FSDP2 sharding "
                f"(vision.extract_weights bypasses per-block FSDP forward hooks); got DTensor shape={tuple(param.shape)}"
            )

    inner = getattr(module, "model", module)
    vision = getattr(inner, "vision", None)
    if vision is None:
        vision = getattr(module, "vision", None)
    if vision is None:
        return {"frozen_vit_params_moved": 0, "frozen_vit_bytes": 0}

    moved = 0
    total_bytes = 0
    with torch.no_grad():
        for param in vision.parameters():
            if param.is_meta:
                continue
            dst_dev = device if device is not None else param.device
            target_dtype = torch.bfloat16 if param.is_floating_point() else param.dtype
            if param.device != dst_dev or param.dtype != target_dtype:
                param.data = param.data.to(device=dst_dev, dtype=target_dtype).contiguous()
            param.requires_grad_(False)
            moved += 1
            total_bytes += int(param.numel()) * int(param.element_size())
        for buf in vision.buffers():
            if buf.is_meta:
                continue
            dst_dev = device if device is not None else buf.device
            target_dtype = (
                torch.float32
                if (buf.dtype is torch.float32 and buf.ndim == 1)
                else (torch.bfloat16 if buf.is_floating_point() else buf.dtype)
            )
            if buf.device != dst_dev or buf.dtype != target_dtype:
                buf.data = buf.data.to(device=dst_dev, dtype=target_dtype).contiguous()
    if hasattr(vision, "eval"):
        vision.eval()
    return {"frozen_vit_params_moved": moved, "frozen_vit_bytes": total_bytes}


def install_deepseek_v41_veomni_forward(
    model: torch.nn.Module,
    *,
    fp8_w8a8: bool = False,
    fp8_backward: bool | None = None,
    strict: bool = False,
    fp8_use_ue8m0: bool = True,
    enable_kv_round: bool = False,
    tp_tree_leaves: int = 0,
    ep_tree_leaves: int = 0,
    train_vision_projector: bool = True,
) -> dict[str, Any]:
    """Bind all 0-ULP DeepSeek-V4.1 SM100 operators onto a VeOmni DeepSeek-V4.1 model."""
    register_deepseek_v41_veomni_modeling()

    census = install_deepseek_v41_hf_forward(
        model,
        strict=strict,
        fp8_w8a8=fp8_w8a8,
        fp8_backward=fp8_backward,
        fp8_use_ue8m0=fp8_use_ue8m0,
        enable_kv_round=enable_kv_round,
        ep_state_fn=resolve_veomni_ep_state,
        install_hf_row_metadata=False,
        install_output_hooks=False,
        tp_tree_leaves=tp_tree_leaves,
        ep_tree_leaves=ep_tree_leaves,
        train_vision_projector=bool(train_vision_projector),
    )

    text = deepseek_v41_text_model(model)
    install_veomni_row_metadata(text, _DEEPSEEK_V41_SPEC)
    if hasattr(model, "lm_head"):
        install_chunked_output(model)
    preserve_deepseek_v41_fp32_params(model)
    freeze_deepseek_v41_vision_and_engram(
        model, train_vision_projector=bool(train_vision_projector)
    )
    configure_deepseek_v41_emb_parallel(model, sharded_mode="all_to_all")

    if hasattr(model, "config"):
        model.config.use_cache = False
        tcfg = _text_config(model.config)
        if tcfg is not None:
            tcfg.use_cache = False

    if "verl" in sys.modules:
        install_deepseek_v41_flops_counter_patch()

    model._deepseek_v41_veomni_invariant_installed = True
    model._deepseek_v41_native_fsdp_precision = True
    model._deepseek_v41_fp8_w8a8 = bool(fp8_w8a8)
    model._deepseek_v41_veomni_operator_census = dict(census)
    return census


def _deepseek_v41_pre_build(_engine: Any) -> None:
    register_deepseek_v41_veomni_modeling()


def _deepseek_v41_default_strict_census(hf_config: Any) -> bool:
    tcfg = _text_config(hf_config)
    return int(getattr(tcfg, "num_hidden_layers", 0) or 0) == DEEPSEEK_V41_FULL_LAYERS


def _deepseek_v41_install_forward_kwargs(
    engine: Any,
    _module: torch.nn.Module,
    strict_census: bool,
    *,
    fp8_w8a8: bool = False,
) -> dict[str, Any]:
    hf_config = getattr(getattr(engine, "model_config", None), "hf_config", None)
    override_cfg = getattr(getattr(engine, "model_config", None), "override_config", None) or {}
    tcfg = _text_config(hf_config)

    raw_tp = int(
        override_cfg.get(
            "_deepseek_v41_rollout_tp_tree_leaves",
            getattr(hf_config, "_deepseek_v41_rollout_tp_tree_leaves", 0),
        )
        or 0
    )
    raw_ep = int(
        override_cfg.get(
            "_deepseek_v41_rollout_ep_tree_leaves",
            getattr(hf_config, "_deepseek_v41_rollout_ep_tree_leaves", 0),
        )
        or 0
    )
    # Stage-2A vLLM always replays `8 // tp_size` (and `8 // ep_size`) local virtual
    # leaves on top of physical `tp_size`/`ep_size in {1, 2, 4, 8}` so the total
    # canonical binary tree is 8 leaves whenever eligible (`wo_b_in % 1024 == 0` under
    # FP8 / `% 8 == 0` under BF16, and `num_experts % 8 == 0`). Passing `0` lets
    # `install_deepseek_v41_hf_forward` resolve canonical 8-leaf automatically; if
    # the shape is not 8-leaf eligible, fall back to the physical rollout count.
    o_groups = int(getattr(tcfg, "o_groups", 8) or 8)
    o_lora = int(getattr(tcfg, "o_lora_rank", 1024) or 1024)
    wo_b_in = o_groups * o_lora
    hidden_size = int(getattr(tcfg, "hidden_size", 5120) or 5120)
    wo_b_8leaf_eligible = (wo_b_in % 8) == 0 and (
        (not fp8_w8a8)
        or (((wo_b_in // 8) % 128) == 0 and hidden_size >= 64 and (hidden_size % 64) == 0)
    )
    n_experts = int(
        getattr(tcfg, "n_routed_experts", DEEPSEEK_V41_FULL_ROUTED_EXPERTS)
        or DEEPSEEK_V41_FULL_ROUTED_EXPERTS
    )
    tp_tree_leaves = (
        0
        if (raw_tp in (0, 1, 2, 4, 8) and wo_b_8leaf_eligible)
        else (raw_tp if raw_tp in (1, 2, 4, 8) else 0)
    )
    ep_tree_leaves = (
        0
        if (raw_ep in (0, 1, 2, 4, 8) and n_experts >= 8 and (n_experts % 8) == 0)
        else (raw_ep if raw_ep in (2, 4, 8) else 0)
    )
    enable_kv_round = bool(
        override_cfg.get(
            "_deepseek_v41_enable_kv_round",
            getattr(hf_config, "_deepseek_v41_enable_kv_round", False),
        )
    )
    train_vision_projector = bool(
        override_cfg.get(
            "_deepseek_v41_train_vision_projector",
            getattr(hf_config, "_deepseek_v41_train_vision_projector", True),
        )
    )
    return {
        "strict": strict_census,
        "tp_tree_leaves": tp_tree_leaves,
        "ep_tree_leaves": ep_tree_leaves,
        "enable_kv_round": enable_kv_round,
        "train_vision_projector": train_vision_projector,
    }


def _deepseek_v41_post_parallelize(module: torch.nn.Module, engine: Any) -> None:
    hf_config = getattr(getattr(engine, "model_config", None), "hf_config", None)
    tcfg = _text_config(hf_config)
    ep_size, _, _ = resolve_veomni_ep_state()
    num_experts = int(
        getattr(
            tcfg,
            "n_routed_experts",
            getattr(tcfg, "num_local_experts", DEEPSEEK_V41_FULL_ROUTED_EXPERTS),
        )
        or DEEPSEEK_V41_FULL_ROUTED_EXPERTS
    )
    verify_veomni_ep_local_experts(
        module,
        ep_size=ep_size,
        num_experts=num_experts,
        expert_class_name="DeepseekV41Experts",
        model_label="DeepSeek-V4.1",
    )
    target_device = (
        torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None
    )
    vit_info = _relocate_deepseek_v41_frozen_vit_to_device_bf16(module, target_device)
    module._deepseek_v41_frozen_vit_relocated = vit_info
    if target_device is not None:
        relocate_deepseek_v41_engram_buffers_to_device(module, target_device)
    local_path = getattr(getattr(engine, "model_config", None), "local_path", None)
    if local_path and (Path(str(local_path)) / "tokenizer.json").is_file():
        attach_deepseek_v41_engram_token_map(module, str(local_path))


def _deepseek_v41_fp8_post_parallelize(module: torch.nn.Module, engine: Any) -> None:
    _deepseek_v41_post_parallelize(module, engine)
    run_veomni_fp8_post_parallelize(
        module,
        engine,
        attr_prefix="_deepseek_v41",
        is_fp32_param_name_fn=is_deepseek_v41_fp32_param_name,
        keep_dense_unsharded_after_forward=False,
    )


def _deepseek_v41_fp8_post_optimizer(
    optimizer: Any,
    module: torch.nn.Module,
    _engine: Any,
) -> None:
    run_veomni_fp8_post_optimizer(
        optimizer,
        module,
        attr_prefix="_deepseek_v41",
        is_fp32_param_name_fn=is_deepseek_v41_fp32_param_name,
    )


def _deepseek_v41_fp8_extra_audit(_eng: Any, mod: torch.nn.Module) -> dict[str, Any]:
    return build_veomni_fp8_extra_audit(
        mod,
        attr_prefix="_deepseek_v41",
        include_fp8_backward=True,
    )


_DEEPSEEK_V41_SPEC = VeOmniModelSpec(
    model_label="DeepSeek-V4.1",
    attr_prefix="_deepseek_v41",
    candidate_name="deepseek_v41-veomni-invariant",
    log_prefix="DEEPSEEK_V41_VEOMNI_INVARIANT_TRAINING_ROUTE",
    selected_logprob_provider="deepseek_v41_sm100_selected_logprobs",
    is_target_config=is_deepseek_v41_config,
    text_model_fn=deepseek_v41_text_model,
    active_rows_var=ACTIVE_ROWS,
    prepare_rows_fn=prepare_rows,
    row_validator=deepseek_v41_right_padded_lengths,
    install_forward_fn=install_deepseek_v41_veomni_forward,
    wrap_text_only_output_fn=None,
    num_experts=DEEPSEEK_V41_FULL_ROUTED_EXPERTS,
    expected_a_log_count=0,
    expected_a_log_scalars=0,
    rows_kwarg="_deepseek_v41_rows",
    publication_patch_attr="_deepseek_v41_veomni_fp32_publication_patched",
    pop_rows_in_decoder=False,
    reject_shared_prefix_plan=True,
    strip_text_kwargs=(),
    set_packed_seq_lens=False,
    mask_mapping_keys=_DEEPSEEK_V41_MASK_KEYS,
    pop_mm_keys=("tail_padding_length", "images_seqlens"),
    pass_ple_input_ids=False,
    export_trainable_only=True,
    # Official DeepSeek-V4.1 uses rollout load_format="auto" so the 188.8 GiB frozen FP8
    # Engram tables and 32L ViT load directly on vLLM and stay preserved across sleep(2).
    export_frozen_on_initial_sync=False,
    colocated_ep_3d_refit=True,
    supports_expert_parallel=True,
    extra_parallel_stream_load=True,
    align_rope_inv_freq=False,
    validate_num_experts_from_config=True,
    fp32_params_fn=deepseek_v41_fp32_parameters,
    ensure_meta_fp32_fn=ensure_meta_deepseek_v41_fp32_params,
    is_fp32_state_name_fn=is_deepseek_v41_fp32_state_name,
    fp32_param_label="attn_sink / hc_* / gate.weight / gate.bias[_vl]",
    fp32_audit_count_key="fsdp_managed_fp32_parameters",
    fp32_audit_scalar_key="fsdp_managed_fp32_scalars",
    fp32_census_count_key="",
    is_frozen_param_name=is_deepseek_v41_frozen_param_name,
    freeze_before_forward_fn=_freeze_deepseek_v41_before_forward,
    prepare_cpu_offloaded_params_fn=_prepare_deepseek_v41_frozen_vit_exclusion,
    pre_build_fn=_deepseek_v41_pre_build,
    default_strict_census_fn=_deepseek_v41_default_strict_census,
    install_forward_kwargs_fn=_deepseek_v41_install_forward_kwargs,
    extra_audit_fn=lambda _eng, _mod: {"fp8_w8a8": False},
    post_parallelize_fn=_deepseek_v41_post_parallelize,
)

_DEEPSEEK_V41_FP8_SPEC = replace(
    _DEEPSEEK_V41_SPEC,
    candidate_name="deepseek_v41-veomni-invariant-fp8",
    log_prefix="DEEPSEEK_V41_VEOMNI_INVARIANT_FP8_TRAINING_ROUTE",
    install_forward_fn=partial(install_deepseek_v41_veomni_forward, fp8_w8a8=True),
    install_forward_kwargs_fn=partial(_deepseek_v41_install_forward_kwargs, fp8_w8a8=True),
    extra_audit_fn=_deepseek_v41_fp8_extra_audit,
    post_parallelize_fn=_deepseek_v41_fp8_post_parallelize,
    post_optimizer_fn=_deepseek_v41_fp8_post_optimizer,
)


def _spec_for_mode(*, fp8_w8a8: bool = False) -> VeOmniModelSpec:
    return _DEEPSEEK_V41_FP8_SPEC if fp8_w8a8 else _DEEPSEEK_V41_SPEC


# ---------------------------------------------------------------------------
# DeepSeek-V4.1 ffn.experts.* MoE Refit Handler & Colocated 3D EP Export
# ---------------------------------------------------------------------------


def _normalize_dsv41_refit_name(name: str) -> str:
    """Normalize live VeOmni FQNs to match vLLM ``DeepseekV41InvariantForCausalLM.load_weights``."""
    cleaned = str(name)
    for prefix in ("_fsdp_wrapped_module.", "module."):
        while cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    if cleaned.startswith(("model.vision.", "model.aligner.")) or cleaned in (
        "model.image_start",
        "model.image_newline",
        "model.image_end",
    ):
        return cleaned[len("model.") :]
    return cleaned


def deepseek_v41_moe_param_handler(
    name: str,
    tensor: torch.Tensor,
    expert_id_base: int,
):
    """Split a stacked 3D ``ffn.experts.{gate_up_proj,down_proj}`` tensor into per-expert release keys."""
    if "gate_up_proj" in name:
        gate, up = tensor.chunk(2, dim=1)
        items = (
            (name.replace("gate_up_proj", "w1"), gate),
            (name.replace("gate_up_proj", "w3"), up),
        )
    else:
        items = ((name.replace("down_proj", "w2"), tensor),)

    for proj_fqn, stacked in items:
        for local_e in range(int(stacked.size(0))):
            global_e = int(expert_id_base) + local_e
            if "ffn.experts." in proj_fqn:
                per_e_key = proj_fqn.replace("ffn.experts.", f"ffn.experts.{global_e}.", 1) + ".weight"
            else:
                per_e_key = proj_fqn.replace("mlp.experts.", f"mlp.experts.{global_e}.", 1) + ".weight"
            yield per_e_key, stacked[local_e]


def _register_deepseek_v41_moe_param_handler() -> None:
    try:
        from verl.workers.engine.veomni import utils as verl_veomni_utils
    except Exception:
        return
    handlers = getattr(verl_veomni_utils, "MOE_PARAM_HANDERS", None)
    if isinstance(handlers, dict):
        handlers[DEEPSEEK_V41_MODEL_TYPE] = deepseek_v41_moe_param_handler
        handlers[DEEPSEEK_V41_TEXT_MODEL_TYPE] = deepseek_v41_moe_param_handler


def _resolve_dsv41_colocated_rollout_ep_config(
    worker: Any,
    *,
    mode: str = "auto",
) -> ColocatedRolloutEpConfig | None:
    """Resolve colocated vLLM EP refit config for ``deepseek_v41`` without editing ``_common.py``."""
    config = getattr(worker, "config", None)
    if config is None:
        return None
    rollout_cfg = config.get("rollout") if isinstance(config, dict) else getattr(config, "rollout", None)
    if rollout_cfg is None:
        return None
    engine = getattr(getattr(worker, "actor", None), "engine", None)
    module = getattr(engine, "module", None)
    if not is_deepseek_v41_config(getattr(module, "config", None)):
        return resolve_colocated_rollout_ep_config(worker, mode=mode)

    ckpt_cfg = rollout_cfg.get("checkpoint_engine") if isinstance(rollout_cfg, dict) else getattr(rollout_cfg, "checkpoint_engine", None)
    backend = (ckpt_cfg.get("backend", "naive") if isinstance(ckpt_cfg, dict) else getattr(ckpt_cfg, "backend", "naive")) if ckpt_cfg is not None else "naive"
    if (backend if mode == "auto" else mode) != "naive":
        return None
    rollout_name = str(
        (rollout_cfg.get("name", "") if isinstance(rollout_cfg, dict) else getattr(rollout_cfg, "name", "")) or ""
    ).lower()
    if rollout_name != "vllm":
        return None
    rollout_adapter = getattr(worker, "rollout", None)
    if rollout_adapter is None or getattr(rollout_adapter, "_pd_role", None) is not None:
        return None

    def _get_int(obj: Any, key: str, default: int = 1) -> int:
        val = obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)
        return int(val or default)

    rollout_tp = _get_int(rollout_cfg, "tensor_model_parallel_size", 1)
    rollout_dp = _get_int(rollout_cfg, "data_parallel_size", 1)
    rollout_pp = _get_int(rollout_cfg, "pipeline_model_parallel_size", 1)
    rollout_ep = _get_int(rollout_cfg, "expert_parallel_size", 1)
    if rollout_dp != 1 or rollout_pp != 1 or rollout_ep not in (2, 4, 8) or rollout_ep != rollout_tp:
        return None
    raw_rank = getattr(rollout_adapter, "rollout_rank", None)
    if raw_rank is None or isinstance(raw_rank, bool):
        return None
    rollout_ep_rank = int(raw_rank)
    if not (0 <= rollout_ep_rank < rollout_ep):
        return None
    if torch.distributed.is_initialized() and rollout_ep_rank != (torch.distributed.get_rank() % rollout_ep):
        return None

    raw_mb = (
        ckpt_cfg.get("update_weights_bucket_megabytes")
        if isinstance(ckpt_cfg, dict)
        else getattr(ckpt_cfg, "update_weights_bucket_megabytes", None)
    ) if ckpt_cfg is not None else None
    bucket_bytes = int(raw_mb) << 20 if raw_mb is not None else None
    return ColocatedRolloutEpConfig(
        rollout_ep_size=rollout_ep,
        rollout_ep_rank=rollout_ep_rank,
        bucket_size_bytes=bucket_bytes,
        use_shm=bool(getattr(rollout_adapter, "use_shm", False)),
    )


def _patch_verl_deepseek_v41_colocated_refit() -> None:
    """Attach DeepSeek-V4.1 ``ffn.experts.*`` colocated 3D EP P2P refit + trainable-only export."""
    try:
        from verl.workers.engine.veomni import transformer_impl as veomni_ti
    except ModuleNotFoundError:
        return

    engine_cls = veomni_ti.VeOmniEngine
    current_export = engine_cls.get_per_tensor_param
    if not getattr(current_export, "_deepseek_v41_ffn_ep_refit_patched", False):

        @wraps(current_export)
        def _wrapped_dsv41_get_per_tensor_param(self, *args, **kwargs):
            if not getattr(self.module, "_deepseek_v41_veomni_invariant_installed", False):
                return current_export(self, *args, **kwargs)
            if self.engine_config.forward_only:
                raise RuntimeError("DeepSeek-V4.1 VeOmni reference engine cannot publish actor weights")

            from .fsdp2_cpu_offload_opt import (
                drain_async_cpu_grad_acc,
                drain_forward_pipelined_cpu_adamw,
            )

            drain_async_cpu_grad_acc()
            drain_forward_pipelined_cpu_adamw()

            # Export every non-frozen parameter (skipping only `vision.*` and
            # `*.engram.embed.*`, which match `deepseek_v41_sleep_preserve_patterns`).
            # Never gate on `param.requires_grad` so `aligner.*` / `image_*` are
            # always refreshed across vLLM `sleep(level=2)` even if frozen.
            trainable: list[tuple[str, torch.Tensor]] = [
                (name, param)
                for name, param in self.module.named_parameters()
                if not is_deepseek_v41_frozen_param_name(name)
            ]
            if not trainable:
                raise RuntimeError("DeepSeek-V4.1 VeOmni publication found zero trainable parameters")

            non_persistent: set[str] = set()
            for mod_prefix, submod in self.module.named_modules():
                for buf_key in getattr(submod, "_non_persistent_buffers_set", ()):
                    non_persistent.add(f"{mod_prefix}.{buf_key}" if mod_prefix else buf_key)
            for name, buf in self.module.named_buffers():
                if name not in non_persistent and not is_deepseek_v41_frozen_param_name(name):
                    trainable.append((name, buf))

            ps = veomni_ti.parallel_state.get_parallel_state()
            actor_ep_size = int(ps.ep_size) if ps.ep_enabled else 1
            actor_ep_rank = int(ps.ep_rank) if ps.ep_enabled else 0
            device = veomni_ti.get_device_id()

            colocated_plan: ColocatedRolloutEpConfig | None = kwargs.pop("colocated_rollout_ep", None)
            if colocated_plan is None:
                colocated_plan = getattr(self, _COLOCATED_ROLLOUT_EP_ATTR, None)

            colocated_group_owners: tuple[int, ...] | None = None
            if colocated_plan is not None:
                colocated_group_owners = _resolve_colocated_ep_group_owners(
                    ps.ep_group if ps.ep_enabled else None,
                    actor_ep_size=actor_ep_size,
                    actor_ep_rank=actor_ep_rank,
                    rollout_ep_size=colocated_plan.rollout_ep_size,
                    rollout_ep_rank=colocated_plan.rollout_ep_rank,
                )

            def _gen() -> Iterable[tuple[str, torch.Tensor]]:
                tensor: torch.Tensor | None = None
                local_3d: torch.Tensor | None = None
                bcast_tensor: torch.Tensor | None = None
                try:
                    for raw_name, param in trainable:
                        name = _normalize_dsv41_refit_name(raw_name)
                        tensor = param.detach().to(device, non_blocking=True)
                        if isinstance(tensor, DTensor):
                            tensor = tensor.full_tensor()
                        if is_deepseek_v41_fp32_state_name(name):
                            if tensor.dtype is not torch.float32:
                                raise RuntimeError(
                                    f"DeepSeek-V4.1 VeOmni publication requires FP32 {name}, got {tensor.dtype}"
                                )
                        elif tensor.is_floating_point() and tensor.dtype is not torch.bfloat16:
                            tensor = tensor.to(torch.bfloat16)

                        is_expert_3d = (
                            ("ffn.experts." in name or "mlp.experts." in name)
                            and tensor.ndim == 3
                            and name.endswith(("gate_up_proj", "down_proj"))
                        )
                        if (
                            is_expert_3d
                            and colocated_plan is not None
                            and colocated_group_owners is not None
                        ):
                            e_shard = int(tensor.size(0))
                            num_global = e_shard * actor_ep_size
                            rollout_ep = colocated_plan.rollout_ep_size
                            if num_global > 0 and num_global % rollout_ep == 0:
                                e_rollout = num_global // rollout_ep
                                out_nbytes = e_rollout * (tensor.numel() // max(e_shard, 1)) * tensor.element_size()
                                shm_ok = (
                                    (not colocated_plan.use_shm)
                                    or (colocated_plan.bucket_size_bytes is None)
                                    or (out_nbytes <= colocated_plan.bucket_size_bytes)
                                )
                                if shm_ok:
                                    local_3d = gather_colocated_ep_expert_tensor(
                                        tensor,
                                        actor_ep_size=actor_ep_size,
                                        actor_ep_rank=actor_ep_rank,
                                        ep_group=ps.ep_group if ps.ep_enabled else None,
                                        rollout_ep_size=rollout_ep,
                                        group_owners=colocated_group_owners,
                                    )
                                    tensor = None
                                    yield name, local_3d
                                    local_3d = None
                                    continue

                        if is_expert_3d and ps.ep_enabled:
                            for src_ep in range(actor_ep_size):
                                bcast_tensor = (
                                    tensor if src_ep == actor_ep_rank else torch.empty_like(tensor)
                                )
                                torch.distributed.broadcast(
                                    bcast_tensor, group_src=src_ep, group=ps.ep_group
                                )
                                yield from deepseek_v41_moe_param_handler(
                                    name,
                                    bcast_tensor,
                                    expert_id_base=src_ep * int(bcast_tensor.size(0)),
                                )
                                bcast_tensor = None
                        elif is_expert_3d:
                            yield from deepseek_v41_moe_param_handler(name, tensor, expert_id_base=0)
                        else:
                            yield name, tensor
                        tensor = None
                finally:
                    tensor = None
                    local_3d = None
                    bcast_tensor = None
                    _reclaim_veomni_actor_hbm(self.module)

            return _gen(), None

        _wrapped_dsv41_get_per_tensor_param._deepseek_v41_ffn_ep_refit_patched = True
        _wrapped_dsv41_get_per_tensor_param._original_get_per_tensor_param = current_export
        engine_cls.get_per_tensor_param = _wrapped_dsv41_get_per_tensor_param

    try:
        from verl.workers.engine_workers import ActorRolloutRefWorker
    except ModuleNotFoundError:
        return
    current_update = getattr(ActorRolloutRefWorker, "update_weights", None)
    if current_update is not None and not getattr(current_update, "_deepseek_v41_colocated_ep_patched", False):

        @wraps(current_update)
        async def _wrapped_dsv41_update_weights(self, *args, **kwargs):
            mode = kwargs.get("mode", args[1] if len(args) > 1 else "auto")
            engine = getattr(getattr(self, "actor", None), "engine", None)
            plan = _resolve_dsv41_colocated_rollout_ep_config(self, mode=mode)
            if engine is None or plan is None:
                return await current_update(self, *args, **kwargs)
            prev = getattr(engine, _COLOCATED_ROLLOUT_EP_ATTR, None)
            setattr(engine, _COLOCATED_ROLLOUT_EP_ATTR, plan)
            try:
                return await current_update(self, *args, **kwargs)
            finally:
                if prev is None:
                    try:
                        delattr(engine, _COLOCATED_ROLLOUT_EP_ATTR)
                    except AttributeError:
                        pass
                else:
                    setattr(engine, _COLOCATED_ROLLOUT_EP_ATTR, prev)

        _wrapped_dsv41_update_weights._deepseek_v41_colocated_ep_patched = True
        ActorRolloutRefWorker.update_weights = _wrapped_dsv41_update_weights


# ---------------------------------------------------------------------------
# VeRL Output Policy, Engine Hook & vLLM Rollout Runtime Contract
# ---------------------------------------------------------------------------


def _load_deepseek_v41_scoring_deps():
    return ScoringRequest, prepare_rows, deepseek_v41_right_padded_lengths


def _patch_verl_deepseek_v41_output_policy(
    *,
    enabled: bool = True,
    chunk_size: int = DEEPSEEK_V41_DEFAULT_OUTPUT_CHUNK_SIZE,
) -> None:
    """Install DeepSeek-V4.1 chunked 0-ULP LM-head scoring policy in VeRL."""
    install_chunked_output_policy(
        model_prefix="DeepSeek-V4.1",
        attr_prefix="_deepseek_v41",
        patch_marker_attr="_deepseek_v41_output_policy_patched",
        is_target_config=is_deepseek_v41_config,
        score_result_key="deepseek_v41_scores",
        scoring_kwarg="_deepseek_v41_scoring",
        load_scoring_deps=_load_deepseek_v41_scoring_deps,
        vocab_width=DEEPSEEK_V41_VOCAB_SIZE,
        enabled=enabled,
        chunk_size=chunk_size,
        prepare_error_prefix="DeepSeek-V4.1 output policy",
        record_original_attrs=True,
        text_only=False,
    )


def _patch_verl_deepseek_v41_veomni_engine(*, fp8_w8a8: bool = False) -> None:
    """Install DeepSeek-V4.1-scoped ``VeOmniEngine`` build, FSDP2 FP32 groups & 3D EP refit."""
    patch_verl_model_veomni_engine(
        _spec_for_mode(fp8_w8a8=fp8_w8a8),
        fp8_w8a8=fp8_w8a8,
    )
    _register_deepseek_v41_moe_param_handler()
    _patch_verl_deepseek_v41_colocated_refit()


# ---------------------------------------------------------------------------
# VeRL FlopsCounter Registration for DeepSeek-V4.1-Flash (40L CSA2 + MoE)
# ---------------------------------------------------------------------------


def _deepseek_v41_active_linear_params(config: Any) -> int:
    """Return active trainable linear parameter count ``N_active`` for DeepSeek-V4.1-Flash."""
    cfg = _text_config(config)
    num_layers = int(getattr(cfg, "num_hidden_layers", DEEPSEEK_V41_FULL_LAYERS))
    hidden_size = int(getattr(cfg, "hidden_size", 5120))
    vocab_size = int(getattr(cfg, "vocab_size", DEEPSEEK_V41_VOCAB_SIZE))
    q_lora = int(getattr(cfg, "q_lora_rank", 1280))
    n_heads = int(getattr(cfg, "num_attention_heads", 64))
    head_dim = int(getattr(cfg, "head_dim", 512))
    o_lora = int(getattr(cfg, "o_lora_rank", 1024))
    o_groups = int(getattr(cfg, "o_groups", 8))

    # CSA2 Sparse MQA: wq_a, wq_b, wkv (single MQA head_dim), grouped wo_a, wo_b.
    attn_n = (
        hidden_size * q_lora
        + q_lora * (n_heads * head_dim)
        + hidden_size * head_dim
        + (n_heads * head_dim) * o_lora
        + (o_groups * o_lora) * hidden_size
    )

    n_experts = int(getattr(cfg, "n_routed_experts", DEEPSEEK_V41_FULL_ROUTED_EXPERTS))
    top_k = int(getattr(cfg, "num_experts_per_tok", 6))
    moe_inter = int(getattr(cfg, "moe_intermediate_size", 2304))
    n_shared = int(getattr(cfg, "n_shared_experts", 1))
    shared_inter = int(getattr(cfg, "shared_expert_intermediate_size", moe_inter))
    moe_n = (
        hidden_size * n_experts
        + top_k * 3 * hidden_size * moe_inter
        + n_shared * 3 * hidden_size * shared_inter
    )

    hc_mult = int(getattr(cfg, "hc_mult", 4))
    hc_mix = hc_mult * (hc_mult + 2)
    mhc_n = 2 * (hc_mult * hidden_size) * hc_mix

    engram_layers = tuple(getattr(cfg, "engram_layer_ids", (1, 14)) or ())
    n_engram = sum(1 for lid in engram_layers if 0 <= int(lid) < num_layers)
    engram_in = (
        (int(getattr(cfg, "engram_max_ngram_size", 4)) - 1)
        * int(getattr(cfg, "engram_n_heads", 8))
        * int(getattr(cfg, "engram_head_dim", 256))
    )
    engram_n = n_engram * engram_in * ((hc_mult + 1) * hidden_size)

    embed_head_n = 2 * vocab_size * hidden_size
    return num_layers * (attn_n + moe_n + mhc_n) + engram_n + embed_head_n


def _estimate_deepseek_v41_flops(
    config: Any,
    tokens_sum: int,
    batch_seqlens: list[int] | tuple[int, ...],
    delta_time: float,
) -> float:
    """Estimate DeepSeek-V4.1-Flash training throughput in TFLOPs/s for VeRL ``FlopsCounter``."""
    cfg = _text_config(config)
    active_n = _deepseek_v41_active_linear_params(cfg)
    linear_flops = 6.0 * float(active_n) * float(tokens_sum)

    num_layers = int(getattr(cfg, "num_hidden_layers", DEEPSEEK_V41_FULL_LAYERS))
    n_heads = int(getattr(cfg, "num_attention_heads", 64))
    head_dim = int(getattr(cfg, "head_dim", 512))
    window = int(getattr(cfg, "sliding_window", 128))
    topk = int(getattr(cfg, "index_topk", 512))
    eff_k = float(window + topk)

    pairs_sum = 0.0
    for seqlen in batch_seqlens:
        s = float(int(seqlen))
        if s <= eff_k:
            pairs_sum += s * s / 2.0
        else:
            pairs_sum += eff_k * (s - eff_k / 2.0)

    # Sparse MQA fwd+bwd attention FLOPs (~12 * head_dim per attended pair per head).
    attn_flops = 12.0 * pairs_sum * float(n_heads * head_dim * num_layers)
    total_flops = linear_flops + attn_flops
    return float(total_flops * (1.0 / float(delta_time)) / 1e12)


def install_deepseek_v41_flops_counter_patch() -> bool:
    """Register ``deepseek_v41`` and ``deepseek_v41_text`` in VeRL's ``FlopsCounter.ESTIMATE_FUNC``."""
    try:
        from verl.utils import flops_counter as verl_flops_counter
    except Exception:
        return False

    changed = False
    for key in (DEEPSEEK_V41_MODEL_TYPE, DEEPSEEK_V41_TEXT_MODEL_TYPE):
        if verl_flops_counter.ESTIMATE_FUNC.get(key) is not _estimate_deepseek_v41_flops:
            verl_flops_counter.ESTIMATE_FUNC[key] = _estimate_deepseek_v41_flops
            changed = True
    return changed


def apply_deepseek_v41_veomni_verl_patches(*, fp8_w8a8: bool = False) -> None:
    """Apply the complete DeepSeek-V4.1 invariant contract on VeRL's ``model_engine: veomni``."""
    from invariant_kernel.integrations.verl.vllm_compat import (
        install_verl_vllm_deepseek_v41_compatibility,
    )

    install_veomni_verl_compat()
    register_deepseek_v41_veomni_modeling()
    install_veomni_fast_ep_stream_load()
    install_deepseek_v41_flops_counter_patch()
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    os.environ["VLLM_PLUGINS"] = "invariant_kernel"
    install_verl_vllm_deepseek_v41_compatibility(fp8_w8a8=fp8_w8a8)
    patch_verl_deepseek_v41_dedup_image_tokens()
    patch_verl_deepseek_v41_agent_loop_mm_inputs()
    patch_verl_padding_without_flash_attn()
    install_deepseek_v41_invariant_logprobs(strict=True)
    _patch_verl_deepseek_v41_output_policy()
    _patch_verl_deepseek_v41_veomni_engine(fp8_w8a8=fp8_w8a8)
    patch_verl_vllm_reserved_ports()


if "verl" in sys.modules:
    install_deepseek_v41_flops_counter_patch()


__all__ = [
    "apply_deepseek_v41_veomni_verl_patches",
    "build_deepseek_v41_veomni_eager_ops_config",
    "configure_deepseek_v41_emb_parallel",
    "deepseek_v41_moe_param_handler",
    "deepseek_v41_sleep_preserve_patterns",
    "ensure_meta_deepseek_v41_fp32_params",
    "freeze_deepseek_v41_vision_and_engram",
    "install_deepseek_v41_flops_counter_patch",
    "install_deepseek_v41_veomni_forward",
    "install_veomni_fast_ep_stream_load",
    "is_deepseek_v41_config",
    "preserve_deepseek_v41_fp32_params",
    "register_deepseek_v41_veomni_modeling",
    "relocate_deepseek_v41_engram_buffers_to_device",
]
