# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Thin VeOmni adapter binding Inkling-2-Small (``inkling2``) onto 0-ULP SM100 cores.

Allows ``native_veomni`` and ``invariant_veomni`` (BF16 or MXFP8/FP8 W8A8 UE8M0)
RL arms to share the exact same ``VeRL 0.9.1 + VeOmni 0.1.12 (FSDP2 x EP) +
vLLM 0.35.0`` engine without forking ``veomni``:

- **Model registration** (:func:`register_inkling2_veomni_modeling`): binds
  ``VeOmniInkling2ForConditionalGeneration`` and ``VeOmniInkling2ForCausalLM``
  into VeOmni's ``MODELING_REGISTRY`` with EP ``Shard(0)`` ``parallel_plan``,
  direct MXFP8 UE8M0 -> BF16 streaming load, and ``transformers==5.25.1``
  output-class compatibility.
- **Invariant arm** (:func:`install_inkling2_veomni_forward`,
  :func:`apply_inkling2_veomni_verl_patches`): redirects every Inkling-2
  operator (SM100 RMSNorm, Block AttnRes with tuple-unpacked checkpointing,
  hybrid 5:1 SWA/Global attention with static/dynamic ``k=4`` ShortConv,
  FP32 router, BF16/MXFP8 SiTU MoE with topology-invariant EP, frozen Perception
  Encoder ViT, and FP32 softcapped chunked LM-head) without replacing any
  ``nn.Parameter`` or mutating checkpoint keys.
- **FSDP2 & optimizer hygiene**: preserves AttnRes queries, router weights/bias,
  and static sconv weights in FP32 via ``native_fp32_param_groups``; freezes
  ``vision_tower`` with ``export_trainable_only=True`` plus one-time Step-0
  ``export_frozen_on_initial_sync=True`` (so ``load_format="dummy"`` vLLM receives
  real ViT weights on Step 0 and skips them on Steps >= 1) and preserves ``visual.*``
  across vLLM ``sleep(level=2)``.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial, wraps
import os
import sys
from types import MethodType
from typing import Any

import torch

from invariant_kernel.integrations.transformers.inkling2.attention import (
    inkling2_full_attention_forward,
    inkling2_sliding_attention_forward,
)
from invariant_kernel.integrations.transformers.inkling2.chunked_output import (
    INKLING2_DEFAULT_OUTPUT_CHUNK_SIZE,
    INKLING2_VOCAB_SIZE,
    ScoringRequest,
    install_chunked_output,
)
from invariant_kernel.integrations.transformers.inkling2.modeling import (
    INKLING2_FULL_LAYERS,
    INKLING2_FULL_ROUTED_EXPERTS,
    ensure_meta_inkling2_fp32_params,
    inkling2_fp32_parameters,
    inkling2_right_padded_lengths,
    inkling2_text_model,
    install_inkling2_hf_forward,
    is_inkling2_fp32_param_name,
    is_inkling2_fp32_state_name,
    normalize_inkling2_tokenizer_special_tokens,
    preserve_inkling2_fp32_params,
)
from invariant_kernel.integrations.transformers.inkling2.row_metadata import (
    ACTIVE_ROWS,
    current_rows,
    prepare_rows,
)
from invariant_kernel.integrations.verl._common import (
    patch_verl_padding_without_flash_attn,
    patch_verl_vllm_reserved_ports,
)
from invariant_kernel.integrations.verl._output_policy_base import (
    install_chunked_output_policy,
    resolve_engine_output_policy,
)

from ._common import (
    VeOmniModelSpec,
    bind_veomni_rows_kwarg,
    build_veomni_eager_ops_config,
    build_veomni_fp8_extra_audit,
    dict_compilation_config as _dict_compilation_config,
    extract_rollout_tree_forward_kwargs,
    install_veomni_row_metadata,
    patch_verl_model_veomni_engine,
    patch_verl_vllm_invariant_runtime,
    resolve_veomni_ep_state,
    run_veomni_fp8_post_optimizer,
    run_veomni_fp8_post_parallelize,
    validate_veomni_engine_config,
    verify_veomni_ep_local_experts,
)
from .compat import install_veomni_verl_compat
from .fast_stream_load import install_veomni_fast_ep_stream_load
from .inkling2_modeling import (
    _chunked_softcapped_ce_loss,
    _install_veomni_inkling2_head_scoring_hook,
    freeze_inkling2_vision_tower,
    register_inkling2_veomni_modeling,
)

def build_inkling2_veomni_eager_ops_config() -> Any:
    """Build VeOmni ``OpsImplementationConfig`` for Inkling-2 (``attn_implementation='eager'``)."""
    import dataclasses

    return dataclasses.replace(build_veomni_eager_ops_config(), attn_implementation="eager")

_INKLING2_MODEL_TYPES: frozenset[str] = frozenset({"inkling2", "inkling2_text"})
_INKLING2_MASK_KEYS: tuple[str, ...] = (
    "full_attention",
    "sliding_attention",
    "linear_attention",
)
_INKLING2_SLEEP_PRESERVE_VISION_PATTERNS: tuple[str, ...] = ("visual.*",)


def is_inkling2_config(value: Any) -> bool:
    """Return True when ``value`` (or its ``text_config``) is Inkling-2."""
    if value is None:
        return False
    if getattr(value, "model_type", None) in _INKLING2_MODEL_TYPES:
        return True
    text_cfg = getattr(value, "text_config", None)
    return getattr(text_cfg, "model_type", None) in _INKLING2_MODEL_TYPES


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


def _is_inkling2_frozen_param_name(name: str) -> bool:
    """Return True for frozen Inkling-2 Vision Tower parameters (synced on Step 0, skipped on Steps >= 1)."""
    cleaned = name
    for prefix in ("_fsdp_wrapped_module.", "module."):
        while cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    parts = cleaned.split(".")
    return "vision_tower" in parts or "visual" in parts


def _freeze_inkling2_before_forward(module: torch.nn.Module, is_ref: bool = False) -> dict[str, int]:
    """Freeze Inkling-2 Perception Encoder ViT before optimizer/FSDP construction."""
    del is_ref
    return freeze_inkling2_vision_tower(module)


def _veomni_inkling2_sliding_attention_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    relative_distance: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
    cache: Any | None = None,
    key_hidden_states: torch.Tensor | None = None,
    value_hidden_states: torch.Tensor | None = None,
    cache_offset: int = 0,
    **kwargs: Any,
):
    bind_veomni_rows_kwarg(
        kwargs,
        rows_kwarg="_inkling2_rows",
        current_rows_fn=current_rows,
        model_label="Inkling-2",
    )
    return inkling2_sliding_attention_forward(
        self,
        hidden_states,
        attention_mask=attention_mask,
        relative_distance=relative_distance,
        conv_mask=conv_mask,
        cache=cache,
        key_hidden_states=key_hidden_states,
        value_hidden_states=value_hidden_states,
        cache_offset=cache_offset,
        **kwargs,
    )


def _veomni_inkling2_full_attention_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    key_hidden_states: torch.Tensor,
    value_hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    relative_distance: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
    cache: Any | None = None,
    cache_offset: int = 0,
    **kwargs: Any,
):
    bind_veomni_rows_kwarg(
        kwargs,
        rows_kwarg="_inkling2_rows",
        current_rows_fn=current_rows,
        model_label="Inkling-2",
    )
    return inkling2_full_attention_forward(
        self,
        hidden_states,
        key_hidden_states,
        value_hidden_states,
        attention_mask=attention_mask,
        relative_distance=relative_distance,
        conv_mask=conv_mask,
        cache=cache,
        cache_offset=cache_offset,
        **kwargs,
    )


def _install_inkling2_veomni_causal_lm_labels_hook(model: torch.nn.Module) -> None:
    """Route ``labels`` / ``shift_labels`` through bounded-memory chunked 0-ULP softcapped CE.

    Avoids materializing full ``[T, 200058]`` FP32 logits on ``invariant_veomni``
    while crossing FSDP2 ``self.lm_head`` once via
    ``integrations/transformers/inkling2/chunked_output.py`` (or the single-crossing
    VeOmni head hook when ``install_chunked_output`` is not installed) and retaining
    zero vocab-sized activation tensors in autograd.
    """
    if getattr(model, "_inkling2_veomni_labels_hook_installed", False):
        return
    if not (hasattr(model, "model") and hasattr(model, "lm_head")):
        return

    _install_veomni_inkling2_head_scoring_hook(model)
    original = model.forward

    def _causal_lm_forward(
        self,
        input_ids=None,
        pixel_values=None,
        image_grid_thw=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        resolved_cache = cache if cache is not None else past_key_values
        shift_labels = kwargs.get("shift_labels", None)
        if (labels is None and shift_labels is None) or kwargs.get("return_log_probs", False):
            call_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                "inputs_embeds": inputs_embeds,
                "labels": labels,
                "use_cache": use_cache,
                "logits_to_keep": logits_to_keep,
                **kwargs,
            }
            if resolved_cache is not None:
                call_kwargs["cache"] = resolved_cache
            if pixel_values is not None:
                call_kwargs["pixel_values"] = pixel_values
            if image_grid_thw is not None:
                call_kwargs["image_grid_thw"] = image_grid_thw
            if mm_encoder_outputs is not None:
                call_kwargs["mm_encoder_outputs"] = mm_encoder_outputs
            return original(**call_kwargs)

        backbone_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "inputs_embeds": inputs_embeds,
            "use_cache": use_cache,
            **{
                k: v
                for k, v in kwargs.items()
                if k not in ("num_items_in_batch", "ignore_index", "shift_labels", "loss_reduction_group")
            },
        }
        if resolved_cache is not None:
            backbone_kwargs["cache"] = resolved_cache
        if pixel_values is not None:
            backbone_kwargs["pixel_values"] = pixel_values
        if image_grid_thw is not None:
            backbone_kwargs["image_grid_thw"] = image_grid_thw
        if mm_encoder_outputs is not None:
            backbone_kwargs["mm_encoder_outputs"] = mm_encoder_outputs

        outputs = self.model(**backbone_kwargs)
        hidden_states = outputs.last_hidden_state
        if isinstance(logits_to_keep, int):
            if logits_to_keep > 0:
                hidden_states = hidden_states[:, -logits_to_keep:, :]
        else:
            hidden_states = hidden_states[:, logits_to_keep, :]

        logit_softcap = getattr(self, "logit_softcap", None)
        if logit_softcap is not None:
            softcap = float(getattr(logit_softcap, "softcap", 0.0) or 0.0)
        else:
            tcfg = _text_config(getattr(self, "config", None))
            softcap = float(getattr(tcfg, "final_logit_softcapping", 0.0) or 0.0)

        loss = _chunked_softcapped_ce_loss(
            hidden_states,
            self.lm_head,
            softcap,
            labels=labels,
            shift_labels=shift_labels,
            ignore_index=int(kwargs.get("ignore_index", -100)),
            num_items_in_batch=kwargs.get("num_items_in_batch"),
            loss_reduction_group=kwargs.get("loss_reduction_group"),
        )

        try:
            from veomni.utils.model_outputs import CausalLMOutputWithLogProbs

            return CausalLMOutputWithLogProbs(
                loss=loss,
                logits=None,
                fused_linear_aux=None,
                past_key_values=getattr(outputs, "cache", getattr(outputs, "past_key_values", None)),
                hidden_states=getattr(outputs, "hidden_states", None),
                attentions=getattr(outputs, "attentions", None),
            )
        except Exception:
            from transformers.modeling_outputs import CausalLMOutputWithPast

            return CausalLMOutputWithPast(
                loss=loss,
                logits=None,
                past_key_values=getattr(outputs, "cache", getattr(outputs, "past_key_values", None)),
                hidden_states=getattr(outputs, "hidden_states", None),
                attentions=getattr(outputs, "attentions", None),
            )

    model.forward = MethodType(_causal_lm_forward, model)
    model._inkling2_veomni_labels_hook_installed = True


def install_inkling2_veomni_forward(
    model: torch.nn.Module,
    *,
    fp8_w8a8: bool = False,
    fp8_backward: bool | None = None,
    strict: bool = False,
    fp8_use_ue8m0: bool = True,
    tp_tree_leaves: int = 1,
    ep_tree_leaves: int = 0,
    train_vision_projector: bool = False,
) -> dict[str, Any]:
    """Bind the 0-ULP Inkling-2 SM100 operators onto a VeOmni Inkling-2 model."""
    register_inkling2_veomni_modeling()

    census = install_inkling2_hf_forward(
        model,
        strict=strict,
        fp8_w8a8=fp8_w8a8,
        fp8_backward=fp8_backward,
        fp8_use_ue8m0=fp8_use_ue8m0,
        ep_state_fn=resolve_veomni_ep_state,
        install_hf_row_metadata=False,
        install_output_hooks=False,
        tp_tree_leaves=tp_tree_leaves,
        ep_tree_leaves=ep_tree_leaves,
        train_vision_projector=bool(train_vision_projector),
    )

    text = inkling2_text_model(model)
    for layer in getattr(text, "layers", ()):
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            is_full_layer = hasattr(layer, "q_input_layernorm")
            attn.forward = MethodType(
                _veomni_inkling2_full_attention_forward
                if is_full_layer
                else _veomni_inkling2_sliding_attention_forward,
                attn,
            )
            attn._inkling2_invariant_attention = True

    install_veomni_row_metadata(text, _INKLING2_SPEC)
    _install_inkling2_veomni_causal_lm_labels_hook(model)
    if hasattr(model, "lm_head"):
        install_chunked_output(model)
    preserve_inkling2_fp32_params(model)
    freeze_inkling2_vision_tower(model, train_vision_projector=bool(train_vision_projector))

    if hasattr(model, "config"):
        model.config.use_cache = False
        tcfg = _text_config(model.config)
        if tcfg is not None:
            tcfg.use_cache = False

    if "verl" in sys.modules:
        install_inkling2_flops_counter_patch()

    model._inkling2_veomni_invariant_installed = True
    model._inkling2_native_fsdp_precision = True
    model._inkling2_fp8_w8a8 = bool(fp8_w8a8)
    model._inkling2_veomni_operator_census = dict(census)
    return census


def _inkling2_pre_build(_engine: Any) -> None:
    register_inkling2_veomni_modeling()


def _inkling2_default_strict_census(hf_config: Any) -> bool:
    tcfg = _text_config(hf_config)
    return int(getattr(tcfg, "num_hidden_layers", 0) or 0) == INKLING2_FULL_LAYERS


def _inkling2_install_forward_kwargs(
    engine: Any,
    _module: torch.nn.Module,
    strict_census: bool,
) -> dict[str, Any]:
    return extract_rollout_tree_forward_kwargs(
        engine, strict_census, attr_prefix="_inkling2"
    )


def _inkling2_post_parallelize(module: torch.nn.Module, engine: Any) -> None:
    hf_config = getattr(getattr(engine, "model_config", None), "hf_config", None)
    tcfg = _text_config(hf_config)
    ep_size, _, _ = resolve_veomni_ep_state()
    num_experts = int(
        getattr(
            tcfg,
            "n_routed_experts",
            getattr(tcfg, "num_local_experts", INKLING2_FULL_ROUTED_EXPERTS),
        )
        or INKLING2_FULL_ROUTED_EXPERTS
    )
    verify_veomni_ep_local_experts(
        module,
        ep_size=ep_size,
        num_experts=num_experts,
        expert_class_name="Inkling2Experts",
        model_label="Inkling-2",
    )


_INKLING2_SPEC = VeOmniModelSpec(
    model_label="Inkling-2",
    attr_prefix="_inkling2",
    candidate_name="inkling2-veomni-invariant",
    log_prefix="INKLING2_VEOMNI_INVARIANT_TRAINING_ROUTE",
    selected_logprob_provider="inkling2_sm100_selected_logprobs",
    is_target_config=is_inkling2_config,
    text_model_fn=inkling2_text_model,
    active_rows_var=ACTIVE_ROWS,
    prepare_rows_fn=prepare_rows,
    row_validator=inkling2_right_padded_lengths,
    install_forward_fn=install_inkling2_veomni_forward,
    wrap_text_only_output_fn=None,
    num_experts=INKLING2_FULL_ROUTED_EXPERTS,
    expected_a_log_count=0,
    expected_a_log_scalars=0,
    rows_kwarg="_inkling2_rows",
    publication_patch_attr="_inkling2_veomni_fp32_publication_patched",
    pop_rows_in_decoder=False,
    reject_shared_prefix_plan=True,
    strip_text_kwargs=(),
    set_packed_seq_lens=False,
    mask_mapping_keys=_INKLING2_MASK_KEYS,
    pop_mm_keys=("tail_padding_length",),
    pass_ple_input_ids=False,
    export_trainable_only=True,
    export_frozen_on_initial_sync=True,
    colocated_ep_3d_refit=True,
    supports_expert_parallel=True,
    extra_parallel_stream_load=True,
    align_rope_inv_freq=False,
    validate_num_experts_from_config=True,
    fp32_params_fn=inkling2_fp32_parameters,
    ensure_meta_fp32_fn=ensure_meta_inkling2_fp32_params,
    is_fp32_state_name_fn=is_inkling2_fp32_state_name,
    fp32_param_label="attn_res.query / mlp.gate.weight / static_sconv.weight",
    fp32_audit_count_key="fsdp_managed_fp32_parameters",
    fp32_audit_scalar_key="fsdp_managed_fp32_scalars",
    fp32_census_count_key="",
    is_frozen_param_name=_is_inkling2_frozen_param_name,
    freeze_before_forward_fn=_freeze_inkling2_before_forward,
    pre_build_fn=_inkling2_pre_build,
    default_strict_census_fn=_inkling2_default_strict_census,
    install_forward_kwargs_fn=_inkling2_install_forward_kwargs,
    extra_audit_fn=lambda _eng, _mod: {"fp8_w8a8": False},
    post_parallelize_fn=_inkling2_post_parallelize,
)

def _inkling2_fp8_post_parallelize(module: torch.nn.Module, engine: Any) -> None:
    _inkling2_post_parallelize(module, engine)
    run_veomni_fp8_post_parallelize(
        module,
        engine,
        attr_prefix="_inkling2",
        is_fp32_param_name_fn=is_inkling2_fp32_param_name,
        keep_dense_unsharded_after_forward=False,
    )


def _inkling2_fp8_post_optimizer(optimizer: Any, module: torch.nn.Module, _engine: Any) -> None:
    run_veomni_fp8_post_optimizer(
        optimizer,
        module,
        attr_prefix="_inkling2",
        is_fp32_param_name_fn=is_inkling2_fp32_param_name,
    )


def _inkling2_fp8_extra_audit(_eng: Any, mod: torch.nn.Module) -> dict[str, Any]:
    return build_veomni_fp8_extra_audit(
        mod,
        attr_prefix="_inkling2",
        include_fp8_backward=True,
    )


_INKLING2_FP8_SPEC = replace(
    _INKLING2_SPEC,
    candidate_name="inkling2-veomni-invariant-fp8",
    log_prefix="INKLING2_VEOMNI_INVARIANT_FP8_TRAINING_ROUTE",
    install_forward_fn=partial(install_inkling2_veomni_forward, fp8_w8a8=True),
    extra_audit_fn=_inkling2_fp8_extra_audit,
    post_parallelize_fn=_inkling2_fp8_post_parallelize,
    post_optimizer_fn=_inkling2_fp8_post_optimizer,
)


def _spec_for_mode(*, fp8_w8a8: bool = False) -> VeOmniModelSpec:
    return _INKLING2_FP8_SPEC if fp8_w8a8 else _INKLING2_SPEC


def _validate_inkling2_veomni_engine_config(engine: Any) -> None:
    hf_config = getattr(getattr(engine, "model_config", None), "hf_config", None)
    tcfg = _text_config(hf_config)
    num_experts = int(
        getattr(
            tcfg,
            "n_routed_experts",
            getattr(tcfg, "num_local_experts", INKLING2_FULL_ROUTED_EXPERTS),
        )
        or INKLING2_FULL_ROUTED_EXPERTS
    )
    validate_veomni_engine_config(engine, replace(_INKLING2_SPEC, num_experts=num_experts))


# ---------------------------------------------------------------------------
# VeRL Output Policy & Chunked FP32 Softcapped LM-Head Hook
# ---------------------------------------------------------------------------


def _resolve_inkling2_output_policy(engine: Any) -> dict[str, Any]:
    """Resolve tokenizer output vocabulary policy for Inkling-2 (V=200,058)."""
    return resolve_engine_output_policy(
        engine,
        policy_attr="_inkling2_output_policy",
        owners_attr="_inkling2_output_policy_owners",
        masks_attr="_inkling2_vocabulary_masks",
        error_prefix="Inkling-2",
        text_only=False,
        default_vocab_width=INKLING2_VOCAB_SIZE,
    )


def _load_inkling2_scoring_deps():
    return ScoringRequest, prepare_rows, inkling2_right_padded_lengths



def _patch_verl_inkling2_hf_tokenizer() -> None:
    """Wrap ``verl.utils.tokenizer.tokenizer.hf_tokenizer`` for Inkling-2 ``eos``/``pad`` fallback."""
    try:
        import verl.utils  # noqa: F401
        import verl.utils.tokenizer  # noqa: F401
        import verl.utils.tokenizer.tokenizer as verl_tok_mod
    except ModuleNotFoundError as exc:
        if not (exc.name and exc.name.startswith("verl")):
            raise
        return
    try:
        import verl.workers.config.model  # noqa: F401
    except Exception:
        pass

    current = getattr(verl_tok_mod, "hf_tokenizer", None)
    if current is None:
        return
    if getattr(current, "_inkling2_hf_tokenizer_patched", False):
        patched = current
    else:
        original_hf_tokenizer = current

        @wraps(original_hf_tokenizer)
        def _wrapped_hf_tokenizer(name_or_path, *args, **kwargs):
            tok = original_hf_tokenizer(name_or_path, *args, **kwargs)
            return normalize_inkling2_tokenizer_special_tokens(
                tok,
                name_or_path=name_or_path,
            )

        _wrapped_hf_tokenizer._inkling2_hf_tokenizer_patched = True
        _wrapped_hf_tokenizer._original_hf_tokenizer = original_hf_tokenizer
        verl_tok_mod.hf_tokenizer = _wrapped_hf_tokenizer
        patched = _wrapped_hf_tokenizer

    for mod_name in (
        "verl.utils.tokenizer",
        "verl.utils",
        "verl.workers.config.model",
        "verl.trainer.main_ppo",
        "verl.trainer.main_generation",
        "verl.model_merger.base_model_merger",
        "verl.model_merger.megatron_model_merger",
    ):
        reexport_mod = sys.modules.get(mod_name)
        if reexport_mod is not None and hasattr(reexport_mod, "hf_tokenizer"):
            reexport_mod.hf_tokenizer = patched


def _patch_verl_inkling2_hf_processor() -> None:
    """Wrap ``verl.utils.tokenizer.tokenizer.hf_processor`` to accept ``Inkling2Processor``.

    Upstream VeRL 0.9.1's ``hf_processor`` uses a hardcoded processor-class
    match table that predates ``Inkling2Processor`` and falls back to ``None``.
    Inkling-2 uses standard 1D RoPE (no ``get_rope_index`` binding required,
    matching ``Gemma4Processor``), and exposes ``image_token_id`` so both vLLM
    rollout and VeOmni ``compute_log_prob`` resolve the exact same
    ``banned_token_ids`` output policy.
    """
    try:
        import verl.utils  # noqa: F401
        import verl.utils.tokenizer  # noqa: F401
        import verl.utils.tokenizer.tokenizer as verl_tok_mod
    except ModuleNotFoundError as exc:
        if not (exc.name and exc.name.startswith("verl")):
            raise
        return
    try:
        import verl.workers.config.model  # noqa: F401
    except Exception:
        pass

    current = getattr(verl_tok_mod, "hf_processor", None)
    if current is None:
        return
    if getattr(current, "_inkling2_hf_processor_patched", False):
        patched = current
    else:
        original_hf_processor = current

        @wraps(original_hf_processor)
        def _wrapped_hf_processor(name_or_path, **kwargs):
            from transformers import AutoConfig, AutoProcessor, PreTrainedTokenizerBase

            try:
                candidate = AutoProcessor.from_pretrained(name_or_path, **kwargs)
                if (
                    not isinstance(candidate, PreTrainedTokenizerBase)
                    and candidate.__class__.__name__ == "Inkling2Processor"
                ):
                    candidate.config = AutoConfig.from_pretrained(name_or_path, **kwargs)
                    normalize_inkling2_tokenizer_special_tokens(
                        getattr(candidate, "tokenizer", None),
                        config=candidate.config,
                        name_or_path=name_or_path,
                    )
                    return candidate
            except Exception:
                pass
            return original_hf_processor(name_or_path, **kwargs)

        _wrapped_hf_processor._inkling2_hf_processor_patched = True
        _wrapped_hf_processor._original_hf_processor = original_hf_processor
        verl_tok_mod.hf_processor = _wrapped_hf_processor
        patched = _wrapped_hf_processor

    for mod_name in (
        "verl.utils.tokenizer",
        "verl.utils",
        "verl.workers.config.model",
        "verl.model_merger.base_model_merger",
        "verl.model_merger.megatron_model_merger",
    ):
        reexport_mod = sys.modules.get(mod_name)
        if reexport_mod is not None and hasattr(reexport_mod, "hf_processor"):
            reexport_mod.hf_processor = patched


def _patch_verl_inkling2_multimodal_inputs() -> None:
    """Delegate to the unified VeRL/transformers>=5.25 multimodal placeholder bridge."""
    from .compat import patch_verl_multimodal_processor_placeholder_compat

    patch_verl_multimodal_processor_placeholder_compat()


def _patch_verl_inkling2_output_policy(
    *,
    enabled: bool = True,
    chunk_size: int = INKLING2_DEFAULT_OUTPUT_CHUNK_SIZE,
) -> None:
    """Install Inkling-2 chunked FP32 softcapped scoring in VeRL."""
    install_chunked_output_policy(
        model_prefix="Inkling-2",
        attr_prefix="_inkling2",
        patch_marker_attr="_inkling2_output_policy_patched",
        is_target_config=is_inkling2_config,
        score_result_key="inkling2_scores",
        scoring_kwarg="_inkling2_scoring",
        load_scoring_deps=_load_inkling2_scoring_deps,
        vocab_width=INKLING2_VOCAB_SIZE,
        enabled=enabled,
        chunk_size=chunk_size,
        prepare_error_prefix="Inkling-2 output policy",
        record_original_attrs=True,
        text_only=False,
    )


# ---------------------------------------------------------------------------
# VeOmniEngine Build, FSDP2 FP32 Groups, & Colocated 3D EP Weight Refit
# ---------------------------------------------------------------------------


def _patch_verl_inkling2_veomni_engine(*, fp8_w8a8: bool = False) -> None:
    """Install Inkling-2-scoped ``VeOmniEngine`` build, FSDP2 FP32 groups, and 3D EP refit hooks."""
    patch_verl_model_veomni_engine(
        _spec_for_mode(fp8_w8a8=fp8_w8a8),
        fp8_w8a8=fp8_w8a8,
    )


# ---------------------------------------------------------------------------
# VeRL vLLM Rollout Runtime Contract for Inkling-2
# ---------------------------------------------------------------------------


def _inkling2_compilation_config(
    requested: dict[str, Any] | None,
    *,
    cudagraph_mode: str = "FULL_AND_PIECEWISE",
) -> dict[str, Any]:
    """Build Inkling-2 ``VLLM_COMPILE (mode=3)`` + ``FULL_AND_PIECEWISE`` config."""
    from invariant_kernel.integrations.vllm.compilation import (
        inkling2_invariant_compilation_config,
    )

    return inkling2_invariant_compilation_config(requested, cudagraph_mode=cudagraph_mode)


def inkling2_sleep_preserve_patterns(
    hf_config: Any,
    engine_kwargs: dict[str, Any],
) -> list[str]:
    """Return frozen ViT parameter patterns preserved across vLLM ``sleep(level=2)``."""
    if bool(engine_kwargs.get("language_model_only")):
        return []
    if getattr(hf_config, "vision_config", None) is None:
        return []
    return list(_INKLING2_SLEEP_PRESERVE_VISION_PATTERNS)


_inkling2_sleep_preserve_patterns = inkling2_sleep_preserve_patterns


def _patch_verl_vllm_inkling2_invariant_runtime(*, fp8_w8a8: bool = False) -> None:
    """Enforce Inkling-2 invariant vLLM rollout settings inside VeRL's ``vLLMHttpServer``."""
    patch_verl_vllm_invariant_runtime(
        model_label="Inkling-2",
        attr_prefix="_inkling2",
        is_target_config=is_inkling2_config,
        compilation_config_fn=_inkling2_compilation_config,
        fp8_w8a8=fp8_w8a8,
        fp8_config_prefix="inkling2",
        sleep_preserve_patterns_fn=inkling2_sleep_preserve_patterns,
    )


# ---------------------------------------------------------------------------
# VeRL FlopsCounter Registration for Inkling-2 (48L 5:1 SWA+Global, E=384 K=8)
# ---------------------------------------------------------------------------


def _inkling2_layer_counts(cfg: Any) -> tuple[int, int]:
    """Return ``(num_local_swa, num_global_full)`` for an Inkling-2 text config."""
    num_layers = int(getattr(cfg, "num_hidden_layers", INKLING2_FULL_LAYERS))
    layer_types = getattr(cfg, "layer_types", None)
    if layer_types:
        num_local = sum(
            1 for lt in layer_types if lt in ("hybrid_sliding", "sliding_attention")
        )
        num_full = num_layers - num_local
        return num_local, num_full
    local_ids = getattr(cfg, "local_layer_ids", None)
    if local_ids is not None:
        num_local = sum(1 for idx in local_ids if 0 <= int(idx) < num_layers)
        return num_local, num_layers - num_local
    return 0, num_layers


def _inkling2_active_linear_params(config: Any) -> tuple[int, int, int]:
    """Return ``(trainable_active_N, num_local_swa, num_global_full)`` for Inkling-2.

    Matches the exact active trainable parameter accounting in ``roofline.md``:
    - Attention projections per layer: ``q_proj``, ``k_proj``, ``v_proj``,
      ``o_proj.gate_proj``, ``o_proj.linear``, ``relative_position_bias.linear``,
      ``sink_proj``, plus dynamic sconv ``k/v weight_proj`` on global full layers.
    - MoE per layer: router ``gate.weight`` (``H * E``) + ``K`` active SiTU experts
      (``K * 3 * H * I``).
    - Embedding + unembedding: ``(vocab_size + unpadded_vocab_size) * H``.
    """
    cfg = _text_config(config)
    num_local, num_full = _inkling2_layer_counts(cfg)
    num_layers = num_local + num_full

    hidden_size = int(cfg.hidden_size)
    vocab_size = int(getattr(cfg, "vocab_size", 201_024))
    unpadded_vocab_size = int(getattr(cfg, "unpadded_vocab_size", INKLING2_VOCAB_SIZE))
    d_rel = int(getattr(cfg, "d_rel", 16) or 16)
    sconv_k = int(getattr(cfg, "sconv_kernel_size", 4) or 4)

    full_hq = int(getattr(cfg, "num_attention_heads", 48))
    full_hkv = int(getattr(cfg, "num_key_value_heads", 8))
    full_d = int(getattr(cfg, "head_dim", 128))
    swa_hq = int(getattr(cfg, "swa_num_attention_heads", full_hq) or full_hq)
    swa_hkv = int(getattr(cfg, "swa_num_key_value_heads", full_hkv) or full_hkv)
    swa_d = int(getattr(cfg, "swa_head_dim", full_d) or full_d)

    def _attn_linear_n(hq: int, hkv: int, head_dim: int, *, is_full: bool) -> int:
        q_dim = hq * head_dim
        kv_dim = hkv * head_dim
        n = (
            hidden_size * q_dim  # q_proj.linear
            + hidden_size * kv_dim  # k_proj.linear
            + hidden_size * kv_dim  # v_proj.linear
            + hidden_size * q_dim  # o_proj.gate_proj
            + q_dim * hidden_size  # o_proj.linear
            + hidden_size * (hq * d_rel)  # relative_position_bias.linear
            + hidden_size * hq  # sink_proj
        )
        if is_full:
            n += 2 * hidden_size * (hkv * sconv_k)  # k/v dynamic sconv weight_proj
        return n

    local_attn_n = _attn_linear_n(swa_hq, swa_hkv, swa_d, is_full=False)
    full_attn_n = _attn_linear_n(full_hq, full_hkv, full_d, is_full=True)

    num_experts = int(
        getattr(cfg, "n_routed_experts", getattr(cfg, "num_local_experts", INKLING2_FULL_ROUTED_EXPERTS))
        or INKLING2_FULL_ROUTED_EXPERTS
    )
    top_k = int(getattr(cfg, "num_experts_per_tok", 8) or 8)
    moe_inter = int(getattr(cfg, "moe_intermediate_size", getattr(cfg, "intermediate_size", 2304)))
    moe_per_layer_n = hidden_size * num_experts + top_k * 3 * hidden_size * moe_inter

    embed_unembed_n = (vocab_size + unpadded_vocab_size) * hidden_size
    trainable_n = (
        local_attn_n * num_local
        + full_attn_n * num_full
        + moe_per_layer_n * num_layers
        + embed_unembed_n
    )
    return trainable_n, num_local, num_full


def _estimate_inkling2_flops(
    config: Any,
    tokens_sum: int,
    batch_seqlens: list[int] | tuple[int, ...],
    delta_time: float,
) -> float:
    """Estimate Inkling-2-Small training throughput in TFLOPs/s for VeRL ``FlopsCounter``.

    Computes exact 6N active linear FLOPs plus hybrid 5:1 SWA (``W=1024``) and
    Global-Full core attention FLOPs (fwd + bwd = ``12 * pairs * HQ * D``).
    """
    cfg = _text_config(config)
    trainable_n, num_local, num_full = _inkling2_active_linear_params(cfg)
    linear_flops = 6.0 * float(trainable_n) * float(tokens_sum)

    full_hq = int(getattr(cfg, "num_attention_heads", 48))
    full_d = int(getattr(cfg, "head_dim", 128))
    swa_hq = int(getattr(cfg, "swa_num_attention_heads", full_hq) or full_hq)
    swa_d = int(getattr(cfg, "swa_head_dim", full_d) or full_d)
    window = int(getattr(cfg, "sliding_window_size", 1024) or 1024)

    swa_pairs_sum = 0.0
    full_pairs_sum = 0.0
    for seqlen in batch_seqlens:
        seq = int(seqlen)
        s = float(seq)
        full_pairs_sum += s * s / 2.0
        if window <= 0 or seq <= window:
            swa_pairs_sum += s * s / 2.0
        else:
            w = float(window)
            swa_pairs_sum += w * (s - w / 2.0)

    attn_flops = (
        12.0 * swa_pairs_sum * float(swa_hq * swa_d * num_local)
        + 12.0 * full_pairs_sum * float(full_hq * full_d * num_full)
    )
    total_flops = linear_flops + attn_flops
    return float(total_flops * (1.0 / float(delta_time)) / 1e12)


def install_inkling2_flops_counter_patch() -> bool:
    """Register ``inkling2`` and ``inkling2_text`` in VeRL's ``FlopsCounter.ESTIMATE_FUNC``."""
    try:
        from verl.utils import flops_counter as verl_flops_counter
    except Exception:
        return False

    changed = False
    for key in ("inkling2", "inkling2_text"):
        if verl_flops_counter.ESTIMATE_FUNC.get(key) is not _estimate_inkling2_flops:
            verl_flops_counter.ESTIMATE_FUNC[key] = _estimate_inkling2_flops
            changed = True
    return changed


def apply_inkling2_veomni_verl_patches(*, fp8_w8a8: bool = False) -> None:
    """Apply the complete Inkling-2 invariant contract on VeRL's ``model_engine: veomni``."""
    from invariant_kernel.integrations.transformers.inkling2.invariant_logprob import (
        install_inkling2_invariant_logprobs,
    )
    from invariant_kernel.integrations.verl.vllm_compat import (
        install_verl_vllm_fused_moe_compatibility,
    )

    install_veomni_verl_compat()
    register_inkling2_veomni_modeling()
    install_veomni_fast_ep_stream_load()
    install_inkling2_flops_counter_patch()
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    os.environ["VLLM_PLUGINS"] = "invariant_kernel"
    install_verl_vllm_fused_moe_compatibility()
    patch_verl_padding_without_flash_attn()
    install_inkling2_invariant_logprobs(strict=True)
    _patch_verl_inkling2_hf_tokenizer()
    _patch_verl_inkling2_hf_processor()
    _patch_verl_inkling2_multimodal_inputs()
    _patch_verl_inkling2_output_policy()
    _patch_verl_inkling2_veomni_engine(fp8_w8a8=fp8_w8a8)
    patch_verl_vllm_reserved_ports()
    _patch_verl_vllm_inkling2_invariant_runtime(fp8_w8a8=fp8_w8a8)


if "verl" in sys.modules:
    install_inkling2_flops_counter_patch()


__all__ = [
    "apply_inkling2_veomni_verl_patches",
    "build_inkling2_veomni_eager_ops_config",
    "inkling2_sleep_preserve_patterns",
    "install_inkling2_flops_counter_patch",
    "install_inkling2_veomni_forward",
    "install_veomni_fast_ep_stream_load",
    "is_inkling2_config",
    "normalize_inkling2_tokenizer_special_tokens",
    "preserve_inkling2_fp32_params",
    "register_inkling2_veomni_modeling",
]
