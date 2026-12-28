# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Thin VeOmni adapter binding Qwen3.5-MoE onto the shared invariant SM100 cores.

Allows the ``default`` and ``invariant`` arms of Qwen3.5-35B-A3B RL to share the
exact same ``VeRL 0.9.1 + VeOmni (model_engine: veomni, FSDP2) + vLLM 0.32.0``
engine while changing only the device operators:

- **Default arm**: calls ``install_veomni_verl_compat()`` only, leaving VeOmni's
  native FA/FLA/Quack kernels and stock vLLM untouched.
- **Invariant arm**: calls ``apply_qwen35_veomni_verl_patches()`` (or standalone
  ``install_qwen35_veomni_forward(model)``), redirecting every Qwen3.5-MoE
  operator (Linear, Zero-Centered RMSNorm, GDN Gated RMSNorm, Partial RoPE,
  Ragged Gated FA4 Attention, GDN CPR + Conv1d, Complete SwiGLU MoE, Chunked
  Selected-Logprob LM-Head, and vLLM-matched Vision Tower) to the existing
  ``invariant_kernel.integrations.transformers.qwen3_5`` and ``kernels/{common,gdn,qwen35}``
  implementations with zero kernel duplication and zero Parameter replacement.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial, wraps
import os
from types import MethodType
from typing import Any

import torch

from invariant_kernel.integrations.transformers._gradient_checkpointing import (
    call_with_gradient_checkpointing,
)
from invariant_kernel.integrations.transformers.qwen3_5.chunked_output import (
    install_chunked_output,
)
from invariant_kernel.integrations.transformers.qwen3_5.invariant_vision import (
    install_qwen35_vllm_vision_frontend,
)
from invariant_kernel.integrations.transformers.qwen3_5.modeling import (
    _attention_forward,
    _fp8_linear_forward,
    _fused_add_zero_centered_norm,
    _gated_norm_forward,
    _gdn_forward,
    _is_text_linear,
    _linear_forward,
    _moe_experts_ep_forward,
    _moe_forward,
    _right_padded_lengths,
    _text_model,
    _zero_centered_norm_forward,
    preserve_qwen35_a_log_across_module_to,
)
from invariant_kernel.integrations.transformers.qwen3_5.row_metadata import (
    _ACTIVE_ROWS,
    current_rows,
    prepare_rows,
)
from invariant_kernel.integrations.verl._common import (
    is_qwen35_config,
    patch_verl_padding_without_flash_attn,
    patch_verl_vllm_reserved_ports,
)

from ._common import (
    VeOmniModelSpec,
    align_text_rope_inv_freq_cpu_fp32,
    bind_veomni_rows_kwarg,
    build_veomni_eager_ops_config,
    ensure_meta_a_log_fp32 as _ensure_meta_a_log_fp32,
    freeze_visual_encoder_keep_merger,
    install_veomni_invariant_engine,
    install_veomni_multimodal_text_only_guard,
    install_veomni_row_metadata,
    layer_type as _layer_type,
    make_veomni_gdn_forward,
    refresh_veomni_vision_cache,
    resolve_veomni_ep_state,
    validate_veomni_engine_config,
    verify_veomni_ep_local_experts,
    visual_module,
)
from .compat import install_veomni_verl_compat

_EXPECTED_FULL_CENSUS: dict[str, int] = {
    "layers": 40,
    "gdn_layers": 30,
    "full_attention_layers": 10,
    "moe_layers": 40,
    "zero_centered_norms": 101,
    "gdn_gated_norms": 30,
    "shared_linears": 351,
    "fp32_A_log": 30,
}

build_qwen35_veomni_eager_ops_config = build_veomni_eager_ops_config


def _wrap_qwen35_text_only_output(inner_self: Any, outputs: Any) -> Any:
    from veomni.models.transformers.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeModelOutputWithPast,
        Qwen3_5MoeMTPContextOutput,
    )

    output_kwargs = dict(outputs)
    output_kwargs["rope_deltas"] = inner_self.rope_deltas
    if getattr(outputs, "mtp_context", None) is not None:
        return Qwen3_5MoeMTPContextOutput(**output_kwargs)
    return Qwen3_5MoeModelOutputWithPast(**output_kwargs)


def _freeze_qwen35_before_forward(module: torch.nn.Module, is_ref: bool) -> dict[str, int]:
    audit = freeze_visual_encoder_keep_merger(module, is_ref=is_ref)
    if visual_module(module) is not None:
        module._qwen35_verl_frozen_visual_parameters = audit.get(
            "frozen_visual_parameters", 0
        )
        module._qwen35_verl_trainable_visual_merger_parameters = audit.get(
            "trainable_visual_merger_parameters", 0
        )
    return audit


# VeOmni's Qwen3_5MoeDecoderLayer.forward invokes linear_attn with explicit
# keyword arguments and does not forward **kwargs, so recover the
# invocation-owned PackedRowMetadata from the layer ContextVar.
_veomni_gdn_forward = make_veomni_gdn_forward(
    lambda *a, **kw: _gdn_forward(*a, **kw),
    rows_kwarg="_qwen35_rows",
    current_rows_fn=current_rows,
    model_label="Qwen3.5",
)


def _veomni_attention_forward(
    self,
    hidden_states,
    position_embeddings,
    attention_mask,
    past_key_values=None,
    **kwargs,
):
    bind_veomni_rows_kwarg(
        kwargs,
        rows_kwarg="_qwen35_rows",
        current_rows_fn=current_rows,
        model_label="Qwen3.5",
    )
    return _attention_forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask,
        past_key_values=past_key_values,
        **kwargs,
    )


def _veomni_qwen35_decoder_layer_body(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    past_key_values: Any | None = None,
    cache_position: torch.LongTensor | None = None,
    **kwargs: Any,
):
    """VeOmni Qwen3.5 decoder layer with 0-ULP fused SM100 residual-add + post-attn RMSNorm."""
    return_router_logits = kwargs.pop("return_router_logits", False)
    residual = hidden_states

    hidden_states = self.input_layernorm(hidden_states)

    cu_seq_lens_q = kwargs.get("cu_seq_lens_q", None)
    assert cu_seq_lens_q is not None, (
        "cu_seq_lens_q must be provided to support varlen Flash Linear Attention, varlen Conv1D,"
        "and to remove the full Flash Attention CPU-GPU sync."
    )
    linear_attn_cu_seq_lens_q = kwargs.pop("linear_attn_cu_seq_lens_q", cu_seq_lens_q)
    linear_attn_cu_seqlens_list = kwargs.pop("cu_seqlens_list_q", None)
    linear_attn_chunk_indices = kwargs.pop("chunk_indices_q", None)
    linear_attn_chunk_indices_list = kwargs.pop("chunk_indices_list_q", None)

    if self.block_type == "linear_attention":
        hidden_states = self.linear_attn(
            hidden_states=hidden_states,
            cache_params=past_key_values,
            cache_position=cache_position,
            attention_mask=attention_mask,
            cu_seq_lens_q=linear_attn_cu_seq_lens_q,
            cu_seqlens_list=linear_attn_cu_seqlens_list,
            chunk_indices=linear_attn_chunk_indices,
            chunk_indices_list=linear_attn_chunk_indices_list,
        )
    elif self.block_type == "full_attention":
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )

    hidden_states, residual = _fused_add_zero_centered_norm(
        hidden_states, residual, self.post_attention_layernorm
    )

    hidden_states = self.mlp(hidden_states)
    router_logits = None
    if isinstance(hidden_states, tuple):
        hidden_states, router_logits = hidden_states
    hidden_states = residual + hidden_states
    if return_router_logits:
        return hidden_states, router_logits
    return hidden_states


@wraps(_veomni_qwen35_decoder_layer_body)
def _veomni_qwen35_decoder_layer_forward(self, *args: Any, **kwargs: Any):
    return call_with_gradient_checkpointing(
        self, _veomni_qwen35_decoder_layer_body, *args, **kwargs
    )


def _install_veomni_row_metadata(text: torch.nn.Module) -> None:
    install_veomni_row_metadata(text, _QWEN35_SPEC)


def _install_veomni_multimodal_text_only_guard(model: torch.nn.Module) -> None:
    install_veomni_multimodal_text_only_guard(model, _QWEN35_SPEC)


def _align_qwen35_text_rope_inv_freq_cpu_fp32(model: torch.nn.Module) -> None:
    align_text_rope_inv_freq_cpu_fp32(model, _QWEN35_SPEC)


def install_qwen35_veomni_forward(
    model: torch.nn.Module,
    *,
    strict: bool = True,
    install_vision: bool = True,
    max_tokens: int | None = None,
    fp8_w8a8: bool = False,
    fp8_use_ue8m0: bool = True,
    fp8_include_gdn: bool = False,
    fp8_include_lm_head: bool = False,
) -> dict[str, int]:
    """Bind the shared Qwen3.5 invariant SM100 operators onto a VeOmni Qwen3.5-MoE model.

    Never replaces any ``nn.Parameter`` or mutates checkpoint keys. Works on
    both full 40-layer checkpoints (``strict=True``) and tiny-config models
    (``strict=False``).
    """
    from invariant_kernel.kernels.qwen35.moe import (
        QWEN35_MOE_STRUCTURAL_MAX_TOKENS,
    )
    from invariant_kernel.kernels.qwen35.moe_cute import qwen35_require_cute_api

    if getattr(model, "mtp", None) is not None:
        raise RuntimeError("Qwen3.5 VeOmni invariant forward does not admit MTP heads")

    resolved_max_tokens = (
        QWEN35_MOE_STRUCTURAL_MAX_TOKENS if max_tokens is None else int(max_tokens)
    )
    if resolved_max_tokens <= 0 or resolved_max_tokens > QWEN35_MOE_STRUCTURAL_MAX_TOKENS:
        raise RuntimeError(
            "Qwen3.5 VeOmni canonical CuTe MoE token capacity must be in "
            f"[1, {QWEN35_MOE_STRUCTURAL_MAX_TOKENS}], found {resolved_max_tokens}"
        )

    text = _text_model(model)
    layers = list(getattr(text, "layers", ()))
    linear_layers = [layer for layer in layers if _layer_type(layer) == "linear_attention"]
    full_layers = [layer for layer in layers if _layer_type(layer) == "full_attention"]
    moes = [getattr(layer, "mlp", None) for layer in layers]
    zero_norms = [
        module
        for module in text.modules()
        if module.__class__.__name__ == "Qwen3_5MoeRMSNorm"
    ]
    gated_norms = [
        module
        for module in text.modules()
        if module.__class__.__name__ == "Qwen3_5MoeRMSNormGated"
    ]
    named_linears = [
        (name, module)
        for name, module in model.named_modules()
        if _is_text_linear(name, module)
    ]
    linears = [module for _, module in named_linears]

    census = {
        "layers": len(layers),
        "gdn_layers": len(linear_layers),
        "full_attention_layers": len(full_layers),
        "moe_layers": sum(module is not None for module in moes),
        "zero_centered_norms": len(zero_norms),
        "gdn_gated_norms": len(gated_norms),
        "shared_linears": len(linears),
        "fp32_A_log": sum(
            layer.linear_attn.A_log.dtype is torch.float32 for layer in linear_layers
        ),
    }

    bad_a_log = [
        index
        for index, layer in enumerate(linear_layers)
        if layer.linear_attn.A_log.dtype is not torch.float32
    ]
    if bad_a_log:
        raise RuntimeError(
            "Qwen3.5 invariant VeOmni forward requires checkpoint-exact FP32 A_log; "
            f"layers {bad_a_log[:8]} have non-FP32 dtype. Keep A_log in FP32 before "
            "weight loading rather than upcasting an already-rounded BF16 Parameter."
        )
    if strict and census != _EXPECTED_FULL_CENSUS:
        raise RuntimeError(
            f"Qwen3.5 VeOmni operator census mismatch: {census}, expected {_EXPECTED_FULL_CENSUS}"
        )
    if any(module is not None for module in moes):
        qwen35_require_cute_api()

    if fp8_w8a8:
        from invariant_kernel.kernels.qwen35.moe_fp8 import (
            qwen35_is_fp8_linear_name,
        )

        for name, module in named_linears:
            use_fp8 = qwen35_is_fp8_linear_name(
                name,
                tuple(module.weight.shape),
                include_gdn=fp8_include_gdn,
                include_lm_head=fp8_include_lm_head,
            )
            module.forward = MethodType(
                _fp8_linear_forward if use_fp8 else _linear_forward, module
            )
            module._qwen35_invariant_linear = True
            module._qwen35_fp8_w8a8 = bool(use_fp8)
            module._qwen35_fp8_use_ue8m0 = bool(fp8_use_ue8m0)
    else:
        for module in linears:
            module.forward = MethodType(_linear_forward, module)
            module._qwen35_invariant_linear = True
    for module in zero_norms:
        module.forward = MethodType(_zero_centered_norm_forward, module)
        module._qwen35_invariant_norm = True
    for module in gated_norms:
        module.forward = MethodType(_gated_norm_forward, module)
        module._qwen35_invariant_gated_norm = True
    for layer in linear_layers:
        layer.linear_attn.forward = MethodType(_veomni_gdn_forward, layer.linear_attn)
        layer.linear_attn._qwen35_invariant_gdn = True
    for layer in full_layers:
        layer.self_attn.forward = MethodType(_veomni_attention_forward, layer.self_attn)
        layer.self_attn._qwen35_invariant_attention = True
    for module in moes:
        if module is None:
            continue
        if not hasattr(module, "_qwen35_original_moe_forward"):
            module._qwen35_original_moe_forward = module.forward
        module.forward = MethodType(_moe_forward, module)
        module._qwen35_invariant_moe = True
        module._qwen35_moe_max_tokens = resolved_max_tokens
        module._qwen35_ep_state_fn = resolve_veomni_ep_state
        module._qwen35_fp8_w8a8 = bool(fp8_w8a8)
        module._qwen35_fp8_use_ue8m0 = bool(fp8_use_ue8m0)
        experts = getattr(module, "experts", None)
        if experts is not None:
            if not hasattr(experts, "_qwen35_original_experts_forward"):
                experts._qwen35_original_experts_forward = experts.forward
            experts.forward = MethodType(_moe_experts_ep_forward, experts)
            experts._qwen35_ep_state_fn = resolve_veomni_ep_state

    for layer in layers:
        if (
            layer.__class__.__name__ == "Qwen3_5MoeDecoderLayer"
            and not hasattr(layer, "_qwen35_original_decoder_forward")
        ):
            layer._qwen35_original_decoder_forward = layer.forward
            layer.forward = MethodType(_veomni_qwen35_decoder_layer_forward, layer)
            layer._qwen35_fused_add_norm = True

    _install_veomni_row_metadata(text)
    _install_veomni_multimodal_text_only_guard(model)
    _align_qwen35_text_rope_inv_freq_cpu_fp32(model)
    install_chunked_output(model)
    preserve_qwen35_a_log_across_module_to(model)

    if install_vision:
        visual = visual_module(model)
        if visual is not None:
            install_qwen35_vllm_vision_frontend(model, strict=strict)
            refresh_veomni_vision_cache(model)

    if hasattr(model, "config"):
        model.config.use_cache = False
        if hasattr(model.config, "text_config"):
            model.config.text_config.use_cache = False

    model._qwen35_veomni_invariant_installed = True
    model._qwen35_native_fsdp_precision = True
    model._qwen35_veomni_operator_census = dict(census)
    return census


def _post_parallelize_qwen35(module: torch.nn.Module, engine: Any) -> None:
    del engine
    ep_size, _, _ = resolve_veomni_ep_state()
    verify_veomni_ep_local_experts(
        module,
        ep_size=ep_size,
        num_experts=_QWEN35_SPEC.num_experts,
        expert_class_name="Qwen3_5MoeExperts",
        model_label="Qwen3.5",
    )


_QWEN35_SPEC = VeOmniModelSpec(
    model_label="Qwen3.5",
    attr_prefix="_qwen35",
    candidate_name="qwen3.5-35b-a3b-veomni-invariant",
    log_prefix="QWEN35_VEOMNI_INVARIANT_TRAINING_ROUTE",
    selected_logprob_provider="qwen35_fixed_dag_selected_logprobs",
    is_target_config=is_qwen35_config,
    text_model_fn=_text_model,
    active_rows_var=_ACTIVE_ROWS,
    prepare_rows_fn=prepare_rows,
    row_validator=_right_padded_lengths,
    install_forward_fn=install_qwen35_veomni_forward,
    wrap_text_only_output_fn=_wrap_qwen35_text_only_output,
    num_experts=256,
    expected_a_log_count=30,
    expected_a_log_scalars=960,
    rows_kwarg="_qwen35_rows",
    publication_patch_attr="_qwen35_veomni_fp32_publication_patched",
    pop_rows_in_decoder=False,
    reject_shared_prefix_plan=True,
    strip_text_kwargs=(),
    set_packed_seq_lens=False,
    mask_mapping_keys=("full_attention", "linear_attention"),
    pop_mm_keys=("image_mask", "video_mask", "multimodal_metadata"),
    pass_ple_input_ids=False,
    export_trainable_only=False,
    supports_expert_parallel=True,
    freeze_before_forward_fn=_freeze_qwen35_before_forward,
    post_parallelize_fn=_post_parallelize_qwen35,
)


_QWEN35_FP8_SPEC = replace(
    _QWEN35_SPEC,
    candidate_name="qwen3.5-35b-a3b-veomni-invariant-fp8",
    log_prefix="QWEN35_VEOMNI_INVARIANT_FP8_TRAINING_ROUTE",
    install_forward_fn=partial(install_qwen35_veomni_forward, fp8_w8a8=True),
)


def _spec_for_mode(*, fp8_w8a8: bool = False) -> VeOmniModelSpec:
    return _QWEN35_FP8_SPEC if fp8_w8a8 else _QWEN35_SPEC


def _validate_veomni_engine_config(engine: Any) -> None:
    validate_veomni_engine_config(engine, _QWEN35_SPEC)


def _patch_verl_qwen35_veomni_engine(*, fp8_w8a8: bool = False) -> None:
    """Install thin Qwen3.5-only build and weight-export hooks on ``VeOmniEngine``."""
    install_veomni_invariant_engine(_spec_for_mode(fp8_w8a8=fp8_w8a8))


def apply_qwen35_veomni_verl_patches(*, fp8_w8a8: bool = False) -> None:
    """Apply the complete Qwen3.5 invariant contract on VeRL's ``model_engine: veomni``."""
    from invariant_kernel.integrations.transformers.qwen3_5.invariant_logprob import (
        install_qwen35_invariant_logprobs,
    )
    from invariant_kernel.integrations.verl.qwen3_5.patches.output_policy import (
        _patch_verl_qwen35_output_policy,
    )
    from invariant_kernel.integrations.verl.qwen3_5.patches.vllm import (
        _patch_verl_vllm_qwen35_invariant_runtime,
    )
    from invariant_kernel.integrations.verl.vllm_compat import (
        install_verl_vllm_fused_moe_compatibility,
    )

    install_veomni_verl_compat()
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    os.environ["VLLM_PLUGINS"] = "invariant_kernel"
    install_verl_vllm_fused_moe_compatibility()
    patch_verl_padding_without_flash_attn()
    install_qwen35_invariant_logprobs(strict=True)
    _patch_verl_qwen35_output_policy()
    _patch_verl_qwen35_veomni_engine(fp8_w8a8=fp8_w8a8)
    patch_verl_vllm_reserved_ports()
    _patch_verl_vllm_qwen35_invariant_runtime()


__all__ = [
    "apply_qwen35_veomni_verl_patches",
    "build_qwen35_veomni_eager_ops_config",
    "install_qwen35_veomni_forward",
]
