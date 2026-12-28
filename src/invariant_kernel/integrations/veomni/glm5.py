# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Thin VeOmni adapter binding GLM-5.3 (``glm_moe_dsa``) onto 0-ULP SM100 cores.

Allows the ``native_veomni`` and ``invariant_veomni`` (BF16 or FP8 W8A8) arms
of GLM-5.3 RL to share the exact same ``VeRL 0.9.1 + VeOmni 0.1.12 (FSDP2 × EP)
+ vLLM 0.32.0`` engine:

- **ABI skew fix** (:func:`patch_veomni_glm_moe_dsa_mask_abi`): resolves the
  ``veomni==0.1.12`` vs ``transformers==5.19.0`` ``KeyError('indexed_attention')``
  in ``GlmMoeDsaModel.forward`` cleanly for both ``native_veomni`` (zero
  arithmetic change) and ``invariant_veomni``.
- **Invariant arm** (:func:`install_glm5_veomni_forward`,
  :func:`apply_glm5_veomni_verl_patches`): redirects every GLM-5.3 operator
  (RMSNorm, Interleaved RoPE, FP32/BF16 DSA Lightning Indexer + ``IndexShare``,
  absorbed Sparse MLA, BF16/FP8 Linears, FP32 NoAux-TC Router, BF16/FP8 Routed
  MoE with topology-invariant EP, Shared Experts, and Chunked Selected-Logprob
  LM-Head) without replacing any ``nn.Parameter`` or mutating checkpoint keys.
- **FSDP2 & optimizer hygiene**: preserves ``mlp.gate.weight``,
  ``indexer.weights_proj.weight``, and ``e_score_correction_bias`` in FP32 via
  ``native_fp32_param_groups`` and handles ``@torch.no_grad()`` indexer weights
  (``p.grad is None``) cleanly across FSDP2, ``AdamW``, and weight publication.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial, wraps
import os
import sys
from types import MethodType
from typing import Any

import torch

from invariant_kernel.integrations.transformers.glm5.chunked_output import (
    GLM5_DEFAULT_OUTPUT_CHUNK_SIZE,
    GLM5_VOCAB_SIZE,
    ScoringRequest,
    install_chunked_output,
)
from invariant_kernel.integrations.transformers.glm5.modeling import (
    GLM5_FULL_ROUTED_EXPERTS,
    ensure_meta_glm5_fp32_params,
    glm5_attention_forward,
    glm5_fp32_parameters,
    glm5_right_padded_lengths,
    glm5_text_model,
    install_glm5_hf_forward,
    is_glm5_fp32_state_name,
    preserve_glm5_fp32_params,
)
from invariant_kernel.integrations.transformers.glm5.row_metadata import (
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
    compute_veomni_chunked_ce_loss,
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

build_glm5_veomni_eager_ops_config = build_veomni_eager_ops_config

_GLM5_MASK_KEYS: tuple[str, ...] = ("indexed_attention", "deepseek_sparse_attention")


def is_glm5_config(value: Any) -> bool:
    """Return True when ``value`` (or its ``text_config``) is ``glm_moe_dsa``."""
    if value is None:
        return False
    if getattr(value, "model_type", None) == "glm_moe_dsa":
        return True
    text_cfg = getattr(value, "text_config", None)
    return getattr(text_cfg, "model_type", None) == "glm_moe_dsa"


def patch_veomni_glm_moe_dsa_mask_abi() -> bool:
    """Fix the ``veomni==0.1.12`` / ``transformers==5.19.0`` ``indexed_attention`` mask key skew.

    In ``veomni==0.1.12``, ``GlmMoeDsaModel.forward`` populates
    ``causal_mask_mapping = {"deepseek_sparse_attention": create_causal_mask(...)}``
    and then indexes ``causal_mask_mapping[self.config.layer_types[i]]``.
    ``transformers==5.19.0`` sets ``config.layer_types = ["indexed_attention"] * N``,
    triggering ``KeyError('indexed_attention')``.

    This patch preserves exact upstream arithmetic for ``native_veomni`` while
    populating all ``self.config.layer_types`` keys (and passes dict masks
    through untouched with zero dense-mask overhead for ``invariant_veomni``).
    Returns True if the patch was applied on this call, False if already active
    or VeOmni is unavailable.
    """
    try:
        from veomni.models.transformers.glm_moe_dsa import (
            modeling_glm_moe_dsa as veomni_glm_mod,
        )
    except Exception:
        return False

    model_cls = veomni_glm_mod.GlmMoeDsaModel
    current = model_cls.forward
    if getattr(current, "_glm5_mask_abi_patched", False):
        return False

    @wraps(current)
    def _patched_glm_moe_dsa_model_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        layer_types = tuple(getattr(self.config, "layer_types", None) or ())
        required_keys = set(layer_types) | set(_GLM5_MASK_KEYS)

        if isinstance(attention_mask, dict):
            if required_keys.issubset(attention_mask.keys()):
                return current(
                    self,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    **kwargs,
                )
            default_val = None
            for candidate_key in ("indexed_attention", "deepseek_sparse_attention"):
                if candidate_key in attention_mask:
                    default_val = attention_mask[candidate_key]
                    break
            else:
                if attention_mask:
                    default_val = next(iter(attention_mask.values()))
            expanded = dict(attention_mask)
            for key in required_keys:
                expanded.setdefault(key, default_val)
            return current(
                self,
                input_ids=input_ids,
                attention_mask=expanded,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        if (input_ids is None) ^ (inputs_embeds is not None):
            return current(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        resolved_use_cache = self.config.use_cache if use_cache is None else use_cache
        if resolved_use_cache and past_key_values is None:
            past_key_values = veomni_glm_mod.DynamicCache(config=self.config)
        if position_ids is None:
            past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = (
                torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen
            ).unsqueeze(0)

        mask_kwargs = {
            "config": self.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "position_ids": position_ids,
        }
        causal_mask = veomni_glm_mod.create_causal_mask(**mask_kwargs)
        causal_mask_mapping = {key: causal_mask for key in required_keys}
        return current(
            self,
            input_ids=None,
            attention_mask=causal_mask_mapping,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=resolved_use_cache,
            **kwargs,
        )

    _patched_glm_moe_dsa_model_forward._glm5_mask_abi_patched = True
    _patched_glm_moe_dsa_model_forward._original_forward = current
    model_cls.forward = _patched_glm_moe_dsa_model_forward
    return True


def _ensure_veomni_glm5_keep_in_fp32() -> None:
    """Register FP32 router & indexer ``weights_proj`` on VeOmni's ``GlmMoeDsaPreTrainedModel``."""
    try:
        from veomni.models.transformers.glm_moe_dsa.modeling_glm_moe_dsa import (
            GlmMoeDsaPreTrainedModel,
        )
    except Exception:
        return
    keep_strict = list(getattr(GlmMoeDsaPreTrainedModel, "_keep_in_fp32_modules_strict", None) or ())
    for name in ("e_score_correction_bias", "indexer.weights_proj", "mlp.gate"):
        if name not in keep_strict:
            keep_strict.append(name)
    GlmMoeDsaPreTrainedModel._keep_in_fp32_modules_strict = keep_strict


def _veomni_glm5_attention_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    past_key_values: Any | None = None,
    position_ids: torch.Tensor | None = None,
    prev_topk_indices: torch.Tensor | None = None,
    **kwargs: Any,
):
    bind_veomni_rows_kwarg(
        kwargs,
        rows_kwarg="_glm5_rows",
        current_rows_fn=current_rows,
        model_label="GLM-5.3",
    )
    return glm5_attention_forward(
        self,
        hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        position_ids=position_ids,
        prev_topk_indices=prev_topk_indices,
        **kwargs,
    )


def _glm5_safe_logprobs_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    inplace_backward: bool = True,
) -> torch.Tensor:
    """Compute exact selected log-probs cleanly even when VeRL hooks are not installed."""
    from invariant_kernel.integrations.transformers.glm5 import (
        invariant_logprob as glm5_lp_mod,
    )

    if glm5_lp_mod._ORIGINAL_LOGPROBS is not None or (
        logits.is_cuda
        and logits.shape[-1] == GLM5_VOCAB_SIZE
        and logits.dtype in (torch.bfloat16, torch.float32)
    ):
        return glm5_lp_mod._glm5_logprobs_from_logits(
            logits, labels, inplace_backward=inplace_backward
        )
    return (
        torch.nn.functional.log_softmax(logits.float(), dim=-1)
        .gather(-1, labels.to(device=logits.device, dtype=torch.long).unsqueeze(-1))
        .squeeze(-1)
    )


def _is_glm5_sm100_fused_head_eligible(
    flat_hidden: torch.Tensor,
    weight: Any,
    bias: torch.Tensor | None,
    request: ScoringRequest,
    *,
    require_same_device: bool,
) -> bool:
    """Return True when ``(flat_hidden, weight)`` qualifies for SM100 fused selected LM-head."""
    from invariant_kernel.integrations.transformers.glm5 import (
        chunked_output as glm5_chunked_mod,
    )
    from invariant_kernel.kernels.common.arch import is_sm100

    return bool(
        bias is None
        and not request.calculate_entropy
        and not request.calculate_sum_pi_squared
        and flat_hidden.is_cuda
        and flat_hidden.dtype is torch.bfloat16
        and int(flat_hidden.shape[-1]) == glm5_chunked_mod.GLM5_HEAD_HIDDEN_SIZE
        and isinstance(weight, torch.Tensor)
        and weight.shape == (GLM5_VOCAB_SIZE, glm5_chunked_mod.GLM5_HEAD_HIDDEN_SIZE)
        and weight.dtype in (torch.bfloat16, torch.float32)
        and (not require_same_device or weight.device == flat_hidden.device)
        and is_sm100(flat_hidden.device)
    )


def _glm5_score_with_unsharded_weight_fallback(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    request: ScoringRequest,
) -> dict[str, torch.Tensor]:
    """Score GLM-5.3 rows with unsharded ``weight`` (SM100 ``score_hidden_rows`` when eligible, else checkpointed)."""
    from invariant_kernel.integrations.transformers._chunked_output_base import (
        score_chunked_lm_head_rows,
    )
    from invariant_kernel.integrations.transformers.glm5 import (
        chunked_output as glm5_chunked_mod,
        invariant_logprob as glm5_lp_mod,
    )

    if bias is None and (
        _is_glm5_sm100_fused_head_eligible(
            hidden_states,
            weight,
            bias,
            request,
            require_same_device=True,
        )
        or glm5_lp_mod._ORIGINAL_LOGPROBS is not None
    ):
        return glm5_chunked_mod.score_hidden_rows(hidden_states, weight, request)

    glm5_head_linear = glm5_chunked_mod._head_linear
    if bias is None:
        linear_fn = glm5_head_linear
    else:
        def linear_fn(h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return glm5_head_linear(h, w) + bias.to(device=h.device, dtype=h.dtype)

    return score_chunked_lm_head_rows(
        hidden_states,
        weight,
        request,
        linear=linear_fn,
        logprobs_fn=_glm5_safe_logprobs_from_logits,
        entropy_fn=glm5_lp_mod._glm5_entropy_from_logits,
        error_prefix="GLM-5.3",
        require_vocabulary_mask=request.vocabulary_mask is not None,
    )


def _glm5_veomni_head_fallback_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    **kwargs: Any,
) -> Any:
    """Cloudpickle-safe single-crossing FSDP2 LM-head hook routing to SM100 ``score_hidden_rows`` or fallback."""
    fallback_req = kwargs.pop("_glm5_veomni_chunked_ce_fallback", None)
    if fallback_req is None:
        return self._glm5_veomni_pre_fallback_head_forward(hidden_states, **kwargs)
    return _glm5_score_with_unsharded_weight_fallback(
        hidden_states,
        self.weight,
        getattr(self, "bias", None),
        fallback_req,
    )


def _score_glm5_flat_hidden_with_lm_head(
    flat_hidden: torch.Tensor,
    lm_head: torch.nn.Module,
    request: ScoringRequest,
) -> dict[str, torch.Tensor]:
    """Score valid GLM-5.3 hidden rows crossing FSDP2 ``lm_head`` once via ``glm5/chunked_output``."""
    from invariant_kernel.integrations.transformers.glm5 import (
        chunked_output as glm5_chunked_mod,
        invariant_logprob as glm5_lp_mod,
    )

    weight = getattr(lm_head, "weight", None)
    bias = getattr(lm_head, "bias", None)
    can_use_sm100_fastpath = _is_glm5_sm100_fused_head_eligible(
        flat_hidden,
        weight,
        bias,
        request,
        require_same_device=False,
    )
    can_use_chunked_output = can_use_sm100_fastpath or (
        bias is None and glm5_lp_mod._ORIGINAL_LOGPROBS is not None
    )

    if can_use_chunked_output and hasattr(lm_head, "_glm5_dense_head_forward"):
        # Cross the FSDP2-wrapped `lm_head` module boundary once so FSDP2 unshards/CPU-H2Ds
        # `self.weight` before `glm5/chunked_output.score_hidden_rows` runs.
        return lm_head(flat_hidden, _glm5_scoring=request)
    if hasattr(lm_head, "_glm5_veomni_pre_fallback_head_forward"):
        return lm_head(flat_hidden, _glm5_veomni_chunked_ce_fallback=request)
    if (
        can_use_chunked_output
        and isinstance(weight, torch.Tensor)
        and weight.device == flat_hidden.device
    ):
        return glm5_chunked_mod.score_hidden_rows(flat_hidden, weight, request)
    assert isinstance(weight, torch.Tensor)
    return _glm5_score_with_unsharded_weight_fallback(flat_hidden, weight, bias, request)


def _glm5_chunked_ce_loss(
    hidden_states: torch.Tensor,
    lm_head: torch.nn.Module,
    *,
    labels: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    ignore_index: int = -100,
    num_items_in_batch: torch.Tensor | int | None = None,
    loss_reduction_group: Any | None = None,
    chunk_size: int = GLM5_DEFAULT_OUTPUT_CHUNK_SIZE,
) -> torch.Tensor:
    """Bounded-memory 0-ULP chunked FP32 CE for GLM-5.3 (zero ``[T, 154880]`` logits materialized)."""

    def _score_valid(
        flat_hidden: torch.Tensor,
        valid_indices: torch.Tensor,
        valid_labels: torch.Tensor,
    ) -> torch.Tensor:
        req = ScoringRequest(
            indices=valid_indices,
            labels=valid_labels,
            temperatures=1.0,
            calculate_entropy=False,
            chunk_size=int(chunk_size),
            vocabulary_mask=None,
            temperature_is_one=True,
        )
        return _score_glm5_flat_hidden_with_lm_head(flat_hidden, lm_head, req)["log_probs"]

    return compute_veomni_chunked_ce_loss(
        hidden_states,
        _score_valid,
        labels=labels,
        shift_labels=shift_labels,
        ignore_index=ignore_index,
        num_items_in_batch=num_items_in_batch,
        loss_reduction_group=loss_reduction_group,
        error_prefix="GLM-5.3",
    )


def _install_glm5_veomni_causal_lm_labels_hook(model: torch.nn.Module) -> None:
    """Route ``labels is not None`` through bounded-memory chunked 0-ULP CE (FSDP2-safe).

    VeOmni's ``GlmMoeDsaForCausalLM.forward`` bypasses ``self.lm_head`` when
    ``labels is not None`` and passes ``weights=self.lm_head.weight`` straight
    into ``ForCausalLMLoss`` (which calls cuBLAS ``F.linear`` under eager CE),
    while materializing full ``[T, 154880]`` logits OOMs at ``65K..131K``.
    Routing through ``integrations/transformers/glm5/chunked_output.py`` crosses
    FSDP2 ``self.lm_head`` once, preserves 0-ULP DeepGEMM + ``sm100_selected``
    arithmetic, and retains zero ``[T, V]`` logit tensors in autograd.
    """
    if getattr(model, "_glm5_veomni_labels_hook_installed", False):
        return
    if not (hasattr(model, "model") and hasattr(model, "lm_head")):
        return

    head = model.lm_head
    if not getattr(head, "_glm5_veomni_head_fallback_installed", False):
        if getattr(head.forward, "__func__", None) is not _glm5_veomni_head_fallback_forward:
            head._glm5_veomni_pre_fallback_head_forward = head.forward
            head.forward = MethodType(_glm5_veomni_head_fallback_forward, head)
        head._glm5_veomni_head_fallback_installed = True

    original = model.forward

    def _causal_lm_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        cache_position=None,
        logits_to_keep=0,
        **kwargs,
    ):
        shift_labels = kwargs.get("shift_labels", None)
        if (labels is None and shift_labels is None) or kwargs.get("return_log_probs", False):
            return original(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                cache_position=cache_position,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )
        backbone_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k not in ("num_items_in_batch", "ignore_index", "shift_labels", "loss_reduction_group")
        }
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **backbone_kwargs,
        )
        hidden_states = outputs.last_hidden_state
        # Match upstream VeOmni GlmMoeDsaForCausalLM.forward: ignore logits_to_keep on the
        # labels/shift_labels loss branch so logits_to_keep=1 with labels never truncates hidden_states.
        loss = _glm5_chunked_ce_loss(
            hidden_states,
            self.lm_head,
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
                past_key_values=outputs.past_key_values,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
            )
        except Exception:
            from transformers.modeling_outputs import CausalLMOutputWithPast

            return CausalLMOutputWithPast(
                loss=loss,
                logits=None,
                past_key_values=outputs.past_key_values,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
            )

    model.forward = MethodType(_causal_lm_forward, model)
    model._glm5_veomni_labels_hook_installed = True


def install_glm5_veomni_forward(
    model: torch.nn.Module,
    *,
    fp8_w8a8: bool = False,
    strict: bool = False,
    fp8_use_ue8m0: bool = True,
    tp_tree_leaves: int = 1,
    ep_tree_leaves: int = 0,
) -> dict[str, int]:
    """Bind the 0-ULP GLM-5.3 SM100 operators onto a VeOmni ``GlmMoeDsaForCausalLM``.

    Never replaces any ``nn.Parameter`` or mutates checkpoint keys. Works on
    both full 78-layer checkpoints (``strict=True``) and Tier-A/tiny models
    (``strict=False``).
    """
    if getattr(model, "mtp", None) is not None:
        raise RuntimeError("GLM-5.3 VeOmni invariant forward does not admit MTP heads")

    patch_veomni_glm_moe_dsa_mask_abi()

    census = install_glm5_hf_forward(
        model,
        strict=strict,
        fp8_w8a8=fp8_w8a8,
        fp8_use_ue8m0=fp8_use_ue8m0,
        ep_state_fn=resolve_veomni_ep_state,
        install_hf_row_metadata=False,
        install_output_hooks=False,
        tp_tree_leaves=tp_tree_leaves,
        ep_tree_leaves=ep_tree_leaves,
    )

    text = glm5_text_model(model)
    for layer in getattr(text, "layers", ()):
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            attn.forward = MethodType(_veomni_glm5_attention_forward, attn)
            attn._glm5_invariant_attention = True

    install_veomni_row_metadata(text, _GLM5_SPEC)
    _install_glm5_veomni_causal_lm_labels_hook(model)
    if hasattr(model, "lm_head"):
        install_chunked_output(model)
    preserve_glm5_fp32_params(model)

    if hasattr(model, "config"):
        model.config.use_cache = False

    if "verl" in sys.modules:
        install_glm5_flops_counter_patch()

    model._glm5_veomni_invariant_installed = True
    model._glm5_native_fsdp_precision = True
    model._glm5_fp8_w8a8 = bool(fp8_w8a8)
    model._glm5_veomni_operator_census = dict(census)
    return census


def _glm5_pre_build(_engine: Any) -> None:
    patch_veomni_glm_moe_dsa_mask_abi()
    _ensure_veomni_glm5_keep_in_fp32()


def _glm5_default_strict_census(hf_config: Any) -> bool:
    return int(getattr(hf_config, "num_hidden_layers", 0) or 0) == 78


_ACTIVE_GLM5_ROLLOUT_TP_LEAVES: int | None = None
_ACTIVE_GLM5_ROLLOUT_EP_LEAVES: int | None = None


def _cfg_get(container: Any, key: str, default: Any = None) -> Any:
    if isinstance(container, dict):
        return container.get(key, default)
    getter = getattr(container, "get", None)
    if callable(getter):
        try:
            return getter(key, default)
        except TypeError:
            val = getter(key)
            return default if val is None else val
    return getattr(container, key, default)


def _is_glm5_worker_config(config: Any) -> bool:
    model_cfg = _cfg_get(config, "model")
    if model_cfg is None:
        return True
    ext_lib = str(_cfg_get(model_cfg, "external_lib", "") or "").strip()
    if ext_lib:
        if "glm5" in ext_lib:
            return True
        if any(other in ext_lib for other in ("qwen3_5", "qwen3_8", "qwen4_35b", "gemma4", "inkling2")):
            return False
    hf_cfg = _cfg_get(model_cfg, "hf_config")
    if hf_cfg is not None:
        return is_glm5_config(hf_cfg)
    model_path = str(_cfg_get(model_cfg, "path", "") or "").strip().lower()
    if model_path:
        if any(tok in model_path for tok in ("glm5", "glm-5", "glm_5", "glm_moe_dsa")):
            return True
        if any(tok in model_path for tok in ("qwen", "gemma", "inkling")):
            return False
    return True


def _inject_glm5_rollout_tree_leaves(config: Any, rollout_tp: int, rollout_ep: int) -> None:
    model_cfg = _cfg_get(config, "model")
    if model_cfg is None:
        return
    try:
        from omegaconf import DictConfig, open_dict
    except ImportError:
        DictConfig = ()  # type: ignore[assignment,misc]
        open_dict = None

    if isinstance(model_cfg, DictConfig) and open_dict is not None:
        with open_dict(model_cfg):
            if model_cfg.get("override_config") is None:
                model_cfg.override_config = {}
            model_cfg.override_config["_glm5_rollout_tp_tree_leaves"] = rollout_tp
            model_cfg.override_config["_glm5_rollout_ep_tree_leaves"] = rollout_ep
        return

    if isinstance(model_cfg, dict):
        override = model_cfg.get("override_config")
        if not isinstance(override, dict):
            override = {}
            model_cfg["override_config"] = override
        override["_glm5_rollout_tp_tree_leaves"] = rollout_tp
        override["_glm5_rollout_ep_tree_leaves"] = rollout_ep
        return

    override = getattr(model_cfg, "override_config", None)
    if not isinstance(override, dict):
        override = dict(override) if override is not None and hasattr(override, "items") else {}
        try:
            setattr(model_cfg, "override_config", override)
        except Exception:  # noqa: BLE001
            return
    override["_glm5_rollout_tp_tree_leaves"] = rollout_tp
    override["_glm5_rollout_ep_tree_leaves"] = rollout_ep


def _patch_verl_glm5_worker_init() -> None:
    """Validate rollout sampling and capture TP/EP reduction leaves under stock ``TaskRunnerV1``."""
    from invariant_kernel.integrations.verl.rollout_sampling import check_rollout_sampling
    from verl.workers.engine_workers import ActorRolloutRefWorker

    current_init = ActorRolloutRefWorker.__init__
    if getattr(current_init, "_glm5_rollout_worker_patched", False):
        return

    @wraps(current_init)
    def _wrapped_init(self, config, *args, **kwargs):
        global _ACTIVE_GLM5_ROLLOUT_TP_LEAVES, _ACTIVE_GLM5_ROLLOUT_EP_LEAVES
        if _is_glm5_worker_config(config):
            rollout_cfg = _cfg_get(config, "rollout")
            if rollout_cfg is not None:
                check_rollout_sampling(rollout_cfg, "GLM-5.3")
                raw_tp = _cfg_get(rollout_cfg, "tensor_model_parallel_size", 1)
                raw_ep = _cfg_get(rollout_cfg, "expert_parallel_size", 1)
                rollout_tp = int(1 if raw_tp is None else raw_tp)
                rollout_ep = int(1 if raw_ep is None else raw_ep)
                if rollout_tp > 1 or rollout_ep > 1:
                    if rollout_ep != rollout_tp:
                        raise RuntimeError(
                            "GLM-5.3 0-ULP RL with rollout tensor_model_parallel_size > 1 or "
                            "expert_parallel_size > 1 requires matching "
                            "rollout.expert_parallel_size == rollout.tensor_model_parallel_size "
                            f"(got tp={rollout_tp}, ep={rollout_ep}) so routed experts replay the "
                            "exact canonical binary-tree reduction."
                        )
                    _ACTIVE_GLM5_ROLLOUT_TP_LEAVES = rollout_tp
                    _ACTIVE_GLM5_ROLLOUT_EP_LEAVES = rollout_ep
                    _inject_glm5_rollout_tree_leaves(config, rollout_tp, rollout_ep)
                else:
                    _ACTIVE_GLM5_ROLLOUT_TP_LEAVES = 1
                    _ACTIVE_GLM5_ROLLOUT_EP_LEAVES = 0
        return current_init(self, config, *args, **kwargs)

    _wrapped_init._glm5_rollout_worker_patched = True
    _wrapped_init._original_init = current_init
    ActorRolloutRefWorker.__init__ = _wrapped_init


def _glm5_install_forward_kwargs(
    engine: Any,
    _module: torch.nn.Module,
    strict_census: bool,
) -> dict[str, Any]:
    fallback_tp = _ACTIVE_GLM5_ROLLOUT_TP_LEAVES if _ACTIVE_GLM5_ROLLOUT_TP_LEAVES is not None else 1
    fallback_ep = _ACTIVE_GLM5_ROLLOUT_EP_LEAVES if _ACTIVE_GLM5_ROLLOUT_EP_LEAVES is not None else 0
    return extract_rollout_tree_forward_kwargs(
        engine,
        strict_census,
        attr_prefix="_glm5",
        default_tp_leaves=fallback_tp,
        default_ep_leaves=fallback_ep,
    )


def _glm5_post_parallelize(module: torch.nn.Module, engine: Any) -> None:
    hf_config = getattr(getattr(engine, "model_config", None), "hf_config", None)
    ep_size, _, _ = resolve_veomni_ep_state()
    num_experts = int(
        getattr(
            hf_config,
            "n_routed_experts",
            getattr(hf_config, "num_local_experts", GLM5_FULL_ROUTED_EXPERTS),
        )
        or GLM5_FULL_ROUTED_EXPERTS
    )
    verify_veomni_ep_local_experts(
        module,
        ep_size=ep_size,
        num_experts=num_experts,
        expert_class_name="GlmMoeDsaExperts",
        model_label="GLM-5.3",
    )


_GLM5_SPEC = VeOmniModelSpec(
    model_label="GLM-5.3",
    attr_prefix="_glm5",
    candidate_name="glm5.3-veomni-invariant",
    log_prefix="GLM5_VEOMNI_INVARIANT_TRAINING_ROUTE",
    selected_logprob_provider="glm5_sm100_selected_logprobs",
    is_target_config=is_glm5_config,
    text_model_fn=glm5_text_model,
    active_rows_var=ACTIVE_ROWS,
    prepare_rows_fn=prepare_rows,
    row_validator=glm5_right_padded_lengths,
    install_forward_fn=install_glm5_veomni_forward,
    wrap_text_only_output_fn=None,
    num_experts=GLM5_FULL_ROUTED_EXPERTS,
    expected_a_log_count=0,
    expected_a_log_scalars=0,
    rows_kwarg="_glm5_rows",
    publication_patch_attr="_glm5_veomni_fp32_publication_patched",
    pop_rows_in_decoder=False,
    reject_shared_prefix_plan=True,
    strip_text_kwargs=(),
    set_packed_seq_lens=False,
    mask_mapping_keys=_GLM5_MASK_KEYS,
    pop_mm_keys=(),
    pass_ple_input_ids=False,
    export_trainable_only=False,
    colocated_ep_3d_refit=True,
    supports_expert_parallel=True,
    extra_parallel_stream_load=True,
    align_rope_inv_freq=False,
    validate_num_experts_from_config=True,
    fp32_params_fn=glm5_fp32_parameters,
    ensure_meta_fp32_fn=ensure_meta_glm5_fp32_params,
    is_fp32_state_name_fn=is_glm5_fp32_state_name,
    fp32_param_label="mlp.gate.weight / indexer.weights_proj.weight",
    fp32_audit_count_key="fsdp_managed_fp32_parameters",
    fp32_audit_scalar_key="fsdp_managed_fp32_scalars",
    fp32_census_count_key="",
    pre_build_fn=_glm5_pre_build,
    default_strict_census_fn=_glm5_default_strict_census,
    install_forward_kwargs_fn=_glm5_install_forward_kwargs,
    extra_audit_fn=lambda _eng, _mod: {"fp8_w8a8": False},
    post_parallelize_fn=_glm5_post_parallelize,
)

def _glm5_fp8_post_parallelize(module: torch.nn.Module, engine: Any) -> None:
    _glm5_post_parallelize(module, engine)
    run_veomni_fp8_post_parallelize(
        module,
        engine,
        attr_prefix="_glm5",
        keep_dense_unsharded_after_forward=False,
    )


def _glm5_fp8_post_optimizer(optimizer: Any, module: torch.nn.Module, _engine: Any) -> None:
    run_veomni_fp8_post_optimizer(optimizer, module, attr_prefix="_glm5")


def _glm5_fp8_extra_audit(_eng: Any, mod: torch.nn.Module) -> dict[str, Any]:
    return build_veomni_fp8_extra_audit(
        mod,
        attr_prefix="_glm5",
        include_fp8_backward=False,
    )


_GLM5_FP8_SPEC = replace(
    _GLM5_SPEC,
    candidate_name="glm5.3-veomni-invariant-fp8",
    log_prefix="GLM5_VEOMNI_INVARIANT_FP8_TRAINING_ROUTE",
    install_forward_fn=partial(install_glm5_veomni_forward, fp8_w8a8=True),
    extra_audit_fn=_glm5_fp8_extra_audit,
    post_parallelize_fn=_glm5_fp8_post_parallelize,
    post_optimizer_fn=_glm5_fp8_post_optimizer,
)


def _spec_for_mode(*, fp8_w8a8: bool = False) -> VeOmniModelSpec:
    return _GLM5_FP8_SPEC if fp8_w8a8 else _GLM5_SPEC


def _validate_glm5_veomni_engine_config(engine: Any) -> None:
    hf_config = getattr(getattr(engine, "model_config", None), "hf_config", None)
    num_experts = int(
        getattr(hf_config, "n_routed_experts", getattr(hf_config, "num_local_experts", GLM5_FULL_ROUTED_EXPERTS))
        or GLM5_FULL_ROUTED_EXPERTS
    )
    validate_veomni_engine_config(engine, replace(_GLM5_SPEC, num_experts=num_experts))


# ---------------------------------------------------------------------------
# VeRL Text-Only Output Policy & Chunked LM-Head Hook
# ---------------------------------------------------------------------------


def _resolve_glm5_output_policy(engine: Any) -> dict[str, Any]:
    """Resolve tokenizer output vocabulary policy for text-only GLM-5.3."""
    return resolve_engine_output_policy(
        engine,
        policy_attr="_glm5_output_policy",
        owners_attr="_glm5_output_policy_owners",
        masks_attr="_glm5_vocabulary_masks",
        error_prefix="GLM-5.3",
        text_only=True,
        default_vocab_width=GLM5_VOCAB_SIZE,
    )


def _load_glm5_scoring_deps():
    return ScoringRequest, prepare_rows, glm5_right_padded_lengths


def _patch_verl_glm5_output_policy(
    *,
    enabled: bool = True,
    chunk_size: int = GLM5_DEFAULT_OUTPUT_CHUNK_SIZE,
) -> None:
    """Install GLM-5.3 text-only chunked scoring and tail-vocab masking in VeRL."""
    install_chunked_output_policy(
        model_prefix="GLM-5.3",
        attr_prefix="_glm5",
        patch_marker_attr="_glm5_output_policy_patched",
        is_target_config=is_glm5_config,
        score_result_key="glm5_scores",
        scoring_kwarg="_glm5_scoring",
        load_scoring_deps=_load_glm5_scoring_deps,
        vocab_width=GLM5_VOCAB_SIZE,
        enabled=enabled,
        chunk_size=chunk_size,
        prepare_error_prefix="GLM-5.3 output policy",
        record_original_attrs=True,
        text_only=True,
    )


# ---------------------------------------------------------------------------
# VeOmniEngine Build, FSDP2 FP32 Groups, & Colocated 3D EP Weight Refit
# ---------------------------------------------------------------------------


def _patch_verl_glm5_veomni_engine(*, fp8_w8a8: bool = False) -> None:
    """Install GLM-5.3-scoped ``VeOmniEngine`` build, FSDP2 FP32 groups, and 3D EP refit hooks."""
    patch_verl_model_veomni_engine(
        _spec_for_mode(fp8_w8a8=fp8_w8a8),
        fp8_w8a8=fp8_w8a8,
    )


# ---------------------------------------------------------------------------
# VeRL vLLM Rollout Runtime Contract for GLM-5.3
# ---------------------------------------------------------------------------


def _glm5_compilation_config(
    requested: dict[str, Any] | None,
    *,
    cudagraph_mode: str = "FULL_AND_PIECEWISE",
) -> dict[str, Any]:
    """Build GLM-5.3 ``VLLM_COMPILE (mode=3)`` + ``FULL_AND_PIECEWISE`` config."""
    from invariant_kernel.integrations.vllm.compilation import (
        glm5_invariant_compilation_config,
    )

    return glm5_invariant_compilation_config(requested, cudagraph_mode=cudagraph_mode)


def _patch_verl_vllm_glm5_invariant_runtime(*, fp8_w8a8: bool = False) -> None:
    """Enforce GLM-5.3 invariant vLLM rollout settings inside VeRL's ``vLLMHttpServer``."""
    patch_verl_vllm_invariant_runtime(
        model_label="GLM-5.3",
        attr_prefix="_glm5",
        is_target_config=is_glm5_config,
        compilation_config_fn=_glm5_compilation_config,
        fp8_w8a8=fp8_w8a8,
        fp8_config_prefix="glm5",
    )


# ---------------------------------------------------------------------------
# VeRL FlopsCounter Registration for GLM-5.3 (glm_moe_dsa)
# ---------------------------------------------------------------------------


def _glm5_active_linear_params(config: Any) -> tuple[int, int, int]:
    """Return ``(trainable_N, indexer_N, num_full_indexer)`` for a ``glm_moe_dsa`` config.

    Matches VeRL's ``_estimate_deepseek_v3_flops`` linear parameter conventions
    (MLA projections, dense + active routed/shared MoE MLPs, router gate, and
    ``2 * vocab_size * hidden_size`` embedding + LM head) while separating the
    ``@torch.no_grad()`` DSA Lightning Indexer projections (``wq_b``, ``wk``,
    ``weights_proj``) across ``"full"`` indexer layers so training FLOPs apply
    ``6x`` (fwd + bwd) to trainable parameters and ``2x`` (fwd-only) to indexer
    parameters.
    """
    cfg = config.text_config if getattr(config, "text_config", None) is not None else config

    hidden_size = int(cfg.hidden_size)
    vocab_size = int(cfg.vocab_size)
    num_hidden_layers = int(cfg.num_hidden_layers)
    num_attention_heads = int(cfg.num_attention_heads)
    intermediate_size = int(getattr(cfg, "intermediate_size", 0) or 0)
    moe_intermediate_size = int(getattr(cfg, "moe_intermediate_size", 0) or 0)

    n_routed_experts = getattr(cfg, "n_routed_experts", None)
    if n_routed_experts is None:
        n_routed_experts = getattr(cfg, "num_local_experts", 0)
    n_routed_experts = int(n_routed_experts or 0)
    n_shared_experts = int(getattr(cfg, "n_shared_experts", 0) or 0)
    num_experts_per_tok = int(getattr(cfg, "num_experts_per_tok", 0) or 0)

    mlp_layer_types = getattr(cfg, "mlp_layer_types", None)
    if mlp_layer_types:
        num_dense = sum(1 for layer_type in mlp_layer_types if layer_type == "dense")
    else:
        num_dense = int(getattr(cfg, "first_k_dense_replace", 0) or 0)
    num_dense = min(max(num_dense, 0), num_hidden_layers)
    num_moe = num_hidden_layers - num_dense

    # Dense MLP & MoE MLP per layer (SwiGLU: gate_proj, up_proj, down_proj)
    dense_mlp_N = 3 * hidden_size * intermediate_size
    moe_gate_N = hidden_size * n_routed_experts
    moe_expert_mlp_N = (
        3 * hidden_size * moe_intermediate_size * (num_experts_per_tok + n_shared_experts)
    )
    moe_mlp_N = moe_gate_N + moe_expert_mlp_N

    # MLA linear projections per layer (matching verl._estimate_deepseek_v3_flops)
    q_lora_rank = getattr(cfg, "q_lora_rank", None)
    kv_lora_rank = int(cfg.kv_lora_rank)
    qk_nope_head_dim = int(cfg.qk_nope_head_dim)
    qk_rope_head_dim = int(cfg.qk_rope_head_dim)
    v_head_dim = int(cfg.v_head_dim)
    q_head_dim = qk_nope_head_dim + qk_rope_head_dim

    attn_linear_N = 0
    if q_lora_rank is None:
        attn_linear_N += hidden_size * num_attention_heads * q_head_dim
    else:
        q_lora = int(q_lora_rank)
        attn_linear_N += hidden_size * q_lora
        attn_linear_N += q_lora * num_attention_heads * q_head_dim

    attn_linear_N += hidden_size * (kv_lora_rank + qk_rope_head_dim)
    attn_linear_N += num_attention_heads * (qk_nope_head_dim + v_head_dim) * kv_lora_rank
    attn_linear_N += num_attention_heads * v_head_dim * hidden_size

    emd_and_lm_head_N = 2 * vocab_size * hidden_size

    trainable_N = (
        (dense_mlp_N + attn_linear_N) * num_dense
        + (moe_mlp_N + attn_linear_N) * num_moe
        + emd_and_lm_head_N
    )

    # DSA Lightning Indexer projections (runs under @torch.no_grad(): fwd-only).
    indexer_types = getattr(cfg, "indexer_types", None)
    if indexer_types is not None:
        num_full_indexer = sum(1 for idx_type in indexer_types if idx_type == "full")
    else:
        num_full_indexer = num_hidden_layers
    index_n_heads = int(getattr(cfg, "index_n_heads", 0) or 0)
    index_head_dim = int(getattr(cfg, "index_head_dim", 0) or 0)

    if num_full_indexer > 0 and index_n_heads > 0 and index_head_dim > 0:
        indexer_q_in = int(q_lora_rank) if q_lora_rank is not None else hidden_size
        indexer_linear_per_layer = (
            indexer_q_in * index_n_heads * index_head_dim  # wq_b
            + hidden_size * index_head_dim  # wk
            + hidden_size * index_n_heads  # weights_proj
        )
        indexer_N = indexer_linear_per_layer * num_full_indexer
    else:
        indexer_N = 0

    return trainable_N, indexer_N, num_full_indexer


def _estimate_glm5_flops(
    config: Any,
    tokens_sum: int,
    batch_seqlens: list[int] | tuple[int, ...],
    delta_time: float,
) -> float:
    """Estimate GLM-5.3 (``glm_moe_dsa``) training throughput in TFLOPs/s for VeRL ``FlopsCounter``.

    Computes exact model FLOPs matching VeRL's ``_estimate_deepseek_v3_flops``
    conventions plus GLM-5.3's Sparse MLA top-k cap and ``@torch.no_grad()``
    DSA Lightning Indexer (``IndexShare``):

    - Trainable linear FLOPs (fwd + bwd): ``6 * trainable_N * tokens_sum``.
    - Forward-only DSA indexer linear FLOPs: ``2 * indexer_N * tokens_sum``.
    - Sparse MLA core attention FLOPs (fwd + bwd across all ``L`` layers):
      ``6 * sum(sparse_pairs(S)) * num_attention_heads * (q_head_dim + v_head_dim) * L``,
      where ``sparse_pairs(S) = S^2 / 2`` if ``index_topk is None or S <= index_topk``
      else ``index_topk * (S - index_topk / 2)``.
    - Forward-only DSA indexer causal score FLOPs across ``num_full_indexer`` layers:
      ``2 * sum(S^2 / 2) * index_n_heads * index_head_dim * num_full_indexer``.

    Returns achieved TFLOPs/s (``total_flops / delta_time / 1e12``).
    """
    cfg = config.text_config if getattr(config, "text_config", None) is not None else config

    trainable_N, indexer_N, num_full_indexer = _glm5_active_linear_params(cfg)
    linear_flops = (6 * trainable_N + 2 * indexer_N) * tokens_sum

    num_hidden_layers = int(cfg.num_hidden_layers)
    num_attention_heads = int(cfg.num_attention_heads)
    q_head_dim = int(cfg.qk_nope_head_dim) + int(cfg.qk_rope_head_dim)
    v_head_dim = int(cfg.v_head_dim)

    raw_index_topk = getattr(cfg, "index_topk", None)
    index_topk = int(raw_index_topk) if raw_index_topk is not None else None
    index_n_heads = int(getattr(cfg, "index_n_heads", 0) or 0)
    index_head_dim = int(getattr(cfg, "index_head_dim", 0) or 0)

    sparse_pairs_sum = 0.0
    causal_pairs_sum = 0.0
    for seqlen in batch_seqlens:
        seq = int(seqlen)
        s = float(seq)
        causal_pairs_sum += s * s / 2.0
        if index_topk is None or index_topk <= 0 or seq <= index_topk:
            sparse_pairs_sum += s * s / 2.0
        else:
            k = float(index_topk)
            sparse_pairs_sum += k * (s - k / 2.0)

    # Core Sparse MLA attention FLOPs (fwd + bwd = 3 * 2 = 6 FLOPs per causal attended pair per head)
    attn_core_flops = (
        6.0
        * sparse_pairs_sum
        * num_attention_heads
        * (q_head_dim + v_head_dim)
        * num_hidden_layers
    )
    # Forward-only (@torch.no_grad()) DSA Indexer causal score dot-products (2 FLOPs per MAC)
    indexer_score_flops = (
        2.0
        * causal_pairs_sum
        * index_n_heads
        * index_head_dim
        * num_full_indexer
    )

    flops_all_token = linear_flops + attn_core_flops + indexer_score_flops
    flops_achieved = flops_all_token * (1.0 / delta_time) / 1e12
    return float(flops_achieved)


def install_glm5_flops_counter_patch() -> bool:
    """Register GLM-5.3 (``glm_moe_dsa``) in VeRL's ``FlopsCounter.ESTIMATE_FUNC``.

    Idempotent and fail-open when ``verl`` is unavailable. Never mutates VeRL's
    ``_DEVICE_FLOPS`` table (preserving standard ``B200 = 2.25e15`` BF16-equivalent
    MFU conventions).

    Returns True if ``ESTIMATE_FUNC["glm_moe_dsa"]`` was registered on this call,
    False if already active or ``verl`` is unavailable.
    """
    try:
        from verl.utils import flops_counter as verl_flops_counter
    except Exception:
        return False

    if verl_flops_counter.ESTIMATE_FUNC.get("glm_moe_dsa") is _estimate_glm5_flops:
        return False
    verl_flops_counter.ESTIMATE_FUNC["glm_moe_dsa"] = _estimate_glm5_flops
    return True


def apply_glm5_veomni_verl_patches(*, fp8_w8a8: bool = False) -> None:
    """Apply the complete GLM-5.3 invariant contract on VeRL's ``model_engine: veomni``."""
    from invariant_kernel.integrations.transformers.glm5.invariant_logprob import (
        install_glm5_invariant_logprobs,
    )
    from invariant_kernel.integrations.verl.vllm_compat import (
        install_verl_vllm_fused_moe_compatibility,
    )

    install_veomni_verl_compat()
    patch_veomni_glm_moe_dsa_mask_abi()
    install_veomni_fast_ep_stream_load()
    install_glm5_flops_counter_patch()
    _ensure_veomni_glm5_keep_in_fp32()
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    os.environ["VLLM_PLUGINS"] = "invariant_kernel"
    install_verl_vllm_fused_moe_compatibility()
    patch_verl_padding_without_flash_attn()
    install_glm5_invariant_logprobs(strict=True)
    _patch_verl_glm5_output_policy()
    _patch_verl_glm5_veomni_engine(fp8_w8a8=fp8_w8a8)
    _patch_verl_glm5_worker_init()
    patch_verl_vllm_reserved_ports()
    _patch_verl_vllm_glm5_invariant_runtime(fp8_w8a8=fp8_w8a8)


# Ensure any VeRL driver/worker importing this module registers glm_moe_dsa
# immediately without triggering a heavy verl/ray import in standalone CPU paths.
if "verl" in sys.modules:
    install_glm5_flops_counter_patch()


__all__ = [
    "apply_glm5_veomni_verl_patches",
    "build_glm5_veomni_eager_ops_config",
    "install_glm5_flops_counter_patch",
    "install_glm5_veomni_forward",
    "install_veomni_fast_ep_stream_load",
    "is_glm5_config",
    "patch_veomni_glm_moe_dsa_mask_abi",
    "preserve_glm5_fp32_params",
]
