# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Drop-in Hugging Face Transformers loaders, in-place patchers, and 0-ULP log-prob scoring.

Provides two Liger-style entrypoints plus a model-agnostic 0-ULP token
log-probability scorer across all seven qualified model families (``qwen35``,
``gemma4``, ``qwen38``, ``qwen4_35b``, ``glm5``, ``inkling2``, and
``deepseek_v41``):

1. **1-Line Drop-In Loaders** (:class:`AutoInvariantModelForCausalLM` and
   :class:`AutoInvariantModelForConditionalGeneration`): call
   :func:`prepare_invariant_hf_load` *before* ``from_pretrained`` so FP32
   ``A_log``, routers, ShortConv/AttnRes/mHC params, indexer projections, and
   rotary buffers are never rounded to BF16 during checkpoint loading, then
   install the complete qualified 0-ULP forward + SM100 backward + chunked
   LM-head hooks.
2. **In-Place Module Patchers** (:func:`apply_invariant_kernel` and per-model
   ``apply_invariant_kernel_to_{qwen35,gemma4,qwen38,qwen4_35b,glm5,inkling2,deepseek_v41}``):
   patch an existing ``transformers`` or ``veomni`` model instance without
   mutating any ``nn.Parameter`` names or shapes.
3. **Model-Agnostic 0-ULP Token Log-Prob Scorer**
   (:func:`compute_token_logprobs`): routes through the installed bounded-memory
   chunked LM-head hooks (matching vLLM's fixed-split ``selected_logprobs`` and
   FP32 temperature division bit-for-bit, with full ``.backward()`` support).
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import re
from typing import Any

from invariant_kernel.vllm import (
    VALID_MODEL_PROFILES,
    resolve_default_tp_size,
    resolve_model_profile,
)

_PROFILE_FULL_LAYERS: dict[str, int] = {
    "qwen35": 40,
    "gemma4": 30,
    "qwen38": 48,
    "qwen4_35b": 40,
    "glm5": 78,
    "inkling2": 48,
    "deepseek_v41": 40,
}

_SCORING_DISPATCH: dict[str, tuple[str, str, bool]] = {
    "qwen35": ("_qwen35_scoring", "qwen35_scores", True),
    "gemma4": ("_gemma4_scoring", "gemma4_scores", False),
    "qwen38": ("_qwen38_scoring", "qwen38_scores", True),
    "qwen4_35b": ("_qwen38_scoring", "qwen38_scores", True),
    "glm5": ("_glm5_scoring", "glm5_scores", True),
    "inkling2": ("_inkling2_scoring", "inkling2_scores", True),
    "deepseek_v41": ("_deepseek_v41_scoring", "deepseek_v41_scores", True),
}


def _resolve_text_backbone(model: Any) -> Any:
    inner = getattr(model, "model", model)
    return getattr(inner, "language_model", inner)


def _count_text_layers(model_or_cfg: Any) -> int | None:
    cfg = getattr(model_or_cfg, "config", None)
    if cfg is not None:
        text_cfg = getattr(cfg, "text_config", cfg)
        raw = getattr(text_cfg, "num_hidden_layers", None)
        if isinstance(raw, int) and not isinstance(raw, bool):
            return int(raw)
    if hasattr(model_or_cfg, "modules"):
        text = _resolve_text_backbone(model_or_cfg)
        layers = getattr(text, "layers", None)
        if layers is not None:
            return len(layers)
    text_cfg = getattr(model_or_cfg, "text_config", model_or_cfg)
    raw = getattr(text_cfg, "num_hidden_layers", None)
    if isinstance(raw, int) and not isinstance(raw, bool):
        return int(raw)
    return None


def _resolve_effective_strict(
    model_or_cfg: Any,
    *,
    profile: str,
    strict: bool | None,
) -> bool:
    if strict is not None:
        if not isinstance(strict, bool):
            raise TypeError(f"strict must be a bool or None, got {type(strict).__name__}")
        return strict
    num_layers = _count_text_layers(model_or_cfg)
    full_layers = _PROFILE_FULL_LAYERS[profile]
    return num_layers == full_layers


def _verl_is_available() -> bool:
    try:
        return importlib.util.find_spec("verl") is not None
    except (ImportError, ValueError):
        return False


def _assert_before_fsdp(model: Any, label: str) -> None:
    from invariant_kernel.integrations.transformers.gemma4._installation import (
        modules_before_fsdp,
    )

    modules_before_fsdp(model, f"{label} invariant kernel installation")


def _validate_fp8_flag(profile: str, fp8_w8a8: bool) -> None:
    if not isinstance(fp8_w8a8, bool):
        raise TypeError(f"fp8_w8a8 must be a bool, got {type(fp8_w8a8).__name__}")
    if fp8_w8a8 and profile == "gemma4":
        raise ValueError(
            "Gemma 4 invariant candidate is qualified for BF16 only (fp8_w8a8=False)."
        )


def _register_keep_in_fp32_strict(cls: Any, names: tuple[str, ...]) -> None:
    existing = list(getattr(cls, "_keep_in_fp32_modules_strict", None) or ())
    for name in names:
        if name not in existing:
            existing.append(name)
    cls._keep_in_fp32_modules_strict = existing


def prepare_invariant_hf_load(
    model_or_type: str | os.PathLike[str] | Any,
    *,
    profile: str = "auto",
    on_unsupported: str | None = None,
) -> str:
    """Install pre-``from_pretrained`` FP32 preservation and architecture bridges.

    Must be called *before* ``from_pretrained(..., dtype=torch.bfloat16)`` when
    loading checkpoints manually so Transformers keeps GDN ``A_log`` (Qwen3.5,
    Qwen3.8, Qwen4-35B) or FP32 routers/indexer projections (GLM-5.3) in exact
    checkpoint FP32 instead of irreversibly rounding them to BF16 during load.

    Returns:
        Canonical resolved model profile string in :data:`VALID_MODEL_PROFILES`.
    """
    resolved = resolve_model_profile(model_or_type, profile=profile)
    from invariant_kernel.support import enforce_model_support

    support_report = enforce_model_support(
        model_or_type, profile=resolved, on_unsupported=on_unsupported
    )
    if support_report is not None and not support_report.supported:
        return resolved
    if resolved == "qwen35":
        from invariant_kernel.integrations.transformers.qwen3_5.modeling import (
            prepare_qwen35_hf_load,
            prepare_qwen35_hf_multimodal_load,
        )

        prepare_qwen35_hf_load()
        prepare_qwen35_hf_multimodal_load()
    elif resolved in ("qwen38", "qwen4_35b"):
        if resolved == "qwen4_35b":
            from invariant_kernel.integrations.transformers.qwen3_8.qwen4_moe_bridge import (
                install_hf_qwen4_moe_bridge,
            )

            install_hf_qwen4_moe_bridge()
        from transformers.models.qwen4_exp.modeling_qwen4_exp import (
            Qwen4ExpForCausalLM,
            Qwen4ExpForConditionalGeneration,
            Qwen4ExpModel,
            Qwen4ExpPreTrainedModel,
        )

        for cls in (
            Qwen4ExpPreTrainedModel,
            Qwen4ExpModel,
            Qwen4ExpForCausalLM,
            Qwen4ExpForConditionalGeneration,
        ):
            _register_keep_in_fp32_strict(cls, ("A_log",))
    elif resolved == "glm5":
        from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import (
            GlmMoeDsaForCausalLM,
            GlmMoeDsaModel,
            GlmMoeDsaPreTrainedModel,
        )

        for cls in (GlmMoeDsaPreTrainedModel, GlmMoeDsaModel, GlmMoeDsaForCausalLM):
            _register_keep_in_fp32_strict(
                cls,
                ("e_score_correction_bias", "indexer.weights_proj", "mlp.gate"),
            )
    elif resolved == "inkling2":
        from transformers.models.inkling2.modeling_inkling2 import (
            Inkling2ForCausalLM,
            Inkling2ForConditionalGeneration,
            Inkling2Model,
            Inkling2PreTrainedModel,
            Inkling2TextModel,
        )

        for cls in (
            Inkling2PreTrainedModel,
            Inkling2Model,
            Inkling2TextModel,
            Inkling2ForCausalLM,
            Inkling2ForConditionalGeneration,
        ):
            _register_keep_in_fp32_strict(
                cls,
                (
                    "e_score_correction_bias",
                    "mlp.gate.weight",
                    "post_attention_convolution",
                    "post_mlp_convolution",
                    "sconv.conv1d",
                    "attention_input",
                    "mlp_input",
                    "final_input",
                ),
            )
    elif resolved == "deepseek_v41":
        from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
            DeepseekV41ForCausalLM,
            DeepseekV41Model,
        )

        for cls in (DeepseekV41Model, DeepseekV41ForCausalLM):
            _register_keep_in_fp32_strict(
                cls,
                ("attn_sink", "hc_", "gate.weight", "gate.bias", "gate.bias_vl"),
            )
    elif resolved == "gemma4":
        from invariant_kernel.integrations.transformers.gemma4.attention import (
            prepare_gemma4_attention_backend,
        )

        prepare_gemma4_attention_backend("triton_gqa")
    return resolved


def _ensure_meta_a_log_fp32_hf(model: Any) -> None:
    import torch

    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(".A_log") and param.is_meta and param.dtype is not torch.float32:
                param.data = param.data.to(dtype=torch.float32)


def _preserve_qwen_a_log_and_rope_fp32(model: Any) -> Any:
    from invariant_kernel.integrations.transformers._fp32_preserve import (
        preserve_fp32_state_across_module_to,
    )

    return preserve_fp32_state_across_module_to(
        model,
        is_param=lambda name: name.endswith(".A_log"),
        is_buffer=lambda name: name.rsplit(".", 1)[-1] in {"inv_freq", "original_inv_freq"},
        guard_attr="_invariant_preserve_qwen_fp32_across_to",
    )


def _check_direct_hf_support(
    model: Any,
    profile: str,
    on_unsupported: str | None,
) -> dict[str, Any] | None:
    from invariant_kernel.support import enforce_model_support

    report = enforce_model_support(model, profile=profile, on_unsupported=on_unsupported)
    if report is not None and not report.supported:
        return {
            "applied": False,
            "fallback": True,
            "profile": profile,
            "current_sm": report.current_sm,
            "supported_sms": report.supported_sms,
            "missing_ops": report.missing_ops,
            "reason": report.reason,
        }
    return None


def apply_invariant_kernel_to_qwen35(
    model: Any,
    *,
    fp8_w8a8: bool = False,
    strict: bool | None = True,
    tp_size: int | None = None,
    install_vision: bool = True,
    on_unsupported: str | None = None,
) -> dict[str, Any]:
    """Install the complete 0-ULP Qwen3.5 invariant operator bundle onto an HF model."""
    fallback = _check_direct_hf_support(model, "qwen35", on_unsupported)
    if fallback is not None:
        return fallback
    _validate_fp8_flag("qwen35", fp8_w8a8)
    if tp_size not in (None, 1):
        raise ValueError(f"Qwen3.5 invariant HF forward requires tp_size=1, got {tp_size!r}")
    _assert_before_fsdp(model, "Qwen3.5")
    effective_strict = _resolve_effective_strict(model, profile="qwen35", strict=strict)
    _ensure_meta_a_log_fp32_hf(model)

    from invariant_kernel.integrations.transformers.qwen3_5.invariant_vision import (
        install_qwen35_vllm_vision_frontend,
    )
    from invariant_kernel.integrations.transformers.qwen3_5.modeling import (
        install_qwen35_hf_forward,
        preserve_qwen35_a_log_across_module_to,
    )

    text = _resolve_text_backbone(model)
    for layer in getattr(text, "layers", ()):
        if not hasattr(layer, "layer_type") and hasattr(layer, "block_type"):
            layer.layer_type = layer.block_type

    census: dict[str, Any] = dict(
        install_qwen35_hf_forward(
            model,
            strict=effective_strict,
            fp8_w8a8=fp8_w8a8,
        )
    )
    if install_vision:
        visual = getattr(getattr(model, "model", None), "visual", None)
        if visual is not None and not any(p.is_meta for p in visual.parameters()):
            census["vision"] = install_qwen35_vllm_vision_frontend(
                model,
                strict=effective_strict,
            )
    preserve_qwen35_a_log_across_module_to(model)
    if hasattr(model, "config"):
        model.config.use_cache = False
        if hasattr(model.config, "text_config"):
            model.config.text_config.use_cache = False
    model._invariant_kernel_profile = "qwen35"
    model._invariant_kernel_backend = "transformers"
    return census


def _build_gemma4_validation_text_config(orig_text_cfg: Any) -> Any:
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    cfg_dict = orig_text_cfg.to_dict() if hasattr(orig_text_cfg, "to_dict") else {}
    cfg_dict["num_hidden_layers"] = 30
    cfg_dict["layer_types"] = [
        "full_attention" if (idx + 1) % 6 == 0 else "sliding_attention"
        for idx in range(30)
    ]
    return Gemma4TextConfig.from_dict(cfg_dict)


def apply_invariant_kernel_to_gemma4(
    model: Any,
    *,
    fp8_w8a8: bool = False,
    strict: bool | None = True,
    tp_size: int | None = None,
    install_vision: bool = True,
    on_unsupported: str | None = None,
) -> dict[str, Any]:
    """Install the complete 0-ULP Gemma 4 invariant operator bundle onto an HF model."""
    fallback = _check_direct_hf_support(model, "gemma4", on_unsupported)
    if fallback is not None:
        return fallback
    _validate_fp8_flag("gemma4", fp8_w8a8)
    if tp_size not in (None, 1):
        raise ValueError(f"Gemma 4 invariant HF forward requires tp_size=1, got {tp_size!r}")
    _assert_before_fsdp(model, "Gemma 4")
    effective_strict = _resolve_effective_strict(model, profile="gemma4", strict=strict)

    from invariant_kernel.integrations.transformers.gemma4.attention import (
        apply_gemma4_attention_backend,
        prepare_gemma4_attention_backend,
    )
    from invariant_kernel.integrations.transformers.gemma4.chunked_output import (
        install_chunked_output,
    )
    from invariant_kernel.integrations.transformers.gemma4.cute_swa_backward import (
        install_gemma4_cute_swa_backward,
    )
    from invariant_kernel.integrations.transformers.gemma4.modeling import (
        prepare_gemma4_model_for_training,
    )

    prepare_gemma4_attention_backend("triton_gqa")
    apply_gemma4_attention_backend(model, "triton_gqa")

    orig_text_cfg = getattr(getattr(model, "config", None), "text_config", None)
    swap_for_shallow = (
        not effective_strict
        and orig_text_cfg is not None
        and int(getattr(orig_text_cfg, "num_hidden_layers", 30)) != 30
    )
    if swap_for_shallow:
        model.config.text_config = _build_gemma4_validation_text_config(orig_text_cfg)
    try:
        prepare_gemma4_model_for_training(
            model,
            require_invariant_router=effective_strict,
            require_invariant_rms_norm=effective_strict,
            require_invariant_output_projection=effective_strict,
            require_invariant_rope=effective_strict,
            require_invariant_logprobs=effective_strict and _verl_is_available(),
            require_invariant_moe=effective_strict,
            require_invariant_vision=effective_strict and bool(install_vision),
            enable_training_optimizations=True,
        )
    finally:
        if swap_for_shallow:
            model.config.text_config = orig_text_cfg

    if not install_vision and hasattr(model, "set_dummy_vision"):
        model.set_dummy_vision(enabled=False)

    install_gemma4_cute_swa_backward(model)
    install_chunked_output(model)
    if hasattr(model, "config"):
        model.config.use_cache = False
        if hasattr(model.config, "text_config"):
            model.config.text_config.use_cache = False
    text = _resolve_text_backbone(model)
    layers = getattr(text, "layers", ())
    model._invariant_kernel_profile = "gemma4"
    model._invariant_kernel_backend = "transformers"
    return {"profile": "gemma4", "layers": len(layers), "strict": effective_strict}


def _apply_qwen4_family_hf(
    model: Any,
    *,
    profile: str,
    fp8_w8a8: bool,
    strict: bool | None,
    tp_size: int | None,
    install_vision: bool,
) -> dict[str, Any]:
    import torch

    _validate_fp8_flag(profile, fp8_w8a8)
    _assert_before_fsdp(model, "Qwen4" if profile == "qwen4_35b" else "Qwen3.8")
    effective_strict = _resolve_effective_strict(model, profile=profile, strict=strict)
    if profile == "qwen4_35b":
        from invariant_kernel.integrations.transformers.qwen3_8.qwen4_moe_bridge import (
            install_hf_qwen4_moe_bridge,
        )

        install_hf_qwen4_moe_bridge()

    _ensure_meta_a_log_fp32_hf(model)
    bad_a_log = [
        name
        for name, param in model.named_parameters()
        if name.endswith(".A_log") and param.dtype is not torch.float32
    ]
    if bad_a_log:
        raise RuntimeError(
            f"{profile} invariant HF forward requires checkpoint-exact FP32 A_log; "
            f"found non-FP32 dtype on {bad_a_log[:4]}. Call prepare_invariant_hf_load(...) "
            "or use AutoInvariantModelForCausalLM.from_pretrained(...) before loading weights."
        )

    from invariant_kernel.integrations.transformers._packed_row_metadata import (
        validate_right_padded_lengths,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.attention import (
        install_qwen38_attention_hf_forward,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.chunked_output import (
        install_chunked_output,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.gated_residual import (
        install_qwen38_gated_residual_hf_forward,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.modeling import (
        install_qwen38_moe_hf_forward,
        preserve_qwen38_fp32_state_across_module_to,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.ple import (
        install_qwen38_ple_hf_forward,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.row_metadata import (
        install_row_metadata,
    )
    from invariant_kernel.kernels.qwen38.spec import (
        QWEN4_35B_A3B_SPEC,
        QWEN38_FLASH_NEXT_SPEC,
    )

    spec = QWEN4_35B_A3B_SPEC if profile == "qwen4_35b" else QWEN38_FLASH_NEXT_SPEC
    resolved_tp = (
        resolve_default_tp_size(profile, strict=effective_strict)
        if tp_size is None
        else int(tp_size)
    )
    if profile == "qwen38":
        allowed_tps = (4, 8) if effective_strict else (1, 4, 8)
        if isinstance(tp_size, bool) or resolved_tp not in allowed_tps:
            raise ValueError(
                f"Qwen3.8 invariant HF forward requires rollout tp_size in {allowed_tps}, got {tp_size if tp_size is not None else resolved_tp!r}"
            )
        ep_leaves = 0 if resolved_tp == 1 else resolved_tp
    else:
        if not isinstance(tp_size, bool) and resolved_tp == 1:
            ep_leaves = 0
        elif not isinstance(tp_size, bool) and resolved_tp in (4, 8):
            ep_leaves = resolved_tp
        else:
            raise ValueError(
                f"Qwen4-35B invariant HF forward requires rollout tp_size in (1, 4, 8), got {tp_size if tp_size is not None else resolved_tp!r}"
            )

    census: dict[str, Any] = {
        "profile": profile,
        "attention": install_qwen38_attention_hf_forward(
            model,
            strict=effective_strict,
            fp8_w8a8=fp8_w8a8,
            tp_size=resolved_tp,
            spec=spec,
        ),
        "gated_residual": install_qwen38_gated_residual_hf_forward(
            model,
            strict=effective_strict,
            spec=spec,
        ),
        "moe": install_qwen38_moe_hf_forward(
            model,
            strict=effective_strict,
            ep_tree_leaves=ep_leaves,
            fp8_w8a8=fp8_w8a8,
            spec=spec,
        ),
        "ple": install_qwen38_ple_hf_forward(
            model,
            strict=effective_strict,
            spec=spec,
        ),
    }

    text = _resolve_text_backbone(model)
    install_row_metadata(
        text,
        validator=validate_right_padded_lengths,
        compact_masks=True,
    )
    install_chunked_output(model)
    _preserve_qwen_a_log_and_rope_fp32(model)
    preserve_qwen38_fp32_state_across_module_to(model)

    if install_vision:
        visual = getattr(getattr(model, "model", None), "visual", None)
        if visual is not None and not any(p.is_meta for p in visual.parameters()):
            num_blocks = len(getattr(visual, "blocks", ()))
            if effective_strict or num_blocks > 0:
                from invariant_kernel.integrations.transformers.qwen3_8.vision import (
                    install_qwen4_vision_hf_forward,
                )

                census["vision"] = install_qwen4_vision_hf_forward(
                    model,
                    spec=spec,
                    tp_size=resolved_tp,
                    strict=effective_strict,
                )

    if hasattr(model, "config"):
        model.config.use_cache = False
        if hasattr(model.config, "text_config"):
            model.config.text_config.use_cache = False
    model._invariant_kernel_profile = profile
    model._invariant_kernel_backend = "transformers"
    return census


def apply_invariant_kernel_to_qwen38(
    model: Any,
    *,
    fp8_w8a8: bool = False,
    strict: bool | None = True,
    tp_size: int | None = None,
    install_vision: bool = True,
    on_unsupported: str | None = None,
) -> dict[str, Any]:
    """Install the complete 0-ULP Qwen3.8 invariant operator bundle onto an HF model."""
    fallback = _check_direct_hf_support(model, "qwen38", on_unsupported)
    if fallback is not None:
        return fallback
    return _apply_qwen4_family_hf(
        model,
        profile="qwen38",
        fp8_w8a8=fp8_w8a8,
        strict=strict,
        tp_size=tp_size,
        install_vision=install_vision,
    )


def apply_invariant_kernel_to_qwen4_35b(
    model: Any,
    *,
    fp8_w8a8: bool = False,
    strict: bool | None = True,
    tp_size: int | None = None,
    install_vision: bool = True,
    on_unsupported: str | None = None,
) -> dict[str, Any]:
    """Install the complete 0-ULP Qwen4-35B-A3B invariant operator bundle onto an HF model."""
    fallback = _check_direct_hf_support(model, "qwen4_35b", on_unsupported)
    if fallback is not None:
        return fallback
    return _apply_qwen4_family_hf(
        model,
        profile="qwen4_35b",
        fp8_w8a8=fp8_w8a8,
        strict=strict,
        tp_size=tp_size,
        install_vision=install_vision,
    )


def apply_invariant_kernel_to_glm5(
    model: Any,
    *,
    fp8_w8a8: bool = False,
    strict: bool | None = True,
    tp_size: int | None = None,
    install_vision: bool = False,
    on_unsupported: str | None = None,
) -> dict[str, Any]:
    """Install the complete 0-ULP GLM-5.3 invariant operator bundle onto an HF model."""
    del install_vision
    fallback = _check_direct_hf_support(model, "glm5", on_unsupported)
    if fallback is not None:
        return fallback
    _validate_fp8_flag("glm5", fp8_w8a8)
    _assert_before_fsdp(model, "GLM-5.3")
    effective_strict = _resolve_effective_strict(model, profile="glm5", strict=strict)

    from invariant_kernel.integrations.transformers.glm5.modeling import (
        ensure_meta_glm5_fp32_params,
        install_glm5_hf_forward,
        preserve_glm5_fp32_params,
    )

    ensure_meta_glm5_fp32_params(model)
    resolved_tp = (
        resolve_default_tp_size("glm5", strict=effective_strict)
        if tp_size is None
        else int(tp_size)
    )
    if isinstance(tp_size, bool) or resolved_tp not in (1, 2, 4, 8):
        raise ValueError(
            f"GLM-5.3 invariant HF forward requires rollout tp_size in (1, 2, 4, 8), got {tp_size!r}"
        )
    tp_leaves = 1 if resolved_tp == 1 else resolved_tp
    ep_leaves = 0 if resolved_tp == 1 else resolved_tp

    census = dict(
        install_glm5_hf_forward(
            model,
            strict=effective_strict,
            fp8_w8a8=fp8_w8a8,
            tp_tree_leaves=tp_leaves,
            ep_tree_leaves=ep_leaves,
        )
    )
    preserve_glm5_fp32_params(model)
    if hasattr(model, "config"):
        model.config.use_cache = False
    model._invariant_kernel_profile = "glm5"
    model._invariant_kernel_backend = "transformers"
    return census


def apply_invariant_kernel_to_inkling2(
    model: Any,
    *,
    fp8_w8a8: bool = False,
    strict: bool | None = True,
    tp_size: int | None = None,
    install_vision: bool = False,
    on_unsupported: str | None = None,
) -> dict[str, Any]:
    """Install the complete 0-ULP Inkling-2 invariant operator bundle onto an HF model."""
    del install_vision
    fallback = _check_direct_hf_support(model, "inkling2", on_unsupported)
    if fallback is not None:
        return fallback
    _validate_fp8_flag("inkling2", fp8_w8a8)
    _assert_before_fsdp(model, "Inkling-2")
    effective_strict = _resolve_effective_strict(model, profile="inkling2", strict=strict)

    from invariant_kernel.integrations.transformers.inkling2.modeling import (
        ensure_meta_inkling2_fp32_params,
        install_inkling2_hf_forward,
        preserve_inkling2_fp32_params,
    )

    ensure_meta_inkling2_fp32_params(model)
    resolved_tp = (
        resolve_default_tp_size("inkling2", strict=effective_strict)
        if tp_size is None
        else int(tp_size)
    )
    if isinstance(tp_size, bool) or resolved_tp not in (1, 2, 4, 8):
        raise ValueError(
            f"Inkling-2 invariant HF forward requires rollout tp_size in (1, 2, 4, 8), got {tp_size!r}"
        )
    tp_leaves = 1 if resolved_tp == 1 else resolved_tp
    ep_leaves = 0 if resolved_tp == 1 else resolved_tp

    census = dict(
        install_inkling2_hf_forward(
            model,
            strict=effective_strict,
            fp8_w8a8=fp8_w8a8,
            tp_tree_leaves=tp_leaves,
            ep_tree_leaves=ep_leaves,
        )
    )
    preserve_inkling2_fp32_params(model)
    if hasattr(model, "config"):
        model.config.use_cache = False
        if hasattr(model.config, "text_config"):
            model.config.text_config.use_cache = False
    model._invariant_kernel_profile = "inkling2"
    model._invariant_kernel_backend = "transformers"
    return census


def apply_invariant_kernel_to_deepseek_v41(
    model: Any,
    *,
    fp8_w8a8: bool = False,
    strict: bool | None = True,
    tp_size: int | None = None,
    install_vision: bool = False,
    on_unsupported: str | None = None,
) -> dict[str, Any]:
    """Install the complete 0-ULP DeepSeek-V4.1 invariant operator bundle onto an HF model."""
    del install_vision
    fallback = _check_direct_hf_support(model, "deepseek_v41", on_unsupported)
    if fallback is not None:
        return fallback
    _validate_fp8_flag("deepseek_v41", fp8_w8a8)
    _assert_before_fsdp(model, "DeepSeek-V4.1")
    effective_strict = _resolve_effective_strict(model, profile="deepseek_v41", strict=strict)

    from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
        ensure_meta_deepseek_v41_fp32_params,
        install_deepseek_v41_hf_forward,
        preserve_deepseek_v41_fp32_params,
    )

    ensure_meta_deepseek_v41_fp32_params(model)
    resolved_tp = (
        resolve_default_tp_size("deepseek_v41", strict=effective_strict)
        if tp_size is None
        else int(tp_size)
    )
    if isinstance(tp_size, bool) or resolved_tp not in (1, 2, 4, 8):
        raise ValueError(
            f"DeepSeek-V4.1 invariant HF forward requires rollout tp_size in (1, 2, 4, 8), got {tp_size!r}"
        )
    tp_leaves = 1 if resolved_tp == 1 else resolved_tp
    ep_leaves = 0 if resolved_tp == 1 else resolved_tp

    census = dict(
        install_deepseek_v41_hf_forward(
            model,
            strict=effective_strict,
            fp8_w8a8=fp8_w8a8,
            tp_tree_leaves=tp_leaves,
            ep_tree_leaves=ep_leaves,
        )
    )
    preserve_deepseek_v41_fp32_params(model)
    if hasattr(model, "config"):
        model.config.use_cache = False
    model._invariant_kernel_profile = "deepseek_v41"
    model._invariant_kernel_backend = "transformers"
    return census


def _detect_model_backend(model: Any, backend: str) -> str:
    if not isinstance(backend, str):
        raise TypeError(f"backend must be a str, got {type(backend).__name__}")
    norm = backend.strip().lower()
    if norm not in ("auto", "transformers", "veomni"):
        raise ValueError(
            f"backend must be one of ('auto', 'transformers', 'veomni'), got {backend!r}"
        )
    if norm != "auto":
        return norm
    explicit = getattr(model, "_invariant_kernel_backend", None)
    if explicit in ("transformers", "veomni"):
        return explicit
    mod_name = getattr(type(model), "__module__", "") or ""
    if mod_name.startswith(("veomni.", "invariant_kernel.integrations.veomni.")):
        return "veomni"
    for submod in model.modules():
        sub_mod_name = getattr(type(submod), "__module__", "") or ""
        if sub_mod_name.startswith(("veomni.", "invariant_kernel.integrations.veomni.")):
            return "veomni"
    return "transformers"


def apply_invariant_kernel(
    model: Any,
    *,
    backend: str = "auto",
    fp8_w8a8: bool = False,
    strict: bool | None = True,
    tp_size: int | None = None,
    install_vision: bool = True,
    on_unsupported: str | None = None,
) -> dict[str, Any]:
    """Install the complete qualified 0-ULP invariant operator bundle onto ``model``.

    Auto-detects ``backend="veomni"`` vs ``backend="transformers"`` and model
    family from ``model.config``, preserving all ``nn.Parameter`` names/shapes
    and failing closed if ``model`` is already FSDP-sharded or has rounded FP32
    parameters.
    """
    resolved_backend = _detect_model_backend(model, backend)
    if resolved_backend == "veomni":
        from invariant_kernel.veomni import apply_invariant_kernel_to_veomni

        return apply_invariant_kernel_to_veomni(
            model,
            fp8_w8a8=fp8_w8a8,
            strict=strict,
            tp_size=tp_size,
            install_vision=install_vision,
            on_unsupported=on_unsupported,
        )

    profile = resolve_model_profile(model)
    from invariant_kernel.support import enforce_model_support

    support_report = enforce_model_support(
        model, profile=profile, on_unsupported=on_unsupported
    )
    if support_report is not None and not support_report.supported:
        return {
            "applied": False,
            "fallback": True,
            "profile": profile,
            "current_sm": support_report.current_sm,
            "supported_sms": support_report.supported_sms,
            "missing_ops": support_report.missing_ops,
            "reason": support_report.reason,
        }
    dispatch = {
        "qwen35": apply_invariant_kernel_to_qwen35,
        "gemma4": apply_invariant_kernel_to_gemma4,
        "qwen38": apply_invariant_kernel_to_qwen38,
        "qwen4_35b": apply_invariant_kernel_to_qwen4_35b,
        "glm5": apply_invariant_kernel_to_glm5,
        "inkling2": apply_invariant_kernel_to_inkling2,
        "deepseek_v41": apply_invariant_kernel_to_deepseek_v41,
    }
    return dispatch[profile](
        model,
        fp8_w8a8=fp8_w8a8,
        strict=strict,
        tp_size=tp_size,
        install_vision=install_vision,
    )


_QWEN4_PLE_SHARD_KEY_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$"
)


def _resolve_checkpoint_file(
    model_name_or_path: str,
    filename: str,
    *,
    local_dir: Path | None,
    cache_dir: str | os.PathLike[str] | None,
    revision: str | None,
) -> Path | None:
    if local_dir is not None:
        candidate = local_dir / filename
        return candidate if candidate.is_file() else None
    try:
        from transformers.utils.hub import cached_file
    except ImportError:
        return None
    cache_kwargs: dict[str, Any] = {"local_files_only": True}
    if cache_dir is not None:
        cache_kwargs["cache_dir"] = cache_dir
    if revision is not None:
        cache_kwargs["revision"] = revision
    try:
        resolved = cached_file(model_name_or_path, filename, **cache_kwargs)
    except Exception:  # noqa: BLE001
        return None
    return Path(resolved) if resolved is not None else None


def _load_qwen4_sharded_ple_ngram_embeddings(
    model: Any,
    model_name_or_path: str | os.PathLike[str],
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    revision: str | None = None,
) -> int:
    """Populate HF ``Qwen4Exp`` unsharded ``ngram_embedding.weight`` from ``shard_{0..k}`` keys.

    Official Qwen3.8 / Qwen4-35B checkpoints and ``build_tiny_checkpoint.py`` store PLE
    n-gram tables as ``...ple.ple_embedding.ngram_embedding.shard_{0..k}.weight``, while
    upstream HF ``Qwen4ExpTextNGramEmbedding`` defines a single padded
    ``ngram_embedding.weight`` without a checkpoint conversion mapping.
    """
    import torch

    text = _resolve_text_backbone(model)
    layers = getattr(text, "layers", None)
    if layers is None:
        return 0

    layer_targets: dict[int, Any] = {}
    for li, layer in enumerate(layers):
        ple = getattr(layer, "ple", None)
        if ple is None:
            continue
        ple_emb = getattr(ple, "ple_embedding", None)
        emb = getattr(ple_emb, "ngram_embedding", None)
        weight = getattr(emb, "weight", None)
        if isinstance(weight, torch.Tensor) and not weight.is_meta:
            layer_targets[li] = weight
    if not layer_targets:
        return 0

    path_str = os.fspath(model_name_or_path)
    raw_path = Path(path_str)
    local_dir: Path | None = raw_path if raw_path.is_dir() else None

    index_path = _resolve_checkpoint_file(
        path_str,
        "model.safetensors.index.json",
        local_dir=local_dir,
        cache_dir=cache_dir,
        revision=revision,
    )

    per_layer_shards: dict[int, dict[int, tuple[Path, str]]] = {}
    if index_path is not None:
        weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map") or {}
        if any(str(k).endswith(".ple.ple_embedding.ngram_embedding.weight") for k in weight_map):
            return 0
        shard_entries = [
            (str(k), str(fname))
            for k, fname in weight_map.items()
            if ".ple.ple_embedding.ngram_embedding.shard_" in str(k)
        ]
        if not shard_entries:
            return 0
        resolved_files: dict[str, Path | None] = {}
        for key, fname in shard_entries:
            m = _QWEN4_PLE_SHARD_KEY_RE.search(key)
            if m is None:
                continue
            li, si = int(m.group(1)), int(m.group(2))
            if li not in layer_targets:
                continue
            if fname not in resolved_files:
                direct = index_path.parent / fname
                resolved_files[fname] = (
                    direct
                    if direct.is_file()
                    else _resolve_checkpoint_file(
                        path_str,
                        fname,
                        local_dir=local_dir,
                        cache_dir=cache_dir,
                        revision=revision,
                    )
                )
            shard_file = resolved_files[fname]
            if shard_file is not None:
                per_layer_shards.setdefault(li, {})[si] = (shard_file, key)
    else:
        single_path = (
            raw_path
            if (raw_path.is_file() and raw_path.suffix == ".safetensors")
            else _resolve_checkpoint_file(
                path_str,
                "model.safetensors",
                local_dir=local_dir,
                cache_dir=cache_dir,
                revision=revision,
            )
        )
        if single_path is None:
            return 0
        from safetensors import safe_open

        with safe_open(single_path, framework="pt", device="cpu") as handle:
            all_keys = list(handle.keys())
        if any(k.endswith(".ple.ple_embedding.ngram_embedding.weight") for k in all_keys):
            return 0
        for key in all_keys:
            if ".ple.ple_embedding.ngram_embedding.shard_" not in key:
                continue
            m = _QWEN4_PLE_SHARD_KEY_RE.search(key)
            if m is None:
                continue
            li, si = int(m.group(1)), int(m.group(2))
            if li in layer_targets:
                per_layer_shards.setdefault(li, {})[si] = (single_path, key)

    if not per_layer_shards:
        return 0

    from safetensors import safe_open

    open_handles: dict[Path, Any] = {}
    open_ctxs: list[Any] = []

    def _get_handle(file_path: Path) -> Any:
        handle = open_handles.get(file_path)
        if handle is not None:
            return handle
        if len(open_handles) >= 8:
            oldest_path = next(iter(open_handles))
            open_handles.pop(oldest_path)
            ctx = open_ctxs.pop(0)
            ctx.__exit__(None, None, None)
        ctx = safe_open(file_path, framework="pt", device="cpu")
        handle = ctx.__enter__()
        open_handles[file_path] = handle
        open_ctxs.append(ctx)
        return handle

    loaded_layers = 0
    try:
        with torch.no_grad():
            for li, emb_weight in layer_targets.items():
                shards_for_layer = per_layer_shards.get(li)
                if not shards_for_layer or 0 not in shards_for_layer:
                    continue
                emb_weight.zero_()
                offset = 0
                si = 0
                while si in shards_for_layer:
                    shard_file, key = shards_for_layer[si]
                    shard = _get_handle(shard_file).get_tensor(key)
                    if shard.ndim != 2 or int(shard.shape[1]) != int(emb_weight.shape[1]):
                        raise ValueError(
                            f"Qwen4 PLE shard shape mismatch for {key}: got {tuple(shard.shape)}, "
                            f"expected (*, {int(emb_weight.shape[1])})"
                        )
                    rows = int(shard.shape[0])
                    if offset + rows > int(emb_weight.shape[0]):
                        raise ValueError(
                            f"Qwen4 PLE shards overflow layer {li} ngram_embedding.weight: "
                            f"offset {offset} + rows {rows} > {int(emb_weight.shape[0])}"
                        )
                    emb_weight[offset : offset + rows].copy_(
                        shard.to(device=emb_weight.device, dtype=emb_weight.dtype)
                    )
                    del shard
                    offset += rows
                    si += 1
                loaded_layers += 1
    finally:
        for ctx in open_ctxs:
            ctx.__exit__(None, None, None)

    return loaded_layers


def _resolve_deepseek_v41_safetensors_manifest(
    path_str: str,
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    revision: str | None = None,
) -> tuple[dict[str, str], dict[str, Path | None], Path | None]:
    """Resolve ``(key -> shard_name, shard_name -> shard_path, checkpoint_dir)`` for DeepSeek-V4.1."""
    raw_path = Path(path_str)
    local_dir: Path | None = raw_path if raw_path.is_dir() else None
    index_path = _resolve_checkpoint_file(
        path_str,
        "model.safetensors.index.json",
        local_dir=local_dir,
        cache_dir=cache_dir,
        revision=revision,
    )
    if index_path is not None:
        weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map") or {}
        key_to_file = {str(k): str(v) for k, v in weight_map.items()}
        file_to_path: dict[str, Path | None] = {}
        for fname in set(key_to_file.values()):
            direct = index_path.parent / fname
            file_to_path[fname] = (
                direct
                if direct.is_file()
                else _resolve_checkpoint_file(
                    path_str,
                    fname,
                    local_dir=local_dir,
                    cache_dir=cache_dir,
                    revision=revision,
                )
            )
        return key_to_file, file_to_path, index_path.parent

    single_path = (
        raw_path
        if (raw_path.is_file() and raw_path.suffix == ".safetensors")
        else _resolve_checkpoint_file(
            path_str,
            "model.safetensors",
            local_dir=local_dir,
            cache_dir=cache_dir,
            revision=revision,
        )
    )
    if single_path is not None:
        from safetensors import safe_open

        with safe_open(single_path, framework="pt", device="cpu") as handle:
            key_to_file = {str(k): single_path.name for k in handle.keys()}
        return key_to_file, {single_path.name: single_path}, single_path.parent

    if local_dir is not None:
        shard_files = sorted(local_dir.glob("*.safetensors"))
        if shard_files:
            from safetensors import safe_open

            key_to_file = {}
            file_to_path = {}
            for sf in shard_files:
                file_to_path[sf.name] = sf
                with safe_open(sf, framework="pt", device="cpu") as handle:
                    for k in handle.keys():
                        key_to_file[str(k)] = sf.name
            return key_to_file, file_to_path, local_dir

    return {}, {}, local_dir


def _load_deepseek_v41_hf_model(
    path_str: str,
    *,
    config: Any,
    dtype: Any,
    attn_implementation: str,
    **kwargs: Any,
) -> Any:
    """Load a DeepSeek-V4.1 checkpoint into ``DeepseekV41ForCausalLM``, converting official per-expert format."""
    import torch
    from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
        DeepseekV41ForCausalLM,
        is_deepseek_v41_fp32_buffer_name,
        is_deepseek_v41_fp32_param_name,
        preserve_deepseek_v41_fp32_params,
    )
    from invariant_kernel.kernels.deepseek_v41.spec import (
        find_unconverted_deepseek_v41_checkpoint_keys,
    )

    key_to_file, file_to_path, resolved_dir = _resolve_deepseek_v41_safetensors_manifest(
        path_str,
        cache_dir=kwargs.get("cache_dir"),
        revision=kwargs.get("revision"),
    )
    unconverted_keys = find_unconverted_deepseek_v41_checkpoint_keys(key_to_file.keys())
    if not unconverted_keys:
        return DeepseekV41ForCausalLM.from_pretrained(
            path_str,
            config=config,
            dtype=dtype,
            attn_implementation=attn_implementation,
            **kwargs,
        )

    sample_keys = ", ".join(unconverted_keys[:4])
    unsupported_kw: list[str] = []
    device_map = kwargs.get("device_map")
    if device_map not in (None, "cpu"):
        unsupported_kw.append(f"device_map={device_map!r}")
    for bad_kw in ("quantization_config", "load_in_4bit", "load_in_8bit", "tp_plan"):
        if kwargs.get(bad_kw):
            unsupported_kw.append(f"{bad_kw}={kwargs[bad_kw]!r}")
    missing_shards = sorted(
        fname for fname, fpath in file_to_path.items() if fpath is None or not fpath.is_file()
    )
    if unsupported_kw or missing_shards or not file_to_path:
        detail_parts: list[str] = []
        if unsupported_kw:
            detail_parts.append(f"unsupported HF loader options: {', '.join(unsupported_kw)}")
        if missing_shards:
            detail_parts.append(f"missing safetensors shards: {missing_shards[:4]}")
        detail = (
            "; ".join(detail_parts)
            if detail_parts
            else "safetensors shards are not locally readable"
        )
        raise ValueError(
            "Unconverted official DeepSeek-V4.1 checkpoint detected "
            f"(e.g. {sample_keys}), which cannot be loaded directly into "
            f"DeepseekV41ForCausalLM ({detail}). Load through VeOmni "
            "(DeepseekV41CheckpointTensorConverter) or convert to canonical fused "
            "experts.gate_up_proj / experts.down_proj HF format first."
        )

    from safetensors import safe_open
    from invariant_kernel.integrations.veomni.deepseek_v41_modeling import (
        DeepseekV41CheckpointTensorConverter,
        _collect_engram_slices,
    )

    config._name_or_path = path_str
    config._dsv41_source_path = path_str
    model = DeepseekV41ForCausalLM(config)
    preserve_deepseek_v41_fp32_params(model)
    model.to(dtype=dtype)

    tcfg = config.get_text_config() if hasattr(config, "get_text_config") else config
    num_hidden_layers = int(getattr(tcfg, "num_hidden_layers", 40))
    num_experts = int(getattr(tcfg, "n_routed_experts", getattr(tcfg, "num_local_experts", 384)))
    converter = DeepseekV41CheckpointTensorConverter(
        num_hidden_layers=num_hidden_layers,
        num_experts=num_experts,
        target_model_prefix="model.",
        out_dtype=dtype,
        engram_slices=_collect_engram_slices(model),
        weights_dir=str(resolved_dir) if resolved_dir is not None else None,
    )

    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    loaded_keys: set[str] = set()

    def _assign_converted(item: Any) -> None:
        fqn = str(item.name)
        tensor = item.tensor
        target = params.get(fqn)
        if target is None:
            target = buffers.get(fqn)
        if target is None:
            return
        if tuple(target.shape) != tuple(tensor.shape):
            raise ValueError(
                f"DeepSeek-V4.1 converted tensor {fqn!r} shape {tuple(tensor.shape)} "
                f"does not match model shape {tuple(target.shape)}"
            )
        target_dtype = (
            torch.float32
            if (is_deepseek_v41_fp32_param_name(fqn) or is_deepseek_v41_fp32_buffer_name(fqn))
            else target.dtype
        )
        with torch.no_grad():
            if tensor.dtype == target_dtype:
                target.copy_(tensor)
            else:
                target.copy_(tensor.to(dtype=target_dtype))
        loaded_keys.add(fqn)

    keys_by_file: dict[str, list[str]] = {}
    for k, fname in key_to_file.items():
        keys_by_file.setdefault(fname, []).append(k)

    try:
        for fname in sorted(keys_by_file):
            shard_path = file_to_path[fname]
            assert shard_path is not None
            with safe_open(shard_path, framework="pt", device="cpu") as handle:
                for raw_key in keys_by_file[fname]:
                    if converter.should_skip_without_loading(raw_key):
                        converter.record_skip_without_loading(raw_key)
                        continue
                    converted = converter.convert(raw_key, handle.get_tensor(raw_key))
                    if converted is not None:
                        _assign_converted(converted)
        for final_item in converter.finalize():
            _assign_converted(final_item)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(
            "Failed to convert unconverted official DeepSeek-V4.1 checkpoint "
            f"via DeepseekV41CheckpointTensorConverter ({exc}). Load via VeOmni "
            "or convert to canonical fused HF checkpoint format first."
        ) from exc

    if (
        getattr(config, "tie_word_embeddings", False)
        and "lm_head.weight" not in loaded_keys
        and "model.embed.weight" in loaded_keys
    ):
        model.tie_weights()
        loaded_keys.add("lm_head.weight")

    required_critical = [
        name
        for name in params
        if (
            ".experts." in name
            or name in ("model.embed.weight", "lm_head.weight", "model.norm.weight")
        )
    ]
    missing_critical = sorted(name for name in required_critical if name not in loaded_keys)
    if missing_critical:
        raise ValueError(
            "Unconverted official DeepSeek-V4.1 checkpoint conversion left required "
            f"parameters unloaded ({missing_critical[:6]}, total={len(missing_critical)}). "
            "Refusing to return an uninitialized model; use VeOmni or a complete converted checkpoint."
        )
    preserve_deepseek_v41_fp32_params(model)
    model.eval()
    return model


def _load_invariant_hf_model(
    pretrained_model_name_or_path: str | os.PathLike[str],
    *,
    multimodal: bool,
    profile: str = "auto",
    fp8_w8a8: bool = False,
    strict: bool | None = None,
    tp_size: int | None = None,
    install_vision: bool | None = None,
    on_unsupported: str | None = None,
    **from_pretrained_kwargs: Any,
) -> Any:
    import torch
    from transformers import AutoConfig

    path_str = os.fspath(pretrained_model_name_or_path)
    resolved_profile = resolve_model_profile(path_str, profile=profile)
    from invariant_kernel.support import enforce_model_support

    support_report = enforce_model_support(
        path_str, profile=resolved_profile, on_unsupported=on_unsupported
    )
    if support_report is not None and not support_report.supported:
        from transformers import (
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
        )

        auto_cls = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
        return auto_cls.from_pretrained(path_str, **from_pretrained_kwargs)

    resolved = prepare_invariant_hf_load(path_str, profile=resolved_profile)
    _validate_fp8_flag(resolved, fp8_w8a8)

    kwargs = dict(from_pretrained_kwargs)
    dtype = kwargs.pop("dtype", kwargs.pop("torch_dtype", torch.bfloat16))
    if dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"{resolved} invariant HF loading requires dtype in (torch.bfloat16, torch.float32), "
            f"got {dtype!r}"
        )
    default_attn_impl = "eager" if resolved in ("inkling2", "deepseek_v41") else "sdpa"
    attn_impl = kwargs.pop("attn_implementation", default_attn_impl)
    if resolved in ("inkling2", "deepseek_v41"):
        if attn_impl not in ("eager", "sdpa"):
            raise ValueError(
                f"{resolved} invariant HF loading requires attn_implementation in ('eager', 'sdpa') "
                f"during construction (got {attn_impl!r}); invariant attention owns the arithmetic."
            )
        hf_attn_impl = "eager"
    else:
        if attn_impl != "sdpa":
            raise ValueError(
                f"{resolved} invariant HF loading requires attn_implementation='sdpa' during "
                f"construction (got {attn_impl!r}); invariant attention owns the arithmetic."
            )
        hf_attn_impl = "sdpa"

    trust_remote = kwargs.get("trust_remote_code", resolved in ("qwen38", "qwen4_35b", "glm5"))
    cfg = kwargs.pop("config", None)
    if cfg is None:
        cfg_kwargs = {
            k: kwargs[k]
            for k in ("cache_dir", "revision", "token", "local_files_only")
            if k in kwargs
        }
        if resolved == "deepseek_v41":
            from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
                DeepseekV41Config,
            )

            cfg = DeepseekV41Config.from_pretrained(path_str, **cfg_kwargs)
        else:
            cfg = AutoConfig.from_pretrained(path_str, trust_remote_code=trust_remote, **cfg_kwargs)

    effective_strict = _resolve_effective_strict(cfg, profile=resolved, strict=strict)
    effective_vision = bool(multimodal) if install_vision is None else bool(install_vision)

    if resolved == "qwen35":
        from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeForConditionalGeneration

        cfg.use_cache = False
        if hasattr(cfg, "text_config"):
            cfg.text_config.use_cache = False
        cfg_type = getattr(cfg, "model_type", None)
        if multimodal and cfg_type == "qwen3_5_moe":
            model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
                path_str,
                config=cfg,
                dtype=dtype,
                attn_implementation="sdpa",
                **kwargs,
            )
        elif cfg_type == "qwen3_5_moe":
            kwargs.setdefault("key_mapping", {r"^model\.language_model\.": "model."})
            model = Qwen3_5MoeForCausalLM.from_pretrained(
                path_str,
                config=cfg.text_config,
                dtype=dtype,
                attn_implementation="sdpa",
                **kwargs,
            )
            effective_vision = False
        else:
            model = Qwen3_5MoeForCausalLM.from_pretrained(
                path_str,
                config=cfg,
                dtype=dtype,
                attn_implementation="sdpa",
                **kwargs,
            )
            effective_vision = False
        apply_invariant_kernel_to_qwen35(
            model,
            fp8_w8a8=fp8_w8a8,
            strict=effective_strict,
            tp_size=tp_size,
            install_vision=effective_vision,
        )
        return model

    if resolved == "gemma4":
        from invariant_kernel.integrations.transformers.gemma4.modeling import (
            Gemma4ForConditionalGenerationWithSparseSFTLoss,
            restore_gemma4_checkpoint_buffers,
        )

        cfg.use_cache = False
        if hasattr(cfg, "text_config"):
            cfg.text_config.use_cache = False
        model = Gemma4ForConditionalGenerationWithSparseSFTLoss.from_pretrained(
            path_str,
            config=cfg,
            dtype=dtype,
            attn_implementation="sdpa",
            **kwargs,
        )
        restore_gemma4_checkpoint_buffers(
            model,
            path_str,
            cache_dir=kwargs.get("cache_dir"),
            revision=kwargs.get("revision"),
            strict=effective_strict,
        )
        apply_invariant_kernel_to_gemma4(
            model,
            fp8_w8a8=False,
            strict=effective_strict,
            tp_size=tp_size,
            install_vision=effective_vision,
        )
        return model

    if resolved in ("qwen38", "qwen4_35b"):
        from transformers.models.qwen4_exp.modeling_qwen4_exp import (
            Qwen4ExpForCausalLM,
            Qwen4ExpForConditionalGeneration,
        )

        cfg.use_cache = False
        if hasattr(cfg, "text_config"):
            cfg.text_config.use_cache = False
        cfg_type = getattr(cfg, "model_type", None)
        if cfg_type in ("qwen4_exp_text", "qwen4_moe_text"):
            model = Qwen4ExpForCausalLM.from_pretrained(
                path_str,
                config=cfg,
                dtype=dtype,
                attn_implementation="sdpa",
                **kwargs,
            )
            effective_vision = False
        elif not multimodal and not effective_vision and hasattr(cfg, "text_config"):
            kwargs.setdefault("key_mapping", {r"^model\.language_model\.": "model."})
            model = Qwen4ExpForCausalLM.from_pretrained(
                path_str,
                config=cfg.text_config,
                dtype=dtype,
                attn_implementation="sdpa",
                **kwargs,
            )
        else:
            model = Qwen4ExpForConditionalGeneration.from_pretrained(
                path_str,
                config=cfg,
                dtype=dtype,
                attn_implementation="sdpa",
                **kwargs,
            )
        _load_qwen4_sharded_ple_ngram_embeddings(
            model,
            path_str,
            cache_dir=kwargs.get("cache_dir"),
            revision=kwargs.get("revision"),
        )
        _apply_qwen4_family_hf(
            model,
            profile=resolved,
            fp8_w8a8=fp8_w8a8,
            strict=effective_strict,
            tp_size=tp_size,
            install_vision=effective_vision,
        )
        return model

    if resolved == "glm5":
        from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import (
            GlmMoeDsaForCausalLM,
        )

        cfg.use_cache = False
        model = GlmMoeDsaForCausalLM.from_pretrained(
            path_str,
            config=cfg,
            dtype=dtype,
            attn_implementation="sdpa",
            **kwargs,
        )
        apply_invariant_kernel_to_glm5(
            model,
            fp8_w8a8=fp8_w8a8,
            strict=effective_strict,
            tp_size=tp_size,
            install_vision=False,
        )
        return model

    if resolved == "inkling2":
        from transformers.models.inkling2.modeling_inkling2 import (
            Inkling2ForCausalLM,
            Inkling2ForConditionalGeneration,
        )

        cfg.use_cache = False
        if hasattr(cfg, "text_config"):
            cfg.text_config.use_cache = False
        cfg_type = getattr(cfg, "model_type", None)
        if cfg_type == "inkling2_text":
            model = Inkling2ForCausalLM.from_pretrained(
                path_str,
                config=cfg,
                dtype=dtype,
                attn_implementation=hf_attn_impl,
                **kwargs,
            )
            effective_vision = False
        else:
            model = Inkling2ForConditionalGeneration.from_pretrained(
                path_str,
                config=cfg,
                dtype=dtype,
                attn_implementation=hf_attn_impl,
                **kwargs,
            )
        apply_invariant_kernel_to_inkling2(
            model,
            fp8_w8a8=fp8_w8a8,
            strict=effective_strict,
            tp_size=tp_size,
            install_vision=effective_vision,
        )
        return model

    if resolved == "deepseek_v41":
        from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
            DeepseekV41Config,
        )

        if not isinstance(cfg, DeepseekV41Config):
            cfg = DeepseekV41Config.from_pretrained(path_str)
        cfg.use_cache = False
        model = _load_deepseek_v41_hf_model(
            path_str,
            config=cfg,
            dtype=dtype,
            attn_implementation=hf_attn_impl,
            **kwargs,
        )
        apply_invariant_kernel_to_deepseek_v41(
            model,
            fp8_w8a8=fp8_w8a8,
            strict=effective_strict,
            tp_size=tp_size,
            install_vision=effective_vision,
        )
        return model

    raise ValueError(f"Unsupported profile {resolved!r}")


class AutoInvariantModelForCausalLM:
    """1-line drop-in causal-LM loader preserving FP32 parameters and binding 0-ULP kernels."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise EnvironmentError(
            "AutoInvariantModelForCausalLM is designed to be instantiated via "
            "AutoInvariantModelForCausalLM.from_pretrained(pretrained_model_name_or_path, ...)."
        )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike[str],
        *,
        profile: str = "auto",
        fp8_w8a8: bool = False,
        strict: bool | None = None,
        tp_size: int | None = None,
        install_vision: bool = False,
        on_unsupported: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Load a text causal-LM checkpoint in BF16 (keeping FP32 params exact) with invariant kernels."""
        return _load_invariant_hf_model(
            pretrained_model_name_or_path,
            multimodal=False,
            profile=profile,
            fp8_w8a8=fp8_w8a8,
            strict=strict,
            tp_size=tp_size,
            install_vision=install_vision,
            on_unsupported=on_unsupported,
            **kwargs,
        )


class AutoInvariantModelForConditionalGeneration:
    """1-line drop-in multimodal/conditional-generation loader with 0-ULP invariant kernels."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise EnvironmentError(
            "AutoInvariantModelForConditionalGeneration is designed to be instantiated via "
            "AutoInvariantModelForConditionalGeneration.from_pretrained(pretrained_model_name_or_path, ...)."
        )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike[str],
        *,
        profile: str = "auto",
        fp8_w8a8: bool = False,
        strict: bool | None = None,
        tp_size: int | None = None,
        install_vision: bool = True,
        on_unsupported: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Load a multimodal checkpoint in BF16 (keeping FP32 params exact) with invariant kernels."""
        return _load_invariant_hf_model(
            pretrained_model_name_or_path,
            multimodal=True,
            profile=profile,
            fp8_w8a8=fp8_w8a8,
            strict=strict,
            tp_size=tp_size,
            install_vision=install_vision,
            on_unsupported=on_unsupported,
            **kwargs,
        )


def _build_scoring_request(
    profile: str,
    *,
    model: Any,
    indices: Any,
    labels: Any,
    temperatures_encoded: Any,
    temperature_is_one: bool | None,
    calculate_entropy: bool,
    chunk_size: int,
    vocabulary_mask: Any | None,
    fused_aux_metrics: bool = True,
) -> Any:
    import torch

    device = indices.device
    if profile == "gemma4":
        from invariant_kernel.integrations.transformers.gemma4.chunked_output import (
            ScoringRequest as Gemma4ScoringRequest,
        )

        return Gemma4ScoringRequest(
            indices=indices,
            labels=labels,
            temperatures=temperatures_encoded,
            calculate_entropy=bool(calculate_entropy),
            chunk_size=int(chunk_size),
            temperature_is_one=temperature_is_one,
        )

    vocab_width = int(model.lm_head.weight.shape[0])
    resolved_mask = (
        torch.zeros(vocab_width, device=device, dtype=torch.bool)
        if vocabulary_mask is None
        else vocabulary_mask.to(device=device, dtype=torch.bool)
    )
    if profile == "qwen35":
        from invariant_kernel.integrations.transformers.qwen3_5.chunked_output import (
            ScoringRequest as Qwen35ScoringRequest,
        )

        return Qwen35ScoringRequest(
            indices=indices,
            labels=labels,
            temperatures=temperatures_encoded,
            vocabulary_mask=resolved_mask,
            calculate_entropy=bool(calculate_entropy),
            chunk_size=int(chunk_size),
            temperature_is_one=temperature_is_one,
            fused_aux_metrics=bool(fused_aux_metrics),
        )
    if profile in ("qwen38", "qwen4_35b"):
        from invariant_kernel.integrations.transformers.qwen3_8.chunked_output import (
            ScoringRequest as Qwen38ScoringRequest,
        )

        return Qwen38ScoringRequest(
            indices=indices,
            labels=labels,
            temperatures=temperatures_encoded,
            vocabulary_mask=resolved_mask,
            calculate_entropy=bool(calculate_entropy),
            chunk_size=int(chunk_size),
            temperature_is_one=temperature_is_one,
            fused_aux_metrics=bool(fused_aux_metrics),
        )
    if profile == "glm5":
        from invariant_kernel.integrations.transformers.glm5.chunked_output import (
            ScoringRequest as Glm5ScoringRequest,
        )

        return Glm5ScoringRequest(
            indices=indices,
            labels=labels,
            temperatures=temperatures_encoded,
            vocabulary_mask=resolved_mask,
            calculate_entropy=bool(calculate_entropy),
            chunk_size=int(chunk_size),
            temperature_is_one=temperature_is_one,
            fused_aux_metrics=bool(fused_aux_metrics),
        )
    if profile == "inkling2":
        from invariant_kernel.integrations.transformers.inkling2.chunked_output import (
            ScoringRequest as Inkling2ScoringRequest,
        )

        return Inkling2ScoringRequest(
            indices=indices,
            labels=labels,
            temperatures=temperatures_encoded,
            vocabulary_mask=resolved_mask,
            calculate_entropy=bool(calculate_entropy),
            chunk_size=int(chunk_size),
            temperature_is_one=temperature_is_one,
            fused_aux_metrics=bool(fused_aux_metrics),
        )
    if profile == "deepseek_v41":
        from invariant_kernel.integrations.transformers.deepseek_v41.chunked_output import (
            ScoringRequest as DeepseekV41ScoringRequest,
        )

        return DeepseekV41ScoringRequest(
            indices=indices,
            labels=labels,
            temperatures=temperatures_encoded,
            vocabulary_mask=resolved_mask,
            calculate_entropy=bool(calculate_entropy),
            chunk_size=int(chunk_size),
            temperature_is_one=temperature_is_one,
            fused_aux_metrics=bool(fused_aux_metrics),
        )
    raise ValueError(f"Unsupported profile {profile!r}")


def _validate_positive_temperature(temperature: Any) -> None:
    import torch

    if temperature is None:
        return
    if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
        t_val = float(temperature)
        if not math.isfinite(t_val) or t_val <= 0.0:
            raise ValueError(
                f"temperature must be finite and > 0.0 for 0-ULP tempered log-probs "
                f"(vLLM greedy temperature=0.0 records untempered T=1.0 log-probs), got {temperature!r}"
            )
        return
    if isinstance(temperature, torch.Tensor):
        if temperature.dtype is torch.bool:
            raise TypeError("temperature must be a positive float or numeric torch.Tensor, got bool Tensor")
        decoded = (
            temperature.view(torch.float32)
            if temperature.dtype is torch.int32
            else temperature.to(dtype=torch.float32)
        )
        if decoded.numel() > 0 and bool((~torch.isfinite(decoded) | (decoded <= 0.0)).any().item()):
            raise ValueError(
                "temperature tensor values must all be finite and > 0.0 for 0-ULP tempered log-probs "
                "(vLLM greedy temperature=0.0 records untempered T=1.0 log-probs)"
            )
        return
    raise TypeError(
        f"temperature must be a float or torch.Tensor, got {type(temperature).__name__}"
    )


def _encode_temperatures(
    temperature: Any,
    *,
    num_valid: int,
    device: Any,
) -> tuple[Any, bool | None]:
    import torch
    from invariant_kernel.integrations.transformers._chunked_output_base import fp32_bits

    _validate_positive_temperature(temperature)
    if temperature is None:
        ones = torch.ones((num_valid,), device=device, dtype=torch.float32)
        return fp32_bits(ones), True
    if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
        t_val = float(temperature)
        filled = torch.full((num_valid,), t_val, device=device, dtype=torch.float32)
        return fp32_bits(filled), (t_val == 1.0)
    if isinstance(temperature, torch.Tensor):
        if temperature.dtype is torch.int32:
            if temperature.numel() != num_valid:
                raise ValueError(
                    f"int32 fp32_bits temperature tensor length ({temperature.numel()}) "
                    f"must match valid scored token count ({num_valid})"
                )
            return temperature.to(device=device).reshape(-1), None
        temp_fp32 = temperature.to(device=device, dtype=torch.float32).reshape(-1)
        if temp_fp32.numel() == 1 and num_valid != 1:
            temp_fp32 = temp_fp32.expand(num_valid).contiguous()
        elif temp_fp32.numel() != num_valid:
            raise ValueError(
                f"temperature tensor length ({temp_fp32.numel()}) must be 1 or match "
                f"valid scored token count ({num_valid})"
            )
        return fp32_bits(temp_fp32.contiguous()), None
    raise TypeError(
        f"temperature must be a float or torch.Tensor, got {type(temperature).__name__}"
    )


def compute_token_logprobs(
    model: Any,
    input_ids: Any,
    *,
    target_ids: Any | None = None,
    indices: Any | None = None,
    attention_mask: Any | None = None,
    position_ids: Any | None = None,
    cu_seqlens: Any | None = None,
    temperature: Any = 1.0,
    calculate_entropy: bool = False,
    chunk_size: int = 1024,
    vocabulary_mask: Any | None = None,
    fused_aux_metrics: bool = True,
    **forward_kwargs: Any,
) -> Any:
    """Compute bounded-memory 0-ULP token log-probabilities matching vLLM rollout bit-for-bit.

    Routes through the model's installed chunked LM-head scoring hook so
    full ``[B, S, V]`` logits are never materialized in HBM, vLLM's fixed-split
    ``selected_logprobs`` reduction order and FP32 temperature scaling are
    matched at ``0-ULP``, and ``.backward()`` runs through the SM100 online VJP.

    Calling modes:
    1. **Explicit ``indices`` + ``target_ids``** (e.g. rollout response verification):
       scores flat hidden-row ``indices`` ``[N]`` against ``target_ids`` ``[N]`` and
       returns ``[N]`` log-probs.
    2. **Default autoregressive next-token scoring (``target_ids=None, indices=None``)**:
       - Dense ``input_ids`` ``[B, S]`` (or ``[S]``): scores positions ``0..S-2``
         against ``input_ids[..., 1:S]`` and returns ``[B, S-1]`` (or ``[S-1]``),
         zeroing right-padded slots when ``attention_mask`` is provided.
       - Packed ``input_ids`` ``[1, T]`` (or ``[T]``) with ``cu_seqlens``: scores
         within-document next-token pairs ``(t -> t+1)`` without crossing document
         boundaries and returns flat ``1D`` ``[sum(L_i - 1)]`` log-probs.
    3. **Aligned ``target_ids`` (``indices=None, target_ids!=None``)**:
       accepts ``target_ids`` shaped ``[B, S]`` (or ``[B, S-1]``), ignoring negative
       labels (such as ``-100``) and right-padded positions, and scatters valid
       log-probs back to ``target_ids.shape``.

    Returns:
        ``log_probs`` (:class:`torch.Tensor`) when ``calculate_entropy=False``,
        or ``(log_probs, entropy)`` when ``calculate_entropy=True``.

    On SM100 (Qwen3.5, Qwen3.8 / Qwen4-35B, GLM-5.3, DeepSeek-V4.1) a request for entropy stays on the fused
    selected-logprob head: FP32 entropy of the distribution the log-probability uses.
    ``fused_aux_metrics=False`` computes it on the chunked route instead, from BF16-tempered
    logits in BF16; the two agree only to BF16 precision, and the log-probabilities are the
    same bits either way. Qwen3.8 / Qwen4-35B take the fused head only when every temperature
    of the call is exactly ``1``, so a row's entropy there also depends on the other rows'
    temperatures unless ``fused_aux_metrics=False``.
    """
    import torch

    if not isinstance(input_ids, torch.Tensor):
        raise TypeError(f"input_ids must be a torch.Tensor, got {type(input_ids).__name__}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    _validate_positive_temperature(temperature)

    profile = getattr(model, "_invariant_kernel_profile", None) or resolve_model_profile(model)
    scoring_kwarg, result_key, _ = _SCORING_DISPATCH[profile]
    installed_attr = f"_{'qwen38' if profile == 'qwen4_35b' else profile}_chunked_output_installed"
    if not getattr(model, installed_attr, False):
        raise RuntimeError(
            f"Model ({profile}) does not have invariant chunked output hooks installed. "
            "Call apply_invariant_kernel(model) / apply_invariant_kernel_to_veomni(model) "
            "or load via AutoInvariantModelForCausalLM.from_pretrained(...) first."
        )

    squeeze_1d = input_ids.ndim == 1
    ids_2d = input_ids.unsqueeze(0) if squeeze_1d else input_ids
    if ids_2d.ndim != 2:
        raise ValueError(f"input_ids must be 1D or 2D, got shape {tuple(input_ids.shape)}")
    batch_size, seq_len = int(ids_2d.shape[0]), int(ids_2d.shape[1])
    device = ids_2d.device

    call_kwargs: dict[str, Any] = dict(forward_kwargs)
    is_veomni = _detect_model_backend(model, "auto") == "veomni"

    lengths_from_cu: list[int] | None = None
    if cu_seqlens is not None:
        if batch_size != 1:
            raise ValueError(
                f"Packed cu_seqlens requires batch_size == 1 (or 1D input_ids), got {tuple(input_ids.shape)}"
            )
        if attention_mask is not None:
            raise ValueError("Pass either cu_seqlens (packed) or attention_mask (padded), not both.")
        cu_t = (
            cu_seqlens.to(device=device, dtype=torch.int32).reshape(-1)
            if isinstance(cu_seqlens, torch.Tensor)
            else torch.tensor(list(cu_seqlens), device=device, dtype=torch.int32)
        )
        cu_cpu = [int(v) for v in cu_t.detach().cpu().tolist()]
        if len(cu_cpu) < 2 or cu_cpu[0] != 0 or cu_cpu[-1] != seq_len:
            raise ValueError(
                f"cu_seqlens must start at 0 and end at T={seq_len}, got {cu_cpu[:4]}..{cu_cpu[-2:]}"
            )
        lengths_from_cu = [cu_cpu[i + 1] - cu_cpu[i] for i in range(len(cu_cpu) - 1)]
        if any(length <= 0 for length in lengths_from_cu):
            raise ValueError(f"cu_seqlens document lengths must be > 0, got {lengths_from_cu}")
        if position_ids is None:
            position_ids = torch.cat(
                [torch.arange(length, device=device, dtype=torch.long) for length in lengths_from_cu],
                dim=0,
            ).unsqueeze(0)
        if is_veomni:
            max_doc = max(lengths_from_cu)
            call_kwargs.setdefault("cu_seq_lens_q", cu_t)
            call_kwargs.setdefault("cu_seq_lens_k", cu_t)
            call_kwargs.setdefault("max_length_q", max_doc)
            call_kwargs.setdefault("max_length_k", max_doc)

    if position_ids is None:
        position_ids = (
            torch.arange(seq_len, device=device, dtype=torch.long)
            .unsqueeze(0)
            .expand(batch_size, seq_len)
            .contiguous()
        )
    elif position_ids.ndim == 1:
        position_ids = position_ids.unsqueeze(0)

    mask_2d: Any | None = None
    if attention_mask is not None:
        mask_2d = attention_mask.unsqueeze(0) if attention_mask.ndim == 1 else attention_mask
        if tuple(mask_2d.shape) != (batch_size, seq_len):
            raise ValueError(
                f"attention_mask shape {tuple(attention_mask.shape)} does not match input_ids {tuple(ids_2d.shape)}"
            )

    scatter_shape: tuple[int, ...] | None = None
    scatter_positions: Any | None = None
    pre_filter_count: int | None = None

    if indices is not None:
        if target_ids is None:
            raise ValueError("target_ids is required when explicit indices are provided.")
        orig_target_shape = tuple(target_ids.shape) if hasattr(target_ids, "shape") else None
        flat_indices_all = indices.to(device=device, dtype=torch.long).reshape(-1).contiguous()
        flat_labels_all = target_ids.to(device=device, dtype=torch.long).reshape(-1).contiguous()
        if flat_indices_all.numel() != flat_labels_all.numel():
            raise ValueError(
                f"indices length ({flat_indices_all.numel()}) must match target_ids length ({flat_labels_all.numel()})"
            )
        total_rows = batch_size * seq_len
        if flat_indices_all.numel() > 0 and bool(
            ((flat_indices_all < 0) | (flat_indices_all >= total_rows)).any().item()
        ):
            raise ValueError(
                f"indices out of bounds for flattened input_ids rows [0, {total_rows})"
            )
        pre_filter_count = int(flat_labels_all.numel())
        valid = flat_labels_all >= 0
        if bool(torch.all(valid).item()):
            flat_indices = flat_indices_all
            flat_labels = flat_labels_all
            if orig_target_shape is not None and len(orig_target_shape) != 1:
                scatter_shape = orig_target_shape
        else:
            scatter_positions = torch.nonzero(valid, as_tuple=False).reshape(-1)
            if scatter_positions.numel() == 0:
                raise ValueError("target_ids contains zero valid (>= 0) tokens to score")
            flat_indices = flat_indices_all.index_select(0, scatter_positions).contiguous()
            flat_labels = flat_labels_all.index_select(0, scatter_positions).contiguous()
            scatter_shape = (
                orig_target_shape
                if orig_target_shape
                else (int(flat_labels_all.numel()),)
            )
    elif target_ids is None:
        if lengths_from_cu is not None:
            idx_parts: list[Any] = []
            lbl_parts: list[Any] = []
            offset = 0
            for doc_len in lengths_from_cu:
                if doc_len >= 2:
                    idx_parts.append(
                        torch.arange(offset, offset + doc_len - 1, device=device, dtype=torch.long)
                    )
                    lbl_parts.append(ids_2d[0, offset + 1 : offset + doc_len].to(torch.long))
                offset += doc_len
            if not idx_parts:
                raise ValueError("Packed cu_seqlens next-token scoring requires at least one doc with length >= 2")
            flat_indices = torch.cat(idx_parts, dim=0).contiguous()
            flat_labels = torch.cat(lbl_parts, dim=0).contiguous()
        else:
            if seq_len < 2:
                raise ValueError(
                    f"Next-token logprob scoring without target_ids requires seq_len >= 2, got {seq_len}"
                )
            row_offsets = (
                torch.arange(batch_size, device=device, dtype=torch.long).unsqueeze(1) * seq_len
            )
            col_grid = torch.arange(seq_len - 1, device=device, dtype=torch.long).unsqueeze(0)
            candidate_indices = (row_offsets + col_grid).reshape(-1)
            candidate_labels = ids_2d[:, 1:].to(torch.long).reshape(-1)
            out_2d_shape = (batch_size, seq_len - 1)
            if mask_2d is None:
                flat_indices = candidate_indices.contiguous()
                flat_labels = candidate_labels.contiguous()
                scatter_shape = (seq_len - 1,) if squeeze_1d else out_2d_shape
            else:
                valid_next = (mask_2d[:, :-1].bool() & mask_2d[:, 1:].bool()).reshape(-1)
                scatter_positions = torch.nonzero(valid_next, as_tuple=False).reshape(-1)
                if scatter_positions.numel() == 0:
                    raise ValueError("attention_mask has zero valid next-token pairs to score")
                flat_indices = candidate_indices.index_select(0, scatter_positions).contiguous()
                flat_labels = candidate_labels.index_select(0, scatter_positions).contiguous()
                scatter_shape = (seq_len - 1,) if squeeze_1d else out_2d_shape
    else:
        tgt = target_ids.unsqueeze(0) if (squeeze_1d and target_ids.ndim == 1) else target_ids
        orig_target_shape = tuple(target_ids.shape)
        if tuple(tgt.shape) == (batch_size, seq_len - 1) and seq_len >= 2:
            row_offsets = (
                torch.arange(batch_size, device=device, dtype=torch.long).unsqueeze(1) * seq_len
            )
            col_grid = torch.arange(seq_len - 1, device=device, dtype=torch.long).unsqueeze(0)
            candidate_indices = (row_offsets + col_grid).reshape(-1)
            candidate_labels = tgt.to(device=device, dtype=torch.long).reshape(-1)
            valid = candidate_labels >= 0
            if mask_2d is not None:
                valid = valid & (mask_2d[:, :-1].bool() & mask_2d[:, 1:].bool()).reshape(-1)
        elif tuple(tgt.shape) == (batch_size, seq_len):
            candidate_indices = torch.arange(batch_size * seq_len, device=device, dtype=torch.long)
            candidate_labels = tgt.to(device=device, dtype=torch.long).reshape(-1)
            valid = candidate_labels >= 0
            if mask_2d is not None:
                valid = valid & mask_2d.bool().reshape(-1)
        else:
            raise ValueError(
                f"target_ids shape {orig_target_shape} must match input_ids {tuple(input_ids.shape)} "
                f"or shifted next-token shape ({batch_size}, {seq_len - 1}) when indices=None"
            )
        pre_filter_count = int(candidate_labels.numel())
        if bool(torch.all(valid).item()):
            flat_indices = candidate_indices.contiguous()
            flat_labels = candidate_labels.contiguous()
            scatter_shape = orig_target_shape
        else:
            scatter_positions = torch.nonzero(valid, as_tuple=False).reshape(-1)
            if scatter_positions.numel() == 0:
                raise ValueError("target_ids / attention_mask contains zero valid (>= 0) tokens to score")
            flat_indices = candidate_indices.index_select(0, scatter_positions).contiguous()
            flat_labels = candidate_labels.index_select(0, scatter_positions).contiguous()
            scatter_shape = orig_target_shape

    vocab_limit = int(model.lm_head.weight.shape[0]) if hasattr(model, "lm_head") else None
    if vocab_limit is not None and flat_labels.numel() > 0 and bool((flat_labels >= vocab_limit).any().item()):
        raise ValueError(f"target_ids contains token ID >= vocab_size ({vocab_limit})")

    num_valid = int(flat_indices.numel())
    effective_temperature = temperature
    if (
        scatter_positions is not None
        and pre_filter_count is not None
        and isinstance(temperature, torch.Tensor)
        and temperature.numel() == pre_filter_count
        and temperature.numel() != num_valid
    ):
        effective_temperature = temperature.to(device=device).reshape(-1).index_select(
            0, scatter_positions
        )
    temps_encoded, temp_is_one = _encode_temperatures(
        effective_temperature,
        num_valid=num_valid,
        device=device,
    )
    req = _build_scoring_request(
        profile,
        model=model,
        indices=flat_indices,
        labels=flat_labels,
        temperatures_encoded=temps_encoded,
        temperature_is_one=temp_is_one,
        calculate_entropy=bool(calculate_entropy),
        chunk_size=int(chunk_size),
        vocabulary_mask=vocabulary_mask,
        fused_aux_metrics=bool(fused_aux_metrics),
    )

    call_kwargs["input_ids"] = ids_2d
    call_kwargs["position_ids"] = position_ids
    if mask_2d is not None:
        call_kwargs["attention_mask"] = mask_2d
    elif not is_veomni and cu_seqlens is None and profile in ("glm5", "inkling2", "deepseek_v41"):
        call_kwargs.setdefault(
            "attention_mask",
            torch.ones((batch_size, seq_len), dtype=torch.long, device=device),
        )
    call_kwargs[scoring_kwarg] = req

    raw_out = model(**call_kwargs)
    scores = raw_out[result_key]
    log_probs = scores["log_probs"]
    entropy = scores.get("entropy")

    if scatter_shape is not None:
        total_out = 1
        for dim in scatter_shape:
            total_out *= dim
        if scatter_positions is not None:
            full_lp = log_probs.new_zeros((total_out,))
            full_lp = full_lp.index_copy(0, scatter_positions, log_probs)
            log_probs = full_lp.view(*scatter_shape)
            if entropy is not None:
                full_ent = entropy.new_zeros((total_out,))
                full_ent = full_ent.index_copy(0, scatter_positions, entropy)
                entropy = full_ent.view(*scatter_shape)
        else:
            log_probs = log_probs.view(*scatter_shape)
            if entropy is not None:
                entropy = entropy.view(*scatter_shape)

    if calculate_entropy:
        if entropy is None:
            raise RuntimeError(f"{profile} chunked scoring did not return entropy when requested")
        return log_probs, entropy
    return log_probs


__all__ = [
    "AutoInvariantModelForCausalLM",
    "AutoInvariantModelForConditionalGeneration",
    "VALID_MODEL_PROFILES",
    "apply_invariant_kernel",
    "apply_invariant_kernel_to_deepseek_v41",
    "apply_invariant_kernel_to_gemma4",
    "apply_invariant_kernel_to_glm5",
    "apply_invariant_kernel_to_inkling2",
    "apply_invariant_kernel_to_qwen35",
    "apply_invariant_kernel_to_qwen38",
    "apply_invariant_kernel_to_qwen4_35b",
    "compute_token_logprobs",
    "prepare_invariant_hf_load",
]
