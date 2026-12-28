# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Hugging Face Transformers runtime bridge normalizing ``qwen4_moe`` -> ``qwen4_exp``.

Upstream ``transformers`` (5.26+, PR #51678) defines native ``qwen4_moe`` with
identical forward arithmetic and weight keys to ``qwen4_exp``, but
``Qwen4MoeConfig`` does not inherit from ``Qwen4ExpConfig`` at runtime while
``vllm==0.35.0`` (``Qwen4ExpProcessingInfo.get_hf_config(Qwen4ExpConfig)``),
``veomni`` (``MODELING_REGISTRY["qwen4_exp"]``), and our ``Qwen4Exp*`` hooks
expect ``Qwen4Exp*`` types.  This module registers ``qwen4_moe{,_text,_vision}``
to ``Qwen4Moe*ConfigBridge`` (subclasses of ``Qwen4Exp*Config``) cleanly across
both ``transformers<5.26`` and ``transformers>=5.26`` without modifying
site-packages or ``provenance/``.
"""

from __future__ import annotations

from typing import Any

_INSTALLED = False


_MODEL_TYPE_ALIASES: dict[str, str] = {
    "qwen4_moe": "qwen4_exp",
    "qwen4_moe_text": "qwen4_exp_text",
    "qwen4_moe_vision": "qwen4_exp_vision",
}


def _rewrite_model_type(mapping: dict[str, Any]) -> dict[str, Any]:
    out = dict(mapping)
    raw_type = out.get("model_type")
    mapped = _MODEL_TYPE_ALIASES.get(raw_type) if isinstance(raw_type, str) else None
    if mapped is not None:
        out["model_type"] = mapped
        out.setdefault("_qwen4_original_model_type", raw_type)
    return out


def _normalize_qwen4_moe_dict(data: dict[str, Any]) -> dict[str, Any]:
    out = _rewrite_model_type(data)
    for sub_key in ("text_config", "vision_config"):
        sub_cfg = out.get(sub_key)
        if isinstance(sub_cfg, dict) and sub_cfg.get("model_type") in _MODEL_TYPE_ALIASES:
            out[sub_key] = _rewrite_model_type(sub_cfg)
    return out


def install_hf_qwen4_moe_bridge() -> bool:
    """Register ``qwen4_moe`` aliases in pinned Transformers registries (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return True

    try:
        from transformers.models.auto import (
            configuration_auto,
            image_processing_auto,
            modeling_auto,
            processing_auto,
            tokenization_auto,
            video_processing_auto,
        )
        from transformers.models.qwen4_exp.configuration_qwen4_exp import (
            Qwen4ExpConfig,
            Qwen4ExpTextConfig,
            Qwen4ExpVisionConfig,
        )
        from transformers.models.qwen4_exp.modeling_qwen4_exp import (
            Qwen4ExpForCausalLM,
            Qwen4ExpForConditionalGeneration,
            Qwen4ExpModel,
        )
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("transformers"):
            return False
        raise

    # Subclass configs normalize qwen4_moe{,_text,_vision} -> qwen4_exp{,_text,_vision}
    # so every downstream transformers/veomni/vllm check on "qwen4_exp" succeeds cleanly
    # while geometry resolution uses hidden_size/num_experts/num_attention_heads.
    class Qwen4MoeConfigBridge(Qwen4ExpConfig):
        model_type = "qwen4_exp"

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            normalized = _normalize_qwen4_moe_dict(kwargs)
            super().__init__(*args, **normalized)
            self.model_type = "qwen4_exp"
            if getattr(self, "text_config", None) is not None:
                self.text_config.model_type = "qwen4_exp_text"
            if getattr(self, "vision_config", None) is not None:
                self.vision_config.model_type = "qwen4_exp_vision"
                if not hasattr(self.vision_config, "deepstack_visual_indexes"):
                    self.vision_config.deepstack_visual_indexes = []

    class Qwen4MoeTextConfigBridge(Qwen4ExpTextConfig):
        model_type = "qwen4_exp_text"

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            normalized = _normalize_qwen4_moe_dict(kwargs)
            super().__init__(*args, **normalized)
            self.model_type = "qwen4_exp_text"

    class Qwen4MoeVisionConfigBridge(Qwen4ExpVisionConfig):
        model_type = "qwen4_exp_vision"

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            normalized = _normalize_qwen4_moe_dict(kwargs)
            super().__init__(*args, **normalized)
            self.model_type = "qwen4_exp_vision"

    cfg_map = configuration_auto.CONFIG_MAPPING
    for key, bridge_cls in (
        ("qwen4_moe", Qwen4MoeConfigBridge),
        ("qwen4_moe_text", Qwen4MoeTextConfigBridge),
        ("qwen4_moe_vision", Qwen4MoeVisionConfigBridge),
    ):
        try:
            cfg_map.register(key, bridge_cls, exist_ok=True)
        except TypeError:
            if key not in cfg_map:
                cfg_map.register(key, bridge_cls)

    # Register AutoModel mappings for both bridged config classes and base classes.
    for mapping, cfg_cls, model_cls in (
        (modeling_auto.MODEL_MAPPING, Qwen4MoeConfigBridge, Qwen4ExpModel),
        (
            modeling_auto.MODEL_FOR_CAUSAL_LM_MAPPING,
            Qwen4MoeTextConfigBridge,
            Qwen4ExpForCausalLM,
        ),
        (
            modeling_auto.MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING,
            Qwen4MoeConfigBridge,
            Qwen4ExpForConditionalGeneration,
        ),
    ):
        if cfg_cls not in mapping:
            mapping.register(cfg_cls, model_cls)

    if hasattr(modeling_auto, "MODEL_FOR_MULTIMODAL_LM_MAPPING"):
        mm_map = modeling_auto.MODEL_FOR_MULTIMODAL_LM_MAPPING
        if Qwen4MoeConfigBridge not in mm_map:
            mm_map.register(Qwen4MoeConfigBridge, Qwen4ExpForConditionalGeneration)

    # Mirror qwen4_exp entries in tokenizer / image / video / processor auto mappings.
    for auto_mod, mapping_attr in (
        (tokenization_auto, "TOKENIZER_MAPPING"),
        (image_processing_auto, "IMAGE_PROCESSOR_MAPPING"),
        (video_processing_auto, "VIDEO_PROCESSOR_MAPPING"),
        (processing_auto, "PROCESSOR_MAPPING"),
    ):
        mapping = getattr(auto_mod, mapping_attr, None)
        if mapping is None:
            continue
        extra = getattr(mapping, "_extra_content", None)
        if isinstance(extra, dict) and Qwen4MoeConfigBridge not in extra:
            qwen4_exp_val = mapping.get(Qwen4ExpConfig, None)
            if qwen4_exp_val is not None:
                extra[Qwen4MoeConfigBridge] = qwen4_exp_val

    # Weight conversion mapping (mirrors upstream transformers conversion_mapping.py).
    try:
        from transformers import conversion_mapping

        for attr_name in ("_MODEL_TO_CONVERSION_MAPPING", "_MODEL_TO_CONVERSION_PATTERN"):
            conv_map = getattr(conversion_mapping, attr_name, None)
            if isinstance(conv_map, dict) and "qwen4_moe_text" not in conv_map:
                conv_map["qwen4_moe_text"] = conv_map.get("qwen4_exp_text", "qwen4_exp_text")
    except Exception:
        pass

    _INSTALLED = True
    return True


__all__ = ["install_hf_qwen4_moe_bridge"]
