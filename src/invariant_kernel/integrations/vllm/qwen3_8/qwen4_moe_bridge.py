# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Zero-upgrade vLLM 0.35.0 runtime bridge for ``Qwen4MoeForConditionalGeneration``.

Mirrors upstream vLLM PR #71659 (``[Model] Add Qwen4 MoE``) at runtime so pinned
``vllm==0.35.0`` loads ``Qwen/Qwen4-35B-A3B`` via ``vllm.models.qwen4_exp`` with
zero edits to site-packages or ``provenance/sources.toml``.
"""

from __future__ import annotations

from invariant_kernel.integrations.transformers.qwen3_8.qwen4_moe_bridge import (
    install_hf_qwen4_moe_bridge,
)

_INSTALLED = False


def install_vllm_qwen4_moe_bridge() -> bool:
    """Register ``Qwen4Moe*`` architectures against ``vllm.models.qwen4_exp`` (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return True

    install_hf_qwen4_moe_bridge()

    try:
        from vllm import ModelRegistry
        from vllm.config import engram as vllm_engram
        from vllm.config import vllm as vllm_cfg_mod
        from vllm.model_executor.models import config as vllm_models_config
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("vllm"):
            return False
        raise

    # 1. ModelRegistry: map Qwen4Moe* -> vllm.models.qwen4_exp:Qwen4Exp* only when
    # absent (avoids colliding with future vLLM releases that register Qwen4Moe* natively).
    supported_archs = set(ModelRegistry.get_supported_archs())
    for arch, target in (
        (
            "Qwen4MoeForConditionalGeneration",
            "vllm.models.qwen4_exp:Qwen4ExpForConditionalGeneration",
        ),
        (
            "Qwen4MoeForCausalLM",
            "vllm.models.qwen4_exp:Qwen4ExpForCausalLM",
        ),
    ):
        if arch not in supported_archs:
            ModelRegistry.register_model(arch, target)

    # 2. MODELS_CONFIG_MAP (mirrors upstream PR #71659)
    models_cfg_map = getattr(vllm_models_config, "MODELS_CONFIG_MAP", None)
    if isinstance(models_cfg_map, dict):
        q4_exp_cfg = models_cfg_map.get("Qwen4ExpForConditionalGeneration")
        if q4_exp_cfg is not None:
            models_cfg_map.setdefault("Qwen4MoeForConditionalGeneration", q4_exp_cfg)
        q4_exp_lm_cfg = models_cfg_map.get("Qwen4ExpForCausalLM")
        if q4_exp_lm_cfg is not None:
            models_cfg_map.setdefault("Qwen4MoeForCausalLM", q4_exp_lm_cfg)

    # 3. Engram / PLE layer ID field registry (vLLM 0.32 uses _NGRAM_LAYER_FIELDS;
    # newer upstream uses _ENGRAM_LAYER_ID_FIELDS).
    for field_map_name in ("_NGRAM_LAYER_FIELDS", "_ENGRAM_LAYER_ID_FIELDS"):
        engram_fields = getattr(vllm_engram, field_map_name, None)
        if isinstance(engram_fields, dict):
            engram_fields.setdefault("Qwen4MoeForConditionalGeneration", "ple_layer_ids")
            engram_fields.setdefault("Qwen4MoeForCausalLM", "ple_layer_ids")

    # 4. Hybrid/engram architecture allow-lists in vllm.config.vllm (if present)
    for attr_name in dir(vllm_cfg_mod):
        obj = getattr(vllm_cfg_mod, attr_name, None)
        if isinstance(obj, set) and "Qwen4ExpForConditionalGeneration" in obj:
            obj.add("Qwen4MoeForConditionalGeneration")
        elif isinstance(obj, list) and "Qwen4ExpForConditionalGeneration" in obj:
            if "Qwen4MoeForConditionalGeneration" not in obj:
                obj.append("Qwen4MoeForConditionalGeneration")
        elif isinstance(obj, tuple) and "Qwen4ExpForConditionalGeneration" in obj:
            if "Qwen4MoeForConditionalGeneration" not in obj:
                setattr(
                    vllm_cfg_mod,
                    attr_name,
                    obj + ("Qwen4MoeForConditionalGeneration",),
                )

    # 5. Route Qwen4ExpModelState + MambaHybridModelState GPU buffers into the
    # CuMemAllocator ``runtime`` pool so level-2 sleep never zeroes
    # ``ngram_context_offsets`` ([-2, -1] -> [0, 0]) or ``num_accepted_tokens_gpu``
    # inside native (VLLM_BATCH_INVARIANT=0) or invariant vLLM workers.
    try:
        from vllm.models.qwen4_exp.nvidia import model_state as q4_ms_mod
    except Exception:
        q4_ms_mod = None
    if q4_ms_mod is not None:
        from invariant_kernel.integrations.vllm.gdn_v2_common import (
            patch_qwen4_model_state_runtime_sleep_pool,
        )

        patch_qwen4_model_state_runtime_sleep_pool(q4_ms_mod)

    _INSTALLED = True
    return True


__all__ = ["install_vllm_qwen4_moe_bridge"]
