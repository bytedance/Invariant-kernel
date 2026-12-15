# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""vLLM general-plugin entry point.

The model class is registered lazily so plugin discovery does not import Torch
or initialize CUDA in controller processes.
"""

from __future__ import annotations

from os import PathLike
from typing import Any

from .compilation import install_gemma4_inductor_compatibility
from .rope_alignment import register_training_aligned_rope


def verify_runtime_manifest(
    manifest_path: str | PathLike[str],
    report_dir: str | PathLike[str] | None = None,
) -> dict[str, Any]:
    """Explicitly verify a frozen runtime manifest without relying on environment variables."""
    from invariant_kernel.runtime_validation import verify_runtime

    return verify_runtime(manifest_path, report_dir=report_dir)


MODELS = {
    "Gemma4ForCausalLM": (
        "invariant_kernel.integrations.vllm.gemma4.modeling_text:"
        "Gemma4ForCausalLM"
    ),
    "Gemma4ForConditionalGeneration": (
        "invariant_kernel.integrations.vllm.gemma4.modeling:"
        "Gemma4ForConditionalGeneration"
    ),
}

QWEN35_MODELS = {
    "Qwen3_5MoeForCausalLM": (
        "invariant_kernel.integrations.vllm.qwen3_5.modeling:"
        "Qwen3_5MoeForCausalLM"
    ),
    "Qwen3_5MoeForConditionalGeneration": (
        "invariant_kernel.integrations.vllm.qwen3_5.modeling:"
        "Qwen3_5MoeForConditionalGeneration"
    ),
}

GLM5_MODELS = {
    "GlmMoeDsaForCausalLM": (
        "invariant_kernel.integrations.vllm.glm5.modeling:"
        "GlmMoeDsaForCausalLM"
    ),
}

def register(*, native_model_provider: bool = False) -> None:
    """Register only the explicitly enabled invariant candidate.

    General plugins are discovered even for untouched/default vLLM runs.  A
    no-op here is therefore intentional: without batch-invariant mode, public
    vLLM keeps ownership of both Gemma 4 and Qwen3.5 architecture names and
    cannot enter a split-QKV/non-invariant hybrid.
    """
    if not isinstance(native_model_provider, bool):
        raise RuntimeError(
            f"native_model_provider must be a bool, got {native_model_provider!r}"
        )
    import vllm as vllm_pkg
    import vllm.envs as envs

    if not envs.VLLM_BATCH_INVARIANT:
        return

    # The production candidate also installed a general vLLM RoPE-alignment
    # plugin.  Keep that arithmetic contract inside this single public plugin
    # so the native vLLM batch-invariant switch selects one complete candidate.
    register_training_aligned_rope()
    # Install before vLLM creates Inductor's standalone-compile state.  Doing
    # this from the model constructor is too late: Torch has already captured
    # the default HOP fallback decision for the serializable artifact path.
    install_gemma4_inductor_compatibility()

    if native_model_provider:
        from .gemma4.attention_provider import (
            register_native_gemma4_attention_provider,
        )
        from .gemma4.operator_providers import (
            register_native_gemma4_operator_providers,
        )
        from .gemma4.mm_provider import register_native_gemma4_mm_provider

        register_native_gemma4_attention_provider()
        register_native_gemma4_operator_providers()
        register_native_gemma4_mm_provider()
        return

    from vllm import ModelRegistry

    for architecture, model_class in MODELS.items():
        ModelRegistry.register_model(architecture, model_class)
    # Use native Mamba align allocation/scheduling. C64 is an arithmetic
    # boundary, not a request to force fine-grained prefix snapshots.
    from .qwen3_5.prefix_cache import set_materialized_prefill

    set_materialized_prefill(False)
    if getattr(vllm_pkg, "__path__", None) is not None:
        # The scheduler runs in the engine-core process, which loads this
        # plugin too. See qwen3_5.partial_tail for the async re-registration.
        from .qwen3_5.partial_tail import install_partial_tail_registration_guard

        install_partial_tail_registration_guard()
        # vLLM's unconditional Qwen warmup targets stock fused projection and
        # post-conv kernels.  The invariant model owns neither route, and its
        # three-state CPR pages are not its two-state warmup ABI. Guard only
        # this architecture by model_type.
        from vllm.model_executor.warmup import kernel_warmup

        original_qwen_warmup = kernel_warmup.qwen_triton_warmup
        if not getattr(original_qwen_warmup, "_qwen35_invariant_guard", False):
            def guarded_qwen_warmup(runner, model_config):
                text = getattr(model_config, "hf_text_config", None)
                if getattr(text, "model_type", None) == "qwen3_5_moe_text":
                    return None
                return original_qwen_warmup(runner, model_config)

            guarded_qwen_warmup._qwen35_invariant_guard = True
            kernel_warmup.qwen_triton_warmup = guarded_qwen_warmup
        from .glm5.config import install_glm5_vllm_config

        install_glm5_vllm_config()
    for architecture, model_class in QWEN35_MODELS.items():
        ModelRegistry.register_model(architecture, model_class)
    for architecture, model_class in GLM5_MODELS.items():
        ModelRegistry.register_model(architecture, model_class)


__all__ = ["GLM5_MODELS", "MODELS", "QWEN35_MODELS", "register"]
