# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""vLLM general-plugin entry point.

The model class is registered lazily so plugin discovery does not import Torch
or initialize CUDA in controller processes.
"""

from __future__ import annotations

from os import PathLike
from typing import Any

from .compilation import (
    install_breakable_cudagraph_guard,
    install_gemma4_inductor_compatibility,
)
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

INKLING2_MODELS = {
    "Inkling2ForConditionalGeneration": (
        "invariant_kernel.integrations.vllm.inkling2.modeling:"
        "Inkling2ForConditionalGeneration"
    ),
    "Inkling2ForCausalLM": (
        "invariant_kernel.integrations.vllm.inkling2.modeling:"
        "Inkling2ForCausalLM"
    ),
}

DEEPSEEK_V41_MODELS = {
    "DeepseekV41ForCausalLM": (
        "invariant_kernel.integrations.vllm.deepseek_v41.modeling:"
        "DeepseekV41ForCausalLM"
    ),
    "DeepseekV41ForConditionalGeneration": (
        "invariant_kernel.integrations.vllm.deepseek_v41.modeling:"
        "DeepseekV41ForConditionalGeneration"
    ),
}

def _is_invariant_gemma4_or_qwen35_vllm_config(vllm_config: object) -> bool:
    model_cfg = getattr(vllm_config, "model_config", None)
    if model_cfg is None:
        return False
    archs = set(getattr(model_cfg, "architectures", None) or ())
    text_cfg = getattr(model_cfg, "hf_text_config", None)
    archs.update(getattr(text_cfg, "architectures", None) or ())
    if archs & (set(MODELS) | set(QWEN35_MODELS)):
        return True
    model_type = getattr(text_cfg, "model_type", None) or getattr(
        getattr(model_cfg, "hf_config", None), "model_type", None
    )
    return model_type in ("qwen3_5_moe", "qwen3_5_moe_text", "gemma4", "gemma4_text")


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
    # Prevent vLLM >= 0.35 from auto-enabling breakable CUDA graphs and
    # silently clobbering compilation_config.mode = CompilationMode.NONE on
    # VLLM_BATCH_INVARIANT=1 BF16 Gemma 4 / Qwen3.5 models.
    install_breakable_cudagraph_guard(
        _is_invariant_gemma4_or_qwen35_vllm_config,
        guard_marker="_gemma4_qwen35_mode3_guard",
    )
    from .reload_compat import install_layerwise_reload_clone_guard

    install_layerwise_reload_clone_guard()
    from .fp8_weights import install_fp8_sleep_discardable_patch

    install_fp8_sleep_discardable_patch()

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
        from .inkling2.config import install_inkling2_vllm_config

        install_inkling2_vllm_config()
        from .deepseek_v41.config import install_deepseek_v41_vllm_config

        install_deepseek_v41_vllm_config()
    for architecture, model_class in QWEN35_MODELS.items():
        ModelRegistry.register_model(architecture, model_class)
    for architecture, model_class in GLM5_MODELS.items():
        ModelRegistry.register_model(architecture, model_class)
    for architecture, model_class in INKLING2_MODELS.items():
        ModelRegistry.register_model(architecture, model_class)
    for architecture, model_class in DEEPSEEK_V41_MODELS.items():
        ModelRegistry.register_model(architecture, model_class)


__all__ = [
    "DEEPSEEK_V41_MODELS",
    "GLM5_MODELS",
    "INKLING2_MODELS",
    "MODELS",
    "QWEN35_MODELS",
    "register",
]
