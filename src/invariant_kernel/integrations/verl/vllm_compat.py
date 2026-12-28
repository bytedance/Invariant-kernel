# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Narrow compatibility seams between the pinned VeRL and vLLM releases."""

from __future__ import annotations


def install_verl_vllm_fused_moe_compatibility() -> bool:
    """Expose vLLM 0.28's MoE runner under VeRL's legacy type import.

    The pinned VeRL imports ``FusedMoE`` solely for ``isinstance`` checks in
    optional FP8 refit helpers. vLLM 0.28 replaced that monolithic class with
    ``MoERunner`` but kept the import module. Supplying the new runner type is
    sufficient for BF16 and preserves the intended checks if FP8 is inspected.
    """
    from vllm.model_executor.layers.fused_moe import layer

    if hasattr(layer, "FusedMoE"):
        return False
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
        MoERunner,
    )

    layer.FusedMoE = MoERunner
    return True


def install_verl_vllm_deepseek_v41_compatibility(*, fp8_w8a8: bool = False) -> dict[str, bool]:
    """Install DeepSeek-V4.1 VeRL <-> vLLM tokenizer, processor, and runtime seams."""
    from invariant_kernel.integrations.verl.deepseek_v41.compat import (
        patch_verl_deepseek_v41_hf_processor,
        patch_verl_deepseek_v41_hf_tokenizer,
        patch_verl_deepseek_v41_vllm_runtime,
    )

    fused_moe_patched = False
    try:
        fused_moe_patched = install_verl_vllm_fused_moe_compatibility()
    except ModuleNotFoundError:
        pass

    return {
        "fused_moe_compat": fused_moe_patched,
        "hf_tokenizer_patched": patch_verl_deepseek_v41_hf_tokenizer(),
        "hf_processor_patched": patch_verl_deepseek_v41_hf_processor(),
        "vllm_runtime_patched": patch_verl_deepseek_v41_vllm_runtime(fp8_w8a8=fp8_w8a8),
    }


__all__ = [
    "install_verl_vllm_deepseek_v41_compatibility",
    "install_verl_vllm_fused_moe_compatibility",
]

