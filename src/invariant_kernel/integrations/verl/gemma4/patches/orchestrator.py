# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Patch orchestration for Gemma4 fully-sync veRL integration."""

import os

from invariant_kernel.integrations.transformers.gemma4.attention import prepare_gemma4_attention_backend
from invariant_kernel.integrations.verl._common import (
    patch_verl_padding_without_flash_attn,
    patch_verl_vllm_reserved_ports,
)
from invariant_kernel.integrations.verl.vllm_compat import (
    install_verl_vllm_fused_moe_compatibility,
)
from invariant_kernel.integrations.verl.gemma4.patches.common import (
    _enable_gemma4_invariant_route_flags,
    _route_flag,
)
from invariant_kernel.integrations.verl.gemma4.patches.fsdp import (
    _patch_dtensor_full_tensor_nccl_fallback,
    _patch_verl_fsdp_build_module,
)
from invariant_kernel.integrations.verl.gemma4.patches.media import (
    _patch_verl_extract_multi_modal_inputs,
    _patch_verl_gemma4_processor_support,
    _patch_verl_image_loading_fallback,
)
from invariant_kernel.integrations.verl.gemma4.patches.multimodal_prompt import (
    _patch_verl_gemma4_vllm_multimodal_prompt,
)
from invariant_kernel.integrations.verl.gemma4.patches.vllm import (
    _patch_verl_vllm_gemma4_hf_overrides,
    _patch_verl_vllm_gemma4_invariant_compilation,
)


def _prepare_gemma4_training_attention_backend() -> None:
    prepare_gemma4_attention_backend("triton_gqa")
    if not _route_flag("require_invariant_attention"):
        return

    from invariant_kernel.integrations.transformers.gemma4.invariant_attention import (
        gemma4_invariant_frontier_attention,
        register_gemma4_invariant_frontier_attention,
    )
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    backend = register_gemma4_invariant_frontier_attention()
    if ALL_ATTENTION_FUNCTIONS[backend] is not gemma4_invariant_frontier_attention:
        raise RuntimeError(
            "Gemma 4 invariant training attention registry did not retain the "
            "required frontier provider"
        )
    print(
        "Configured Gemma4 training attention registry: "
        "triton_gqa=gemma4_invariant_frontier_attention",
        flush=True,
    )


def apply_gemma4_verl_patches() -> None:
    # Set upstream vLLM engine identity and enable all Python-level Gemma 4 route flags.
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    os.environ["VLLM_PLUGINS"] = "invariant_kernel"
    _enable_gemma4_invariant_route_flags()

    install_verl_vllm_fused_moe_compatibility()
    _prepare_gemma4_training_attention_backend()
    _patch_dtensor_full_tensor_nccl_fallback()
    _patch_verl_image_loading_fallback()
    _patch_verl_gemma4_processor_support()
    patch_verl_padding_without_flash_attn()
    _patch_verl_extract_multi_modal_inputs()
    from .output import _patch_verl_gemma4_chunked_output
    _patch_verl_gemma4_chunked_output()
    from .performance import _patch_verl_gemma4_performance
    _patch_verl_gemma4_performance()
    _patch_verl_gemma4_vllm_multimodal_prompt()
    _patch_verl_fsdp_build_module()
    patch_verl_vllm_reserved_ports()
    _patch_verl_vllm_gemma4_hf_overrides()
    _patch_verl_vllm_gemma4_invariant_compilation()


__all__ = ["apply_gemma4_verl_patches"]
