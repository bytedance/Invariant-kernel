# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""vLLM batch-invariant 0-ULP integration for Inkling-2-Small.

Model classes (``Inkling2ForConditionalGeneration``, ``Inkling2ForCausalLM``)
stay lazily imported from :mod:`.modeling` so plugin discovery never imports
CUDA or registers ``torch.ops`` eagerly inside controller processes.
"""

from __future__ import annotations

from .config import (
    INKLING2_ARCHITECTURES,
    INKLING2_ATTN_SPLITTING_OP,
    INKLING2_FINAL_LOGIT_SOFTCAP,
    INKLING2_MODEL_TYPES,
    INKLING2_PADDED_VOCAB_SIZE,
    INKLING2_SCONV_SPLITTING_OP,
    INKLING2_SEQ_PARALLEL_PATHS,
    INKLING2_SPLITTING_OPS,
    INKLING2_V2_SAMPLER_CONFIG,
    INKLING2_V2_VOCAB_SIZE,
    Inkling2InvariantConfig,
    Inkling2V2SamplerConfig,
    inkling2_fp8_policy,
    install_inkling2_vllm_config,
    register_inkling2_v2_sampler_config,
    resolve_inkling2_layer_types,
    resolve_inkling2_text_config,
    resolve_inkling2_vision_config,
    resolve_inkling2_vocab_sizes,
    validate_inkling2_contract,
)

__all__ = [
    "INKLING2_ARCHITECTURES",
    "INKLING2_ATTN_SPLITTING_OP",
    "INKLING2_FINAL_LOGIT_SOFTCAP",
    "INKLING2_MODEL_TYPES",
    "INKLING2_PADDED_VOCAB_SIZE",
    "INKLING2_SCONV_SPLITTING_OP",
    "INKLING2_SEQ_PARALLEL_PATHS",
    "INKLING2_SPLITTING_OPS",
    "INKLING2_V2_SAMPLER_CONFIG",
    "INKLING2_V2_VOCAB_SIZE",
    "Inkling2InvariantConfig",
    "Inkling2V2SamplerConfig",
    "inkling2_fp8_policy",
    "install_inkling2_vllm_config",
    "register_inkling2_v2_sampler_config",
    "resolve_inkling2_layer_types",
    "resolve_inkling2_text_config",
    "resolve_inkling2_vision_config",
    "resolve_inkling2_vocab_sizes",
    "validate_inkling2_contract",
]
