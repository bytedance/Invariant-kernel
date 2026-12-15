# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""vLLM 0.32.0 batch-invariant integration for GLM-5.3 (``GlmMoeDsaForCausalLM``)."""

from __future__ import annotations

from .config import (
    GLM5_INDEXER_SPLITTING_OP,
    GLM5_SPARSE_MLA_SPLITTING_OP,
    GLM5_SPLITTING_OPS,
    GlmMoeDsaInvariantConfig,
    compute_glm5_mla_scale,
    glm5_fp8_policy,
    install_glm5_vllm_config,
    resolve_glm5_layer_types,
    resolve_glm5_rope_theta,
    validate_glm5_contract,
)

__all__ = [
    "GLM5_INDEXER_SPLITTING_OP",
    "GLM5_SPARSE_MLA_SPLITTING_OP",
    "GLM5_SPLITTING_OPS",
    "GlmMoeDsaInvariantConfig",
    "compute_glm5_mla_scale",
    "glm5_fp8_policy",
    "install_glm5_vllm_config",
    "resolve_glm5_layer_types",
    "resolve_glm5_rope_theta",
    "validate_glm5_contract",
]
