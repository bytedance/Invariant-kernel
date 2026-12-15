# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Hugging Face Transformers frontend for the Qwen3.5-35B invariant candidate."""

from .invariant_vision import install_qwen35_vllm_vision_frontend
from .modeling import (
    install_qwen35_hf_forward,
    load_qwen35_hf_forward_model,
    load_qwen35_hf_multimodal_forward_model,
    prepare_qwen35_hf_load,
    prepare_qwen35_hf_multimodal_load,
    preserve_qwen35_a_log_across_module_to,
)

__all__ = [
    "install_qwen35_hf_forward",
    "install_qwen35_vllm_vision_frontend",
    "load_qwen35_hf_forward_model",
    "load_qwen35_hf_multimodal_forward_model",
    "prepare_qwen35_hf_load",
    "prepare_qwen35_hf_multimodal_load",
    "preserve_qwen35_a_log_across_module_to",
]
