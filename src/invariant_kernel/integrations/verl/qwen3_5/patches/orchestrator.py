# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Apply the complete Qwen3.5 VeRL actor/reference/rollout contract."""

from __future__ import annotations

import os

from invariant_kernel.integrations.verl._common import (
    patch_verl_padding_without_flash_attn,
    patch_verl_vllm_reserved_ports,
)
from invariant_kernel.integrations.transformers.qwen3_5.invariant_logprob import (
    install_qwen35_invariant_logprobs,
)
from invariant_kernel.integrations.verl.vllm_compat import (
    install_verl_vllm_fused_moe_compatibility,
)
from .fsdp import _patch_verl_qwen35_fsdp_build_module
from .output_policy import _patch_verl_qwen35_output_policy
from .vllm import _patch_verl_vllm_qwen35_invariant_runtime


def apply_qwen35_verl_patches() -> None:
    # Set upstream vLLM engine identity in every Ray worker before model state builds.
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    os.environ["VLLM_PLUGINS"] = "invariant_kernel"
    install_verl_vllm_fused_moe_compatibility()
    patch_verl_padding_without_flash_attn()
    install_qwen35_invariant_logprobs(strict=True)
    _patch_verl_qwen35_output_policy()
    _patch_verl_qwen35_fsdp_build_module()
    patch_verl_vllm_reserved_ports()
    _patch_verl_vllm_qwen35_invariant_runtime()


__all__ = ["apply_qwen35_verl_patches"]
