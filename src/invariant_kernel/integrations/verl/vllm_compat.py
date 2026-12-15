# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Narrow compatibility seams between the pinned VeRL and vLLM releases."""

from __future__ import annotations


def install_verl_vllm_fused_moe_compatibility() -> bool:
    """Expose pinned vLLM's MoE runner under VeRL's legacy type import.

    The pinned VeRL imports ``FusedMoE`` solely for ``isinstance`` checks in
    optional FP8 refit helpers. Pinned vLLM (0.32.0) replaced that monolithic class with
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


__all__ = ["install_verl_vllm_fused_moe_compatibility"]

