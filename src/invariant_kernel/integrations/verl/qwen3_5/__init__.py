# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""VeRL/FSDP runtime patch entry points for Qwen3.5-35B."""


def apply_qwen35_verl_patches() -> None:
    from .patches.orchestrator import apply_qwen35_verl_patches as apply

    apply()


__all__ = ["apply_qwen35_verl_patches"]
