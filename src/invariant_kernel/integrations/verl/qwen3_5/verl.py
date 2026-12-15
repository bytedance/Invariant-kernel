# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""VeRL ``external_lib`` entry point for Qwen3.5-35B-A3B."""

from invariant_kernel.integrations.verl.qwen3_5.patches.orchestrator import (
    apply_qwen35_verl_patches,
)


apply_qwen35_verl_patches()


__all__ = ["apply_qwen35_verl_patches"]

