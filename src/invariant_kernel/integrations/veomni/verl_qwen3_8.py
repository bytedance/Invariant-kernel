# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""VeRL external_lib module for Qwen3.8-Flash-Next invariant ``model_engine: veomni`` RL."""

from __future__ import annotations

from invariant_kernel.integrations.veomni.qwen3_8 import (
    apply_qwen38_veomni_verl_patches,
)

apply_qwen38_veomni_verl_patches()
