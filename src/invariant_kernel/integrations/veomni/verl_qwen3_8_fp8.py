# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""VeRL ``external_lib`` entrypoint for Qwen3.8-Flash-Next VeOmni FP8 W8A8 0-ULP training."""

from __future__ import annotations

from invariant_kernel.integrations.veomni.qwen3_8 import (
    apply_qwen38_veomni_verl_patches,
)

apply_qwen38_veomni_verl_patches(fp8_w8a8=True)
