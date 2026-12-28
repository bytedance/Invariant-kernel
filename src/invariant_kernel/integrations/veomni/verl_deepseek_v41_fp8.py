# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""VeRL ``external_lib`` entrypoint for DeepSeek-V4.1 pure-VeOmni Pure-FP8 W8A8 0-ULP training."""

from invariant_kernel.integrations.veomni.deepseek_v41 import (
    apply_deepseek_v41_veomni_verl_patches,
)

apply_deepseek_v41_veomni_verl_patches(fp8_w8a8=True)
