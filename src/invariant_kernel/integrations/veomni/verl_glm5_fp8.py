# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""VeRL ``external_lib`` entrypoint for GLM-5.3 pure-VeOmni FP8 W8A8 0-ULP training."""

from invariant_kernel.integrations.veomni.glm5 import (
    apply_glm5_veomni_verl_patches,
)

apply_glm5_veomni_verl_patches(fp8_w8a8=True)
