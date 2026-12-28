# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""VeRL ``external_lib`` entrypoint for Inkling-2 pure-VeOmni BF16 0-ULP training."""

from invariant_kernel.integrations.veomni.inkling2 import (
    apply_inkling2_veomni_verl_patches,
)

apply_inkling2_veomni_verl_patches(fp8_w8a8=False)
