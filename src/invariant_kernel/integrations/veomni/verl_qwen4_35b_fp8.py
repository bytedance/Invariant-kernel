# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""VeRL ``external_lib`` entrypoint for Qwen4-35B-A3B VeOmni FP8 W8A8 0-ULP training."""

from __future__ import annotations

from invariant_kernel.integrations.veomni.compat import install_veomni_verl_compat
from invariant_kernel.integrations.veomni.qwen3_8 import (
    apply_qwen4_veomni_verl_patches,
)
from invariant_kernel.kernels.qwen38.spec import QWEN4_35B_A3B_SPEC

install_veomni_verl_compat()
apply_qwen4_veomni_verl_patches(spec=QWEN4_35B_A3B_SPEC, fp8_w8a8=True)
