# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared SM100 FP8 W8A8 (E4M3, 1x128 activation, 128x128 weight) kernels."""

from .linear import (
    sm100_fp8_linear_autograd,
    sm100_fp8_linear_forward,
)
from .moe import (
    fp8_moe_prepare_expert_weights,
    sm100_fp8_swiglu_moe_autograd,
    sm100_fp8_swiglu_moe_forward,
)
from .quant import (
    FP8_BLOCK_SIZE,
    FP8_MAX,
    ceil_to_ue8m0_tensor,
    fp8_quantize_act_1x128,
    fp8_quantize_weight_128x128,
    prepare_fp8_weight_for_deepgemm,
)
from .shared_expert import (
    fp8_shared_silu_mul_quant_packed_ue8m0,
    pack_shared_gate_up_live,
)
from .tp_tree_cute import (
    sm100_fp8_tp_tree_cute_forward,
    sm100_fp8_tp_tree_cute_prepare,
)

__all__ = [
    "FP8_BLOCK_SIZE",
    "FP8_MAX",
    "ceil_to_ue8m0_tensor",
    "fp8_moe_prepare_expert_weights",
    "fp8_quantize_act_1x128",
    "fp8_quantize_weight_128x128",
    "fp8_shared_silu_mul_quant_packed_ue8m0",
    "pack_shared_gate_up_live",
    "prepare_fp8_weight_for_deepgemm",
    "sm100_fp8_linear_autograd",
    "sm100_fp8_linear_forward",
    "sm100_fp8_swiglu_moe_autograd",
    "sm100_fp8_swiglu_moe_forward",
    "sm100_fp8_tp_tree_cute_forward",
    "sm100_fp8_tp_tree_cute_prepare",
]
