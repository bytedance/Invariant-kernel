# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Q38 sigmoid-gated norm native FLA VJP; invariant primal is unchanged."""
from __future__ import annotations

from ..qwen3_5.native_backward import gated_norm_statistics, gated_norm_vjp


def _native_sigmoid_norm_statistics(native, x, gate, weight, eps):
    return gated_norm_statistics(native, x, gate, weight, eps, activation="sigmoid")


def native_sigmoid_norm_vjp(x, gate, weight, grad_output, eps, needs):
    return gated_norm_vjp(x, gate, weight, grad_output, eps, needs, activation="sigmoid")
