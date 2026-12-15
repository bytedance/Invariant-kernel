# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Internal SM100 BF16 dense linear dispatch for Gemma 4 26B-A4B.

All kernels executed by this module live in :mod:`._sm100_linear_core` and
preserve exact sequential ``UMMA_K = 16`` BF16->FP32 TMEM accumulation and
single FP32->BF16 rounding, producing 0-ULP bitwise identical outputs to
``deep_gemm.bf16_gemm_nt(..., compiled_dims="nk")``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from ..common.linear.sm100_core import (
    DEFAULT_SOFTCAP30_SPEC,
    Sm100LinearDispatcher,
    _COMPILED_RUNNERS,
    _COMPILED_SOFTCAP30_RUNNERS,
    _EVICT_POLICY_HINTS,
    _INF,
    _LEAN_SPECS,
    _LeanSpec,
    _QUACK_COMPILE_LOCK,
    _QUACK_SPECS,
    _QuackSpec,
    _build_lean_kernel_class,
    _compile_lean_runner,
    _compile_quack_module,
    _compile_quack_runner,
    _get_runner,
    run_sm100_softcap30_spec_into,
)


# Shape (N, K) -> ordered (m_max_inclusive, kernel_key) dispatch schedule.
# All entries produce exact 0-ULP identical bits across all M and slice origins.
_DISPATCH_BY_NK: dict[tuple[int, int], tuple[tuple[int, str], ...]] = {
    (1024, 2816): (
        (8, "L_64x8_s12_t2"),
        (16, "L_64x16_s11_t1"),
        (24, "L_sw_128x32_c21"),
        (32, "L_64x8_s12_t2"),
        (80, "L_64x16_s11_t1"),
        (112, "L_sw_128x32_c21"),
        (256, "L_128x32_c21"),
        (1536, "L_128x128_c21_s8_t1_wLast"),
        (2048, "Q_256x128_k64_c21_np_s8e2_xFirst_wLast"),
        (4096, "Q_256x256_c21_clc_z8N"),
        (12288, "Q_sw_256x160_c21_clc_wLast"),
        (24576, "dg_nk"),
        (49152, "Q_256x256_c21_clc_z8H_s7e1_wLast"),
        (98304, "Q_256x256_c21_clc_z16N_s6e2_wLast"),
        (147456, "Q_256x256_c21_clc_z8N_s6e2"),
        (180224, "Q_256x256_c21_clc_z1M_s6e2_wLast"),
        (229376, "Q_256x256_c21_clc_z16M_s6e1_wLast"),
        (_INF, "Q_256x256_c21_clc_z8H_s6e2"),
    ),
    (2048, 2816): (
        (8, "L_64x8_s12_t2"),
        (16, "L_64x16_s11_t1"),
        (32, "L_64x16_s11_t1"),
        (48, "L_sw_64x32_c11_t4"),
        (80, "L_sw_64x32_c11_t4"),
        (112, "L_64x32_c11"),
        (128, "L_128x32_c21"),
        (256, "LT_128x64_k128_c21_e64_es2_t4_xLwF"),
        (1024, "LT_256x128_k64_c21_e64_es2_t8_xFwL"),
        (1536, "Q_256x128_k64_c21_np_s8e2_xFirst_wLast"),
        (2048, "Q_256x256_c21_np"),
        (4096, "Q_sw_256x160_c21_clc_wLast"),
        (12288, "Q_sw_256x128_c21_clc_wLast"),
        (24576, "Q_256x256_c21_clc_z1M_s6e2_wLast"),
        (49152, "Q_256x256_c21_clc_z1M_s6e2_wLast"),
        (98304, "Q_256x256_c21_clc_z8H_s7e1_wLast"),
        (147456, "Q_256x256_c21_clc_z16N_s6e2_wLast"),
        (180224, "Q_256x256_c21_clc_z4M_s6e2"),
        (229376, "Q_sw_256x256_c21_clc_z16H_s6e2"),
        (_INF, "Q_256x256_c21_clc_z1M_s6e2"),
    ),
    (2112, 2816): (
        (16, "L_64x8_s12_t2"),
        (32, "L_64x16_s11_t1"),
        (48, "L_sw_64x32_c11_t4"),
        (80, "L_64x32_c11"),
        (112, "L_64x32_c11"),
        (128, "L_128x32_c21"),
        (256, "LT_128x64_k128_c21_e64_es2_t4_xLwF"),
        (1536, "Q_256x128_k64_c21_np_s8e2_wLast"),
        (2048, "Q_256x256_c21_clc_z4M_s6e2_wLast"),
        (4096, "Q_256x256_c21_clc_z1M_s6e2_wLast"),
        (12288, "Q_256x192_c21_clc_z8N_wLast"),
        (24576, "Q_256x192_k64_c21_clc_z8N"),
        (49152, "Q_256x192_c21_clc_z8N_s7e1_wLast"),
        (98304, "Q_256x192_c21_clc_z8N_s7e1_wLast"),
        (147456, "Q_256x192_c21_clc_z4M_wLast"),
        (180224, "Q_256x192_c21_clc_z4M"),
        (229376, "Q_256x192_c21_clc_z4M_s7e1_wLast"),
        (_INF, "Q_256x192_c21_clc_z4M"),
    ),
    (2816, 2112): (
        (1, "L_64x16_s11_t1"),
        (8, "L_64x8_s12_t2"),
        (16, "L_64x16_s11_t1"),
        (32, "L_sw_128x32_c21"),
        (48, "L_sw_64x16_c11_k64_t4"),
        (80, "L_64x32_c11"),
        (112, "L_sw_64x32_c11_k64_t4"),
        (256, "LT_128x96_k64_c21_e32_es3_t8"),
        (1536, "Q_256x160_k64_c21_np_wLast"),
        (4096, "Q_sw_256x160_c21_clc_wLast"),
        (12288, "Q_256x256_c21_st_z8H_s6e2_wLast"),
        (24576, "Q_256x256_c21_clc_s6e2_wLast"),
        (49152, "Q_256x256_c21_clc_z8N_s6e2"),
        (98304, "Q_256x256_c21_clc_z1M"),
        (147456, "Q_256x256_c21_clc_s6e2_wLast"),
        (180224, "Q_256x256_c21_clc_z1M_s6e2_xFirst_wLast"),
        (229376, "Q_256x256_c21_clc_z16N_s6e2_wLast"),
        (_INF, "Q_256x256_c21_clc_z4M_s6e2_wLast"),
    ),
    (2816, 4096): (
        (8, "L_64x8_s12_t2"),
        (16, "L_64x16_s11_t1"),
        (32, "L_sw_128x32_c21"),
        (48, "L_64x16_s11_t1"),
        (112, "L_sw_128x32_c21"),
        (128, "L_128x64_c21_s9_t8"),
        (192, "L_sw_128x64_c21_wFirst_xLast"),
        (256, "LT_128x96_k64_c21_e32_es3_t8"),
        (1536, "Q_256x160_k64_c21_np_xFirst_wLast"),
        (4096, "Q_sw_256x160_c21_clc_wLast"),
        (12288, "Q_256x256_c21_clc_z8H_s6e2_wLast"),
        (24576, "Q_sw_256x256_c21_clc_z16H_s6e2"),
        (49152, "Q_256x256_c21_clc_s6e2_wLast"),
        (98304, "Q_256x256_c21_clc_s6_e2"),
        (147456, "Q_256x256_c21_clc_z16M_s6e1"),
        (180224, "Q_256x256_c21_clc_s6e2_wLast"),
        (229376, "Q_256x256_c21_clc_z8N_s7e1_wLast"),
        (_INF, "Q_256x256_c21_clc_z1M_s6e2_wLast"),
    ),
    (2816, 8192): (
        (8, "L_64x8_s12_t2_wFirst"),
        (16, "L_sw_64x16_c11_k64_t4"),
        (24, "L_sw_128x32_c21"),
        (32, "L_sw_128x32_c21_wFirst_xLast"),
        (48, "L_64x16_s11_t2_wFirst_xLast"),
        (80, "L_64x32_c11_xLast_wFirst"),
        (112, "L_sw_128x32_c21"),
        (128, "L_128x64_c21_s9_t8"),
        (192, "L_sw_128x64_c21_wFirst_xLast"),
        (256, "L_128x96_k64_c41_t8_xLast_wFirst"),
        (1536, "Q_256x160_k64_c21_np_wLast"),
        (4096, "Q_sw_256x160_c21_clc_wLast"),
        (12288, "Q_256x256_c21_clc_z1M_s6e2_wLast"),
        (24576, "Q_256x256_c21_clc_z8N_s6e2_xFirst_wLast"),
        (49152, "Q_256x256_c21_clc_z16N_s6e2_wLast"),
        (98304, "Q_256x256_c21_clc_z8N_s6e2"),
        (147456, "Q_256x256_c21_clc_s6e2_wLast"),
        (180224, "Q_256x256_c21_clc_z16H_s6e2"),
        (229376, "Q_256x256_c21_clc_s6_e2"),
        (_INF, "Q_256x256_c21_clc_s6_e2"),
    ),
    (4096, 2816): (
        (8, "L_64x8_s12_t2"),
        (16, "L_64x16_s11_t1"),
        (24, "L_sw_128x32_c21"),
        (32, "L_sw_64x32_c11_t4"),
        (48, "L_sw_64x48_c11_wFirst_xLast"),
        (80, "L_64x32_c11"),
        (112, "L_sw_128x96_c21_wFirst_xLast"),
        (128, "LT_128x64_k128_c21_e64_es2_t4_xLwF"),
        (256, "LT_128x128_k64_c21_e64_es2_t8_xLwF"),
        (512, "Q_256x128_k64_c21_np"),
        (1024, "LT_256x256_k64_c21_e64_es2_t8_xFwL"),
        (1536, "Q_sw_256x128_c21_clc_wLast"),
        (4096, "Q_sw_256x160_c21_clc_wLast"),
        (12288, "Q_256x256_c21_clc_s6e2_wLast"),
        (24576, "Q_256x256_c21_clc_z8H_s6e2_wLast"),
        (49152, "Q_256x256_c21_clc_z1M_s6e2_wLast"),
        (98304, "Q_256x256_k64_c21_clc_z8M_s6e2"),
        (147456, "Q_256x256_c21_clc_z16M_s6e1"),
        (180224, "Q_256x256_c21_clc_z16M_s6e1_wLast"),
        (229376, "Q_256x256_c21_clc_z16N_s6e2_wLast"),
        (_INF, "Q_256x256_k64_c21_clc_z16N_s5e2"),
    ),
    (4224, 2816): (
        (8, "L_64x8_s12_t2"),
        (16, "L_64x16_s11_t1"),
        (24, "L_sw_128x32_c21"),
        (32, "L_sw_64x32_c11_t4"),
        (48, "L_sw_64x48_c11_k64_t8_wFirst_xLast"),
        (80, "L_64x32_c11"),
        (112, "L_sw_64x48_c11"),
        (128, "LT_128x64_k128_c21_e64_es2_t4_xLwF"),
        (256, "LT_128x128_k64_c21_e64_es2_t8_xLwF"),
        (512, "Q_256x128_k64_c21_np"),
        (1024, "LT_256x256_k64_c21_e64_es2_t8_xFwL"),
        (4096, "Q_sw_256x160_c21_clc_wLast"),
        (12288, "Q_256x192_k64_c21_clc_z8N"),
        (24576, "Q_256x192_c21_clc_z16N_wLast"),
        (49152, "Q_256x192_c21_clc_z16N_wLast"),
        (98304, "Q_256x192_c21_clc_z16N_wLast"),
        (147456, "Q_256x192_c21_clc_z1M_wLast"),
        (180224, "Q_256x192_c21_clc_z1M"),
        (229376, "Q_256x192_c21_clc_z1M_wLast"),
        (_INF, "Q_256x256_c21_clc_z16M_s6e1"),
    ),
    (8192, 2816): (
        (8, "L_64x8_s8_t2_wFirst_xLast"),
        (16, "L_sw_64x32_c11_wFirst_xLast"),
        (32, "L_sw_64x32_c11_wFirst_xLast"),
        (48, "L_sw_128x64_c21_t8"),
        (80, "L_64x64_k128_c11_t4"),
        (112, "L_sw_128x96_c21_wFirst_xLast"),
        (128, "L_128x128_c21_s8_t1_xLast_wFirst"),
        (256, "L_256x128_k64_c21_t4_xLast_wFirst"),
        (1536, "Q_256x224_c21_clc_wLast"),
        (4096, "Q_sw_256x256_c21_clc_z16H_s6e2"),
        (12288, "Q_256x256_c21_clc_z16N_s6e2_wLast"),
        (24576, "Q_256x256_c21_clc_s6e2_wLast"),
        (49152, "Q_256x256_c21_clc_s6e2_wLast"),
        (98304, "Q_256x256_c21_clc_z16N_s6e2_wLast"),
        (147456, "Q_256x256_c21_clc_z16H_s6e2_xFirst_wLast"),
        (180224, "Q_256x256_c21_clc_z16N_s6e2_xFirst_wLast"),
        (229376, "Q_256x256_c21_clc_z16N_s6e2_wLast"),
        (_INF, "Q_256x256_c21_clc_z16H_s6e2"),
    ),
    (262144, 2816): (
        (8, "L_64x8_s12_t2"),
        (16, "L_64x16_s11_t1"),
        (32, "L_sw_128x32_c21"),
        (256, "dg_nk"),
        (1536, "Q_sw_256x256_c21_clc_z16H_s6e2"),
        (4096, "Q_sw_256x256_c21_clc_z16H_s6e2"),
        (12288, "Q_256x256_c21_clc_z16H_s6e2"),
        (24576, "Q_256x256_c21_clc_z16M_s6e1"),
        (_INF, "Q_256x256_c21_clc_z16M_s6e1"),
    ),
}
_DISPATCH = _DISPATCH_BY_NK


_DISPATCHER = Sm100LinearDispatcher(
    model_name="Gemma4",
    dispatch_by_nk=_DISPATCH_BY_NK,
    default_spec="dg_nk",
)


def select_kernel_key(m: int, n: int, k: int) -> str:
    """Select the verified 0-ULP SM100 kernel key for ``(m, n, k)``."""
    return _DISPATCHER.select_kernel_key(m, n, k)


def run_sm100_linear_into(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    *,
    load_deep_gemm_fn: Callable[[], Any],
) -> None:
    """Execute the 0-ULP SM100 linear kernel selected for ``(M, N, K)``."""
    _DISPATCHER.run_unchecked_into(
        hidden_states,
        weight,
        output,
        load_deep_gemm_fn=load_deep_gemm_fn,
    )


def run_sm100_linear_softcap30_into(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    *,
    load_deep_gemm_fn: Callable[[], Any] | None = None,
) -> None:
    """Execute 0-ULP SM100 linear with fused BF16 ``tanh(x/30)*30`` epilogue."""
    run_sm100_softcap30_spec_into(
        hidden_states,
        weight,
        output,
        spec=DEFAULT_SOFTCAP30_SPEC,
        load_deep_gemm_fn=load_deep_gemm_fn,
    )


__all__ = [
    "DEFAULT_SOFTCAP30_SPEC",
    "_COMPILED_RUNNERS",
    "_COMPILED_SOFTCAP30_RUNNERS",
    "_DISPATCH",
    "_DISPATCH_BY_NK",
    "_EVICT_POLICY_HINTS",
    "_INF",
    "_LEAN_SPECS",
    "_LeanSpec",
    "_QUACK_COMPILE_LOCK",
    "_QUACK_SPECS",
    "_QuackSpec",
    "_build_lean_kernel_class",
    "_compile_lean_runner",
    "_compile_quack_module",
    "_compile_quack_runner",
    "_get_runner",
    "run_sm100_linear_into",
    "run_sm100_linear_softcap30_into",
    "select_kernel_key",
]
