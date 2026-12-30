# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 BF16 dense linear dispatch table for Qwen3.8-Flash-Next.

All entries select Lean, QuACK, or DeepGEMM specs in :mod:`._sm100_linear_core`
across ``QWEN38_ATTENTION_BF16_LINEAR_SHAPES`` and the ``(248320, 2560)`` LM head
that preserve exact sequential ``UMMA_K = 16`` BF16->FP32 TMEM accumulation,
single FP32->BF16 rounding, and 0-ULP bitwise parity with
``deep_gemm.bf16_gemm_nt(..., compiled_dims="nk")`` and ``matmul_persistent(..., block_k=128)``,
including aligned ``(2560, 1536)`` rank-local K-views.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import threading
from typing import Any, NamedTuple, Optional

import torch

from ..common.cute_aot_cache import load_or_compile_cute_aot
from ..common.linear import sm100_core as _sm100_core
from ..common.linear.sm100_core import (
    CANDIDATE_SPEC_KEYS,
    DEFAULT_SPEC,
    Sm100LinearDispatcher,
    _EVICT_POLICY_HINTS,
    _INF,
    _LeanSpec,
    _QuackSpec,
    _compile_lean_runner,
    _compile_quack_module,
    _compile_quack_runner,
    run_deepgemm_nt_into,
    run_sm100_spec_into,
    select_bucket_spec,
    validate_sm100_linear_inputs,
)
from .linear import (
    QWEN38_ATTENTION_BF16_LINEAR_SHAPES,
    QWEN38_HIDDEN_SIZE,
    QWEN4_35B_ATTENTION_BF16_LINEAR_SHAPES,
    QWEN4_35B_HIDDEN_SIZE,
    QWEN4_FAMILY_ATTENTION_BF16_LINEAR_SHAPES,
    _SUPPORTED_STRIDED_O_PROJ_VIEWS,
    _load_deep_gemm,
)

QWEN38_SM100_SUPPORTED_SHAPES: dict[tuple[int, int], str] = dict(
    QWEN38_ATTENTION_BF16_LINEAR_SHAPES
)
QWEN4_35B_SM100_SUPPORTED_SHAPES: dict[tuple[int, int], str] = dict(
    QWEN4_35B_ATTENTION_BF16_LINEAR_SHAPES
)
QWEN4_FAMILY_SM100_SUPPORTED_SHAPES: dict[tuple[int, int], str] = dict(
    QWEN4_FAMILY_ATTENTION_BF16_LINEAR_SHAPES
)

QWEN38_HEAD_VOCAB_SIZE = 248_320
QWEN38_HEAD_SHAPE: tuple[int, int] = (QWEN38_HEAD_VOCAB_SIZE, QWEN38_HIDDEN_SIZE)
QWEN38_PLE_VALUE_SHAPE: tuple[int, int] = (QWEN38_HIDDEN_SIZE, QWEN38_HIDDEN_SIZE)
QWEN38_TP4_HEAD_VOCAB_SIZE = QWEN38_HEAD_VOCAB_SIZE // 4
QWEN38_TP4_HEAD_SHAPE: tuple[int, int] = (QWEN38_TP4_HEAD_VOCAB_SIZE, QWEN38_HIDDEN_SIZE)
QWEN4_35B_HEAD_SHAPE: tuple[int, int] = (QWEN38_HEAD_VOCAB_SIZE, QWEN4_35B_HIDDEN_SIZE)
QWEN4_35B_PLE_VALUE_SHAPE: tuple[int, int] = (QWEN4_35B_HIDDEN_SIZE, QWEN4_35B_HIDDEN_SIZE)
QWEN4_35B_TP2_HEAD_SHAPE: tuple[int, int] = (QWEN38_HEAD_VOCAB_SIZE // 2, QWEN4_35B_HIDDEN_SIZE)
QWEN4_35B_TP4_HEAD_SHAPE: tuple[int, int] = (QWEN38_TP4_HEAD_VOCAB_SIZE, QWEN4_35B_HIDDEN_SIZE)
QWEN4_35B_TP8_HEAD_SHAPE: tuple[int, int] = (QWEN38_HEAD_VOCAB_SIZE // 8, QWEN4_35B_HIDDEN_SIZE)
_HEAD_ROWMAX_TILE_N = 256
_HEAD_ROWMAX_NTILES = QWEN38_HEAD_VOCAB_SIZE // _HEAD_ROWMAX_TILE_N  # 970 exact

# Shape (N, K) -> ordered (m_max_inclusive, spec_key) dispatch schedule.
# All entries produce exact 0-ULP identical bits to DeepGEMM (compiled_dims="nk")
# and remain valid keys in ``sm100_core.CANDIDATE_SPEC_KEYS``.
QWEN38_SM100_DISPATCH: dict[tuple[int, int], tuple[tuple[int, str], ...]] = {
    (3584, 2560): (  # qsa_rank_local_qkv_gate
        (2, "L_sw_64x16_c11_k64_t4"),
        (16, "L_64x16_s11_t2_wFirst_xLast"),
        (32, "L_sw_128x32_c21_wFirst_xLast"),
        (64, "L_64x32_c11_xLast_wFirst"),
        (128, "L_128x64_c21_s9_t4_xLast_wFirst"),
        (256, "L_128x128_k64_c41_t4_xLast_wFirst"),
        (512, "Q_256x128_k64_c21_np_s8e2_wLast"),
        (1024, "Q_256x224_c21_clc_wLast"),
        (2048, "deep_gemm"),
        (4096, "Q_sw_256x160_c21_clc"),
        (12288, "deep_gemm"),
        (18432, "Q_256x192_c21_clc_s7e1_wLast"),
        (32768, "Q_sw_256x256_c21_clc_z4N"),
        (65536, "Q_sw_256x256_c21_clc_z16H_s6e2"),
        (131072, "Q_sw_256x256_c21_clc_z32M"),
        (262144, "Q_256x256_c21_clc_z16H_s6e2"),
        (_INF, "deep_gemm"),
    ),
    (640, 2560): (  # qsa_replicated_index_qk
        (8, "L_64x8_s8_t2"),
        (16, "L_64x16_s11_t1"),
        (32, "L_sw_64x32_c11"),
        (64, "L_64x32_c11"),
        (256, "L_128x32_c21"),
        (512, "L_128x64_c21_s9_t8"),
        (1024, "L_sw_128x96_c21_wFirst_xLast"),
        (2048, "deep_gemm"),
        (4096, "Q_256x160_k64_c21_np_wLast"),
        (8192, "deep_gemm"),
        (32768, "Q_256x128_c21_clc_s8e2_wLast"),
        (65536, "Q_256x224_c21_clc_wLast"),
        (_INF, "deep_gemm"),
    ),
    (4096, 2560): (  # gdn_rank_local_qkvz
        (1, "L_sw_64x16_c11_k64_t4"),
        (4, "L_64x16_s11_t2_wFirst_xLast"),
        (8, "L_64x16_s11_t1"),
        (16, "L_64x16_s11_t2_wFirst_xLast"),
        (32, "L_sw_128x32_c21_wFirst_xLast"),
        (64, "L_64x32_c11"),
        (96, "L_sw_128x96_c21_wFirst_xLast"),
        (128, "L_128x64_c21_s9_t2_xLast_wFirst"),
        (256, "L_128x128_k64_c41_t4_xLast_wFirst"),
        (512, "Q_256x128_k64_c21_np_s8e2_wLast"),
        (1024, "Q_256x256_k64_c21_np_s5e2"),
        (2048, "Q_sw_256x160_c21_clc_wLast"),
        (4096, "Q_256x128_c21_clc_s8e2_wLast"),
        (16384, "Q_256x256_c21_clc_z16H_s6e2"),
        (65536, "Q_256x256_c21_clc_z1M_s6e2_wLast"),
        (131072, "Q_256x256_c21_clc_z16H_s6e2"),
        (262144, "Q_256x256_c21_clc_z8M_s6e1"),
        (_INF, "Q_256x256_c21_clc_z16M_s6e1_wLast"),
    ),
    (24, 2560): (  # gdn_rank_local_ba
        (8, "L_sw_128x32_c21"),
        (16, "L_64x8_s8_t2"),
        (32, "L_64x8_s12_t2"),
        (256, "L_64x16_s11_t1"),
        (8192, "L_64x32_c11_xLast_wFirst"),
        (16384, "deep_gemm"),
        (32768, "Q_256x128_k64_c21_np_s8e2_xFirst_wLast"),
        (_INF, "deep_gemm"),
    ),
    (2560, 1536): (  # qsa_or_gdn_rank_local_output
        (16, "L_sw_64x16_c11_k64_t4"),
        (32, "L_sw_64x32_c11_wFirst_xLast"),
        (64, "L_64x32_c11_xLast_wFirst"),
        (96, "L_sw_128x96_c21_wFirst_xLast"),
        (128, "L_128x64_c21_s9_t2_xLast_wFirst"),
        (192, "L_sw_128x64_c21_wFirst_xLast"),
        (256, "L_128x96_k128_c21_t2_xLast_wFirst"),
        (512, "Q_256x128_k64_c21_np_s8e2_xFirst_wLast"),
        (1024, "Q_256x160_k64_c21_np_wLast"),
        (2048, "Q_sw_256x160_c21_clc_wLast"),
        (8192, "deep_gemm"),
        (16384, "Q_256x256_c21_clc_z1M_s6e2_wLast"),
        (32768, "Q_256x256_c21_clc_z4M_s6e2_wLast"),
        (65536, "Q_256x256_c21_clc_z4M_s6e2"),
        (262144, "Q_256x256_c21_clc_z1M_s6e2_wLast"),
        (_INF, "Q_sw_256x256_c21_clc_z16N"),
    ),
    (12288, 2560): (  # qsa_official_q_gate
        (16, "deep_gemm"),
        (64, "Q_sw_256x128_c21_clc_wLast"),
        (128, "Q_128x256_c21_np_wLast"),
        (256, "Q_256x192_k64_c21_np_xLwF"),
        (2048, "deep_gemm"),
        (4096, "Q_256x224_c21_clc_wLast"),
        (8192, "Q_256x256_c21_clc_z16N_s6e2_xFirst_wLast"),
        (16384, "Q_sw_256x256_k64_c21_clc_z8N_s6e2"),
        (65536, "Q_256x256_c21_clc_z16N_s6e2_xFirst_wLast"),
        (_INF, "Q_256x256_c21_clc_z16N_s6e2_wLast"),
    ),
    (512, 2560): (  # qsa_official_k_or_v
        (2, "L_64x8_s8_t2"),
        (4, "L_64x8_s12_t2"),
        (8, "L_64x8_s8_t2"),
        (32, "L_64x16_s11_t1"),
        (256, "L_128x32_c21"),
        (512, "L_sw_64x32_c11_k64_t4"),
        (1024, "L_128x64_c21_s9_t2_xLast_wFirst"),
        (2048, "L_128x128_c21_s8_t1_xLast_wFirst"),
        (4096, "Q_128x256_c21_np_wLast"),
        (8192, "Q_256x256_k64_c21_np_s5e2"),
        (32768, "deep_gemm"),
        (65536, "Q_256x256_c21_clc_z1M_s6e2_wLast"),
        (262144, "Q_256x256_c21_clc_z8N_s7e1_wLast"),
        (_INF, "Q_256x256_c21_clc_z16M_s6e1_wLast"),
    ),
    (10240, 2560): (  # gdn_official_qkv
        (32, "deep_gemm"),
        (64, "Q_sw_256x128_c21_clc_wLast"),
        (128, "Q_128x256_c21_np_wLast"),
        (256, "Q_256x160_k64_c21_np_xLwF"),
        (512, "deep_gemm"),
        (1024, "Q_256x192_c21_clc_z4M_s7e1_wLast"),
        (2048, "deep_gemm"),
        (4096, "Q_256x256_c21_clc_z16N"),
        (8192, "Q_sw_256x256_c21_clc_z16N"),
        (16384, "Q_256x256_c21_clc_z16M_s6e1_wLast"),
        (32768, "Q_256x256_c21_clc_z16H_s6e2"),
        (65536, "Q_256x256_c21_clc_z8H_s7e1_wLast"),
        (131072, "Q_256x256_c21_clc_z16N"),
        (_INF, "Q_256x256_c21_clc_z16M_s6e1"),
    ),
    (6144, 2560): (  # gdn_official_z
        (1, "L_64x8_s8_t2_wFirst_xLast"),
        (8, "L_64x8_s8_t2"),
        (16, "L_64x16_s11_t2_wFirst_xLast"),
        (32, "L_sw_64x32_c11_t4"),
        (64, "L_64x64_c11_k64"),
        (128, "Q_128x128_c21_np"),
        (256, "Q_128x192_k64_c21_np_xLwF"),
        (512, "Q_256x192_c21_clc_z16N_wLast"),
        (2048, "deep_gemm"),
        (4096, "Q_256x192_k64_c21_clc_z8N"),
        (8192, "Q_256x256_c21_clc_z16N"),
        (32768, "Q_256x256_c21_clc_z1M_s6e2_xFirst_wLast"),
        (65536, "Q_256x256_c21_clc_z16M_s6e1"),
        (131072, "Q_256x256_c21_clc_z1M_s6e2"),
        (_INF, "Q_256x256_c21_clc_z1M_s6e2_wLast"),
    ),
    (48, 2560): (  # gdn_official_b_or_a
        (8, "L_sw_128x32_c21"),
        (32, "L_64x8_s8_t2"),
        (128, "L_64x16_s11_t1"),
        (256, "L_64x8_s12_t2"),
        (512, "L_64x8_s8_t2_wFirst_xLast"),
        (2048, "L_64x16_s11_t2_wFirst_xLast"),
        (4096, "L_64x32_c11_xLast_wFirst"),
        (8192, "L_64x64_c11_k64"),
        (16384, "deep_gemm"),
        (32768, "Q_256x128_c21_clc_s8e2_wLast"),
        (_INF, "deep_gemm"),
    ),
}

# Calibrated 0-ULP SM100 schedules for Qwen4-35B-A3B (H=2048, attn_total=4096)
# dense projections.  Every entry uses keys in ``sm100_core.CANDIDATE_SPEC_KEYS``.
_Q4_35B_LARGE_N_K2048_SCHEDULE: tuple[tuple[int, str], ...] = (
    (2, "L_64x8_s8_t2"),
    (8, "L_64x8_s8_t2_wFirst_xLast"),
    (16, "deep_gemm"),
    (64, "Q_sw_256x128_c21_clc_wLast"),
    (128, "Q_128x192_k64_c22_np_xLwF"),
    (256, "Q_256x192_k64_c21_np_xLwF"),
    (512, "Q_256x192_c21_clc_z4M_wLast"),
    (1024, "Q_256x256_c21_clc_s6_e2"),
    (2048, "Q_sw_256x160_c21_clc_wLast"),
    (4096, "Q_sw_256x256_c21_clc_z32M"),
    (8192, "Q_256x256_c21_clc_z1N"),
    (16384, "Q_256x256_c21_clc_s6e2_wLast"),
    (32768, "Q_256x256_c21_clc_z16M_s6e1_wLast"),
    (65536, "Q_sw_256x256_c21_clc_z16H_s6e2"),
    (131072, "Q_256x256_c21_clc_z16N_s6e2_xFirst_wLast"),
    (_INF, "Q_sw_256x256_c21_clc_z32M"),
)
_Q4_35B_8192_2048_SCHEDULE: tuple[tuple[int, str], ...] = (
    (8, "L_64x8_s8_t2"),
    (16, "L_64x16_s11_t2_wFirst_xLast"),
    (32, "L_sw_64x32_c11_wFirst_xLast"),
    (64, "L_64x64_c11_k64"),
    (128, "Q_128x128_k64_c22_np_xLwF"),
    (256, "Q_256x128_k64_c21_np_xLwF"),
    (512, "deep_gemm"),
    (1024, "Q_256x224_c21_clc_wLast"),
    (2048, "deep_gemm"),
    (4096, "Q_256x256_c21_clc_z8N_s6e2"),
    (8192, "Q_256x256_c21_clc_z16N_s6e2_wLast"),
    (16384, "Q_256x256_c21_clc_z16H_s6e2"),
    (32768, "Q_256x256_c21_clc_z1M_s6e2"),
    (65536, "Q_256x256_c21_clc_z16H_s6e2"),
    (131072, "Q_256x256_k64_c21_clc_z16N_s5e2"),
    (_INF, "Q_256x256_c21_clc_z1M"),
)
_Q4_35B_4096_2048_SCHEDULE: tuple[tuple[int, str], ...] = (
    (1, "L_64x16_s11_t2_wFirst_xLast"),
    (2, "L_sw_64x16_c11_k64_t4"),
    (4, "L_64x16_s11_t2_wFirst_xLast"),
    (8, "L_sw_64x16_c11_k64_t4"),
    (16, "L_64x16_s11_t2_wFirst_xLast"),
    (32, "L_sw_128x32_c21_wFirst_xLast"),
    (64, "L_64x32_c11_xLast_wFirst"),
    (128, "L_128x64_c21_s9_t8"),
    (256, "L_128x128_k64_c41_t4_xLast_wFirst"),
    (512, "Q_256x128_k64_c21_np_s8e2_wLast"),
    (1024, "Q_256x256_k64_c21_np_s5e2"),
    (4096, "Q_sw_256x160_c21_clc_wLast"),
    (8192, "Q_256x256_c21_clc_z8H_s6e2_wLast"),
    (32768, "Q_256x256_c21_clc_z1M"),
    (65536, "Q_sw_256x256_c21_clc_z4N"),
    (131072, "Q_256x256_c21_clc_z1M"),
    (_INF, "deep_gemm"),
)
_Q4_35B_SMALL_N_K2048_SCHEDULE: tuple[tuple[int, str], ...] = (
    (4, "L_sw_128x32_c21"),
    (8, "L_128x32_c21"),
    (16, "L_64x8_s8_t2"),
    (32, "L_64x8_s12_t2"),
    (128, "L_64x16_s11_t1"),
    (256, "L_64x32_c11_xLast_wFirst"),
    (1024, "L_64x16_s11_t2_wFirst_xLast"),
    (8192, "L_64x32_c11_xLast_wFirst"),
    (16384, "Q_256x128_k64_c21_np_s8e2_xFirst_wLast"),
    (32768, "Q_256x128_c21_clc_s8e2_wLast"),
    (131072, "deep_gemm"),
    (_INF, "Q_sw_128x256_c21_clc_z8H"),
)
_Q4_35B_512_2048_SCHEDULE: tuple[tuple[int, str], ...] = (
    (2, "L_64x8_s12_t2"),
    (8, "L_64x8_s8_t2"),
    (64, "L_64x16_s11_t1"),
    (128, "L_64x16_s11_t2_wFirst_xLast"),
    (256, "L_128x32_c21"),
    (512, "L_sw_64x32_c11_wFirst_xLast"),
    (1024, "L_128x64_c21_t2"),
    (2048, "L_128x128_c21_s7_t8"),
    (4096, "Q_256x128_k64_c21_np_s8e2_xFirst_wLast"),
    (8192, "Q_128x256_c11_np_s8e2_wLast"),
    (32768, "deep_gemm"),
    (65536, "Q_256x256_c21_clc_z16H_s6e2"),
    (131072, "Q_256x256_c21_clc_z8H_s6e2"),
    (_INF, "Q_sw_256x256_c21_clc_z16H_s6e2"),
)
_Q4_35B_256_2048_SCHEDULE: tuple[tuple[int, str], ...] = (
    (1, "L_64x8_s8_t2"),
    (2, "L_64x8_s12_t2"),
    (8, "L_64x8_s8_t2"),
    (16, "L_64x8_s12_t2"),
    (32, "L_64x16_s11_t2_wFirst_xLast"),
    (64, "L_64x8_s8_t2"),
    (128, "L_64x16_s11_t2_wFirst_xLast"),
    (256, "L_64x16_s11_t1"),
    (512, "L_64x16_s11_t2_wFirst_xLast"),
    (1024, "L_sw_64x32_c11_wFirst_xLast"),
    (2048, "L_128x64_c21_s9_t2_xLast_wFirst"),
    (4096, "L_128x128_c21_s8_t1_xLast_wFirst"),
    (8192, "Q_128x256_c21_np_wLast"),
    (16384, "Q_256x256_k64_c21_np_s6e4_acc1_xFirst_wLast"),
    (131072, "deep_gemm"),
    (_INF, "Q_256x256_c21_clc_s6e2_wLast"),
)
_Q4_35B_2048_4096_SCHEDULE: tuple[tuple[int, str], ...] = (
    (2, "L_64x16_s11_t2_wFirst_xLast"),
    (8, "L_64x8_s12_t2_wFirst"),
    (32, "L_64x16_s11_t2_wFirst_xLast"),
    (64, "L_sw_128x32_c21_wFirst_xLast"),
    (128, "L_128x32_c21"),
    (256, "L_128x64_c21_s9_t2_xLast_wFirst"),
    (512, "L_128x128_c21_s8_t1_wLast"),
    (1024, "Q_256x128_k64_c21_np_s8e2_wLast"),
    (2048, "Q_256x256_k64_c21_np_s6e4_acc1_wLast"),
    (4096, "Q_sw_256x160_c21_clc"),
    (8192, "deep_gemm"),
    (65536, "Q_256x256_c21_clc_z8H_s6e2_wLast"),
    (131072, "Q_256x256_c21_clc_z1M_s6e2_wLast"),
    (_INF, "Q_256x256_c21_clc_z4M_s6e2"),
)
_Q4_35B_2048_512_SCHEDULE: tuple[tuple[int, str], ...] = (
    (32, "L_sw_64x16_c11_k64_t4"),
    (64, "L_sw_64x32_c11_k64_t4"),
    (128, "L_64x32_k64_c11_occ2"),
    (192, "L_64x48_k64_c11_occ2"),
    (256, "L_64x64_k64_c11_occ2_s6"),
    (512, "L_128x128_c21_s6_t4"),
    (1024, "Q_256x128_k64_c21_np_s8e2_xFirst_wLast"),
    (2048, "Q_128x256_c11_np_s8e2_wLast"),
    (4096, "Q_sw_256x160_c21_clc_wLast"),
    (8192, "Q_sw_256x256_c21_clc_z16N"),
    (16384, "Q_256x256_c21_st_z16H"),
    (32768, "Q_256x256_c21_clc_z8M"),
    (65536, "Q_256x256_c21_clc_z4M_s6e2_wLast"),
    (131072, "Q_sw_256x256_c21_clc_z4N"),
    (_INF, "Q_sw_256x256_c21_clc_z32M"),
)
_Q4_35B_2048_64_SCHEDULE: tuple[tuple[int, str], ...] = (
    (32, "L_sw_64x16_c11_k64_t4"),
    (64, "L_sw_64x32_c11_k64_t4"),
    (256, "L_64x64_c11_k64"),
    (1024, "Q_256x128_k64_c21_np_s8e2_xFirst_wLast"),
    (_INF, "deep_gemm"),
)

QWEN4_35B_SM100_DISPATCH: dict[tuple[int, int], tuple[tuple[int, str], ...]] = {
    (9856, 2048): _Q4_35B_LARGE_N_K2048_SCHEDULE,
    (9216, 2048): _Q4_35B_LARGE_N_K2048_SCHEDULE,
    (5248, 2048): _Q4_35B_4096_2048_SCHEDULE,
    (4608, 2048): _Q4_35B_4096_2048_SCHEDULE,
    (3200, 2048): _Q4_35B_4096_2048_SCHEDULE,
    (2560, 2048): _Q4_35B_4096_2048_SCHEDULE,
    (2176, 2048): _Q4_35B_4096_2048_SCHEDULE,
    (640, 2048): _Q4_35B_512_2048_SCHEDULE,
    (8192, 2048): _Q4_35B_8192_2048_SCHEDULE,
    (512, 2048): _Q4_35B_512_2048_SCHEDULE,
    (12288, 2048): _Q4_35B_LARGE_N_K2048_SCHEDULE,
    (6144, 2048): _Q4_35B_4096_2048_SCHEDULE,
    (3072, 2048): _Q4_35B_4096_2048_SCHEDULE,
    (1536, 2048): _Q4_35B_4096_2048_SCHEDULE,
    (4096, 2048): _Q4_35B_4096_2048_SCHEDULE,
    (64, 2048): _Q4_35B_SMALL_N_K2048_SCHEDULE,
    (32, 2048): _Q4_35B_SMALL_N_K2048_SCHEDULE,
    (16, 2048): _Q4_35B_SMALL_N_K2048_SCHEDULE,
    (8, 2048): _Q4_35B_SMALL_N_K2048_SCHEDULE,
    (2048, 4096): _Q4_35B_2048_4096_SCHEDULE,
    (2048, 2048): _Q4_35B_2048_4096_SCHEDULE,
    (2048, 1024): _Q4_35B_2048_4096_SCHEDULE,
    (2048, 512): _Q4_35B_2048_512_SCHEDULE,
    (10240, 2048): _Q4_35B_LARGE_N_K2048_SCHEDULE,
    (256, 2048): _Q4_35B_256_2048_SCHEDULE,
}

QWEN4_FAMILY_SM100_DISPATCH: dict[tuple[int, int], tuple[tuple[int, str], ...]] = {
    **QWEN38_SM100_DISPATCH,
    **QWEN4_35B_SM100_DISPATCH,
}

# SM103-only calibrated LT_* / exact-shape overrides (keeps B200 dispatch tables byte-identical).
_Q4_35B_SM103_640_2048_SCHEDULE: tuple[tuple[int, str], ...] = (
    (8, "L_64x8_s8_t2"),
    (16, "L_64x16_s11_t1"),
    (32, "L_sw_64x32_c11"),
    (64, "L_64x32_c11"),
    (256, "L_128x32_c21"),
    (512, "L_128x64_c21_s9_t8"),
    (1024, "L_128x64_c21_s9_t2_xLast_wFirst"),
    (2048, "L_128x128_c21_s7_t8"),
    (8192, "Q_256x160_k64_c21_np_wLast"),
    (32768, "Q_256x128_c21_clc_s8e2_wLast"),
    (65536, "Q_256x224_c21_clc_wLast"),
    (_INF, "deep_gemm"),
)
_Q4_35B_SM103_64_2048_SCHEDULE: tuple[tuple[int, str], ...] = (
    (4, "L_sw_128x32_c21"),
    (8, "L_128x32_c21"),
    (16, "L_64x8_s8_t2"),
    (32, "L_64x8_s12_t2"),
    (128, "L_64x16_s11_t1"),
    (2048, "L_64x32_c11_xLast_wFirst"),
    (8192, "L_128x64_c21_s9_t2_xLast_wFirst"),
    (16384, "Q_256x128_k64_c21_np_s8e2_xFirst_wLast"),
    (32768, "Q_256x128_c21_clc_s8e2_wLast"),
    (131072, "deep_gemm"),
    (_INF, "Q_sw_128x256_c21_clc_z8H"),
)
_Q4_35B_SM103_2048_2048_SCHEDULE: tuple[tuple[int, str], ...] = (
    (2, "L_64x16_s11_t2_wFirst_xLast"),
    (8, "L_64x8_s12_t2_wFirst"),
    (32, "L_64x16_s11_t2_wFirst_xLast"),
    (64, "L_sw_128x32_c21_wFirst_xLast"),
    (128, "L_128x64_c21_s9_t2_xLast_wFirst"),
    (256, "L_128x128_k64_c41_t4_xLast_wFirst"),
    (512, "L_128x128_c21_s8_t1_wLast"),
    (1024, "LT_256x128_k64_c21_e64_es2_t8_xFwL"),
    (2048, "Q_256x256_k64_c21_np_s6e4_acc1_wLast"),
    (4096, "Q_sw_256x160_c21_clc_wLast"),
    (65536, "Q_256x256_c21_clc_z8H_s6e2_wLast"),
    (131072, "Q_256x256_c21_clc_z1M_s6e2_wLast"),
    (_INF, "Q_256x256_c21_clc_z4M_s6e2"),
)
QWEN4_FAMILY_SM103_DISPATCH_OVERRIDES: dict[tuple[int, int], tuple[tuple[int, str], ...]] = {
    (4096, 2560): tuple(
        (m, "LT_256x128_k64_c21_e64_es2_t8_xFwL")
        if m == 512
        else ((m, "LT_256x256_k64_c21_e64_es2_t8_xFwL") if m == 1024 else (m, s))
        for m, s in QWEN38_SM100_DISPATCH[(4096, 2560)]
    ),
    (2560, 1536): tuple(
        (m, "LT_256x128_k64_c21_e64_es2_t8_xFwL") if m == 512 else (m, s)
        for m, s in QWEN38_SM100_DISPATCH[(2560, 1536)]
    ),
    (8192, 2048): (
        (2, "L_64x8_s12_t2_wFirst"),
        (8, "L_64x8_s12_t2_wFirst"),
        (16, "L_64x16_s11_t2_wFirst_xLast"),
        (32, "L_sw_64x32_c11_wFirst_xLast"),
        (64, "L_64x64_c11_k64"),
        (127, "Q_128x128_k64_c22_np_xLwF"),
        (128, "LT_128x128_k64_c21_e64_es2_t8_xLwF"),
        (256, "LT_256x128_k64_c21_e64_es2_t8_xFwL"),
        (512, "LT_256x256_k64_c21_e64_es2_t8_xFwL"),
        (1024, "Q_256x224_c21_clc_wLast"),
        (2048, "deep_gemm"),
        (4096, "Q_256x256_c21_clc_z8N_s6e2"),
        (32768, "Q_256x256_c21_clc_z1M"),
        (_INF, "Q_256x256_c21_clc_z16N"),
    ),
    (4096, 2048): tuple(
        (m, "LT_256x128_k64_c21_e64_es2_t8_xFwL")
        if m == 512
        else ((m, "LT_256x256_k64_c21_e64_es2_t8_xFwL") if m == 1024 else (m, s))
        for m, s in _Q4_35B_4096_2048_SCHEDULE
    ),
    (2048, 4096): tuple(
        (m, "LT_256x128_k64_c21_e64_es2_t8_xFwL") if m == 1024 else (m, s)
        for m, s in _Q4_35B_2048_4096_SCHEDULE
    ),
    (2048, 512): tuple(
        (m, "LT_256x128_k64_c21_e64_es2_t8_xFwL") if m == 1024 else (m, s)
        for m, s in _Q4_35B_2048_512_SCHEDULE
    ),
    (640, 2048): _Q4_35B_SM103_640_2048_SCHEDULE,
    (64, 2048): _Q4_35B_SM103_64_2048_SCHEDULE,
    (2048, 2048): _Q4_35B_SM103_2048_2048_SCHEDULE,
}

# Qwen3.8-tailored 0-ULP SM100 Lean/QuACK specs (AOT-cached via sm100_core compilers).
_QWEN38_CUSTOM_LEAN_SPECS: dict[str, _LeanSpec] = {
    "Q38L_64x48_c11_k128_xFwL": _LeanSpec(
        (64, 48, 128), (1, 1), swap_ab=False, early_pdl_tail=2, evict_a="first", evict_b="last"
    ),
    "Q38L_128x48_c11_k128": _LeanSpec((128, 48, 128), (1, 1), swap_ab=False, early_pdl_tail=2),
    "Q38L_64x80_c11_k128_xFwL": _LeanSpec(
        (64, 80, 128), (1, 1), swap_ab=False, early_pdl_tail=2, evict_a="first", evict_b="last"
    ),
    "Q38L_64x64_c11_k32_occ2": _LeanSpec(
        (64, 64, 32), (1, 1), swap_ab=False, ab_stage=6, early_pdl_tail=1, occupancy=2
    ),
    "Q38L_128x160_c21_k64_xFwL": _LeanSpec(
        (128, 160, 64), (2, 1), swap_ab=False, early_pdl_tail=4, evict_a="first", evict_b="last"
    ),
}

_QWEN38_CUSTOM_QUACK_SPECS: dict[str, _QuackSpec] = {
    "Q38Q_128x96_c21_np_xLwF": _QuackSpec(
        128, 96, 2, 1, swap_ab=False, persistent=False, dynamic=False,
        swizzle=1, raster="Heuristic", tile_k=64, evict_a="last", evict_b="first",
    ),
    "Q38Q_128x160_c21_np_xLwF": _QuackSpec(
        128, 160, 2, 1, swap_ab=False, persistent=False, dynamic=False,
        swizzle=1, raster="Heuristic", tile_k=64, evict_a="last", evict_b="first",
    ),
    "Q38Q_128x192_c21_np_xLwF": _QuackSpec(
        128, 192, 2, 1, swap_ab=False, persistent=False, dynamic=False,
        swizzle=1, raster="Heuristic", tile_k=64, evict_a="last", evict_b="first",
    ),
    "Q38Q_128x160_c21_np_wLast": _QuackSpec(
        128, 160, 2, 1, swap_ab=False, persistent=False, dynamic=False,
        swizzle=1, raster="Heuristic", tile_k=64, evict_b="last",
    ),
    "Q38Q_256x160_c21_clc_z8H_wLast": _QuackSpec(
        256, 160, 2, 1, swap_ab=False, persistent=True, dynamic=True,
        swizzle=8, raster="Heuristic", tile_k=64, evict_b="last",
    ),
    "Q38Q_256x160_c21_clc_z1M_wLast": _QuackSpec(
        256, 160, 2, 1, swap_ab=False, persistent=True, dynamic=True,
        swizzle=1, raster="AlongM", tile_k=64, evict_b="last",
    ),
    "Q38Q_128x160_c11_np_k32": _QuackSpec(
        128, 160, 1, 1, swap_ab=False, persistent=False, dynamic=False,
        swizzle=1, raster="Heuristic", tile_k=32,
    ),
    "Q38Q_256x160_c21_clc_k32_z1M": _QuackSpec(
        256, 160, 2, 1, swap_ab=False, persistent=True, dynamic=True,
        swizzle=1, raster="AlongM", tile_k=32,
    ),
    "Q38Q_256x256_c22_clc_k32_z4M": _QuackSpec(
        256, 256, 2, 2, swap_ab=False, persistent=True, dynamic=True,
        swizzle=4, raster="AlongM", tile_k=32,
    ),
    "Q38Q_256x256_c21_clc_k32_z8N": _QuackSpec(
        256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True,
        swizzle=8, raster="AlongN", tile_k=32,
    ),
    "Q38Q_sw_256x64_c21_clc_wFxL": _QuackSpec(
        256, 64, 2, 1, swap_ab=True, persistent=True, dynamic=True,
        swizzle=8, raster="AlongN", tile_k=64, evict_a="first", evict_b="last",
    ),
    "Q38Q_sw_256x160_c21_clc_s7e1_wL": _QuackSpec(
        256, 160, 2, 1, swap_ab=True, persistent=True, dynamic=True,
        swizzle=8, raster="Heuristic", tile_k=64, ab_stage=7, epi_stage=1, evict_a="last",
    ),
    "Q38Q_sw_256x256_c21_clc_z8M_s6e1": _QuackSpec(
        256, 256, 2, 1, swap_ab=True, persistent=True, dynamic=True,
        swizzle=8, raster="AlongM", tile_k=64, ab_stage=6, epi_stage=1,
    ),
    "Q38Q_sw_256x256_c21_clc_z16M_s6e1": _QuackSpec(
        256, 256, 2, 1, swap_ab=True, persistent=True, dynamic=True,
        swizzle=16, raster="AlongM", tile_k=64, ab_stage=6, epi_stage=1,
    ),
}

# Shape-tailored attention M-range overrides (checked by run_qwen38_sm100_linear_into
# when spec_override is None) so QWEN38_SM100_DISPATCH keeps only shared core keys.
_QWEN38_ATTN_CUSTOM_OVERRIDES: dict[tuple[int, int], tuple[tuple[int, int, str], ...]] = {
    (10240, 2560): ((65, 128, "Q38Q_128x160_c21_np_xLwF"),),
    (12288, 2560): ((65, 128, "Q38Q_128x192_c21_np_xLwF"),),
    (6144, 2560): ((65, 128, "Q38Q_128x96_c21_np_xLwF"),),
    (48, 2560): (
        (4097, 10240, "Q38L_64x48_c11_k128_xFwL"),
        (10241, 20480, "Q38L_128x48_c11_k128"),
    ),
}

# Calibrated 0-ULP SM100 schedule for Qwen3.8 MoE shared-expert projections.
QWEN38_MOE_SHARED_SM100_DISPATCH: dict[tuple[int, int], tuple[tuple[int, str], ...]] = {
    (160, 2560): (
        (16, "L_sw_128x32_c21"),
        (128, "L_64x8_s8_t2"),
        (256, "L_128x32_c21"),
        (1024, "L_64x32_c11_xLast_wFirst"),
        (2048, "L_sw_64x48_c11_k64_t8_wFirst_xLast"),
        (4096, "Q38L_64x80_c11_k128_xFwL"),
        (8192, "Q38Q_128x160_c21_np_wLast"),
        (16384, "Q_256x160_k64_c21_np_wLast"),
        (65536, "Q38Q_256x160_c21_clc_z8H_wLast"),
        (262144, "deep_gemm"),
        (_INF, "Q38Q_256x160_c21_clc_z1M_wLast"),
    ),
    (320, 2560): (
        (16, "L_64x8_s8_t2"),
        (32, "L_64x16_s11_t1"),
        (64, "L_64x32_c11"),
        (256, "L_128x32_c21"),
        (1024, "L_128x64_c21_s9_t2_xLast_wFirst"),
        (4096, "Q38Q_128x160_c21_np_wLast"),
        (8192, "Q_256x160_k64_c21_np_xFirst_wLast"),
        (_INF, "deep_gemm"),
    ),
    (2560, 160): (
        (16, "L_sw_64x16_c11_k64_t4"),
        (64, "L_sw_64x32_c11_k64_t4"),
        (128, "L_64x48_k32_c11_occ2"),
        (192, "Q38L_64x64_c11_k32_occ2"),
        (256, "L_64x80_k32_c11_occ2"),
        (1024, "Q38Q_128x160_c11_np_k32"),
        (4096, "Q38Q_256x160_c21_clc_k32_z1M"),
        (8192, "Q38Q_256x256_c22_clc_k32_z4M"),
        (16384, "Q38Q_256x256_c21_clc_k32_z8N"),
        (32768, "Q_256x256_c21_clc_z4M"),
        (65536, "Q_256x256_c21_clc_z16N"),
        (131072, "Q_256x256_c21_clc_z8N"),
        (262144, "Q_sw_256x256_c21_clc_z32M"),
        (_INF, "Q_256x256_c21_clc_z4M"),
    ),
}

QWEN4_35B_MOE_SHARED_SM100_DISPATCH: dict[tuple[int, int], tuple[tuple[int, str], ...]] = {
    (512, 2048): _Q4_35B_512_2048_SCHEDULE,
    (256, 2048): _Q4_35B_256_2048_SCHEDULE,
    (128, 2048): _Q4_35B_256_2048_SCHEDULE,
    (64, 2048): _Q4_35B_SMALL_N_K2048_SCHEDULE,
    (1024, 2048): _Q4_35B_512_2048_SCHEDULE,
    (2048, 512): _Q4_35B_2048_512_SCHEDULE,
    (2048, 256): _Q4_35B_2048_512_SCHEDULE,
    (2048, 128): _Q4_35B_2048_512_SCHEDULE,
    (2048, 64): _Q4_35B_2048_64_SCHEDULE,
}

QWEN4_FAMILY_MOE_SHARED_SM100_DISPATCH: dict[tuple[int, int], tuple[tuple[int, str], ...]] = {
    **QWEN38_MOE_SHARED_SM100_DISPATCH,
    **QWEN4_35B_MOE_SHARED_SM100_DISPATCH,
}

# Native SM100 tcgen05 Lean specs (mD divisibility=1) for N=1, K=2560 MoE scalar gate.
# Exact sequential UMMA_K=16 BF16->FP32 accumulation matches fixed_matmul(BLOCK_K=64) at 0-ULP.
_QWEN38_N1_LEAN_SPECS: dict[str, _LeanSpec] = {
    "Q38N1_128x16_c21_k256": _LeanSpec(
        (128, 16, 256), (2, 1), swap_ab=False, ab_stage=4, early_pdl_tail=2
    ),
    "Q38N1_64x8_k128": _LeanSpec(
        (64, 8, 128), (1, 1), swap_ab=False, ab_stage=None, early_pdl_tail=2
    ),
    "Q38N1_128x8_k128_xFwL": _LeanSpec(
        (128, 8, 128), (1, 1), swap_ab=False, ab_stage=None, early_pdl_tail=2,
        evict_a="first", evict_b="last",
    ),
}

QWEN38_N1_SM100_DISPATCH: dict[tuple[int, int], tuple[tuple[int, str], ...]] = {
    (1, 2560): (
        (128, "Q38N1_128x16_c21_k256"),
        (8192, "Q38N1_64x8_k128"),
        (_INF, "Q38N1_128x8_k128_xFwL"),
    ),
}
QWEN4_FAMILY_N1_SM100_DISPATCH: dict[tuple[int, int], tuple[tuple[int, str], ...]] = {
    **QWEN38_N1_SM100_DISPATCH,
    (1, QWEN4_35B_HIDDEN_SIZE): QWEN38_N1_SM100_DISPATCH[(1, 2560)],
}

_CUSTOM_RUNNER_LOCK = threading.Lock()
_CUSTOM_RUNNERS: dict[str, Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]] = {}
_N1_RUNNERS: dict[str, Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]] = {}

# Calibrated SM100 0-ULP LM-head schedule for (248320, 2560).
# Non-256-aligned M > 256 routes to deep_gemm to eliminate 256x256 tile quantization cliffs.
QWEN38_HEAD_SM100_DISPATCH: tuple[tuple[int, str], ...] = (
    (8, "L_64x8_s12_t2"),
    (16, "L_64x16_s11_t1"),
    (32, "L_sw_128x32_c21"),
    (64, "deep_gemm"),
    (128, "Q_sw_256x128_c21_clc_wLast"),
    (256, "Q_sw_256x256_c21_clc_z4M"),
    (1024, "Q_256x256_c21_clc_z8H_s7e1_wLast"),
    (2048, "Q_sw_256x256_k64_c21_clc_z8N_s6e2"),
    (_INF, "Q_sw_256x256_c21_clc_z16H_s6e2"),
)

# Calibrated SM100 0-ULP LM-head schedule for Qwen4-35B (248320, 2048).
QWEN4_35B_HEAD_SM100_DISPATCH: tuple[tuple[int, str], ...] = (
    (2, "L_64x8_s12_t2"),
    (8, "L_64x8_s12_t2_wFirst"),
    (16, "L_64x16_s11_t2_wFirst_xLast"),
    (128, "Q_sw_256x128_c21_clc_wLast"),
    (256, "Q_256x256_c21_clc_z1M_s6e2_wLast"),
    (512, "Q_256x192_c21_clc_z8N_s7e1_wLast"),
    (1024, "Q_sw_256x256_c21_clc_z16H_s6e2"),
    (2048, "Q_256x256_c21_clc_z8H_s7e1_wLast"),
    (4096, "Q_256x256_c21_clc_z16H_s6e2"),
    (8192, "Q_sw_256x256_c21_clc_z32M"),
    (16384, "Q_256x256_c21_clc_z16N"),
    (_INF, "Q_256x256_c21_clc_z16M_s6e1"),
)

# Calibrated 0-ULP SM100 schedule for PLE value_proj (2560, 2560).
# Bucket boundaries sit off powers of two so (N, N+1) pairs share wave-smooth
# specs while preserving exact 0-ULP parity with matmul_kernel_persistent (BLOCK_K=256).
QWEN38_PLE_VALUE_SM100_DISPATCH: tuple[tuple[int, str], ...] = (
    (12, "L_64x16_s11_t2_wFirst_xLast"),
    (48, "L_sw_128x32_c21_wFirst_xLast"),
    (128, "L_128x64_c21_s9_t2_xLast_wFirst"),
    (192, "L_sw_128x64_c21_wFirst_xLast"),
    (256, "L_128x96_k64_c41_t8_xLast_wFirst"),
    (288, "L_sw_128x96_c21_wFirst_xLast"),
    (768, "Q38L_128x160_c21_k64_xFwL"),
    (3072, "Q_sw_256x160_c21_clc_wLast"),
    (12288, "deep_gemm"),
    (98304, "Q_256x256_c21_clc_z1M_s6e2"),
    (163840, "Q_256x256_c21_clc_z8M_s6e1"),
    (229376, "deep_gemm"),
    (_INF, "Q38Q_sw_256x256_c21_clc_z16M_s6e1"),
)

# Calibrated 0-ULP SM100 schedule for rollout TP4 lm_head shard (62080, 2560).
# Non-256-aligned 384 < M <= 3072 routes to swapped 256x160 CLC so 1024->1025
# avoids 256-row tile quantization cliffs while keeping 0-ULP parity with
# (248320, 2560) and matmul_persistent(block_k=128).
QWEN38_TP4_HEAD_SM100_DISPATCH: tuple[tuple[int, str], ...] = (
    (80, "Q38Q_sw_256x64_c21_clc_wFxL"),
    (384, "deep_gemm"),
    (3072, "Q38Q_sw_256x256_c21_clc_z8M_s6e1"),
    (6144, "Q_256x256_c21_clc_z16M_s6e1_wLast"),
    (12288, "Q38Q_sw_256x256_c21_clc_z8M_s6e1"),
    (24576, "Q38Q_sw_256x256_c21_clc_z16M_s6e1"),
    (49152, "Q38Q_sw_256x256_c21_clc_z8M_s6e1"),
    (98304, "Q_256x256_c21_clc_z8M_s6e1"),
    (_INF, "Q38Q_sw_256x256_c21_clc_z16M_s6e1"),
)

QWEN38_SM100_CANDIDATE_SPECS: tuple[str, ...] = CANDIDATE_SPEC_KEYS

_HEAD_SUPPORTED_SHAPES: frozenset[tuple[int, int]] = frozenset(
    {QWEN38_HEAD_SHAPE, QWEN4_35B_HEAD_SHAPE}
)
_PLE_VALUE_SUPPORTED_SHAPES: frozenset[tuple[int, int]] = frozenset(
    {QWEN38_PLE_VALUE_SHAPE, QWEN4_35B_PLE_VALUE_SHAPE}
)
_TP4_HEAD_SUPPORTED_SHAPES: frozenset[tuple[int, int]] = frozenset(
    {QWEN38_TP4_HEAD_SHAPE, QWEN4_35B_TP4_HEAD_SHAPE}
)
_HEAD_ROWMAX_LOCK = threading.Lock()
_HEAD_ROWMAX_RUNNER: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None] | None = None


def _is_qwen38_supported_layout(tensor: torch.Tensor, n: int, k: int) -> bool:
    if tensor.is_contiguous():
        return True
    expected_stride = _SUPPORTED_STRIDED_O_PROJ_VIEWS.get((n, k))
    return (
        expected_stride is not None
        and tensor.stride(1) == 1
        and tensor.stride(0) == expected_stride
        and tensor.data_ptr() % 16 == 0
        and tensor.stride(0) * tensor.element_size() % 16 == 0
    )


_DISPATCHER = Sm100LinearDispatcher(
    model_name="Qwen3.8",
    dispatch_by_nk=QWEN4_FAMILY_SM100_DISPATCH,
    default_spec=DEFAULT_SPEC,
    is_supported_layout=_is_qwen38_supported_layout,
    default_load_deep_gemm_fn=_load_deep_gemm,
    sm103_dispatch_by_nk=QWEN4_FAMILY_SM103_DISPATCH_OVERRIDES,
)
select_qwen38_spec = _DISPATCHER.select_spec
validate_qwen38_sm100_inputs = _DISPATCHER.validate_inputs


def _get_qwen38_custom_runner(
    key: str,
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]:
    runner = _CUSTOM_RUNNERS.get(key)
    if runner is not None:
        return runner
    with _CUSTOM_RUNNER_LOCK:
        runner = _CUSTOM_RUNNERS.get(key)
        if runner is not None:
            return runner
        if key in _QWEN38_CUSTOM_LEAN_SPECS:
            runner = _compile_lean_runner(_QWEN38_CUSTOM_LEAN_SPECS[key])
        elif key in _QWEN38_CUSTOM_QUACK_SPECS:
            runner = _compile_quack_runner(_QWEN38_CUSTOM_QUACK_SPECS[key])
        else:
            raise KeyError(f"Unknown Qwen3.8 custom SM100 linear key: {key!r}")
        _CUSTOM_RUNNERS[key] = runner
        return runner


def run_qwen38_sm100_spec_into(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    *,
    spec: str,
    load_deep_gemm_fn: Callable[[], Any],
) -> None:
    """Execute a shared-core or Qwen3.8-tailored 0-ULP SM100 linear spec into ``output``."""
    if int(hidden_states.shape[0]) == 0:
        return
    if hidden_states.is_cuda:
        torch.cuda.set_device(hidden_states.device)
    if spec in _QWEN38_CUSTOM_LEAN_SPECS or spec in _QWEN38_CUSTOM_QUACK_SPECS:
        _get_qwen38_custom_runner(spec)(hidden_states, weight, output)
        return
    run_sm100_spec_into(
        hidden_states,
        weight,
        output,
        spec=spec,
        load_deep_gemm_fn=load_deep_gemm_fn,
    )


def _select_qwen38_attn_custom_spec(n: int, k: int, m: int) -> str | None:
    ranges = _QWEN38_ATTN_CUSTOM_OVERRIDES.get((n, k))
    if ranges is None:
        return None
    for m_lo, m_hi, key in ranges:
        if m_lo <= m <= m_hi:
            return key
    return None


def run_qwen38_sm100_linear_into(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    *,
    spec_override: str | None = None,
    load_deep_gemm_fn: Callable[[], Any] | None = None,
) -> None:
    """Validate inputs and execute the selected 0-ULP Qwen3.8 SM100 linear spec."""
    m, n, k = _DISPATCHER.validate_inputs(hidden_states, weight, output)
    if m == 0:
        return
    torch.cuda.set_device(hidden_states.device)
    if spec_override is None:
        custom_key = _select_qwen38_attn_custom_spec(n, k, m)
        if custom_key is not None:
            _get_qwen38_custom_runner(custom_key)(hidden_states, weight, output)
            return
    spec = _DISPATCHER.select_spec(n, k, m, spec_override=spec_override, device=hidden_states.device)
    loader = _load_deep_gemm if load_deep_gemm_fn is None else load_deep_gemm_fn
    run_sm100_spec_into(
        hidden_states,
        weight,
        output,
        spec=spec,
        load_deep_gemm_fn=loader,
    )


def _compile_qwen38_n1_lean_runner(
    spec: _LeanSpec,
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]:
    """Compile a 0-ULP SM100 tcgen05 Lean kernel with ``mD`` divisibility=1 for ``N=1``."""

    def _build() -> Any:
        import cutlass
        import cutlass.cute as cute
        from quack.compile_utils import make_fake_stream, make_fake_tensor as fake_tensor

        bf16 = cutlass.BFloat16
        m_sym, n_sym, k_sym = cute.sym_int(), cute.sym_int(), cute.sym_int()
        mA = fake_tensor(bf16, (m_sym, k_sym), divisibility=8, leading_dim=1)
        mB = fake_tensor(bf16, (n_sym, k_sym), divisibility=8, leading_dim=1)
        mD = fake_tensor(bf16, (m_sym, n_sym), divisibility=1, leading_dim=1)
        with _sm100_core._LEAN_COMPILE_LOCK:
            if _sm100_core._LEAN_CLS is None:
                _sm100_core._LEAN_CLS = _sm100_core._build_lean_kernel_class()
            gemm_obj = _sm100_core._LEAN_CLS(spec)
            return cute.compile(
                gemm_obj, mA, mB, mD, make_fake_stream(), options="--enable-tvm-ffi"
            )

    compiled = load_or_compile_cute_aot(
        key_parts=("qwen38_n1_lean_sm100_v1", spec),
        source_files=(Path(__file__), Path(_sm100_core.__file__)),
        compile_options="--enable-tvm-ffi",
        enable_tvm_ffi=True,
        build_fn=_build,
    )

    def _run(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        compiled(x, w, out)

    return _run


def _get_qwen38_n1_runner(
    key: str,
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]:
    runner = _N1_RUNNERS.get(key)
    if runner is not None:
        return runner
    with _CUSTOM_RUNNER_LOCK:
        runner = _N1_RUNNERS.get(key)
        if runner is not None:
            return runner
        runner = _compile_qwen38_n1_lean_runner(_QWEN38_N1_LEAN_SPECS[key])
        _N1_RUNNERS[key] = runner
        return runner


def select_qwen38_n1_spec(m: int, k: int = QWEN38_HIDDEN_SIZE) -> str:
    """Select the calibrated 0-ULP SM100 tcgen05 Lean spec for ``(1, 2560|2048)``."""
    if m < 0:
        raise ValueError(f"Qwen3.8 SM100 N=1 linear requires M >= 0, got {m}")
    return select_bucket_spec(m, 1, int(k), QWEN4_FAMILY_N1_SM100_DISPATCH)


def run_qwen38_n1_sm100_linear_into(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Execute 0-ULP SM100 tcgen05 ``[M, K] x [1, K]^T`` (``K in {2048, 2560}``) into ``output``."""
    m = int(hidden_states.shape[0])
    if m == 0:
        return
    k = int(weight.shape[1])
    torch.cuda.set_device(hidden_states.device)
    key = select_qwen38_n1_spec(m, k)
    _get_qwen38_n1_runner(key)(hidden_states, weight, output)


def select_qwen38_head_spec(m: int, k: int = QWEN38_HIDDEN_SIZE) -> str:
    """Select the verified 0-ULP SM100 linear spec for ``(248320, 2560|2048)`` LM head."""
    if m < 0:
        raise ValueError(f"Qwen3.8 SM100 LM head requires M >= 0, got {m}")
    if m > 256 and m % 256 != 0:
        return DEFAULT_SPEC
    table = (
        QWEN4_35B_HEAD_SM100_DISPATCH
        if int(k) == QWEN4_35B_HIDDEN_SIZE
        else QWEN38_HEAD_SM100_DISPATCH
    )
    for m_max, key in table:
        if m <= m_max:
            return key
    return DEFAULT_SPEC


def run_qwen38_head_sm100_linear_into(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    *,
    load_deep_gemm_fn: Callable[[], Any] | None = None,
) -> None:
    """Execute the 0-ULP SM100 LM-head projection ``[M, K] x [248320, K]^T`` into ``output``."""
    m, _n, k = validate_sm100_linear_inputs(
        hidden_states,
        weight,
        output,
        model_name="Qwen3.8 LM head",
        supported_shapes=_HEAD_SUPPORTED_SHAPES,
    )
    if m == 0:
        return
    torch.cuda.set_device(hidden_states.device)
    spec = select_qwen38_head_spec(m, k)
    loader = _load_deep_gemm if load_deep_gemm_fn is None else load_deep_gemm_fn
    run_sm100_spec_into(
        hidden_states,
        weight,
        output,
        spec=spec,
        load_deep_gemm_fn=loader,
    )


def select_qwen38_ple_value_spec(m: int) -> str:
    """Select the calibrated 0-ULP SM100 linear spec for PLE ``value_proj`` ``(2560, 2560)``."""
    if m < 0:
        raise ValueError(f"Qwen3.8 SM100 PLE value_proj requires M >= 0, got {m}")
    for m_max, key in QWEN38_PLE_VALUE_SM100_DISPATCH:
        if m <= m_max:
            return key
    return DEFAULT_SPEC


def run_qwen38_ple_value_sm100_linear_into(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    *,
    load_deep_gemm_fn: Callable[[], Any] | None = None,
) -> None:
    """Execute 0-ULP SM100 PLE ``value_proj`` ``[M, K] x [K, K]^T`` (``K in {2048, 2560}``) into ``output``."""
    m, _n, _k = validate_sm100_linear_inputs(
        hidden_states,
        weight,
        output,
        model_name="Qwen3.8 PLE value_proj",
        supported_shapes=_PLE_VALUE_SUPPORTED_SHAPES,
    )
    if m == 0:
        return
    torch.cuda.set_device(hidden_states.device)
    spec = select_qwen38_ple_value_spec(m)
    loader = _load_deep_gemm if load_deep_gemm_fn is None else load_deep_gemm_fn
    run_qwen38_sm100_spec_into(
        hidden_states,
        weight,
        output,
        spec=spec,
        load_deep_gemm_fn=loader,
    )


def select_qwen38_tp4_head_spec(m: int) -> str:
    """Select the calibrated 0-ULP SM100 linear spec for rollout TP4 ``lm_head`` ``(62080, 2560)``."""
    if m < 0:
        raise ValueError(f"Qwen3.8 SM100 TP4 LM head requires M >= 0, got {m}")
    if 384 < m <= 3072 and m % 256 != 0:
        return "Q38Q_sw_256x160_c21_clc_s7e1_wL"
    for m_max, key in QWEN38_TP4_HEAD_SM100_DISPATCH:
        if m <= m_max:
            return key
    return DEFAULT_SPEC


def run_qwen38_tp4_head_sm100_linear_into(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    *,
    load_deep_gemm_fn: Callable[[], Any] | None = None,
) -> None:
    """Execute 0-ULP SM100 TP4 LM-head shard ``[M, K] x [62080, K]^T`` (``K in {2048, 2560}``) into ``output``."""
    m, _n, _k = validate_sm100_linear_inputs(
        hidden_states,
        weight,
        output,
        model_name="Qwen3.8 TP4 LM head",
        supported_shapes=_TP4_HEAD_SUPPORTED_SHAPES,
    )
    if m == 0:
        return
    torch.cuda.set_device(hidden_states.device)
    spec = select_qwen38_tp4_head_spec(m)
    loader = _load_deep_gemm if load_deep_gemm_fn is None else load_deep_gemm_fn
    run_qwen38_sm100_spec_into(
        hidden_states,
        weight,
        output,
        spec=spec,
        load_deep_gemm_fn=loader,
    )


def _get_head_rowmax_runner() -> Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None
]:
    """Compile and cache the AOT TVM-FFI SM100 QuACK GEMM+RowMax epilogue runner."""
    global _HEAD_ROWMAX_RUNNER
    if _HEAD_ROWMAX_RUNNER is not None:
        return _HEAD_ROWMAX_RUNNER
    with _HEAD_ROWMAX_LOCK:
        if _HEAD_ROWMAX_RUNNER is not None:
            return _HEAD_ROWMAX_RUNNER

        import cutlass
        import cutlass.cute as cute
        import quack.copy_utils as copy_utils
        from quack.compile_utils import make_fake_stream, make_fake_tensor as fake_tensor
        from quack.cute_dsl_utils import get_max_active_clusters, mlir_namedtuple
        from quack.epilogue.mixin import ComposableEpiMixin
        from quack.epilogue.ops import ColVecReduce
        from quack.gemm_sm100 import GemmSm100
        from quack.rounding import RoundingMode
        from quack.tile_scheduler import RasterOrderOption, TileSchedulerOptions

        # Functional NamedTuple avoids PEP-563 stringified annotations under `from __future__ import annotations`
        # so TVM-FFI's `typing.get_type_hints` resolves cutlass/cute types without module-global imports.
        _RawEpiArgs = NamedTuple(
            "EpilogueArguments",
            [
                ("rowmax", Optional[cute.Tensor]),
                ("add_to_output", cutlass.Constexpr[bool]),
                ("rounding_mode", cutlass.Constexpr[int]),
                ("split_k_semaphore", Optional[cute.Tensor]),
                ("split_k_workspace", Optional[cute.Tensor]),
            ],
        )
        _RawEpiArgs.__new__.__defaults__ = (None, False, RoundingMode.RN, None, None)
        _EpiArgsCls = mlir_namedtuple(_RawEpiArgs)

        class _RowMaxEpiMixin(ComposableEpiMixin):
            _epi_ops = (ColVecReduce("rowmax", combine="max", check_oob=False),)
            _extra_param_fields = (
                ("split_k_semaphore", Optional[cute.Tensor], None),
                ("split_k_workspace", Optional[cute.Tensor], None),
            )
            EpilogueArguments = _EpiArgsCls

            def epi_to_underlying_arguments(self, args, *, loc=None, ip=None):
                self.rounding_mode = args.rounding_mode
                d = self._epi_ops_to_params_dict(args)
                d["split_k_semaphore"] = None
                d["split_k_workspace"] = None
                return self.EpilogueParams(**d)

            @cute.jit
            def epi_visit_subtile(self, params, epi_loop_tensors, tRS_rD, tRS_rC=None):
                del params, tRS_rC
                r_rm = epi_loop_tensors["rowmax"]
                for i in cutlass.range(cute.size(tRS_rD), unroll_full=True):
                    v = tRS_rD[i].to(cutlass.BFloat16).to(cutlass.Float32)
                    tRS_rD[i] = v
                    r_rm[i] = cute.arch.fmax(r_rm[i], v)
                return ()

        class _Qwen38HeadRowMaxGemmSm100(_RowMaxEpiMixin, GemmSm100):
            @classmethod
            def _compute_stages(cls, *args: Any, **kwargs: Any):
                num_acc, ab_s, epi_s, epi_c = super()._compute_stages(*args, **kwargs)
                return num_acc, min(ab_s, 6), min(epi_s, 1), epi_c

        gemm_obj = _Qwen38HeadRowMaxGemmSm100(
            cutlass.Float32,
            cutlass.Float32,
            (256, _HEAD_ROWMAX_TILE_N, 64),
            (2, 1, 1),
            use_clc_persistence=True,
            use_pdl=True,
        )
        gemm_obj.is_persistent = True
        gemm_obj.occupancy = 1

        bf16 = cutlass.BFloat16
        f32 = cutlass.Float32
        m_sym, n_sym, k_sym, nt_sym = (
            cute.sym_int(),
            cute.sym_int(),
            cute.sym_int(),
            cute.sym_int(),
        )
        mA = fake_tensor(bf16, (m_sym, k_sym), divisibility=8, leading_dim=1)
        mB = fake_tensor(bf16, (n_sym, k_sym), divisibility=8, leading_dim=1)
        mD = fake_tensor(bf16, (m_sym, n_sym), divisibility=8, leading_dim=1)
        mRM = fake_tensor(f32, (1, m_sym, nt_sym), divisibility=1, leading_dim=2)
        epi_compile = _RowMaxEpiMixin.EpilogueArguments(rowmax=mRM)
        with torch.cuda.device(torch.cuda.current_device()):
            max_active_clusters = get_max_active_clusters(2)
        sched_compile = TileSchedulerOptions(
            max_active_clusters=cutlass.Int32(max_active_clusters),
            raster_order=RasterOrderOption.AlongM,
            max_swizzle_size=cutlass.Int32(16),
        )
        sched_runtime = sched_compile._replace(raster_order=None)
        policy_b = _EVICT_POLICY_HINTS["last"]

        compiled = load_or_compile_cute_aot(
            key_parts=("qwen38_head_rowmax_sm100_v1", 256, 256, 64, 16, "AlongM", 6, 1, "last"),
            source_files=(Path(__file__),),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=lambda: _compile_quack_module(
                cute,
                cutlass,
                copy_utils,
                None,
                policy_b,
                gemm_obj,
                mA,
                mB,
                mD,
                None,
                epi_compile,
                sched_compile,
                None,
                make_fake_stream(),
                None,
                None,
                aot_key_parts=None,
                options="--enable-tvm-ffi",
            ),
        )

        def _run_rowmax(
            x: torch.Tensor,
            w: torch.Tensor,
            out: torch.Tensor,
            pmax_2d: torch.Tensor,
        ) -> None:
            epi_rt = _RowMaxEpiMixin.EpilogueArguments(
                rowmax=pmax_2d.unsqueeze(0),
                add_to_output=None,
                rounding_mode=None,
            )
            compiled(x, w, out, None, epi_rt, sched_runtime, None, None, None)

        _HEAD_ROWMAX_RUNNER = _run_rowmax
        return _HEAD_ROWMAX_RUNNER


def run_qwen38_head_sm100_linear_with_rowmax_into(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    row_max_out: torch.Tensor,
    *,
    workspace: dict | None = None,
) -> None:
    """Execute 0-ULP SM100 LM-head GEMM with fused BF16-rounded per-row max reduction.

    Computes exact 0-ULP BF16 ``output`` and FP32 ``row_max_out`` in one pass over ``output``,
    eliminating the separate Pass-1 max HBM read in selected-logprob scoring.
    Requires ``M >= 512`` and ``M % 256 == 0`` for full 256x256 cluster tile utilization.
    """
    m, _n, _k = validate_sm100_linear_inputs(
        hidden_states,
        weight,
        output,
        model_name="Qwen3.8 LM head",
        supported_shapes=_HEAD_SUPPORTED_SHAPES,
    )
    if m == 0:
        return
    if tuple(row_max_out.shape) != (m,) or row_max_out.dtype is not torch.float32:
        raise RuntimeError(
            f"Qwen3.8 LM head row_max_out must be FP32 shape {(m,)}, got {tuple(row_max_out.shape)}"
        )
    torch.cuda.set_device(hidden_states.device)
    if workspace is None:
        pmax = torch.empty((m, _HEAD_ROWMAX_NTILES), dtype=torch.float32, device=hidden_states.device)
    else:
        buf = workspace.get("head_rowmax_pmax")
        if (
            buf is None
            or buf.device != hidden_states.device
            or buf.dtype != torch.float32
            or buf.shape[1] != _HEAD_ROWMAX_NTILES
            or buf.shape[0] < m
        ):
            buf = torch.empty(
                (m, _HEAD_ROWMAX_NTILES), dtype=torch.float32, device=hidden_states.device
            )
            workspace["head_rowmax_pmax"] = buf
        pmax = buf[:m]
    runner = _get_head_rowmax_runner()
    runner(hidden_states, weight, output, pmax)
    torch.amax(pmax, dim=1, out=row_max_out)


# Calibrated 0-ULP SM100 schedules for vLLM 0.32 merged Qwen3.8 BF16 projections:
# - (4224, 2560): QSA merged qkv_proj + replicated indexer QK (12x/step in TP=4)
# - (12800, 2560): PLE merged kv_proj = key_proj (10240) + value_proj (2560) (1x/step)
QWEN38_VLLM_EXTRA_SM100_DISPATCH: dict[tuple[int, int], tuple[tuple[int, str], ...]] = {
    (4224, 2560): (
        (16, "L_64x16_s11_t2_wFirst_xLast"),
        (32, "L_sw_128x32_c21_wFirst_xLast"),
        (64, "L_64x32_c11_xLast_wFirst"),
        (96, "L_sw_128x96_c21_wFirst_xLast"),
        (128, "L_128x64_c21_s9_t2_xLast_wFirst"),
        (256, "Q_sw_128x128_k64_c21_np_wFxL"),
        (512, "Q_256x128_k64_c21_np_s8e2_wLast"),
        (1024, "Q_256x256_k64_c21_np_s5e2"),
        (4096, "Q_sw_256x160_c21_clc_wLast"),
        (_INF, "Q_256x256_c21_clc_z16H_s6e2"),
    ),
    (12800, 2560): (
        (32, "deep_gemm"),
        (64, "Q_sw_256x128_c21_clc_wLast"),
        (128, "Q_128x256_c21_np_wLast"),
        (256, "Q_256x192_k64_c21_np_xLwF"),
        (512, "Q_256x192_c21_clc_z16N_wLast"),
        (_INF, "Q_256x256_c21_clc_z16N_s6e2_xFirst_wLast"),
    ),
}

# Complete set of 16B-aligned (N % 8 == 0, K % 16 == 0) Qwen3.8 & Qwen4-35B vLLM
# BF16 linear shapes across TP={1,2,4,8} routed onto 0-ULP SM100 CuTe/DeepGEMM.
QWEN4_35B_VLLM_SM100_SHAPES: frozenset[tuple[int, int]] = frozenset(
    {
        *QWEN4_35B_SM100_DISPATCH.keys(),
        QWEN4_35B_HEAD_SHAPE,
        QWEN4_35B_TP2_HEAD_SHAPE,
        QWEN4_35B_TP4_HEAD_SHAPE,
        QWEN4_35B_TP8_HEAD_SHAPE,
        QWEN4_35B_PLE_VALUE_SHAPE,
    }
)

QWEN38_VLLM_SM100_SHAPES: frozenset[tuple[int, int]] = frozenset(
    {
        *QWEN38_SM100_DISPATCH.keys(),
        *QWEN38_VLLM_EXTRA_SM100_DISPATCH.keys(),
        *QWEN4_35B_VLLM_SM100_SHAPES,
        QWEN38_TP4_HEAD_SHAPE,
        QWEN38_HEAD_SHAPE,
        QWEN38_PLE_VALUE_SHAPE,
        # TP=1 / TP=2 / TP=8 GDN, QSA merged, and LM-head shards (exact 0-ULP via deep_gemm):
        (16384, 2560),
        (8192, 2560),
        (2048, 2560),
        (96, 2560),
        (13952, 2560),
        (6656, 2560),
        (2688, 2560),
        (124160, 2560),
        (31040, 2560),
    }
)


def select_qwen38_vllm_spec(
    n: int,
    k: int,
    m: int,
    *,
    device: torch.device | int | None = None,
) -> str:
    """Select the calibrated 0-ULP SM100/SM103 linear spec for a Qwen3.8/Qwen4-35B vLLM BF16 projection."""
    if m < 0:
        raise ValueError(f"Qwen3.8 vLLM SM100 linear requires M >= 0, got {m}")
    nk = (int(n), int(k))
    if nk in _TP4_HEAD_SUPPORTED_SHAPES:
        return select_qwen38_tp4_head_spec(m)
    if nk in _HEAD_SUPPORTED_SHAPES:
        return select_qwen38_head_spec(m, nk[1])
    if nk == QWEN38_PLE_VALUE_SHAPE:
        return select_qwen38_ple_value_spec(m)
    if nk in QWEN38_VLLM_EXTRA_SM100_DISPATCH:
        return select_bucket_spec(m, nk[0], nk[1], QWEN38_VLLM_EXTRA_SM100_DISPATCH)
    if nk in QWEN4_FAMILY_SM100_DISPATCH:
        custom_key = _select_qwen38_attn_custom_spec(nk[0], nk[1], m)
        if custom_key is not None:
            return custom_key
        return select_qwen38_spec(nk[0], nk[1], m, device=device)
    if nk in QWEN38_VLLM_SM100_SHAPES:
        return DEFAULT_SPEC
    raise ValueError(f"Unsupported Qwen3.8 vLLM SM100 linear shape (N, K)={nk}")


def run_qwen38_vllm_sm100_linear_into(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    *,
    load_deep_gemm_fn: Callable[[], Any] | None = None,
) -> None:
    """Execute 0-ULP SM100 linear for Qwen3.8 vLLM BF16 projections into ``output``."""
    m = int(hidden_states.shape[0])
    if m == 0:
        return
    n, k = int(weight.shape[0]), int(weight.shape[1])
    torch.cuda.set_device(hidden_states.device)
    spec = select_qwen38_vllm_spec(n, k, m, device=hidden_states.device)
    loader = _load_deep_gemm if load_deep_gemm_fn is None else load_deep_gemm_fn
    run_qwen38_sm100_spec_into(
        hidden_states,
        weight,
        output,
        spec=spec,
        load_deep_gemm_fn=loader,
    )


__all__ = [
    "QWEN38_HEAD_SHAPE",
    "QWEN38_HEAD_SM100_DISPATCH",
    "QWEN38_HEAD_VOCAB_SIZE",
    "QWEN38_MOE_SHARED_SM100_DISPATCH",
    "QWEN38_N1_SM100_DISPATCH",
    "QWEN38_PLE_VALUE_SHAPE",
    "QWEN38_PLE_VALUE_SM100_DISPATCH",
    "QWEN38_SM100_CANDIDATE_SPECS",
    "QWEN38_SM100_DISPATCH",
    "QWEN38_SM100_SUPPORTED_SHAPES",
    "QWEN38_TP4_HEAD_SHAPE",
    "QWEN38_TP4_HEAD_SM100_DISPATCH",
    "QWEN38_TP4_HEAD_VOCAB_SIZE",
    "QWEN38_VLLM_EXTRA_SM100_DISPATCH",
    "QWEN38_VLLM_SM100_SHAPES",
    "QWEN4_35B_HEAD_SHAPE",
    "QWEN4_35B_HEAD_SM100_DISPATCH",
    "QWEN4_35B_MOE_SHARED_SM100_DISPATCH",
    "QWEN4_35B_PLE_VALUE_SHAPE",
    "QWEN4_35B_SM100_DISPATCH",
    "QWEN4_35B_SM100_SUPPORTED_SHAPES",
    "QWEN4_35B_TP2_HEAD_SHAPE",
    "QWEN4_35B_TP4_HEAD_SHAPE",
    "QWEN4_35B_TP8_HEAD_SHAPE",
    "QWEN4_35B_VLLM_SM100_SHAPES",
    "QWEN4_FAMILY_MOE_SHARED_SM100_DISPATCH",
    "QWEN4_FAMILY_N1_SM100_DISPATCH",
    "QWEN4_FAMILY_SM100_DISPATCH",
    "QWEN4_FAMILY_SM100_SUPPORTED_SHAPES",
    "run_qwen38_head_sm100_linear_into",
    "run_qwen38_head_sm100_linear_with_rowmax_into",
    "run_qwen38_n1_sm100_linear_into",
    "run_qwen38_ple_value_sm100_linear_into",
    "run_qwen38_sm100_linear_into",
    "run_qwen38_sm100_spec_into",
    "run_qwen38_tp4_head_sm100_linear_into",
    "run_qwen38_vllm_sm100_linear_into",
    "select_qwen38_head_spec",
    "select_qwen38_n1_spec",
    "select_qwen38_ple_value_spec",
    "select_qwen38_spec",
    "select_qwen38_tp4_head_spec",
    "select_qwen38_vllm_spec",
    "validate_qwen38_sm100_inputs",
]
