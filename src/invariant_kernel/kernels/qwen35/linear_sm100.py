# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 BF16 dense linear dispatch table for Qwen3.5-35B-A3B.

All entries select Lean, QuACK, or DeepGEMM specs in :mod:`._sm100_linear_core`
that preserve exact sequential ``UMMA_K = 16`` BF16->FP32 TMEM accumulation
and single FP32->BF16 rounding, producing 0-ULP bitwise identical outputs to
``deep_gemm.bf16_gemm_nt(..., compiled_dims="nk")``.  ``(1, 2048)``
(``shared_expert_scalar_gate``) is excluded because ``N == 1`` uses the fixed
Triton matmul path in :mod:`.qwen35_linear`.
"""

from __future__ import annotations

from ..common.linear.sm100_core import (
    CANDIDATE_SPEC_KEYS,
    DEFAULT_SPEC,
    Sm100LinearDispatcher,
    _INF,
)
from .linear import QWEN35_BF16_LINEAR_SHAPES, _load_deep_gemm

QWEN35_SM100_SUPPORTED_SHAPES: dict[tuple[int, int], str] = {
    shape: op_name
    for shape, op_name in QWEN35_BF16_LINEAR_SHAPES.items()
    if shape[0] != 1
}

# Shape (N, K) -> ordered (m_max_inclusive, spec_key) dispatch schedule.
# All entries produce exact 0-ULP identical bits to DeepGEMM (compiled_dims="nk").
QWEN35_SM100_DISPATCH: dict[tuple[int, int], tuple[tuple[int, str], ...]] = {
    (12352, 2048): (  # isoexec_gdn_qkvzba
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
    ),
    (8192, 2048): (  # gdn_qkv_or_attention_q_gate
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
    ),
    (4096, 2048): (  # gdn_z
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
    ),
    (32, 2048): (  # gdn_a_or_b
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
    ),
    (512, 2048): (  # attention_k_or_v_or_shared_gate_up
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
    ),
    (256, 2048): (  # moe_router_bf16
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
    ),
    (2048, 4096): (  # gdn_or_attention_output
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
    ),
    (2048, 512): (  # shared_expert_down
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
    ),
    (248320, 2048): (  # lm_head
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
    ),
}

# SM103-only tuned LT_* overrides (keeps B200 QWEN35_SM100_DISPATCH byte-identical).
QWEN35_SM103_DISPATCH_OVERRIDES: dict[tuple[int, int], tuple[tuple[int, str], ...]] = {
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
        for m, s in QWEN35_SM100_DISPATCH[(4096, 2048)]
    ),
    (2048, 4096): tuple(
        (m, "LT_256x128_k64_c21_e64_es2_t8_xFwL") if m == 1024 else (m, s)
        for m, s in QWEN35_SM100_DISPATCH[(2048, 4096)]
    ),
    (2048, 512): tuple(
        (m, "LT_256x128_k64_c21_e64_es2_t8_xFwL") if m == 1024 else (m, s)
        for m, s in QWEN35_SM100_DISPATCH[(2048, 512)]
    ),
}

QWEN35_SM100_CANDIDATE_SPECS: tuple[str, ...] = CANDIDATE_SPEC_KEYS

_DISPATCHER = Sm100LinearDispatcher(
    model_name="Qwen3.5",
    dispatch_by_nk=QWEN35_SM100_DISPATCH,
    default_spec=DEFAULT_SPEC,
    default_load_deep_gemm_fn=_load_deep_gemm,
    sm103_dispatch_by_nk=QWEN35_SM103_DISPATCH_OVERRIDES,
)
select_qwen35_spec = _DISPATCHER.select_spec
validate_qwen35_sm100_inputs = _DISPATCHER.validate_inputs
run_qwen35_sm100_linear_into = _DISPATCHER.run_validated_into


__all__ = [
    "QWEN35_SM100_CANDIDATE_SPECS",
    "QWEN35_SM100_DISPATCH",
    "QWEN35_SM100_SUPPORTED_SHAPES",
    "run_qwen35_sm100_linear_into",
    "select_qwen35_spec",
    "validate_qwen35_sm100_inputs",
]
