# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Native SM100 CuTe DSL (tcgen05 + TMEM + TMA) backward kernels for Gated Delta Net (GDN).

Replaces the hottest Triton stages in ``sm100_backward.py`` on SM100/B200 with
self-contained CuTe DSL kernels (zero ``tilelang``, zero non-I/O environment switches,
persistent NVMe AOT caching via ``load_or_compile_cute_aot``, full 64-bit addressing
through ``L = 327,680`` and arbitrary ``+1``/packed varlen lengths).
"""

from __future__ import annotations

from .fused_bwd import CuteFusedGdrBwdSm100, cute_fused_gdr_bwd_sm100
from .kkt_solve import CuteKktSolve64Sm100, cute_kkt_solve_64_sm100
from .prepare_h import CutePrepareHSm100, cute_recompute_h_sm100

__all__ = [
    "CuteFusedGdrBwdSm100",
    "CuteKktSolve64Sm100",
    "CutePrepareHSm100",
    "cute_fused_gdr_bwd_sm100",
    "cute_kkt_solve_64_sm100",
    "cute_recompute_h_sm100",
]
