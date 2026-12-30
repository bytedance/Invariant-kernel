# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared SM100 BF16 dense linear execution core (Lean UMMA, QuACK, DeepGEMM).

All kernels in this module preserve exact sequential ``UMMA_K = 16`` BF16->FP32
TMEM accumulation and single FP32->BF16 rounding, producing 0-ULP bitwise
identical outputs to ``deep_gemm.bf16_gemm_nt(..., compiled_dims="nk")``.
"""

from __future__ import annotations

from collections.abc import Callable, Container, Mapping
from dataclasses import dataclass
import math
from pathlib import Path
import threading
from typing import Any

import torch

from ..arch import DEFAULT_BLACKWELL_SM_COUNT, is_sm100, is_sm103, sm_count as _arch_sm_count
from ..cute_aot_cache import load_or_compile_cute_aot


DEFAULT_SPEC = "deep_gemm"
DEFAULT_DEEPGEMM_KEY = DEFAULT_SPEC
DEFAULT_SOFTCAP30_SPEC = "Q_256x256_c21_clc_s6_e2"
DEEPGEMM_NK_KEYS: frozenset[str] = frozenset({"deep_gemm", "dg_nk"})
DEEPGEMM_SPEC_KEYS: frozenset[str] = frozenset({"deep_gemm", "dg_nk", "dg_mnk"})

_INF = 1 << 60
INF_M = _INF

_EVICT_POLICY_HINTS: dict[str, int] = {
    "first": 0x12F0000000000000,
    "last": 0x14F0000000000000,
}
EVICT_POLICY_HINTS = _EVICT_POLICY_HINTS

_QUACK_COMPILE_LOCK = threading.Lock()
_LEAN_COMPILE_LOCK = threading.Lock()
_RUNNER_COMPILE_LOCK = threading.Lock()
_F32_RUNNER_CACHE: dict[tuple[Any, ...], Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]] = {}


def _validate_2cta_tile_n(cluster_m: int, tile_n: int, *, context: str) -> None:
    """Reject 2-CTA MMA tile_n values that trigger CUTLASS TMA-B MLIR SIGABRT."""
    if cluster_m % 2 == 0 and (tile_n <= 0 or (tile_n > 16 and tile_n % 32 != 0)):
        raise ValueError(
            f"{context}: 2-CTA MMA (cluster_m={cluster_m}) requires tile_n == 16 or "
            f"tile_n % 32 == 0, got tile_n={tile_n}"
        )


@dataclass(frozen=True)
class _LeanSpec:
    """Configuration for a lightweight SM100 UMMA CuTe DSL GEMM kernel."""

    mma_tiler_mnk: tuple[int, int, int]
    cluster_shape_mn: tuple[int, int]
    swap_ab: bool = False
    ab_stage: int | None = None
    early_pdl_tail: int = 1
    occupancy: int = 1
    num_warps: int = 4
    use_pdl: bool = True
    evict_a: str | None = None
    evict_b: str | None = None
    tma_store: bool = False
    epi_stage: int = 2
    epi_tile_n: int | None = None
    static_k_tiles: int | None = None

    def __post_init__(self) -> None:
        if self.tma_store:
            # TMA-store Lean kernels use cute.select(..., mode=[0, 1, 2]) instead of
            # cute.slice_, unlocking 2-CTA tile_n % 32 == 16 (e.g. 80, 144) on SM100.
            tile_n = self.mma_tiler_mnk[1]
            if self.cluster_shape_mn[0] % 2 == 0 and (tile_n <= 0 or tile_n % 16 != 0):
                raise ValueError(
                    f"_LeanSpec(tma_store=True): 2-CTA MMA (cluster_m={self.cluster_shape_mn[0]}) "
                    f"requires tile_n > 0 and tile_n % 16 == 0, got tile_n={tile_n}"
                )
        else:
            _validate_2cta_tile_n(
                self.cluster_shape_mn[0],
                self.mma_tiler_mnk[1],
                context="_LeanSpec",
            )


@dataclass(frozen=True)
class _QuackSpec:
    """Configuration for a persistent/CLC QuACK SM100 GEMM kernel."""

    tile_m: int
    tile_n: int
    cluster_m: int
    cluster_n: int
    swap_ab: bool = False
    persistent: bool = True
    dynamic: bool = True
    swizzle: int = 8
    raster: str = "Heuristic"  # "Heuristic" | "AlongM" | "AlongN"
    tile_k: int = 64
    use_pdl: bool = True
    ab_stage: int | None = None
    epi_stage: int | None = None
    acc_stage: int | None = None
    occupancy: int = 1
    evict_a: str | None = None
    evict_b: str | None = None

    def __post_init__(self) -> None:
        _validate_2cta_tile_n(self.cluster_m, self.tile_n, context="_QuackSpec")


LeanSpec = _LeanSpec
QuackSpec = _QuackSpec

_LEAN_SPECS: dict[str, _LeanSpec] = {
    "L_64x8_s12_t2": _LeanSpec((64, 8, 128), (1, 1), swap_ab=True, ab_stage=None, early_pdl_tail=2),
    "L_64x8_s12_t2_wFirst": _LeanSpec((64, 8, 128), (1, 1), swap_ab=True, ab_stage=None, early_pdl_tail=2, evict_a="first"),
    "L_64x8_s8_t2": _LeanSpec((64, 8, 128), (1, 1), swap_ab=True, ab_stage=8, early_pdl_tail=2),
    "L_64x8_s8_t2_wFirst_xLast": _LeanSpec((64, 8, 128), (1, 1), swap_ab=True, ab_stage=8, early_pdl_tail=2, evict_a="first", evict_b="last"),
    "L_64x16_s11_t1": _LeanSpec((64, 16, 128), (1, 1), swap_ab=True, ab_stage=None, early_pdl_tail=1),
    "L_64x16_s11_t2_wFirst_xLast": _LeanSpec((64, 16, 128), (1, 1), swap_ab=True, ab_stage=None, early_pdl_tail=2, evict_a="first", evict_b="last"),
    "L_sw_64x16_c11_k64_t4": _LeanSpec((64, 16, 64), (1, 1), swap_ab=True, ab_stage=None, early_pdl_tail=4),
    "L_sw_64x32_c11": _LeanSpec((64, 32, 128), (1, 1), swap_ab=True, ab_stage=None, early_pdl_tail=2),
    "L_sw_64x32_c11_wFirst_xLast": _LeanSpec((64, 32, 128), (1, 1), swap_ab=True, ab_stage=None, early_pdl_tail=2, evict_a="first", evict_b="last"),
    "L_sw_64x32_c11_t4": _LeanSpec((64, 32, 128), (1, 1), swap_ab=True, ab_stage=None, early_pdl_tail=4),
    "L_sw_64x32_c11_k64_t4": _LeanSpec((64, 32, 64), (1, 1), swap_ab=True, ab_stage=None, early_pdl_tail=4),
    "L_sw_64x48_c11": _LeanSpec((64, 48, 128), (1, 1), swap_ab=True, ab_stage=None, early_pdl_tail=2),
    "L_sw_64x48_c11_wFirst_xLast": _LeanSpec((64, 48, 128), (1, 1), swap_ab=True, ab_stage=None, early_pdl_tail=2, evict_a="first", evict_b="last"),
    "L_sw_64x48_c11_k64_t8_wFirst_xLast": _LeanSpec((64, 48, 64), (1, 1), swap_ab=True, ab_stage=None, early_pdl_tail=8, evict_a="first", evict_b="last"),
    "L_64x32_c11": _LeanSpec((64, 32, 128), (1, 1), swap_ab=False, ab_stage=None, early_pdl_tail=2),
    "L_64x32_c11_xLast_wFirst": _LeanSpec((64, 32, 128), (1, 1), swap_ab=False, ab_stage=None, early_pdl_tail=2, evict_a="last", evict_b="first"),
    "L_64x64_c11_k64": _LeanSpec((64, 64, 64), (1, 1), swap_ab=False, ab_stage=None, early_pdl_tail=2),
    "L_64x64_k128_c11_t4": _LeanSpec((64, 64, 128), (1, 1), swap_ab=False, ab_stage=None, early_pdl_tail=4),
    "L_sw_128x32_c21": _LeanSpec((128, 32, 128), (2, 1), swap_ab=True, ab_stage=None, early_pdl_tail=2),
    "L_sw_128x32_c21_wFirst_xLast": _LeanSpec((128, 32, 128), (2, 1), swap_ab=True, ab_stage=None, early_pdl_tail=2, evict_a="first", evict_b="last"),
    "L_sw_128x64_c21": _LeanSpec((128, 64, 128), (2, 1), swap_ab=True, ab_stage=None, early_pdl_tail=2),
    "L_sw_128x64_c21_t8": _LeanSpec((128, 64, 128), (2, 1), swap_ab=True, ab_stage=None, early_pdl_tail=8),
    "L_sw_128x96_c21_wFirst_xLast": _LeanSpec((128, 96, 128), (2, 1), swap_ab=True, ab_stage=None, early_pdl_tail=2, evict_a="first", evict_b="last"),
    "L_128x32_c21": _LeanSpec((128, 32, 128), (2, 1), swap_ab=False, ab_stage=None, early_pdl_tail=2),
    "L_128x64_c21_t2": _LeanSpec((128, 64, 128), (2, 1), swap_ab=False, ab_stage=None, early_pdl_tail=2),
    "L_128x64_c21_s9_t8": _LeanSpec((128, 64, 128), (2, 1), swap_ab=False, ab_stage=9, early_pdl_tail=8),
    "L_128x64_c21_s9_t4": _LeanSpec((128, 64, 128), (2, 1), swap_ab=False, ab_stage=9, early_pdl_tail=4),
    "L_128x64_c21_s9_t2_xLast_wFirst": _LeanSpec((128, 64, 128), (2, 1), swap_ab=False, ab_stage=9, early_pdl_tail=2, evict_a="last", evict_b="first"),
    "L_128x64_c21_s9_t4_xLast_wFirst": _LeanSpec((128, 64, 128), (2, 1), swap_ab=False, ab_stage=9, early_pdl_tail=4, evict_a="last", evict_b="first"),
    "L_128x64_c21_s9_t1": _LeanSpec((128, 64, 128), (2, 1), swap_ab=False, ab_stage=9, early_pdl_tail=1),
    "L_128x64_c21_s9_t0": _LeanSpec((128, 64, 128), (2, 1), swap_ab=False, ab_stage=9, early_pdl_tail=0),
    "L_128x64_c21_s9_t12": _LeanSpec((128, 64, 128), (2, 1), swap_ab=False, ab_stage=9, early_pdl_tail=12),
    "L_128x128_c21_t0": _LeanSpec((128, 128, 128), (2, 1), swap_ab=False, ab_stage=None, early_pdl_tail=0),
    "L_128x128_c21_s6_t4": _LeanSpec((128, 128, 128), (2, 1), swap_ab=False, ab_stage=6, early_pdl_tail=4),
    "L_128x128_c21_s7_t8": _LeanSpec((128, 128, 128), (2, 1), swap_ab=False, ab_stage=7, early_pdl_tail=8),
    "L_128x128_c21_s8_t1": _LeanSpec((128, 128, 128), (2, 1), swap_ab=False, ab_stage=8, early_pdl_tail=1),
    "L_128x128_c21_s8_t1_wLast": _LeanSpec((128, 128, 128), (2, 1), swap_ab=False, ab_stage=8, early_pdl_tail=1, evict_b="last"),
    "L_128x128_c21_s8_t1_xLast_wFirst": _LeanSpec((128, 128, 128), (2, 1), swap_ab=False, ab_stage=8, early_pdl_tail=1, evict_a="last", evict_b="first"),
    "L_128x128_c21_s8_t2": _LeanSpec((128, 128, 128), (2, 1), swap_ab=False, ab_stage=8, early_pdl_tail=2),
    "L_128x128_c21_s8_t4": _LeanSpec((128, 128, 128), (2, 1), swap_ab=False, ab_stage=8, early_pdl_tail=4),
    "L_128x128_c21_s8_t8": _LeanSpec((128, 128, 128), (2, 1), swap_ab=False, ab_stage=8, early_pdl_tail=8),
    "L_128x128_k64_c22_t0": _LeanSpec((128, 128, 64), (2, 2), swap_ab=False, ab_stage=None, early_pdl_tail=0),
    "L_64x32_k64_c11_occ2": _LeanSpec((64, 32, 64), (1, 1), swap_ab=False, ab_stage=None, early_pdl_tail=2, occupancy=2),
    "L_64x48_k64_c11_occ2": _LeanSpec((64, 48, 64), (1, 1), swap_ab=False, ab_stage=None, early_pdl_tail=2, occupancy=2),
    "L_64x64_k64_c11_occ2_s6": _LeanSpec((64, 64, 64), (1, 1), swap_ab=False, ab_stage=6, early_pdl_tail=2, occupancy=2),
    "L_64x48_k32_c11_occ2": _LeanSpec((64, 48, 32), (1, 1), swap_ab=False, ab_stage=6, early_pdl_tail=1, occupancy=2),
    "L_64x80_k32_c11_occ2": _LeanSpec((64, 80, 32), (1, 1), swap_ab=False, ab_stage=6, early_pdl_tail=1, occupancy=2),
    "L_sw_128x64_c21_wFirst_xLast": _LeanSpec((128, 64, 128), (2, 1), swap_ab=True, ab_stage=None, early_pdl_tail=2, evict_a="first", evict_b="last"),
    "L_128x96_k64_c41_t8_xLast_wFirst": _LeanSpec((128, 96, 64), (4, 1), swap_ab=False, ab_stage=None, early_pdl_tail=8, evict_a="last", evict_b="first"),
    "L_128x96_k128_c21_t2_xLast_wFirst": _LeanSpec((128, 96, 128), (2, 1), swap_ab=False, ab_stage=None, early_pdl_tail=2, evict_a="last", evict_b="first"),
    "L_128x128_k64_c41_t4_xLast_wFirst": _LeanSpec((128, 128, 64), (4, 1), swap_ab=False, ab_stage=None, early_pdl_tail=4, evict_a="last", evict_b="first"),
    "L_256x128_k64_c21_t4_xLast_wFirst": _LeanSpec((256, 128, 64), (2, 1), swap_ab=False, ab_stage=None, early_pdl_tail=4, evict_a="last", evict_b="first"),
    "LT_128x64_k128_c21_e64_es2_t4_xLwF": _LeanSpec((128, 64, 128), (2, 1), swap_ab=False, ab_stage=None, early_pdl_tail=4, evict_a="last", evict_b="first", tma_store=True, epi_stage=2, epi_tile_n=64),
    "LT_128x96_k64_c21_e32_es3_t8": _LeanSpec((128, 96, 64), (2, 1), swap_ab=False, ab_stage=None, early_pdl_tail=8, tma_store=True, epi_stage=3, epi_tile_n=32),
    "LT_128x128_k64_c21_e64_es2_t8_xLwF": _LeanSpec((128, 128, 64), (2, 1), swap_ab=False, ab_stage=None, early_pdl_tail=8, evict_a="last", evict_b="first", tma_store=True, epi_stage=2, epi_tile_n=64),
    "LT_256x128_k64_c21_e64_es2_t8_xFwL": _LeanSpec((256, 128, 64), (2, 1), swap_ab=False, ab_stage=None, early_pdl_tail=8, evict_a="first", evict_b="last", tma_store=True, epi_stage=2, epi_tile_n=64),
    "LT_256x256_k64_c21_e64_es2_t8_xFwL": _LeanSpec((256, 256, 64), (2, 1), swap_ab=False, ab_stage=None, early_pdl_tail=8, evict_a="first", evict_b="last", tma_store=True, epi_stage=2, epi_tile_n=64),
}

_QUACK_SPECS: dict[str, _QuackSpec] = {
    "Q_sw_128x256_c21_clc_z8H": _QuackSpec(128, 256, 2, 1, swap_ab=True, persistent=True, dynamic=True, swizzle=8, raster="Heuristic"),
    "Q_sw_256x128_c21_clc_wLast": _QuackSpec(256, 128, 2, 1, swap_ab=True, persistent=True, dynamic=True, swizzle=8, raster="AlongN", tile_k=64, evict_a="last"),
    "Q_sw_256x160_c21_clc": _QuackSpec(256, 160, 2, 1, swap_ab=True, persistent=True, dynamic=True, swizzle=8, raster="Heuristic"),
    "Q_sw_256x160_c21_clc_wLast": _QuackSpec(256, 160, 2, 1, swap_ab=True, persistent=True, dynamic=True, swizzle=8, raster="Heuristic", tile_k=64, evict_a="last"),
    "Q_sw_256x256_c21_clc_z4M": _QuackSpec(256, 256, 2, 1, swap_ab=True, persistent=True, dynamic=True, swizzle=4, raster="AlongM"),
    "Q_sw_256x256_c21_clc_z16N": _QuackSpec(256, 256, 2, 1, swap_ab=True, persistent=True, dynamic=True, swizzle=16, raster="AlongN"),
    "Q_sw_256x256_c21_clc_z32M": _QuackSpec(256, 256, 2, 1, swap_ab=True, persistent=True, dynamic=True, swizzle=32, raster="AlongM"),
    "Q_sw_256x256_c21_clc_z16H_s6e2": _QuackSpec(256, 256, 2, 1, swap_ab=True, persistent=True, dynamic=True, swizzle=16, raster="Heuristic", ab_stage=6, epi_stage=2),
    "Q_128x256_c21_np_wLast": _QuackSpec(128, 256, 2, 1, swap_ab=False, persistent=False, dynamic=False, swizzle=8, raster="Heuristic", tile_k=64, evict_b="last"),
    "Q_256x128_c21_clc_s8e2_wLast": _QuackSpec(256, 128, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=8, raster="AlongM", tile_k=64, ab_stage=8, epi_stage=2, evict_b="last"),
    "Q_256x256_c21_clc_z1M": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=1, raster="AlongM"),
    "Q_256x256_c21_clc_z4M": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=4, raster="AlongM"),
    "Q_256x256_c21_clc_z8M": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=8, raster="AlongM"),
    "Q_256x256_c21_clc_z1N": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=1, raster="AlongN"),
    "Q_256x256_c21_clc_z8N": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=8, raster="AlongN"),
    "Q_256x256_c21_clc_z16N": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=16, raster="AlongN"),
    "Q_256x256_c21_clc_z16H": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=16, raster="Heuristic"),
    "Q_256x256_c21_clc_s6_e2": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=8, raster="AlongM", ab_stage=6, epi_stage=2),
    "Q_256x256_c21_clc_s6e2_wLast": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=8, raster="AlongM", ab_stage=6, epi_stage=2, evict_b="last"),
    "Q_256x256_c21_clc_z1M_s6e2": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=1, raster="AlongM", ab_stage=6, epi_stage=2),
    "Q_256x256_c21_clc_z4M_s6e2": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=4, raster="AlongM", ab_stage=6, epi_stage=2),
    "Q_256x256_c21_clc_s5_e2": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=8, raster="AlongM", ab_stage=5, epi_stage=2),
    "Q_256x256_c21_clc_z8N_s5e2": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=8, raster="AlongN", ab_stage=5, epi_stage=2),
    "Q_256x256_c21_clc_z8N_s6e2": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=8, raster="AlongN", ab_stage=6, epi_stage=2),
    "Q_256x256_c21_clc_z8H_s6e2": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=8, raster="Heuristic", ab_stage=6, epi_stage=2),
    "Q_256x256_c21_clc_z8H_s6e2_wLast": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=8, raster="Heuristic", ab_stage=6, epi_stage=2, evict_b="last"),
    "Q_256x256_k64_c21_clc_z4N_s5e2": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=4, raster="AlongN", ab_stage=5, epi_stage=2),
    "Q_256x256_k64_c21_clc_z16N_s5e2": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=16, raster="AlongN", ab_stage=5, epi_stage=2),
    "Q_256x256_k64_c21_clc_z8M_s6e2": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=8, raster="AlongM", ab_stage=6, epi_stage=2),
    "Q_256x256_k64_c21_clc_z4M_s6e2": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=4, raster="AlongM", ab_stage=6, epi_stage=2),
    "Q_256x128_k64_c21_np": _QuackSpec(256, 128, 2, 1, swap_ab=False, persistent=False, dynamic=False, swizzle=1, raster="Heuristic", tile_k=64),
    "Q_256x128_k64_c21_np_s8e2": _QuackSpec(256, 128, 2, 1, swap_ab=False, persistent=False, dynamic=False, swizzle=1, raster="Heuristic", tile_k=64, ab_stage=8, epi_stage=2),
    "Q_256x192_k64_c21_clc_z8N": _QuackSpec(256, 192, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=8, raster="AlongN", tile_k=64),
    "Q_256x192_c21_clc_z1M_wLast": _QuackSpec(256, 192, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=1, raster="AlongM", tile_k=64, evict_b="last"),
    "Q_256x192_c21_clc_z4M_wLast": _QuackSpec(256, 192, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=4, raster="AlongM", tile_k=64, evict_b="last"),
    "Q_256x192_c21_clc_z8N_wLast": _QuackSpec(256, 192, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=8, raster="AlongN", tile_k=64, evict_b="last"),
    "Q_256x192_c21_clc_z16N_wLast": _QuackSpec(256, 192, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=16, raster="AlongN", tile_k=64, evict_b="last"),
    "Q_256x224_c21_clc_wLast": _QuackSpec(256, 224, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=8, raster="Heuristic", tile_k=64, evict_b="last"),
    "Q_256x256_c21_st_z8M": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=False, swizzle=8, raster="AlongM"),
    "Q_256x256_c21_st_z16H": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=False, swizzle=16, raster="Heuristic"),
    "Q_256x256_c21_np": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=False, dynamic=False, swizzle=8, raster="Heuristic"),
    "Q_256x256_c22_st_z4M": _QuackSpec(256, 256, 2, 2, swap_ab=False, persistent=True, dynamic=False, swizzle=4, raster="AlongM"),
    "Q_256x192_c21_clc_z1M": _QuackSpec(256, 192, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=1, raster="AlongM"),
    "Q_256x192_c21_clc_z4M": _QuackSpec(256, 192, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=4, raster="AlongM"),
    "Q_128x128_c22_st_z1N": _QuackSpec(128, 128, 2, 2, swap_ab=False, persistent=True, dynamic=False, swizzle=1, raster="AlongN"),
    "Q_128x128_c21_np": _QuackSpec(128, 128, 2, 1, swap_ab=False, persistent=False, dynamic=False, swizzle=1, raster="Heuristic"),
    "Q_sw_256x256_c21_clc_z4N": _QuackSpec(256, 256, 2, 1, swap_ab=True, persistent=True, dynamic=True, swizzle=4, raster="AlongN"),
    "Q_sw_256x256_c21_clc_z8N": _QuackSpec(256, 256, 2, 1, swap_ab=True, persistent=True, dynamic=True, swizzle=8, raster="AlongN"),
    "Q_256x256_k64_c21_np_s5e2": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=False, dynamic=False, swizzle=1, raster="Heuristic", tile_k=64, ab_stage=5, epi_stage=2),
    "Q_256x256_k64_c21_np_z4N": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=False, dynamic=False, swizzle=4, raster="AlongN", tile_k=64),
    "Q_128x256_k64_c11_np": _QuackSpec(128, 256, 1, 1, swap_ab=False, persistent=False, dynamic=False, swizzle=1, raster="Heuristic", tile_k=64),
    "Q_sw_256x256_k64_c21_clc_z8N_s6e2": _QuackSpec(256, 256, 2, 1, swap_ab=True, persistent=True, dynamic=True, swizzle=8, raster="AlongN", tile_k=64, ab_stage=6, epi_stage=2),
    "Q_256x256_c21_clc_z8M_s6e1": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=8, raster="AlongM", ab_stage=6, epi_stage=1),
    "Q_256x256_c21_clc_z16H_s6e2": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=16, raster="Heuristic", ab_stage=6, epi_stage=2),
    "Q_256x256_c21_clc_z16N_s6e2_wLast": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=16, raster="AlongN", ab_stage=6, epi_stage=2, evict_b="last"),
    "Q_256x128_k64_c22_np": _QuackSpec(256, 128, 2, 2, swap_ab=False, persistent=False, dynamic=False, swizzle=1, raster="Heuristic", tile_k=64),
    "Q_256x256_k64_c22_np_s6e2": _QuackSpec(256, 256, 2, 2, swap_ab=False, persistent=False, dynamic=False, swizzle=1, raster="Heuristic", tile_k=64, ab_stage=6, epi_stage=2),
    "Q_256x128_k64_c21_np_s8e2_wLast": _QuackSpec(256, 128, 2, 1, swap_ab=False, persistent=False, dynamic=False, swizzle=1, raster="Heuristic", tile_k=64, ab_stage=8, epi_stage=2, evict_b="last"),
    "Q_256x128_k64_c21_np_s8e2_xFirst_wLast": _QuackSpec(256, 128, 2, 1, swap_ab=False, persistent=False, dynamic=False, swizzle=1, raster="Heuristic", tile_k=64, ab_stage=8, epi_stage=2, evict_a="first", evict_b="last"),
    "Q_256x160_k64_c21_np_wLast": _QuackSpec(256, 160, 2, 1, swap_ab=False, persistent=False, dynamic=False, swizzle=1, raster="Heuristic", tile_k=64, evict_b="last"),
    "Q_256x160_k64_c21_np_xFirst_wLast": _QuackSpec(256, 160, 2, 1, swap_ab=False, persistent=False, dynamic=False, swizzle=1, raster="Heuristic", tile_k=64, evict_a="first", evict_b="last"),
    "Q_256x256_k64_c21_np_s6e4_acc1_wLast": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=False, dynamic=False, swizzle=1, raster="Heuristic", tile_k=64, ab_stage=6, epi_stage=4, acc_stage=1, evict_b="last"),
    "Q_256x256_k64_c21_np_s6e4_acc1_xFirst_wLast": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=False, dynamic=False, swizzle=1, raster="Heuristic", tile_k=64, ab_stage=6, epi_stage=4, acc_stage=1, evict_a="first", evict_b="last"),
    "Q_256x256_c21_clc_s5_e2_wLast": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=8, raster="AlongM", ab_stage=5, epi_stage=2, evict_b="last"),
    "Q_256x256_c21_clc_z16M_s6e1": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=16, raster="AlongM", ab_stage=6, epi_stage=1),
    "Q_256x256_c21_clc_z16M_s6e1_wLast": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=16, raster="AlongM", ab_stage=6, epi_stage=1, evict_b="last"),
    "Q_128x256_c11_np_s8e2_wLast": _QuackSpec(128, 256, 1, 1, swap_ab=False, persistent=False, dynamic=False, swizzle=8, raster="Heuristic", ab_stage=8, epi_stage=2, evict_b="last"),
    "Q_128x256_c11_np_acc1_wLast": _QuackSpec(128, 256, 1, 1, swap_ab=False, persistent=False, dynamic=False, swizzle=8, raster="Heuristic", acc_stage=1, evict_b="last"),
    "Q_256x128_c21_np_acc1_wLast": _QuackSpec(256, 128, 2, 1, swap_ab=False, persistent=False, dynamic=False, swizzle=8, raster="Heuristic", acc_stage=1, evict_b="last"),
    "Q_256x192_c21_clc_s7e1_wLast": _QuackSpec(256, 192, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=8, raster="Heuristic", ab_stage=7, epi_stage=1, evict_b="last"),
    "Q_256x192_c21_clc_z8N_s7e1_wLast": _QuackSpec(256, 192, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=8, raster="AlongN", ab_stage=7, epi_stage=1, evict_b="last"),
    "Q_256x192_c21_clc_z4M_s7e1_wLast": _QuackSpec(256, 192, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=4, raster="AlongM", ab_stage=7, epi_stage=1, evict_b="last"),
    "Q_256x256_c21_clc_z1M_s6e2_wLast": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=1, raster="AlongM", ab_stage=6, epi_stage=2, evict_b="last"),
    "Q_256x256_c21_clc_z4M_s6e2_wLast": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=4, raster="AlongM", ab_stage=6, epi_stage=2, evict_b="last"),
    "Q_256x256_c21_clc_z8N_s7e1_wLast": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=8, raster="AlongN", ab_stage=7, epi_stage=1, evict_b="last"),
    "Q_256x256_c21_clc_z8H_s7e1_wLast": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=8, raster="Heuristic", ab_stage=7, epi_stage=1, evict_b="last"),
    "Q_256x256_c21_st_z8H_s6e2_wLast": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=False, swizzle=8, raster="Heuristic", ab_stage=6, epi_stage=2, evict_b="last"),
    "Q_256x256_c21_clc_z8N_s6e2_xFirst_wLast": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=8, raster="AlongN", ab_stage=6, epi_stage=2, evict_a="first", evict_b="last"),
    "Q_256x256_c21_clc_z1M_s6e2_xFirst_wLast": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=1, raster="AlongM", ab_stage=6, epi_stage=2, evict_a="first", evict_b="last"),
    "Q_256x256_c21_clc_z16H_s6e2_xFirst_wLast": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=16, raster="Heuristic", ab_stage=6, epi_stage=2, evict_a="first", evict_b="last"),
    "Q_256x256_c21_clc_z16N_s6e2_xFirst_wLast": _QuackSpec(256, 256, 2, 1, swap_ab=False, persistent=True, dynamic=True, swizzle=16, raster="AlongN", ab_stage=6, epi_stage=2, evict_a="first", evict_b="last"),
    "Q_sw_128x128_k64_c21_np_wFxL": _QuackSpec(128, 128, 2, 1, swap_ab=True, persistent=False, dynamic=False, swizzle=1, raster="Heuristic", tile_k=64, evict_a="first", evict_b="last"),
    "Q_128x128_k64_c22_np_xLwF": _QuackSpec(128, 128, 2, 2, swap_ab=False, persistent=False, dynamic=False, swizzle=1, raster="Heuristic", tile_k=64, evict_a="last", evict_b="first"),
    "Q_128x192_k64_c21_np_xLwF": _QuackSpec(128, 192, 2, 1, swap_ab=False, persistent=False, dynamic=False, swizzle=1, raster="Heuristic", tile_k=64, evict_a="last", evict_b="first"),
    "Q_128x192_k64_c22_np_xLwF": _QuackSpec(128, 192, 2, 2, swap_ab=False, persistent=False, dynamic=False, swizzle=1, raster="Heuristic", tile_k=64, evict_a="last", evict_b="first"),
    "Q_256x128_k64_c21_np_xLwF": _QuackSpec(256, 128, 2, 1, swap_ab=False, persistent=False, dynamic=False, swizzle=1, raster="Heuristic", tile_k=64, evict_a="last", evict_b="first"),
    "Q_256x160_k64_c21_np_xLwF": _QuackSpec(256, 160, 2, 1, swap_ab=False, persistent=False, dynamic=False, swizzle=1, raster="Heuristic", tile_k=64, evict_a="last", evict_b="first"),
    "Q_256x192_k64_c21_np_xLwF": _QuackSpec(256, 192, 2, 1, swap_ab=False, persistent=False, dynamic=False, swizzle=1, raster="Heuristic", tile_k=64, evict_a="last", evict_b="first"),
}

LEAN_SPECS = _LEAN_SPECS
QUACK_SPECS = _QUACK_SPECS
CANDIDATE_SPEC_KEYS: tuple[str, ...] = (DEFAULT_SPEC, *_LEAN_SPECS.keys(), *_QUACK_SPECS.keys())

_COMPILED_RUNNERS: dict[str, Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]] = {}
_COMPILED_SOFTCAP30_RUNNERS: dict[str, Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]] = {}
_LEAN_CLS: type | None = None
_LEAN_TMA_CLS: type | None = None


def try_load_deep_gemm(load_deep_gemm_fn: Callable[[], Any] | None) -> Any | None:
    """Resolve DeepGEMM via ``load_deep_gemm_fn``; return ``None`` only when uninstalled.

    Delegates caching to ``load_deep_gemm_fn`` (preserving ``.cache_clear()`` and
    ``sys.modules`` invalidation) and re-raises version/API mismatch errors fail-closed.
    """
    if load_deep_gemm_fn is None:
        return None
    try:
        return load_deep_gemm_fn()
    except (ImportError, RuntimeError) as exc:
        if isinstance(exc, ImportError) or isinstance(exc.__cause__, ImportError):
            return None
        raise


def _sm103_deep_gemm_fallback_probe_ms(n: int) -> tuple[int, ...]:
    """Representative M values covering every SM103 fallback bucket for AOT precompilation."""
    if n <= 128:
        return (64, 512, 2048)
    return (8, 16, 32, 64, 128, 257, 512, 1024, 2048, 4097)


def _select_sm_aware_fallback_spec(m: int, n: int, sm_count: int | None = None) -> str:
    """SM-count (148 vs 152) and N-divisibility aware 0-ULP fallback for 256 < M <= 1024."""
    sms = sm_count if (sm_count is not None and sm_count > 0) else (_arch_sm_count() or DEFAULT_BLACKWELL_SM_COUNT)
    max_clusters = max(1, sms // 2)

    cands: list[tuple[int, int, str, int]] = []
    if m <= 512:
        cands.append((128, 64, "LT_128x64_k128_c21_e64_es2_t4_xLwF", 0))
        cands.append((128, 128, "LT_128x128_k64_c21_e64_es2_t8_xLwF", 0))
    cands.append((256, 128, "LT_256x128_k64_c21_e64_es2_t8_xFwL", 0))
    if (sms < 152 and (n % 160 == 0 or n % 256 != 0)) or (
        sms >= 152 and n == 2560 and 512 <= m <= 1024
    ):
        cands.append((256, 160, "Q_256x160_k64_c21_np_wLast", 1))
    if n % 192 == 0:
        cands.append((256, 192, "Q_256x192_c21_clc_s7e1_wLast", 1))
    cands.append((256, 256, "LT_256x256_k64_c21_e64_es2_t8_xFwL", 0))

    best_key = cands[0][2]
    best_rank: tuple[int, int, int, int] | None = None
    for tm, tn, key, is_quack in cands:
        tiles_m = (m + tm - 1) // tm
        tiles_n = (n + tn - 1) // tn
        clusters = tiles_m * tiles_n
        waves = (clusters + max_clusters - 1) // max_clusters
        wave_cost = waves * (tm * tn + 128 * (tm + tn))
        n_waste_pen = 0 if (n % tn == 0) else (wave_cost * (tiles_n * tn - n)) // (tiles_n * tn)
        rank = (wave_cost + n_waste_pen, 0 if (n % tn == 0) else 1, is_quack, -(tm * tn))
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_key = key
    return best_key


def _select_deep_gemm_fallback_spec(
    m: int,
    n: int,
    *,
    sm_count: int | None = None,
) -> str:
    """Select a calibrated 0-ULP QuACK/Lean SM100/SM103 spec when bypassing DeepGEMM BF16."""
    if n > 128 and 256 < m <= 1024:
        return _select_sm_aware_fallback_spec(m, n, sm_count=sm_count)
    if n <= 128:
        if m <= 256:
            return "L_64x32_c11_xLast_wFirst"
        if m <= 1024:
            return "L_sw_64x32_c11_wFirst_xLast"
        return "L_128x64_c21_s9_t0"
    if m <= 8:
        return "L_64x8_s8_t2_wFirst_xLast"
    if m <= 16:
        return "L_64x16_s11_t2_wFirst_xLast"
    if m <= 32:
        return "L_sw_64x32_c11_wFirst_xLast"
    if m <= 256:
        if n <= 1024:
            return "L_64x32_c11_xLast_wFirst"
        if m <= 64 and n >= 8192:
            return "Q_sw_256x128_c21_clc_wLast"
        return "L_128x128_c21_s8_t1_xLast_wFirst"
    if m <= 4096:
        if n <= 1024 and m <= 1024:
            return "Q_256x128_c21_clc_s8e2_wLast"
        if n >= 12288 and m > 2048:
            return "Q_256x256_c21_clc_z16H_s6e2"
        return "Q_256x192_c21_clc_s7e1_wLast"
    if n <= 1536 and n % 192 == 0 and n % 256 != 0:
        return "Q_256x192_c21_clc_s7e1_wLast"
    return "Q_256x256_c21_clc_z16H_s6e2"


def is_valid_spec_key(key: str) -> bool:
    """Return True if ``key`` resolves to a Lean, QuACK, or DeepGEMM spec."""
    return key in _LEAN_SPECS or key in _QUACK_SPECS or key in DEEPGEMM_SPEC_KEYS


def select_bucket_spec(
    m: int,
    n: int,
    k: int,
    dispatch_by_nk: Mapping[tuple[int, int], tuple[tuple[int, str], ...]],
    *,
    default: str = DEFAULT_SPEC,
) -> str:
    """Select the spec key from an ordered ``(m_max_inclusive, key)`` table."""
    buckets = dispatch_by_nk.get((n, k))
    if buckets is None:
        return default
    for m_max, key in buckets:
        if m <= m_max:
            return key
    return default


def select_spec_with_override(
    n: int,
    k: int,
    m: int,
    dispatch_by_nk: Mapping[tuple[int, int], tuple[tuple[int, str], ...]],
    *,
    model_name: str,
    spec_override: str | None = None,
    default: str = DEFAULT_SPEC,
) -> str:
    """Validate ``(n, k, m)`` and resolve an explicit override or bucket dispatch."""
    if m < 0:
        raise ValueError(f"{model_name} SM100 linear requires M >= 0, got {m}")
    if (n, k) not in dispatch_by_nk:
        raise ValueError(f"unsupported {model_name} SM100 linear shape {(n, k)}")
    if spec_override is not None:
        if not is_valid_spec_key(spec_override):
            raise ValueError(f"Unknown {model_name} SM100 spec override: {spec_override!r}")
        return spec_override
    return select_bucket_spec(m, n, k, dispatch_by_nk, default=default)


def validate_sm100_linear_inputs(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    *,
    model_name: str,
    supported_shapes: Container[tuple[int, int]],
    is_supported_layout: Callable[[torch.Tensor, int, int], bool] | None = None,
) -> tuple[int, int, int]:
    """Validate BF16 SM100 dense linear tensors and return ``(M, N, K)``."""
    if hidden_states.ndim != 2 or weight.ndim != 2 or output.ndim != 2:
        raise RuntimeError(f"{model_name} SM100 linear requires 2D input, weight, and output")
    if (
        hidden_states.dtype is not torch.bfloat16
        or weight.dtype is not torch.bfloat16
        or output.dtype is not torch.bfloat16
    ):
        raise RuntimeError(f"{model_name} SM100 linear requires BF16 tensors")
    m, k = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    n, w_k = int(weight.shape[0]), int(weight.shape[1])
    if k != w_k:
        raise RuntimeError(f"{model_name} SM100 linear K dimensions differ ({k} vs {w_k})")
    if (n, k) not in supported_shapes:
        raise RuntimeError(f"unsupported {model_name} SM100 linear shape {(n, k)}")
    if tuple(output.shape) != (m, n):
        raise RuntimeError(
            f"{model_name} SM100 linear output must have shape {(m, n)}, got {tuple(output.shape)}"
        )
    if not output.is_contiguous():
        raise RuntimeError(f"{model_name} SM100 linear requires contiguous output")
    if is_supported_layout is None:
        if not hidden_states.is_contiguous() or not weight.is_contiguous():
            raise RuntimeError(f"{model_name} SM100 linear requires contiguous tensors")
    elif not is_supported_layout(hidden_states, n, k) or not is_supported_layout(weight, n, k):
        raise RuntimeError(
            f"{model_name} SM100 linear tensors do not satisfy supported layout constraints"
        )
    if (
        not hidden_states.is_cuda
        or hidden_states.device != weight.device
        or output.device != hidden_states.device
    ):
        raise RuntimeError(f"{model_name} SM100 linear requires tensors on one CUDA device")
    if not is_sm100(hidden_states.device):
        raise RuntimeError(f"{model_name} SM100 linear supports only B200/SM100")
    return m, n, k


def _build_lean_kernel_class() -> type:
    """Construct ``_LeanSm100Gemm`` using CuTe DSL + QuACK SM100 utilities lazily."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import Boolean, const_expr
    from cutlass.cute.nvgpu import cpasync, tcgen05
    import cutlass.pipeline as pipeline
    from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
    from cutlass.utils import LayoutEnum
    import cutlass.utils.blackwell_helpers as sm100_utils
    from quack import copy_utils, layout_utils
    from quack.pipeline import PipelineTmaUmma, PipelineUmmaAsync

    class _LeanSm100Gemm:
        def __init__(self, spec: _LeanSpec):
            self.mma_tiler = spec.mma_tiler_mnk
            self.cluster_shape_mnk = (spec.cluster_shape_mn[0], spec.cluster_shape_mn[1], 1)
            self.swap_ab = spec.swap_ab
            self._ab_stage_override = spec.ab_stage
            self.early_pdl_tail = spec.early_pdl_tail
            self.occupancy = spec.occupancy
            self.num_warps = spec.num_warps
            self.threads_per_cta = spec.num_warps * 32
            self.policy_a = _EVICT_POLICY_HINTS[spec.evict_a] if spec.evict_a is not None else None
            self.policy_b = _EVICT_POLICY_HINTS[spec.evict_b] if spec.evict_b is not None else None
            self.epilog_warp_id = (0, 1, 2, 3)
            self.mma_warp_id = 0
            self.ab_load_warp_id = 1
            self.allocator_warp_id = 2
            self.acc_dtype = cutlass.Float32
            self.use_2cta_instrs = (spec.cluster_shape_mn[0] % 2 == 0) and (
                spec.mma_tiler_mnk[0] in (128, 256)
            )
            if self.use_2cta_instrs:
                _validate_2cta_tile_n(
                    spec.cluster_shape_mn[0],
                    spec.mma_tiler_mnk[1],
                    context="_LeanSm100Gemm",
                )
            self.cta_group = (
                tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE
            )
            self.pass_cluster = spec.cluster_shape_mn != (1, 1)
            self.use_pdl = spec.use_pdl
            self.min_blocks_per_mp = spec.occupancy

        def _setup(self, mA, mB, mD) -> None:
            self.a_dtype = mA.element_type
            self.b_dtype = mB.element_type
            self.d_dtype = mD.element_type
            self.a_layout = LayoutEnum.from_tensor(mA)
            self.b_layout = LayoutEnum.from_tensor(mB)
            self.d_layout = LayoutEnum.from_tensor(mD)
            self.a_major_mode = self.a_layout.mma_major_mode()
            self.b_major_mode = self.b_layout.mma_major_mode()

            mma_inst_shape_n = (
                self.mma_tiler[1] if self.mma_tiler[1] <= 256 else self.mma_tiler[1] // 2
            )
            self.tiled_mma = sm100_utils.make_trivial_tiled_mma(
                self.a_dtype,
                self.b_dtype,
                self.a_major_mode,
                self.b_major_mode,
                self.acc_dtype,
                self.cta_group,
                (self.mma_tiler[0], mma_inst_shape_n),
            )
            self.cta_tile_shape_mnk = (
                self.mma_tiler[0] // cute.size(self.tiled_mma.thr_id.shape),
                self.mma_tiler[1],
                self.mma_tiler[2],
            )
            self.cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout(self.cluster_shape_mnk),
                (self.tiled_mma.thr_id.shape,),
            )
            self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
            self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
            self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
                self.cta_tile_shape_mnk,
                self.use_2cta_instrs,
                self.d_layout,
                self.d_dtype,
            )

            a_one = sm100_utils.make_smem_layout_a(
                self.tiled_mma, self.mma_tiler, self.a_dtype, 1
            )
            b_one = sm100_utils.make_smem_layout_b(
                self.tiled_mma, self.mma_tiler, self.b_dtype, 1
            )
            ab_bytes = cute.size_in_bytes(self.a_dtype, a_one) + cute.size_in_bytes(
                self.b_dtype, b_one
            )
            smem_cap = cutlass.utils.get_smem_capacity_in_bytes("sm_100")
            max_stages = (smem_cap // self.occupancy - 1024) // ab_bytes
            if self._ab_stage_override is not None:
                self.ab_stage = min(max_stages, self._ab_stage_override)
            else:
                self.ab_stage = max_stages

            self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
                self.tiled_mma, self.mma_tiler, self.a_dtype, self.ab_stage
            )
            self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
                self.tiled_mma, self.mma_tiler, self.b_dtype, self.ab_stage
            )
            acc_shape = self.tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = self.tiled_mma.make_fragment_C(cute.append(acc_shape, 1))
            self.num_tmem_alloc_cols = cutlass.utils.get_num_tmem_alloc_cols(tCtAcc_fake)

        @cute.jit
        def __call__(self, mA_in, mB_in, mD_in, stream):
            if const_expr(self.swap_ab):
                mD_2d = cute.make_tensor(mD_in.iterator, cute.select(mD_in.layout, mode=[1, 0]))
            else:
                mD_2d = mD_in

            mA = layout_utils.expand(mA_in, 2, 1)
            mB = layout_utils.expand(mB_in, 2, 1)
            mD = layout_utils.expand(mD_2d, 2, 1)

            self._setup(mA, mB, mD)

            a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
            b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))

            a_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            b_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                a_op,
                mA,
                a_smem_layout,
                self.mma_tiler,
                self.tiled_mma,
                self.cluster_layout_vmnk.shape,
            )
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                b_op,
                mB,
                b_smem_layout,
                self.mma_tiler,
                self.tiled_mma,
                self.cluster_layout_vmnk.shape,
            )

            atom_thr_size = cute.size(self.tiled_mma.thr_id.shape)
            self.num_tma_load_bytes = (
                cute.size_in_bytes(self.a_dtype, a_smem_layout)
                + cute.size_in_bytes(self.b_dtype, b_smem_layout)
            ) * atom_thr_size

            @cute.struct
            class SharedStorage:
                sA: cute.struct.Align[
                    cute.struct.MemRange[
                        self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)
                    ],
                    1024,
                ]
                sB: cute.struct.Align[
                    cute.struct.MemRange[
                        self.b_dtype, cute.cosize(self.b_smem_layout_staged.outer)
                    ],
                    1024,
                ]

            self.shared_storage = SharedStorage

            m_eff = cute.size(mD, mode=[0])
            n_eff = cute.size(mD, mode=[1])
            cm, cn, _ = self.cluster_shape_mnk
            cluster_tile_m = cm * self.cta_tile_shape_mnk[0]
            cluster_tile_n = cn * self.cta_tile_shape_mnk[1]
            grid_m = cute.ceil_div(m_eff, cluster_tile_m) * cm
            grid_n = cute.ceil_div(n_eff, cluster_tile_n) * cn

            launch_kw: dict[str, Any] = {
                "grid": (grid_m, grid_n, 1),
                "block": (self.threads_per_cta, 1, 1),
                "stream": stream,
                "use_pdl": self.use_pdl,
            }
            if const_expr(self.pass_cluster or cm > 1 or cn > 1):
                launch_kw["cluster"] = self.cluster_shape_mnk
            if const_expr(self.min_blocks_per_mp is not None):
                launch_kw["min_blocks_per_mp"] = self.min_blocks_per_mp

            self.kernel(
                self.tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                mD,
                self.cluster_layout_vmnk,
                self.a_smem_layout_staged,
                self.b_smem_layout_staged,
                self.epi_tile,
            ).launch(**launch_kw)

        @cute.kernel
        def kernel(
            self,
            tiled_mma,
            tma_atom_a,
            mA_mkl,
            tma_atom_b,
            mB_nkl,
            mD_mnl,
            cluster_layout_vmnk,
            a_smem_layout,
            b_smem_layout,
            epi_tile,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == self.ab_load_warp_id:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)

            use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2
            bidx, bidy, _ = cute.arch.block_idx()
            atom_thr_size = cute.size(tiled_mma.thr_id.shape)
            mma_tile_coord_v = bidx % atom_thr_size
            is_leader_cta = mma_tile_coord_v == 0
            tidx, _, _ = cute.arch.thread_idx()

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)

            ab_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
            mcast_size = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
            ab_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, mcast_size)
            ab_pipeline = PipelineTmaUmma.create(
                num_stages=self.ab_stage,
                producer_group=ab_producer_group,
                consumer_group=ab_consumer_group,
                tx_count=self.num_tma_load_bytes,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )

            acc_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
            num_acc_consumers = 4 * (2 if use_2cta_instrs else 1)
            acc_consumer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread, num_acc_consumers
            )
            acc_pipeline = PipelineUmmaAsync.create(
                num_stages=1,
                producer_group=acc_producer_group,
                consumer_group=acc_consumer_group,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
                elect_one_release=True,
                syncwarp_before_release=False,
            )

            tmem_alloc_barrier = pipeline.NamedBarrier(
                barrier_id=1, num_threads=(self.num_warps - 1) * 32
            )
            tmem_free_barrier = pipeline.NamedBarrier(
                barrier_id=2, num_threads=self.threads_per_cta
            )
            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=tmem_alloc_barrier,
                allocator_warp_id=self.allocator_warp_id,
                is_two_cta=use_2cta_instrs,
            )

            if const_expr(cute.size(cluster_layout_vmnk) > 1):
                pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)
                pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)
            else:
                cute.arch.mbarrier_init_fence()
                cute.arch.barrier()

            tmem.allocate(self.num_tmem_alloc_cols)

            sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
            sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)

            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)

            mA_mk = mA_mkl[None, None, 0]
            mB_nk = mB_nkl[None, None, 0]
            mD_mn = mD_mnl[None, None, 0]

            len_k = cute.size(mA_mk, mode=[1])
            k_tile_cnt = cute.ceil_div(len_k, self.cta_tile_shape_mnk[2])

            if warp_idx == self.ab_load_warp_id:
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                gA_mk = cute.local_tile(
                    mA_mk, cute.select(self.mma_tiler, [0, 2]), (bidx // atom_thr_size, None)
                )
                gB_nk = cute.local_tile(mB_nk, cute.select(self.mma_tiler, [1, 2]), (bidy, None))
                tCgA = thr_mma.partition_A(gA_mk)
                tCgB = thr_mma.partition_B(gB_nk)
                a_tma_multicast = {
                    "cluster_shape": self.cluster_shape_mnk[:2],
                    "multicast_dim": "M",
                }
                b_tma_multicast = {
                    "cluster_shape": self.cluster_shape_mnk[:2],
                    "multicast_dim": "N",
                }
                copy_A = (
                    copy_utils.tma_get_block_copy_fn(
                        tma_atom_a,
                        src_tensor=tCgA,
                        dst_tensor=sA,
                        tma_multicast=a_tma_multicast,
                        cache_policy=cutlass.Int64(self.policy_a),
                    )
                    if const_expr(self.policy_a is not None)
                    else copy_utils.tma_get_block_copy_fn(
                        tma_atom_a,
                        src_tensor=tCgA,
                        dst_tensor=sA,
                        tma_multicast=a_tma_multicast,
                    )
                )
                copy_B = (
                    copy_utils.tma_get_block_copy_fn(
                        tma_atom_b,
                        src_tensor=tCgB,
                        dst_tensor=sB,
                        tma_multicast=b_tma_multicast,
                        cache_policy=cutlass.Int64(self.policy_b),
                    )
                    if const_expr(self.policy_b is not None)
                    else copy_utils.tma_get_block_copy_fn(
                        tma_atom_b,
                        src_tensor=tCgB,
                        dst_tensor=sB,
                        tma_multicast=b_tma_multicast,
                    )
                )
                ab_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.ab_stage
                )
                peek_empty = Boolean(True)
                if 0 < k_tile_cnt:
                    peek_empty = ab_pipeline.producer_try_acquire(ab_producer_state)
                pdl_trigger = k_tile_cnt - self.early_pdl_tail
                if pdl_trigger < 0:
                    pdl_trigger = 0
                for k_tile in cutlass.range(k_tile_cnt, unroll=1):
                    ab_pipeline.producer_acquire(ab_producer_state, peek_empty)
                    tma_bar_ptr = ab_pipeline.producer_get_barrier(ab_producer_state)
                    smem_idx = ab_producer_state.index
                    copy_A(k_tile, smem_idx, tma_bar_ptr=tma_bar_ptr)
                    copy_B(k_tile, smem_idx, tma_bar_ptr=tma_bar_ptr)
                    ab_pipeline.producer_commit(ab_producer_state)
                    if const_expr(self.use_pdl and self.early_pdl_tail > 0):
                        if k_tile == pdl_trigger:
                            cute.arch.griddepcontrol_launch_dependents()
                    ab_producer_state.advance()
                    peek_empty = Boolean(True)
                    if k_tile + 1 < k_tile_cnt:
                        peek_empty = ab_pipeline.producer_try_acquire(ab_producer_state)

            if warp_idx != self.ab_load_warp_id:
                tmem.wait_for_alloc()

            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 1))

            if warp_idx == self.mma_warp_id:
                acc_tmem_ptr_mma = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base_mma = cute.make_tensor(acc_tmem_ptr_mma, tCtAcc_fake.layout)
                tCrA = tiled_mma.make_fragment_A(sA)
                tCrB = tiled_mma.make_fragment_B(sB)
                acc = tCtAcc_base_mma[None, None, None, 0]
                ab_consumer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.ab_stage
                )
                acc_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, 1
                )
                peek_full = Boolean(True)
                if 0 < k_tile_cnt and is_leader_cta:
                    peek_full = ab_pipeline.consumer_try_wait(ab_consumer_state)
                if is_leader_cta:
                    acc_pipeline.producer_acquire(acc_producer_state)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                num_k_blocks = cute.size(tCrA, mode=[2])
                for k_tile in cutlass.range(k_tile_cnt, unroll=1):
                    if is_leader_cta:
                        ab_pipeline.consumer_wait(ab_consumer_state, peek_full)
                        for k_blk_idx in cutlass.range(num_k_blocks, unroll_full=True):
                            k_coord = (None, None, k_blk_idx, ab_consumer_state.index)
                            cute.gemm(tiled_mma, acc, tCrA[k_coord], tCrB[k_coord], acc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab_pipeline.consumer_release(ab_consumer_state)
                    ab_consumer_state.advance()
                    peek_full = Boolean(True)
                    if k_tile + 1 < k_tile_cnt and is_leader_cta:
                        peek_full = ab_pipeline.consumer_try_wait(ab_consumer_state)
                if is_leader_cta:
                    acc_pipeline.producer_commit(acc_producer_state)
                if const_expr(self.use_pdl and self.early_pdl_tail == 0):
                    cute.arch.griddepcontrol_launch_dependents()

            if const_expr(self.num_warps == 4) or (warp_idx < 4):
                acc_consumer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, 1
                )
                acc_pipeline.consumer_wait(acc_consumer_state)
                acc_tmem_ptr_epi = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(acc_tmem_ptr_epi, tCtAcc_fake.layout)
                copy_atom_t2r = sm100_utils.get_tmem_load_op(
                    self.cta_tile_shape_mnk,
                    self.d_layout,
                    self.d_dtype,
                    self.acc_dtype,
                    epi_tile,
                    use_2cta_instrs,
                )
                tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
                tiled_copy_t2r = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
                tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
                cAcc = cute.make_identity_tensor(self.cta_tile_shape_mnk[:2])
                cAcc_epi = cute.flat_divide(cAcc, epi_tile)
                tTR_cAcc = thr_copy_t2r.partition_D(cAcc_epi)
                tTR_rAcc = cute.make_rmem_tensor(
                    tTR_cAcc[None, None, None, 0, 0].shape, self.acc_dtype
                )
                tTR_rD = cute.make_rmem_tensor(tTR_rAcc.shape, self.d_dtype)
                gD_mn = cute.local_tile(mD_mn, self.cta_tile_shape_mnk[:2], (bidx, bidy))
                gD_epi = cute.flat_divide(gD_mn, epi_tile)
                tTR_gD = thr_copy_t2r.partition_D(gD_epi)
                m_limit = cute.size(mD_mn, mode=[0]) - bidx * self.cta_tile_shape_mnk[0]
                n_limit = cute.size(mD_mn, mode=[1]) - bidy * self.cta_tile_shape_mnk[1]
                full_tile = (m_limit >= self.cta_tile_shape_mnk[0]) and (
                    n_limit >= self.cta_tile_shape_mnk[1]
                )
                copy_atom_r2g = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.d_dtype)
                for epi_m in cutlass.range_constexpr(cute.size(tTR_tAcc, mode=[3])):
                    for epi_n in cutlass.range_constexpr(cute.size(tTR_tAcc, mode=[4])):
                        cute.copy(
                            tiled_copy_t2r,
                            tTR_tAcc[None, None, None, epi_m, epi_n, 0],
                            tTR_rAcc,
                        )
                        tTR_rD.store(tTR_rAcc.load().to(self.d_dtype))
                        tTR_gD_sub = tTR_gD[None, None, None, epi_m, epi_n]
                        if full_tile:
                            cute.copy(copy_atom_r2g, tTR_rD, tTR_gD_sub)
                        else:
                            tTR_cAcc_sub = tTR_cAcc[None, None, None, epi_m, epi_n]
                            c_first = tTR_cAcc_sub[0]
                            c_last = tTR_cAcc_sub[cute.size(tTR_rD) - 1]
                            if (c_last[0] < m_limit) and (c_last[1] < n_limit):
                                cute.copy(copy_atom_r2g, tTR_rD, tTR_gD_sub)
                            elif (c_first[0] < m_limit) and (c_first[1] < n_limit):
                                for idx in cutlass.range(cute.size(tTR_rD), unroll_full=True):
                                    coord = tTR_cAcc_sub[idx]
                                    if (coord[0] < m_limit) and (coord[1] < n_limit):
                                        tTR_gD_sub[idx] = tTR_rD[idx]
                cute.arch.fence_view_async_tmem_load()
                acc_pipeline.consumer_release(acc_consumer_state)

            tmem.relinquish_alloc_permit()
            tmem_free_barrier.arrive_and_wait()
            if const_expr(cute.size(cluster_layout_vmnk) > 1):
                # TmemAllocator.free only syncs cta_rank ^ 1; sync the whole cluster so 2x2 doesn't free early.
                cute.arch.cluster_arrive_relaxed()
                cute.arch.cluster_wait()
            acc_tmem_ptr_free = tmem.retrieve_ptr(self.acc_dtype)
            tmem.free(acc_tmem_ptr_free)

    return _LeanSm100Gemm


def _build_lean_tma_kernel_class() -> type:
    """Construct ``_LeanTmaStoreSm100Gemm`` (4-warp UMMA + TMA S2G store, odd-N 2-CTA safe)."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import Boolean, const_expr
    from cutlass.cute.nvgpu import cpasync, tcgen05
    import cutlass.pipeline as pipeline
    from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
    from cutlass.utils import LayoutEnum
    import cutlass.utils.blackwell_helpers as sm100_utils
    from quack import layout_utils
    from quack.pipeline import PipelineTmaUmma, PipelineUmmaAsync

    class _LeanTmaStoreSm100Gemm:
        def __init__(self, spec: _LeanSpec):
            self.mma_tiler = spec.mma_tiler_mnk
            self.cluster_shape_mnk = (spec.cluster_shape_mn[0], spec.cluster_shape_mn[1], 1)
            self.swap_ab = spec.swap_ab
            self._ab_stage_override = spec.ab_stage
            self.epi_stage = spec.epi_stage
            self._epi_tile_n = spec.epi_tile_n
            self.static_k_tiles = spec.static_k_tiles
            self.early_pdl_tail = spec.early_pdl_tail
            self.occupancy = spec.occupancy
            self.num_warps = spec.num_warps
            self.threads_per_cta = spec.num_warps * 32
            self.policy_a = _EVICT_POLICY_HINTS[spec.evict_a] if spec.evict_a is not None else None
            self.policy_b = _EVICT_POLICY_HINTS[spec.evict_b] if spec.evict_b is not None else None
            self.mma_warp_id = 4 if spec.num_warps >= 6 else 0
            self.ab_load_warp_id = 5 if spec.num_warps >= 6 else 1
            self.allocator_warp_id = 0 if spec.num_warps >= 6 else 2
            self.acc_dtype = cutlass.Float32
            self.use_2cta_instrs = (spec.cluster_shape_mn[0] % 2 == 0) and (
                spec.mma_tiler_mnk[0] in (128, 256)
            )
            self.cta_group = (
                tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE
            )
            self.pass_cluster = spec.cluster_shape_mn != (1, 1)
            self.use_pdl = spec.use_pdl

        def _setup(self, mA, mB, mD) -> None:
            self.a_dtype = mA.element_type
            self.b_dtype = mB.element_type
            self.d_dtype = mD.element_type
            self.a_layout = LayoutEnum.from_tensor(mA)
            self.b_layout = LayoutEnum.from_tensor(mB)
            self.d_layout = LayoutEnum.from_tensor(mD)
            self.a_major_mode = self.a_layout.mma_major_mode()
            self.b_major_mode = self.b_layout.mma_major_mode()
            self.tiled_mma = sm100_utils.make_trivial_tiled_mma(
                self.a_dtype,
                self.b_dtype,
                self.a_major_mode,
                self.b_major_mode,
                self.acc_dtype,
                self.cta_group,
                (self.mma_tiler[0], self.mma_tiler[1]),
            )
            self.cta_tile_shape_mnk = (
                self.mma_tiler[0] // cute.size(self.tiled_mma.thr_id.shape),
                self.mma_tiler[1],
                self.mma_tiler[2],
            )
            self.cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout(self.cluster_shape_mnk),
                (self.tiled_mma.thr_id.shape,),
            )
            self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
            self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
            default_et = sm100_utils.compute_epilogue_tile_shape(
                self.cta_tile_shape_mnk,
                self.use_2cta_instrs,
                self.d_layout,
                self.d_dtype,
            )
            self._epi_m = int(cute.size(default_et[0]))
            if self._epi_tile_n is not None:
                self._epi_n = int(self._epi_tile_n)
            elif self.cta_tile_shape_mnk[1] % int(cute.size(default_et[1])) != 0:
                self._epi_n = math.gcd(self.cta_tile_shape_mnk[1], int(cute.size(default_et[1])))
            else:
                self._epi_n = int(cute.size(default_et[1]))
            self._epi_warp_n = 2 if (self.cta_tile_shape_mnk[0] == 64 and self.use_2cta_instrs) else 1
            self.epi_tile = (
                (self._epi_m, self._epi_n)
                if self._epi_warp_n == 1
                else (
                    cute.make_layout(self._epi_m),
                    cute.coalesce(
                        cute.make_layout(
                            (self._epi_n // self._epi_warp_n, self._epi_warp_n),
                            stride=(1, self.cta_tile_shape_mnk[1] // self._epi_warp_n),
                        )
                    ),
                )
            )
            self.epi_smem_layout_staged = sm100_utils.make_smem_layout_epi(
                self.d_dtype, self.d_layout, self.epi_tile, self.epi_stage
            )
            epi_bytes = cute.size_in_bytes(self.d_dtype, self.epi_smem_layout_staged)
            a_one = sm100_utils.make_smem_layout_a(self.tiled_mma, self.mma_tiler, self.a_dtype, 1)
            b_one = sm100_utils.make_smem_layout_b(self.tiled_mma, self.mma_tiler, self.b_dtype, 1)
            ab_bytes = cute.size_in_bytes(self.a_dtype, a_one) + cute.size_in_bytes(
                self.b_dtype, b_one
            )
            smem_cap = cutlass.utils.get_smem_capacity_in_bytes("sm_100")
            max_stages = max(1, ((smem_cap // self.occupancy) - epi_bytes - 2048) // ab_bytes)
            self.ab_stage = (
                min(max_stages, self._ab_stage_override)
                if self._ab_stage_override is not None
                else max_stages
            )
            self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
                self.tiled_mma, self.mma_tiler, self.a_dtype, self.ab_stage
            )
            self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
                self.tiled_mma, self.mma_tiler, self.b_dtype, self.ab_stage
            )
            acc_shape = self.tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = self.tiled_mma.make_fragment_C(cute.append(acc_shape, 1))
            self.num_tmem_alloc_cols = cutlass.utils.get_num_tmem_alloc_cols(tCtAcc_fake)

        @cute.jit
        def __call__(self, mA_in, mB_in, mD_in, stream):
            mD_2d = (
                cute.make_tensor(mD_in.iterator, cute.select(mD_in.layout, mode=[1, 0]))
                if const_expr(self.swap_ab)
                else mD_in
            )
            mA = layout_utils.expand(mA_in, 2, 1)
            mB = layout_utils.expand(mB_in, 2, 1)
            mD = layout_utils.expand(mD_2d, 2, 1)
            self._setup(mA, mB, mD)

            # Use cute.select (not cute.slice_) so 2-CTA odd-N (tile_n % 32 == 16)
            # avoids MLIR Swizzle<3,4,3> slice-verifier aborts.
            a_smem_layout = cute.select(self.a_smem_layout_staged, mode=[0, 1, 2])
            b_smem_layout = cute.select(self.b_smem_layout_staged, mode=[0, 1, 2])
            epi_smem_layout = cute.slice_(self.epi_smem_layout_staged, (None, None, 0))

            a_op = (
                cpasync.CopyBulkTensorTileG2SMulticastOp(self.cta_group)
                if const_expr(self.num_mcast_ctas_a > 1)
                else cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            )
            b_op = (
                cpasync.CopyBulkTensorTileG2SMulticastOp(self.cta_group)
                if const_expr(self.num_mcast_ctas_b > 1)
                else cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            )
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, mA, a_smem_layout, self.mma_tiler, self.tiled_mma,
                self.cluster_layout_vmnk.shape,
            )
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, mB, b_smem_layout, self.mma_tiler, self.tiled_mma,
                self.cluster_layout_vmnk.shape,
            )
            d_cta_v_layout = cute.composition(cute.make_identity_layout(mD_2d.shape), self.epi_tile)
            tma_atom_d, tma_tensor_d = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), mD_2d, epi_smem_layout, d_cta_v_layout
            )

            atom_thr_size = cute.size(self.tiled_mma.thr_id.shape)
            self.num_tma_load_bytes = (
                cute.size_in_bytes(self.a_dtype, a_smem_layout)
                + cute.size_in_bytes(self.b_dtype, b_smem_layout)
            ) * atom_thr_size

            @cute.struct
            class SharedStorage:
                sA: cute.struct.Align[
                    cute.struct.MemRange[
                        self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)
                    ],
                    1024,
                ]
                sB: cute.struct.Align[
                    cute.struct.MemRange[
                        self.b_dtype, cute.cosize(self.b_smem_layout_staged.outer)
                    ],
                    1024,
                ]
                sD: cute.struct.Align[
                    cute.struct.MemRange[
                        self.d_dtype, cute.cosize(self.epi_smem_layout_staged.outer)
                    ],
                    1024,
                ]

            self.shared_storage = SharedStorage

            m_eff, n_eff = cute.size(mD, mode=[0]), cute.size(mD, mode=[1])
            cm, cn, _ = self.cluster_shape_mnk
            grid_m = cute.ceil_div(m_eff, cm * self.cta_tile_shape_mnk[0]) * cm
            grid_n = cute.ceil_div(n_eff, cn * self.cta_tile_shape_mnk[1]) * cn

            launch_kw: dict[str, Any] = {
                "grid": (grid_m, grid_n, 1),
                "block": (self.threads_per_cta, 1, 1),
                "stream": stream,
                "use_pdl": self.use_pdl,
            }
            if const_expr(self.pass_cluster or cm > 1 or cn > 1):
                launch_kw["cluster"] = self.cluster_shape_mnk
            if const_expr(self.occupancy > 1):
                launch_kw["min_blocks_per_mp"] = self.occupancy

            self.kernel(
                self.tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                tma_atom_d,
                tma_tensor_d,
                self.cluster_layout_vmnk,
                self.a_smem_layout_staged,
                self.b_smem_layout_staged,
                self.epi_smem_layout_staged,
            ).launch(**launch_kw)

        @cute.kernel
        def kernel(
            self,
            tiled_mma,
            tma_atom_a,
            mA_mkl,
            tma_atom_b,
            mB_nkl,
            tma_atom_d,
            mD_mn,
            cluster_layout_vmnk,
            a_smem_layout,
            b_smem_layout,
            epi_smem_layout,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == self.ab_load_warp_id:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)
                cpasync.prefetch_descriptor(tma_atom_d)

            use_2cta_instrs = self.use_2cta_instrs
            bidx, bidy, _ = cute.arch.block_idx()
            atom_thr_size = cute.size(tiled_mma.thr_id.shape)
            mma_tile_coord_v = bidx % atom_thr_size
            is_leader_cta = mma_tile_coord_v == 0
            tidx, _, _ = cute.arch.thread_idx()
            cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)

            ab_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
            mcast_size = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
            ab_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, mcast_size)
            ab_pipeline = PipelineTmaUmma.create(
                num_stages=self.ab_stage,
                producer_group=ab_producer_group,
                consumer_group=ab_consumer_group,
                tx_count=self.num_tma_load_bytes,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            acc_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
            num_acc_consumers = 4 * (2 if use_2cta_instrs else 1)
            acc_consumer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread, num_acc_consumers
            )
            acc_pipeline = PipelineUmmaAsync.create(
                num_stages=1,
                producer_group=acc_producer_group,
                consumer_group=acc_consumer_group,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
                elect_one_release=True,
                syncwarp_before_release=False,
            )

            tmem_alloc_barrier = pipeline.NamedBarrier(
                barrier_id=1, num_threads=(self.num_warps - 1) * 32
            )
            tmem_free_barrier = pipeline.NamedBarrier(
                barrier_id=2, num_threads=self.threads_per_cta
            )
            epi_barrier = pipeline.NamedBarrier(barrier_id=3, num_threads=128)
            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=tmem_alloc_barrier,
                allocator_warp_id=self.allocator_warp_id,
                is_two_cta=use_2cta_instrs,
            )

            # Overlap TMEM allocation with cluster/barrier initialization.
            if const_expr(cute.size(cluster_layout_vmnk) > 1):
                pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)
                tmem.allocate(self.num_tmem_alloc_cols)
                pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)
            else:
                cute.arch.mbarrier_init_fence()
                tmem.allocate(self.num_tmem_alloc_cols)
                cute.arch.barrier()

            sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
            sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
            sD = storage.sD.get_tensor(epi_smem_layout.outer, swizzle=epi_smem_layout.inner)

            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
            mA_mk = mA_mkl[None, None, 0]
            mB_nk = mB_nkl[None, None, 0]
            len_k = cute.size(mA_mk, mode=[1])
            k_tile_cnt = cute.ceil_div(len_k, self.cta_tile_shape_mnk[2])

            if warp_idx == self.ab_load_warp_id:
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                gA_mk = cute.local_tile(
                    mA_mk, cute.select(self.mma_tiler, [0, 2]), (bidx // atom_thr_size, None)
                )
                gB_nk = cute.local_tile(
                    mB_nk, cute.select(self.mma_tiler, [1, 2]), (bidy, None)
                )
                tCgA = thr_mma.partition_A(gA_mk)
                tCgB = thr_mma.partition_B(gB_nk)
                a_mcast_mask = (
                    cpasync.create_tma_multicast_mask(
                        cluster_layout_vmnk, cluster_coord_vmnk, mcast_mode=2
                    )
                    if const_expr(self.num_mcast_ctas_a > 1)
                    else None
                )
                b_mcast_mask = (
                    cpasync.create_tma_multicast_mask(
                        cluster_layout_vmnk, cluster_coord_vmnk, mcast_mode=1
                    )
                    if const_expr(self.num_mcast_ctas_b > 1)
                    else None
                )
                tAsA, tAgA = cpasync.tma_partition(
                    tma_atom_a,
                    cluster_coord_vmnk[2],
                    cute.make_layout(cute.size(cluster_layout_vmnk, mode=[2])),
                    cute.group_modes(sA, 0, 3),
                    cute.group_modes(tCgA, 0, 3),
                )
                tBsB, tBgB = cpasync.tma_partition(
                    tma_atom_b,
                    cluster_coord_vmnk[1],
                    cute.make_layout(cute.size(cluster_layout_vmnk, mode=[1])),
                    cute.group_modes(sB, 0, 3),
                    cute.group_modes(tCgB, 0, 3),
                )
                ab_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.ab_stage
                )
                if const_expr(
                    self.static_k_tiles is not None and self.static_k_tiles <= self.ab_stage
                ):
                    for k_tile in cutlass.range_constexpr(self.static_k_tiles):
                        ab_pipeline.producer_acquire(ab_producer_state, Boolean(True))
                        tma_bar_ptr = ab_pipeline.producer_get_barrier(ab_producer_state)
                        if const_expr(self.num_mcast_ctas_a > 1):
                            if const_expr(self.policy_a is not None):
                                cute.copy(
                                    tma_atom_a, tAgA[(None, k_tile)], tAsA[(None, k_tile)],
                                    tma_bar_ptr=tma_bar_ptr, mcast_mask=a_mcast_mask,
                                    cache_policy=cutlass.Int64(self.policy_a),
                                )
                            else:
                                cute.copy(
                                    tma_atom_a, tAgA[(None, k_tile)], tAsA[(None, k_tile)],
                                    tma_bar_ptr=tma_bar_ptr, mcast_mask=a_mcast_mask,
                                )
                        else:
                            if const_expr(self.policy_a is not None):
                                cute.copy(
                                    tma_atom_a, tAgA[(None, k_tile)], tAsA[(None, k_tile)],
                                    tma_bar_ptr=tma_bar_ptr,
                                    cache_policy=cutlass.Int64(self.policy_a),
                                )
                            else:
                                cute.copy(
                                    tma_atom_a, tAgA[(None, k_tile)], tAsA[(None, k_tile)],
                                    tma_bar_ptr=tma_bar_ptr,
                                )
                        if const_expr(self.num_mcast_ctas_b > 1):
                            if const_expr(self.policy_b is not None):
                                cute.copy(
                                    tma_atom_b, tBgB[(None, k_tile)], tBsB[(None, k_tile)],
                                    tma_bar_ptr=tma_bar_ptr, mcast_mask=b_mcast_mask,
                                    cache_policy=cutlass.Int64(self.policy_b),
                                )
                            else:
                                cute.copy(
                                    tma_atom_b, tBgB[(None, k_tile)], tBsB[(None, k_tile)],
                                    tma_bar_ptr=tma_bar_ptr, mcast_mask=b_mcast_mask,
                                )
                        else:
                            if const_expr(self.policy_b is not None):
                                cute.copy(
                                    tma_atom_b, tBgB[(None, k_tile)], tBsB[(None, k_tile)],
                                    tma_bar_ptr=tma_bar_ptr,
                                    cache_policy=cutlass.Int64(self.policy_b),
                                )
                            else:
                                cute.copy(
                                    tma_atom_b, tBgB[(None, k_tile)], tBsB[(None, k_tile)],
                                    tma_bar_ptr=tma_bar_ptr,
                                )
                        ab_pipeline.producer_commit(ab_producer_state)
                        if const_expr(
                            self.use_pdl
                            and self.early_pdl_tail > 0
                            and k_tile == max(0, self.static_k_tiles - self.early_pdl_tail)
                        ):
                            cute.arch.griddepcontrol_launch_dependents()
                        ab_producer_state.advance()
                else:
                    peek_empty = Boolean(True)
                    if 0 < k_tile_cnt:
                        peek_empty = ab_pipeline.producer_try_acquire(ab_producer_state)
                    pdl_trigger = k_tile_cnt - self.early_pdl_tail
                    if pdl_trigger < 0:
                        pdl_trigger = 0
                    for k_tile in cutlass.range(k_tile_cnt, unroll=1):
                        ab_pipeline.producer_acquire(ab_producer_state, peek_empty)
                        tma_bar_ptr = ab_pipeline.producer_get_barrier(ab_producer_state)
                        smem_idx = ab_producer_state.index
                        if const_expr(self.num_mcast_ctas_a > 1):
                            if const_expr(self.policy_a is not None):
                                cute.copy(
                                    tma_atom_a, tAgA[(None, k_tile)], tAsA[(None, smem_idx)],
                                    tma_bar_ptr=tma_bar_ptr, mcast_mask=a_mcast_mask,
                                    cache_policy=cutlass.Int64(self.policy_a),
                                )
                            else:
                                cute.copy(
                                    tma_atom_a, tAgA[(None, k_tile)], tAsA[(None, smem_idx)],
                                    tma_bar_ptr=tma_bar_ptr, mcast_mask=a_mcast_mask,
                                )
                        else:
                            if const_expr(self.policy_a is not None):
                                cute.copy(
                                    tma_atom_a, tAgA[(None, k_tile)], tAsA[(None, smem_idx)],
                                    tma_bar_ptr=tma_bar_ptr,
                                    cache_policy=cutlass.Int64(self.policy_a),
                                )
                            else:
                                cute.copy(
                                    tma_atom_a, tAgA[(None, k_tile)], tAsA[(None, smem_idx)],
                                    tma_bar_ptr=tma_bar_ptr,
                                )
                        if const_expr(self.num_mcast_ctas_b > 1):
                            if const_expr(self.policy_b is not None):
                                cute.copy(
                                    tma_atom_b, tBgB[(None, k_tile)], tBsB[(None, smem_idx)],
                                    tma_bar_ptr=tma_bar_ptr, mcast_mask=b_mcast_mask,
                                    cache_policy=cutlass.Int64(self.policy_b),
                                )
                            else:
                                cute.copy(
                                    tma_atom_b, tBgB[(None, k_tile)], tBsB[(None, smem_idx)],
                                    tma_bar_ptr=tma_bar_ptr, mcast_mask=b_mcast_mask,
                                )
                        else:
                            if const_expr(self.policy_b is not None):
                                cute.copy(
                                    tma_atom_b, tBgB[(None, k_tile)], tBsB[(None, smem_idx)],
                                    tma_bar_ptr=tma_bar_ptr,
                                    cache_policy=cutlass.Int64(self.policy_b),
                                )
                            else:
                                cute.copy(
                                    tma_atom_b, tBgB[(None, k_tile)], tBsB[(None, smem_idx)],
                                    tma_bar_ptr=tma_bar_ptr,
                                )
                        ab_pipeline.producer_commit(ab_producer_state)
                        if const_expr(self.use_pdl and self.early_pdl_tail > 0):
                            if k_tile == pdl_trigger:
                                cute.arch.griddepcontrol_launch_dependents()
                        ab_producer_state.advance()
                        peek_empty = Boolean(True)
                        if k_tile + 1 < k_tile_cnt:
                            peek_empty = ab_pipeline.producer_try_acquire(ab_producer_state)

            if warp_idx != self.ab_load_warp_id:
                tmem.wait_for_alloc()

            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 1))

            if warp_idx == self.mma_warp_id:
                acc_tmem_ptr_mma = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base_mma = cute.make_tensor(acc_tmem_ptr_mma, tCtAcc_fake.layout)
                tCrA = tiled_mma.make_fragment_A(sA)
                tCrB = tiled_mma.make_fragment_B(sB)
                acc = tCtAcc_base_mma[None, None, None, 0]
                ab_consumer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.ab_stage
                )
                acc_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, 1
                )
                if is_leader_cta:
                    acc_pipeline.producer_acquire(acc_producer_state)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                num_k_blocks = cute.size(tCrA, mode=[2])
                if const_expr(
                    self.static_k_tiles is not None and self.static_k_tiles <= self.ab_stage
                ):
                    if is_leader_cta:
                        for k_tile in cutlass.range_constexpr(self.static_k_tiles):
                            ab_pipeline.consumer_wait(ab_consumer_state)
                            for k_blk_idx in cutlass.range(num_k_blocks, unroll_full=True):
                                k_coord = (None, None, k_blk_idx, k_tile)
                                cute.gemm(tiled_mma, acc, tCrA[k_coord], tCrB[k_coord], acc)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            ab_consumer_state.advance()
                        acc_pipeline.producer_commit(acc_producer_state)
                else:
                    if is_leader_cta:
                        for _k_tile in cutlass.range(k_tile_cnt, unroll=1):
                            ab_pipeline.consumer_wait(ab_consumer_state)
                            for k_blk_idx in cutlass.range(num_k_blocks, unroll_full=True):
                                k_coord = (None, None, k_blk_idx, ab_consumer_state.index)
                                cute.gemm(tiled_mma, acc, tCrA[k_coord], tCrB[k_coord], acc)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            ab_pipeline.consumer_release(ab_consumer_state)
                            ab_consumer_state.advance()
                        acc_pipeline.producer_commit(acc_producer_state)
                if const_expr(self.use_pdl and self.early_pdl_tail == 0):
                    cute.arch.griddepcontrol_launch_dependents()

            epi_store_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.epi_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            )
            is_tma_warp = warp_idx == 0
            if const_expr(self.num_warps == 4) or (warp_idx < 4):
                acc_consumer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, 1
                )
                acc_pipeline.consumer_wait(acc_consumer_state)
                acc_tmem_ptr_epi = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(acc_tmem_ptr_epi, tCtAcc_fake.layout)
                epi_tile = (
                    (self._epi_m, self._epi_n)
                    if const_expr(self._epi_warp_n == 1)
                    else (
                        cute.make_layout(self._epi_m),
                        cute.coalesce(
                            cute.make_layout(
                                (self._epi_n // self._epi_warp_n, self._epi_warp_n),
                                stride=(1, self.cta_tile_shape_mnk[1] // self._epi_warp_n),
                            )
                        ),
                    )
                )
                copy_atom_t2r = sm100_utils.get_tmem_load_op(
                    self.cta_tile_shape_mnk,
                    self.d_layout,
                    self.d_dtype,
                    self.acc_dtype,
                    epi_tile,
                    use_2cta_instrs,
                )
                tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
                tiled_copy_t2r = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
                tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
                cAcc_epi = cute.flat_divide(
                    cute.make_identity_tensor(self.cta_tile_shape_mnk[:2]), epi_tile
                )
                tTR_cAcc = thr_copy_t2r.partition_D(cAcc_epi)
                tTR_rAcc = cute.make_rmem_tensor(
                    tTR_cAcc[None, None, None, 0, 0].shape, self.acc_dtype
                )
                tTR_rD = cute.make_rmem_tensor(tTR_rAcc.shape, self.d_dtype)
                copy_atom_r2s = sm100_utils.get_smem_store_op(
                    self.d_layout, self.d_dtype, self.acc_dtype, tiled_copy_t2r
                )
                tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
                thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
                tRS_sD = thr_copy_r2s.partition_D(sD)
                tRS_rD = tiled_copy_r2s.retile(tTR_rD)
                gD_mn = cute.local_tile(mD_mn, self.cta_tile_shape_mnk[:2], (bidx, bidy))
                gD_epi = cute.zipped_divide(gD_mn, epi_tile)
                bSG_sD, bSG_gD = cpasync.tma_partition(
                    tma_atom_d, 0, cute.make_layout(1), cute.group_modes(sD, 0, 2), gD_epi
                )
                num_m = cute.size(tTR_tAcc, mode=[3])
                num_n = cute.size(tTR_tAcc, mode=[4])
                for epi_m in cutlass.range_constexpr(num_m):
                    for epi_n in cutlass.range_constexpr(num_n):
                        epi_buf = (epi_m * num_n + epi_n) % self.epi_stage
                        cute.copy(
                            tiled_copy_t2r,
                            tTR_tAcc[None, None, None, epi_m, epi_n, 0],
                            tTR_rAcc,
                        )
                        tTR_rD.store(tTR_rAcc.load().to(self.d_dtype))
                        if const_expr((epi_m * num_n + epi_n) >= self.epi_stage):
                            if is_tma_warp:
                                epi_store_pipeline.producer_acquire()
                            epi_barrier.arrive_and_wait()
                        cute.copy(tiled_copy_r2s, tRS_rD, tRS_sD[None, None, None, epi_buf])
                        cute.arch.fence_proxy("async.shared", space="cta")
                        epi_barrier.arrive_and_wait()
                        if is_tma_warp:
                            cute.copy(
                                tma_atom_d,
                                bSG_sD[(None, epi_buf)],
                                bSG_gD[(None, (epi_m, epi_n))],
                            )
                            epi_store_pipeline.producer_commit()
                cute.arch.fence_view_async_tmem_load()
                acc_pipeline.consumer_release(acc_consumer_state)

            # Release TMEM before draining TMA S2G stores so dependent PDL waves
            # can immediately allocate TMEM while sD drains to L2/GMEM.
            tmem.relinquish_alloc_permit()
            tmem_free_barrier.arrive_and_wait()
            if const_expr(cute.size(cluster_layout_vmnk) > 2):
                cute.arch.cluster_arrive_relaxed()
                cute.arch.cluster_wait()
            acc_tmem_ptr_free = tmem.retrieve_ptr(self.acc_dtype)
            tmem.free(acc_tmem_ptr_free)
            if is_tma_warp:
                epi_store_pipeline.producer_tail()

    return _LeanTmaStoreSm100Gemm


def _compile_lean_runner(
    spec: _LeanSpec,
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]:
    """Compile a Lean SM100 UMMA kernel for ``spec`` via TVM-FFI with AOT caching."""
    global _LEAN_CLS, _LEAN_TMA_CLS

    def _build_lean() -> Any:
        global _LEAN_CLS, _LEAN_TMA_CLS
        import cutlass
        import cutlass.cute as cute
        from quack.compile_utils import make_fake_stream, make_fake_tensor as fake_tensor

        bf16 = cutlass.BFloat16
        m_sym, n_sym, k_sym = cute.sym_int(), cute.sym_int(), cute.sym_int()
        if spec.swap_ab:
            mA = fake_tensor(bf16, (n_sym, k_sym), divisibility=8, leading_dim=1)
            mB = fake_tensor(bf16, (m_sym, k_sym), divisibility=8, leading_dim=1)
        else:
            mA = fake_tensor(bf16, (m_sym, k_sym), divisibility=8, leading_dim=1)
            mB = fake_tensor(bf16, (n_sym, k_sym), divisibility=8, leading_dim=1)
        mD = fake_tensor(bf16, (m_sym, n_sym), divisibility=8, leading_dim=1)

        with _LEAN_COMPILE_LOCK:
            if spec.tma_store:
                if _LEAN_TMA_CLS is None:
                    _LEAN_TMA_CLS = _build_lean_tma_kernel_class()
                gemm_obj = _LEAN_TMA_CLS(spec)
            else:
                if _LEAN_CLS is None:
                    _LEAN_CLS = _build_lean_kernel_class()
                gemm_obj = _LEAN_CLS(spec)
            return cute.compile(
                gemm_obj, mA, mB, mD, make_fake_stream(), options="--enable-tvm-ffi"
            )

    aot_tag = "sm100_lean_tma_linear_v1" if spec.tma_store else "sm100_lean_linear"
    compiled = load_or_compile_cute_aot(
        key_parts=(aot_tag, spec),
        source_files=(Path(__file__),),
        compile_options="--enable-tvm-ffi",
        enable_tvm_ffi=True,
        build_fn=_build_lean,
    )

    if spec.swap_ab:

        def _run_swap(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
            compiled(w, x, out)

        return _run_swap

    def _run_direct(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        compiled(x, w, out)

    return _run_direct


def _compile_quack_module(
    cute: Any,
    cutlass: Any,
    copy_utils: Any,
    policy_a: int | None,
    policy_b: int | None,
    *compile_args: Any,
    aot_key_parts: Any = None,
    **compile_kwargs: Any,
) -> Any:
    """Compile a QuACK kernel with optional per-operand TMA L2 cache policies."""

    def _do_compile() -> Any:
        with _QUACK_COMPILE_LOCK:
            if policy_a is None and policy_b is None:
                return cute.compile(*compile_args, **compile_kwargs)
            orig_fn = copy_utils.tma_get_block_copy_fn
            load_idx = 0

            def _wrapped_tma_get_block_copy_fn(*args: Any, **kwargs: Any) -> Any:
                nonlocal load_idx
                src_tensor = args[1] if len(args) > 1 else kwargs.get("src_tensor")
                src_is_smem = (
                    src_tensor is not None
                    and isinstance(src_tensor.iterator, cute.Pointer)
                    and src_tensor.memspace == cute.AddressSpace.smem
                )
                if not src_is_smem and "cache_policy" not in kwargs:
                    policy = policy_a if load_idx == 0 else (policy_b if load_idx == 1 else None)
                    load_idx += 1
                    if policy is not None:
                        kwargs["cache_policy"] = cutlass.Int64(policy)
                return orig_fn(*args, **kwargs)

            copy_utils.tma_get_block_copy_fn = _wrapped_tma_get_block_copy_fn
            try:
                return cute.compile(*compile_args, **compile_kwargs)
            finally:
                copy_utils.tma_get_block_copy_fn = orig_fn

    if aot_key_parts is None:
        return _do_compile()
    opts = str(compile_kwargs.get("options", ""))
    return load_or_compile_cute_aot(
        key_parts=aot_key_parts,
        source_files=(Path(__file__),),
        compile_options=opts,
        enable_tvm_ffi="--enable-tvm-ffi" in opts,
        build_fn=_do_compile,
    )


def _compile_quack_runner(
    spec: _QuackSpec,
    *,
    softcap30: bool = False,
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]:
    """Compile a QuACK SM100 persistent/CLC kernel for ``spec``."""
    import cutlass
    import cutlass.cute as cute
    import quack.copy_utils as copy_utils
    from quack.compile_utils import make_fake_stream, make_fake_tensor as fake_tensor
    from quack.cute_dsl_utils import get_max_active_clusters
    from quack.gemm_default_epi import GemmDefaultEpiMixin, GemmDefaultSm100
    from quack.tile_scheduler import RasterOrderOption, TileSchedulerOptions

    policy_a = _EVICT_POLICY_HINTS[spec.evict_a] if spec.evict_a is not None else None
    policy_b = _EVICT_POLICY_HINTS[spec.evict_b] if spec.evict_b is not None else None

    raster_map = {
        "Heuristic": RasterOrderOption.Heuristic,
        "AlongM": RasterOrderOption.AlongM,
        "AlongN": RasterOrderOption.AlongN,
    }
    raster_order = raster_map[spec.raster]

    bf16 = cutlass.BFloat16
    m_sym, n_sym, k_sym = cute.sym_int(), cute.sym_int(), cute.sym_int()
    if spec.swap_ab:
        mA = fake_tensor(bf16, (n_sym, k_sym), divisibility=8, leading_dim=1)
        mB = fake_tensor(bf16, (m_sym, k_sym), divisibility=8, leading_dim=1)
    else:
        mA = fake_tensor(bf16, (m_sym, k_sym), divisibility=8, leading_dim=1)
        mB = fake_tensor(bf16, (n_sym, k_sym), divisibility=8, leading_dim=1)
    mD = fake_tensor(bf16, (m_sym, n_sym), divisibility=8, leading_dim=1)

    gemm_cls: type[Any] = GemmDefaultSm100
    custom_stages = (
        spec.ab_stage is not None or spec.epi_stage is not None or spec.acc_stage is not None
    )
    if softcap30:
        if spec.swap_ab:
            raise ValueError("softcap30 fused epilogue does not support swap_ab")

        class _Softcap30GemmSm100(GemmDefaultSm100):
            @classmethod
            def _compute_stages(cls, *args: Any, **kwargs: Any):
                num_acc, ab_s, epi_s, epi_c = super()._compute_stages(*args, **kwargs)
                if spec.acc_stage is not None:
                    num_acc = min(num_acc, spec.acc_stage)
                if spec.ab_stage is not None:
                    ab_s = min(ab_s, spec.ab_stage)
                if spec.epi_stage is not None:
                    epi_s = min(epi_s, spec.epi_stage)
                return num_acc, ab_s, epi_s, epi_c

            @cute.jit
            def epi_visit_subtile(self, params, epi_loop_tensors, tRS_rD, tRS_rC=None):
                inv = cutlass.Float32(1.0 / 30.0)
                cap = cutlass.Float32(30.0)
                for i in cutlass.range(cute.size(tRS_rD), unroll_full=True):
                    x = tRS_rD[i].to(cutlass.BFloat16).to(cutlass.Float32)
                    d = (x * inv).to(cutlass.BFloat16).to(cutlass.Float32)
                    t = cute.math.tanh(d, fastmath=True).to(cutlass.BFloat16).to(cutlass.Float32)
                    tRS_rD[i] = (t * cap).to(cutlass.BFloat16).to(cutlass.Float32)
                return ()

        gemm_cls = _Softcap30GemmSm100
    elif custom_stages:

        class _CustomStageGemmSm100(GemmDefaultSm100):
            @classmethod
            def _compute_stages(cls, *args: Any, **kwargs: Any):
                num_acc, ab_s, epi_s, epi_c = super()._compute_stages(*args, **kwargs)
                if spec.acc_stage is not None:
                    num_acc = min(num_acc, spec.acc_stage)
                if spec.ab_stage is not None:
                    ab_s = min(ab_s, spec.ab_stage)
                if spec.epi_stage is not None:
                    epi_s = min(epi_s, spec.epi_stage)
                return num_acc, ab_s, epi_s, epi_c

        gemm_cls = _CustomStageGemmSm100

    gemm_obj = gemm_cls(
        cutlass.Float32,
        cutlass.Float32,
        (spec.tile_m, spec.tile_n, spec.tile_k),
        (spec.cluster_m, spec.cluster_n, 1),
        use_clc_persistence=spec.dynamic,
        use_pdl=spec.use_pdl,
    )
    gemm_obj.is_persistent = spec.persistent
    gemm_obj.occupancy = spec.occupancy
    if spec.swap_ab:
        gemm_obj.cd_transposed = True

    epi_static = GemmDefaultEpiMixin.EpilogueArguments(
        alpha=None,
        beta=None,
        mRowVecBroadcast=None,
        mColVecBroadcast=None,
        add_to_output=None,
        rounding_mode=None,
        sr_seed=None,
    )
    with torch.cuda.device(torch.cuda.current_device()):
        max_active_clusters = (
            get_max_active_clusters(spec.cluster_m * spec.cluster_n) if spec.persistent else 0
        )
    sched_compile = TileSchedulerOptions(
        max_active_clusters=cutlass.Int32(max_active_clusters),
        raster_order=raster_order,
        max_swizzle_size=cutlass.Int32(spec.swizzle),
    )
    sched_runtime = sched_compile._replace(raster_order=None)

    compiled = _compile_quack_module(
        cute,
        cutlass,
        copy_utils,
        policy_a,
        policy_b,
        gemm_obj,
        mA,
        mB,
        mD,
        None,
        epi_static,
        sched_compile,
        None,
        make_fake_stream(),
        None,
        None,
        aot_key_parts=("sm100_quack_linear", spec, bool(softcap30)),
        options="--enable-tvm-ffi",
    )

    if spec.swap_ab:

        def _run_swap(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
            compiled(w, x, out, None, epi_static, sched_runtime, None, None, None)

        return _run_swap

    def _run_direct(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        compiled(x, w, out, None, epi_static, sched_runtime, None, None, None)

    return _run_direct


def _is_16b_aligned_row_major(tensor: torch.Tensor) -> bool:
    """Return True if a 2D BF16 tensor is 16-byte aligned with non-overlapping 8-aligned row stride."""
    return (
        tensor.stride(1) == 1
        and tensor.stride(0) >= tensor.shape[1]
        and (tensor.stride(0) & 7) == 0
        and (tensor.data_ptr() & 15) == 0
    )


_SM103_FALLBACK_RUNNER_CACHE: dict[
    tuple[int, int, int, int], Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]
] = {}


def _run_deepgemm_fallback_into(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    load_deep_gemm_fn: Callable[[], Any],
) -> None:
    """Run calibrated 0-ULP QuACK/Lean fallback bypassing DeepGEMM BF16 on SM103."""
    m = int(hidden_states.shape[0])
    n, k = int(weight.shape[0]), int(weight.shape[1])
    dev = hidden_states.device
    if (
        not hidden_states.is_cuda
        or (n & 7) != 0
        or (k & 7) != 0
        or not is_sm100(dev)
    ):
        # Fail closed with the loader's original missing-DeepGEMM error on ineligible inputs.
        load_deep_gemm_fn()
        raise RuntimeError(f"SM100 QuACK/Lean fallback requires CUDA SM100/SM103 and 8-aligned (N,K), got ({n},{k})")
    x_run = hidden_states if _is_16b_aligned_row_major(hidden_states) else hidden_states.clone(memory_format=torch.contiguous_format)
    w_run = weight if _is_16b_aligned_row_major(weight) else weight.clone(memory_format=torch.contiguous_format)
    need_out_copy = not (output.is_contiguous() and (output.data_ptr() & 15) == 0)
    out_run = torch.empty((m, n), dtype=output.dtype, device=dev) if need_out_copy else output
    sms = _arch_sm_count(dev) or DEFAULT_BLACKWELL_SM_COUNT
    cache_key = (m, n, sms, id(load_deep_gemm_fn))
    runner = _SM103_FALLBACK_RUNNER_CACHE.get(cache_key)
    if runner is None:
        fallback_spec = _select_deep_gemm_fallback_spec(m, n, sm_count=sms)
        runner = _get_runner(fallback_spec, load_deep_gemm_fn)
        _SM103_FALLBACK_RUNNER_CACHE[cache_key] = runner
    runner(x_run, w_run, out_run)
    if need_out_copy:
        output.copy_(out_run)


def run_deepgemm_nt_into(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    *,
    load_deep_gemm_fn: Callable[[], Any],
    compiled_dims: str = "nk",
) -> None:
    """Execute ``deep_gemm.bf16_gemm_nt(..., compiled_dims=compiled_dims)`` into ``output``."""
    m = int(hidden_states.shape[0])
    if m == 0:
        return
    if hidden_states.is_cuda:
        torch.cuda.set_device(hidden_states.device)
    # DeepGEMM 2.8.1 BF16 diverges from 0-ULP QuACK/Lean at M > 2048 on SM103;
    # route SM103 BF16 directly to verified 0-ULP QuACK/Lean while keeping B200 fail-closed.
    if is_sm103(hidden_states.device):
        _run_deepgemm_fallback_into(hidden_states, weight, output, load_deep_gemm_fn)
        return
    dg = load_deep_gemm_fn()
    dg.bf16_gemm_nt(
        hidden_states,
        weight,
        output,
        compiled_dims=compiled_dims,
    )


def _get_runner(
    key: str,
    load_deep_gemm_fn: Callable[[], Any],
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]:
    """Return a cached compiled runner or DeepGEMM fallback closure for ``key``."""
    runner = _COMPILED_RUNNERS.get(key)
    if runner is not None:
        return runner

    if key in DEEPGEMM_NK_KEYS:

        def _run_dg_nk(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
            run_deepgemm_nt_into(x, w, out, load_deep_gemm_fn=load_deep_gemm_fn, compiled_dims="nk")

        return _run_dg_nk
    if key == "dg_mnk":

        def _run_dg_mnk(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
            run_deepgemm_nt_into(x, w, out, load_deep_gemm_fn=load_deep_gemm_fn, compiled_dims="mnk")

        return _run_dg_mnk

    with _RUNNER_COMPILE_LOCK:
        runner = _COMPILED_RUNNERS.get(key)
        if runner is not None:
            return runner
        if key in _LEAN_SPECS:
            runner = _compile_lean_runner(_LEAN_SPECS[key])
        elif key in _QUACK_SPECS:
            runner = _compile_quack_runner(_QUACK_SPECS[key])
        else:
            raise KeyError(f"Unknown SM100 linear kernel key: {key!r}")
        _COMPILED_RUNNERS[key] = runner
        return runner


get_runner = _get_runner


def run_sm100_spec_into(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    *,
    spec: str,
    load_deep_gemm_fn: Callable[[], Any],
) -> None:
    """Execute the 0-ULP SM100 linear kernel identified by ``spec`` into ``output``."""
    m = int(hidden_states.shape[0])
    if m == 0:
        return
    if hidden_states.is_cuda:
        torch.cuda.set_device(hidden_states.device)
    if spec in DEEPGEMM_SPEC_KEYS:
        run_deepgemm_nt_into(
            hidden_states,
            weight,
            output,
            load_deep_gemm_fn=load_deep_gemm_fn,
            compiled_dims="mnk" if spec == "dg_mnk" else "nk",
        )
        return
    runner = _get_runner(spec, load_deep_gemm_fn)
    runner(hidden_states, weight, output)


def run_sm100_softcap30_spec_into(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    *,
    spec: str = DEFAULT_SOFTCAP30_SPEC,
    load_deep_gemm_fn: Callable[[], Any] | None = None,
) -> None:
    """Execute 0-ULP SM100 linear with fused BF16 ``tanh(x/30)*30`` epilogue."""
    del load_deep_gemm_fn
    if int(hidden_states.shape[0]) == 0:
        return
    if hidden_states.is_cuda:
        torch.cuda.set_device(hidden_states.device)
    runner = _COMPILED_SOFTCAP30_RUNNERS.get(spec)
    if runner is None:
        with _RUNNER_COMPILE_LOCK:
            runner = _COMPILED_SOFTCAP30_RUNNERS.get(spec)
            if runner is None:
                runner = _compile_quack_runner(_QUACK_SPECS[spec], softcap30=True)
                _COMPILED_SOFTCAP30_RUNNERS[spec] = runner
    runner(hidden_states, weight, output)


@dataclass(frozen=True)
class Sm100LinearDispatcher:
    """Declarative SM100 linear spec-selection, validation, and execution facade."""

    model_name: str
    dispatch_by_nk: Mapping[tuple[int, int], tuple[tuple[int, str], ...]]
    default_spec: str = DEFAULT_SPEC
    is_supported_layout: Callable[[torch.Tensor, int, int], bool] | None = None
    default_load_deep_gemm_fn: Callable[[], Any] | None = None
    sm103_dispatch_by_nk: Mapping[tuple[int, int], tuple[tuple[int, str], ...]] | None = None

    def _active_dispatch(
        self, device: torch.device | int | None = None
    ) -> Mapping[tuple[int, int], tuple[tuple[int, str], ...]]:
        if self.sm103_dispatch_by_nk is not None and device is not None and is_sm103(device):
            return self.sm103_dispatch_by_nk
        return self.dispatch_by_nk

    def select_spec(
        self,
        n: int,
        k: int,
        m: int,
        *,
        spec_override: str | None = None,
        device: torch.device | int | None = None,
    ) -> str:
        """Select the SM100/SM103 linear spec key for shape ``(n, k, m)``."""
        table = self._active_dispatch(device)
        if (n, k) not in table:
            table = self.dispatch_by_nk
        return select_spec_with_override(
            n,
            k,
            m,
            table,
            model_name=self.model_name,
            spec_override=spec_override,
            default=self.default_spec,
        )

    def select_kernel_key(
        self,
        m: int,
        n: int,
        k: int,
        *,
        device: torch.device | int | None = None,
    ) -> str:
        """Select the SM100/SM103 linear kernel key for ``(m, n, k)``."""
        table = self._active_dispatch(device)
        if (n, k) not in table:
            table = self.dispatch_by_nk
        return select_bucket_spec(m, n, k, table, default=self.default_spec)

    def validate_inputs(
        self,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        output: torch.Tensor,
    ) -> tuple[int, int, int]:
        """Validate BF16 SM100 projection tensors and return ``(M, N, K)``."""
        return validate_sm100_linear_inputs(
            hidden_states,
            weight,
            output,
            model_name=self.model_name,
            supported_shapes=self.dispatch_by_nk,
            is_supported_layout=self.is_supported_layout,
        )

    def run_validated_into(
        self,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        output: torch.Tensor,
        *,
        spec_override: str | None = None,
        load_deep_gemm_fn: Callable[[], Any] | None = None,
    ) -> None:
        """Validate inputs and execute the selected SM100 linear spec into ``output``."""
        m, n, k = self.validate_inputs(hidden_states, weight, output)
        if m == 0:
            return
        torch.cuda.set_device(hidden_states.device)
        spec = self.select_spec(n, k, m, spec_override=spec_override, device=hidden_states.device)
        loader = self.default_load_deep_gemm_fn if load_deep_gemm_fn is None else load_deep_gemm_fn
        if loader is None:
            raise RuntimeError(f"{self.model_name} SM100 linear requires a DeepGEMM loader")
        run_sm100_spec_into(
            hidden_states,
            weight,
            output,
            spec=spec,
            load_deep_gemm_fn=loader,
        )

    def run_unchecked_into(
        self,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        output: torch.Tensor,
        *,
        load_deep_gemm_fn: Callable[[], Any],
    ) -> None:
        """Execute the selected 0-ULP SM100 linear kernel into ``output``."""
        m = int(hidden_states.shape[0])
        if m == 0:
            return
        if hidden_states.is_cuda:
            torch.cuda.set_device(hidden_states.device)
        n = int(weight.shape[0])
        k = int(hidden_states.shape[1])
        key = self.select_kernel_key(m, n, k, device=hidden_states.device)
        run_sm100_spec_into(
            hidden_states,
            weight,
            output,
            spec=key,
            load_deep_gemm_fn=load_deep_gemm_fn,
        )


def _compile_lean_f32_runner(
    spec: LeanSpec,
    *,
    aot_key_parts: tuple[Any, ...],
    extra_source_files: tuple[Path, ...] = (),
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]:
    """Compile and AOT-cache a Lean UMMA BF16->FP32 GEMM runner (single UMMA_K=16 chain)."""
    src_files = tuple(dict.fromkeys((Path(__file__).resolve(), *extra_source_files)))

    def _build_lean() -> Any:
        import cutlass
        import cutlass.cute as cute
        from quack.compile_utils import make_fake_stream, make_fake_tensor

        m_sym, n_sym, k_sym = cute.sym_int(), cute.sym_int(), cute.sym_int()
        if spec.swap_ab:
            mA = make_fake_tensor(cutlass.BFloat16, (n_sym, k_sym), divisibility=8, leading_dim=1)
            mB = make_fake_tensor(cutlass.BFloat16, (m_sym, k_sym), divisibility=8, leading_dim=1)
        else:
            mA = make_fake_tensor(cutlass.BFloat16, (m_sym, k_sym), divisibility=8, leading_dim=1)
            mB = make_fake_tensor(cutlass.BFloat16, (n_sym, k_sym), divisibility=8, leading_dim=1)
        mD = make_fake_tensor(cutlass.Float32, (m_sym, n_sym), divisibility=4, leading_dim=1)
        cls = _build_lean_tma_kernel_class() if spec.tma_store else _build_lean_kernel_class()
        return cute.compile(
            cls(spec),
            mA,
            mB,
            mD,
            make_fake_stream(),
            options="--enable-tvm-ffi",
        )

    compiled = load_or_compile_cute_aot(
        key_parts=aot_key_parts,
        source_files=src_files,
        compile_options="--enable-tvm-ffi",
        enable_tvm_ffi=True,
        build_fn=_build_lean,
    )
    if spec.swap_ab:

        def _run_lean_swap(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
            compiled(w, x, out)

        return _run_lean_swap

    def _run_lean_direct(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        compiled(x, w, out)

    return _run_lean_direct


def _compile_quack_f32_runner(
    spec: QuackSpec,
    *,
    aot_key_parts: tuple[Any, ...],
    extra_source_files: tuple[Path, ...] = (),
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]:
    """Compile and AOT-cache a QuACK SM100 BF16->FP32 GEMM runner (single UMMA_K=16 chain)."""
    import cutlass
    from quack.cute_dsl_utils import get_max_active_clusters
    from quack.gemm_default_epi import GemmDefaultEpiMixin
    from quack.tile_scheduler import RasterOrderOption, TileSchedulerOptions

    src_files = tuple(dict.fromkeys((Path(__file__).resolve(), *extra_source_files)))
    raster_map = {
        "Heuristic": RasterOrderOption.Heuristic,
        "AlongM": RasterOrderOption.AlongM,
        "AlongN": RasterOrderOption.AlongN,
    }
    epi_static = GemmDefaultEpiMixin.EpilogueArguments(
        alpha=None,
        beta=None,
        mRowVecBroadcast=None,
        mColVecBroadcast=None,
        add_to_output=None,
        rounding_mode=None,
        sr_seed=None,
    )
    with torch.cuda.device(torch.cuda.current_device()):
        max_active_clusters = (
            get_max_active_clusters(spec.cluster_m * spec.cluster_n) if spec.persistent else 0
        )
    sched_compile = TileSchedulerOptions(
        max_active_clusters=cutlass.Int32(max_active_clusters),
        raster_order=raster_map[spec.raster],
        max_swizzle_size=cutlass.Int32(spec.swizzle),
    )
    sched_runtime = sched_compile._replace(raster_order=None)

    def _build_quack() -> Any:
        import cutlass.cute as cute
        import quack.copy_utils as copy_utils
        from quack.compile_utils import make_fake_stream, make_fake_tensor
        from quack.gemm_default_epi import GemmDefaultSm100

        policy_a = _EVICT_POLICY_HINTS[spec.evict_a] if spec.evict_a is not None else None
        policy_b = _EVICT_POLICY_HINTS[spec.evict_b] if spec.evict_b is not None else None
        m_sym, n_sym, k_sym = cute.sym_int(), cute.sym_int(), cute.sym_int()
        if spec.swap_ab:
            mA = make_fake_tensor(cutlass.BFloat16, (n_sym, k_sym), divisibility=8, leading_dim=1)
            mB = make_fake_tensor(cutlass.BFloat16, (m_sym, k_sym), divisibility=8, leading_dim=1)
        else:
            mA = make_fake_tensor(cutlass.BFloat16, (m_sym, k_sym), divisibility=8, leading_dim=1)
            mB = make_fake_tensor(cutlass.BFloat16, (n_sym, k_sym), divisibility=8, leading_dim=1)
        mD = make_fake_tensor(cutlass.Float32, (m_sym, n_sym), divisibility=4, leading_dim=1)

        gemm_cls: type[Any] = GemmDefaultSm100
        if spec.ab_stage is not None or spec.epi_stage is not None or spec.acc_stage is not None:

            class _CustomF32StageGemmSm100(GemmDefaultSm100):
                @classmethod
                def _compute_stages(cls, *args: Any, **kwargs: Any):
                    num_acc, ab_s, epi_s, epi_c = super()._compute_stages(*args, **kwargs)
                    if spec.acc_stage is not None:
                        num_acc = min(num_acc, spec.acc_stage)
                    if spec.ab_stage is not None:
                        ab_s = min(ab_s, spec.ab_stage)
                    if spec.epi_stage is not None:
                        epi_s = min(epi_s, spec.epi_stage)
                    return num_acc, ab_s, epi_s, epi_c

            gemm_cls = _CustomF32StageGemmSm100

        gemm_obj = gemm_cls(
            cutlass.Float32,
            cutlass.Float32,
            (spec.tile_m, spec.tile_n, spec.tile_k),
            (spec.cluster_m, spec.cluster_n, 1),
            use_clc_persistence=spec.dynamic,
            use_pdl=spec.use_pdl,
        )
        gemm_obj.is_persistent = spec.persistent
        gemm_obj.occupancy = spec.occupancy
        if spec.swap_ab:
            gemm_obj.cd_transposed = True

        return _compile_quack_module(
            cute,
            cutlass,
            copy_utils,
            policy_a,
            policy_b,
            gemm_obj,
            mA,
            mB,
            mD,
            None,
            epi_static,
            sched_compile,
            None,
            make_fake_stream(),
            None,
            None,
            aot_key_parts=None,
            options="--enable-tvm-ffi",
        )

    compiled = load_or_compile_cute_aot(
        key_parts=aot_key_parts,
        source_files=src_files,
        compile_options="--enable-tvm-ffi",
        enable_tvm_ffi=True,
        build_fn=_build_quack,
    )
    if spec.swap_ab:

        def _run_quack_swap(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
            compiled(w, x, out, None, epi_static, sched_runtime, None, None, None)

        return _run_quack_swap

    def _run_quack_direct(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        compiled(x, w, out, None, epi_static, sched_runtime, None, None, None)

    return _run_quack_direct


def get_sm100_f32_runner(
    spec: LeanSpec | QuackSpec,
    *,
    aot_key_parts: tuple[Any, ...],
    extra_source_files: tuple[Path, ...] = (),
    device: torch.device | int | None = None,
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]:
    """Return a cached compiled BF16->FP32 SM100 runner for ``spec``."""
    if device is not None:
        torch.cuda.set_device(device)
    cached = _F32_RUNNER_CACHE.get(aot_key_parts)
    if cached is not None:
        return cached
    with _RUNNER_COMPILE_LOCK:
        cached = _F32_RUNNER_CACHE.get(aot_key_parts)
        if cached is not None:
            return cached
        if isinstance(spec, LeanSpec):
            runner = _compile_lean_f32_runner(
                spec,
                aot_key_parts=aot_key_parts,
                extra_source_files=extra_source_files,
            )
        elif isinstance(spec, QuackSpec):
            runner = _compile_quack_f32_runner(
                spec,
                aot_key_parts=aot_key_parts,
                extra_source_files=extra_source_files,
            )
        else:
            raise TypeError(f"Expected LeanSpec or QuackSpec, got {type(spec).__name__}")
        _F32_RUNNER_CACHE[aot_key_parts] = runner
        return runner


def run_sm100_f32_into(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    *,
    spec: LeanSpec | QuackSpec,
    aot_key_parts: tuple[Any, ...],
    extra_source_files: tuple[Path, ...] = (),
) -> None:
    """Execute a 0-ULP single-K-chain SM100 BF16->FP32 GEMM ``spec`` into ``output``."""
    if int(hidden_states.shape[0]) == 0 or int(weight.shape[0]) == 0:
        return
    if hidden_states.is_cuda:
        torch.cuda.set_device(hidden_states.device)
    runner = get_sm100_f32_runner(
        spec,
        aot_key_parts=aot_key_parts,
        extra_source_files=extra_source_files,
        device=hidden_states.device if hidden_states.is_cuda else None,
    )
    runner(hidden_states, weight, output)


def resolve_padded_n_linear_dim(
    n: int,
    k: int,
    *,
    n_align: int = 64,
    k_align: int = 64,
) -> int | None:
    """Return ``n_align``-padded ``N`` when ``(n, k)`` satisfies SM100 alignment, else ``None``."""
    if n <= 0 or k < k_align or (k % k_align) != 0:
        return None
    return ((int(n) + n_align - 1) // n_align) * n_align


def run_sm100_bf16_padded_n_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    n_align: int = 64,
    k_align: int = 64,
    spec: str | Callable[[int, int], str] = DEFAULT_SPEC,
    load_deep_gemm_fn: Callable[[], Any],
    compiled_dims: str = "nk",
    caller_name: str = "run_sm100_bf16_padded_n_linear",
) -> torch.Tensor:
    """Compute 0-ULP single-K-chain BF16 linear ``x @ weight.T`` with optional N-padding on SM100.

    Pads ``N`` up to a multiple of ``n_align`` when ``K >= k_align`` and ``K % k_align == 0``
    on SM100, dispatching either ``deep_gemm.bf16_gemm_nt`` (when ``spec`` resolves to
    ``"deep_gemm"`` / ``"dg_nk"``) or :func:`run_sm100_spec_into` (for Lean/QuACK specs).
    Falls back cleanly to :func:`fixed_matmul._fixed_matmul` off-SM100 or for unaligned ``K``,
    and to FP32-accumulated BF16 matmul on CPU.
    """
    if x.ndim < 2 or weight.ndim != 2:
        raise ValueError(
            f"{caller_name} requires x.ndim >= 2 and 2D weight, got "
            f"x={tuple(x.shape)} weight={tuple(weight.shape)}"
        )
    orig_shape = x.shape
    k = int(orig_shape[-1])
    n, w_k = int(weight.shape[0]), int(weight.shape[1])
    if k != w_k:
        raise ValueError(f"{caller_name} K mismatch: x has {k}, weight has {w_k}")
    if x.device != weight.device:
        raise ValueError("x and weight must share one device")
    out_shape = (*orig_shape[:-1], n)
    if out is not None:
        if tuple(out.shape) != out_shape:
            raise ValueError(f"out shape {tuple(out.shape)} != expected {out_shape}")
        if out.device != x.device:
            raise ValueError("out must be on the same device as x")

    x_2d = x.reshape(-1, k)
    m = int(x_2d.shape[0])

    if not x.is_cuda:
        if m == 0 or n == 0:
            return out if out is not None else torch.empty(out_shape, dtype=torch.bfloat16, device=x.device)
        if k == 0:
            if out is not None:
                out.zero_()
                return out
            return torch.zeros(out_shape, dtype=torch.bfloat16, device=x.device)
        x_f = x_2d.to(torch.bfloat16).to(torch.float32)
        w_f = weight.to(torch.bfloat16).to(torch.float32)
        res = torch.matmul(x_f, w_f.transpose(0, 1)).to(torch.bfloat16).reshape(out_shape)
        if out is not None:
            out.copy_(res)
            return out
        return res

    dev = x.device
    with torch.cuda.device(dev):
        if m == 0 or n == 0:
            return out if out is not None else torch.empty(out_shape, dtype=torch.bfloat16, device=dev)
        if k == 0:
            if out is not None:
                out.zero_()
                return out
            return torch.zeros(out_shape, dtype=torch.bfloat16, device=dev)

        x_c = (
            x_2d
            if (x_2d.dtype is torch.bfloat16 and x_2d.is_contiguous())
            else x_2d.to(torch.bfloat16).contiguous()
        )
        w_c = (
            weight
            if (weight.dtype is torch.bfloat16 and weight.is_contiguous())
            else weight.to(torch.bfloat16).contiguous()
        )
        n_pad = resolve_padded_n_linear_dim(n, k, n_align=n_align, k_align=k_align)
        if is_sm100(dev) and n_pad is not None:
            resolved_spec = spec(m, k) if callable(spec) else spec

            def _exec(w_exec: torch.Tensor, out_exec: torch.Tensor) -> None:
                if resolved_spec in DEEPGEMM_NK_KEYS:
                    run_deepgemm_nt_into(
                        x_c,
                        w_exec,
                        out_exec,
                        load_deep_gemm_fn=load_deep_gemm_fn,
                        compiled_dims=compiled_dims,
                    )
                else:
                    run_sm100_spec_into(
                        x_c,
                        w_exec,
                        out_exec,
                        spec=resolved_spec,
                        load_deep_gemm_fn=load_deep_gemm_fn,
                    )

            if n_pad != n:
                w_run = torch.zeros((n_pad, k), dtype=torch.bfloat16, device=dev)
                w_run[:n].copy_(w_c)
                out_run = torch.empty((m, n_pad), dtype=torch.bfloat16, device=dev)
                _exec(w_run, out_run)
                res_2d = out_run[:, :n]
                if out is not None:
                    out.reshape(m, n).copy_(res_2d)
                    return out
                return res_2d.contiguous().reshape(out_shape)

            if out is not None and out.dtype is torch.bfloat16 and out.is_contiguous():
                _exec(w_c, out.reshape(m, n))
                return out
            out_run = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            _exec(w_c, out_run)
            if out is not None:
                out.reshape(m, n).copy_(out_run)
                return out
            return out_run.reshape(out_shape)

        from .fixed_matmul import _fixed_matmul

        res_fb = _fixed_matmul(x_c, w_c, output_dtype=torch.bfloat16)
        if out is not None:
            out.reshape(m, n).copy_(res_fb)
            return out
        return res_fb.reshape(out_shape)
