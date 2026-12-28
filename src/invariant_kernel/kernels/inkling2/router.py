# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 0-ULP Inkling-2 MoE Router (BF16->FP32 GEMM + Top-8 Log-Space Renorm).

Implements the frozen Inkling-2-Small MoE routing contract (``E=384, K=8, H=4608,
route_scale=8.0``) with bitwise ``0-ULP`` P-D-F batch invariance and exact
analytical autograd backward:

1. **Fixed-order BF16 -> FP32 logits projection** (``inkling2_router_logits``):
   - Single sequential FP32 K-chain ``x_bf16 [T, H] @ gate_weight_bf16 [E, H]^T``
     via calibrated 2-CTA SM100 CuTe ``tcgen05`` kernels (reusing
     ``kernels/common/linear/sm100_core`` ``_QuackSpec`` persistent CLC and
     ``_LeanSpec`` TMA-store/Lean schedules with ``Float32`` output, zero
     Split-K, zero intermediate BF16 cast) and a bit-equivalent single-K-chain
     Triton fallback for non-64-aligned shapes or non-SM100 CUDA devices.
2. **Deterministic Top-8 lower-ID tie-break + log-space ``_sum8`` renorm**
   (``inkling2_route_from_logits``):
   - Zero-SMEM 1-warp/row SM100 CuTe kernel (``E=384, K=8``) using hardware
     ``redux.sync.max.f32`` + ``vote_ballot_sync`` exact lower-ID tie-break and
     3-shuffle ``_sum8`` log-space renormalization, plus a general Triton path
     for other ``(E, K)`` geometries or non-SM100 devices.
   - Numerically stable log-space renormalization matching vLLM's ``_sum8`` tree
     ``((e0 + e2) + (e1 + e3)) + ((e4 + e6) + (e5 + e7))`` scaled by ``route_scale=8.0``.
3. **Exact analytical autograd backward** (``inkling2_moe_router``):
   - Differentiates ``w_k = route_scale * softmax_k(log_sigmoid(z_k))`` via
     ``d_logits[t, id_k] = p_k * (route_scale * dw_k - sum_j(w_j * dw_j)) * sigmoid(-z_k)``,
     with a fused SMEM-staged 1-store BF16 SM100 CuTe kernel on ``E=384, K=8``
     eliminating separate FP32 zero-fill and FP32->BF16 cast traffic while
     producing exact ``(d_x, d_gate_weight)`` (``gate_bias`` affects only discrete top-K).

Acyclic boundary: imports strictly from ``invariant_kernel.kernels.common``
and uses zero non-I/O environment knobs.
"""

from __future__ import annotations

import math
from pathlib import Path
import threading
from typing import Any

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..common.arch import is_sm100
from ..common.cute_aot_cache import load_or_compile_cute_aot
from ..common.linear.deep_gemm_loader import make_deep_gemm_loader
from ..common.linear.sm100_core import (
    LeanSpec,
    QuackSpec,
    get_sm100_f32_runner,
    resolve_padded_n_linear_dim,
    run_sm100_bf16_padded_n_linear,
    run_sm100_f32_into,
)

INKLING2_ROUTER_HIDDEN_SIZE: int = 4608
INKLING2_ROUTER_NUM_EXPERTS: int = 384
INKLING2_ROUTER_TOP_K: int = 8
INKLING2_ROUTER_ROUTE_SCALE: float = 8.0

_LOG2E: float = math.log2(math.e)

_ROUTER_COMPILE_LOCK = threading.Lock()
_ROUTER_RUNNER_CACHE: dict[tuple[Any, ...], Any] = {}
_load_inkling2_deep_gemm = make_deep_gemm_loader(
    consumer_label="Inkling-2 BF16 linear",
    allow_vllm_vendored=True,
    require_bf16_gemm_nt=True,
    track_sys_modules=True,
)

# Compact calibrated SM100 BF16->FP32 GEMM schedule table (6 AOT kernels total).
# Every schedule executes an identical sequential UMMA_K=16 FP32 K-chain (zero Split-K,
# zero BF16 output cast), guaranteeing exact 0-ULP bitwise parity across all (M, N, K).
_F32_GEMM_LEAN_SPECS: dict[str, LeanSpec] = {
    "L_f32_sw_128x32_k128_c21_tma": LeanSpec(
        (128, 32, 128),
        (2, 1),
        swap_ab=True,
        evict_a="first",
        evict_b="last",
        tma_store=True,
        epi_stage=2,
    ),
    "L_f32_128x64_k128_c21_tma": LeanSpec(
        (128, 64, 128),
        (2, 1),
        swap_ab=False,
        evict_a="last",
        evict_b="first",
        tma_store=True,
        epi_stage=2,
        epi_tile_n=32,
    ),
    "L_f32_128x32_k128_c21_xFwL": LeanSpec(
        (128, 32, 128),
        (2, 1),
        swap_ab=False,
        evict_a="first",
        evict_b="last",
        tma_store=False,
    ),
}

_F32_GEMM_QUACK_SPECS: dict[str, QuackSpec] = {
    "Q_f32_sw_256x128_c21_clc_xL": QuackSpec(
        256,
        128,
        2,
        1,
        swap_ab=True,
        persistent=True,
        dynamic=True,
        swizzle=1,
        raster="AlongM",
        tile_k=64,
        evict_b="last",
    ),
    "Q_f32_sw_256x256_c21_clc_z1M_s6e1_xL": QuackSpec(
        256,
        256,
        2,
        1,
        swap_ab=True,
        persistent=True,
        dynamic=True,
        swizzle=1,
        raster="AlongM",
        tile_k=64,
        ab_stage=6,
        epi_stage=1,
        evict_b="last",
    ),
    "Q_f32_256x192_c21_clc_z1M_s7e1_wL": QuackSpec(
        256,
        192,
        2,
        1,
        swap_ab=False,
        persistent=True,
        dynamic=True,
        swizzle=1,
        raster="AlongM",
        tile_k=64,
        ab_stage=7,
        epi_stage=1,
        evict_b="last",
    ),
}

INKLING2_F32_GEMM_SPEC_KEYS: tuple[str, ...] = (
    *_F32_GEMM_LEAN_SPECS.keys(),
    *_F32_GEMM_QUACK_SPECS.keys(),
)


def _select_sm100_f32_gemm_spec_key(m: int, n_pad: int) -> str:
    """Select the calibrated 0-ULP SM100 BF16->FP32 GEMM schedule for ``(m, n_pad)``."""
    if n_pad > 1024:
        # LM-head (TP8 N=25008 .. TP1 N=200064):
        # M <= 32 decode bandwidth-bound; 33..384 mid-batch; >384 compute-bound 256x256 CLC.
        if m <= 32:
            return "L_f32_sw_128x32_k128_c21_tma"
        if m <= 384:
            return "Q_f32_sw_256x128_c21_clc_xL"
        return "Q_f32_sw_256x256_c21_clc_z1M_s6e1_xL"
    if n_pad > 64:
        # MoE router (N=384) and medium-N FP32 projections:
        # Crossover at midpoint M=4608 avoids +1 cliffs at 4096/8192.
        if m <= 4608:
            return "L_f32_128x64_k128_c21_tma"
        return "Q_f32_256x192_c21_clc_z1M_s7e1_wL"
    # Small-N projections (dynamic_tap_proj N=32, padded N<=64):
    if m <= 3072:
        return "L_f32_128x64_k128_c21_tma"
    return "L_f32_128x32_k128_c21_xFwL"


def _resolve_sm100_lean_n_pad(n: int, k: int) -> int | None:
    """Return 4-aligned padded N for SM100 CuTe BF16->FP32 GEMM, or ``None``."""
    return resolve_padded_n_linear_dim(n, k, n_align=4, k_align=64)


def _resolve_bf16_linear_n_pad(n: int, k: int) -> int | None:
    """Return 64-aligned padded N for SM100 DeepGEMM BF16 linear, or ``None``."""
    return resolve_padded_n_linear_dim(n, k, n_align=64, k_align=64)


def _resolve_f32_gemm_spec_and_key(spec_key: str) -> tuple[LeanSpec | QuackSpec, tuple[Any, ...]]:
    """Return ``(spec, aot_key_parts)`` for a calibrated Inkling-2 BF16->FP32 GEMM schedule."""
    if spec_key in _F32_GEMM_LEAN_SPECS:
        return _F32_GEMM_LEAN_SPECS[spec_key], ("inkling2_f32_gemm_lean_v2", spec_key)
    if spec_key in _F32_GEMM_QUACK_SPECS:
        return _F32_GEMM_QUACK_SPECS[spec_key], ("inkling2_f32_gemm_quack_v2", spec_key)
    raise KeyError(f"Unknown Inkling-2 SM100 FP32-out GEMM spec: {spec_key!r}")


def _get_sm100_f32_gemm_runner(spec_key: str) -> Any:
    """Compile and AOT-cache a calibrated single-K-chain SM100 BF16->FP32 GEMM runner."""
    spec, aot_key_parts = _resolve_f32_gemm_spec_and_key(spec_key)
    return get_sm100_f32_runner(
        spec,
        aot_key_parts=aot_key_parts,
        extra_source_files=(Path(__file__).resolve(),),
    )


def _get_sm100_route_e384_k8_runner(*, has_bias: bool) -> Any:
    """Compile and AOT-cache zero-SMEM 1-warp/row SM100 CuTe ``E=384, K=8`` router."""
    key = ("inkling2_route_e384_k8_sm100_v1", bool(has_bias))
    cached = _ROUTER_RUNNER_CACHE.get(key)
    if cached is not None:
        return cached
    with _ROUTER_COMPILE_LOCK:
        cached = _ROUTER_RUNNER_CACHE.get(key)
        if cached is not None:
            return cached

        from ..common import cute_ptx_math as _ptx_math
        from ..common import cute_ptx_mem as _ptx_mem

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute
            from cutlass import Float32, Int32, Int64

            _abs_f32 = _ptx_math.abs_f32
            _add_rn = _ptx_math.add_rn
            _ctz_u32 = _ptx_math.ctz_u32
            _ex2_noftz = _ptx_math.ex2_noftz
            _max_f32 = _ptx_math.max_f32
            _min_f32 = _ptx_math.min_f32
            _mul_rn = _ptx_math.mul_rn
            _nv_logf = _ptx_math.nv_logf
            _popc_u32 = _ptx_math.popc_u32
            _rcp_rn = _ptx_math.rcp_rn
            _shfl_bfly_f32 = _ptx_math.shfl_bfly_f32
            _shfl_bfly_s32 = _ptx_math.shfl_bfly_s32
            _shfl_idx_s32 = _ptx_math.shfl_idx_s32
            _sub_rn = _ptx_math.sub_rn
            _warp_redux_max_f32 = _ptx_math.warp_redux_max_f32
            ld_global_f32 = _ptx_mem.ld_global_f32
            ld_global_v4_f32 = _ptx_mem.ld_global_v4_f32

            class _Inkling2RouteE384K8Sm100:
                def __init__(self, warps: int = 4, use_bias: bool = True) -> None:
                    self.warps = int(warps)
                    self.threads = self.warps * 32
                    self.use_bias = bool(use_bias)

                @cute.jit
                def __call__(
                    self,
                    mLogits,
                    mBias,
                    mOutW,
                    mOutI,
                    n_rows,
                    logits_rs_bytes,
                    route_scale,
                    grid_x,
                    stream,
                ):
                    self.kernel(
                        mLogits, mBias, mOutW, mOutI, n_rows, logits_rs_bytes, route_scale
                    ).launch(grid=(grid_x, 1, 1), block=(self.threads, 1, 1), stream=stream)

                @cute.kernel
                def kernel(
                    self,
                    mLogits,
                    mBias,
                    mOutW,
                    mOutI,
                    n_rows,
                    logits_rs_bytes,
                    route_scale,
                ):
                    bidx, _, _ = cute.arch.block_idx()
                    tidx, _, _ = cute.arch.thread_idx()
                    warp_id = tidx >> Int32(5)
                    lane = tidx & Int32(31)
                    row = Int64(bidx) * Int64(self.warps) + Int64(warp_id)
                    if row < n_rows:
                        l_row = mLogits.iterator.toint() + row * logits_rs_bytes
                        e0 = lane * Int32(4)
                        e1 = Int32(128) + e0
                        e2 = Int32(256) + e0
                        z0, z1, z2, z3 = ld_global_v4_f32(l_row + Int64(e0 * Int32(4)))
                        z4, z5, z6, z7 = ld_global_v4_f32(l_row + Int64(e1 * Int32(4)))
                        z8, z9, z10, z11 = ld_global_v4_f32(l_row + Int64(e2 * Int32(4)))

                        neg_log2e = Float32(-_LOG2E)
                        pos_log2e = Float32(_LOG2E)
                        one = Float32(1.0)
                        s0 = _rcp_rn(_add_rn(one, _ex2_noftz(_mul_rn(z0, neg_log2e))))
                        s1 = _rcp_rn(_add_rn(one, _ex2_noftz(_mul_rn(z1, neg_log2e))))
                        s2 = _rcp_rn(_add_rn(one, _ex2_noftz(_mul_rn(z2, neg_log2e))))
                        s3 = _rcp_rn(_add_rn(one, _ex2_noftz(_mul_rn(z3, neg_log2e))))
                        s4 = _rcp_rn(_add_rn(one, _ex2_noftz(_mul_rn(z4, neg_log2e))))
                        s5 = _rcp_rn(_add_rn(one, _ex2_noftz(_mul_rn(z5, neg_log2e))))
                        s6 = _rcp_rn(_add_rn(one, _ex2_noftz(_mul_rn(z6, neg_log2e))))
                        s7 = _rcp_rn(_add_rn(one, _ex2_noftz(_mul_rn(z7, neg_log2e))))
                        s8 = _rcp_rn(_add_rn(one, _ex2_noftz(_mul_rn(z8, neg_log2e))))
                        s9 = _rcp_rn(_add_rn(one, _ex2_noftz(_mul_rn(z9, neg_log2e))))
                        s10 = _rcp_rn(_add_rn(one, _ex2_noftz(_mul_rn(z10, neg_log2e))))
                        s11 = _rcp_rn(_add_rn(one, _ex2_noftz(_mul_rn(z11, neg_log2e))))

                        if cutlass.const_expr(self.use_bias):
                            b_base = mBias.iterator.toint()
                            b0, b1, b2, b3 = ld_global_v4_f32(b_base + Int64(e0 * Int32(4)))
                            b4, b5, b6, b7 = ld_global_v4_f32(b_base + Int64(e1 * Int32(4)))
                            b8, b9, b10, b11 = ld_global_v4_f32(b_base + Int64(e2 * Int32(4)))
                            c0 = _add_rn(s0, b0)
                            c1 = _add_rn(s1, b1)
                            c2 = _add_rn(s2, b2)
                            c3 = _add_rn(s3, b3)
                            c4 = _add_rn(s4, b4)
                            c5 = _add_rn(s5, b5)
                            c6 = _add_rn(s6, b6)
                            c7 = _add_rn(s7, b7)
                            c8 = _add_rn(s8, b8)
                            c9 = _add_rn(s9, b9)
                            c10 = _add_rn(s10, b10)
                            c11 = _add_rn(s11, b11)
                        else:
                            c0, c1, c2, c3 = s0, s1, s2, s3
                            c4, c5, c6, c7 = s4, s5, s6, s7
                            c8, c9, c10, c11 = s8, s9, s10, s11

                        lane_max = _max_f32(
                            _max_f32(
                                _max_f32(_max_f32(c0, c1), _max_f32(c2, c3)),
                                _max_f32(_max_f32(c4, c5), _max_f32(c6, c7)),
                            ),
                            _max_f32(_max_f32(c8, c9), _max_f32(c10, c11)),
                        )
                        picked_val = Float32(float("nan"))
                        avail_mask = Int32(0xFFF)
                        my_id = Int32(0)

                        for k_i in cutlass.range_constexpr(8):
                            max_c = _warp_redux_max_f32(lane_max)
                            is_max = (avail_mask != Int32(0)) and (lane_max == max_c)
                            tie_mask = cute.arch.vote_ballot_sync(is_max)
                            win_id = Int32(0)
                            if _popc_u32(tie_mask) == Int32(1):
                                win_lane = _ctz_u32(tie_mask)
                                local_eid = Int32(999)
                                if lane == win_lane:
                                    loc_s = Int32(11)
                                    if c11 == max_c and ((avail_mask & Int32(1 << 11)) != Int32(0)):
                                        loc_s = Int32(11)
                                    if c10 == max_c and ((avail_mask & Int32(1 << 10)) != Int32(0)):
                                        loc_s = Int32(10)
                                    if c9 == max_c and ((avail_mask & Int32(1 << 9)) != Int32(0)):
                                        loc_s = Int32(9)
                                    if c8 == max_c and ((avail_mask & Int32(1 << 8)) != Int32(0)):
                                        loc_s = Int32(8)
                                    if c7 == max_c and ((avail_mask & Int32(1 << 7)) != Int32(0)):
                                        loc_s = Int32(7)
                                    if c6 == max_c and ((avail_mask & Int32(1 << 6)) != Int32(0)):
                                        loc_s = Int32(6)
                                    if c5 == max_c and ((avail_mask & Int32(1 << 5)) != Int32(0)):
                                        loc_s = Int32(5)
                                    if c4 == max_c and ((avail_mask & Int32(1 << 4)) != Int32(0)):
                                        loc_s = Int32(4)
                                    if c3 == max_c and ((avail_mask & Int32(1 << 3)) != Int32(0)):
                                        loc_s = Int32(3)
                                    if c2 == max_c and ((avail_mask & Int32(1 << 2)) != Int32(0)):
                                        loc_s = Int32(2)
                                    if c1 == max_c and ((avail_mask & Int32(1 << 1)) != Int32(0)):
                                        loc_s = Int32(1)
                                    if c0 == max_c and ((avail_mask & Int32(1 << 0)) != Int32(0)):
                                        loc_s = Int32(0)
                                    local_eid = (
                                        (loc_s >> Int32(2)) * Int32(128)
                                        + e0
                                        + (loc_s & Int32(3))
                                    )
                                    if cutlass.const_expr(k_i + 1 < 8):
                                        avail_mask = avail_mask ^ (Int32(1) << loc_s)
                                        c0 = picked_val if loc_s == Int32(0) else c0
                                        c1 = picked_val if loc_s == Int32(1) else c1
                                        c2 = picked_val if loc_s == Int32(2) else c2
                                        c3 = picked_val if loc_s == Int32(3) else c3
                                        c4 = picked_val if loc_s == Int32(4) else c4
                                        c5 = picked_val if loc_s == Int32(5) else c5
                                        c6 = picked_val if loc_s == Int32(6) else c6
                                        c7 = picked_val if loc_s == Int32(7) else c7
                                        c8 = picked_val if loc_s == Int32(8) else c8
                                        c9 = picked_val if loc_s == Int32(9) else c9
                                        c10 = picked_val if loc_s == Int32(10) else c10
                                        c11 = picked_val if loc_s == Int32(11) else c11
                                        lane_max = _max_f32(
                                            _max_f32(
                                                _max_f32(_max_f32(c0, c1), _max_f32(c2, c3)),
                                                _max_f32(_max_f32(c4, c5), _max_f32(c6, c7)),
                                            ),
                                            _max_f32(_max_f32(c8, c9), _max_f32(c10, c11)),
                                        )
                                win_id = _shfl_idx_s32(local_eid, win_lane)
                            else:
                                cand_eid = Int32(999)
                                loc_s = Int32(11)
                                if is_max:
                                    if c11 == max_c and ((avail_mask & Int32(1 << 11)) != Int32(0)):
                                        loc_s = Int32(11)
                                    if c10 == max_c and ((avail_mask & Int32(1 << 10)) != Int32(0)):
                                        loc_s = Int32(10)
                                    if c9 == max_c and ((avail_mask & Int32(1 << 9)) != Int32(0)):
                                        loc_s = Int32(9)
                                    if c8 == max_c and ((avail_mask & Int32(1 << 8)) != Int32(0)):
                                        loc_s = Int32(8)
                                    if c7 == max_c and ((avail_mask & Int32(1 << 7)) != Int32(0)):
                                        loc_s = Int32(7)
                                    if c6 == max_c and ((avail_mask & Int32(1 << 6)) != Int32(0)):
                                        loc_s = Int32(6)
                                    if c5 == max_c and ((avail_mask & Int32(1 << 5)) != Int32(0)):
                                        loc_s = Int32(5)
                                    if c4 == max_c and ((avail_mask & Int32(1 << 4)) != Int32(0)):
                                        loc_s = Int32(4)
                                    if c3 == max_c and ((avail_mask & Int32(1 << 3)) != Int32(0)):
                                        loc_s = Int32(3)
                                    if c2 == max_c and ((avail_mask & Int32(1 << 2)) != Int32(0)):
                                        loc_s = Int32(2)
                                    if c1 == max_c and ((avail_mask & Int32(1 << 1)) != Int32(0)):
                                        loc_s = Int32(1)
                                    if c0 == max_c and ((avail_mask & Int32(1 << 0)) != Int32(0)):
                                        loc_s = Int32(0)
                                    cand_eid = (
                                        (loc_s >> Int32(2)) * Int32(128)
                                        + e0
                                        + (loc_s & Int32(3))
                                    )
                                elif tie_mask == Int32(0) and avail_mask != Int32(0):
                                    # All remaining values are NaN: pick lowest available expert ID
                                    # so win_id stays strictly in [0, 383] with no OOB load.
                                    loc_s = _ctz_u32(avail_mask)
                                    cand_eid = (
                                        (loc_s >> Int32(2)) * Int32(128)
                                        + e0
                                        + (loc_s & Int32(3))
                                    )
                                win_id = cand_eid
                                for off in cutlass.range_constexpr(5):
                                    other_e = _shfl_bfly_s32(win_id, Int32(16 >> off))
                                    if other_e < win_id:
                                        win_id = other_e
                                if cutlass.const_expr(k_i + 1 < 8):
                                    if cand_eid == win_id:
                                        avail_mask = avail_mask ^ (Int32(1) << loc_s)
                                        c0 = picked_val if loc_s == Int32(0) else c0
                                        c1 = picked_val if loc_s == Int32(1) else c1
                                        c2 = picked_val if loc_s == Int32(2) else c2
                                        c3 = picked_val if loc_s == Int32(3) else c3
                                        c4 = picked_val if loc_s == Int32(4) else c4
                                        c5 = picked_val if loc_s == Int32(5) else c5
                                        c6 = picked_val if loc_s == Int32(6) else c6
                                        c7 = picked_val if loc_s == Int32(7) else c7
                                        c8 = picked_val if loc_s == Int32(8) else c8
                                        c9 = picked_val if loc_s == Int32(9) else c9
                                        c10 = picked_val if loc_s == Int32(10) else c10
                                        c11 = picked_val if loc_s == Int32(11) else c11
                                        lane_max = _max_f32(
                                            _max_f32(
                                                _max_f32(_max_f32(c0, c1), _max_f32(c2, c3)),
                                                _max_f32(_max_f32(c4, c5), _max_f32(c6, c7)),
                                            ),
                                            _max_f32(_max_f32(c8, c9), _max_f32(c10, c11)),
                                        )
                            if lane == Int32(k_i):
                                my_id = win_id

                        my_z = Float32(0.0)
                        if lane < Int32(8):
                            my_z = ld_global_f32(l_row + Int64(my_id) * Int64(4))
                        az = _abs_f32(my_z)
                        mz = _min_f32(my_z, Float32(0.0))
                        eneg = _ex2_noftz(_mul_rn(az, neg_log2e))
                        log1p_e = (
                            _mul_rn(eneg, _sub_rn(one, _mul_rn(Float32(0.5), eneg)))
                            if eneg < Float32(1.0e-4)
                            else _nv_logf(_add_rn(one, eneg))
                        )
                        lp = _sub_rn(mz, log1p_e)
                        max_lp = lp
                        max_lp = _max_f32(max_lp, _shfl_bfly_f32(max_lp, Int32(4)))
                        max_lp = _max_f32(max_lp, _shfl_bfly_f32(max_lp, Int32(2)))
                        max_lp = _max_f32(max_lp, _shfl_bfly_f32(max_lp, Int32(1)))
                        shifted = _ex2_noftz(_mul_rn(_sub_rn(lp, max_lp), pos_log2e))
                        # Exact _sum8 butterfly tree: ((e0+e2)+(e1+e3))+((e4+e6)+(e5+e7))
                        s2 = _add_rn(shifted, _shfl_bfly_f32(shifted, Int32(2)))
                        s4 = _add_rn(s2, _shfl_bfly_f32(s2, Int32(1)))
                        total = _add_rn(s4, _shfl_bfly_f32(s4, Int32(4)))
                        lse = _add_rn(max_lp, _nv_logf(total))
                        w = _mul_rn(_ex2_noftz(_mul_rn(_sub_rn(lp, lse), pos_log2e)), route_scale)
                        if lane < Int32(8):
                            mOutI[row, Int64(lane)] = my_id
                            mOutW[row, Int64(lane)] = w

            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            f_logits = cute.runtime.make_fake_tensor(
                Float32, (cute.sym_int64(), 384), (cute.sym_int64(), 1), assumed_align=16
            )
            f_bias = cute.runtime.make_fake_tensor(Float32, (384,), (1,), assumed_align=16)
            f_outw = cute.runtime.make_fake_tensor(
                Float32, (cute.sym_int64(), 8), (8, 1), assumed_align=16
            )
            f_outi = cute.runtime.make_fake_tensor(
                Int32, (cute.sym_int64(), 8), (8, 1), assumed_align=16
            )
            return cute.compile(
                _Inkling2RouteE384K8Sm100(warps=4, use_bias=has_bias),
                f_logits,
                f_bias,
                f_outw,
                f_outi,
                Int64(0),
                Int64(384 * 4),
                Float32(8.0),
                Int32(1),
                stream,
                options="--enable-tvm-ffi",
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=(
                Path(__file__).resolve(),
                Path(_ptx_math.__file__).resolve(),
                Path(_ptx_mem.__file__).resolve(),
            ),
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _ROUTER_RUNNER_CACHE[key] = fn
        return fn


def _get_sm100_route_bwd_bf16_e384_k8_runner() -> Any:
    """Compile and AOT-cache fused 1-store SMEM BF16 ``d_logits`` SM100 CuTe kernel."""
    key = ("inkling2_route_bwd_bf16_e384_k8_sm100_v1",)
    cached = _ROUTER_RUNNER_CACHE.get(key)
    if cached is not None:
        return cached
    with _ROUTER_COMPILE_LOCK:
        cached = _ROUTER_RUNNER_CACHE.get(key)
        if cached is not None:
            return cached

        from ..common import cute_ptx_math as _ptx_math
        from ..common import cute_ptx_mem as _ptx_mem

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute
            from cutlass import Float32, Int32, Int64, Uint32

            smem_alloc_cls = (
                getattr(getattr(cutlass, "memory", None), "SmemAllocator", None)
                or cutlass.utils.SmemAllocator
            )
            _abs_f32 = _ptx_math.abs_f32
            _add_rn = _ptx_math.add_rn
            _div_full = _ptx_math.div_full
            _ex2_noftz = _ptx_math.ex2_noftz
            _mul_rn = _ptx_math.mul_rn
            _shfl_bfly_f32 = _ptx_math.shfl_bfly_f32
            _sub_rn = _ptx_math.sub_rn
            _syncwarp = _ptx_math.syncwarp
            ld_shared_v4_u32 = _ptx_mem.ld_shared_v4_u32
            st_global_v4_u32 = _ptx_mem.st_global_v4_u32
            st_shared_bf16_from_f32 = _ptx_mem.st_shared_bf16_from_f32
            st_shared_v4_u32 = _ptx_mem.st_shared_v4_u32

            class _Inkling2RouteBwdBf16E384K8Sm100:
                def __init__(self, warps: int = 4) -> None:
                    self.warps = int(warps)
                    self.threads = self.warps * 32
                    self.buf_dtype = Uint32
                    self.buf_elems = self.warps * 192

                @cute.jit
                def __call__(
                    self,
                    mLogits,
                    mIds,
                    mW,
                    mGw,
                    mOutBf16,
                    n_rows,
                    logits_rs,
                    route_scale,
                    grid_x,
                    stream,
                ):
                    @cute.struct
                    class _Shared:
                        buf: cute.struct.Align[
                            cute.struct.MemRange[self.buf_dtype, self.buf_elems], 128
                        ]

                    self.shared_cls = _Shared
                    self.kernel(
                        mLogits, mIds, mW, mGw, mOutBf16, n_rows, logits_rs, route_scale
                    ).launch(grid=(grid_x, 1, 1), block=(self.threads, 1, 1), stream=stream)

                @cute.kernel
                def kernel(
                    self,
                    mLogits,
                    mIds,
                    mW,
                    mGw,
                    mOutBf16,
                    n_rows,
                    logits_rs,
                    route_scale,
                ):
                    bidx, _, _ = cute.arch.block_idx()
                    tidx, _, _ = cute.arch.thread_idx()
                    warp_id = tidx >> Int32(5)
                    lane = tidx & Int32(31)
                    row = Int64(bidx) * Int64(self.warps) + Int64(warp_id)
                    smem = smem_alloc_cls()
                    storage = smem.allocate(self.shared_cls)
                    if row < n_rows:
                        smem_base_u32 = Uint32(storage.buf.data_ptr().toint()) + Uint32(
                            warp_id * Int32(768)
                        )
                        z0 = Uint32(0)
                        st_shared_v4_u32(smem_base_u32 + Uint32(lane * Int32(16)), z0, z0, z0, z0)
                        if lane < Int32(16):
                            st_shared_v4_u32(
                                smem_base_u32 + Uint32(Int32(512) + lane * Int32(16)),
                                z0,
                                z0,
                                z0,
                                z0,
                            )

                        my_id = Int32(0)
                        my_w = Float32(0.0)
                        my_dw = Float32(0.0)
                        my_z = Float32(0.0)
                        if lane < Int32(8):
                            my_id = mIds[row, Int64(lane)]
                            my_w = mW[row, Int64(lane)]
                            my_dw = mGw[row, Int64(lane)]
                            my_z = mLogits[row, Int64(my_id)]

                        prod = _mul_rn(my_w, my_dw)
                        d2 = _add_rn(prod, _shfl_bfly_f32(prod, Int32(2)))
                        d4 = _add_rn(d2, _shfl_bfly_f32(d2, Int32(1)))
                        dot = _add_rn(d4, _shfl_bfly_f32(d4, Int32(4)))

                        p = _div_full(my_w, route_scale)
                        dlp = _mul_rn(p, _sub_rn(_mul_rn(route_scale, my_dw), dot))
                        az = _abs_f32(my_z)
                        eneg = _ex2_noftz(_mul_rn(az, Float32(-_LOG2E)))
                        one = Float32(1.0)
                        denom = _add_rn(one, eneg)
                        sig_neg = (
                            _div_full(eneg, denom)
                            if my_z >= Float32(0.0)
                            else _div_full(one, denom)
                        )
                        my_dz = _mul_rn(dlp, sig_neg)

                        _syncwarp()
                        if lane < Int32(8):
                            st_shared_bf16_from_f32(
                                smem_base_u32 + Uint32(my_id * Int32(2)), my_dz
                            )
                        _syncwarp()

                        out_row = mOutBf16.iterator.toint() + row * Int64(768)
                        a0, a1, a2, a3 = ld_shared_v4_u32(smem_base_u32 + Uint32(lane * Int32(16)))
                        st_global_v4_u32(out_row + Int64(lane * Int32(16)), a0, a1, a2, a3)
                        if lane < Int32(16):
                            b0, b1, b2, b3 = ld_shared_v4_u32(
                                smem_base_u32 + Uint32(Int32(512) + lane * Int32(16))
                            )
                            st_global_v4_u32(
                                out_row + Int64(Int32(512) + lane * Int32(16)), b0, b1, b2, b3
                            )

            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            f_logits = cute.runtime.make_fake_tensor(
                Float32, (cute.sym_int64(), 384), (cute.sym_int64(), 1), assumed_align=16
            )
            f_outi = cute.runtime.make_fake_tensor(
                Int32, (cute.sym_int64(), 8), (8, 1), assumed_align=16
            )
            f_outw = cute.runtime.make_fake_tensor(
                Float32, (cute.sym_int64(), 8), (8, 1), assumed_align=16
            )
            f_out_bf16 = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (cute.sym_int64(), 384), (384, 1), assumed_align=16
            )
            return cute.compile(
                _Inkling2RouteBwdBf16E384K8Sm100(warps=4),
                f_logits,
                f_outi,
                f_outw,
                f_outw,
                f_out_bf16,
                Int64(0),
                Int64(384),
                Float32(8.0),
                Int32(1),
                stream,
                options="--enable-tvm-ffi",
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=(
                Path(__file__).resolve(),
                Path(_ptx_math.__file__).resolve(),
                Path(_ptx_mem.__file__).resolve(),
            ),
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _ROUTER_RUNNER_CACHE[key] = fn
        return fn


def precompile_inkling2_router_sm100(
    device: torch.device | None = None,
    *,
    forward_only: bool = False,
) -> tuple[tuple[Any, ...], ...]:
    """Precompile and AOT-cache all Inkling-2 SM100 FP32-out GEMM and routing kernels."""
    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else device
    keys: list[tuple[Any, ...]] = []
    with torch.cuda.device(dev):
        for spec_key in INKLING2_F32_GEMM_SPEC_KEYS:
            _get_sm100_f32_gemm_runner(spec_key)
            tag = (
                "inkling2_f32_gemm_lean_v2"
                if spec_key in _F32_GEMM_LEAN_SPECS
                else "inkling2_f32_gemm_quack_v2"
            )
            keys.append((tag, spec_key))
        for has_bias in (False, True):
            _get_sm100_route_e384_k8_runner(has_bias=has_bias)
            keys.append(("inkling2_route_e384_k8_sm100_v1", has_bias))
        if not forward_only:
            _get_sm100_route_bwd_bf16_e384_k8_runner()
            keys.append(("inkling2_route_bwd_bf16_e384_k8_sm100_v1",))
    return tuple(keys)


@triton.jit(do_not_specialize=["num_tokens"])
def _inkling2_router_logits_triton_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    num_tokens,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    NUM_EXPERTS: tl.constexpr,
    HIDDEN_DIM: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
) -> None:
    """Single-K-chain BF16->FP32 router GEMM fallback (``0-ULP`` across all ``T``)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)

    m_i64 = num_tokens + tl.zeros((), dtype=tl.int64)
    s_xm = stride_xm + tl.zeros((), dtype=tl.int64)
    s_xk = stride_xk + tl.zeros((), dtype=tl.int64)
    s_wn = stride_wn + tl.zeros((), dtype=tl.int64)
    s_wk = stride_wk + tl.zeros((), dtype=tl.int64)

    om = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    on = pid_n * BN + tl.arange(0, BN).to(tl.int64)
    ok = tl.arange(0, BK).to(tl.int64)
    m_mask = om < m_i64
    n_mask = on < NUM_EXPERTS

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, HIDDEN_DIM, BK):
        k = k0 + ok
        k_mask = k < HIDDEN_DIM
        a = tl.load(
            x_ptr + om[:, None] * s_xm + k[None, :] * s_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        b = tl.load(
            w_ptr + on[None, :] * s_wn + k[:, None] * s_wk,
            mask=n_mask[None, :] & k_mask[:, None],
            other=0.0,
        )
        acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)

    tl.store(
        out_ptr + om[:, None] * NUM_EXPERTS + on[None, :],
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _sum8_1d(x):
    """Exact ``((x0 + x2) + (x1 + x3)) + ((x4 + x6) + (x5 + x7))`` reduction over length 8."""
    low, high = tl.split(tl.permute(tl.reshape(x, (2, 2, 2)), (0, 2, 1)))
    low, high = tl.split(low + high)
    low, high = tl.split(low + high)
    return low + high


@triton.jit(do_not_specialize=["num_tokens"])
def _inkling2_route_from_logits_kernel(
    logits_ptr,
    bias_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    num_tokens,
    logits_row_stride,
    route_scale,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
) -> None:
    """Fused 0-ULP Inkling-2 sigmoid+bias top-K selection and log-space ``_sum8`` renorm."""
    row = tl.program_id(0).to(tl.int64)
    n_rows_i64 = num_tokens + tl.zeros((), dtype=tl.int64)
    if row >= n_rows_i64:
        return

    l_rs = logits_row_stride + tl.zeros((), dtype=tl.int64)
    eid = tl.arange(0, BLOCK_E)
    valid = eid < NUM_EXPERTS

    logits = tl.load(logits_ptr + row * l_rs + eid, mask=valid, other=0.0).to(tl.float32)
    sigmoid_s = tl.div_rn(1.0, 1.0 + libdevice.exp(-logits))
    if HAS_BIAS:
        bias = tl.load(bias_ptr + eid, mask=valid, other=0.0).to(tl.float32)
        sel_score = sigmoid_s + bias
    else:
        sel_score = sigmoid_s

    # Order-preserving uint32 bits of sel_score in high bits, (E - eid) in low 16 bits
    # so larger scores win and ties strictly prefer lower expert indices.
    canon = tl.where(sel_score == 0.0, 0.0, sel_score)
    bits = canon.to(tl.uint32, bitcast=True)
    bits = bits ^ tl.where((bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000)
    keys = (bits.to(tl.uint64) << 16) | (NUM_EXPERTS - eid).to(tl.uint64)
    keys = tl.where(valid, keys, tl.zeros((), dtype=tl.uint64))

    k_offs = tl.arange(0, BLOCK_K)
    sel_ids = tl.zeros((BLOCK_K,), dtype=tl.int32)
    zero_u64 = tl.zeros((), dtype=tl.uint64)

    for k_i in tl.static_range(TOP_K):
        best_key = tl.max(keys, axis=0)
        best_id = (NUM_EXPERTS - (best_key & 0xFFFF)).to(tl.int32)
        keys = tl.where(eid == best_id, zero_u64, keys)
        sel_ids = tl.where(k_offs == k_i, best_id, sel_ids)

    k_mask = k_offs < TOP_K
    sel_logits = (
        tl.load(logits_ptr + row * l_rs + sel_ids.to(tl.int64), mask=k_mask, other=0.0).to(
            tl.float32
        )
        + 0.0
    )
    # Exact log-sigmoid: min(z, 0) - log1p(exp(-|z|)), stable across all finite logits.
    lp = tl.minimum(sel_logits, 0.0) - libdevice.log1p(libdevice.exp(-tl.abs(sel_logits)))
    max_lp = tl.max(tl.where(k_mask, lp, float("-inf")), axis=0)
    shifted = tl.where(k_mask, libdevice.exp(lp - max_lp), 0.0)
    if TOP_K == 8 and BLOCK_K == 8:
        total = _sum8_1d(shifted)
    else:
        total = tl.sum(shifted, axis=0)
    lse = max_lp + libdevice.log(total)
    weights = libdevice.exp(lp - lse) * route_scale

    out_off = row * TOP_K + k_offs
    tl.store(topk_ids_ptr + out_off, sel_ids, mask=k_mask)
    tl.store(topk_weights_ptr + out_off, weights, mask=k_mask)


@triton.jit(do_not_specialize=["num_tokens"])
def _inkling2_route_bwd_scatter_kernel(
    logits_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    grad_weights_ptr,
    d_logits_ptr,
    num_tokens,
    logits_row_stride,
    route_scale,
    NUM_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    """Exact analytical backward from ``grad_topk_weights [T, K]`` into ``d_logits [T, E]``."""
    row = tl.program_id(0).to(tl.int64)
    n_rows_i64 = num_tokens + tl.zeros((), dtype=tl.int64)
    if row >= n_rows_i64:
        return

    l_rs = logits_row_stride + tl.zeros((), dtype=tl.int64)
    k_offs = tl.arange(0, BLOCK_K)
    k_mask = k_offs < TOP_K
    slot_offs = row * TOP_K + k_offs

    ids = tl.load(topk_ids_ptr + slot_offs, mask=k_mask, other=0).to(tl.int64)
    id_in_bounds = (ids >= 0) & (ids < NUM_EXPERTS)
    tl.device_assert(
        id_in_bounds | (ids == -1),
        "inkling2_route_bwd_scatter: topk_ids out of bounds",
        mask=k_mask,
    )
    valid_mask = k_mask & id_in_bounds
    safe_ids = tl.where(valid_mask, ids, 0)
    w = tl.load(topk_weights_ptr + slot_offs, mask=valid_mask, other=0.0).to(tl.float32)
    dw = tl.load(grad_weights_ptr + slot_offs, mask=valid_mask, other=0.0).to(tl.float32)
    z = tl.load(logits_ptr + row * l_rs + safe_ids, mask=valid_mask, other=0.0).to(tl.float32)

    dot = tl.sum(tl.where(valid_mask, w * dw, 0.0), axis=0)
    p = tl.div_rn(w, route_scale)
    dlp = p * (route_scale * dw - dot)
    # d(log_sigmoid(z))/dz = sigmoid(-z) = 1 / (1 + exp(z)), overflow-safe piecewise.
    abs_z = tl.abs(z)
    exp_neg_abs = libdevice.exp(-abs_z)
    sig_neg_z = tl.where(
        z >= 0.0,
        tl.div_rn(exp_neg_abs, 1.0 + exp_neg_abs),
        tl.div_rn(1.0, 1.0 + exp_neg_abs),
    )
    dz = dlp * sig_neg_z
    tl.store(d_logits_ptr + row * NUM_EXPERTS + safe_ids, dz, mask=valid_mask)


def _sum8_reference_tensor(x: torch.Tensor) -> torch.Tensor:
    """Exact ``((x0 + x2) + (x1 + x3)) + ((x4 + x6) + (x5 + x7))`` reduction along dim -1."""
    if x.shape[-1] != 8:
        return x.sum(dim=-1)
    p02 = x[..., 0] + x[..., 2]
    p13 = x[..., 1] + x[..., 3]
    p46 = x[..., 4] + x[..., 6]
    p57 = x[..., 5] + x[..., 7]
    return (p02 + p13) + (p46 + p57)


def inkling2_route_from_logits_reference(
    logits: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    top_k: int = INKLING2_ROUTER_TOP_K,
    route_scale: float = INKLING2_ROUTER_ROUTE_SCALE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference Inkling-2 top-K selection + log-space ``_sum8`` renorm (CPU or GPU).

    Preserves exact lower-expert-ID tie-breaking (identical to the 64-bit packed
    key ordering) and exact ``_sum8`` log-space renormalization. Supports float32
    and float64 (for ``torch.autograd.gradcheck``).
    """
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2D [T, E], got {tuple(logits.shape)}")
    num_tokens, num_experts = int(logits.shape[0]), int(logits.shape[1])
    if top_k <= 0 or top_k > num_experts:
        raise ValueError(f"top_k must satisfy 1 <= top_k <= {num_experts}, got {top_k}")
    if num_experts > 65535:
        raise ValueError(f"num_experts must be <= 65535, got {num_experts}")

    compute_dtype = torch.float64 if logits.dtype is torch.float64 else torch.float32
    z = logits.to(compute_dtype)
    if num_tokens == 0:
        return (
            torch.empty((0, top_k), dtype=compute_dtype, device=logits.device),
            torch.empty((0, top_k), dtype=torch.int32, device=logits.device),
        )

    with torch.no_grad():
        sig = torch.sigmoid(z)
        sel = sig + bias.to(compute_dtype).unsqueeze(0) if bias is not None else sig
        # Exact deterministic tie-break: primary key = sel descending, secondary = eid ascending.
        sel_f32 = sel.to(torch.float32)
        sel_canon = torch.where(sel_f32 == 0.0, torch.zeros_like(sel_f32), sel_f32)
        bits = sel_canon.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        neg = (bits & 0x80000000) != 0
        ord_u32 = torch.where(neg, bits ^ 0xFFFFFFFF, bits ^ 0x80000000)
        eids = torch.arange(num_experts, device=logits.device, dtype=torch.int64).unsqueeze(0)
        # Signed int64-safe key: ord_u32 in [0, 2^32-1] shifted by 16 fits in [0, 2^48-1] << 2^63.
        keys = (ord_u32 << 16) | (num_experts - eids)
        _, top_idx = torch.topk(keys, k=top_k, dim=-1, largest=True, sorted=True)
        topk_ids = top_idx.to(torch.int32)

    sel_logits = torch.gather(z, dim=-1, index=topk_ids.to(torch.int64))
    lp = torch.minimum(sel_logits, torch.zeros_like(sel_logits)) - torch.log1p(
        torch.exp(-sel_logits.abs())
    )
    max_lp = lp.max(dim=-1, keepdim=True).values
    shifted = torch.exp(lp - max_lp)
    total = _sum8_reference_tensor(shifted).unsqueeze(-1)
    lse = max_lp + torch.log(total)
    topk_weights = torch.exp(lp - lse) * float(route_scale)
    return topk_weights, topk_ids


def inkling2_router_reference(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: torch.Tensor | None = None,
    *,
    top_k: int = INKLING2_ROUTER_TOP_K,
    route_scale: float = INKLING2_ROUTER_ROUTE_SCALE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full reference Inkling-2 router returning ``(topk_weights, topk_ids, logits)``."""
    compute_dtype = (
        torch.float64
        if (hidden_states.dtype is torch.float64 or gate_weight.dtype is torch.float64)
        else torch.float32
    )
    logits = torch.matmul(
        hidden_states.to(compute_dtype), gate_weight.to(compute_dtype).transpose(0, 1)
    )
    weights, ids = inkling2_route_from_logits_reference(
        logits, gate_bias, top_k=top_k, route_scale=route_scale
    )
    return weights, ids, logits


def inkling2_bf16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute 0-ULP single-K-chain BF16 linear ``x @ weight.T`` on SM100.

    Unifies HF/VeOmni (including ``sink_proj`` with ``N=48``) and vLLM fused
    ``qkvr`` projections onto the exact same ``deep_gemm.bf16_gemm_nt(..., compiled_dims="nk")``
    backend whenever ``K >= 64`` and ``K % 64 == 0`` by zero-padding ``N`` up to
    the next multiple of ``64`` (e.g. ``48 -> 64``) and slicing ``[:, :N]``.
    """
    return run_sm100_bf16_padded_n_linear(
        x,
        weight,
        out=out,
        n_align=64,
        k_align=64,
        spec="deep_gemm",
        load_deep_gemm_fn=_load_inkling2_deep_gemm,
        compiled_dims="nk",
        caller_name="inkling2_bf16_linear",
    )


def inkling2_router_logits(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
) -> torch.Tensor:
    """Compute 0-ULP batch-invariant FP32 logits ``hidden_states @ gate_weight.T``.

    Uses a single sequential ``UMMA_K=16`` FP32 K-chain (zero Split-K, zero BF16
    output cast) via calibrated 2-CTA SM100 CuTe ``tcgen05`` kernels
    (``_QuackSpec`` persistent CLC and ``_LeanSpec`` TMA-store/Lean schedules
    from ``sm100_core``) whenever ``K >= 64`` and ``K % 64 == 0`` (zero-padding
    ``N`` to a multiple of ``4`` — e.g. unpadded ``V = 200,058 -> 200,060`` —
    and slicing ``[:, :N]`` so HF/VeOmni unpadded LM-head and vLLM padded
    LM-head execute bit-identical SM100 CuTe FP32 arithmetic at ``0-ULP``).
    Falls back to a fixed-tile single-K-chain Triton kernel only off-SM100 or
    for non-64-aligned ``K``.
    """
    if hidden_states.ndim != 2 or gate_weight.ndim != 2:
        raise ValueError(
            f"inkling2_router_logits requires 2D tensors, got "
            f"{tuple(hidden_states.shape)} and {tuple(gate_weight.shape)}"
        )
    m, k = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    n, w_k = int(gate_weight.shape[0]), int(gate_weight.shape[1])
    if k != w_k:
        raise ValueError(f"hidden_states K={k} != gate_weight K={w_k}")
    if hidden_states.device != gate_weight.device:
        raise ValueError("hidden_states and gate_weight must share one device")

    if not hidden_states.is_cuda:
        compute_dtype = (
            torch.float64
            if (hidden_states.dtype is torch.float64 or gate_weight.dtype is torch.float64)
            else torch.float32
        )
        return torch.matmul(
            hidden_states.to(compute_dtype), gate_weight.to(compute_dtype).transpose(0, 1)
        )

    dev = hidden_states.device
    with torch.cuda.device(dev):
        if m == 0 or n == 0:
            return torch.empty((m, n), dtype=torch.float32, device=dev)
        if k == 0:
            return torch.zeros((m, n), dtype=torch.float32, device=dev)

        x_bf16 = (
            hidden_states
            if (hidden_states.dtype is torch.bfloat16 and hidden_states.is_contiguous())
            else hidden_states.to(torch.bfloat16).contiguous()
        )
        w_bf16 = (
            gate_weight
            if (gate_weight.dtype is torch.bfloat16 and gate_weight.is_contiguous())
            else gate_weight.to(torch.bfloat16).contiguous()
        )
        n_pad = _resolve_sm100_lean_n_pad(n, k)
        if is_sm100(dev) and n_pad is not None:
            if (x_bf16.data_ptr() & 15) != 0:
                x_bf16 = x_bf16.clone()
            spec_key = _select_sm100_f32_gemm_spec_key(m, n_pad)
            spec_obj, aot_key_parts = _resolve_f32_gemm_spec_and_key(spec_key)
            extra_src = (Path(__file__).resolve(),)
            if n_pad != n:
                w_pad = torch.zeros((n_pad, k), dtype=torch.bfloat16, device=dev)
                w_pad[:n].copy_(w_bf16)
                out_pad = torch.empty((m, n_pad), dtype=torch.float32, device=dev)
                run_sm100_f32_into(
                    x_bf16,
                    w_pad,
                    out_pad,
                    spec=spec_obj,
                    aot_key_parts=aot_key_parts,
                    extra_source_files=extra_src,
                )
                return out_pad[:, :n].contiguous()
            if (w_bf16.data_ptr() & 15) != 0:
                w_bf16 = w_bf16.clone()
            out = torch.empty((m, n), dtype=torch.float32, device=dev)
            run_sm100_f32_into(
                x_bf16,
                w_bf16,
                out,
                spec=spec_obj,
                aot_key_parts=aot_key_parts,
                extra_source_files=extra_src,
            )
            return out

        out = torch.empty((m, n), dtype=torch.float32, device=dev)
        bm = 64
        bn = min(64, max(16, triton.next_power_of_2(n)))
        bk = 64 if k >= 64 else max(16, triton.next_power_of_2(k))
        _inkling2_router_logits_triton_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
            x_bf16,
            w_bf16,
            out,
            m,
            x_bf16.stride(0),
            x_bf16.stride(1),
            w_bf16.stride(0),
            w_bf16.stride(1),
            NUM_EXPERTS=n,
            HIDDEN_DIM=k,
            BM=bm,
            BN=bn,
            BK=bk,
            num_warps=4,
            num_stages=3,
            enable_fp_fusion=False,
        )
        return out


def inkling2_route_from_logits(
    logits: torch.Tensor,
    gate_bias: torch.Tensor | None = None,
    *,
    top_k: int = INKLING2_ROUTER_TOP_K,
    route_scale: float = INKLING2_ROUTER_ROUTE_SCALE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select top-K experts (lower-ID tie-break) and compute log-space ``_sum8`` weights."""
    if logits.ndim != 2:
        raise ValueError(f"inkling2_route_from_logits requires 2D logits, got {tuple(logits.shape)}")
    num_tokens, num_experts = int(logits.shape[0]), int(logits.shape[1])
    if top_k <= 0 or top_k > num_experts:
        raise ValueError(f"top_k must satisfy 1 <= top_k <= {num_experts}, got {top_k}")
    if num_experts > 65535:
        raise ValueError(f"num_experts must be <= 65535, got {num_experts}")
    if not math.isfinite(float(route_scale)) or float(route_scale) <= 0.0:
        raise ValueError(f"route_scale must be positive finite, got {route_scale!r}")
    if gate_bias is not None:
        if gate_bias.ndim != 1 or int(gate_bias.shape[0]) != num_experts:
            raise ValueError(
                f"gate_bias must be 1D [{num_experts}], got {tuple(gate_bias.shape)}"
            )
        if gate_bias.device != logits.device:
            raise ValueError("gate_bias must be on the same device as logits")

    if not logits.is_cuda:
        return inkling2_route_from_logits_reference(
            logits, gate_bias, top_k=top_k, route_scale=route_scale
        )

    dev = logits.device
    out_w = torch.empty((num_tokens, top_k), dtype=torch.float32, device=dev)
    out_i = torch.empty((num_tokens, top_k), dtype=torch.int32, device=dev)
    if num_tokens == 0:
        return out_w, out_i

    logits_c = (
        logits
        if (logits.dtype is torch.float32 and logits.stride(1) == 1)
        else logits.to(torch.float32).contiguous()
    )
    has_bias = gate_bias is not None
    bias_c = (
        (
            gate_bias
            if (gate_bias.dtype is torch.float32 and gate_bias.is_contiguous())
            else gate_bias.to(torch.float32).contiguous()
        )
        if has_bias
        else logits_c[0]
    )

    if (
        is_sm100(dev)
        and num_experts == INKLING2_ROUTER_NUM_EXPERTS
        and top_k == INKLING2_ROUTER_TOP_K
        and (logits_c.stride(0) & 3) == 0
    ):
        if (logits_c.data_ptr() & 15) != 0:
            logits_c = logits_c.clone()
        if has_bias and (bias_c.data_ptr() & 15) != 0:
            bias_c = bias_c.clone()
        elif not has_bias:
            bias_c = logits_c[0]
        with torch.cuda.device(dev):
            runner = _get_sm100_route_e384_k8_runner(has_bias=has_bias)
            grid_x = (num_tokens + 3) // 4
            runner(
                logits_c,
                bias_c,
                out_w,
                out_i,
                int(num_tokens),
                int(logits_c.stride(0)) * 4,
                float(route_scale),
                int(grid_x),
            )
        return out_w, out_i

    block_e = max(16, triton.next_power_of_2(num_experts))
    block_k = max(1, triton.next_power_of_2(top_k))
    num_warps = 1 if block_e <= 512 else 4

    with torch.cuda.device(dev):
        _inkling2_route_from_logits_kernel[(num_tokens,)](
            logits_c,
            bias_c,
            out_w,
            out_i,
            num_tokens,
            logits_c.stride(0),
            float(route_scale),
            NUM_EXPERTS=num_experts,
            BLOCK_E=block_e,
            TOP_K=top_k,
            BLOCK_K=block_k,
            HAS_BIAS=has_bias,
            num_warps=num_warps,
            enable_fp_fusion=False,
        )
    return out_w, out_i


def _route_backward_dlogits(
    logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    grad_topk_weights: torch.Tensor,
    *,
    route_scale: float,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute exact ``dL/dlogits [T, E]`` from ``dL/dtopk_weights [T, K]``."""
    num_tokens, num_experts = int(logits.shape[0]), int(logits.shape[1])
    top_k = int(topk_ids.shape[1])
    compute_dtype = torch.float64 if logits.dtype is torch.float64 else torch.float32
    target_dtype = compute_dtype if out_dtype is None else out_dtype
    if num_tokens == 0:
        return torch.zeros((0, num_experts), dtype=target_dtype, device=logits.device)

    if (
        logits.is_cuda
        and compute_dtype is torch.float32
        and target_dtype is torch.bfloat16
        and is_sm100(logits.device)
        and num_experts == INKLING2_ROUTER_NUM_EXPERTS
        and top_k == INKLING2_ROUTER_TOP_K
    ):
        logits_c = (
            logits
            if (logits.dtype is torch.float32 and logits.stride(1) == 1)
            else logits.to(torch.float32).contiguous()
        )
        if (logits_c.data_ptr() & 15) != 0 or (logits_c.stride(0) & 3) != 0:
            logits_c = logits_c.contiguous()
            if (logits_c.data_ptr() & 15) != 0:
                logits_c = logits_c.clone()
        ids_c = (
            topk_ids
            if (topk_ids.dtype is torch.int32 and topk_ids.is_contiguous())
            else topk_ids.to(torch.int32).contiguous()
        )
        if (ids_c.data_ptr() & 15) != 0:
            ids_c = ids_c.clone()
        w_c = (
            topk_weights
            if (topk_weights.dtype is torch.float32 and topk_weights.is_contiguous())
            else topk_weights.to(torch.float32).contiguous()
        )
        if (w_c.data_ptr() & 15) != 0:
            w_c = w_c.clone()
        gw_c = (
            grad_topk_weights
            if (grad_topk_weights.dtype is torch.float32 and grad_topk_weights.is_contiguous())
            else grad_topk_weights.to(torch.float32).contiguous()
        )
        if (gw_c.data_ptr() & 15) != 0:
            gw_c = gw_c.clone()
        d_logits_bf16 = torch.empty(
            (num_tokens, num_experts), dtype=torch.bfloat16, device=logits.device
        )
        with torch.cuda.device(logits.device):
            runner = _get_sm100_route_bwd_bf16_e384_k8_runner()
            grid_x = (num_tokens + 3) // 4
            runner(
                logits_c,
                ids_c,
                w_c,
                gw_c,
                d_logits_bf16,
                int(num_tokens),
                int(logits_c.stride(0)),
                float(route_scale),
                int(grid_x),
            )
        return d_logits_bf16

    d_logits = torch.zeros((num_tokens, num_experts), dtype=compute_dtype, device=logits.device)
    if logits.is_cuda and compute_dtype is torch.float32:
        logits_c = (
            logits
            if (logits.dtype is torch.float32 and logits.stride(1) == 1)
            else logits.to(torch.float32).contiguous()
        )
        ids_c = (
            topk_ids
            if (topk_ids.dtype is torch.int32 and topk_ids.is_contiguous())
            else topk_ids.to(torch.int32).contiguous()
        )
        w_c = (
            topk_weights
            if (topk_weights.dtype is torch.float32 and topk_weights.is_contiguous())
            else topk_weights.to(torch.float32).contiguous()
        )
        gw_c = (
            grad_topk_weights
            if (grad_topk_weights.dtype is torch.float32 and grad_topk_weights.is_contiguous())
            else grad_topk_weights.to(torch.float32).contiguous()
        )
        block_k = max(1, triton.next_power_of_2(top_k))
        with torch.cuda.device(logits.device):
            _inkling2_route_bwd_scatter_kernel[(num_tokens,)](
                logits_c,
                ids_c,
                w_c,
                gw_c,
                d_logits,
                num_tokens,
                logits_c.stride(0),
                float(route_scale),
                NUM_EXPERTS=num_experts,
                TOP_K=top_k,
                BLOCK_K=block_k,
                num_warps=1,
                enable_fp_fusion=False,
            )
        return d_logits if target_dtype is compute_dtype else d_logits.to(target_dtype)

    idx = topk_ids.to(torch.int64)
    z_sel = torch.gather(logits.to(compute_dtype), dim=-1, index=idx)
    w = topk_weights.to(compute_dtype)
    dw = grad_topk_weights.to(compute_dtype)
    rs = float(route_scale)
    dot = (w * dw).sum(dim=-1, keepdim=True)
    p = w / rs
    dlp = p * (rs * dw - dot)
    # Exact overflow-safe sigmoid(-z).
    dz = dlp * torch.sigmoid(-z_sel)
    d_logits.scatter_(dim=-1, index=idx, src=dz)
    return d_logits if target_dtype is compute_dtype else d_logits.to(target_dtype)


class _Inkling2MoERouterFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        hidden_states: torch.Tensor,
        gate_weight: torch.Tensor,
        gate_bias: torch.Tensor | None,
        top_k: int,
        route_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = inkling2_router_logits(hidden_states, gate_weight)
        topk_weights, topk_ids = inkling2_route_from_logits(
            logits,
            gate_bias,
            top_k=top_k,
            route_scale=route_scale,
        )
        ctx.route_scale = float(route_scale)
        ctx.x_dtype = hidden_states.dtype
        ctx.w_dtype = gate_weight.dtype
        ctx.save_for_backward(hidden_states, gate_weight, logits, topk_ids, topk_weights)
        ctx.mark_non_differentiable(topk_ids)
        return topk_weights, topk_ids

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_topk_weights: torch.Tensor,
        _grad_topk_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None]:
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if (not need_dx and not need_dw) or grad_topk_weights is None:
            return None, None, None, None, None

        hidden_states, gate_weight, logits, topk_ids, topk_weights = ctx.saved_tensors
        if hidden_states.is_cuda:
            torch.cuda.set_device(hidden_states.device)

        if hidden_states.is_cuda and ctx.x_dtype is torch.bfloat16:
            # BF16 Tensor Core GEMMs (FP32 internal accumulation) avoid ~30x slower
            # FP32 SIMT SGEMMs (cutlass_80_simt_sgemm) on [T, 384] x [384, 4608]
            # while preserving cos >= 0.99999 vs FP32 reference and full FP32 exponent range.
            # On SM100 E=384 K=8, fused SMEM 1-store writes BF16 directly so .to(bf16) is a no-op.
            d_logits = _route_backward_dlogits(
                logits,
                topk_ids,
                topk_weights,
                grad_topk_weights,
                route_scale=ctx.route_scale,
                out_dtype=torch.bfloat16,
            )
            d_logits_b = d_logits.to(torch.bfloat16)
            dx = (
                torch.matmul(d_logits_b, gate_weight.to(torch.bfloat16))
                if need_dx
                else None
            )
            if need_dw:
                x_b = (
                    hidden_states
                    if hidden_states.dtype is torch.bfloat16
                    else hidden_states.to(torch.bfloat16)
                )
                dw_b = torch.matmul(d_logits_b.transpose(0, 1), x_b)
                dw = dw_b if ctx.w_dtype is torch.bfloat16 else dw_b.to(ctx.w_dtype)
            else:
                dw = None
            return dx, dw, None, None, None

        d_logits = _route_backward_dlogits(
            logits,
            topk_ids,
            topk_weights,
            grad_topk_weights,
            route_scale=ctx.route_scale,
        )
        compute_dtype = d_logits.dtype
        dx = (
            torch.matmul(d_logits, gate_weight.to(compute_dtype)).to(ctx.x_dtype)
            if need_dx
            else None
        )
        dw = (
            torch.matmul(d_logits.transpose(0, 1), hidden_states.to(compute_dtype)).to(ctx.w_dtype)
            if need_dw
            else None
        )
        return dx, dw, None, None, None


def inkling2_moe_router(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: torch.Tensor | None = None,
    *,
    top_k: int = INKLING2_ROUTER_TOP_K,
    route_scale: float = INKLING2_ROUTER_ROUTE_SCALE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute 0-ULP Inkling-2 MoE routing with exact autograd backward ``(d_x, d_gate_w)``.

    Returns ``(topk_weights [T, top_k], topk_ids [T, top_k])`` where ``topk_ids``
    is ``int32`` sorted descending by ``(sigmoid(logit) + bias, -expert_id)``
    and ``topk_weights`` is log-space ``_sum8``-renormalized ``* route_scale``.
    """
    if hidden_states.is_cuda:
        with torch.cuda.device(hidden_states.device):
            needs_grad = torch.is_grad_enabled() and (
                hidden_states.requires_grad or gate_weight.requires_grad
            )
            if needs_grad:
                return _Inkling2MoERouterFn.apply(
                    hidden_states,
                    gate_weight,
                    gate_bias,
                    int(top_k),
                    float(route_scale),
                )
            logits = inkling2_router_logits(hidden_states, gate_weight)
            return inkling2_route_from_logits(
                logits,
                gate_bias,
                top_k=int(top_k),
                route_scale=float(route_scale),
            )

    needs_grad = torch.is_grad_enabled() and (
        hidden_states.requires_grad or gate_weight.requires_grad
    )
    if needs_grad:
        return _Inkling2MoERouterFn.apply(
            hidden_states,
            gate_weight,
            gate_bias,
            int(top_k),
            float(route_scale),
        )
    logits = inkling2_router_logits(hidden_states, gate_weight)
    return inkling2_route_from_logits(
        logits,
        gate_bias,
        top_k=int(top_k),
        route_scale=float(route_scale),
    )


__all__ = [
    "INKLING2_F32_GEMM_SPEC_KEYS",
    "INKLING2_ROUTER_HIDDEN_SIZE",
    "INKLING2_ROUTER_NUM_EXPERTS",
    "INKLING2_ROUTER_ROUTE_SCALE",
    "INKLING2_ROUTER_TOP_K",
    "inkling2_bf16_linear",
    "inkling2_moe_router",
    "inkling2_route_from_logits",
    "inkling2_route_from_logits_reference",
    "inkling2_router_logits",
    "inkling2_router_reference",
    "precompile_inkling2_router_sm100",
]
