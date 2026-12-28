# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 0-ULP Block Attention Residuals + Fused Sublayer RMSNorm for Inkling-2-Small.

Implements Inkling-2-Small's Block Attention Residuals (`1 <= N <= 9` sources,
`H = 4608`, `attn_res_normalize_values = True`, `Q in {1, 3}`) fused with the
following sublayer's RMSNorm (`attn_norm`, `q/k/v_input_norm`, `mlp_norm`,
`final_norm`) with **NO intermediate BF16 rounding** between the FP32 AttnRes mix
and sublayer RMSNorm:

- **Fixed 0-ULP Reduction Tree (Invariant across all batch sizes `T`):**
  Unlike upstream vLLM `ops/attn_res.py` (which switches kernels at `T * Q <= 256`
  and breaks `P == D == F` `0-ULP` parity), this module executes ONE single fixed
  **5-slice ordered 1024-wide FP32 reduction tree** (`4 * 1024 + 512 = 4608`,
  generalized to `ceil(D / 1024)` ordered 1024-wide slices with fixed
  `BLOCK_D = 1024`, `num_warps = 4`, `enable_fp_fusion = False`) across ALL batch
  sizes `T` (`1..327680+`) and ALL `Q in {1, 3}`:
  1. `q_s = mul_rn(query.f32, float32(D ** -0.5))` (or pre-scaled if `query_prescaled=True`)
  2. `sum_sq_n = ordered_1024_sum(x_n * x_n)`, `dot_n = ordered_1024_sum(q_s * x_n)`
  3. `rstd_n = rsqrt.approx.f32(fma_rn(sum_sq_n, float32(1.0 / D), eps))`
  4. `logit_n = mul_rn(dot_n, rstd_n)`
  5. Softmax over `n = 0..N-1` using `libdevice.exp`, ascending ordered `sum_exp`,
     `inv_sum = div_rn(1.0, sum_exp)`, `coeff_n = mul_rn(mul_rn(e_n, rstd_n), inv_sum)`
  6. Ascending `n = 0..N-1` FP32 FMA mix `mix[d] = fma_rn(coeff_n, x_n[d], mix[d])`
  7. Register-resident fused sublayer RMSNorm (`N_SLICES <= 5`, reading the `N`
     sources only TWICE instead of three times):
     `mix_sq = ordered_1024_sum(mix * mix)`,
     `out_rstd = rsqrt.approx.f32(add_rn(div_rn(mix_sq, D), norm_eps))`,
     `out[d] = bf16(mul_rn(mul_rn(mix[d], out_rstd), float32(norm_w[d])))`.

- **Zero `torch.cat` Copy Bloat:**
  Accepts an unpacked tuple/sequence of `1 <= N <= 9` source tensors
  `(b_0, ..., b_{k-1}, partial)` plus optional `last_addend` (for unrounded FP32
  `partial + attn_out` on non-boundary MLP inputs), AND provides a zero-copy
  stacked wrapper `inkling2_attn_res_stacked(stack, last, addend, ...)` for vLLM
  rollout that routes into the exact same single kernel binary.

- **Complete Analytical Autograd Backward:**
  Computes exact `(d_sources, d_last_addend, d_query, d_norm_w)` with zero
  atomics, deterministic two-stage reduction for `d_query` and `d_norm_w`, and
  `int64` row addressing throughout.

Acyclic boundary: imports strictly from `invariant_kernel.kernels.common` (zero
non-I/O env knobs per Decision 0011).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import struct
import threading
from typing import Any

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..common.arch import is_sm100, sm_count
from ..common.cute_aot_cache import load_or_compile_cute_aot
from ..common.triton_ptx_math import tl_rsqrt_approx

INKLING2_ATTN_RES_HIDDEN_SIZE: int = 4608
INKLING2_ATTN_RES_MAX_SOURCES: int = 9
INKLING2_ATTN_RES_SLICE_WIDTH: int = 1024
INKLING2_ATTN_RES_NUM_SLICES: int = 5
INKLING2_ATTN_RES_BWD_BLOCK_D: int = 256
INKLING2_ATTN_RES_EPS: float = 1e-6
INKLING2_ATTN_RES_NORM_EPS: float = 1e-6


# ============================================================================
# Shared Triton Helpers (Unpacked Source Loads)
# ============================================================================


@triton.jit
def _load_src_slice(
    S0,
    S1,
    S2,
    S3,
    S4,
    S5,
    S6,
    S7,
    S8,
    Addend,
    row_off,
    offs,
    D: tl.constexpr,
    n: tl.constexpr,
    N_SOURCES: tl.constexpr,
    HAS_ADDEND: tl.constexpr,
    FULL_SLICE: tl.constexpr,
):
    if n == 0:
        base = S0 + row_off
    elif n == 1:
        base = S1 + row_off
    elif n == 2:
        base = S2 + row_off
    elif n == 3:
        base = S3 + row_off
    elif n == 4:
        base = S4 + row_off
    elif n == 5:
        base = S5 + row_off
    elif n == 6:
        base = S6 + row_off
    elif n == 7:
        base = S7 + row_off
    else:
        base = S8 + row_off

    if FULL_SLICE:
        x = tl.load(base + offs).to(tl.float32)
    else:
        x = tl.load(base + offs, mask=offs < D, other=0.0).to(tl.float32)

    if HAS_ADDEND and n == N_SOURCES - 1:
        add_base = Addend + row_off
        if FULL_SLICE:
            x = x + tl.load(add_base + offs).to(tl.float32)
        else:
            x = x + tl.load(add_base + offs, mask=offs < D, other=0.0).to(tl.float32)
    return x


@triton.jit
def _store_dx_slice(
    DX0,
    DX1,
    DX2,
    DX3,
    DX4,
    DX5,
    DX6,
    DX7,
    DX8,
    row_off,
    offs,
    D: tl.constexpr,
    val,
    n: tl.constexpr,
    NEED_DX_MASK: tl.constexpr,
    FULL_SLICE: tl.constexpr,
):
    if (NEED_DX_MASK >> n) & 1:
        if n == 0:
            base = DX0 + row_off
            out_val = val.to(DX0.dtype.element_ty)
        elif n == 1:
            base = DX1 + row_off
            out_val = val.to(DX1.dtype.element_ty)
        elif n == 2:
            base = DX2 + row_off
            out_val = val.to(DX2.dtype.element_ty)
        elif n == 3:
            base = DX3 + row_off
            out_val = val.to(DX3.dtype.element_ty)
        elif n == 4:
            base = DX4 + row_off
            out_val = val.to(DX4.dtype.element_ty)
        elif n == 5:
            base = DX5 + row_off
            out_val = val.to(DX5.dtype.element_ty)
        elif n == 6:
            base = DX6 + row_off
            out_val = val.to(DX6.dtype.element_ty)
        elif n == 7:
            base = DX7 + row_off
            out_val = val.to(DX7.dtype.element_ty)
        else:
            base = DX8 + row_off
            out_val = val.to(DX8.dtype.element_ty)

        if FULL_SLICE:
            tl.store(base + offs, out_val)
        else:
            tl.store(base + offs, out_val, mask=offs < D)


@triton.jit
def _mix_slice_scalars(
    S0,
    S1,
    S2,
    S3,
    S4,
    S5,
    S6,
    S7,
    S8,
    Addend,
    row_off,
    offs,
    c0,
    c1,
    c2,
    c3,
    c4,
    c5,
    c6,
    c7,
    c8,
    D: tl.constexpr,
    N_SOURCES: tl.constexpr,
    HAS_ADDEND: tl.constexpr,
    BLOCK_D: tl.constexpr,
    FULL_SLICE: tl.constexpr,
):
    """Exact ascending `n = 0..N_SOURCES-1` FP32 FMA mix using rank-0 scalar coeffs (zero barriers)."""
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    x = _load_src_slice(
        S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
        row_off, offs, D, 0, N_SOURCES, HAS_ADDEND, FULL_SLICE,
    )
    acc = tl.fma(c0, x, acc)
    if N_SOURCES > 1:
        x = _load_src_slice(
            S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
            row_off, offs, D, 1, N_SOURCES, HAS_ADDEND, FULL_SLICE,
        )
        acc = tl.fma(c1, x, acc)
    if N_SOURCES > 2:
        x = _load_src_slice(
            S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
            row_off, offs, D, 2, N_SOURCES, HAS_ADDEND, FULL_SLICE,
        )
        acc = tl.fma(c2, x, acc)
    if N_SOURCES > 3:
        x = _load_src_slice(
            S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
            row_off, offs, D, 3, N_SOURCES, HAS_ADDEND, FULL_SLICE,
        )
        acc = tl.fma(c3, x, acc)
    if N_SOURCES > 4:
        x = _load_src_slice(
            S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
            row_off, offs, D, 4, N_SOURCES, HAS_ADDEND, FULL_SLICE,
        )
        acc = tl.fma(c4, x, acc)
    if N_SOURCES > 5:
        x = _load_src_slice(
            S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
            row_off, offs, D, 5, N_SOURCES, HAS_ADDEND, FULL_SLICE,
        )
        acc = tl.fma(c5, x, acc)
    if N_SOURCES > 6:
        x = _load_src_slice(
            S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
            row_off, offs, D, 6, N_SOURCES, HAS_ADDEND, FULL_SLICE,
        )
        acc = tl.fma(c6, x, acc)
    if N_SOURCES > 7:
        x = _load_src_slice(
            S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
            row_off, offs, D, 7, N_SOURCES, HAS_ADDEND, FULL_SLICE,
        )
        acc = tl.fma(c7, x, acc)
    if N_SOURCES > 8:
        x = _load_src_slice(
            S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
            row_off, offs, D, 8, N_SOURCES, HAS_ADDEND, FULL_SLICE,
        )
        acc = tl.fma(c8, x, acc)
    return acc


@triton.jit
def _load_vec(ptr, offs, D: tl.constexpr, FULL_SLICE: tl.constexpr):
    if FULL_SLICE:
        return tl.load(ptr + offs).to(tl.float32)
    return tl.load(ptr + offs, mask=offs < D, other=0.0).to(tl.float32)


@triton.jit
def _store_vec(ptr, offs, val, D: tl.constexpr, FULL_SLICE: tl.constexpr):
    if FULL_SLICE:
        tl.store(ptr + offs, val)
    else:
        tl.store(ptr + offs, val, mask=offs < D)


@triton.jit
def _softmax_9_scalars(
    dt0, dt1, dt2, dt3, dt4, dt5, dt6, dt7, dt8,
    r0, r1, r2, r3, r4, r5, r6, r7, r8,
    N_SOURCES: tl.constexpr,
    NORMALIZE: tl.constexpr,
):
    """Exact ascending scalar softmax over `n = 0..N_SOURCES-1` (0-ULP identical, zero bar.sync)."""
    zero = tl.full([], 0.0, dtype=tl.float32)
    l0 = dt0 * r0
    l1 = (dt1 * r1) if N_SOURCES > 1 else zero
    l2 = (dt2 * r2) if N_SOURCES > 2 else zero
    l3 = (dt3 * r3) if N_SOURCES > 3 else zero
    l4 = (dt4 * r4) if N_SOURCES > 4 else zero
    l5 = (dt5 * r5) if N_SOURCES > 5 else zero
    l6 = (dt6 * r6) if N_SOURCES > 6 else zero
    l7 = (dt7 * r7) if N_SOURCES > 7 else zero
    l8 = (dt8 * r8) if N_SOURCES > 8 else zero

    max_l = l0
    if N_SOURCES > 1:
        max_l = tl.maximum(max_l, l1)
    if N_SOURCES > 2:
        max_l = tl.maximum(max_l, l2)
    if N_SOURCES > 3:
        max_l = tl.maximum(max_l, l3)
    if N_SOURCES > 4:
        max_l = tl.maximum(max_l, l4)
    if N_SOURCES > 5:
        max_l = tl.maximum(max_l, l5)
    if N_SOURCES > 6:
        max_l = tl.maximum(max_l, l6)
    if N_SOURCES > 7:
        max_l = tl.maximum(max_l, l7)
    if N_SOURCES > 8:
        max_l = tl.maximum(max_l, l8)

    e0 = libdevice.exp(l0 - max_l)
    sum_exp = e0
    e1 = libdevice.exp(l1 - max_l) if N_SOURCES > 1 else zero
    if N_SOURCES > 1:
        sum_exp = sum_exp + e1
    e2 = libdevice.exp(l2 - max_l) if N_SOURCES > 2 else zero
    if N_SOURCES > 2:
        sum_exp = sum_exp + e2
    e3 = libdevice.exp(l3 - max_l) if N_SOURCES > 3 else zero
    if N_SOURCES > 3:
        sum_exp = sum_exp + e3
    e4 = libdevice.exp(l4 - max_l) if N_SOURCES > 4 else zero
    if N_SOURCES > 4:
        sum_exp = sum_exp + e4
    e5 = libdevice.exp(l5 - max_l) if N_SOURCES > 5 else zero
    if N_SOURCES > 5:
        sum_exp = sum_exp + e5
    e6 = libdevice.exp(l6 - max_l) if N_SOURCES > 6 else zero
    if N_SOURCES > 6:
        sum_exp = sum_exp + e6
    e7 = libdevice.exp(l7 - max_l) if N_SOURCES > 7 else zero
    if N_SOURCES > 7:
        sum_exp = sum_exp + e7
    e8 = libdevice.exp(l8 - max_l) if N_SOURCES > 8 else zero
    if N_SOURCES > 8:
        sum_exp = sum_exp + e8

    inv_sum = tl.div_rn(1.0, sum_exp)
    p0 = e0 * inv_sum
    p1 = (e1 * inv_sum) if N_SOURCES > 1 else zero
    p2 = (e2 * inv_sum) if N_SOURCES > 2 else zero
    p3 = (e3 * inv_sum) if N_SOURCES > 3 else zero
    p4 = (e4 * inv_sum) if N_SOURCES > 4 else zero
    p5 = (e5 * inv_sum) if N_SOURCES > 5 else zero
    p6 = (e6 * inv_sum) if N_SOURCES > 6 else zero
    p7 = (e7 * inv_sum) if N_SOURCES > 7 else zero
    p8 = (e8 * inv_sum) if N_SOURCES > 8 else zero

    if NORMALIZE:
        c0 = (e0 * r0) * inv_sum
        c1 = ((e1 * r1) * inv_sum) if N_SOURCES > 1 else zero
        c2 = ((e2 * r2) * inv_sum) if N_SOURCES > 2 else zero
        c3 = ((e3 * r3) * inv_sum) if N_SOURCES > 3 else zero
        c4 = ((e4 * r4) * inv_sum) if N_SOURCES > 4 else zero
        c5 = ((e5 * r5) * inv_sum) if N_SOURCES > 5 else zero
        c6 = ((e6 * r6) * inv_sum) if N_SOURCES > 6 else zero
        c7 = ((e7 * r7) * inv_sum) if N_SOURCES > 7 else zero
        c8 = ((e8 * r8) * inv_sum) if N_SOURCES > 8 else zero
    else:
        c0, c1, c2, c3, c4, c5, c6, c7, c8 = p0, p1, p2, p3, p4, p5, p6, p7, p8

    return (
        l0, l1, l2, l3, l4, l5, l6, l7, l8,
        p0, p1, p2, p3, p4, p5, p6, p7, p8,
        c0, c1, c2, c3, c4, c5, c6, c7, c8,
    )


# ============================================================================
# Unified SM100 0-ULP Forward Kernel (Single Fixed 5-Slice 1024-Wide Tree)
# ============================================================================


@triton.jit(do_not_specialize=("T",))
def _inkling2_attn_res_fwd_kernel(
    S0,
    S1,
    S2,
    S3,
    S4,
    S5,
    S6,
    S7,
    S8,
    Addend,
    Queries,
    NormW,
    Out,
    T,
    eps,
    norm_eps,
    q_scale,
    D: tl.constexpr,
    N_SOURCES: tl.constexpr,
    N_SLICES: tl.constexpr,
    HAS_ADDEND: tl.constexpr,
    NORMALIZE: tl.constexpr,
    APPLY_NORM: tl.constexpr,
    QUERY_PRESCALED: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Single fixed 1024-wide slice-ordered AttnRes + fused sublayer RMSNorm kernel.

    Grid: `(T, Q)` (`num_tokens` on `gridDim.x` so `T >= 65536` / 320K+ never overflows
    `gridDim.y`). Always launched with `BLOCK_D = 1024`, `num_warps = 4`,
    `enable_fp_fusion = False` across ALL `T` so `P == D == F` is bit-exact 0-ULP.

    Schedule optimizations (bit-for-bit identical 0-ULP arithmetic):
    - Slice-outer Pass 1 (`q_s` loaded once per slice -> 8 regs instead of 40, zero local spills);
    - Rank-0 scalar `r0..r8` / `l0..l8` / `c0..c8` (eliminates 54 cross-warp `bar.sync`s);
    - 64-bit row base pointers + `int32` contiguous slice offsets with `D % 8 == 0` alignment
      hints -> 128-bit vectorized `ld.global.v4.b32` / `st.global.v4.b32`.
    """
    t_idx = tl.program_id(0).to(tl.int64)
    q_idx = tl.program_id(1).to(tl.int64)
    T64 = tl.zeros([], dtype=tl.int64) + T
    D64 = tl.full([], D, tl.int64)

    D_ALIGN8: tl.constexpr = (D % 8) == 0
    row_off = t_idx * D64
    q_off = q_idx * D64
    out_row_off = (q_idx * T64 + t_idx) * D64
    if D_ALIGN8:
        row_off = tl.multiple_of(row_off, 8)
        q_off = tl.multiple_of(q_off, 8)
        out_row_off = tl.multiple_of(out_row_off, 8)

    q_base = Queries + q_off
    nw_base = NormW + q_off
    out_base = Out + out_row_off

    d_idx = tl.arange(0, BLOCK_D)
    inv_d = tl.full([], 1.0 / D, tl.float32)
    d_f32 = tl.full([], float(D), tl.float32)
    eps_f32 = tl.full([], eps, tl.float32)
    norm_eps_f32 = tl.full([], norm_eps, tl.float32)
    q_scale_f32 = tl.full([], q_scale, tl.float32)
    zero = tl.full([], 0.0, dtype=tl.float32)

    # Pass 1 (slice-outer): exact ascending s = 0..N_SLICES-1 1024-wide reduction per source.
    ss0 = zero
    ss1 = zero
    ss2 = zero
    ss3 = zero
    ss4 = zero
    ss5 = zero
    ss6 = zero
    ss7 = zero
    ss8 = zero
    dt0 = zero
    dt1 = zero
    dt2 = zero
    dt3 = zero
    dt4 = zero
    dt5 = zero
    dt6 = zero
    dt7 = zero
    dt8 = zero

    # Pass 1 (runtime slice loop prevents LLVM GVN from CSE-ing Pass 1 loads into Pass 2
    # and spilling 9*5*8 = 360 floats to local memory, while keeping exact ascending s=0..4 order!).
    for s in tl.range(N_SLICES):
        offs = s * BLOCK_D + d_idx
        q_s = tl.load(q_base + offs, mask=offs < D, other=0.0).to(tl.float32)
        if not QUERY_PRESCALED:
            q_s = q_s * q_scale_f32

        x = _load_src_slice(
            S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
            row_off, offs, D, 0, N_SOURCES, HAS_ADDEND, False,
        )
        sq = tl.sum(x * x, axis=0)
        dt = tl.sum(q_s * x, axis=0)
        ss0 = sq if s == 0 else (ss0 + sq)
        dt0 = dt if s == 0 else (dt0 + dt)

        if N_SOURCES > 1:
            x = _load_src_slice(
                S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
                row_off, offs, D, 1, N_SOURCES, HAS_ADDEND, False,
            )
            sq = tl.sum(x * x, axis=0)
            dt = tl.sum(q_s * x, axis=0)
            ss1 = sq if s == 0 else (ss1 + sq)
            dt1 = dt if s == 0 else (dt1 + dt)
        if N_SOURCES > 2:
            x = _load_src_slice(
                S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
                row_off, offs, D, 2, N_SOURCES, HAS_ADDEND, False,
            )
            sq = tl.sum(x * x, axis=0)
            dt = tl.sum(q_s * x, axis=0)
            ss2 = sq if s == 0 else (ss2 + sq)
            dt2 = dt if s == 0 else (dt2 + dt)
        if N_SOURCES > 3:
            x = _load_src_slice(
                S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
                row_off, offs, D, 3, N_SOURCES, HAS_ADDEND, False,
            )
            sq = tl.sum(x * x, axis=0)
            dt = tl.sum(q_s * x, axis=0)
            ss3 = sq if s == 0 else (ss3 + sq)
            dt3 = dt if s == 0 else (dt3 + dt)
        if N_SOURCES > 4:
            x = _load_src_slice(
                S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
                row_off, offs, D, 4, N_SOURCES, HAS_ADDEND, False,
            )
            sq = tl.sum(x * x, axis=0)
            dt = tl.sum(q_s * x, axis=0)
            ss4 = sq if s == 0 else (ss4 + sq)
            dt4 = dt if s == 0 else (dt4 + dt)
        if N_SOURCES > 5:
            x = _load_src_slice(
                S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
                row_off, offs, D, 5, N_SOURCES, HAS_ADDEND, False,
            )
            sq = tl.sum(x * x, axis=0)
            dt = tl.sum(q_s * x, axis=0)
            ss5 = sq if s == 0 else (ss5 + sq)
            dt5 = dt if s == 0 else (dt5 + dt)
        if N_SOURCES > 6:
            x = _load_src_slice(
                S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
                row_off, offs, D, 6, N_SOURCES, HAS_ADDEND, False,
            )
            sq = tl.sum(x * x, axis=0)
            dt = tl.sum(q_s * x, axis=0)
            ss6 = sq if s == 0 else (ss6 + sq)
            dt6 = dt if s == 0 else (dt6 + dt)
        if N_SOURCES > 7:
            x = _load_src_slice(
                S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
                row_off, offs, D, 7, N_SOURCES, HAS_ADDEND, False,
            )
            sq = tl.sum(x * x, axis=0)
            dt = tl.sum(q_s * x, axis=0)
            ss7 = sq if s == 0 else (ss7 + sq)
            dt7 = dt if s == 0 else (dt7 + dt)
        if N_SOURCES > 8:
            x = _load_src_slice(
                S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
                row_off, offs, D, 8, N_SOURCES, HAS_ADDEND, False,
            )
            sq = tl.sum(x * x, axis=0)
            dt = tl.sum(q_s * x, axis=0)
            ss8 = sq if s == 0 else (ss8 + sq)
            dt8 = dt if s == 0 else (dt8 + dt)

    r0 = tl_rsqrt_approx(tl.fma(ss0, inv_d, eps_f32))
    r1 = tl_rsqrt_approx(tl.fma(ss1, inv_d, eps_f32)) if N_SOURCES > 1 else zero
    r2 = tl_rsqrt_approx(tl.fma(ss2, inv_d, eps_f32)) if N_SOURCES > 2 else zero
    r3 = tl_rsqrt_approx(tl.fma(ss3, inv_d, eps_f32)) if N_SOURCES > 3 else zero
    r4 = tl_rsqrt_approx(tl.fma(ss4, inv_d, eps_f32)) if N_SOURCES > 4 else zero
    r5 = tl_rsqrt_approx(tl.fma(ss5, inv_d, eps_f32)) if N_SOURCES > 5 else zero
    r6 = tl_rsqrt_approx(tl.fma(ss6, inv_d, eps_f32)) if N_SOURCES > 6 else zero
    r7 = tl_rsqrt_approx(tl.fma(ss7, inv_d, eps_f32)) if N_SOURCES > 7 else zero
    r8 = tl_rsqrt_approx(tl.fma(ss8, inv_d, eps_f32)) if N_SOURCES > 8 else zero

    (
        _, _, _, _, _, _, _, _, _,
        _, _, _, _, _, _, _, _, _,
        c0, c1, c2, c3, c4, c5, c6, c7, c8,
    ) = _softmax_9_scalars(
        dt0, dt1, dt2, dt3, dt4, dt5, dt6, dt7, dt8,
        r0, r1, r2, r3, r4, r5, r6, r7, r8,
        N_SOURCES, NORMALIZE,
    )

    # Pass 2: ascending n = 0..N_SOURCES-1 FMA mix + optional fused sublayer RMSNorm.
    if not APPLY_NORM:
        for s in tl.static_range(N_SLICES):
            offs = s * BLOCK_D + d_idx
            FULL_SLICE = (s * BLOCK_D + BLOCK_D) <= D
            mix_s = _mix_slice_scalars(
                S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
                row_off, offs, c0, c1, c2, c3, c4, c5, c6, c7, c8,
                D, N_SOURCES, HAS_ADDEND, BLOCK_D, FULL_SLICE,
            )
            _store_vec(out_base, offs, mix_s.to(Out.dtype.element_ty), D, FULL_SLICE)
    elif N_SLICES <= 5:
        offs0 = 0 * BLOCK_D + d_idx
        FULL0: tl.constexpr = (0 * BLOCK_D + BLOCK_D) <= D
        mix0 = _mix_slice_scalars(
            S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
            row_off, offs0, c0, c1, c2, c3, c4, c5, c6, c7, c8,
            D, N_SOURCES, HAS_ADDEND, BLOCK_D, FULL0,
        )
        mix_sq = tl.sum(mix0 * mix0, axis=0)
        if N_SLICES >= 2:
            offs1 = 1 * BLOCK_D + d_idx
            FULL1: tl.constexpr = (1 * BLOCK_D + BLOCK_D) <= D
            mix1 = _mix_slice_scalars(
                S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
                row_off, offs1, c0, c1, c2, c3, c4, c5, c6, c7, c8,
                D, N_SOURCES, HAS_ADDEND, BLOCK_D, FULL1,
            )
            mix_sq = mix_sq + tl.sum(mix1 * mix1, axis=0)
        if N_SLICES >= 3:
            offs2 = 2 * BLOCK_D + d_idx
            FULL2: tl.constexpr = (2 * BLOCK_D + BLOCK_D) <= D
            mix2 = _mix_slice_scalars(
                S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
                row_off, offs2, c0, c1, c2, c3, c4, c5, c6, c7, c8,
                D, N_SOURCES, HAS_ADDEND, BLOCK_D, FULL2,
            )
            mix_sq = mix_sq + tl.sum(mix2 * mix2, axis=0)
        if N_SLICES >= 4:
            offs3 = 3 * BLOCK_D + d_idx
            FULL3: tl.constexpr = (3 * BLOCK_D + BLOCK_D) <= D
            mix3 = _mix_slice_scalars(
                S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
                row_off, offs3, c0, c1, c2, c3, c4, c5, c6, c7, c8,
                D, N_SOURCES, HAS_ADDEND, BLOCK_D, FULL3,
            )
            mix_sq = mix_sq + tl.sum(mix3 * mix3, axis=0)
        if N_SLICES >= 5:
            offs4 = 4 * BLOCK_D + d_idx
            FULL4: tl.constexpr = (4 * BLOCK_D + BLOCK_D) <= D
            mix4 = _mix_slice_scalars(
                S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
                row_off, offs4, c0, c1, c2, c3, c4, c5, c6, c7, c8,
                D, N_SOURCES, HAS_ADDEND, BLOCK_D, FULL4,
            )
            mix_sq = mix_sq + tl.sum(mix4 * mix4, axis=0)

        out_rstd = tl_rsqrt_approx(tl.div_rn(mix_sq, d_f32) + norm_eps_f32)
        w0 = _load_vec(nw_base, offs0, D, FULL0)
        _store_vec(out_base, offs0, ((mix0 * out_rstd) * w0).to(Out.dtype.element_ty), D, FULL0)
        if N_SLICES >= 2:
            w1 = _load_vec(nw_base, offs1, D, FULL1)
            _store_vec(out_base, offs1, ((mix1 * out_rstd) * w1).to(Out.dtype.element_ty), D, FULL1)
        if N_SLICES >= 3:
            w2 = _load_vec(nw_base, offs2, D, FULL2)
            _store_vec(out_base, offs2, ((mix2 * out_rstd) * w2).to(Out.dtype.element_ty), D, FULL2)
        if N_SLICES >= 4:
            w3 = _load_vec(nw_base, offs3, D, FULL3)
            _store_vec(out_base, offs3, ((mix3 * out_rstd) * w3).to(Out.dtype.element_ty), D, FULL3)
        if N_SLICES >= 5:
            w4 = _load_vec(nw_base, offs4, D, FULL4)
            _store_vec(out_base, offs4, ((mix4 * out_rstd) * w4).to(Out.dtype.element_ty), D, FULL4)
    else:
        mix_sq = zero
        for s in tl.static_range(N_SLICES):
            offs = s * BLOCK_D + d_idx
            FULL_SLICE = (s * BLOCK_D + BLOCK_D) <= D
            mix_s = _mix_slice_scalars(
                S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
                row_off, offs, c0, c1, c2, c3, c4, c5, c6, c7, c8,
                D, N_SOURCES, HAS_ADDEND, BLOCK_D, FULL_SLICE,
            )
            mix_sq = mix_sq + tl.sum(mix_s * mix_s, axis=0)
        out_rstd = tl_rsqrt_approx(tl.div_rn(mix_sq, d_f32) + norm_eps_f32)
        for s in tl.static_range(N_SLICES):
            offs = s * BLOCK_D + d_idx
            FULL_SLICE = (s * BLOCK_D + BLOCK_D) <= D
            mix_s = _mix_slice_scalars(
                S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
                row_off, offs, c0, c1, c2, c3, c4, c5, c6, c7, c8,
                D, N_SOURCES, HAS_ADDEND, BLOCK_D, FULL_SLICE,
            )
            w_s = _load_vec(nw_base, offs, D, FULL_SLICE)
            _store_vec(out_base, offs, ((mix_s * out_rstd) * w_s).to(Out.dtype.element_ty), D, FULL_SLICE)


# ============================================================================
# Analytical Autograd Backward Kernels (Zero Atomics, Deterministic Stage 2)
# ============================================================================


@triton.jit
def _finish_from_gpr_9(
    l0, l1, l2, l3, l4, l5, l6, l7, l8,
    p0, p1, p2, p3, p4, p5, p6, p7, p8,
    r0, r1, r2, r3, r4, r5, r6, r7, r8,
    gpr0, gpr1, gpr2, gpr3, gpr4, gpr5, gpr6, gpr7, gpr8,
    inv_d,
    N_SOURCES: tl.constexpr,
    NORMALIZE: tl.constexpr,
):
    """Pure-scalar derivation of `(alpha_0..8, beta_0..8)` from `gpr_n = dot(g_y, x_n)`."""
    zero = tl.full([], 0.0, dtype=tl.float32)

    gp0 = (gpr0 * r0) if NORMALIZE else gpr0
    gp1 = ((gpr1 * r1) if NORMALIZE else gpr1) if N_SOURCES > 1 else zero
    gp2 = ((gpr2 * r2) if NORMALIZE else gpr2) if N_SOURCES > 2 else zero
    gp3 = ((gpr3 * r3) if NORMALIZE else gpr3) if N_SOURCES > 3 else zero
    gp4 = ((gpr4 * r4) if NORMALIZE else gpr4) if N_SOURCES > 4 else zero
    gp5 = ((gpr5 * r5) if NORMALIZE else gpr5) if N_SOURCES > 5 else zero
    gp6 = ((gpr6 * r6) if NORMALIZE else gpr6) if N_SOURCES > 6 else zero
    gp7 = ((gpr7 * r7) if NORMALIZE else gpr7) if N_SOURCES > 7 else zero
    gp8 = ((gpr8 * r8) if NORMALIZE else gpr8) if N_SOURCES > 8 else zero

    gp_bar = p0 * gp0
    if N_SOURCES > 1:
        gp_bar = gp_bar + p1 * gp1
    if N_SOURCES > 2:
        gp_bar = gp_bar + p2 * gp2
    if N_SOURCES > 3:
        gp_bar = gp_bar + p3 * gp3
    if N_SOURCES > 4:
        gp_bar = gp_bar + p4 * gp4
    if N_SOURCES > 5:
        gp_bar = gp_bar + p5 * gp5
    if N_SOURCES > 6:
        gp_bar = gp_bar + p6 * gp6
    if N_SOURCES > 7:
        gp_bar = gp_bar + p7 * gp7
    if N_SOURCES > 8:
        gp_bar = gp_bar + p8 * gp8

    gl0 = p0 * (gp0 - gp_bar)
    gl1 = (p1 * (gp1 - gp_bar)) if N_SOURCES > 1 else zero
    gl2 = (p2 * (gp2 - gp_bar)) if N_SOURCES > 2 else zero
    gl3 = (p3 * (gp3 - gp_bar)) if N_SOURCES > 3 else zero
    gl4 = (p4 * (gp4 - gp_bar)) if N_SOURCES > 4 else zero
    gl5 = (p5 * (gp5 - gp_bar)) if N_SOURCES > 5 else zero
    gl6 = (p6 * (gp6 - gp_bar)) if N_SOURCES > 6 else zero
    gl7 = (p7 * (gp7 - gp_bar)) if N_SOURCES > 7 else zero
    gl8 = (p8 * (gp8 - gp_bar)) if N_SOURCES > 8 else zero

    a0 = gl0 * r0
    a1 = (gl1 * r1) if N_SOURCES > 1 else zero
    a2 = (gl2 * r2) if N_SOURCES > 2 else zero
    a3 = (gl3 * r3) if N_SOURCES > 3 else zero
    a4 = (gl4 * r4) if N_SOURCES > 4 else zero
    a5 = (gl5 * r5) if N_SOURCES > 5 else zero
    a6 = (gl6 * r6) if N_SOURCES > 6 else zero
    a7 = (gl7 * r7) if N_SOURCES > 7 else zero
    a8 = (gl8 * r8) if N_SOURCES > 8 else zero

    b0 = (r0 * r0 * inv_d) * ((gl0 * l0 + p0 * gp0) if NORMALIZE else (gl0 * l0))
    b1 = ((r1 * r1 * inv_d) * ((gl1 * l1 + p1 * gp1) if NORMALIZE else (gl1 * l1))) if N_SOURCES > 1 else zero
    b2 = ((r2 * r2 * inv_d) * ((gl2 * l2 + p2 * gp2) if NORMALIZE else (gl2 * l2))) if N_SOURCES > 2 else zero
    b3 = ((r3 * r3 * inv_d) * ((gl3 * l3 + p3 * gp3) if NORMALIZE else (gl3 * l3))) if N_SOURCES > 3 else zero
    b4 = ((r4 * r4 * inv_d) * ((gl4 * l4 + p4 * gp4) if NORMALIZE else (gl4 * l4))) if N_SOURCES > 4 else zero
    b5 = ((r5 * r5 * inv_d) * ((gl5 * l5 + p5 * gp5) if NORMALIZE else (gl5 * l5))) if N_SOURCES > 5 else zero
    b6 = ((r6 * r6 * inv_d) * ((gl6 * l6 + p6 * gp6) if NORMALIZE else (gl6 * l6))) if N_SOURCES > 6 else zero
    b7 = ((r7 * r7 * inv_d) * ((gl7 * l7 + p7 * gp7) if NORMALIZE else (gl7 * l7))) if N_SOURCES > 7 else zero
    b8 = ((r8 * r8 * inv_d) * ((gl8 * l8 + p8 * gp8) if NORMALIZE else (gl8 * l8))) if N_SOURCES > 8 else zero

    return (
        a0, a1, a2, a3, a4, a5, a6, a7, a8,
        b0, b1, b2, b3, b4, b5, b6, b7, b8,
    )


@triton.jit
def _accum_dx_slice(
    DX0,
    DX1,
    DX2,
    DX3,
    DX4,
    DX5,
    DX6,
    DX7,
    DX8,
    row_off,
    offs,
    D: tl.constexpr,
    val,
    idx: tl.constexpr,
    NEED_DX_MASK: tl.constexpr,
    FULL_SLICE: tl.constexpr,
    ACCUM: tl.constexpr,
):
    """Store (or L2-accumulate for `q_i > 0` when `Q > 1`) a slice into `DX_{idx}`."""
    if (NEED_DX_MASK >> idx) & 1:
        ptr = (
            DX0 if idx == 0 else (
            DX1 if idx == 1 else (
            DX2 if idx == 2 else (
            DX3 if idx == 3 else (
            DX4 if idx == 4 else (
            DX5 if idx == 5 else (
            DX6 if idx == 6 else (
            DX7 if idx == 7 else DX8)))))))
        )
        base = ptr + row_off
        if ACCUM:
            if FULL_SLICE:
                prev = tl.load(base + offs).to(tl.float32)
                tl.store(base + offs, (prev + val).to(ptr.dtype.element_ty))
            else:
                mask = offs < D
                prev = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
                tl.store(base + offs, (prev + val).to(ptr.dtype.element_ty), mask=mask)
        else:
            if FULL_SLICE:
                tl.store(base + offs, val.to(ptr.dtype.element_ty))
            else:
                tl.store(base + offs, val.to(ptr.dtype.element_ty), mask=offs < D)


@triton.jit(do_not_specialize=("T", "num_groups"))
def _inkling2_attn_res_bwd_stage1_kernel(
    S0,
    S1,
    S2,
    S3,
    S4,
    S5,
    S6,
    S7,
    S8,
    Addend,
    Queries,
    NormW,
    GOut,
    DX0,
    DX1,
    DX2,
    DX3,
    DX4,
    DX5,
    DX6,
    DX7,
    DX8,
    DQPart,
    DWPart,
    GYScratch,
    T,
    num_groups,
    eps,
    norm_eps,
    q_scale,
    D: tl.constexpr,
    Q: tl.constexpr,
    N_SOURCES: tl.constexpr,
    N_SLICES: tl.constexpr,
    HAS_ADDEND: tl.constexpr,
    NORMALIZE: tl.constexpr,
    APPLY_NORM: tl.constexpr,
    QUERY_PRESCALED: tl.constexpr,
    NEED_DX_MASK: tl.constexpr,
    NEED_DQ: tl.constexpr,
    NEED_DW: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Single-warp (`num_warps=1`, `BLOCK_D=256`), zero-barrier analytical backward Stage 1.

    Key SM100 schedule properties (exact deterministic zero-atomic backward for any `Q >= 1`):
    - **Zero `bar.sync` & zero SMEM (`SHARED: 0`):** Every reduction reduces across a single
      32-lane warp via pure `shfl.sync.bfly.b32`, eliminating all cross-warp barrier stalls.
    - **100% 128-bit `ld/st.global.v4.b32` (`8` elems/lane) & zero masking on `D = 4608`:**
      `4608 = 18 * 256` (`FULL_D = True`); arbitrary/non-aligned `D` safely falls back to masks.
    - **Zero stack spills (`STACK: 0`) & high occupancy (`8–21` independent warps/SM):**
      Stores `y -> g_y` in L1/L2-hot `GYScratch[pid, D]` (21.8 MB at 1,184 CTAs on B200)
      and updates L2-hot `DQPart`/`DWPart` directly (`is_first = t == pid` removes memset),
      sharing `r0..r8` and `GYScratch` across sequential `q_i = 0..Q-1` with zero extra regs.
    """
    tl.static_assert(Q >= 1)
    pid = tl.program_id(0).to(tl.int64)
    z64 = tl.zeros([], dtype=tl.int64)
    T64 = z64 + T
    G64 = z64 + num_groups
    D64 = tl.full([], D, tl.int64)
    Q64 = tl.full([], Q, tl.int64)
    D_ALIGN8: tl.constexpr = (D % 8) == 0
    FULL_D: tl.constexpr = (D % BLOCK_D) == 0

    d_idx = tl.arange(0, BLOCK_D)
    inv_d = tl.full([], 1.0 / D, tl.float32)
    d_f32 = tl.full([], float(D), tl.float32)
    eps_f32 = tl.full([], eps, tl.float32)
    norm_eps_f32 = tl.full([], norm_eps, tl.float32)
    q_scale_f32 = tl.full([], q_scale, tl.float32)
    zero = tl.full([], 0.0, dtype=tl.float32)

    gy_off = pid * D64
    if D_ALIGN8:
        gy_off = tl.multiple_of(gy_off, 8)
    gy_base = GYScratch + gy_off

    t = pid
    while t < T64:
        is_first = t == pid
        row_off = t * D64
        if D_ALIGN8:
            row_off = tl.multiple_of(row_off, 8)

        # Pass 1 (1xN HBM reads): compute shared r0..r8 and query-0 dot products dt0_0..dt0_8.
        ss0 = zero; ss1 = zero; ss2 = zero; ss3 = zero; ss4 = zero
        ss5 = zero; ss6 = zero; ss7 = zero; ss8 = zero
        dt0_0 = zero; dt0_1 = zero; dt0_2 = zero; dt0_3 = zero; dt0_4 = zero
        dt0_5 = zero; dt0_6 = zero; dt0_7 = zero; dt0_8 = zero
        for n in tl.static_range(N_SOURCES):
            ss_v = tl.zeros((BLOCK_D,), dtype=tl.float32)
            dt_v = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for s in tl.range(N_SLICES):
                offs = s * BLOCK_D + d_idx
                if FULL_D:
                    qs = tl.load(Queries + offs).to(tl.float32)
                else:
                    qs = tl.load(Queries + offs, mask=offs < D, other=0.0).to(tl.float32)
                if not QUERY_PRESCALED:
                    qs = qs * q_scale_f32
                x = _load_src_slice(
                    S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
                    row_off, offs, D, n, N_SOURCES, HAS_ADDEND, FULL_D,
                )
                ss_v = tl.fma(x, x, ss_v)
                dt_v = tl.fma(qs, x, dt_v)
            sq = tl.sum(ss_v, axis=0)
            dv = tl.sum(dt_v, axis=0)
            if n == 0:
                ss0 = sq; dt0_0 = dv
            elif n == 1:
                ss1 = sq; dt0_1 = dv
            elif n == 2:
                ss2 = sq; dt0_2 = dv
            elif n == 3:
                ss3 = sq; dt0_3 = dv
            elif n == 4:
                ss4 = sq; dt0_4 = dv
            elif n == 5:
                ss5 = sq; dt0_5 = dv
            elif n == 6:
                ss6 = sq; dt0_6 = dv
            elif n == 7:
                ss7 = sq; dt0_7 = dv
            else:
                ss8 = sq; dt0_8 = dv

        r0 = tl_rsqrt_approx(tl.fma(ss0, inv_d, eps_f32))
        r1 = tl_rsqrt_approx(tl.fma(ss1, inv_d, eps_f32)) if N_SOURCES > 1 else zero
        r2 = tl_rsqrt_approx(tl.fma(ss2, inv_d, eps_f32)) if N_SOURCES > 2 else zero
        r3 = tl_rsqrt_approx(tl.fma(ss3, inv_d, eps_f32)) if N_SOURCES > 3 else zero
        r4 = tl_rsqrt_approx(tl.fma(ss4, inv_d, eps_f32)) if N_SOURCES > 4 else zero
        r5 = tl_rsqrt_approx(tl.fma(ss5, inv_d, eps_f32)) if N_SOURCES > 5 else zero
        r6 = tl_rsqrt_approx(tl.fma(ss6, inv_d, eps_f32)) if N_SOURCES > 6 else zero
        r7 = tl_rsqrt_approx(tl.fma(ss7, inv_d, eps_f32)) if N_SOURCES > 7 else zero
        r8 = tl_rsqrt_approx(tl.fma(ss8, inv_d, eps_f32)) if N_SOURCES > 8 else zero

        # Deterministic ascending loop over queries q_i = 0..Q-1 (zero overhead for Q=1).
        for q_i in tl.range(Q):
            q_i64 = q_i.to(tl.int64)
            q_off = q_i64 * D64
            g_off = (q_i64 * T64 + t) * D64
            p_off = (pid * Q64 + q_i64) * D64
            if D_ALIGN8:
                q_off = tl.multiple_of(q_off, 8)
                g_off = tl.multiple_of(g_off, 8)
                p_off = tl.multiple_of(p_off, 8)
            q_base = Queries + q_off
            nw_base = NormW + q_off
            g_base = GOut + g_off
            dq_base = DQPart + p_off
            dw_base = DWPart + p_off

            if Q == 1:
                dt0 = dt0_0; dt1 = dt0_1; dt2 = dt0_2; dt3 = dt0_3; dt4 = dt0_4
                dt5 = dt0_5; dt6 = dt0_6; dt7 = dt0_7; dt8 = dt0_8
            else:
                if q_i == 0:
                    dt0 = dt0_0; dt1 = dt0_1; dt2 = dt0_2; dt3 = dt0_3; dt4 = dt0_4
                    dt5 = dt0_5; dt6 = dt0_6; dt7 = dt0_7; dt8 = dt0_8
                else:
                    dt0 = zero; dt1 = zero; dt2 = zero; dt3 = zero; dt4 = zero
                    dt5 = zero; dt6 = zero; dt7 = zero; dt8 = zero
                    for n in tl.static_range(N_SOURCES):
                        dt_v = tl.zeros((BLOCK_D,), dtype=tl.float32)
                        for s in tl.range(N_SLICES):
                            offs = s * BLOCK_D + d_idx
                            if FULL_D:
                                qs = tl.load(q_base + offs).to(tl.float32)
                            else:
                                qs = tl.load(q_base + offs, mask=offs < D, other=0.0).to(tl.float32)
                            if not QUERY_PRESCALED:
                                qs = qs * q_scale_f32
                            x = _load_src_slice(
                                S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
                                row_off, offs, D, n, N_SOURCES, HAS_ADDEND, FULL_D,
                            )
                            dt_v = tl.fma(qs, x, dt_v)
                        dv = tl.sum(dt_v, axis=0)
                        if n == 0:
                            dt0 = dv
                        elif n == 1:
                            dt1 = dv
                        elif n == 2:
                            dt2 = dv
                        elif n == 3:
                            dt3 = dv
                        elif n == 4:
                            dt4 = dv
                        elif n == 5:
                            dt5 = dv
                        elif n == 6:
                            dt6 = dv
                        elif n == 7:
                            dt7 = dv
                        else:
                            dt8 = dv

            (
                l0, l1, l2, l3, l4, l5, l6, l7, l8,
                p0, p1, p2, p3, p4, p5, p6, p7, p8,
                c0, c1, c2, c3, c4, c5, c6, c7, c8,
            ) = _softmax_9_scalars(
                dt0, dt1, dt2, dt3, dt4, dt5, dt6, dt7, dt8,
                r0, r1, r2, r3, r4, r5, r6, r7, r8, N_SOURCES, NORMALIZE,
            )

            # Pass 2a (if APPLY_NORM): form y -> L1/L2 GYScratch, compute out_rstd & DWPart, overwrite GYScratch -> g_y.
            if APPLY_NORM:
                msq_v = tl.zeros((BLOCK_D,), dtype=tl.float32)
                uy_v = tl.zeros((BLOCK_D,), dtype=tl.float32)
                for s in tl.range(N_SLICES):
                    offs = s * BLOCK_D + d_idx
                    ys = _mix_slice_scalars(
                        S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
                        row_off, offs, c0, c1, c2, c3, c4, c5, c6, c7, c8,
                        D, N_SOURCES, HAS_ADDEND, BLOCK_D, FULL_D,
                    )
                    if FULL_D:
                        tl.store(gy_base + offs, ys)
                        gs = tl.load(g_base + offs).to(tl.float32)
                        ws = tl.load(nw_base + offs).to(tl.float32)
                    else:
                        mask = offs < D
                        tl.store(gy_base + offs, ys, mask=mask)
                        gs = tl.load(g_base + offs, mask=mask, other=0.0).to(tl.float32)
                        ws = tl.load(nw_base + offs, mask=mask, other=0.0).to(tl.float32)
                    msq_v = tl.fma(ys, ys, msq_v)
                    uy_v = tl.fma(gs * ws, ys, uy_v)
                mix_sq = tl.sum(msq_v, axis=0)
                u_dot_y = tl.sum(uy_v, axis=0)
                out_rstd = tl_rsqrt_approx(tl.div_rn(mix_sq, d_f32) + norm_eps_f32)
                out_rstd2_proj = (out_rstd * out_rstd) * (u_dot_y * inv_d)
                for s in tl.range(N_SLICES):
                    offs = s * BLOCK_D + d_idx
                    if FULL_D:
                        ys = tl.load(gy_base + offs)
                        gs = tl.load(g_base + offs).to(tl.float32)
                        if NEED_DW:
                            dw_val = gs * (out_rstd * ys)
                            if not is_first:
                                dw_val = dw_val + tl.load(dw_base + offs)
                            tl.store(dw_base + offs, dw_val)
                        if NEED_DQ or NEED_DX_MASK != 0:
                            ws = tl.load(nw_base + offs).to(tl.float32)
                            tl.store(gy_base + offs, out_rstd * (gs * ws - ys * out_rstd2_proj))
                    else:
                        mask = offs < D
                        ys = tl.load(gy_base + offs, mask=mask, other=0.0)
                        gs = tl.load(g_base + offs, mask=mask, other=0.0).to(tl.float32)
                        if NEED_DW:
                            dw_val = gs * (out_rstd * ys)
                            if not is_first:
                                dw_val = dw_val + tl.load(dw_base + offs, mask=mask, other=0.0)
                            tl.store(dw_base + offs, dw_val, mask=mask)
                        if NEED_DQ or NEED_DX_MASK != 0:
                            ws = tl.load(nw_base + offs, mask=mask, other=0.0).to(tl.float32)
                            tl.store(gy_base + offs, out_rstd * (gs * ws - ys * out_rstd2_proj), mask=mask)

            if NEED_DQ or NEED_DX_MASK != 0:
                # Pass 2b: compute gpr_n = dot(g_y, x_n) directly (1 warp-shuffle sum per source).
                gpr0 = zero; gpr1 = zero; gpr2 = zero; gpr3 = zero; gpr4 = zero
                gpr5 = zero; gpr6 = zero; gpr7 = zero; gpr8 = zero
                for n in tl.static_range(N_SOURCES):
                    gp_v = tl.zeros((BLOCK_D,), dtype=tl.float32)
                    for s in tl.range(N_SLICES):
                        offs = s * BLOCK_D + d_idx
                        if FULL_D:
                            gys = tl.load(gy_base + offs) if APPLY_NORM else tl.load(g_base + offs).to(tl.float32)
                        else:
                            mask = offs < D
                            gys = (
                                tl.load(gy_base + offs, mask=mask, other=0.0)
                                if APPLY_NORM
                                else tl.load(g_base + offs, mask=mask, other=0.0).to(tl.float32)
                            )
                        x = _load_src_slice(
                            S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
                            row_off, offs, D, n, N_SOURCES, HAS_ADDEND, FULL_D,
                        )
                        gp_v = tl.fma(gys, x, gp_v)
                    gv = tl.sum(gp_v, axis=0)
                    if n == 0:
                        gpr0 = gv
                    elif n == 1:
                        gpr1 = gv
                    elif n == 2:
                        gpr2 = gv
                    elif n == 3:
                        gpr3 = gv
                    elif n == 4:
                        gpr4 = gv
                    elif n == 5:
                        gpr5 = gv
                    elif n == 6:
                        gpr6 = gv
                    elif n == 7:
                        gpr7 = gv
                    else:
                        gpr8 = gv

                (
                    a0, a1, a2, a3, a4, a5, a6, a7, a8,
                    b0, b1, b2, b3, b4, b5, b6, b7, b8,
                ) = _finish_from_gpr_9(
                    l0, l1, l2, l3, l4, l5, l6, l7, l8,
                    p0, p1, p2, p3, p4, p5, p6, p7, p8,
                    r0, r1, r2, r3, r4, r5, r6, r7, r8,
                    gpr0, gpr1, gpr2, gpr3, gpr4, gpr5, gpr6, gpr7, gpr8,
                    inv_d, N_SOURCES, NORMALIZE,
                )

                # Pass 3: update L2-hot DQPart and write/accumulate DX_0..N-1 (zero reductions).
                accum_dx = (Q > 1) and (q_i > 0)
                for s in tl.range(N_SLICES):
                    offs = s * BLOCK_D + d_idx
                    if FULL_D:
                        gys = tl.load(gy_base + offs) if APPLY_NORM else tl.load(g_base + offs).to(tl.float32)
                        qs = tl.load(q_base + offs).to(tl.float32)
                    else:
                        mask = offs < D
                        gys = (
                            tl.load(gy_base + offs, mask=mask, other=0.0)
                            if APPLY_NORM
                            else tl.load(g_base + offs, mask=mask, other=0.0).to(tl.float32)
                        )
                        qs = tl.load(q_base + offs, mask=mask, other=0.0).to(tl.float32)
                    if not QUERY_PRESCALED:
                        qs = qs * q_scale_f32
                    dqs = tl.zeros((BLOCK_D,), dtype=tl.float32)
                    for n in tl.static_range(N_SOURCES):
                        if NEED_DQ or ((NEED_DX_MASK >> n) & 1):
                            x = _load_src_slice(
                                S0, S1, S2, S3, S4, S5, S6, S7, S8, Addend,
                                row_off, offs, D, n, N_SOURCES, HAS_ADDEND, FULL_D,
                            )
                            cn = c0 if n == 0 else (c1 if n == 1 else (c2 if n == 2 else (c3 if n == 3 else (c4 if n == 4 else (c5 if n == 5 else (c6 if n == 6 else (c7 if n == 7 else c8)))))))
                            an = a0 if n == 0 else (a1 if n == 1 else (a2 if n == 2 else (a3 if n == 3 else (a4 if n == 4 else (a5 if n == 5 else (a6 if n == 6 else (a7 if n == 7 else a8)))))))
                            bn = b0 if n == 0 else (b1 if n == 1 else (b2 if n == 2 else (b3 if n == 3 else (b4 if n == 4 else (b5 if n == 5 else (b6 if n == 6 else (b7 if n == 7 else b8)))))))
                            if NEED_DQ:
                                dqs = tl.fma(an, x, dqs)
                            if (NEED_DX_MASK >> n) & 1:
                                dx = cn * gys + an * qs - bn * x
                                if Q == 1:
                                    _store_dx_slice(
                                        DX0, DX1, DX2, DX3, DX4, DX5, DX6, DX7, DX8,
                                        row_off, offs, D, dx, n, NEED_DX_MASK, FULL_D,
                                    )
                                else:
                                    if accum_dx:
                                        _accum_dx_slice(
                                            DX0, DX1, DX2, DX3, DX4, DX5, DX6, DX7, DX8,
                                            row_off, offs, D, dx, n, NEED_DX_MASK, FULL_D, True,
                                        )
                                    else:
                                        _accum_dx_slice(
                                            DX0, DX1, DX2, DX3, DX4, DX5, DX6, DX7, DX8,
                                            row_off, offs, D, dx, n, NEED_DX_MASK, FULL_D, False,
                                        )
                    if NEED_DQ:
                        if not QUERY_PRESCALED:
                            dqs = dqs * q_scale_f32
                        if FULL_D:
                            if not is_first:
                                dqs = dqs + tl.load(dq_base + offs)
                            tl.store(dq_base + offs, dqs)
                        else:
                            mask = offs < D
                            if not is_first:
                                dqs = dqs + tl.load(dq_base + offs, mask=mask, other=0.0)
                            tl.store(dq_base + offs, dqs, mask=mask)

        t += G64


@triton.jit(do_not_specialize=("num_groups",))
def _inkling2_attn_res_bwd_stage2_kernel(
    Part,
    Out,
    num_groups,
    Q: tl.constexpr,
    D: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Deterministic Stage 2 reduction over `g = 0..num_groups-1` for `d_query` / `d_norm_w`."""
    q_idx = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    z64 = tl.zeros([], dtype=tl.int64)
    D64 = tl.full([], D, tl.int64)
    Q64 = tl.full([], Q, tl.int64)
    G64 = z64 + num_groups
    D_ALIGN8: tl.constexpr = (D % 8) == 0
    FULL_C: tl.constexpr = (D % BLOCK_C) == 0

    offs = c_blk.to(tl.int32) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs < D
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    g = z64
    while g < G64:
        row_off = (g * Q64 + q_idx) * D64
        if D_ALIGN8:
            row_off = tl.multiple_of(row_off, 8)
        if FULL_C:
            acc += tl.load(Part + row_off + offs)
        else:
            acc += tl.load(Part + row_off + offs, mask=mask, other=0.0)
        g += 1
    out_off = q_idx * D64
    if D_ALIGN8:
        out_off = tl.multiple_of(out_off, 8)
    if FULL_C:
        tl.store(Out + out_off + offs, acc.to(Out.dtype.element_ty))
    else:
        tl.store(Out + out_off + offs, acc.to(Out.dtype.element_ty), mask=mask)


# ============================================================================
# Exact CPU / PyTorch Reference Oracle (5-Slice Ordered 1024-Wide Reduction)
# ============================================================================


def _ordered_1024_sum_ref(v: torch.Tensor) -> torch.Tensor:
    """Ordered 1024-wide slice sum matching the frozen 5-slice reduction tree (`4*1024 + 512`).

    Pads dim `-1` with zeros to a multiple of `1024`, reduces each `1024`-wide slice
    via a 10-level pairwise binary tree, and accumulates slice partials in strict
    ascending order `s = 0, 1, ..., N_SLICES - 1`.
    """
    d = int(v.shape[-1])
    slice_w = INKLING2_ATTN_RES_SLICE_WIDTH
    n_slices = (d + slice_w - 1) // slice_w
    padded_d = n_slices * slice_w
    if padded_d != d:
        pad = torch.zeros((*v.shape[:-1], padded_d - d), dtype=v.dtype, device=v.device)
        v_pad = torch.cat([v, pad], dim=-1)
    else:
        v_pad = v
    slices = v_pad.view(*v.shape[:-1], n_slices, slice_w)
    # 10-level pairwise binary reduction within each 1024-wide slice.
    cur = slices
    width = slice_w
    while width > 1:
        cur = cur[..., 0::2] + cur[..., 1::2]
        width //= 2
    partials = cur.squeeze(-1)  # [..., n_slices]
    acc = partials[..., 0]
    for s in range(1, n_slices):
        acc = acc + partials[..., s]
    return acc


def _validate_and_normalize_inputs(
    sources: Sequence[torch.Tensor],
    queries: torch.Tensor,
    norm_weight: torch.Tensor | None,
    last_addend: torch.Tensor | None,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor | None, bool, int, int, int]:
    """Validate shapes and normalize 1D `[D]` query/norm_weight to 2D `[1, D]`."""
    n_sources = len(sources)
    if n_sources < 1 or n_sources > INKLING2_ATTN_RES_MAX_SOURCES:
        raise ValueError(
            f"Inkling-2 AttnRes expects 1 <= N <= {INKLING2_ATTN_RES_MAX_SOURCES} sources, "
            f"got {n_sources}"
        )
    s0 = sources[0]
    if s0.ndim != 2:
        raise ValueError(f"each source tensor must be 2D [T, D], got {tuple(s0.shape)}")
    num_tokens, hidden_dim = int(s0.shape[0]), int(s0.shape[1])
    if hidden_dim <= 0:
        raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
    norm_sources: list[torch.Tensor] = []
    for idx, src in enumerate(sources):
        if src.ndim != 2 or tuple(src.shape) != (num_tokens, hidden_dim):
            raise ValueError(
                f"source[{idx}] shape {tuple(src.shape)} != expected {(num_tokens, hidden_dim)}"
            )
        if src.device != s0.device:
            raise ValueError(f"source[{idx}] device {src.device} != {s0.device}")
        norm_sources.append(src if src.is_contiguous() else src.contiguous())

    if last_addend is not None:
        if last_addend.ndim != 2 or tuple(last_addend.shape) != (num_tokens, hidden_dim):
            raise ValueError(
                f"last_addend shape {tuple(last_addend.shape)} != expected {(num_tokens, hidden_dim)}"
            )
        if last_addend.device != s0.device:
            raise ValueError(f"last_addend device {last_addend.device} != {s0.device}")

    squeeze_q = queries.ndim == 1
    if squeeze_q:
        if int(queries.shape[0]) != hidden_dim:
            raise ValueError(f"1D query shape {tuple(queries.shape)} != ({hidden_dim},)")
        q_2d = queries.unsqueeze(0)
    elif queries.ndim == 2:
        if int(queries.shape[1]) != hidden_dim or int(queries.shape[0]) < 1:
            raise ValueError(f"2D queries shape {tuple(queries.shape)} incompatible with D={hidden_dim}")
        q_2d = queries
    else:
        raise ValueError(f"queries must be 1D [D] or 2D [Q, D], got {tuple(queries.shape)}")
    num_q = int(q_2d.shape[0])

    nw_2d: torch.Tensor | None = None
    if norm_weight is not None:
        if squeeze_q and norm_weight.ndim == 1:
            if int(norm_weight.shape[0]) != hidden_dim:
                raise ValueError(
                    f"1D norm_weight shape {tuple(norm_weight.shape)} != ({hidden_dim},)"
                )
            nw_2d = norm_weight.unsqueeze(0)
        elif norm_weight.ndim == 2 and tuple(norm_weight.shape) == (num_q, hidden_dim):
            nw_2d = norm_weight
        elif norm_weight.ndim == 1 and num_q == 1 and int(norm_weight.shape[0]) == hidden_dim:
            nw_2d = norm_weight.unsqueeze(0)
        else:
            raise ValueError(
                f"norm_weight shape {tuple(norm_weight.shape)} incompatible with Q={num_q}, D={hidden_dim}"
            )
        if nw_2d.device != s0.device:
            raise ValueError(f"norm_weight device {nw_2d.device} != {s0.device}")

    return tuple(norm_sources), q_2d, nw_2d, squeeze_q, num_tokens, hidden_dim, num_q


def inkling2_attn_res_reference(
    sources: Sequence[torch.Tensor],
    queries: torch.Tensor,
    norm_weight: torch.Tensor | None = None,
    *,
    last_addend: torch.Tensor | None = None,
    eps: float = INKLING2_ATTN_RES_EPS,
    norm_eps: float = INKLING2_ATTN_RES_NORM_EPS,
    normalize_values: bool = True,
    query_prescaled: bool = False,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Exact CPU/PyTorch reference oracle matching the 5-slice ordered 1024-wide reduction.

    Accepts `1 <= N <= 9` unpacked `[T, D]` source tensors and `queries` of shape
    `[D]` (returns `[T, D]`) or `[Q, D]` (returns `[Q, T, D]`). Keeps `mix` in FP32
    before the fused sublayer RMSNorm (no intermediate BF16 rounding).
    """
    norm_sources, q_2d, nw_2d, squeeze_q, num_tokens, hidden_dim, num_q = (
        _validate_and_normalize_inputs(sources, queries, norm_weight, last_addend)
    )
    apply_norm = nw_2d is not None
    if out_dtype is None:
        if apply_norm:
            out_dtype = norm_sources[0].dtype if norm_sources[0].dtype != torch.float64 else torch.float64
        else:
            out_dtype = torch.float64 if queries.dtype == torch.float64 else torch.float32
    if num_tokens == 0:
        shape = (0, hidden_dim) if squeeze_q else (num_q, 0, hidden_dim)
        return norm_sources[0].new_empty(shape, dtype=out_dtype)

    acc_dtype = torch.float64 if queries.dtype == torch.float64 else torch.float32
    inv_d = torch.tensor(1.0 / hidden_dim, dtype=acc_dtype, device=q_2d.device)
    d_val = torch.tensor(float(hidden_dim), dtype=acc_dtype, device=q_2d.device)
    eps_t = torch.tensor(eps, dtype=acc_dtype, device=q_2d.device)
    norm_eps_t = torch.tensor(norm_eps, dtype=acc_dtype, device=q_2d.device)

    xs: list[torch.Tensor] = [s.to(acc_dtype) for s in norm_sources]
    if last_addend is not None:
        xs[-1] = xs[-1] + last_addend.to(acc_dtype)

    q_s = q_2d.to(acc_dtype)
    if not query_prescaled:
        q_scale = torch.tensor(hidden_dim**-0.5, dtype=acc_dtype, device=q_2d.device)
        q_s = q_s * q_scale

    n_sources = len(xs)
    rstds = []
    for n in range(n_sources):
        sum_sq_n = _ordered_1024_sum_ref(xs[n] * xs[n])
        rstd_n = torch.rsqrt(sum_sq_n * inv_d + eps_t)  # [T]
        rstds.append(rstd_n)

    outs: list[torch.Tensor] = []
    for q_i in range(num_q):
        q_vec = q_s[q_i].unsqueeze(0)  # [1, D]
        logit_list = []
        for n in range(n_sources):
            dot_n = _ordered_1024_sum_ref(q_vec * xs[n])  # [T]
            logit_list.append(dot_n * rstds[n])
        logits = torch.stack(logit_list, dim=-1)  # [T, N]
        m = logits.max(dim=-1, keepdim=True).values
        exps = torch.exp(logits - m)
        sum_e = exps[..., 0]
        for n in range(1, n_sources):
            sum_e = sum_e + exps[..., n]
        inv_sum = 1.0 / sum_e

        mix = torch.zeros_like(xs[0])
        for n in range(n_sources):
            e_n = exps[..., n]
            coeff_n = (e_n * rstds[n]) * inv_sum if normalize_values else e_n * inv_sum
            mix = mix + coeff_n.unsqueeze(-1) * xs[n]

        if apply_norm:
            assert nw_2d is not None
            mix_sq = _ordered_1024_sum_ref(mix * mix)
            out_rstd = torch.rsqrt(mix_sq / d_val + norm_eps_t)
            out_q = (mix * out_rstd.unsqueeze(-1)) * nw_2d[q_i].to(acc_dtype).unsqueeze(0)
            outs.append(out_q.to(out_dtype))
        else:
            outs.append(mix.to(out_dtype))

    result = torch.stack(outs, dim=0)  # [Q, T, D]
    return result[0] if squeeze_q else result


def _attn_res_bwd_cpu(
    grad_out_3d: torch.Tensor,
    sources: tuple[torch.Tensor, ...],
    last_addend: torch.Tensor | None,
    q_2d: torch.Tensor,
    nw_2d: torch.Tensor | None,
    *,
    eps: float,
    norm_eps: float,
    normalize_values: bool,
    query_prescaled: bool,
    need_dx_flags: tuple[bool, ...],
    need_dadd: bool,
    need_dq: bool,
    need_dw: bool,
) -> tuple[tuple[torch.Tensor | None, ...], torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Exact analytical CPU backward matching `_inkling2_attn_res_bwd_stage1_kernel`."""
    num_tokens, hidden_dim = int(sources[0].shape[0]), int(sources[0].shape[1])
    num_q = int(q_2d.shape[0])
    n_sources = len(sources)
    apply_norm = nw_2d is not None
    acc_dtype = torch.float64 if q_2d.dtype == torch.float64 else torch.float32
    inv_d = 1.0 / hidden_dim
    q_scale = 1.0 if query_prescaled else float(hidden_dim**-0.5)

    xs = [s.to(acc_dtype) for s in sources]
    if last_addend is not None:
        xs[-1] = xs[-1] + last_addend.to(acc_dtype)

    q_s = q_2d.to(acc_dtype) * q_scale
    rstds = [torch.rsqrt((xs[n] * xs[n]).sum(dim=-1) * inv_d + eps) for n in range(n_sources)]

    need_dx_eff = list(need_dx_flags)
    if need_dadd:
        need_dx_eff[-1] = True
    dx_acc: list[torch.Tensor | None] = [
        torch.zeros((num_tokens, hidden_dim), dtype=acc_dtype, device=q_2d.device) if flag else None
        for flag in need_dx_eff
    ]
    dq_acc = (
        torch.zeros((num_q, hidden_dim), dtype=acc_dtype, device=q_2d.device) if need_dq else None
    )
    dw_acc = (
        torch.zeros((num_q, hidden_dim), dtype=acc_dtype, device=q_2d.device)
        if (need_dw and apply_norm)
        else None
    )

    for q_i in range(num_q):
        q_vec = q_s[q_i].unsqueeze(0)  # [1, D]
        logits = torch.stack([(q_vec * xs[n]).sum(dim=-1) * rstds[n] for n in range(n_sources)], dim=-1)
        m = logits.max(dim=-1, keepdim=True).values
        exps = torch.exp(logits - m)
        probs = exps / exps.sum(dim=-1, keepdim=True)  # [T, N]
        rstd_stack = torch.stack(rstds, dim=-1)  # [T, N]
        coeffs = probs * rstd_stack if normalize_values else probs  # [T, N]

        y = torch.zeros_like(xs[0])
        for n in range(n_sources):
            y = y + coeffs[:, n : n + 1] * xs[n]

        g_out = grad_out_3d[q_i].to(acc_dtype)
        if apply_norm:
            assert nw_2d is not None
            w_q = nw_2d[q_i].to(acc_dtype).unsqueeze(0)
            out_rstd = torch.rsqrt((y * y).sum(dim=-1, keepdim=True) * inv_d + norm_eps)
            if dw_acc is not None:
                dw_acc[q_i] = (g_out * (out_rstd * y)).sum(dim=0)
            u = g_out * w_q
            proj_out = (u * y).sum(dim=-1, keepdim=True) * inv_d
            g_y = out_rstd * (u - y * (out_rstd * out_rstd) * proj_out)
        else:
            g_y = g_out

        gp_list = []
        for n in range(n_sources):
            gp_raw = (g_y * xs[n]).sum(dim=-1)
            gp_list.append(gp_raw * rstds[n] if normalize_values else gp_raw)
        gp = torch.stack(gp_list, dim=-1)  # [T, N]
        gp_bar = (probs * gp).sum(dim=-1, keepdim=True)
        gl = probs * (gp - gp_bar)  # [T, N]
        alphas = gl * rstd_stack  # [T, N]
        if normalize_values:
            betas = (rstd_stack * rstd_stack * inv_d) * (gl * logits + probs * gp)
        else:
            betas = (rstd_stack * rstd_stack * inv_d) * (gl * logits)

        if dq_acc is not None:
            dq_q = torch.zeros((hidden_dim,), dtype=acc_dtype, device=q_2d.device)
            for n in range(n_sources):
                dq_q = dq_q + (alphas[:, n : n + 1] * xs[n]).sum(dim=0)
            dq_acc[q_i] = dq_q * q_scale

        for n in range(n_sources):
            dx_n = dx_acc[n]
            if dx_n is not None:
                dx_acc[n] = (
                    dx_n
                    + coeffs[:, n : n + 1] * g_y
                    + alphas[:, n : n + 1] * q_vec
                    - betas[:, n : n + 1] * xs[n]
                )

    d_sources = tuple(
        dx_acc[n].to(sources[n].dtype) if (need_dx_flags[n] and dx_acc[n] is not None) else None
        for n in range(n_sources)
    )
    d_addend = (
        dx_acc[-1].to(last_addend.dtype)
        if (need_dadd and last_addend is not None and dx_acc[-1] is not None)
        else None
    )
    d_query = dq_acc.to(q_2d.dtype) if dq_acc is not None else None
    d_norm_w = dw_acc.to(nw_2d.dtype) if (dw_acc is not None and nw_2d is not None) else None
    return d_sources, d_addend, d_query, d_norm_w


# ============================================================================
# Launchers & Autograd Function
# ============================================================================


def _pad_9_sources(sources: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    s0 = sources[0]
    return sources + (s0,) * (INKLING2_ATTN_RES_MAX_SOURCES - len(sources))


# ============================================================================
# SM100 CuTe DSL 1-Pass-HBM SMEM-Cached AttnRes Kernels (D = 4608)
# ============================================================================

_ATTN_RES_CUTE_LOCK = threading.Lock()
_ATTN_RES_CUTE_ROW_BYTES: int = INKLING2_ATTN_RES_HIDDEN_SIZE * 2  # 9216 B (BF16)
_ATTN_RES_CUTE_FWD_WARPS: int = 9  # 288 threads = 18 half-warps x 2x8 strided elems = 4608 (exact 0-ULP 5-slice tree)
_ATTN_RES_CUTE_BWD_Q1_WARPS: int = 6  # 192 threads -> 2 CTAs/SM (<=168 regs, 0 spills, 4-barrier warp-replicated)
_ATTN_RES_CUTE_BWD_Q3_WARPS: int = 18  # 576 threads x 8 elems/thread -> Q & gy in regs, bank-free dw/dq2 SMEM
_ATTN_RES_CUTE_S2_WARPS: int = 8
_ATTN_RES_CUTE_FWD_RED_ROW_BYTES: int = 128  # 18 FP32 padded to 128B (bank-free v4)
_ATTN_RES_CUTE_BWD_Q1_RED_ROW_BYTES: int = 32  # 6 FP32 padded to 32B (16B aligned for _reduce_w6)
_ATTN_RES_CUTE_RED_ROW_BYTES: int = 80  # 18 FP32 + 2 pad -> 16B aligned for _reduce_18w_vec


def _attn_res_cute_cache() -> dict[tuple[Any, ...], Any]:
    cache = getattr(_attn_res_cute_cache, "_store", None)
    if cache is None:
        cache = {}
        _attn_res_cute_cache._store = cache
    return cache


def _attn_res_cute_cls_holder() -> list[tuple[type, type] | None]:
    holder = getattr(_attn_res_cute_cls_holder, "_holder", None)
    if holder is None:
        holder = [None]
        _attn_res_cute_cls_holder._holder = holder
    return holder


def _attn_res_cute_source_files() -> tuple[Path, Path, Path]:
    common_dir = Path(__file__).resolve().parent.parent / "common"
    return (
        Path(__file__).resolve(),
        common_dir / "cute_ptx_math.py",
        common_dir / "cute_ptx_mem.py",
    )


def _attn_res_anchor_view(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.as_strided((1,), (1,), tensor.storage_offset())


def _is_sm100_cute_attn_res_fwd_eligible(
    sources: tuple[torch.Tensor, ...],
    q_c: torch.Tensor,
    nw_c: torch.Tensor | None,
    add_c: torch.Tensor | None,
    out: torch.Tensor,
    *,
    hidden_dim: int,
    num_q: int,
    apply_norm: bool,
) -> bool:
    if hidden_dim != INKLING2_ATTN_RES_HIDDEN_SIZE or num_q not in (1, 3):
        return False
    if q_c.dtype is not torch.float32 or (q_c.data_ptr() & 15) != 0:
        return False
    for s in sources:
        if s.dtype is not torch.bfloat16 or (s.data_ptr() & 15) != 0:
            return False
    if add_c is not None and (add_c.dtype is not torch.bfloat16 or (add_c.data_ptr() & 15) != 0):
        return False
    if apply_norm:
        if nw_c is None or nw_c.dtype not in (torch.bfloat16, torch.float32) or (nw_c.data_ptr() & 15) != 0:
            return False
        if out.dtype is not torch.bfloat16 or (out.data_ptr() & 15) != 0:
            return False
    else:
        if out.dtype is not torch.float32 or (out.data_ptr() & 15) != 0:
            return False
    return True


def _is_sm100_cute_attn_res_bwd_eligible(
    g_c: torch.Tensor,
    sources: tuple[torch.Tensor, ...],
    add_c: torch.Tensor | None,
    q_c: torch.Tensor,
    nw_c: torch.Tensor | None,
    dx_list: list[torch.Tensor],
    need_dx_mask: int,
    *,
    hidden_dim: int,
    num_q: int,
    apply_norm: bool,
) -> bool:
    if hidden_dim != INKLING2_ATTN_RES_HIDDEN_SIZE or num_q not in (1, 3):
        return False
    if q_c.dtype is not torch.float32 or (q_c.data_ptr() & 15) != 0:
        return False
    if g_c.dtype is not torch.bfloat16 or (g_c.data_ptr() & 15) != 0:
        return False
    for idx, s in enumerate(sources):
        if s.dtype is not torch.bfloat16 or (s.data_ptr() & 15) != 0:
            return False
        if (need_dx_mask >> idx) & 1:
            dx = dx_list[idx]
            if dx.dtype is not torch.bfloat16 or (dx.data_ptr() & 15) != 0:
                return False
    if add_c is not None and (add_c.dtype is not torch.bfloat16 or (add_c.data_ptr() & 15) != 0):
        return False
    if apply_norm:
        if nw_c is None or nw_c.dtype not in (torch.bfloat16, torch.float32) or (nw_c.data_ptr() & 15) != 0:
            return False
    return True


def _build_attn_res_cute_classes() -> tuple[type, type]:
    """Construct SM100 CuTe DSL D=4608 AttnRes Fwd (0-ULP) and Bwd classes lazily."""
    import cutlass
    import cutlass.cute as cute
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op
    from cutlass.cute.typing import Float32, Int32, Int64, Uint32

    from ..common.cute_ptx_math import (
        _add_rn,
        _bf16x2_add_rn,
        _bf16x2_fma_rn as _ar_bf16x2_fma_rn,
        _bf16x2_mul_rn as _ar_bf16x2_mul_rn,
        _bitcast_f32_to_i32,
        _div_rn_f32,
        _ex2_noftz,
        _fma_rn,
        _max_f32,
        _mul_rn,
        _nv_expf_triton,
        _pack_bf16x2,
        _rcp_rn,
        _rsqrt_approx_noftz,
        _shfl_bfly_f32,
        _shfl_idx_f32,
        _sub_rn,
        _syncwarp,
        _unpack_bf16x2,
        _warp_sum_f32,
    )
    from ..common.cute_ptx_mem import (
        cp_async_cg_256,
        cp_async_commit,
        cp_async_wait_group,
        ld_global_f32,
        ld_global_nc_v4_f32 as _ar_ld_global_nc_v4_f32,
        ld_global_nc_v4_u32 as _ar_ld_global_nc_v4_u32,
        ld_global_v4_u32,
        ld_shared_f32,
        ld_shared_i64 as _ar_ld_shared_i64,
        ld_shared_v4_f32,
        ld_shared_v4_u32,
        st_global_cs_v4_f32,
        st_global_cs_v4_u32,
        st_global_u16,
        st_global_u32,
        st_global_v4_f32,
        st_shared_f32,
        st_shared_i64 as _ar_st_shared_i64,
        st_shared_v4_f32,
    )

    def _leaf8_prod_sum(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7):
        """Bit-exact match to Triton BLOCK_D=1024, enable_fp_fusion=False 8-elem leaf tree."""
        p0 = _mul_rn(a0, b0)
        p1 = _mul_rn(a1, b1)
        p2 = _mul_rn(a2, b2)
        p3 = _mul_rn(a3, b3)
        p4 = _mul_rn(a4, b4)
        p5 = _mul_rn(a5, b5)
        p6 = _mul_rn(a6, b6)
        p7 = _mul_rn(a7, b7)
        ev = _add_rn(_add_rn(p0, p2), _add_rn(p4, p6))
        od = _add_rn(_add_rn(p1, p3), _add_rn(p5, p7))
        return _add_rn(ev, od)

    def _unpack8(u0, u1, u2, u3):
        x0, x1 = _unpack_bf16x2(u0)
        x2, x3 = _unpack_bf16x2(u1)
        x4, x5 = _unpack_bf16x2(u2)
        x6, x7 = _unpack_bf16x2(u3)
        return x0, x1, x2, x3, x4, x5, x6, x7

    def _pack8(x0, x1, x2, x3, x4, x5, x6, x7):
        return (
            _pack_bf16x2(x0, x1),
            _pack_bf16x2(x2, x3),
            _pack_bf16x2(x4, x5),
            _pack_bf16x2(x6, x7),
        )

    def _dot8(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7):
        return ((a0 * b0 + a1 * b1) + (a2 * b2 + a3 * b3)) + (
            (a4 * b4 + a5 * b5) + (a6 * b6 + a7 * b7)
        )

    def _subwarp16_sum_exact(v):
        """Bit-exact 16-lane butterfly sum matching Triton's 32-lane warp tree after pre-folding (j, j+16)."""
        v = _add_rn(v, _shfl_bfly_f32(v, Int32(8)))
        v = _add_rn(v, _shfl_bfly_f32(v, Int32(4)))
        v = _add_rn(v, _shfl_bfly_f32(v, Int32(2)))
        v = _add_rn(v, _shfl_bfly_f32(v, Int32(1)))
        return v

    def _warp16_max_f32(val):
        v = _max_f32(val, _shfl_bfly_f32(val, Int32(8)))
        v = _max_f32(v, _shfl_bfly_f32(v, Int32(4)))
        v = _max_f32(v, _shfl_bfly_f32(v, Int32(2)))
        v = _max_f32(v, _shfl_bfly_f32(v, Int32(1)))
        return v

    def _warp16_sum_f32(val):
        v = val + _shfl_bfly_f32(val, Int32(8))
        v = v + _shfl_bfly_f32(v, Int32(4))
        v = v + _shfl_bfly_f32(v, Int32(2))
        v = v + _shfl_bfly_f32(v, Int32(1))
        return v

    @cute.jit
    def _warp_softmax_from_logit(lk, lane, n_src_i32):
        l_in = lk if lane < n_src_i32 else Float32(-1.0e30)
        mx = _warp16_max_f32(l_in)
        e = _ex2_noftz((lk - mx) * Float32(1.4426950408889634)) if lane < n_src_i32 else Float32(0.0)
        sm = _warp16_sum_f32(e)
        return e * _rcp_rn(sm)

    def _load_src_global_8(sp_i64, add_row_i64, off_i64, is_last_with_add):
        x0, x1, x2, x3, x4, x5, x6, x7 = _unpack8(*ld_global_v4_u32(sp_i64 + off_i64))
        if cutlass.const_expr(is_last_with_add):
            y0, y1, y2, y3, y4, y5, y6, y7 = _unpack8(*ld_global_v4_u32(add_row_i64 + off_i64))
            x0 = _add_rn(x0, y0)
            x1 = _add_rn(x1, y1)
            x2 = _add_rn(x2, y2)
            x3 = _add_rn(x3, y3)
            x4 = _add_rn(x4, y4)
            x5 = _add_rn(x5, y5)
            x6 = _add_rn(x6, y6)
            x7 = _add_rn(x7, y7)
        return x0, x1, x2, x3, x4, x5, x6, x7

    def _load_src_smem_u4(src_base_u32, add_base_u32, off_u32, is_last_with_add):
        u0, u1, u2, u3 = ld_shared_v4_u32(src_base_u32 + off_u32)
        if cutlass.const_expr(is_last_with_add):
            a0, a1, a2, a3 = ld_shared_v4_u32(add_base_u32 + off_u32)
            u0 = _bf16x2_add_rn(u0, a0)
            u1 = _bf16x2_add_rn(u1, a1)
            u2 = _bf16x2_add_rn(u2, a2)
            u3 = _bf16x2_add_rn(u3, a3)
        return u0, u1, u2, u3

    def _load_src_smem_8(src_base_u32, add_base_u32, off_u32, is_last_with_add):
        u0, u1, u2, u3 = ld_shared_v4_u32(src_base_u32 + off_u32)
        x0, x1, x2, x3, x4, x5, x6, x7 = _unpack8(u0, u1, u2, u3)
        if cutlass.const_expr(is_last_with_add):
            a0, a1, a2, a3 = ld_shared_v4_u32(add_base_u32 + off_u32)
            y0, y1, y2, y3, y4, y5, y6, y7 = _unpack8(a0, a1, a2, a3)
            x0 = _add_rn(x0, y0)
            x1 = _add_rn(x1, y1)
            x2 = _add_rn(x2, y2)
            x3 = _add_rn(x3, y3)
            x4 = _add_rn(x4, y4)
            x5 = _add_rn(x5, y5)
            x6 = _add_rn(x6, y6)
            x7 = _add_rn(x7, y7)
        return x0, x1, x2, x3, x4, x5, x6, x7

    def _load_q_chunk_8(q_addr_i64, q_scale, prescaled):
        q0, q1, q2, q3 = _ar_ld_global_nc_v4_f32(q_addr_i64)
        q4, q5, q6, q7 = _ar_ld_global_nc_v4_f32(q_addr_i64 + Int64(16))
        if cutlass.const_expr(not prescaled):
            q0 = _mul_rn(q0, q_scale)
            q1 = _mul_rn(q1, q_scale)
            q2 = _mul_rn(q2, q_scale)
            q3 = _mul_rn(q3, q_scale)
            q4 = _mul_rn(q4, q_scale)
            q5 = _mul_rn(q5, q_scale)
            q6 = _mul_rn(q6, q_scale)
            q7 = _mul_rn(q7, q_scale)
        return q0, q1, q2, q3, q4, q5, q6, q7

    def _load_nw_chunk_8(nw_addr_i64, nw_is_fp32):
        if cutlass.const_expr(nw_is_fp32):
            w0, w1, w2, w3 = _ar_ld_global_nc_v4_f32(nw_addr_i64)
            w4, w5, w6, w7 = _ar_ld_global_nc_v4_f32(nw_addr_i64 + Int64(16))
            return w0, w1, w2, w3, w4, w5, w6, w7
        u0, u1, u2, u3 = _ar_ld_global_nc_v4_u32(nw_addr_i64)
        return _unpack8(u0, u1, u2, u3)

    def _reduce_w6_vec(row_base_u32):
        """Vectorized 3-LDS sum of 6 warp partials (for Q=1 6-warp warp-replicated scalar reduce)."""
        v0, v1, v2, v3 = ld_shared_v4_f32(row_base_u32)
        v4 = ld_shared_f32(row_base_u32 + Uint32(16))
        v5 = ld_shared_f32(row_base_u32 + Uint32(20))
        return ((v0 + v1) + (v2 + v3)) + (v4 + v5)

    def _reduce_5slice_from_smem(row_base_u32):
        """Bit-exact 5-slice (4x1024 + 512) ordered reduction over 18 warp-chunk partials (16B vectorized)."""
        z = Float32(0.0)
        a0, a1, a2, a3 = ld_shared_v4_f32(row_base_u32 + Uint32(0))
        b0, b1, b2, b3 = ld_shared_v4_f32(row_base_u32 + Uint32(16))
        c0, c1, c2, c3 = ld_shared_v4_f32(row_base_u32 + Uint32(32))
        d0, d1, d2, d3 = ld_shared_v4_f32(row_base_u32 + Uint32(48))
        e0 = ld_shared_f32(row_base_u32 + Uint32(64))
        e1 = ld_shared_f32(row_base_u32 + Uint32(68))
        s0 = _add_rn(_add_rn(a0, a2), _add_rn(a1, a3))
        s1 = _add_rn(_add_rn(b0, b2), _add_rn(b1, b3))
        s2 = _add_rn(_add_rn(c0, c2), _add_rn(c1, c3))
        s3 = _add_rn(_add_rn(d0, d2), _add_rn(d1, d3))
        s4 = _add_rn(_add_rn(e0, z), _add_rn(e1, z))
        return _add_rn(_add_rn(_add_rn(_add_rn(s0, s1), s2), s3), s4)

    def _reduce_18w_vec(row_base_u32):
        """Vectorized 6-LDS sum of 18 warp partials (for backward warp-0 scalar reduce)."""
        a0, a1, a2, a3 = ld_shared_v4_f32(row_base_u32 + Uint32(0))
        b0, b1, b2, b3 = ld_shared_v4_f32(row_base_u32 + Uint32(16))
        c0, c1, c2, c3 = ld_shared_v4_f32(row_base_u32 + Uint32(32))
        d0, d1, d2, d3 = ld_shared_v4_f32(row_base_u32 + Uint32(48))
        e0 = ld_shared_f32(row_base_u32 + Uint32(64))
        e1 = ld_shared_f32(row_base_u32 + Uint32(68))
        s0 = (a0 + a1) + (a2 + a3)
        s1 = (b0 + b1) + (b2 + b3)
        s2 = (c0 + c1) + (c2 + c3)
        s3 = (d0 + d1) + (d2 + d3)
        return ((s0 + s1) + (s2 + s3)) + (e0 + e1)

    def _softmax_n_smem_exact(
        scalar_smem,
        q_lane_i32,
        n_sources,
        normalize,
        *,
        store_lpc: bool,
    ):
        """Bit-exact ascending softmax computed in-place in scalar_smem (3 live regs instead of 48!).

        Reads rs[0..N-1] at scalar_smem+0 and dt[q, 0..N-1] at scalar_smem+64.
        Writes:
          - if store_lpc=False (Fwd): cs[q, 0..N-1] at scalar_smem+192 (using +320 as temp l/e)
          - if store_lpc=True  (Bwd): ls at +192, ps at +320, cs at +448 (using +64 as temp e)
        """
        q_base = q_lane_i32 * Int32(n_sources)
        l_off_base = Uint32(192) if cutlass.const_expr(store_lpc) else Uint32(320)
        e_off_base = Uint32(64) if cutlass.const_expr(store_lpc) else Uint32(320)
        c_off_base = Uint32(448) if cutlass.const_expr(store_lpc) else Uint32(192)

        # Pass A: l_n = dt_n * r_n, max_l = max(l_0..l_{N-1})
        r0 = ld_shared_f32(scalar_smem + Uint32(0))
        dt0 = ld_shared_f32(scalar_smem + Uint32(64) + Uint32(q_base * Int32(4)))
        l0 = _mul_rn(dt0, r0)
        st_shared_f32(scalar_smem + l_off_base + Uint32(q_base * Int32(4)), l0)
        max_l = l0
        for n in range(1, n_sources):
            idx_b = Uint32((q_base + Int32(n)) * Int32(4))
            rn = ld_shared_f32(scalar_smem + Uint32(n * 4))
            dtn = ld_shared_f32(scalar_smem + Uint32(64) + idx_b)
            ln = _mul_rn(dtn, rn)
            st_shared_f32(scalar_smem + l_off_base + idx_b, ln)
            max_l = _max_f32(max_l, ln)

        # Pass B: e_n = __nv_expf(l_n - max_l), sum_e = sum(e_0..e_{N-1})
        l0_r = ld_shared_f32(scalar_smem + l_off_base + Uint32(q_base * Int32(4)))
        e0 = _nv_expf_triton(_sub_rn(l0_r, max_l))
        st_shared_f32(scalar_smem + e_off_base + Uint32(q_base * Int32(4)), e0)
        sum_e = e0
        for n in range(1, n_sources):
            idx_b = Uint32((q_base + Int32(n)) * Int32(4))
            ln_r = ld_shared_f32(scalar_smem + l_off_base + idx_b)
            en = _nv_expf_triton(_sub_rn(ln_r, max_l))
            st_shared_f32(scalar_smem + e_off_base + idx_b, en)
            sum_e = _add_rn(sum_e, en)

        # Pass C: inv_sum = 1/sum_e, ps = e*inv_sum, cs = (e*r)*inv_sum if normalize else ps
        inv_sum = _div_rn_f32(Float32(1.0), sum_e)
        for n in range(n_sources):
            idx_b = Uint32((q_base + Int32(n)) * Int32(4))
            en = ld_shared_f32(scalar_smem + e_off_base + idx_b)
            pn = _mul_rn(en, inv_sum)
            if cutlass.const_expr(store_lpc):
                st_shared_f32(scalar_smem + Uint32(320) + idx_b, pn)
            if cutlass.const_expr(normalize):
                rn = ld_shared_f32(scalar_smem + Uint32(n * 4))
                cn = _mul_rn(_mul_rn(en, rn), inv_sum)
            else:
                cn = pn
            st_shared_f32(scalar_smem + c_off_base + idx_b, cn)

    def _pick_ptr(s0, s1, s2, s3, s4, s5, s6, s7, s8, idx):
        ptrs = (s0, s1, s2, s3, s4, s5, s6, s7, s8)
        return ptrs[idx]

    class _Sm100AttnRes4608Fwd:
        """SM100 CuTe 9-warp strided-leaf 0-ULP Block AttnRes + Fused RMSNorm (D=4608).

        9 warps (288 threads) = 18 half-warps (16 lanes/chunk). Each sublane `j` owns
        leaf `j` (`off_lo`) and leaf `j+16` (`off_hi`) and folds `_add_rn(lo, hi)` in
        registers before a 4-step `_subwarp16_sum_exact` butterfly (2.5x fewer SHFLs,
        bitwise-identical 5-slice 1024-wide tree). `grid=(num_tokens, 1, 1)` saturates
        B200 HBM3e via L2 source reuse with zero `src_smem`:
        - Q=1: caches Q0 in 16 regs (freed before Pass 2) -> up to 71.2% HBM3e.
        - Q=3, N<=2: caches Q0..2 in 48 regs -> reuses for M0..2 -> zero mlo_smem, 1 Pass-2 S read.
        - Q=3, 3<=N<=5 & apply_norm: 27 KiB bank-free mlo_smem -> single Pass-2 S read & 1 barrier.
        - Q=3, N>=6 or not apply_norm: zero-mlo_smem sequential-q Pass 2 -> high CTA occupancy.
        """

        def __init__(
            self,
            n_sources: int,
            num_q: int,
            has_addend: bool,
            normalize: bool,
            apply_norm: bool,
            query_prescaled: bool,
            nw_is_fp32: bool,
        ):
            self.n_sources = int(n_sources)
            self.num_q = int(num_q)
            self.has_addend = bool(has_addend)
            self.normalize = bool(normalize)
            self.apply_norm = bool(apply_norm)
            self.query_prescaled = bool(query_prescaled)
            self.nw_is_fp32 = bool(nw_is_fp32 and apply_norm)

        @cute.jit
        def __call__(
            self,
            mAnchor,
            s0, s1, s2, s3, s4, s5, s6, s7, s8,
            add_ptr,
            q_ptr,
            nw_ptr,
            out_ptr,
            num_tokens,
            eps,
            norm_eps,
            q_scale,
            stream,
        ):
            _ = mAnchor
            self.kernel(
                s0, s1, s2, s3, s4, s5, s6, s7, s8,
                add_ptr,
                q_ptr,
                nw_ptr,
                out_ptr,
                num_tokens,
                eps,
                norm_eps,
                q_scale,
            ).launch(
                grid=(num_tokens, 1, 1),
                block=(_ATTN_RES_CUTE_FWD_WARPS * 32, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            s0, s1, s2, s3, s4, s5, s6, s7, s8,
            add_ptr,
            q_ptr,
            nw_ptr,
            out_ptr,
            num_tokens,
            eps,
            norm_eps,
            q_scale,
        ):
            n_src = self.n_sources
            num_q = self.num_q
            use_q3_cache = (num_q == 3) and (n_src <= 2)
            use_q3_mlo = (num_q == 3) and (3 <= n_src <= 5) and self.apply_norm
            red_rows = n_src * (1 + num_q) + (num_q if self.apply_norm else 0)
            red_bytes = ((red_rows * _ATTN_RES_CUTE_FWD_RED_ROW_BYTES + 127) // 128) * 128
            mlo_bytes = (3 * 2304 * 4) if use_q3_mlo else 0  # 27,648 B bank-free
            smem_ptr = cute.arch.alloc_smem(cutlass.Uint8, red_bytes + 512 + mlo_bytes, alignment=128)
            red_smem = Uint32(smem_ptr.toint())
            scalar_smem = red_smem + Uint32(red_bytes)
            mlo_smem = scalar_smem + Uint32(512)

            t = Int64(cute.arch.block_idx()[0])
            t_len = Int64(num_tokens)
            tid = Int32(cute.arch.thread_idx()[0])
            wid = tid >> Int32(5)
            lane = tid & Int32(31)
            sublane = lane & Int32(15)
            chunk_id = wid * Int32(2) + (lane >> Int32(4))

            off_lo_b = Int64(chunk_id * Int32(512) + sublane * Int32(16))
            off_hi_b = off_lo_b + Int64(256)
            off_lo_f = off_lo_b * Int64(2)
            off_hi_f = off_hi_b * Int64(2)
            row_base = t * Int64(_ATTN_RES_CUTE_ROW_BYTES)
            add_row = add_ptr + row_base
            inv_d = Float32(1.0 / float(INKLING2_ATTN_RES_HIDDEN_SIZE))
            d_f32 = Float32(float(INKLING2_ATTN_RES_HIDDEN_SIZE))
            nw_eb = Int64(4) if cutlass.const_expr(self.nw_is_fp32) else Int64(2)
            nw_lo_off = (off_lo_b >> Int64(1)) * nw_eb
            nw_hi_off = (off_hi_b >> Int64(1)) * nw_eb
            chunk_off_u32 = Uint32(chunk_id * Int32(4))
            z = Float32(0.0)

            # Pass 1: exact 0-ULP strided-leaf reductions.
            if cutlass.const_expr(num_q == 1):
                q0_lo = _load_q_chunk_8(q_ptr + off_lo_f, q_scale, self.query_prescaled)
                q0_hi = _load_q_chunk_8(q_ptr + off_hi_f, q_scale, self.query_prescaled)
                for k in cutlass.range_constexpr(n_src):
                    sp = _pick_ptr(s0, s1, s2, s3, s4, s5, s6, s7, s8, k) + row_base
                    is_last_add = self.has_addend and (k == n_src - 1)
                    xlo = _load_src_global_8(sp, add_row, off_lo_b, is_last_add)
                    ss_lo = _leaf8_prod_sum(*xlo, *xlo)
                    dlo0 = _leaf8_prod_sum(*q0_lo, *xlo)
                    xhi = _load_src_global_8(sp, add_row, off_hi_b, is_last_add)
                    ss_hi = _leaf8_prod_sum(*xhi, *xhi)
                    dhi0 = _leaf8_prod_sum(*q0_hi, *xhi)
                    ss_c = _subwarp16_sum_exact(_add_rn(ss_lo, ss_hi))
                    dt_c = _subwarp16_sum_exact(_add_rn(dlo0, dhi0))
                    if sublane == Int32(0):
                        st_shared_f32(red_smem + Uint32(k * _ATTN_RES_CUTE_FWD_RED_ROW_BYTES) + chunk_off_u32, ss_c)
                        st_shared_f32(
                            red_smem + Uint32((n_src + k) * _ATTN_RES_CUTE_FWD_RED_ROW_BYTES) + chunk_off_u32,
                            dt_c,
                        )
            elif cutlass.const_expr(use_q3_cache):
                q0_lo = _load_q_chunk_8(q_ptr + off_lo_f, q_scale, self.query_prescaled)
                q1_lo = _load_q_chunk_8(
                    q_ptr + Int64(INKLING2_ATTN_RES_HIDDEN_SIZE * 4) + off_lo_f, q_scale, self.query_prescaled
                )
                q2_lo = _load_q_chunk_8(
                    q_ptr + Int64(2 * INKLING2_ATTN_RES_HIDDEN_SIZE * 4) + off_lo_f, q_scale, self.query_prescaled
                )
                q0_hi = _load_q_chunk_8(q_ptr + off_hi_f, q_scale, self.query_prescaled)
                q1_hi = _load_q_chunk_8(
                    q_ptr + Int64(INKLING2_ATTN_RES_HIDDEN_SIZE * 4) + off_hi_f, q_scale, self.query_prescaled
                )
                q2_hi = _load_q_chunk_8(
                    q_ptr + Int64(2 * INKLING2_ATTN_RES_HIDDEN_SIZE * 4) + off_hi_f, q_scale, self.query_prescaled
                )
                for k in cutlass.range_constexpr(n_src):
                    sp = _pick_ptr(s0, s1, s2, s3, s4, s5, s6, s7, s8, k) + row_base
                    is_last_add = self.has_addend and (k == n_src - 1)
                    xlo = _load_src_global_8(sp, add_row, off_lo_b, is_last_add)
                    ss_lo = _leaf8_prod_sum(*xlo, *xlo)
                    dlo0 = _leaf8_prod_sum(*q0_lo, *xlo)
                    dlo1 = _leaf8_prod_sum(*q1_lo, *xlo)
                    dlo2 = _leaf8_prod_sum(*q2_lo, *xlo)
                    xhi = _load_src_global_8(sp, add_row, off_hi_b, is_last_add)
                    ss_hi = _leaf8_prod_sum(*xhi, *xhi)
                    dhi0 = _leaf8_prod_sum(*q0_hi, *xhi)
                    dhi1 = _leaf8_prod_sum(*q1_hi, *xhi)
                    dhi2 = _leaf8_prod_sum(*q2_hi, *xhi)
                    ss_c = _subwarp16_sum_exact(_add_rn(ss_lo, ss_hi))
                    dt0 = _subwarp16_sum_exact(_add_rn(dlo0, dhi0))
                    dt1 = _subwarp16_sum_exact(_add_rn(dlo1, dhi1))
                    dt2 = _subwarp16_sum_exact(_add_rn(dlo2, dhi2))
                    if sublane == Int32(0):
                        st_shared_f32(red_smem + Uint32(k * _ATTN_RES_CUTE_FWD_RED_ROW_BYTES) + chunk_off_u32, ss_c)
                        st_shared_f32(
                            red_smem + Uint32((n_src + k) * _ATTN_RES_CUTE_FWD_RED_ROW_BYTES) + chunk_off_u32, dt0
                        )
                        st_shared_f32(
                            red_smem + Uint32((2 * n_src + k) * _ATTN_RES_CUTE_FWD_RED_ROW_BYTES) + chunk_off_u32, dt1
                        )
                        st_shared_f32(
                            red_smem + Uint32((3 * n_src + k) * _ATTN_RES_CUTE_FWD_RED_ROW_BYTES) + chunk_off_u32, dt2
                        )
            else:
                for k in cutlass.range_constexpr(n_src):
                    sp = _pick_ptr(s0, s1, s2, s3, s4, s5, s6, s7, s8, k) + row_base
                    is_last_add = self.has_addend and (k == n_src - 1)
                    xlo = _load_src_global_8(sp, add_row, off_lo_b, is_last_add)
                    ss_lo = _leaf8_prod_sum(*xlo, *xlo)
                    dlo0 = _leaf8_prod_sum(*_load_q_chunk_8(q_ptr + off_lo_f, q_scale, self.query_prescaled), *xlo)
                    dlo1 = _leaf8_prod_sum(
                        *_load_q_chunk_8(
                            q_ptr + Int64(INKLING2_ATTN_RES_HIDDEN_SIZE * 4) + off_lo_f, q_scale, self.query_prescaled
                        ),
                        *xlo,
                    )
                    dlo2 = _leaf8_prod_sum(
                        *_load_q_chunk_8(
                            q_ptr + Int64(2 * INKLING2_ATTN_RES_HIDDEN_SIZE * 4) + off_lo_f,
                            q_scale,
                            self.query_prescaled,
                        ),
                        *xlo,
                    )
                    xhi = _load_src_global_8(sp, add_row, off_hi_b, is_last_add)
                    ss_hi = _leaf8_prod_sum(*xhi, *xhi)
                    dhi0 = _leaf8_prod_sum(*_load_q_chunk_8(q_ptr + off_hi_f, q_scale, self.query_prescaled), *xhi)
                    dhi1 = _leaf8_prod_sum(
                        *_load_q_chunk_8(
                            q_ptr + Int64(INKLING2_ATTN_RES_HIDDEN_SIZE * 4) + off_hi_f, q_scale, self.query_prescaled
                        ),
                        *xhi,
                    )
                    dhi2 = _leaf8_prod_sum(
                        *_load_q_chunk_8(
                            q_ptr + Int64(2 * INKLING2_ATTN_RES_HIDDEN_SIZE * 4) + off_hi_f,
                            q_scale,
                            self.query_prescaled,
                        ),
                        *xhi,
                    )
                    ss_c = _subwarp16_sum_exact(_add_rn(ss_lo, ss_hi))
                    dt0 = _subwarp16_sum_exact(_add_rn(dlo0, dhi0))
                    dt1 = _subwarp16_sum_exact(_add_rn(dlo1, dhi1))
                    dt2 = _subwarp16_sum_exact(_add_rn(dlo2, dhi2))
                    if sublane == Int32(0):
                        st_shared_f32(red_smem + Uint32(k * _ATTN_RES_CUTE_FWD_RED_ROW_BYTES) + chunk_off_u32, ss_c)
                        st_shared_f32(
                            red_smem + Uint32((n_src + k) * _ATTN_RES_CUTE_FWD_RED_ROW_BYTES) + chunk_off_u32, dt0
                        )
                        st_shared_f32(
                            red_smem + Uint32((2 * n_src + k) * _ATTN_RES_CUTE_FWD_RED_ROW_BYTES) + chunk_off_u32, dt1
                        )
                        st_shared_f32(
                            red_smem + Uint32((3 * n_src + k) * _ATTN_RES_CUTE_FWD_RED_ROW_BYTES) + chunk_off_u32, dt2
                        )

            cute.arch.barrier()
            if wid == Int32(0):
                if lane < Int32(n_src):
                    ss_val = _reduce_5slice_from_smem(
                        red_smem + Uint32(lane * Int32(_ATTN_RES_CUTE_FWD_RED_ROW_BYTES))
                    )
                    st_shared_f32(
                        scalar_smem + Uint32(lane * Int32(4)),
                        _rsqrt_approx_noftz(_fma_rn(ss_val, inv_d, eps)),
                    )
                if lane < Int32(num_q * n_src):
                    dt_val = _reduce_5slice_from_smem(
                        red_smem + Uint32((Int32(n_src) + lane) * Int32(_ATTN_RES_CUTE_FWD_RED_ROW_BYTES))
                    )
                    st_shared_f32(scalar_smem + Uint32(64) + Uint32(lane * Int32(4)), dt_val)
                _syncwarp()
                if lane < Int32(num_q):
                    _softmax_n_smem_exact(scalar_smem, lane, n_src, self.normalize, store_lpc=False)
            cute.arch.barrier()

            # Pass 2: exact 0-ULP ascending FMA mix + optional fused RMSNorm.
            if cutlass.const_expr(num_q == 1):
                ml = [z, z, z, z, z, z, z, z]
                mh = [z, z, z, z, z, z, z, z]
                for k in cutlass.range_constexpr(n_src):
                    sp = _pick_ptr(s0, s1, s2, s3, s4, s5, s6, s7, s8, k) + row_base
                    is_last_add = self.has_addend and (k == n_src - 1)
                    ck = ld_shared_f32(scalar_smem + Uint32(192 + k * 4))
                    xl = _load_src_global_8(sp, add_row, off_lo_b, is_last_add)
                    ml = [_fma_rn(ck, xl[i], ml[i]) for i in range(8)]
                    xh = _load_src_global_8(sp, add_row, off_hi_b, is_last_add)
                    mh = [_fma_rn(ck, xh[i], mh[i]) for i in range(8)]
                if cutlass.const_expr(self.apply_norm):
                    msq_row = red_smem + Uint32(n_src * 2 * _ATTN_RES_CUTE_FWD_RED_ROW_BYTES)
                    msq_c = _subwarp16_sum_exact(_add_rn(_leaf8_prod_sum(*ml, *ml), _leaf8_prod_sum(*mh, *mh)))
                    if sublane == Int32(0):
                        st_shared_f32(msq_row + chunk_off_u32, msq_c)
                    cute.arch.barrier()
                    rstd = _rsqrt_approx_noftz(_add_rn(_div_rn_f32(_reduce_5slice_from_smem(msq_row), d_f32), norm_eps))
                    outb = out_ptr + row_base
                    wl = _load_nw_chunk_8(nw_ptr + nw_lo_off, self.nw_is_fp32)
                    st_global_cs_v4_u32(
                        outb + off_lo_b, *_pack8(*(_mul_rn(_mul_rn(ml[i], rstd), wl[i]) for i in range(8)))
                    )
                    wh = _load_nw_chunk_8(nw_ptr + nw_hi_off, self.nw_is_fp32)
                    st_global_cs_v4_u32(
                        outb + off_hi_b, *_pack8(*(_mul_rn(_mul_rn(mh[i], rstd), wh[i]) for i in range(8)))
                    )
                else:
                    outb = out_ptr + t * Int64(INKLING2_ATTN_RES_HIDDEN_SIZE * 4)
                    st_global_cs_v4_f32(outb + off_lo_f, ml[0], ml[1], ml[2], ml[3])
                    st_global_cs_v4_f32(outb + off_lo_f + Int64(16), ml[4], ml[5], ml[6], ml[7])
                    st_global_cs_v4_f32(outb + off_hi_f, mh[0], mh[1], mh[2], mh[3])
                    st_global_cs_v4_f32(outb + off_hi_f + Int64(16), mh[4], mh[5], mh[6], mh[7])
            elif cutlass.const_expr(use_q3_cache):
                m0l = [z, z, z, z, z, z, z, z]; m1l = [z, z, z, z, z, z, z, z]; m2l = [z, z, z, z, z, z, z, z]
                m0h = [z, z, z, z, z, z, z, z]; m1h = [z, z, z, z, z, z, z, z]; m2h = [z, z, z, z, z, z, z, z]
                for k in cutlass.range_constexpr(n_src):
                    sp = _pick_ptr(s0, s1, s2, s3, s4, s5, s6, s7, s8, k) + row_base
                    is_last_add = self.has_addend and (k == n_src - 1)
                    c0 = ld_shared_f32(scalar_smem + Uint32(192 + k * 4))
                    c1 = ld_shared_f32(scalar_smem + Uint32(192 + (n_src + k) * 4))
                    c2 = ld_shared_f32(scalar_smem + Uint32(192 + (2 * n_src + k) * 4))
                    xl = _load_src_global_8(sp, add_row, off_lo_b, is_last_add)
                    m0l = [_fma_rn(c0, xl[i], m0l[i]) for i in range(8)]
                    m1l = [_fma_rn(c1, xl[i], m1l[i]) for i in range(8)]
                    m2l = [_fma_rn(c2, xl[i], m2l[i]) for i in range(8)]
                    xh = _load_src_global_8(sp, add_row, off_hi_b, is_last_add)
                    m0h = [_fma_rn(c0, xh[i], m0h[i]) for i in range(8)]
                    m1h = [_fma_rn(c1, xh[i], m1h[i]) for i in range(8)]
                    m2h = [_fma_rn(c2, xh[i], m2h[i]) for i in range(8)]
                if cutlass.const_expr(self.apply_norm):
                    base_msq = red_smem + Uint32(n_src * 4 * _ATTN_RES_CUTE_FWD_RED_ROW_BYTES)
                    msq0 = _subwarp16_sum_exact(_add_rn(_leaf8_prod_sum(*m0l, *m0l), _leaf8_prod_sum(*m0h, *m0h)))
                    msq1 = _subwarp16_sum_exact(_add_rn(_leaf8_prod_sum(*m1l, *m1l), _leaf8_prod_sum(*m1h, *m1h)))
                    msq2 = _subwarp16_sum_exact(_add_rn(_leaf8_prod_sum(*m2l, *m2l), _leaf8_prod_sum(*m2h, *m2h)))
                    if sublane == Int32(0):
                        st_shared_f32(base_msq + chunk_off_u32, msq0)
                        st_shared_f32(base_msq + Uint32(_ATTN_RES_CUTE_FWD_RED_ROW_BYTES) + chunk_off_u32, msq1)
                        st_shared_f32(base_msq + Uint32(2 * _ATTN_RES_CUTE_FWD_RED_ROW_BYTES) + chunk_off_u32, msq2)
                    cute.arch.barrier()
                    for q in cutlass.range_constexpr(3):
                        rstd = _rsqrt_approx_noftz(
                            _add_rn(
                                _div_rn_f32(
                                    _reduce_5slice_from_smem(
                                        base_msq + Uint32(q * _ATTN_RES_CUTE_FWD_RED_ROW_BYTES)
                                    ),
                                    d_f32,
                                ),
                                norm_eps,
                            )
                        )
                        nwb = nw_ptr + Int64(q * INKLING2_ATTN_RES_HIDDEN_SIZE) * nw_eb
                        outb = out_ptr + (Int64(q) * t_len + t) * Int64(_ATTN_RES_CUTE_ROW_BYTES)
                        ml_q = m0l if cutlass.const_expr(q == 0) else (m1l if cutlass.const_expr(q == 1) else m2l)
                        mh_q = m0h if cutlass.const_expr(q == 0) else (m1h if cutlass.const_expr(q == 1) else m2h)
                        wl = _load_nw_chunk_8(nwb + nw_lo_off, self.nw_is_fp32)
                        st_global_cs_v4_u32(
                            outb + off_lo_b, *_pack8(*(_mul_rn(_mul_rn(ml_q[i], rstd), wl[i]) for i in range(8)))
                        )
                        wh = _load_nw_chunk_8(nwb + nw_hi_off, self.nw_is_fp32)
                        st_global_cs_v4_u32(
                            outb + off_hi_b, *_pack8(*(_mul_rn(_mul_rn(mh_q[i], rstd), wh[i]) for i in range(8)))
                        )
                else:
                    for q in cutlass.range_constexpr(3):
                        outb = out_ptr + (Int64(q) * t_len + t) * Int64(INKLING2_ATTN_RES_HIDDEN_SIZE * 4)
                        ml_q = m0l if cutlass.const_expr(q == 0) else (m1l if cutlass.const_expr(q == 1) else m2l)
                        mh_q = m0h if cutlass.const_expr(q == 0) else (m1h if cutlass.const_expr(q == 1) else m2h)
                        st_global_cs_v4_f32(outb + off_lo_f, ml_q[0], ml_q[1], ml_q[2], ml_q[3])
                        st_global_cs_v4_f32(outb + off_lo_f + Int64(16), ml_q[4], ml_q[5], ml_q[6], ml_q[7])
                        st_global_cs_v4_f32(outb + off_hi_f, mh_q[0], mh_q[1], mh_q[2], mh_q[3])
                        st_global_cs_v4_f32(outb + off_hi_f + Int64(16), mh_q[4], mh_q[5], mh_q[6], mh_q[7])
            elif cutlass.const_expr(use_q3_mlo):
                t_mlo = Uint32(tid * Int32(32))
                m0 = [z, z, z, z, z, z, z, z]; m1 = [z, z, z, z, z, z, z, z]; m2 = [z, z, z, z, z, z, z, z]
                for k in cutlass.range_constexpr(n_src):
                    sp = _pick_ptr(s0, s1, s2, s3, s4, s5, s6, s7, s8, k) + row_base
                    is_last_add = self.has_addend and (k == n_src - 1)
                    xl = _load_src_global_8(sp, add_row, off_lo_b, is_last_add)
                    c0 = ld_shared_f32(scalar_smem + Uint32(192 + k * 4))
                    c1 = ld_shared_f32(scalar_smem + Uint32(192 + (n_src + k) * 4))
                    c2 = ld_shared_f32(scalar_smem + Uint32(192 + (2 * n_src + k) * 4))
                    m0 = [_fma_rn(c0, xl[i], m0[i]) for i in range(8)]
                    m1 = [_fma_rn(c1, xl[i], m1[i]) for i in range(8)]
                    m2 = [_fma_rn(c2, xl[i], m2[i]) for i in range(8)]
                msq0_lo = _leaf8_prod_sum(*m0, *m0)
                msq1_lo = _leaf8_prod_sum(*m1, *m1)
                msq2_lo = _leaf8_prod_sum(*m2, *m2)
                st_shared_v4_f32(mlo_smem + t_mlo, m0[0], m0[1], m0[2], m0[3])
                st_shared_v4_f32(mlo_smem + t_mlo + Uint32(16), m0[4], m0[5], m0[6], m0[7])
                st_shared_v4_f32(mlo_smem + Uint32(9216) + t_mlo, m1[0], m1[1], m1[2], m1[3])
                st_shared_v4_f32(mlo_smem + Uint32(9216) + t_mlo + Uint32(16), m1[4], m1[5], m1[6], m1[7])
                st_shared_v4_f32(mlo_smem + Uint32(18432) + t_mlo, m2[0], m2[1], m2[2], m2[3])
                st_shared_v4_f32(mlo_smem + Uint32(18432) + t_mlo + Uint32(16), m2[4], m2[5], m2[6], m2[7])

                m0 = [z, z, z, z, z, z, z, z]; m1 = [z, z, z, z, z, z, z, z]; m2 = [z, z, z, z, z, z, z, z]
                for k in cutlass.range_constexpr(n_src):
                    sp = _pick_ptr(s0, s1, s2, s3, s4, s5, s6, s7, s8, k) + row_base
                    is_last_add = self.has_addend and (k == n_src - 1)
                    xh = _load_src_global_8(sp, add_row, off_hi_b, is_last_add)
                    c0 = ld_shared_f32(scalar_smem + Uint32(192 + k * 4))
                    c1 = ld_shared_f32(scalar_smem + Uint32(192 + (n_src + k) * 4))
                    c2 = ld_shared_f32(scalar_smem + Uint32(192 + (2 * n_src + k) * 4))
                    m0 = [_fma_rn(c0, xh[i], m0[i]) for i in range(8)]
                    m1 = [_fma_rn(c1, xh[i], m1[i]) for i in range(8)]
                    m2 = [_fma_rn(c2, xh[i], m2[i]) for i in range(8)]
                base_msq = red_smem + Uint32(n_src * 4 * _ATTN_RES_CUTE_FWD_RED_ROW_BYTES)
                msq0 = _subwarp16_sum_exact(_add_rn(msq0_lo, _leaf8_prod_sum(*m0, *m0)))
                msq1 = _subwarp16_sum_exact(_add_rn(msq1_lo, _leaf8_prod_sum(*m1, *m1)))
                msq2 = _subwarp16_sum_exact(_add_rn(msq2_lo, _leaf8_prod_sum(*m2, *m2)))
                if sublane == Int32(0):
                    st_shared_f32(base_msq + chunk_off_u32, msq0)
                    st_shared_f32(base_msq + Uint32(_ATTN_RES_CUTE_FWD_RED_ROW_BYTES) + chunk_off_u32, msq1)
                    st_shared_f32(base_msq + Uint32(2 * _ATTN_RES_CUTE_FWD_RED_ROW_BYTES) + chunk_off_u32, msq2)
                cute.arch.barrier()
                for q in cutlass.range_constexpr(3):
                    rstd = _rsqrt_approx_noftz(
                        _add_rn(
                            _div_rn_f32(
                                _reduce_5slice_from_smem(base_msq + Uint32(q * _ATTN_RES_CUTE_FWD_RED_ROW_BYTES)),
                                d_f32,
                            ),
                            norm_eps,
                        )
                    )
                    nwb = nw_ptr + Int64(q * INKLING2_ATTN_RES_HIDDEN_SIZE) * nw_eb
                    outb = out_ptr + (Int64(q) * t_len + t) * Int64(_ATTN_RES_CUTE_ROW_BYTES)
                    mh_q = m0 if cutlass.const_expr(q == 0) else (m1 if cutlass.const_expr(q == 1) else m2)
                    wh = _load_nw_chunk_8(nwb + nw_hi_off, self.nw_is_fp32)
                    st_global_cs_v4_u32(
                        outb + off_hi_b, *_pack8(*(_mul_rn(_mul_rn(mh_q[i], rstd), wh[i]) for i in range(8)))
                    )
                    mla = ld_shared_v4_f32(mlo_smem + Uint32(q * 9216) + t_mlo)
                    mlb = ld_shared_v4_f32(mlo_smem + Uint32(q * 9216) + t_mlo + Uint32(16))
                    wl = _load_nw_chunk_8(nwb + nw_lo_off, self.nw_is_fp32)
                    st_global_cs_v4_u32(
                        outb + off_lo_b,
                        *_pack8(
                            _mul_rn(_mul_rn(mla[0], rstd), wl[0]), _mul_rn(_mul_rn(mla[1], rstd), wl[1]),
                            _mul_rn(_mul_rn(mla[2], rstd), wl[2]), _mul_rn(_mul_rn(mla[3], rstd), wl[3]),
                            _mul_rn(_mul_rn(mlb[0], rstd), wl[4]), _mul_rn(_mul_rn(mlb[1], rstd), wl[5]),
                            _mul_rn(_mul_rn(mlb[2], rstd), wl[6]), _mul_rn(_mul_rn(mlb[3], rstd), wl[7]),
                        ),
                    )
            else:
                # Zero-mlo_smem sequential-q Pass 2 (high CTA occupancy for Q=3 N>=6 or apply_norm=False).
                for q in cutlass.range_constexpr(3):
                    ml = [z, z, z, z, z, z, z, z]
                    mh = [z, z, z, z, z, z, z, z]
                    for k in cutlass.range_constexpr(n_src):
                        sp = _pick_ptr(s0, s1, s2, s3, s4, s5, s6, s7, s8, k) + row_base
                        is_last_add = self.has_addend and (k == n_src - 1)
                        cq = ld_shared_f32(scalar_smem + Uint32(192 + (q * n_src + k) * 4))
                        xl = _load_src_global_8(sp, add_row, off_lo_b, is_last_add)
                        ml = [_fma_rn(cq, xl[i], ml[i]) for i in range(8)]
                        xh = _load_src_global_8(sp, add_row, off_hi_b, is_last_add)
                        mh = [_fma_rn(cq, xh[i], mh[i]) for i in range(8)]
                    if cutlass.const_expr(self.apply_norm):
                        msq_row = red_smem + Uint32((n_src * 4 + q) * _ATTN_RES_CUTE_FWD_RED_ROW_BYTES)
                        msq_c = _subwarp16_sum_exact(_add_rn(_leaf8_prod_sum(*ml, *ml), _leaf8_prod_sum(*mh, *mh)))
                        if sublane == Int32(0):
                            st_shared_f32(msq_row + chunk_off_u32, msq_c)
                        cute.arch.barrier()
                        rstd = _rsqrt_approx_noftz(
                            _add_rn(_div_rn_f32(_reduce_5slice_from_smem(msq_row), d_f32), norm_eps)
                        )
                        nwb = nw_ptr + Int64(q * INKLING2_ATTN_RES_HIDDEN_SIZE) * nw_eb
                        outb = out_ptr + (Int64(q) * t_len + t) * Int64(_ATTN_RES_CUTE_ROW_BYTES)
                        wl = _load_nw_chunk_8(nwb + nw_lo_off, self.nw_is_fp32)
                        st_global_cs_v4_u32(
                            outb + off_lo_b, *_pack8(*(_mul_rn(_mul_rn(ml[i], rstd), wl[i]) for i in range(8)))
                        )
                        wh = _load_nw_chunk_8(nwb + nw_hi_off, self.nw_is_fp32)
                        st_global_cs_v4_u32(
                            outb + off_hi_b, *_pack8(*(_mul_rn(_mul_rn(mh[i], rstd), wh[i]) for i in range(8)))
                        )
                    else:
                        outb = out_ptr + (Int64(q) * t_len + t) * Int64(INKLING2_ATTN_RES_HIDDEN_SIZE * 4)
                        st_global_cs_v4_f32(outb + off_lo_f, ml[0], ml[1], ml[2], ml[3])
                        st_global_cs_v4_f32(outb + off_lo_f + Int64(16), ml[4], ml[5], ml[6], ml[7])
                        st_global_cs_v4_f32(outb + off_hi_f, mh[0], mh[1], mh[2], mh[3])
                        st_global_cs_v4_f32(outb + off_hi_f + Int64(16), mh[4], mh[5], mh[6], mh[7])

    class _Sm100AttnRes4608Bwd:
        """SM100 CuTe persistent AttnRes Backward + PDL Stage 2 (D=4608).

        - Q=1 (`stage1_q1_kernel`, 6 warps = 192 threads, 2 CTAs/SM for n_src_buf <= 9):
          167 regs (<= 168 reg limit -> 0 spills!), bank-free 18 KiB `dw_smem`, `ptr_smem`,
          cached BF16x2 `Q`, 4-barrier warp-replicated scalar math (0 `wid==0` stalls), and
          fused Pass 2b+3 (0 `mu` unpacks). Double-buffers `src_smem` for `n_src_buf <= 2`,
          single-buffers with per-source `cp.async` pipelining for `n_src_buf >= 3` -> up to 67.5% HBM3e.
        - Q=3 (`stage1_q3_kernel`, 18 warps = 576 threads, 1 CTA/SM):
          bank-free `dw_smem` (54 KiB) + `dq2_smem` (18 KiB) + `gout_q3_smem` (27 KiB),
          double-buffered `src_smem` for `n_src_buf <= 5` and single-buffered for `n_src_buf >= 6`.
        """

        def __init__(
            self,
            n_sources: int,
            num_q: int,
            has_addend: bool,
            normalize: bool,
            apply_norm: bool,
            query_prescaled: bool,
            nw_is_fp32: bool,
            dw_is_fp32: bool,
        ):
            self.n_sources = int(n_sources)
            self.num_q = int(num_q)
            self.has_addend = bool(has_addend)
            self.normalize = bool(normalize)
            self.apply_norm = bool(apply_norm)
            self.query_prescaled = bool(query_prescaled)
            self.nw_is_fp32 = bool(nw_is_fp32 and apply_norm)
            self.dw_is_fp32 = bool(dw_is_fp32 and apply_norm)

        @cute.jit
        def __call__(
            self,
            mAnchor,
            s0, s1, s2, s3, s4, s5, s6, s7, s8,
            add_ptr,
            q_ptr,
            nw_ptr,
            g_ptr,
            dx0, dx1, dx2, dx3, dx4, dx5, dx6, dx7, dx8,
            dq_part_ptr,
            dw_part_ptr,
            dq_out_ptr,
            dw_out_ptr,
            num_tokens,
            groups,
            eps,
            norm_eps,
            q_scale,
            need_dx_mask,
            need_dq,
            need_dw,
            stream,
        ):
            _ = mAnchor
            if cutlass.const_expr(self.num_q == 1):
                self.stage1_q1_kernel(
                    s0, s1, s2, s3, s4, s5, s6, s7, s8,
                    add_ptr,
                    q_ptr,
                    nw_ptr,
                    g_ptr,
                    dx0, dx1, dx2, dx3, dx4, dx5, dx6, dx7, dx8,
                    dq_part_ptr,
                    dw_part_ptr,
                    num_tokens,
                    groups,
                    eps,
                    norm_eps,
                    q_scale,
                    need_dx_mask,
                    need_dq,
                    need_dw,
                ).launch(
                    grid=(groups, 1, 1),
                    block=(_ATTN_RES_CUTE_BWD_Q1_WARPS * 32, 1, 1),
                    stream=stream,
                )
            else:
                self.stage1_q3_kernel(
                    s0, s1, s2, s3, s4, s5, s6, s7, s8,
                    add_ptr,
                    q_ptr,
                    nw_ptr,
                    g_ptr,
                    dx0, dx1, dx2, dx3, dx4, dx5, dx6, dx7, dx8,
                    dq_part_ptr,
                    dw_part_ptr,
                    num_tokens,
                    groups,
                    eps,
                    norm_eps,
                    q_scale,
                    need_dx_mask,
                    need_dq,
                    need_dw,
                ).launch(
                    grid=(groups, 1, 1),
                    block=(_ATTN_RES_CUTE_BWD_Q3_WARPS * 32, 1, 1),
                    stream=stream,
                )
            self.stage2_kernel(
                dq_part_ptr,
                dw_part_ptr,
                dq_out_ptr,
                dw_out_ptr,
                groups,
                need_dq,
                need_dw,
            ).launch(
                grid=(self.num_q * (INKLING2_ATTN_RES_HIDDEN_SIZE // 32), 1, 1),
                block=(_ATTN_RES_CUTE_S2_WARPS * 32, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def stage1_q1_kernel(
            self,
            s0, s1, s2, s3, s4, s5, s6, s7, s8,
            add_ptr,
            q_ptr,
            nw_ptr,
            g_ptr,
            dx0, dx1, dx2, dx3, dx4, dx5, dx6, dx7, dx8,
            dq_part_ptr,
            dw_part_ptr,
            num_tokens,
            groups,
            eps,
            norm_eps,
            q_scale,
            need_dx_mask,
            need_dq,
            need_dw,
        ):
            n_src = self.n_sources
            n_src_buf = n_src + (1 if self.has_addend else 0)
            double_buf = n_src_buf <= 2
            buf_bytes = n_src_buf * _ATTN_RES_CUTE_ROW_BYTES
            src_bytes = (2 * buf_bytes) if double_buf else buf_bytes
            gout_bytes = _ATTN_RES_CUTE_ROW_BYTES
            dw_bytes = (INKLING2_ATTN_RES_HIDDEN_SIZE * 4) if self.apply_norm else 0
            red_rows = max(n_src * 2, 2)
            red_bytes = ((red_rows * _ATTN_RES_CUTE_BWD_Q1_RED_ROW_BYTES + 127) // 128) * 128
            smem_ptr = cute.arch.alloc_smem(
                cutlass.Uint8, src_bytes + gout_bytes + dw_bytes + red_bytes + 256, alignment=128
            )
            src_smem0 = Uint32(smem_ptr.toint())
            gout_smem = src_smem0 + Uint32(src_bytes)
            dw_smem = gout_smem + Uint32(gout_bytes)
            red_smem = dw_smem + Uint32(dw_bytes)
            ptr_smem = red_smem + Uint32(red_bytes)

            bidx = Int64(cute.arch.block_idx()[0])
            t_len = Int64(num_tokens)
            g_cnt = Int64(groups)
            tid = Int32(cute.arch.thread_idx()[0])
            wid = tid >> Int32(5)
            lane = tid & Int32(31)
            wid_off = Uint32(wid * Int32(4))
            z = Float32(0.0)
            z0 = Uint32(0)
            cute.arch.griddepcontrol_wait()

            if tid == Int32(0):
                _ar_st_shared_i64(ptr_smem + Uint32(0), s0)
                _ar_st_shared_i64(ptr_smem + Uint32(8), s1)
                _ar_st_shared_i64(ptr_smem + Uint32(16), s2)
                _ar_st_shared_i64(ptr_smem + Uint32(24), s3)
                _ar_st_shared_i64(ptr_smem + Uint32(32), s4)
                _ar_st_shared_i64(ptr_smem + Uint32(40), s5)
                _ar_st_shared_i64(ptr_smem + Uint32(48), s6)
                _ar_st_shared_i64(ptr_smem + Uint32(56), s7)
                _ar_st_shared_i64(ptr_smem + Uint32(64), s8)
                _ar_st_shared_i64(ptr_smem + Uint32(72), add_ptr)
                _ar_st_shared_i64(ptr_smem + Uint32(80), dx0)
                _ar_st_shared_i64(ptr_smem + Uint32(88), dx1)
                _ar_st_shared_i64(ptr_smem + Uint32(96), dx2)
                _ar_st_shared_i64(ptr_smem + Uint32(104), dx3)
                _ar_st_shared_i64(ptr_smem + Uint32(112), dx4)
                _ar_st_shared_i64(ptr_smem + Uint32(120), dx5)
                _ar_st_shared_i64(ptr_smem + Uint32(128), dx6)
                _ar_st_shared_i64(ptr_smem + Uint32(136), dx7)
                _ar_st_shared_i64(ptr_smem + Uint32(144), dx8)
                _ar_st_shared_i64(ptr_smem + Uint32(152), Int64(need_dx_mask))
                _ar_st_shared_i64(ptr_smem + Uint32(160), Int64(need_dq))
                _ar_st_shared_i64(ptr_smem + Uint32(168), Int64(need_dw))
                st_shared_f32(ptr_smem + Uint32(176), q_scale)
            if cutlass.const_expr(self.apply_norm):
                for ci in cutlass.range_constexpr(3):
                    ch_z = wid * Int32(3) + Int32(ci)
                    bf_lo = Uint32(ch_z * Int32(1024) + lane * Int32(16))
                    st_shared_v4_f32(dw_smem + bf_lo, z, z, z, z)
                    st_shared_v4_f32(dw_smem + bf_lo + Uint32(512), z, z, z, z)
            cute.arch.barrier()

            qu_c = [(z0, z0, z0, z0) for _ in range(3)]
            q_sc_s = ld_shared_f32(ptr_smem + Uint32(176))
            for ci in cutlass.range_constexpr(3):
                ch_q = wid * Int32(3) + Int32(ci)
                of_q = Int64(ch_q * Int32(512) + lane * Int32(16)) * Int64(2)
                qu_c[ci] = _pack8(*_load_q_chunk_8(q_ptr + of_q, q_sc_s, self.query_prescaled))

            base_tok = t_len // g_cnt
            rem_tok = t_len % g_cnt
            t_start = bidx * base_tok + (bidx if bidx < rem_tok else rem_tok)
            t_end = t_start + base_tok + (Int64(1) if bidx < rem_tok else Int64(0))
            inv_d = Float32(1.0 / float(INKLING2_ATTN_RES_HIDDEN_SIZE))

            dq_acc = [[z, z, z, z, z, z, z, z] for _ in range(3)]
            ch = Int32(0)
            sp_g = Int64(0)
            s_row = Uint32(0)
            ob_i32 = Int32(0)
            nxt_src = Uint32(0)
            nxt_row_b = Int64(0)

            if cutlass.const_expr(double_buf):
                if t_start < t_end:
                    row0 = t_start * Int64(_ATTN_RES_CUTE_ROW_BYTES)
                    for k in cutlass.range_constexpr(n_src):
                        sp_g = _ar_ld_shared_i64(ptr_smem + Uint32(k * 8)) + row0
                        s_row = src_smem0 + Uint32(k * _ATTN_RES_CUTE_ROW_BYTES)
                        for ci in cutlass.range_constexpr(3):
                            ch = wid * Int32(3) + Int32(ci)
                            ob_i32 = ch * Int32(512) + lane * Int32(16)
                            cp_async_cg_256(s_row + Uint32(ob_i32), sp_g + Int64(ob_i32))
                            if cutlass.const_expr(self.has_addend and k == n_src - 1):
                                cp_async_cg_256(
                                    src_smem0 + Uint32(n_src * _ATTN_RES_CUTE_ROW_BYTES) + Uint32(ob_i32),
                                    _ar_ld_shared_i64(ptr_smem + Uint32(72)) + row0 + Int64(ob_i32),
                                )
                    cp_async_commit()

            buf = Int32(0)
            t = t_start
            while t < t_end:
                row_b = t * Int64(_ATTN_RES_CUTE_ROW_BYTES)
                cur_src = (
                    (src_smem0 + Uint32(buf * Int32(buf_bytes)))
                    if cutlass.const_expr(double_buf)
                    else src_smem0
                )
                cur_add = (cur_src + Uint32(n_src * _ATTN_RES_CUTE_ROW_BYTES)) if cutlass.const_expr(self.has_addend) else Uint32(0)
                nxt_buf = Int32(1) - buf
                t_next = t + Int64(1)

                if cutlass.const_expr(double_buf):
                    cp_async_wait_group(0)
                    gy_g = g_ptr + row_b
                    for ci in cutlass.range_constexpr(3):
                        ch = wid * Int32(3) + Int32(ci)
                        ob_i32 = ch * Int32(512) + lane * Int32(16)
                        cp_async_cg_256(gout_smem + Uint32(ob_i32), gy_g + Int64(ob_i32))
                    cp_async_commit()
                else:
                    for k in cutlass.range_constexpr(n_src):
                        sp_g = _ar_ld_shared_i64(ptr_smem + Uint32(k * 8)) + row_b
                        s_row = cur_src + Uint32(k * _ATTN_RES_CUTE_ROW_BYTES)
                        for ci in cutlass.range_constexpr(3):
                            ch = wid * Int32(3) + Int32(ci)
                            ob_i32 = ch * Int32(512) + lane * Int32(16)
                            cp_async_cg_256(s_row + Uint32(ob_i32), sp_g + Int64(ob_i32))
                            if cutlass.const_expr(self.has_addend and k == n_src - 1):
                                cp_async_cg_256(
                                    cur_add + Uint32(ob_i32),
                                    _ar_ld_shared_i64(ptr_smem + Uint32(72)) + row_b + Int64(ob_i32),
                                )
                        cp_async_commit()
                    gy_g = g_ptr + row_b
                    for ci in cutlass.range_constexpr(3):
                        ch = wid * Int32(3) + Int32(ci)
                        ob_i32 = ch * Int32(512) + lane * Int32(16)
                        cp_async_cg_256(gout_smem + Uint32(ob_i32), gy_g + Int64(ob_i32))
                    cp_async_commit()

                # Pass 1: unflipped k-outer -> minimal regs for BOTH DB (N<=2) and SB (N>=3: 62-67.5%!).
                for k in cutlass.range_constexpr(n_src):
                    if cutlass.const_expr(not double_buf):
                        cp_async_wait_group(n_src - k)
                    s_row = cur_src + Uint32(k * _ATTN_RES_CUTE_ROW_BYTES)
                    is_last_add = self.has_addend and (k == n_src - 1)
                    ss_a = z
                    dt_a = z
                    for ci in cutlass.range_constexpr(3):
                        ch = wid * Int32(3) + Int32(ci)
                        ob_u32 = Uint32(ch * Int32(512) + lane * Int32(16))
                        xv = _load_src_smem_8(s_row, cur_add, ob_u32, is_last_add)
                        qv = _unpack8(*qu_c[ci])
                        ss_a = ss_a + _dot8(*xv, *xv)
                        dt_a = dt_a + _dot8(*qv, *xv)
                    ss_w = _warp_sum_f32(ss_a)
                    dt_w = _warp_sum_f32(dt_a)
                    if lane == Int32(0):
                        st_shared_f32(red_smem + Uint32(k * _ATTN_RES_CUTE_BWD_Q1_RED_ROW_BYTES) + wid_off, ss_w)
                        st_shared_f32(
                            red_smem + Uint32((n_src + k) * _ATTN_RES_CUTE_BWD_Q1_RED_ROW_BYTES) + wid_off, dt_w
                        )

                cp_async_wait_group(0)
                cute.arch.barrier()  # BARRIER 1

                # Warp-replicated scalar math (all 6 warps in parallel -> 0 wid==0 stalls, no Barrier 2!).
                rk_l = z
                lk_l = z
                if lane < Int32(n_src):
                    s_tot = _reduce_w6_vec(red_smem + Uint32(lane * Int32(_ATTN_RES_CUTE_BWD_Q1_RED_ROW_BYTES)))
                    d_tot = _reduce_w6_vec(
                        red_smem + Uint32((Int32(n_src) + lane) * Int32(_ATTN_RES_CUTE_BWD_Q1_RED_ROW_BYTES))
                    )
                    rk_l = _rsqrt_approx_noftz(s_tot * inv_d + eps)
                    lk_l = d_tot * rk_l
                pk_l = _warp_softmax_from_logit(lk_l, lane, Int32(n_src))
                ck_l = (pk_l * rk_l) if cutlass.const_expr(self.normalize) else pk_l

                if cutlass.const_expr(double_buf):
                    if t_next < t_end:
                        nxt_src = src_smem0 + Uint32(nxt_buf * Int32(buf_bytes))
                        nxt_row_b = t_next * Int64(_ATTN_RES_CUTE_ROW_BYTES)
                        for k in cutlass.range_constexpr(n_src):
                            sp_g = _ar_ld_shared_i64(ptr_smem + Uint32(k * 8)) + nxt_row_b
                            s_row = nxt_src + Uint32(k * _ATTN_RES_CUTE_ROW_BYTES)
                            for ci in cutlass.range_constexpr(3):
                                ch = wid * Int32(3) + Int32(ci)
                                ob_i32 = ch * Int32(512) + lane * Int32(16)
                                cp_async_cg_256(s_row + Uint32(ob_i32), sp_g + Int64(ob_i32))
                                if cutlass.const_expr(self.has_addend and k == n_src - 1):
                                    cp_async_cg_256(
                                        nxt_src + Uint32(n_src * _ATTN_RES_CUTE_ROW_BYTES) + Uint32(ob_i32),
                                        _ar_ld_shared_i64(ptr_smem + Uint32(72)) + nxt_row_b + Int64(ob_i32),
                                    )
                        cp_async_commit()

                # Pass 2 + Fused Pass 3 (ZERO mu unpacks!)
                mu = [(z0, z0, z0, z0) for _ in range(3)]
                aa = [z] * n_src
                if cutlass.const_expr(self.apply_norm):
                    msq_a = z
                    prj_a = z
                    for ci in cutlass.range_constexpr(3):
                        ch = wid * Int32(3) + Int32(ci)
                        ob_u32 = Uint32(ch * Int32(512) + lane * Int32(16))
                        nw_off = Int64(ch * Int32(512) + lane * Int32(16)) * (
                            Int64(2) if cutlass.const_expr(self.nw_is_fp32) else Int64(1)
                        )
                        m0, m1, m2, m3 = z0, z0, z0, z0
                        for k in cutlass.range_constexpr(n_src):
                            is_last_add = self.has_addend and (k == n_src - 1)
                            u0, u1, u2, u3 = _load_src_smem_u4(
                                cur_src + Uint32(k * _ATTN_RES_CUTE_ROW_BYTES), cur_add, ob_u32, is_last_add
                            )
                            ck = _shfl_idx_f32(ck_l, Int32(k))
                            cb = _pack_bf16x2(ck, ck)
                            m0 = _ar_bf16x2_fma_rn(cb, u0, m0)
                            m1 = _ar_bf16x2_fma_rn(cb, u1, m1)
                            m2 = _ar_bf16x2_fma_rn(cb, u2, m2)
                            m3 = _ar_bf16x2_fma_rn(cb, u3, m3)
                        mu[ci] = (m0, m1, m2, m3)
                        mv = _unpack8(m0, m1, m2, m3)
                        msq_a = msq_a + _dot8(*mv, *mv)
                        gv = _unpack8(*ld_shared_v4_u32(gout_smem + ob_u32))
                        wv = _load_nw_chunk_8(nw_ptr + nw_off, self.nw_is_fp32)
                        prj_a = prj_a + _dot8(*(gv[i] * wv[i] for i in range(8)), *mv)
                    mw = _warp_sum_f32(msq_a)
                    pw = _warp_sum_f32(prj_a)
                    if lane == Int32(0):
                        st_shared_f32(red_smem + wid_off, mw)
                        st_shared_f32(red_smem + Uint32(_ATTN_RES_CUTE_BWD_Q1_RED_ROW_BYTES) + wid_off, pw)

                    cute.arch.barrier()  # BARRIER 2
                    msq_t = _reduce_w6_vec(red_smem)
                    pr_t = _reduce_w6_vec(red_smem + Uint32(_ATTN_RES_CUTE_BWD_Q1_RED_ROW_BYTES))
                    rstd_0 = _rsqrt_approx_noftz(msq_t * inv_d + norm_eps)
                    proj_0 = pr_t * inv_d * (rstd_0 * rstd_0)

                    do_dw = _ar_ld_shared_i64(ptr_smem + Uint32(168)) != Int64(0)
                    for ci in cutlass.range_constexpr(3):
                        ch = wid * Int32(3) + Int32(ci)
                        ob_u32 = Uint32(ch * Int32(512) + lane * Int32(16))
                        nw_off = Int64(ch * Int32(512) + lane * Int32(16)) * (
                            Int64(2) if cutlass.const_expr(self.nw_is_fp32) else Int64(1)
                        )
                        mv = _unpack8(*mu[ci])
                        gv = _unpack8(*ld_shared_v4_u32(gout_smem + ob_u32))
                        wv = _load_nw_chunk_8(nw_ptr + nw_off, self.nw_is_fp32)
                        if do_dw:
                            bf_lo = Uint32(ch * Int32(1024) + lane * Int32(16))
                            da = ld_shared_v4_f32(dw_smem + bf_lo)
                            db = ld_shared_v4_f32(dw_smem + bf_lo + Uint32(512))
                            st_shared_v4_f32(
                                dw_smem + bf_lo,
                                da[0] + (gv[0] * mv[0]) * rstd_0,
                                da[1] + (gv[1] * mv[1]) * rstd_0,
                                da[2] + (gv[2] * mv[2]) * rstd_0,
                                da[3] + (gv[3] * mv[3]) * rstd_0,
                            )
                            st_shared_v4_f32(
                                dw_smem + bf_lo + Uint32(512),
                                db[0] + (gv[4] * mv[4]) * rstd_0,
                                db[1] + (gv[5] * mv[5]) * rstd_0,
                                db[2] + (gv[6] * mv[6]) * rstd_0,
                                db[3] + (gv[7] * mv[7]) * rstd_0,
                            )
                        gm0 = rstd_0 * (gv[0] * wv[0] - proj_0 * mv[0])
                        gm1 = rstd_0 * (gv[1] * wv[1] - proj_0 * mv[1])
                        gm2 = rstd_0 * (gv[2] * wv[2] - proj_0 * mv[2])
                        gm3 = rstd_0 * (gv[3] * wv[3] - proj_0 * mv[3])
                        gm4 = rstd_0 * (gv[4] * wv[4] - proj_0 * mv[4])
                        gm5 = rstd_0 * (gv[5] * wv[5] - proj_0 * mv[5])
                        gm6 = rstd_0 * (gv[6] * wv[6] - proj_0 * mv[6])
                        gm7 = rstd_0 * (gv[7] * wv[7] - proj_0 * mv[7])
                        mu[ci] = _pack8(gm0, gm1, gm2, gm3, gm4, gm5, gm6, gm7)
                        for k in cutlass.range_constexpr(n_src):
                            is_last_add = self.has_addend and (k == n_src - 1)
                            xv = _load_src_smem_8(
                                cur_src + Uint32(k * _ATTN_RES_CUTE_ROW_BYTES), cur_add, ob_u32, is_last_add
                            )
                            aa[k] = aa[k] + _dot8(gm0, gm1, gm2, gm3, gm4, gm5, gm6, gm7, *xv)
                else:
                    for ci in cutlass.range_constexpr(3):
                        ch = wid * Int32(3) + Int32(ci)
                        ob_u32 = Uint32(ch * Int32(512) + lane * Int32(16))
                        gu = ld_shared_v4_u32(gout_smem + ob_u32)
                        mu[ci] = gu
                        gm = _unpack8(*gu)
                        for k in cutlass.range_constexpr(n_src):
                            is_last_add = self.has_addend and (k == n_src - 1)
                            xv = _load_src_smem_8(
                                cur_src + Uint32(k * _ATTN_RES_CUTE_ROW_BYTES), cur_add, ob_u32, is_last_add
                            )
                            aa[k] = aa[k] + _dot8(*gm, *xv)

                for k in cutlass.range_constexpr(n_src):
                    aw = _warp_sum_f32(aa[k])
                    if lane == Int32(0):
                        st_shared_f32(red_smem + Uint32(k * _ATTN_RES_CUTE_BWD_Q1_RED_ROW_BYTES) + wid_off, aw)

                cute.arch.barrier()  # BARRIER 3

                # Warp-replicated alpha_l, beta_l (0 wid==0 stalls, no Barrier 6!).
                ak_l = (
                    _reduce_w6_vec(red_smem + Uint32(lane * Int32(_ATTN_RES_CUTE_BWD_Q1_RED_ROW_BYTES)))
                    if lane < Int32(n_src)
                    else z
                )
                gp_l = (ak_l * rk_l) if cutlass.const_expr(self.normalize) else ak_l
                term_l = (pk_l * gp_l) if lane < Int32(n_src) else z
                spdp = _warp16_sum_f32(term_l)
                dl_l = pk_l * (gp_l - spdp)
                alpha_l = dl_l * rk_l
                dr_l = (dl_l * lk_l + term_l) if cutlass.const_expr(self.normalize) else (dl_l * lk_l)
                beta_l = -(dr_l * rk_l * rk_l * inv_d)

                # Pass 4: dS_k + dQ_acc (reuses uk directly via _unpack8 when not is_last_add -> <= 167 regs = 2 CTAs/SM!)
                dx_mask_i32 = Int32(_ar_ld_shared_i64(ptr_smem + Uint32(152)))
                do_dq = _ar_ld_shared_i64(ptr_smem + Uint32(160)) != Int64(0)
                for ci in cutlass.range_constexpr(3):
                    ch = wid * Int32(3) + Int32(ci)
                    ob_u32 = Uint32(ch * Int32(512) + lane * Int32(16))
                    ob_i64 = Int64(ch * Int32(512) + lane * Int32(16))
                    qu = qu_c[ci]
                    gu = mu[ci]
                    for k in cutlass.range_constexpr(n_src):
                        is_last_add = self.has_addend and (k == n_src - 1)
                        uk = _load_src_smem_u4(
                            cur_src + Uint32(k * _ATTN_RES_CUTE_ROW_BYTES), cur_add, ob_u32, is_last_add
                        )
                        bk = _shfl_idx_f32(beta_l, Int32(k))
                        bb = _pack_bf16x2(bk, bk)
                        ck = _shfl_idx_f32(ck_l, Int32(k))
                        cb = _pack_bf16x2(ck, ck)
                        ak = _shfl_idx_f32(alpha_l, Int32(k))
                        ab = _pack_bf16x2(ak, ak)
                        if ((dx_mask_i32 >> Int32(k)) & Int32(1)) != Int32(0):
                            r0 = _ar_bf16x2_fma_rn(ab, qu[0], _ar_bf16x2_fma_rn(cb, gu[0], _ar_bf16x2_mul_rn(bb, uk[0])))
                            r1 = _ar_bf16x2_fma_rn(ab, qu[1], _ar_bf16x2_fma_rn(cb, gu[1], _ar_bf16x2_mul_rn(bb, uk[1])))
                            r2 = _ar_bf16x2_fma_rn(ab, qu[2], _ar_bf16x2_fma_rn(cb, gu[2], _ar_bf16x2_mul_rn(bb, uk[2])))
                            r3 = _ar_bf16x2_fma_rn(ab, qu[3], _ar_bf16x2_fma_rn(cb, gu[3], _ar_bf16x2_mul_rn(bb, uk[3])))
                            st_global_cs_v4_u32(
                                _ar_ld_shared_i64(ptr_smem + Uint32(80 + k * 8)) + row_b + ob_i64,
                                r0, r1, r2, r3,
                            )
                        if do_dq:
                            xv = (
                                _load_src_smem_8(cur_src + Uint32(k * _ATTN_RES_CUTE_ROW_BYTES), cur_add, ob_u32, True)
                                if cutlass.const_expr(is_last_add)
                                else _unpack8(*uk)
                            )
                            dq_acc[ci] = [dq_acc[ci][i] + ak * xv[i] for i in range(8)]
                cute.arch.barrier()  # BARRIER 4
                buf = nxt_buf
                t = t_next

            # Epilogue: write per-CTA FP32 partial dQ and dW ONCE, then trigger PDL Stage 2.
            q_mult = Float32(1.0) if cutlass.const_expr(self.query_prescaled) else ld_shared_f32(ptr_smem + Uint32(176))
            ep_dq = _ar_ld_shared_i64(ptr_smem + Uint32(160)) != Int64(0)
            ep_dw = _ar_ld_shared_i64(ptr_smem + Uint32(168)) != Int64(0)
            for ci in cutlass.range_constexpr(3):
                ch = wid * Int32(3) + Int32(ci)
                bg = bidx * Int64(INKLING2_ATTN_RES_HIDDEN_SIZE * 4) + Int64(ch * Int32(1024) + lane * Int32(32))
                if ep_dq:
                    a = dq_acc[ci]
                    st_global_v4_f32(
                        dq_part_ptr + bg, a[0] * q_mult, a[1] * q_mult, a[2] * q_mult, a[3] * q_mult
                    )
                    st_global_v4_f32(
                        dq_part_ptr + bg + Int64(16), a[4] * q_mult, a[5] * q_mult, a[6] * q_mult, a[7] * q_mult
                    )
                if cutlass.const_expr(self.apply_norm):
                    if ep_dw:
                        bf_lo = Uint32(ch * Int32(1024) + lane * Int32(16))
                        da = ld_shared_v4_f32(dw_smem + bf_lo)
                        db = ld_shared_v4_f32(dw_smem + bf_lo + Uint32(512))
                        st_global_v4_f32(dw_part_ptr + bg, da[0], da[1], da[2], da[3])
                        st_global_v4_f32(dw_part_ptr + bg + Int64(16), db[0], db[1], db[2], db[3])
            cute.arch.griddepcontrol_launch_dependents()

        @cute.kernel
        def stage1_q3_kernel(
            self,
            s0, s1, s2, s3, s4, s5, s6, s7, s8,
            add_ptr,
            q_ptr,
            nw_ptr,
            g_ptr,
            dx0, dx1, dx2, dx3, dx4, dx5, dx6, dx7, dx8,
            dq_part_ptr,
            dw_part_ptr,
            num_tokens,
            groups,
            eps,
            norm_eps,
            q_scale,
            need_dx_mask,
            need_dq,
            need_dw,
        ):
            n_src = self.n_sources
            n_src_buf = n_src + (1 if self.has_addend else 0)
            red_rows = n_src * 4 + 6
            red_bytes = ((red_rows * _ATTN_RES_CUTE_RED_ROW_BYTES + 127) // 128) * 128
            scalar_bytes = 1024
            buf_bytes = n_src_buf * _ATTN_RES_CUTE_ROW_BYTES
            gout_q3_bytes = 3 * _ATTN_RES_CUTE_ROW_BYTES
            dw_smem_bytes = (3 * INKLING2_ATTN_RES_HIDDEN_SIZE * 4) if self.apply_norm else 0
            dq2_smem_bytes = INKLING2_ATTN_RES_HIDDEN_SIZE * 4
            fixed_q3 = gout_q3_bytes + dw_smem_bytes + dq2_smem_bytes + red_bytes + scalar_bytes
            dbl_buf = (2 * buf_bytes + fixed_q3) <= (226 * 1024)
            n_sbufs = 2 if dbl_buf else 1
            total_smem = n_sbufs * buf_bytes + fixed_q3

            smem_ptr = cute.arch.alloc_smem(cutlass.Uint8, total_smem, alignment=128)
            src_smem = Uint32(smem_ptr.toint())
            gout_q3_smem = src_smem + Uint32(n_sbufs * buf_bytes)
            dw_smem = gout_q3_smem + Uint32(gout_q3_bytes)
            dq2_smem = dw_smem + Uint32(dw_smem_bytes)
            red_smem = dq2_smem + Uint32(dq2_smem_bytes)
            aux_smem = red_smem + Uint32(n_src * 4 * _ATTN_RES_CUTE_RED_ROW_BYTES)
            scalar_smem = red_smem + Uint32(red_bytes)

            bidx = Int64(cute.arch.block_idx()[0])
            t_len = Int64(num_tokens)
            g_cnt = Int64(groups)
            tid = Int32(cute.arch.thread_idx()[0])
            wid = tid >> Int32(5)
            lane = tid & Int32(31)
            cute.arch.griddepcontrol_wait()

            off_bf16_i32 = wid * Int32(512) + lane * Int32(16)
            off_bf16_u32 = Uint32(off_bf16_i32)
            off_bf16_i64 = Int64(off_bf16_i32)
            off_f32_i64 = Int64(off_bf16_i32 * Int32(2))
            bf_lo_u32 = Uint32(wid * Int32(1024) + lane * Int32(16))
            bf_hi_u32 = bf_lo_u32 + Uint32(512)
            wid_off_u32 = Uint32(wid * Int32(4))

            base_tok = t_len // g_cnt
            rem_tok = t_len % g_cnt
            t_start = bidx * base_tok + (bidx if bidx < rem_tok else rem_tok)
            t_end = t_start + base_tok + (Int64(1) if bidx < rem_tok else Int64(0))

            inv_d = Float32(1.0 / float(INKLING2_ATTN_RES_HIDDEN_SIZE))
            d_f32 = Float32(float(INKLING2_ATTN_RES_HIDDEN_SIZE))
            nw_eb = Int64(4) if cutlass.const_expr(self.nw_is_fp32) else Int64(2)
            nw_off_i64 = Int64(off_bf16_i32 // 2) * nw_eb

            z = Float32(0.0)
            q0_0, q0_1, q0_2, q0_3, q0_4, q0_5, q0_6, q0_7 = _load_q_chunk_8(
                q_ptr + off_f32_i64, q_scale, self.query_prescaled
            )
            q1_0, q1_1, q1_2, q1_3, q1_4, q1_5, q1_6, q1_7 = _load_q_chunk_8(
                q_ptr + Int64(INKLING2_ATTN_RES_HIDDEN_SIZE * 4) + off_f32_i64,
                q_scale,
                self.query_prescaled,
            )
            q2_0, q2_1, q2_2, q2_3, q2_4, q2_5, q2_6, q2_7 = _load_q_chunk_8(
                q_ptr + Int64(2 * INKLING2_ATTN_RES_HIDDEN_SIZE * 4) + off_f32_i64,
                q_scale,
                self.query_prescaled,
            )

            dq0_0, dq0_1, dq0_2, dq0_3, dq0_4, dq0_5, dq0_6, dq0_7 = z, z, z, z, z, z, z, z
            dq1_0, dq1_1, dq1_2, dq1_3, dq1_4, dq1_5, dq1_6, dq1_7 = z, z, z, z, z, z, z, z

            st_shared_v4_f32(dq2_smem + bf_lo_u32, z, z, z, z)
            st_shared_v4_f32(dq2_smem + bf_hi_u32, z, z, z, z)
            if cutlass.const_expr(self.apply_norm):
                for qi in cutlass.range_constexpr(3):
                    dw_row = dw_smem + Uint32(qi * INKLING2_ATTN_RES_HIDDEN_SIZE * 4)
                    st_shared_v4_f32(dw_row + bf_lo_u32, z, z, z, z)
                    st_shared_v4_f32(dw_row + bf_hi_u32, z, z, z, z)

            if cutlass.const_expr(dbl_buf):
                if t_start < t_end:
                    row0_off = t_start * Int64(_ATTN_RES_CUTE_ROW_BYTES) + off_bf16_i64
                    add0_smem = src_smem + Uint32(n_src * _ATTN_RES_CUTE_ROW_BYTES)
                    for n in cutlass.range_constexpr(n_src):
                        g0_ptr = _pick_ptr(s0, s1, s2, s3, s4, s5, s6, s7, s8, n) + row0_off
                        s0_row = src_smem + Uint32(n * _ATTN_RES_CUTE_ROW_BYTES)
                        cp_async_cg_256(s0_row + off_bf16_u32, g0_ptr)
                        if cutlass.const_expr(self.has_addend and n == n_src - 1):
                            cp_async_cg_256(add0_smem + off_bf16_u32, add_ptr + row0_off)
                        cp_async_commit()

            t = t_start
            buf = Int32(0)
            while t < t_end:
                row_bf16_bytes = t * Int64(_ATTN_RES_CUTE_ROW_BYTES)
                cur_src = src_smem + Uint32(buf * Int32(buf_bytes)) if cutlass.const_expr(dbl_buf) else src_smem
                cur_add = cur_src + Uint32(n_src * _ATTN_RES_CUTE_ROW_BYTES)
                nxt_buf = buf ^ Int32(1)

                if cutlass.const_expr(not dbl_buf):
                    row_off = row_bf16_bytes + off_bf16_i64
                    for n in cutlass.range_constexpr(n_src):
                        g_ptr_n = _pick_ptr(s0, s1, s2, s3, s4, s5, s6, s7, s8, n) + row_off
                        s_row_sb = cur_src + Uint32(n * _ATTN_RES_CUTE_ROW_BYTES)
                        cp_async_cg_256(s_row_sb + off_bf16_u32, g_ptr_n)
                        if cutlass.const_expr(self.has_addend and n == n_src - 1):
                            cp_async_cg_256(cur_add + off_bf16_u32, add_ptr + row_off)
                        cp_async_commit()
                for qi in cutlass.range_constexpr(3):
                    go_row_p1 = g_ptr + (Int64(qi) * t_len + t) * Int64(_ATTN_RES_CUTE_ROW_BYTES) + off_bf16_i64
                    cp_async_cg_256(gout_q3_smem + Uint32(qi * _ATTN_RES_CUTE_ROW_BYTES) + off_bf16_u32, go_row_p1)
                cp_async_commit()

                for n in cutlass.range_constexpr(n_src):
                    cp_async_wait_group(n_src - n)
                    s_row = cur_src + Uint32(n * _ATTN_RES_CUTE_ROW_BYTES)
                    is_last_add = self.has_addend and (n == n_src - 1)
                    x0, x1, x2, x3, x4, x5, x6, x7 = _load_src_smem_8(s_row, cur_add, off_bf16_u32, is_last_add)
                    ss_w = _warp_sum_f32(
                        x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7
                    )
                    dt0_w = _warp_sum_f32(
                        q0_0 * x0 + q0_1 * x1 + q0_2 * x2 + q0_3 * x3 + q0_4 * x4 + q0_5 * x5 + q0_6 * x6 + q0_7 * x7
                    )
                    dt1_w = _warp_sum_f32(
                        q1_0 * x0 + q1_1 * x1 + q1_2 * x2 + q1_3 * x3 + q1_4 * x4 + q1_5 * x5 + q1_6 * x6 + q1_7 * x7
                    )
                    dt2_w = _warp_sum_f32(
                        q2_0 * x0 + q2_1 * x1 + q2_2 * x2 + q2_3 * x3 + q2_4 * x4 + q2_5 * x5 + q2_6 * x6 + q2_7 * x7
                    )
                    if lane == Int32(0):
                        st_shared_f32(red_smem + Uint32(n * _ATTN_RES_CUTE_RED_ROW_BYTES) + wid_off_u32, ss_w)
                        st_shared_f32(red_smem + Uint32((n_src + n) * _ATTN_RES_CUTE_RED_ROW_BYTES) + wid_off_u32, dt0_w)
                        st_shared_f32(red_smem + Uint32((2 * n_src + n) * _ATTN_RES_CUTE_RED_ROW_BYTES) + wid_off_u32, dt1_w)
                        st_shared_f32(red_smem + Uint32((3 * n_src + n) * _ATTN_RES_CUTE_RED_ROW_BYTES) + wid_off_u32, dt2_w)

                cp_async_wait_group(0)
                cute.arch.barrier()

                t_next = t + Int64(1)
                if cutlass.const_expr(dbl_buf):
                    if t_next < t_end:
                        nxt_src = src_smem + Uint32(nxt_buf * Int32(buf_bytes))
                        nxt_add = nxt_src + Uint32(n_src * _ATTN_RES_CUTE_ROW_BYTES)
                        nxt_off = t_next * Int64(_ATTN_RES_CUTE_ROW_BYTES) + off_bf16_i64
                        for n in cutlass.range_constexpr(n_src):
                            ng_ptr = _pick_ptr(s0, s1, s2, s3, s4, s5, s6, s7, s8, n) + nxt_off
                            ns_row = nxt_src + Uint32(n * _ATTN_RES_CUTE_ROW_BYTES)
                            cp_async_cg_256(ns_row + off_bf16_u32, ng_ptr)
                            if cutlass.const_expr(self.has_addend and n == n_src - 1):
                                cp_async_cg_256(nxt_add + off_bf16_u32, add_ptr + nxt_off)
                            cp_async_commit()

                if wid == Int32(0):
                    if lane < Int32(n_src):
                        ss_n = _reduce_18w_vec(red_smem + Uint32(lane * Int32(_ATTN_RES_CUTE_RED_ROW_BYTES)))
                        st_shared_f32(
                            scalar_smem + Uint32(lane * Int32(4)),
                            _rsqrt_approx_noftz(_fma_rn(ss_n, inv_d, eps)),
                        )
                    if lane < Int32(3 * n_src):
                        dt_qn = _reduce_18w_vec(
                            red_smem + Uint32((Int32(n_src) + lane) * Int32(_ATTN_RES_CUTE_RED_ROW_BYTES))
                        )
                        st_shared_f32(scalar_smem + Uint32(64) + Uint32(lane * Int32(4)), dt_qn)
                    _syncwarp()
                    if lane < Int32(3):
                        _softmax_n_smem_exact(scalar_smem, lane, n_src, self.normalize, store_lpc=True)
                cute.arch.barrier()

                gy0_0, gy0_1, gy0_2, gy0_3, gy0_4, gy0_5, gy0_6, gy0_7 = z, z, z, z, z, z, z, z
                gy1_0, gy1_1, gy1_2, gy1_3, gy1_4, gy1_5, gy1_6, gy1_7 = z, z, z, z, z, z, z, z
                gy2_0, gy2_1, gy2_2, gy2_3, gy2_4, gy2_5, gy2_6, gy2_7 = z, z, z, z, z, z, z, z

                if cutlass.const_expr(self.apply_norm):
                    for n in cutlass.range_constexpr(n_src):
                        s_row = cur_src + Uint32(n * _ATTN_RES_CUTE_ROW_BYTES)
                        is_last_add = self.has_addend and (n == n_src - 1)
                        x0, x1, x2, x3, x4, x5, x6, x7 = _load_src_smem_8(s_row, cur_add, off_bf16_u32, is_last_add)
                        c0n = ld_shared_f32(scalar_smem + Uint32(448 + n * 4))
                        c1n = ld_shared_f32(scalar_smem + Uint32(448 + (n_src + n) * 4))
                        c2n = ld_shared_f32(scalar_smem + Uint32(448 + (2 * n_src + n) * 4))
                        gy0_0 = gy0_0 + c0n * x0; gy0_1 = gy0_1 + c0n * x1; gy0_2 = gy0_2 + c0n * x2; gy0_3 = gy0_3 + c0n * x3
                        gy0_4 = gy0_4 + c0n * x4; gy0_5 = gy0_5 + c0n * x5; gy0_6 = gy0_6 + c0n * x6; gy0_7 = gy0_7 + c0n * x7
                        gy1_0 = gy1_0 + c1n * x0; gy1_1 = gy1_1 + c1n * x1; gy1_2 = gy1_2 + c1n * x2; gy1_3 = gy1_3 + c1n * x3
                        gy1_4 = gy1_4 + c1n * x4; gy1_5 = gy1_5 + c1n * x5; gy1_6 = gy1_6 + c1n * x6; gy1_7 = gy1_7 + c1n * x7
                        gy2_0 = gy2_0 + c2n * x0; gy2_1 = gy2_1 + c2n * x1; gy2_2 = gy2_2 + c2n * x2; gy2_3 = gy2_3 + c2n * x3
                        gy2_4 = gy2_4 + c2n * x4; gy2_5 = gy2_5 + c2n * x5; gy2_6 = gy2_6 + c2n * x6; gy2_7 = gy2_7 + c2n * x7

                    for qi in cutlass.range_constexpr(3):
                        go0, go1, go2, go3 = ld_shared_v4_u32(
                            gout_q3_smem + Uint32(qi * _ATTN_RES_CUTE_ROW_BYTES) + off_bf16_u32
                        )
                        g0, g1, g2, g3, g4, g5, g6, g7 = _unpack8(go0, go1, go2, go3)
                        nw_row_ptr = nw_ptr + Int64(qi * INKLING2_ATTN_RES_HIDDEN_SIZE) * nw_eb
                        w0, w1, w2, w3, w4, w5, w6, w7 = _load_nw_chunk_8(nw_row_ptr + nw_off_i64, self.nw_is_fp32)
                        if cutlass.const_expr(qi == 0):
                            ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7 = gy0_0, gy0_1, gy0_2, gy0_3, gy0_4, gy0_5, gy0_6, gy0_7
                        elif cutlass.const_expr(qi == 1):
                            ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7 = gy1_0, gy1_1, gy1_2, gy1_3, gy1_4, gy1_5, gy1_6, gy1_7
                        else:
                            ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7 = gy2_0, gy2_1, gy2_2, gy2_3, gy2_4, gy2_5, gy2_6, gy2_7
                        msq_w = _warp_sum_f32(
                            ya0 * ya0 + ya1 * ya1 + ya2 * ya2 + ya3 * ya3 + ya4 * ya4 + ya5 * ya5 + ya6 * ya6 + ya7 * ya7
                        )
                        udy_w = _warp_sum_f32(
                            (g0 * w0) * ya0 + (g1 * w1) * ya1 + (g2 * w2) * ya2 + (g3 * w3) * ya3
                            + (g4 * w4) * ya4 + (g5 * w5) * ya5 + (g6 * w6) * ya6 + (g7 * w7) * ya7
                        )
                        if lane == Int32(0):
                            st_shared_f32(aux_smem + Uint32((2 * qi) * _ATTN_RES_CUTE_RED_ROW_BYTES) + wid_off_u32, msq_w)
                            st_shared_f32(aux_smem + Uint32((2 * qi + 1) * _ATTN_RES_CUTE_RED_ROW_BYTES) + wid_off_u32, udy_w)
                    cute.arch.barrier()

                    if wid == Int32(0):
                        if lane < Int32(3):
                            mix_sq = _reduce_18w_vec(aux_smem + Uint32((Int32(2) * lane) * Int32(_ATTN_RES_CUTE_RED_ROW_BYTES)))
                            u_dot_y = _reduce_18w_vec(aux_smem + Uint32((Int32(2) * lane + Int32(1)) * Int32(_ATTN_RES_CUTE_RED_ROW_BYTES)))
                            o_rstd = _rsqrt_approx_noftz(_add_rn(_div_rn_f32(mix_sq, d_f32), norm_eps))
                            prj = (o_rstd * o_rstd) * (u_dot_y * inv_d)
                            st_shared_f32(scalar_smem + Uint32(832) + Uint32(lane * Int32(4)), o_rstd)
                            st_shared_f32(scalar_smem + Uint32(864) + Uint32(lane * Int32(4)), prj)
                    cute.arch.barrier()

                    for qi in cutlass.range_constexpr(3):
                        out_rstd = ld_shared_f32(scalar_smem + Uint32(832 + qi * 4))
                        proj = ld_shared_f32(scalar_smem + Uint32(864 + qi * 4))
                        go0, go1, go2, go3 = ld_shared_v4_u32(
                            gout_q3_smem + Uint32(qi * _ATTN_RES_CUTE_ROW_BYTES) + off_bf16_u32
                        )
                        g0, g1, g2, g3, g4, g5, g6, g7 = _unpack8(go0, go1, go2, go3)
                        nw_row_ptr = nw_ptr + Int64(qi * INKLING2_ATTN_RES_HIDDEN_SIZE) * nw_eb
                        w0, w1, w2, w3, w4, w5, w6, w7 = _load_nw_chunk_8(nw_row_ptr + nw_off_i64, self.nw_is_fp32)
                        if cutlass.const_expr(qi == 0):
                            ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7 = gy0_0, gy0_1, gy0_2, gy0_3, gy0_4, gy0_5, gy0_6, gy0_7
                        elif cutlass.const_expr(qi == 1):
                            ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7 = gy1_0, gy1_1, gy1_2, gy1_3, gy1_4, gy1_5, gy1_6, gy1_7
                        else:
                            ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7 = gy2_0, gy2_1, gy2_2, gy2_3, gy2_4, gy2_5, gy2_6, gy2_7
                        if need_dw != Int32(0):
                            dw_row = dw_smem + Uint32(qi * INKLING2_ATTN_RES_HIDDEN_SIZE * 4)
                            dw_0, dw_1, dw_2, dw_3 = ld_shared_v4_f32(dw_row + bf_lo_u32)
                            dw_4, dw_5, dw_6, dw_7 = ld_shared_v4_f32(dw_row + bf_hi_u32)
                            st_shared_v4_f32(
                                dw_row + bf_lo_u32,
                                dw_0 + g0 * (out_rstd * ya0), dw_1 + g1 * (out_rstd * ya1),
                                dw_2 + g2 * (out_rstd * ya2), dw_3 + g3 * (out_rstd * ya3),
                            )
                            st_shared_v4_f32(
                                dw_row + bf_hi_u32,
                                dw_4 + g4 * (out_rstd * ya4), dw_5 + g5 * (out_rstd * ya5),
                                dw_6 + g6 * (out_rstd * ya6), dw_7 + g7 * (out_rstd * ya7),
                            )
                        ng0 = out_rstd * (g0 * w0 - ya0 * proj); ng1 = out_rstd * (g1 * w1 - ya1 * proj)
                        ng2 = out_rstd * (g2 * w2 - ya2 * proj); ng3 = out_rstd * (g3 * w3 - ya3 * proj)
                        ng4 = out_rstd * (g4 * w4 - ya4 * proj); ng5 = out_rstd * (g5 * w5 - ya5 * proj)
                        ng6 = out_rstd * (g6 * w6 - ya6 * proj); ng7 = out_rstd * (g7 * w7 - ya7 * proj)
                        if cutlass.const_expr(qi == 0):
                            gy0_0, gy0_1, gy0_2, gy0_3, gy0_4, gy0_5, gy0_6, gy0_7 = ng0, ng1, ng2, ng3, ng4, ng5, ng6, ng7
                        elif cutlass.const_expr(qi == 1):
                            gy1_0, gy1_1, gy1_2, gy1_3, gy1_4, gy1_5, gy1_6, gy1_7 = ng0, ng1, ng2, ng3, ng4, ng5, ng6, ng7
                        else:
                            gy2_0, gy2_1, gy2_2, gy2_3, gy2_4, gy2_5, gy2_6, gy2_7 = ng0, ng1, ng2, ng3, ng4, ng5, ng6, ng7
                else:
                    go0, go1, go2, go3 = ld_shared_v4_u32(gout_q3_smem + Uint32(0 * _ATTN_RES_CUTE_ROW_BYTES) + off_bf16_u32)
                    gy0_0, gy0_1, gy0_2, gy0_3, gy0_4, gy0_5, gy0_6, gy0_7 = _unpack8(go0, go1, go2, go3)
                    go0, go1, go2, go3 = ld_shared_v4_u32(gout_q3_smem + Uint32(1 * _ATTN_RES_CUTE_ROW_BYTES) + off_bf16_u32)
                    gy1_0, gy1_1, gy1_2, gy1_3, gy1_4, gy1_5, gy1_6, gy1_7 = _unpack8(go0, go1, go2, go3)
                    go0, go1, go2, go3 = ld_shared_v4_u32(gout_q3_smem + Uint32(2 * _ATTN_RES_CUTE_ROW_BYTES) + off_bf16_u32)
                    gy2_0, gy2_1, gy2_2, gy2_3, gy2_4, gy2_5, gy2_6, gy2_7 = _unpack8(go0, go1, go2, go3)

                for n in cutlass.range_constexpr(n_src):
                    s_row = cur_src + Uint32(n * _ATTN_RES_CUTE_ROW_BYTES)
                    is_last_add = self.has_addend and (n == n_src - 1)
                    x0, x1, x2, x3, x4, x5, x6, x7 = _load_src_smem_8(s_row, cur_add, off_bf16_u32, is_last_add)
                    gp0_w = _warp_sum_f32(
                        gy0_0 * x0 + gy0_1 * x1 + gy0_2 * x2 + gy0_3 * x3 + gy0_4 * x4 + gy0_5 * x5 + gy0_6 * x6 + gy0_7 * x7
                    )
                    gp1_w = _warp_sum_f32(
                        gy1_0 * x0 + gy1_1 * x1 + gy1_2 * x2 + gy1_3 * x3 + gy1_4 * x4 + gy1_5 * x5 + gy1_6 * x6 + gy1_7 * x7
                    )
                    gp2_w = _warp_sum_f32(
                        gy2_0 * x0 + gy2_1 * x1 + gy2_2 * x2 + gy2_3 * x3 + gy2_4 * x4 + gy2_5 * x5 + gy2_6 * x6 + gy2_7 * x7
                    )
                    if lane == Int32(0):
                        st_shared_f32(red_smem + Uint32((0 * n_src + n) * _ATTN_RES_CUTE_RED_ROW_BYTES) + wid_off_u32, gp0_w)
                        st_shared_f32(red_smem + Uint32((1 * n_src + n) * _ATTN_RES_CUTE_RED_ROW_BYTES) + wid_off_u32, gp1_w)
                        st_shared_f32(red_smem + Uint32((2 * n_src + n) * _ATTN_RES_CUTE_RED_ROW_BYTES) + wid_off_u32, gp2_w)
                cute.arch.barrier()

                if wid == Int32(0):
                    if lane < Int32(3 * n_src):
                        gpr_qn = _reduce_18w_vec(red_smem + Uint32(lane * Int32(_ATTN_RES_CUTE_RED_ROW_BYTES)))
                        n_idx = lane % Int32(n_src)
                        r_n = ld_shared_f32(scalar_smem + Uint32(n_idx * Int32(4)))
                        gp_qn = (gpr_qn * r_n) if cutlass.const_expr(self.normalize) else gpr_qn
                        st_shared_f32(scalar_smem + Uint32(64) + Uint32(lane * Int32(4)), gp_qn)
                    _syncwarp()
                    if lane < Int32(3):
                        gbar = z
                        for n in cutlass.range_constexpr(n_src):
                            idx_qn = lane * Int32(n_src) + Int32(n)
                            p_qn = ld_shared_f32(scalar_smem + Uint32(320) + Uint32(idx_qn * Int32(4)))
                            gp_qn = ld_shared_f32(scalar_smem + Uint32(64) + Uint32(idx_qn * Int32(4)))
                            gbar = gbar + p_qn * gp_qn
                        st_shared_f32(scalar_smem + Uint32(896) + Uint32(lane * Int32(4)), gbar)
                    _syncwarp()
                    if lane < Int32(3 * n_src):
                        qi_idx = lane // Int32(n_src)
                        n_idx = lane % Int32(n_src)
                        r_n = ld_shared_f32(scalar_smem + Uint32(n_idx * Int32(4)))
                        l_qn = ld_shared_f32(scalar_smem + Uint32(192) + Uint32(lane * Int32(4)))
                        p_qn = ld_shared_f32(scalar_smem + Uint32(320) + Uint32(lane * Int32(4)))
                        gp_qn = ld_shared_f32(scalar_smem + Uint32(64) + Uint32(lane * Int32(4)))
                        gbar_q = ld_shared_f32(scalar_smem + Uint32(896) + Uint32(qi_idx * Int32(4)))
                        gl_qn = p_qn * (gp_qn - gbar_q)
                        a_qn = gl_qn * r_n
                        term = (gl_qn * l_qn + p_qn * gp_qn) if cutlass.const_expr(self.normalize) else (gl_qn * l_qn)
                        b_qn = (r_n * r_n * inv_d) * term
                        st_shared_f32(scalar_smem + Uint32(576) + Uint32(lane * Int32(4)), a_qn)
                        st_shared_f32(scalar_smem + Uint32(704) + Uint32(lane * Int32(4)), b_qn)
                    _syncwarp()
                    if lane < Int32(n_src):
                        b0_n = ld_shared_f32(scalar_smem + Uint32(704) + Uint32(lane * Int32(4)))
                        b1_n = ld_shared_f32(scalar_smem + Uint32(704) + Uint32((Int32(n_src) + lane) * Int32(4)))
                        b2_n = ld_shared_f32(scalar_smem + Uint32(704) + Uint32((Int32(2 * n_src) + lane) * Int32(4)))
                        st_shared_f32(scalar_smem + Uint32(928) + Uint32(lane * Int32(4)), b0_n + b1_n + b2_n)
                cute.arch.barrier()

                for n in cutlass.range_constexpr(n_src):
                    s_row = cur_src + Uint32(n * _ATTN_RES_CUTE_ROW_BYTES)
                    is_last_add = self.has_addend and (n == n_src - 1)
                    x0, x1, x2, x3, x4, x5, x6, x7 = _load_src_smem_8(s_row, cur_add, off_bf16_u32, is_last_add)
                    a0n = ld_shared_f32(scalar_smem + Uint32(576 + n * 4))
                    a1n = ld_shared_f32(scalar_smem + Uint32(576 + (n_src + n) * 4))
                    a2n = ld_shared_f32(scalar_smem + Uint32(576 + (2 * n_src + n) * 4))
                    if need_dq != Int32(0):
                        dq0_0 = dq0_0 + a0n * x0; dq0_1 = dq0_1 + a0n * x1; dq0_2 = dq0_2 + a0n * x2; dq0_3 = dq0_3 + a0n * x3
                        dq0_4 = dq0_4 + a0n * x4; dq0_5 = dq0_5 + a0n * x5; dq0_6 = dq0_6 + a0n * x6; dq0_7 = dq0_7 + a0n * x7
                        dq1_0 = dq1_0 + a1n * x0; dq1_1 = dq1_1 + a1n * x1; dq1_2 = dq1_2 + a1n * x2; dq1_3 = dq1_3 + a1n * x3
                        dq1_4 = dq1_4 + a1n * x4; dq1_5 = dq1_5 + a1n * x5; dq1_6 = dq1_6 + a1n * x6; dq1_7 = dq1_7 + a1n * x7
                    if ((need_dx_mask >> Int32(n)) & Int32(1)) != Int32(0):
                        c0n = ld_shared_f32(scalar_smem + Uint32(448 + n * 4))
                        c1n = ld_shared_f32(scalar_smem + Uint32(448 + (n_src + n) * 4))
                        c2n = ld_shared_f32(scalar_smem + Uint32(448 + (2 * n_src + n) * 4))
                        bsum_n = ld_shared_f32(scalar_smem + Uint32(928 + n * 4))
                        d0 = -bsum_n * x0 + c0n * gy0_0 + c1n * gy1_0 + c2n * gy2_0 + a0n * q0_0 + a1n * q1_0 + a2n * q2_0
                        d1 = -bsum_n * x1 + c0n * gy0_1 + c1n * gy1_1 + c2n * gy2_1 + a0n * q0_1 + a1n * q1_1 + a2n * q2_1
                        d2 = -bsum_n * x2 + c0n * gy0_2 + c1n * gy1_2 + c2n * gy2_2 + a0n * q0_2 + a1n * q1_2 + a2n * q2_2
                        d3 = -bsum_n * x3 + c0n * gy0_3 + c1n * gy1_3 + c2n * gy2_3 + a0n * q0_3 + a1n * q1_3 + a2n * q2_3
                        d4 = -bsum_n * x4 + c0n * gy0_4 + c1n * gy1_4 + c2n * gy2_4 + a0n * q0_4 + a1n * q1_4 + a2n * q2_4
                        d5 = -bsum_n * x5 + c0n * gy0_5 + c1n * gy1_5 + c2n * gy2_5 + a0n * q0_5 + a1n * q1_5 + a2n * q2_5
                        d6 = -bsum_n * x6 + c0n * gy0_6 + c1n * gy1_6 + c2n * gy2_6 + a0n * q0_6 + a1n * q1_6 + a2n * q2_6
                        d7 = -bsum_n * x7 + c0n * gy0_7 + c1n * gy1_7 + c2n * gy2_7 + a0n * q0_7 + a1n * q1_7 + a2n * q2_7
                        dx_ptr_n = _pick_ptr(dx0, dx1, dx2, dx3, dx4, dx5, dx6, dx7, dx8, n)
                        st_global_cs_v4_u32(
                            dx_ptr_n + row_bf16_bytes + off_bf16_i64,
                            _pack_bf16x2(d0, d1), _pack_bf16x2(d2, d3), _pack_bf16x2(d4, d5), _pack_bf16x2(d6, d7),
                        )

                if need_dq != Int32(0):
                    dq2_0, dq2_1, dq2_2, dq2_3 = ld_shared_v4_f32(dq2_smem + bf_lo_u32)
                    dq2_4, dq2_5, dq2_6, dq2_7 = ld_shared_v4_f32(dq2_smem + bf_hi_u32)
                    for n in cutlass.range_constexpr(n_src):
                        s_row = cur_src + Uint32(n * _ATTN_RES_CUTE_ROW_BYTES)
                        is_last_add = self.has_addend and (n == n_src - 1)
                        x0, x1, x2, x3, x4, x5, x6, x7 = _load_src_smem_8(s_row, cur_add, off_bf16_u32, is_last_add)
                        a2n = ld_shared_f32(scalar_smem + Uint32(576 + (2 * n_src + n) * 4))
                        dq2_0 = dq2_0 + a2n * x0; dq2_1 = dq2_1 + a2n * x1; dq2_2 = dq2_2 + a2n * x2; dq2_3 = dq2_3 + a2n * x3
                        dq2_4 = dq2_4 + a2n * x4; dq2_5 = dq2_5 + a2n * x5; dq2_6 = dq2_6 + a2n * x6; dq2_7 = dq2_7 + a2n * x7
                    st_shared_v4_f32(dq2_smem + bf_lo_u32, dq2_0, dq2_1, dq2_2, dq2_3)
                    st_shared_v4_f32(dq2_smem + bf_hi_u32, dq2_4, dq2_5, dq2_6, dq2_7)

                cute.arch.barrier()
                buf = nxt_buf
                t = t_next

            q_mult = Float32(1.0) if cutlass.const_expr(self.query_prescaled) else q_scale
            part_row_bytes = Int64(INKLING2_ATTN_RES_HIDDEN_SIZE * 4)
            if need_dq != Int32(0):
                p0 = dq_part_ptr + (bidx * Int64(3) + Int64(0)) * part_row_bytes + off_f32_i64
                st_global_v4_f32(p0, dq0_0 * q_mult, dq0_1 * q_mult, dq0_2 * q_mult, dq0_3 * q_mult)
                st_global_v4_f32(p0 + Int64(16), dq0_4 * q_mult, dq0_5 * q_mult, dq0_6 * q_mult, dq0_7 * q_mult)
                p1 = dq_part_ptr + (bidx * Int64(3) + Int64(1)) * part_row_bytes + off_f32_i64
                st_global_v4_f32(p1, dq1_0 * q_mult, dq1_1 * q_mult, dq1_2 * q_mult, dq1_3 * q_mult)
                st_global_v4_f32(p1 + Int64(16), dq1_4 * q_mult, dq1_5 * q_mult, dq1_6 * q_mult, dq1_7 * q_mult)
                dq2_0, dq2_1, dq2_2, dq2_3 = ld_shared_v4_f32(dq2_smem + bf_lo_u32)
                dq2_4, dq2_5, dq2_6, dq2_7 = ld_shared_v4_f32(dq2_smem + bf_hi_u32)
                p2 = dq_part_ptr + (bidx * Int64(3) + Int64(2)) * part_row_bytes + off_f32_i64
                st_global_v4_f32(p2, dq2_0 * q_mult, dq2_1 * q_mult, dq2_2 * q_mult, dq2_3 * q_mult)
                st_global_v4_f32(p2 + Int64(16), dq2_4 * q_mult, dq2_5 * q_mult, dq2_6 * q_mult, dq2_7 * q_mult)
            if cutlass.const_expr(self.apply_norm):
                if need_dw != Int32(0):
                    for qi in cutlass.range_constexpr(3):
                        dw_row = dw_smem + Uint32(qi * INKLING2_ATTN_RES_HIDDEN_SIZE * 4)
                        dw_0, dw_1, dw_2, dw_3 = ld_shared_v4_f32(dw_row + bf_lo_u32)
                        dw_4, dw_5, dw_6, dw_7 = ld_shared_v4_f32(dw_row + bf_hi_u32)
                        pq = dw_part_ptr + (bidx * Int64(3) + Int64(qi)) * part_row_bytes + off_f32_i64
                        st_global_v4_f32(pq, dw_0, dw_1, dw_2, dw_3)
                        st_global_v4_f32(pq + Int64(16), dw_4, dw_5, dw_6, dw_7)
            cute.arch.griddepcontrol_launch_dependents()

        @cute.kernel
        def stage2_kernel(
            self,
            dq_part_ptr,
            dw_part_ptr,
            dq_out_ptr,
            dw_out_ptr,
            groups,
            need_dq,
            need_dw,
        ):
            tid = Int32(cute.arch.thread_idx()[0])
            bidx = Int32(cute.arch.block_idx()[0])
            wid = tid >> Int32(5)
            lane = tid & Int32(31)

            c_tiles = Int32(INKLING2_ATTN_RES_HIDDEN_SIZE // 32)
            qi = bidx // c_tiles
            col = (bidx % c_tiles) * Int32(32) + lane
            col64 = Int64(col)
            qi64 = Int64(qi)
            d64 = Int64(INKLING2_ATTN_RES_HIDDEN_SIZE)
            q64 = Int64(self.num_q)
            stride_g_bytes = q64 * d64 * Int64(4)
            base_off_bytes = (qi64 * d64 + col64) * Int64(4)

            smem_ptr = cute.arch.alloc_smem(cutlass.Uint8, _ATTN_RES_CUTE_S2_WARPS * 32 * 8, alignment=16)
            s_base = Uint32(smem_ptr.toint())

            cute.arch.griddepcontrol_wait()

            aq = Float32(0.0)
            aw = Float32(0.0)
            g = wid
            s1 = Int32(_ATTN_RES_CUTE_S2_WARPS)
            s2 = Int32(_ATTN_RES_CUTE_S2_WARPS * 2)
            s3 = Int32(_ATTN_RES_CUTE_S2_WARPS * 3)
            s4 = Int32(_ATTN_RES_CUTE_S2_WARPS * 4)
            while g + s3 < groups:
                b0 = Int64(g) * stride_g_bytes + base_off_bytes
                b1 = Int64(g + s1) * stride_g_bytes + base_off_bytes
                b2 = Int64(g + s2) * stride_g_bytes + base_off_bytes
                b3 = Int64(g + s3) * stride_g_bytes + base_off_bytes
                if need_dq != Int32(0):
                    q0 = ld_global_f32(dq_part_ptr + b0)
                    q1 = ld_global_f32(dq_part_ptr + b1)
                    q2 = ld_global_f32(dq_part_ptr + b2)
                    q3 = ld_global_f32(dq_part_ptr + b3)
                    aq = aq + (q0 + q1) + (q2 + q3)
                if cutlass.const_expr(self.apply_norm):
                    if need_dw != Int32(0):
                        w0 = ld_global_f32(dw_part_ptr + b0)
                        w1 = ld_global_f32(dw_part_ptr + b1)
                        w2 = ld_global_f32(dw_part_ptr + b2)
                        w3 = ld_global_f32(dw_part_ptr + b3)
                        aw = aw + (w0 + w1) + (w2 + w3)
                g = g + s4
            while g < groups:
                b0 = Int64(g) * stride_g_bytes + base_off_bytes
                if need_dq != Int32(0):
                    aq = aq + ld_global_f32(dq_part_ptr + b0)
                if cutlass.const_expr(self.apply_norm):
                    if need_dw != Int32(0):
                        aw = aw + ld_global_f32(dw_part_ptr + b0)
                g = g + s1

            slot = s_base + Uint32((wid * Int32(32) + lane) * Int32(8))
            st_shared_f32(slot, aq)
            st_shared_f32(slot + Uint32(4), aw)
            cute.arch.barrier()

            if wid == Int32(0):
                tq = Float32(0.0)
                tw = Float32(0.0)
                for w_i in cutlass.range_constexpr(_ATTN_RES_CUTE_S2_WARPS):
                    rd = s_base + Uint32((w_i * 32 + lane) * 8)
                    tq = tq + ld_shared_f32(rd)
                    tw = tw + ld_shared_f32(rd + Uint32(4))
                out_elem = qi64 * d64 + col64
                if need_dq != Int32(0):
                    st_global_u32(dq_out_ptr + out_elem * Int64(4), Uint32(_bitcast_f32_to_i32(tq)))
                if cutlass.const_expr(self.apply_norm):
                    if need_dw != Int32(0):
                        if cutlass.const_expr(self.dw_is_fp32):
                            st_global_u32(dw_out_ptr + out_elem * Int64(4), Uint32(_bitcast_f32_to_i32(tw)))
                        else:
                            p = _pack_bf16x2(tw, Float32(0.0))
                            st_global_u16(dw_out_ptr + out_elem * Int64(2), p & Uint32(0xFFFF))

    return _Sm100AttnRes4608Fwd, _Sm100AttnRes4608Bwd


def _get_attn_res_cute_runner(kind: str, key_flags: tuple[Any, ...]) -> Any:
    full_key = (kind, *key_flags)
    cache = _attn_res_cute_cache()
    runner = cache.get(full_key)
    if runner is not None:
        return runner
    with _ATTN_RES_CUTE_LOCK:
        runner = cache.get(full_key)
        if runner is not None:
            return runner

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            holder = _attn_res_cute_cls_holder()
            if holder[0] is None:
                holder[0] = _build_attn_res_cute_classes()
            cls_fwd, cls_bwd = holder[0]
            mAnchor = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (1,), stride=(1,), assumed_align=16
            )
            i64 = cutlass.Int64(0)
            i32 = cutlass.Int32(1)
            f32 = cutlass.Float32(1e-6)
            st = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

            if kind == "fwd":
                n_src, num_q, has_add, norm_v, apply_n, q_pre, nw_f32 = key_flags
                return cute.compile(
                    cls_fwd(n_src, num_q, has_add, norm_v, apply_n, q_pre, nw_f32),
                    mAnchor,
                    i64, i64, i64, i64, i64, i64, i64, i64, i64,
                    i64, i64, i64, i64,
                    i32, f32, f32, f32, st,
                    options="--enable-tvm-ffi",
                )
            assert kind == "bwd"
            n_src, num_q, has_add, norm_v, apply_n, q_pre, nw_f32, dw_f32 = key_flags
            return cute.compile(
                cls_bwd(n_src, num_q, has_add, norm_v, apply_n, q_pre, nw_f32, dw_f32),
                mAnchor,
                i64, i64, i64, i64, i64, i64, i64, i64, i64,
                i64, i64, i64, i64,
                i64, i64, i64, i64, i64, i64, i64, i64, i64,
                i64, i64, i64, i64,
                i32, i32, f32, f32, f32,
                i32, i32, i32, st,
                options="--enable-tvm-ffi",
            )

        runner = load_or_compile_cute_aot(
            key_parts=("sm100_inkling2_attn_res_v6", *full_key),
            source_files=_attn_res_cute_source_files(),
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        cache[full_key] = runner
        return runner


def _launch_attn_res_fwd(
    sources: tuple[torch.Tensor, ...],
    q_2d: torch.Tensor,
    nw_2d: torch.Tensor | None,
    last_addend: torch.Tensor | None,
    *,
    eps: float,
    norm_eps: float,
    normalize_values: bool,
    query_prescaled: bool,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    num_tokens, hidden_dim = int(sources[0].shape[0]), int(sources[0].shape[1])
    num_q = int(q_2d.shape[0])
    if num_tokens == 0:
        return sources[0].new_empty((num_q, 0, hidden_dim), dtype=out_dtype)
    if not sources[0].is_cuda:
        return inkling2_attn_res_reference(
            sources,
            q_2d,
            nw_2d,
            last_addend=last_addend,
            eps=eps,
            norm_eps=norm_eps,
            normalize_values=normalize_values,
            query_prescaled=query_prescaled,
            out_dtype=out_dtype,
        )

    q_c = q_2d if q_2d.is_contiguous() else q_2d.contiguous()
    apply_norm = nw_2d is not None
    nw_c = (nw_2d if nw_2d.is_contiguous() else nw_2d.contiguous()) if apply_norm else q_c
    add_c = (
        (last_addend if last_addend.is_contiguous() else last_addend.contiguous())
        if last_addend is not None
        else sources[0]
    )
    s_padded = _pad_9_sources(sources)
    out = torch.empty((num_q, num_tokens, hidden_dim), device=sources[0].device, dtype=out_dtype)
    q_scale = 1.0 if query_prescaled else struct.unpack("f", struct.pack("f", hidden_dim**-0.5))[0]

    if is_sm100(sources[0].device) and _is_sm100_cute_attn_res_fwd_eligible(
        sources,
        q_c,
        nw_c if apply_norm else None,
        add_c if last_addend is not None else None,
        out,
        hidden_dim=hidden_dim,
        num_q=num_q,
        apply_norm=apply_norm,
    ):
        runner = _get_attn_res_cute_runner(
            "fwd",
            (
                len(sources),
                num_q,
                last_addend is not None,
                bool(normalize_values),
                bool(apply_norm),
                bool(query_prescaled),
                bool(apply_norm and nw_c.dtype is torch.float32),
            ),
        )
        with torch.cuda.device(sources[0].device):
            runner(
                _attn_res_anchor_view(sources[0]),
                *(int(s.data_ptr()) for s in s_padded),
                int(add_c.data_ptr()) if last_addend is not None else 0,
                int(q_c.data_ptr()),
                int(nw_c.data_ptr()) if apply_norm else 0,
                int(out.data_ptr()),
                int(num_tokens),
                float(eps),
                float(norm_eps),
                float(q_scale),
            )
        return out

    n_slices = (hidden_dim + INKLING2_ATTN_RES_SLICE_WIDTH - 1) // INKLING2_ATTN_RES_SLICE_WIDTH

    # Single fixed schedule (BLOCK_D=1024, num_warps=4) across ALL batch sizes T for 0-ULP P==D==F.
    # Place dynamic `num_tokens` on gridDim.x (2^31-1 cap) so T >= 65536 / 320K+ never overflows gridDim.y.
    with torch.cuda.device(sources[0].device):
        _inkling2_attn_res_fwd_kernel[(num_tokens, num_q)](
            *s_padded,
            add_c,
            q_c,
            nw_c,
            out,
            num_tokens,
            float(eps),
            float(norm_eps),
            q_scale,
            D=hidden_dim,
            N_SOURCES=len(sources),
            N_SLICES=n_slices,
            HAS_ADDEND=last_addend is not None,
            NORMALIZE=normalize_values,
            APPLY_NORM=apply_norm,
            QUERY_PRESCALED=query_prescaled,
            BLOCK_D=INKLING2_ATTN_RES_SLICE_WIDTH,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def _launch_attn_res_bwd(
    grad_out_3d: torch.Tensor,
    sources: tuple[torch.Tensor, ...],
    last_addend: torch.Tensor | None,
    q_2d: torch.Tensor,
    nw_2d: torch.Tensor | None,
    *,
    eps: float,
    norm_eps: float,
    normalize_values: bool,
    query_prescaled: bool,
    need_dx_flags: tuple[bool, ...],
    need_dadd: bool,
    need_dq: bool,
    need_dw: bool,
) -> tuple[tuple[torch.Tensor | None, ...], torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    num_tokens, hidden_dim = int(sources[0].shape[0]), int(sources[0].shape[1])
    num_q = int(q_2d.shape[0])
    n_sources = len(sources)
    apply_norm = nw_2d is not None
    if num_tokens == 0:
        d_sources = tuple(
            sources[n].new_empty((0, hidden_dim)) if need_dx_flags[n] else None
            for n in range(n_sources)
        )
        d_add = last_addend.new_empty((0, hidden_dim)) if (need_dadd and last_addend is not None) else None
        d_q = torch.zeros_like(q_2d) if need_dq else None
        d_w = torch.zeros_like(nw_2d) if (need_dw and nw_2d is not None) else None
        return d_sources, d_add, d_q, d_w

    if not sources[0].is_cuda:
        return _attn_res_bwd_cpu(
            grad_out_3d,
            sources,
            last_addend,
            q_2d,
            nw_2d,
            eps=eps,
            norm_eps=norm_eps,
            normalize_values=normalize_values,
            query_prescaled=query_prescaled,
            need_dx_flags=need_dx_flags,
            need_dadd=need_dadd,
            need_dq=need_dq,
            need_dw=need_dw,
        )

    need_dw_eff = need_dw and apply_norm
    need_dx_eff = list(need_dx_flags)
    if need_dadd:
        need_dx_eff[-1] = True
    need_dx_mask = 0
    dx_list: list[torch.Tensor] = []
    for n in range(n_sources):
        if need_dx_eff[n]:
            need_dx_mask |= 1 << n
            # If last_addend is FP32 while last is BF16, preserve FP32 when both need grad.
            dx_dtype = sources[n].dtype
            if n == n_sources - 1 and need_dadd and last_addend is not None:
                if last_addend.dtype == torch.float32:
                    dx_dtype = torch.float32
            dx_list.append(
                torch.empty((num_tokens, hidden_dim), device=sources[0].device, dtype=dx_dtype)
            )
        else:
            dx_list.append(sources[0])
    if not need_dq and not need_dw_eff and need_dx_mask == 0:
        return (None,) * n_sources, None, None, None

    g_c = grad_out_3d if grad_out_3d.is_contiguous() else grad_out_3d.contiguous()
    q_c = q_2d if q_2d.is_contiguous() else q_2d.contiguous()
    nw_c = (nw_2d if nw_2d.is_contiguous() else nw_2d.contiguous()) if apply_norm else q_c
    add_c = (
        (last_addend if last_addend.is_contiguous() else last_addend.contiguous())
        if last_addend is not None
        else sources[0]
    )
    s_padded = _pad_9_sources(sources)
    dx_padded = tuple(dx_list) + (sources[0],) * (INKLING2_ATTN_RES_MAX_SOURCES - n_sources)
    q_scale = 1.0 if query_prescaled else struct.unpack("f", struct.pack("f", hidden_dim**-0.5))[0]

    if is_sm100(sources[0].device) and _is_sm100_cute_attn_res_bwd_eligible(
        g_c,
        sources,
        add_c if last_addend is not None else None,
        q_c,
        nw_c if apply_norm else None,
        dx_list,
        need_dx_mask,
        hidden_dim=hidden_dim,
        num_q=num_q,
        apply_norm=apply_norm,
    ):
        num_sms = sm_count(sources[0].device)
        n_src_buf = n_sources + (1 if last_addend is not None else 0)
        # Q=1 6-warp stage1 fits 2 CTAs/SM (<=113 KiB SMEM, <=168 regs) for n_src_buf <= 9; Q=3 18-warp runs 1 CTA/SM.
        mult = (2 if n_src_buf <= 9 else 1) if num_q == 1 else 1
        cute_groups = max(1, min(num_tokens, num_sms * mult))
        dq_part = (
            torch.empty((cute_groups, num_q, hidden_dim), device=sources[0].device, dtype=torch.float32)
            if need_dq
            else None
        )
        dw_part = (
            torch.empty((cute_groups, num_q, hidden_dim), device=sources[0].device, dtype=torch.float32)
            if need_dw_eff
            else None
        )
        d_query: torch.Tensor | None = (
            torch.empty((num_q, hidden_dim), device=q_2d.device, dtype=q_2d.dtype) if need_dq else None
        )
        d_norm_w: torch.Tensor | None = (
            torch.empty((num_q, hidden_dim), device=nw_2d.device, dtype=nw_2d.dtype)
            if (need_dw_eff and nw_2d is not None)
            else None
        )
        runner = _get_attn_res_cute_runner(
            "bwd",
            (
                n_sources,
                num_q,
                last_addend is not None,
                bool(normalize_values),
                bool(apply_norm),
                bool(query_prescaled),
                bool(apply_norm and nw_c.dtype is torch.float32),
                bool(need_dw_eff and nw_2d is not None and nw_2d.dtype is torch.float32),
            ),
        )
        with torch.cuda.device(sources[0].device):
            runner(
                _attn_res_anchor_view(sources[0]),
                *(int(s.data_ptr()) for s in s_padded),
                int(add_c.data_ptr()) if last_addend is not None else 0,
                int(q_c.data_ptr()),
                int(nw_c.data_ptr()) if apply_norm else 0,
                int(g_c.data_ptr()),
                *(int(d.data_ptr()) for d in dx_padded),
                int(dq_part.data_ptr()) if dq_part is not None else 0,
                int(dw_part.data_ptr()) if dw_part is not None else 0,
                int(d_query.data_ptr()) if d_query is not None else 0,
                int(d_norm_w.data_ptr()) if d_norm_w is not None else 0,
                int(num_tokens),
                int(cute_groups),
                float(eps),
                float(norm_eps),
                float(q_scale),
                int(need_dx_mask),
                int(1 if need_dq else 0),
                int(1 if need_dw_eff else 0),
            )
        d_sources = tuple(
            (
                dx_list[n]
                if dx_list[n].dtype == sources[n].dtype
                else dx_list[n].to(sources[n].dtype)
            )
            if need_dx_flags[n]
            else None
            for n in range(n_sources)
        )
        d_addend: torch.Tensor | None = None
        if need_dadd and last_addend is not None:
            last_dx = dx_list[-1]
            d_addend = last_dx if last_dx.dtype == last_addend.dtype else last_dx.to(last_addend.dtype)
        return d_sources, d_addend, d_query, d_norm_w

    bwd_block_d = INKLING2_ATTN_RES_BWD_BLOCK_D
    n_slices = triton.cdiv(hidden_dim, bwd_block_d)
    # 8 independent single-warp CTAs/SM (2 warps per SM sub-partition) fit in 1 wave across
    # all N=1..9, Q in {1, 3} with zero tail while keeping S + GYScratch + DW/DQ L2-resident.
    num_groups = min(num_tokens, sm_count(sources[0].device) * 8)
    dq_part = (
        torch.empty((num_groups, num_q, hidden_dim), device=sources[0].device, dtype=torch.float32)
        if need_dq
        else sources[0]
    )
    dw_part = (
        torch.empty((num_groups, num_q, hidden_dim), device=sources[0].device, dtype=torch.float32)
        if need_dw_eff
        else sources[0]
    )
    gy_scratch = (
        torch.empty((num_groups, hidden_dim), device=sources[0].device, dtype=torch.float32)
        if apply_norm
        else sources[0]
    )

    with torch.cuda.device(sources[0].device):
        _inkling2_attn_res_bwd_stage1_kernel[(num_groups,)](
            *s_padded,
            add_c,
            q_c,
            nw_c,
            g_c,
            *dx_padded,
            dq_part,
            dw_part,
            gy_scratch,
            num_tokens,
            num_groups,
            float(eps),
            float(norm_eps),
            q_scale,
            D=hidden_dim,
            Q=num_q,
            N_SOURCES=n_sources,
            N_SLICES=n_slices,
            HAS_ADDEND=last_addend is not None,
            NORMALIZE=normalize_values,
            APPLY_NORM=apply_norm,
            QUERY_PRESCALED=query_prescaled,
            NEED_DX_MASK=need_dx_mask,
            NEED_DQ=need_dq,
            NEED_DW=need_dw_eff,
            BLOCK_D=bwd_block_d,
            num_warps=1,
        )

        block_c = 128
        grid_s2 = (num_q, triton.cdiv(hidden_dim, block_c))
        d_query = None
        if need_dq:
            d_query = torch.empty((num_q, hidden_dim), device=q_2d.device, dtype=q_2d.dtype)
            _inkling2_attn_res_bwd_stage2_kernel[grid_s2](
                dq_part,
                d_query,
                num_groups,
                Q=num_q,
                D=hidden_dim,
                BLOCK_C=block_c,
                num_warps=1,
            )
        d_norm_w = None
        if need_dw_eff:
            assert nw_2d is not None
            d_norm_w = torch.empty((num_q, hidden_dim), device=nw_2d.device, dtype=nw_2d.dtype)
            _inkling2_attn_res_bwd_stage2_kernel[grid_s2](
                dw_part,
                d_norm_w,
                num_groups,
                Q=num_q,
                D=hidden_dim,
                BLOCK_C=block_c,
                num_warps=1,
            )

    d_sources = tuple(
        (
            dx_list[n]
            if dx_list[n].dtype == sources[n].dtype
            else dx_list[n].to(sources[n].dtype)
        )
        if need_dx_flags[n]
        else None
        for n in range(n_sources)
    )
    d_addend = None
    if need_dadd and last_addend is not None:
        last_dx = dx_list[-1]
        d_addend = last_dx if last_dx.dtype == last_addend.dtype else last_dx.to(last_addend.dtype)
    return d_sources, d_addend, d_query, d_norm_w


class _Inkling2AttnResFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        queries: torch.Tensor,
        norm_weight: torch.Tensor | None,
        last_addend: torch.Tensor | None,
        eps: float,
        norm_eps: float,
        normalize_values: bool,
        query_prescaled: bool,
        out_dtype: torch.dtype,
        *sources: torch.Tensor,
    ) -> torch.Tensor:
        norm_sources, q_2d, nw_2d, squeeze_q, _, _, _ = _validate_and_normalize_inputs(
            sources, queries, norm_weight, last_addend
        )
        ctx.squeeze_q = squeeze_q
        ctx.nw_was_1d = norm_weight is not None and norm_weight.ndim == 1
        ctx.eps = float(eps)
        ctx.norm_eps = float(norm_eps)
        ctx.normalize_values = bool(normalize_values)
        ctx.query_prescaled = bool(query_prescaled)
        ctx.n_sources = len(norm_sources)
        ctx.has_norm_w = nw_2d is not None
        ctx.has_addend = last_addend is not None

        saved: list[torch.Tensor] = [q_2d]
        if nw_2d is not None:
            saved.append(nw_2d)
        if last_addend is not None:
            saved.append(last_addend if last_addend.is_contiguous() else last_addend.contiguous())
        saved.extend(norm_sources)
        ctx.save_for_backward(*saved)

        out = _launch_attn_res_fwd(
            norm_sources,
            q_2d,
            nw_2d,
            last_addend,
            eps=eps,
            norm_eps=norm_eps,
            normalize_values=normalize_values,
            query_prescaled=query_prescaled,
            out_dtype=out_dtype,
        )
        return out[0] if squeeze_q else out

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        saved = ctx.saved_tensors
        idx = 0
        q_2d = saved[idx]
        idx += 1
        nw_2d = saved[idx] if ctx.has_norm_w else None
        if ctx.has_norm_w:
            idx += 1
        last_addend = saved[idx] if ctx.has_addend else None
        if ctx.has_addend:
            idx += 1
        sources = tuple(saved[idx : idx + ctx.n_sources])

        grad_3d = grad_output.unsqueeze(0) if ctx.squeeze_q else grad_output
        need_dq = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1]) and ctx.has_norm_w
        need_dadd = bool(ctx.needs_input_grad[2]) and ctx.has_addend
        need_dx_flags = tuple(bool(ctx.needs_input_grad[8 + n]) for n in range(ctx.n_sources))

        d_sources, d_addend, d_query, d_norm_w = _launch_attn_res_bwd(
            grad_3d,
            sources,
            last_addend,
            q_2d,
            nw_2d,
            eps=ctx.eps,
            norm_eps=ctx.norm_eps,
            normalize_values=ctx.normalize_values,
            query_prescaled=ctx.query_prescaled,
            need_dx_flags=need_dx_flags,
            need_dadd=need_dadd,
            need_dq=need_dq,
            need_dw=need_dw,
        )
        if d_query is not None and ctx.squeeze_q:
            d_query = d_query.squeeze(0)
        if d_norm_w is not None and ctx.nw_was_1d:
            d_norm_w = d_norm_w.squeeze(0)
        return (d_query, d_norm_w, d_addend, None, None, None, None, None, *d_sources)


# ============================================================================
# Public Entrypoints
# ============================================================================


def inkling2_attn_res(
    sources: Sequence[torch.Tensor],
    queries: torch.Tensor,
    norm_weight: torch.Tensor | None = None,
    *,
    last_addend: torch.Tensor | None = None,
    eps: float = INKLING2_ATTN_RES_EPS,
    norm_eps: float = INKLING2_ATTN_RES_NORM_EPS,
    normalize_values: bool = True,
    query_prescaled: bool = False,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """0-ULP Block Attention Residuals + Fused Sublayer RMSNorm over unpacked source tensors.

    Args:
        sources: Unpacked sequence/tuple of `1 <= N <= 9` source tensors `[T, D]`
            (e.g., `(*block_states, partial)`), avoiding `torch.cat` copy bloat under
            `torch.utils.checkpoint`.
        queries: FP32 pseudo-query tensor of shape `[D]` (`Q = 1`, returns `[T, D]`)
            or `[Q, D]` (`Q in {1, 3}`, returns `[Q, T, D]`).
        norm_weight: Optional fused sublayer RMSNorm weight `[D]` or `[Q, D]`.
            When provided, applies sublayer RMSNorm directly to the FP32 mix with
            NO intermediate BF16 round and outputs BF16 (or `out_dtype`). When
            `None`, returns the FP32 mix.
        last_addend: Optional `[T, D]` tensor added unrounded in FP32 to `sources[-1]`
            (for non-boundary MLP inputs `partial.f32 + attn_out.f32`).
        eps: AttnRes value/key RMS epsilon (default `1e-6`).
        norm_eps: Fused sublayer RMSNorm epsilon (default `1e-6`).
        normalize_values: RMS-normalize values before mixing (Inkling-2 uses `True`).
        query_prescaled: Set `True` if `queries` was already multiplied by
            `float32(D ** -0.5)` at load time (matches `query_prescaled=False` at 0-ULP).
        out_dtype: Optional output dtype override. Defaults to `sources[0].dtype`
            (BF16) when `norm_weight is not None`, or `torch.float32` otherwise.
    """
    norm_sources, q_2d, nw_2d, squeeze_q, _, _, _ = _validate_and_normalize_inputs(
        sources, queries, norm_weight, last_addend
    )
    apply_norm = nw_2d is not None
    if out_dtype is None:
        if apply_norm:
            out_dtype = norm_sources[0].dtype if norm_sources[0].dtype != torch.float64 else torch.float64
        else:
            out_dtype = torch.float64 if queries.dtype == torch.float64 else torch.float32

    needs_grad = torch.is_grad_enabled() and (
        queries.requires_grad
        or (norm_weight is not None and norm_weight.requires_grad)
        or (last_addend is not None and last_addend.requires_grad)
        or any(s.requires_grad for s in sources)
    )
    if needs_grad:
        return _Inkling2AttnResFn.apply(
            queries,
            norm_weight,
            last_addend,
            float(eps),
            float(norm_eps),
            bool(normalize_values),
            bool(query_prescaled),
            out_dtype,
            *sources,
        )

    out = _launch_attn_res_fwd(
        norm_sources,
        q_2d,
        nw_2d,
        last_addend,
        eps=eps,
        norm_eps=norm_eps,
        normalize_values=normalize_values,
        query_prescaled=query_prescaled,
        out_dtype=out_dtype,
    )
    return out[0] if squeeze_q else out


def inkling2_attn_res_stacked(
    stack: torch.Tensor,
    last: torch.Tensor,
    addend: torch.Tensor | None,
    queries: torch.Tensor,
    norm_weight: torch.Tensor | None = None,
    *,
    norm_eps: float = INKLING2_ATTN_RES_NORM_EPS,
    normalize_values: bool = True,
    eps: float = INKLING2_ATTN_RES_EPS,
    query_prescaled: bool = True,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Zero-copy vLLM stacked-buffer adapter (`stack [N_stack, T, D], last [T, D]`).

    Slices `stack[0..N_stack-1]` as zero-copy views and invokes the exact same
    fixed 5-slice 1024-wide kernel as `inkling2_attn_res` for guaranteed `0-ULP`
    rollout-to-training parity.
    """
    if stack.ndim != 3 or last.ndim != 2:
        raise ValueError(f"expected stack [N_stack, T, D] and last [T, D], got {stack.shape} and {last.shape}")
    num_stack = int(stack.shape[0])
    sources = tuple(stack[i] for i in range(num_stack)) + (last,)
    return inkling2_attn_res(
        sources,
        queries,
        norm_weight,
        last_addend=addend,
        eps=eps,
        norm_eps=norm_eps,
        normalize_values=normalize_values,
        query_prescaled=query_prescaled,
        out_dtype=out_dtype,
    )


__all__ = [
    "INKLING2_ATTN_RES_EPS",
    "INKLING2_ATTN_RES_HIDDEN_SIZE",
    "INKLING2_ATTN_RES_MAX_SOURCES",
    "INKLING2_ATTN_RES_NORM_EPS",
    "INKLING2_ATTN_RES_NUM_SLICES",
    "INKLING2_ATTN_RES_SLICE_WIDTH",
    "inkling2_attn_res",
    "inkling2_attn_res_reference",
    "inkling2_attn_res_stacked",
]
