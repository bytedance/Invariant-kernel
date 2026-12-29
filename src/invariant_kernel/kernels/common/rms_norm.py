# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared SM100 (B200) Triton RMSNorm forward and backward kernels.

Reuses Gemma 4's high-speed 1D resident-row and 2D multi-row block SM100 RMSNorm
kernels across Gemma 4, Qwen3.5, Qwen3.8, and GLM-5.3, parameterized by:

- ``zero_centered``: ``(1.0 + weight)`` scaling (Qwen) vs ``weight`` scaling (Gemma/GLM-5).
- ``use_rsqrt``: ``tl.rsqrt(...)`` vs ``1.0 / tl.sqrt(...)``.
- ``use_gemma_sum``: multi-tile ordered reduction across 1024-wide slices inside
  4096-wide or 8192-wide padded blocks for exact P-D-F bitwise self-invariance
  on widths > 2048.
- Zero-copy 3D strided ``HEADS`` views ``[T, HEADS, D]`` and uniform-row-stride
  2D/ND views in both forward and backward without ``.contiguous()`` packing copies.
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice as _extra_libdevice
from triton.language.extra.cuda import libdevice

from .arch import sm_count as _arch_sm_count
from .cute_aot_cache import load_or_compile_cute_aot
from .rms_norm_cute_bwd import (
    is_sm100_cute_rms_norm_bwd_eligible,
    sm100_cute_rms_norm_backward_narrow,
    sm100_cute_rms_norm_backward_wide,
)


# Supported SM100 RMSNorm hidden widths (standard ``tl.rsqrt`` / ``1/sqrt`` contract).
# Width 128 is retained for standard ``D=128`` head-dim RMSNorm consumers; Inkling-2's
# weightless V-norm (``kernels/inkling2/prologue.py::inkling2_v_rms_norm``) intentionally
# keeps its own 1-warp non-FTZ ``rsqrt.approx.f32`` + ``tl.div_rn`` + ``enable_fp_fusion=False``
# kernel to match vLLM ``ops/norm.py`` bit-for-bit across arbitrary power-of-2 ``D``.
SM100_RMS_NORM_WIDTHS = (128, 256, 512, 1280, 2048, 2560, 2816, 4608, 5120, 6144)
_CUTE_4608_WIDTH: int = 4608
_CUTE_4608_COMPILE_LOCK = threading.Lock()


def _validate_sm100_rms_norm_width(width: int, *, operation: str) -> None:
    """Fail closed on unsupported widths instead of silently truncating columns."""
    if width not in SM100_RMS_NORM_WIDTHS:
        raise ValueError(
            f"unsupported {operation} width {width}; expected one of {SM100_RMS_NORM_WIDTHS}"
        )

# Liger-Kernel v0.8.0 block RMSNorm int64-row-index compatibility constants.
rsqrt = _extra_libdevice.rsqrt
_LIGER_CASTING_MODE_NONE: tl.constexpr = tl.constexpr(-1)
_LIGER_CASTING_MODE_LLAMA: tl.constexpr = tl.constexpr(0)
_LIGER_CASTING_MODE_GEMMA: tl.constexpr = tl.constexpr(1)


@triton.jit(do_not_specialize=["n_rows"])
def _int64_block_rms_norm_forward_kernel(
    Y_ptr,
    Y_row_stride,
    X_ptr,
    X_row_stride,
    W_ptr,
    W_row_stride,
    RSTD_ptr,
    RSTD_row_stride,
    n_rows,
    n_cols,
    eps,
    offset,
    casting_mode: tl.constexpr,
    elementwise_affine: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
):
    """Int64-row-safe replacement for Liger-Kernel v0.8.0 ``_block_rms_norm_forward_kernel``."""
    row_idx = tl.program_id(0).to(tl.int64) * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    row_mask = row_idx < n_rows
    col_mask = col_offsets < n_cols

    X_row = tl.load(
        X_ptr + row_idx[:, None] * X_row_stride + col_offsets[None, :],
        mask=row_mask[:, None] & col_mask[None, :],
        other=0,
    )
    X_row_dtype = X_row.dtype
    if elementwise_affine:
        W_row = tl.load(W_ptr + col_offsets, mask=col_mask, other=0)

    if casting_mode == _LIGER_CASTING_MODE_LLAMA:
        X_row = X_row.to(tl.float32)

    if casting_mode == _LIGER_CASTING_MODE_GEMMA:
        if elementwise_affine:
            W_row = W_row.to(tl.float32)
        X_row = X_row.to(tl.float32)

    if casting_mode == _LIGER_CASTING_MODE_NONE:
        eps = eps.to(X_row_dtype)
        offset = offset.to(X_row_dtype)

    mean_square = tl.sum(X_row * X_row, axis=1) / n_cols
    rstd = rsqrt(mean_square + eps)
    tl.store(RSTD_ptr + row_idx * RSTD_row_stride, rstd, row_mask)

    X_row = X_row * rstd[:, None]
    if casting_mode == _LIGER_CASTING_MODE_LLAMA:
        X_row = X_row.to(X_row_dtype)

    if elementwise_affine:
        Y_row = X_row * (offset + W_row)[None, :]
    else:
        Y_row = X_row

    if casting_mode == _LIGER_CASTING_MODE_GEMMA:
        Y_row = Y_row.to(X_row_dtype)

    tl.store(
        Y_ptr + row_idx[:, None] * Y_row_stride + col_offsets[None, :],
        Y_row,
        mask=row_mask[:, None] & col_mask[None, :],
    )


@triton.jit
def _norm_sum(v, WIDTH: tl.constexpr, B: tl.constexpr, USE_GEMMA_SUM: tl.constexpr):
    if USE_GEMMA_SUM and B == 8192:
        # Ordered 1024-wide tile reduction inside an 8192-wide block
        # (Inkling-2 D=4608 -> 5 tiles; GLM-5.3 D=6144 -> 6 tiles).
        n_tiles: tl.constexpr = (WIDTH + 1023) // 1024
        p = tl.sum(tl.reshape(v, (8, 1024)), 1)
        t = tl.full((1,), 0, tl.float32)
        for j in tl.static_range(n_tiles):
            t = t + tl.gather(p, tl.full((1,), j, tl.int32), 0)
        return tl.sum(t, 0)
    elif USE_GEMMA_SUM and B == 4096:
        # 2048 fits in 2 tiles; 2560/2816 fit in 3 tiles of 1024 inside a 4096-wide block.
        n_tiles: tl.constexpr = 2 if WIDTH <= 2048 else 3
        p = tl.sum(tl.reshape(v, (4, 1024)), 1)
        t = tl.full((1,), 0, tl.float32)
        for j in tl.static_range(n_tiles):
            t = t + tl.gather(p, tl.full((1,), j, tl.int32), 0)
        return tl.sum(t, 0)
    elif USE_GEMMA_SUM and B == 2048:
        # Eight 256-wide tiles give identical 1-warp/tile intra-tile and 8-way binary
        # inter-tile reduction trees for both num_warps=4 (prefill) and num_warps=8
        # (low-latency decode & large fused-add prefill), preserving 0-ULP P-D-F parity.
        return tl.sum(tl.sum(tl.reshape(v, (8, 256)), 1), 0)
    elif B == 512:
        # Explicit (2 tiles x 32 lanes x 8 contiguous elems) reduction matches
        # _sm100_rms_norm_block_2d_direct bit-for-bit across all (BLOCK_R, num_warps)
        # schedules and has_weight regimes.
        p_lanes = tl.sum(tl.reshape(v, (2, 32, 8)), 2)
        return tl.sum(tl.sum(tl.reshape(p_lanes, (2, 32)), 1), 0)
    elif B == 256:
        # Explicit (32 lanes x 8 contiguous elems) reduction matches
        # _sm100_rms_norm_block_2d_direct bit-for-bit across all (BLOCK_R, num_warps).
        return tl.sum(tl.sum(tl.reshape(v, (32, 8)), 1), 0)
    elif B == 128:
        # Explicit (32 lanes x 4 contiguous elems) reduction matches
        # _sm100_rms_norm_block_2d_direct (block_r == num_warps) bit-for-bit.
        return tl.sum(tl.sum(tl.reshape(v, (32, 4)), 1), 0)
    else:
        return tl.sum(v, 0)


@triton.jit
def _sm100_rms_norm_resident_fast(
    X,
    W,
    Y,
    EPS,
    row_stride,
    token_stride,
    H: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    B: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
    USE_RSQRT: tl.constexpr,
    USE_GEMMA_SUM: tl.constexpr,
    IS_CONTIG: tl.constexpr,
    HEADS: tl.constexpr,
    USE_INT32: tl.constexpr,
    EVICT_W: tl.constexpr = True,
):
    tl.static_assert(H <= B)
    r = tl.program_id(0) if USE_INT32 else tl.program_id(0).to(tl.int64)
    c = tl.arange(0, B)
    if IS_CONTIG:
        base = r * H
    elif HEADS:
        rs = row_stride if USE_INT32 else row_stride.to(tl.int64)
        ts = token_stride if USE_INT32 else token_stride.to(tl.int64)
        base = (r // HEADS) * ts + (r % HEADS) * rs
    else:
        rs = row_stride if USE_INT32 else row_stride.to(tl.int64)
        base = r * rs

    if B == H:
        c = tl.max_contiguous(c, 16)
        v = tl.load(X + base + c, eviction_policy="evict_first").to(tl.float32)
        if HAS_WEIGHT:
            if EVICT_W:
                w = tl.load(W + c, eviction_policy="evict_last").to(tl.float32)
            else:
                w = tl.load(W + c).to(tl.float32)
        total = _norm_sum(v * v, H, B, USE_GEMMA_SUM)
        inv = tl.rsqrt(total / H + EPS) if USE_RSQRT else (1.0 / tl.sqrt(total / H + EPS))
        y = v * inv
        if HAS_WEIGHT:
            y = y * ((1.0 + w) if ZERO_CENTERED else w)
        tl.store(Y + r * H + c, y)
    else:
        ok = c < H
        c = tl.max_contiguous(c, 16)
        v = tl.load(X + base + c, ok, 0, eviction_policy="evict_first").to(tl.float32)
        if HAS_WEIGHT:
            if EVICT_W:
                w = tl.load(W + c, ok, 1, eviction_policy="evict_last").to(tl.float32)
            else:
                w = tl.load(W + c, ok, 1).to(tl.float32)
        total = _norm_sum(v * v, H, B, USE_GEMMA_SUM)
        inv = tl.rsqrt(total / H + EPS) if USE_RSQRT else (1.0 / tl.sqrt(total / H + EPS))
        y = v * inv
        if HAS_WEIGHT:
            y = y * ((1.0 + w) if ZERO_CENTERED else w)
        tl.store(Y + r * H + c, y, ok)


@triton.jit
def _sm100_fused_add_rms_norm_resident_fast(
    X,
    R,
    W,
    E,
    Y,
    ADDED,
    EPS,
    x_row_stride,
    r_row_stride,
    e_row_stride,
    H: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    B: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
    USE_RSQRT: tl.constexpr,
    USE_GEMMA_SUM: tl.constexpr,
    X_CONTIG: tl.constexpr,
    R_CONTIG: tl.constexpr,
    E_CONTIG: tl.constexpr,
    USE_INT32: tl.constexpr,
    EVICT_W: tl.constexpr = True,
):
    tl.static_assert(H <= B)
    r = tl.program_id(0) if USE_INT32 else tl.program_id(0).to(tl.int64)
    c = tl.arange(0, B)
    out_base = r * H
    x_base = out_base if X_CONTIG else r * (x_row_stride if USE_INT32 else x_row_stride.to(tl.int64))
    r_base = out_base if R_CONTIG else r * (r_row_stride if USE_INT32 else r_row_stride.to(tl.int64))
    if HAS_EXTRA:
        e_base = out_base if E_CONTIG else r * (e_row_stride if USE_INT32 else e_row_stride.to(tl.int64))

    if B == H:
        c = tl.max_contiguous(c, 16)
        x_raw = tl.load(X + x_base + c, eviction_policy="evict_first")
        res_raw = tl.load(R + r_base + c, eviction_policy="evict_first")
        if HAS_WEIGHT:
            if EVICT_W:
                w = tl.load(W + c, eviction_policy="evict_last").to(tl.float32)
            else:
                w = tl.load(W + c).to(tl.float32)
        if HAS_EXTRA:
            # Native BF16 add rounds to nearest-even BF16 identically to (x.f32 + extra.f32).bf16.
            x_raw = x_raw + tl.load(E + e_base + c, eviction_policy="evict_first")
        added = x_raw + res_raw
        tl.store(ADDED + out_base + c, added)
        v = added.to(tl.float32)
        total = _norm_sum(v * v, H, B, USE_GEMMA_SUM)
        inv = tl.rsqrt(total / H + EPS) if USE_RSQRT else (1.0 / tl.sqrt(total / H + EPS))
        y = v * inv
        if HAS_WEIGHT:
            y = y * ((1.0 + w) if ZERO_CENTERED else w)
        tl.store(Y + out_base + c, y)
    else:
        ok = c < H
        c = tl.max_contiguous(c, 16)
        x_raw = tl.load(X + x_base + c, ok, 0, eviction_policy="evict_first")
        res_raw = tl.load(R + r_base + c, ok, 0, eviction_policy="evict_first")
        if HAS_WEIGHT:
            if EVICT_W:
                w = tl.load(W + c, ok, 1, eviction_policy="evict_last").to(tl.float32)
            else:
                w = tl.load(W + c, ok, 1).to(tl.float32)
        if HAS_EXTRA:
            x_raw = x_raw + tl.load(E + e_base + c, ok, 0, eviction_policy="evict_first")
        added = x_raw + res_raw
        tl.store(ADDED + out_base + c, added, ok)
        v = added.to(tl.float32)
        total = _norm_sum(v * v, H, B, USE_GEMMA_SUM)
        inv = tl.rsqrt(total / H + EPS) if USE_RSQRT else (1.0 / tl.sqrt(total / H + EPS))
        y = v * inv
        if HAS_WEIGHT:
            y = y * ((1.0 + w) if ZERO_CENTERED else w)
        tl.store(Y + out_base + c, y, ok)


@triton.jit(do_not_specialize=["M"])
def _sm100_rms_norm_block_2d_direct(
    X,
    W,
    Y,
    M,
    EPS,
    row_stride,
    token_stride,
    H: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
    USE_RSQRT: tl.constexpr,
    IS_CONTIG: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    USE_INT32: tl.constexpr,
    ALIGNED: tl.constexpr = False,
    EVICT_W: tl.constexpr = True,
    DIRECT_W: tl.constexpr = False,
):
    pid = tl.program_id(0) if USE_INT32 else tl.program_id(0).to(tl.int64)
    c = tl.arange(0, H)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    out_offs = r[:, None] * H + c[None, :]
    if IS_CONTIG:
        in_offs = out_offs
    elif HEADS:
        rs = row_stride if USE_INT32 else row_stride.to(tl.int64)
        ts = token_stride if USE_INT32 else token_stride.to(tl.int64)
        in_base = (r // HEADS) * ts + (r % HEADS) * rs
        in_offs = in_base[:, None] + c[None, :]
    else:
        rs = row_stride if USE_INT32 else row_stride.to(tl.int64)
        in_offs = r[:, None] * rs + c[None, :]
    if ALIGNED:
        v = tl.load(X + in_offs).to(tl.float32)
    else:
        ok = r < M
        v = tl.load(X + in_offs, mask=ok[:, None], other=0).to(tl.float32)
    if HAS_WEIGHT:
        if DIRECT_W:
            # Load W directly in the 2D [BLOCK_R, H] warp layout to avoid a 1D->2D
            # convert_layout round-trip through SMEM + bar.sync.
            w_offs = tl.broadcast_to(c[None, :], (BLOCK_R, H))
            if EVICT_W:
                w2d = tl.load(W + w_offs, eviction_policy="evict_last").to(tl.float32)
            else:
                w2d = tl.load(W + w_offs).to(tl.float32)
        else:
            if EVICT_W:
                w2d = tl.load(W + c, eviction_policy="evict_last").to(tl.float32)[None, :]
            else:
                w2d = tl.load(W + c).to(tl.float32)[None, :]
    sq = v * v
    if H == 512:
        # Explicit (2 tiles x 32 lanes x 8 elems) reduction locks the exact FP32
        # summation tree across all (BLOCK_R, num_warps, HAS_WEIGHT) schedules and
        # matches rows == 1 (_norm_sum B=512, num_warps=2) at 0-ULP with zero overhead.
        total = tl.sum(tl.sum(tl.sum(tl.reshape(sq, (BLOCK_R, 2, 32, 8)), 3), 2), 1)
    elif H == 256:
        # Explicit (32 lanes x 8 elems) reduction locks the exact 5-stage warp-butterfly
        # tree across all (BLOCK_R, num_warps, HAS_WEIGHT) schedules and matches
        # rows == 1 (_norm_sum B=256, num_warps=1) at 0-ULP with zero overhead.
        total = tl.sum(tl.sum(tl.reshape(sq, (BLOCK_R, 32, 8)), 2), 1)
    elif H == 128:
        # Explicit (32 lanes x 4 elems) paired with block_r == num_warps locks the exact
        # 5-stage warp-butterfly tree matching rows == 1 (_norm_sum B=128, num_warps=1).
        total = tl.sum(tl.sum(tl.reshape(sq, (BLOCK_R, 32, 4)), 2), 1)
    else:
        total = tl.sum(sq, 1)
    inv = tl.rsqrt(total / H + EPS) if USE_RSQRT else (1.0 / tl.sqrt(total / H + EPS))
    y = v * inv[:, None]
    if HAS_WEIGHT:
        y = y * ((1.0 + w2d) if ZERO_CENTERED else w2d)
    if ALIGNED:
        tl.store(Y + out_offs, y)
    else:
        tl.store(Y + out_offs, y, mask=ok[:, None])


@triton.jit(do_not_specialize=["M"])
def _sm100_rms_norm_bwd_2d(
    X,
    G,
    W,
    DX,
    PARTIAL,
    M,
    EPS,
    x_row_stride,
    x_token_stride,
    g_row_stride,
    g_token_stride,
    D: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
    ROUND_W_TO_INPUT: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DW: tl.constexpr,
    X_CONTIG: tl.constexpr,
    X_HEADS: tl.constexpr,
    G_CONTIG: tl.constexpr,
    G_HEADS: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    cols = tl.arange(0, D)
    x_rs = x_row_stride.to(tl.int64)
    x_ts = x_token_stride.to(tl.int64)
    g_rs = g_row_stride.to(tl.int64)
    g_ts = g_token_stride.to(tl.int64)
    if HAS_WEIGHT:
        w_raw = tl.load(W + cols, eviction_policy="evict_last")
        w = (
            w_raw.to(X.dtype.element_ty).to(tl.float32)
            if ROUND_W_TO_INPUT
            else w_raw.to(tl.float32)
        )
        if ZERO_CENTERED:
            w = 1.0 + w
    if NEED_DW:
        dw = tl.zeros((D,), dtype=tl.float32)
    inv_d = 1.0 / D
    step = num_ctas * BLOCK_R
    for r0 in range(pid * BLOCK_R, M, step):
        rows = (r0 + tl.arange(0, BLOCK_R)).to(tl.int64)
        row_ok = rows < M
        mask = row_ok[:, None]
        dx_offs = rows[:, None] * D + cols[None, :]
        if X_CONTIG:
            x_offs = dx_offs
        elif X_HEADS:
            x_offs = ((rows // X_HEADS) * x_ts + (rows % X_HEADS) * x_rs)[:, None] + cols[None, :]
        else:
            x_offs = rows[:, None] * x_rs + cols[None, :]
        if G_CONTIG:
            g_offs = dx_offs
        elif G_HEADS:
            g_offs = ((rows // G_HEADS) * g_ts + (rows % G_HEADS) * g_rs)[:, None] + cols[None, :]
        else:
            g_offs = rows[:, None] * g_rs + cols[None, :]
        x = tl.load(X + x_offs, mask=mask, other=0).to(tl.float32)
        g = tl.load(G + g_offs, mask=mask, other=0).to(tl.float32)
        r = libdevice.rsqrt(tl.sum(x * x, axis=1) * inv_d + EPS)
        if NEED_DW:
            dw += tl.sum(g * (x * r[:, None]), axis=0)
        if NEED_DX:
            u = g * w[None, :] if HAS_WEIGHT else g
            proj = tl.sum(u * x, axis=1) * inv_d
            r2 = r * r
            dx = r[:, None] * (u - (x * r2[:, None]) * proj[:, None])
            tl.store(DX + dx_offs, dx, mask=mask)
    if NEED_DW:
        tl.store(PARTIAL + pid * D + cols, dw)


@triton.jit(do_not_specialize=["M"])
def _sm100_rms_norm_bwd_wide(
    X,
    G,
    W,
    DX,
    PARTIAL,
    M,
    EPS,
    x_row_stride,
    x_token_stride,
    g_row_stride,
    g_token_stride,
    D: tl.constexpr,
    B: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
    ROUND_W_TO_INPUT: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DW: tl.constexpr,
    X_CONTIG: tl.constexpr,
    X_HEADS: tl.constexpr,
    G_CONTIG: tl.constexpr,
    G_HEADS: tl.constexpr,
):
    tl.static_assert(D <= B)
    pid = tl.program_id(0).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    cols = tl.arange(0, B)
    col_ok = cols < D
    x_rs = x_row_stride.to(tl.int64)
    x_ts = x_token_stride.to(tl.int64)
    g_rs = g_row_stride.to(tl.int64)
    g_ts = g_token_stride.to(tl.int64)
    if HAS_WEIGHT:
        w_raw = tl.load(W + cols, mask=col_ok, other=0, eviction_policy="evict_last")
        w = (
            w_raw.to(X.dtype.element_ty).to(tl.float32)
            if ROUND_W_TO_INPUT
            else w_raw.to(tl.float32)
        )
        if ZERO_CENTERED:
            w = 1.0 + w
    if NEED_DW:
        dw = tl.zeros((B,), dtype=tl.float32)
    inv_d = 1.0 / D
    for row in range(pid, M, num_ctas):
        row64 = row.to(tl.int64)
        dx_off = row64 * D
        if X_CONTIG:
            x_off = dx_off
        elif X_HEADS:
            x_off = (row64 // X_HEADS) * x_ts + (row64 % X_HEADS) * x_rs
        else:
            x_off = row64 * x_rs
        if G_CONTIG:
            g_off = dx_off
        elif G_HEADS:
            g_off = (row64 // G_HEADS) * g_ts + (row64 % G_HEADS) * g_rs
        else:
            g_off = row64 * g_rs
        if B == D:
            x = tl.load(X + x_off + cols).to(tl.float32)
            g = tl.load(G + g_off + cols).to(tl.float32)
        else:
            x = tl.load(X + x_off + cols, mask=col_ok, other=0).to(tl.float32)
            g = tl.load(G + g_off + cols, mask=col_ok, other=0).to(tl.float32)
        r = libdevice.rsqrt(tl.sum(x * x, axis=0) * inv_d + EPS)
        if NEED_DW:
            dw += g * (x * r)
        if NEED_DX:
            u = g * w if HAS_WEIGHT else g
            proj = tl.sum(u * x, axis=0) * inv_d
            r2 = r * r
            dx = r * (u - (x * r2) * proj)
            if B == D:
                tl.store(DX + dx_off + cols, dx)
            else:
                tl.store(DX + dx_off + cols, dx, mask=col_ok)
    if NEED_DW:
        tl.store(PARTIAL + pid * D + cols, dw, mask=col_ok)


@triton.jit(do_not_specialize=["GROUPS"])
def _sm100_rms_norm_reduce_weight(
    PARTIAL,
    DW,
    D: tl.constexpr,
    GROUPS,
    INPUT_DTYPE: tl.constexpr,
    CAST_DW_TO_INPUT: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    cols = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
    col_ok = cols < D
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for g0 in range(0, GROUPS, BLOCK_G):
        g = (g0 + tl.arange(0, BLOCK_G)).to(tl.int64)
        mask = (g[:, None] < GROUPS) & col_ok[None, :]
        acc += tl.sum(
            tl.load(PARTIAL + g[:, None] * D + cols[None, :], mask=mask, other=0).to(tl.float32),
            axis=0,
        )
    out = acc.to(INPUT_DTYPE).to(DW.dtype.element_ty) if CAST_DW_TO_INPUT else acc.to(DW.dtype.element_ty)
    tl.store(DW + cols, out, mask=col_ok)


def uniform_rms_norm_row_stride(tensor: torch.Tensor, width: int) -> int | None:
    """Return the constant stride between consecutive rows if uniform, else None."""
    if tensor.ndim == 0 or tensor.shape[-1] != width or tensor.stride(-1) != 1:
        return None
    if tensor.ndim == 1:
        return width
    row_stride: int | None = None
    expected = width
    for size, stride in zip(reversed(tensor.shape[:-1]), reversed(tensor.stride()[:-1])):
        if row_stride is None:
            if stride < 0:
                return None
            row_stride = stride
            expected = stride * size
        elif size > 1 and stride != expected:
            return None
        elif size > 1:
            expected *= size
    return width if row_stride is None else row_stride


def resolve_rms_norm_layout(
    tensor: torch.Tensor,
    width: int,
) -> tuple[torch.Tensor, bool, int, int, int]:
    """Resolve ``tensor`` into a zero-copy layout tuple for SM100 RMSNorm kernels.

    Returns ``(view_tensor, is_contig, heads, token_stride, row_stride)``.
    Contiguous tensors use ``is_contig=True``; 3D ``[T, HEADS, D]`` views with unit
    last stride and non-negative strides avoid ``.contiguous()`` packing via
    ``(heads, token_stride, row_stride)``; uniform-row-stride views use
    ``heads=0, row_stride=...``; anything else falls back to ``.contiguous()``.
    """
    if tensor.is_contiguous():
        return tensor, True, 0, 0, width
    if tensor.ndim == 3 and tensor.stride(-1) == 1 and tensor.stride(0) >= 0 and tensor.stride(1) >= 0:
        heads = tensor.shape[1]
        token_stride = tensor.stride(0)
        row_stride = tensor.stride(1)
        if heads == 1:
            return tensor, False, 0, 0, token_stride
        if token_stride == heads * row_stride:
            return tensor, False, 0, 0, row_stride
        return tensor, False, heads, token_stride, row_stride
    row_stride = uniform_rms_norm_row_stride(tensor, width)
    if row_stride is not None:
        return tensor, False, 0, 0, row_stride
    packed = tensor.reshape(-1, width).contiguous()
    return packed, True, 0, 0, width


def can_use_int32_offsets(
    rows: int,
    width: int,
    is_contig: bool,
    heads: int,
    row_stride: int,
    token_stride: int,
) -> bool:
    """Return True iff both output and strided/uniform input offsets fit in signed int32."""
    if (rows + 16) * width >= 0x7FFF_FFFF:
        return False
    if is_contig:
        return True
    if heads:
        tokens = rows // heads
        return ((tokens + 16) * token_stride + heads * row_stride) < 0x7FFF_FFFF
    return (rows + 16) * row_stride < 0x7FFF_FFFF


# ============================================================================
# SM100 CuTe DSL 5-Slice (4x1024 + 512) H=4608 Forward & Fused-Add Kernels
# ============================================================================
#
# Why a dedicated SM100 CuTe DSL schedule for H=4608:
# - Triton's B=8192 / num_warps=8 path masks off 3,584/8,192 lanes (43.75% dead
#   threads/registers) and lowers the 5-iteration `tl.gather` loop in `_norm_sum`
#   into 11 full-CTA `bar.sync` barriers (only 4 resident CTAs/SM -> 1.36x slower
#   than `quack_rms` on long prefill L=64K..512K).
# - H=4608 decomposes into exactly 18 unmasked 256-element warp chunks
#   (4+4+4+4+2 = 18 = 2 warps * 9 chunks/warp, 100% active lanes, 0 masks).
# - Warp 0 owns even sub-chunks (0, 2) of slices 0..3 + sub-chunk 0 of slice 4;
#   Warp 1 owns odd sub-chunks (1, 3) of slices 0..3 + sub-chunk 1 of slice 4.
#   After 1 single 2-warp barrier exchanging 5 FP32 partial sums, both warps
#   evaluate the exact bit-for-bit same 4-warp butterfly + 5-slice ordered tree
#   as `_sm100_rms_norm_resident_fast` (0-ULP identical across all M=1..524288+).
# - Issuing 9x 16B `cp.async.cg.L2::256B` in 5 slice-aligned commit groups into
#   9.28 KiB SMEM overlaps slice 0..3 reductions with HBM arrival while holding
#   registers at 35-36/thread (40 for fused-add; zero spills, ~22 independent
#   resident CTAs/SM = 44 warps/SM), keeping L1 dedicated to the 9.2 KiB weight
#   vector and streaming outputs via `st.global.cs.v4.u32` (zero L2 RFO pollution).


def _cute_4608_cache() -> dict[tuple[Any, ...], Any]:
    cache = getattr(_cute_4608_cache, "_store", None)
    if cache is None:
        cache = {}
        _cute_4608_cache._store = cache
    return cache


def _cute_4608_cls_holder() -> list[tuple[type, type] | None]:
    holder = getattr(_cute_4608_cls_holder, "_holder", None)
    if holder is None:
        holder = [None]
        _cute_4608_cls_holder._holder = holder
    return holder


def _as_base_2d_view_4608(tensor: torch.Tensor) -> torch.Tensor:
    """Zero-copy (1, 4608) view anchoring the tensor's exact base data_ptr()."""
    return tensor.as_strided((1, _CUTE_4608_WIDTH), (_CUTE_4608_WIDTH, 1), tensor.storage_offset())


def is_sm100_cute_rms_norm_4608_eligible(
    width: int,
    x: torch.Tensor,
    w: torch.Tensor | None,
    out: torch.Tensor,
    *,
    use_rsqrt: bool,
    use_gemma_sum: bool,
    heads: int,
    row_stride: int,
    token_stride: int,
) -> bool:
    """Return True iff inputs satisfy zero-copy 16B-aligned SM100 CuTe H=4608 forward."""
    if width != _CUTE_4608_WIDTH or not use_rsqrt or not use_gemma_sum:
        return False
    if x.dtype is not torch.bfloat16 or out.dtype is not torch.bfloat16:
        return False
    if not out.is_contiguous():
        return False
    if (x.data_ptr() & 15) != 0 or (out.data_ptr() & 15) != 0:
        return False
    if (
        row_stride < 0
        or (row_stride & 7) != 0
        or (heads != 0 and (token_stride < 0 or (token_stride & 7) != 0))
    ):
        return False
    if w is not None:
        if (
            not w.is_contiguous()
            or w.dtype not in (torch.bfloat16, torch.float32)
            or (w.data_ptr() & 15) != 0
        ):
            return False
    return True


def is_sm100_cute_fused_add_rms_norm_4608_eligible(
    width: int,
    x: torch.Tensor,
    r: torch.Tensor,
    w: torch.Tensor | None,
    e: torch.Tensor | None,
    out: torch.Tensor,
    added: torch.Tensor,
    *,
    use_rsqrt: bool,
    use_gemma_sum: bool,
    x_rs: int,
    r_rs: int,
    e_rs: int,
) -> bool:
    """Return True iff inputs satisfy zero-copy 16B-aligned SM100 CuTe H=4608 fused-add forward."""
    if not is_sm100_cute_rms_norm_4608_eligible(
        width,
        x,
        w,
        out,
        use_rsqrt=use_rsqrt,
        use_gemma_sum=use_gemma_sum,
        heads=0,
        row_stride=x_rs,
        token_stride=0,
    ):
        return False
    if r.dtype is not torch.bfloat16 or added.dtype is not torch.bfloat16:
        return False
    if not added.is_contiguous():
        return False
    if (r.data_ptr() & 15) != 0 or (added.data_ptr() & 15) != 0 or r_rs < 0 or (r_rs & 7) != 0:
        return False
    if e is not None:
        if e.dtype is not torch.bfloat16 or (e.data_ptr() & 15) != 0 or e_rs < 0 or (e_rs & 7) != 0:
            return False
    return True


def _build_cute_4608_fwd_classes() -> tuple[type, type]:
    """Construct SM100 CuTe DSL H=4608 forward & fused-add classes lazily."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.typing import Float32, Int32, Int64, Uint32

    from .cute_ptx_math import (
        _add_rn,
        _bf16x2_add_rn,
        _div_full,
        _fma_rn,
        _mul_rn,
        _pack_bf16x2,
        _unpack_bf16x2,
        _warp_sum_f32,
    )
    from .cute_ptx_mem import (
        cp_async_cg_256,
        cp_async_commit,
        cp_async_wait_group,
        ld_global_cs_v4_u32,
        ld_global_v4_f32,
        ld_global_v4_u32,
        ld_shared_f32,
        ld_shared_v4_u32,
        st_global_cs_v4_u32,
        st_shared_f32,
        st_shared_v4_u32,
    )

    # 9216 bytes (4608 BF16) for row SMEM + 64 bytes (2 warps x 8 FP32) for reduction exchange.
    _ROW_SMEM_BYTES = 9216
    _RED_SMEM_BYTES = 64
    _TOTAL_SMEM_BYTES = _ROW_SMEM_BYTES + _RED_SMEM_BYTES

    def _chunk_sum_sq(u0, u1, u2, u3):
        """Bit-exact match to Triton's 8-element f32x2 sum-of-squares leaf tree."""
        e0, e1 = _unpack_bf16x2(u0)
        e2, e3 = _unpack_bf16x2(u1)
        e4, e5 = _unpack_bf16x2(u2)
        e6, e7 = _unpack_bf16x2(u3)
        a_ev = _fma_rn(e0, e0, _mul_rn(e2, e2))
        a_od = _fma_rn(e1, e1, _mul_rn(e3, e3))
        b_ev = _fma_rn(e4, e4, _mul_rn(e6, e6))
        b_od = _fma_rn(e5, e5, _mul_rn(e7, e7))
        return _add_rn(_add_rn(a_ev, b_ev), _add_rn(a_od, b_od))

    @cute.jit
    def _finish_5slice_inv(sr_base, wid, lane, p0, p1, p2, p3, p4, eps):
        """Exchange 5 FP32 partials across the 2 warps via 1 barrier and compute exact rsqrt."""
        if lane == Int32(0):
            mb = sr_base + Uint32(wid * Int32(32))
            st_shared_f32(mb, p0)
            st_shared_f32(mb + Uint32(4), p1)
            st_shared_f32(mb + Uint32(8), p2)
            st_shared_f32(mb + Uint32(12), p3)
            st_shared_f32(mb + Uint32(16), p4)
        cute.arch.barrier()

        s0 = _add_rn(ld_shared_f32(sr_base + Uint32(0)), ld_shared_f32(sr_base + Uint32(32)))
        s1 = _add_rn(ld_shared_f32(sr_base + Uint32(4)), ld_shared_f32(sr_base + Uint32(36)))
        s2 = _add_rn(ld_shared_f32(sr_base + Uint32(8)), ld_shared_f32(sr_base + Uint32(40)))
        s3 = _add_rn(ld_shared_f32(sr_base + Uint32(12)), ld_shared_f32(sr_base + Uint32(44)))
        s4 = _add_rn(ld_shared_f32(sr_base + Uint32(16)), ld_shared_f32(sr_base + Uint32(48)))
        total = _add_rn(_add_rn(_add_rn(_add_rn(s0, s1), s2), s3), s4)
        return cute.math.rsqrt(_add_rn(_div_full(total, Float32(4608.0)), eps), fastmath=True)

    def _emit_chunk(u0, u1, u2, u3, w_addr, inv, out_addr, has_weight, w_is_fp32, zero_centered):
        e0, e1 = _unpack_bf16x2(u0)
        e2, e3 = _unpack_bf16x2(u1)
        e4, e5 = _unpack_bf16x2(u2)
        e6, e7 = _unpack_bf16x2(u3)

        y0 = _mul_rn(e0, inv)
        y1 = _mul_rn(e1, inv)
        y2 = _mul_rn(e2, inv)
        y3 = _mul_rn(e3, inv)
        y4 = _mul_rn(e4, inv)
        y5 = _mul_rn(e5, inv)
        y6 = _mul_rn(e6, inv)
        y7 = _mul_rn(e7, inv)

        if cutlass.const_expr(has_weight):
            if cutlass.const_expr(w_is_fp32):
                w0, w1, w2, w3 = ld_global_v4_f32(w_addr)
                w4, w5, w6, w7 = ld_global_v4_f32(w_addr + Int64(16))
            else:
                wu0, wu1, wu2, wu3 = ld_global_v4_u32(w_addr)
                w0, w1 = _unpack_bf16x2(wu0)
                w2, w3 = _unpack_bf16x2(wu1)
                w4, w5 = _unpack_bf16x2(wu2)
                w6, w7 = _unpack_bf16x2(wu3)
            if cutlass.const_expr(zero_centered):
                one = Float32(1.0)
                w0 = _add_rn(one, w0)
                w1 = _add_rn(one, w1)
                w2 = _add_rn(one, w2)
                w3 = _add_rn(one, w3)
                w4 = _add_rn(one, w4)
                w5 = _add_rn(one, w5)
                w6 = _add_rn(one, w6)
                w7 = _add_rn(one, w7)
            y0 = _mul_rn(y0, w0)
            y1 = _mul_rn(y1, w1)
            y2 = _mul_rn(y2, w2)
            y3 = _mul_rn(y3, w3)
            y4 = _mul_rn(y4, w4)
            y5 = _mul_rn(y5, w5)
            y6 = _mul_rn(y6, w6)
            y7 = _mul_rn(y7, w7)

        o0 = _pack_bf16x2(y0, y1)
        o1 = _pack_bf16x2(y2, y3)
        o2 = _pack_bf16x2(y4, y5)
        o3 = _pack_bf16x2(y6, y7)
        st_global_cs_v4_u32(out_addr, o0, o1, o2, o3)

    def _add_store_sum_chunk(
        xp, rp, ep, ap, sp, k_idx, has_extra
    ):
        off_i64 = Int64(k_idx * 1024)
        off_u32 = Uint32(k_idx * 1024)
        x0, x1, x2, x3 = ld_global_cs_v4_u32(xp + off_i64)
        r0, r1, r2, r3 = ld_global_cs_v4_u32(rp + off_i64)
        if cutlass.const_expr(has_extra):
            e0, e1, e2, e3 = ld_global_cs_v4_u32(ep + off_i64)
            x0 = _bf16x2_add_rn(x0, e0)
            x1 = _bf16x2_add_rn(x1, e1)
            x2 = _bf16x2_add_rn(x2, e2)
            x3 = _bf16x2_add_rn(x3, e3)
        a0 = _bf16x2_add_rn(x0, r0)
        a1 = _bf16x2_add_rn(x1, r1)
        a2 = _bf16x2_add_rn(x2, r2)
        a3 = _bf16x2_add_rn(x3, r3)
        st_global_cs_v4_u32(ap + off_i64, a0, a1, a2, a3)
        st_shared_v4_u32(sp + off_u32, a0, a1, a2, a3)
        return _warp_sum_f32(_chunk_sum_sq(a0, a1, a2, a3))

    class _Sm100RmsNorm4608Fwd:
        def __init__(
            self,
            has_weight: bool,
            w_is_fp32: bool,
            zero_centered: bool,
            has_3d_stride: bool,
        ):
            self.has_weight = bool(has_weight)
            self.w_is_fp32 = bool(w_is_fp32 and has_weight)
            self.zero_centered = bool(zero_centered and has_weight)
            self.has_3d_stride = bool(has_3d_stride)

        @cute.jit
        def __call__(
            self,
            mX,
            mW,
            mY,
            rows,
            row_stride,
            token_stride,
            heads,
            eps,
            stream,
        ):
            self.kernel(
                mX.iterator.toint(),
                mW.iterator.toint(),
                mY.iterator.toint(),
                row_stride,
                token_stride,
                heads,
                eps,
            ).launch(
                grid=(rows, 1, 1),
                block=(64, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            x_base,
            w_base,
            y_base,
            row_stride,
            token_stride,
            heads,
            eps,
        ):
            smem_ptr = cute.arch.alloc_smem(cutlass.Uint8, _TOTAL_SMEM_BYTES, alignment=128)
            sx_base = Uint32(smem_ptr.toint())
            sr_base = sx_base + Uint32(_ROW_SMEM_BYTES)

            row64 = Int64(cute.arch.block_idx()[0])
            tid = Int32(cute.arch.thread_idx()[0])
            wid = tid >> Int32(5)
            lane = tid & Int32(31)

            if cutlass.const_expr(self.has_3d_stride):
                heads64 = Int64(heads)
                x_row_off = (row64 // heads64) * token_stride + (row64 % heads64) * row_stride
            else:
                x_row_off = row64 * row_stride

            col0_i32 = wid * Int32(256) + lane * Int32(8)
            col0 = Int64(col0_i32)
            xp = x_base + (x_row_off + col0) * Int64(2)
            sp = sx_base + Uint32(col0_i32 * Int32(2))

            # Issue all 9 16B cp.async transfers upfront in 5 slice-aligned groups so
            # all HBM requests fly in parallel while slice 0..3 reductions overlap arrival.
            cp_async_cg_256(sp + Uint32(0), xp + Int64(0))
            cp_async_cg_256(sp + Uint32(1024), xp + Int64(1024))
            cp_async_commit()
            cp_async_cg_256(sp + Uint32(2048), xp + Int64(2048))
            cp_async_cg_256(sp + Uint32(3072), xp + Int64(3072))
            cp_async_commit()
            cp_async_cg_256(sp + Uint32(4096), xp + Int64(4096))
            cp_async_cg_256(sp + Uint32(5120), xp + Int64(5120))
            cp_async_commit()
            cp_async_cg_256(sp + Uint32(6144), xp + Int64(6144))
            cp_async_cg_256(sp + Uint32(7168), xp + Int64(7168))
            cp_async_commit()
            cp_async_cg_256(sp + Uint32(8192), xp + Int64(8192))
            cp_async_commit()

            cp_async_wait_group(4)
            p0 = _add_rn(
                _warp_sum_f32(_chunk_sum_sq(*ld_shared_v4_u32(sp + Uint32(0)))),
                _warp_sum_f32(_chunk_sum_sq(*ld_shared_v4_u32(sp + Uint32(1024)))),
            )
            cp_async_wait_group(3)
            p1 = _add_rn(
                _warp_sum_f32(_chunk_sum_sq(*ld_shared_v4_u32(sp + Uint32(2048)))),
                _warp_sum_f32(_chunk_sum_sq(*ld_shared_v4_u32(sp + Uint32(3072)))),
            )
            cp_async_wait_group(2)
            p2 = _add_rn(
                _warp_sum_f32(_chunk_sum_sq(*ld_shared_v4_u32(sp + Uint32(4096)))),
                _warp_sum_f32(_chunk_sum_sq(*ld_shared_v4_u32(sp + Uint32(5120)))),
            )
            cp_async_wait_group(1)
            p3 = _add_rn(
                _warp_sum_f32(_chunk_sum_sq(*ld_shared_v4_u32(sp + Uint32(6144)))),
                _warp_sum_f32(_chunk_sum_sq(*ld_shared_v4_u32(sp + Uint32(7168)))),
            )
            cp_async_wait_group(0)
            p4 = _warp_sum_f32(_chunk_sum_sq(*ld_shared_v4_u32(sp + Uint32(8192))))

            inv = _finish_5slice_inv(sr_base, wid, lane, p0, p1, p2, p3, p4, eps)

            w_elem_bytes = Int64(4) if cutlass.const_expr(self.w_is_fp32) else Int64(2)
            wp = w_base + col0 * w_elem_bytes
            w_step = Int64(512) * w_elem_bytes
            yp = y_base + (row64 * Int64(4608) + col0) * Int64(2)
            for k in cutlass.range_constexpr(9):
                u0, u1, u2, u3 = ld_shared_v4_u32(sp + Uint32(k * 1024))
                _emit_chunk(
                    u0,
                    u1,
                    u2,
                    u3,
                    wp + Int64(k) * w_step,
                    inv,
                    yp + Int64(k * 1024),
                    self.has_weight,
                    self.w_is_fp32,
                    self.zero_centered,
                )

    class _Sm100FusedAddRmsNorm4608Fwd:
        def __init__(
            self,
            has_weight: bool,
            w_is_fp32: bool,
            zero_centered: bool,
            has_extra: bool,
        ):
            self.has_weight = bool(has_weight)
            self.w_is_fp32 = bool(w_is_fp32 and has_weight)
            self.zero_centered = bool(zero_centered and has_weight)
            self.has_extra = bool(has_extra)

        @cute.jit
        def __call__(
            self,
            mX,
            mR,
            mW,
            mE,
            mY,
            mAdded,
            rows,
            x_rs,
            r_rs,
            e_rs,
            eps,
            stream,
        ):
            self.kernel(
                mX.iterator.toint(),
                mR.iterator.toint(),
                mW.iterator.toint(),
                mE.iterator.toint(),
                mY.iterator.toint(),
                mAdded.iterator.toint(),
                x_rs,
                r_rs,
                e_rs,
                eps,
            ).launch(
                grid=(rows, 1, 1),
                block=(64, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            x_base,
            r_base,
            w_base,
            e_base,
            y_base,
            add_base,
            x_rs,
            r_rs,
            e_rs,
            eps,
        ):
            smem_ptr = cute.arch.alloc_smem(cutlass.Uint8, _TOTAL_SMEM_BYTES, alignment=128)
            sx_base = Uint32(smem_ptr.toint())
            sr_base = sx_base + Uint32(_ROW_SMEM_BYTES)

            row64 = Int64(cute.arch.block_idx()[0])
            tid = Int32(cute.arch.thread_idx()[0])
            wid = tid >> Int32(5)
            lane = tid & Int32(31)

            col0_i32 = wid * Int32(256) + lane * Int32(8)
            col0 = Int64(col0_i32)
            xp = x_base + (row64 * x_rs + col0) * Int64(2)
            rp = r_base + (row64 * r_rs + col0) * Int64(2)
            ep = e_base + (row64 * e_rs + col0) * Int64(2)
            ap = add_base + (row64 * Int64(4608) + col0) * Int64(2)
            sp = sx_base + Uint32(col0_i32 * Int32(2))

            def _add_pair_sum(k0_idx, k1_idx):
                o0 = Int64(k0_idx * 1024)
                o1 = Int64(k1_idx * 1024)
                u0 = Uint32(k0_idx * 1024)
                u1 = Uint32(k1_idx * 1024)
                x0, x1, x2, x3 = ld_global_cs_v4_u32(xp + o0)
                r0, r1, r2, r3 = ld_global_cs_v4_u32(rp + o0)
                y0, y1, y2, y3 = ld_global_cs_v4_u32(xp + o1)
                q0, q1, q2, q3 = ld_global_cs_v4_u32(rp + o1)
                if cutlass.const_expr(self.has_extra):
                    e0, e1, e2, e3 = ld_global_cs_v4_u32(ep + o0)
                    f0, f1, f2, f3 = ld_global_cs_v4_u32(ep + o1)
                    x0 = _bf16x2_add_rn(x0, e0)
                    x1 = _bf16x2_add_rn(x1, e1)
                    x2 = _bf16x2_add_rn(x2, e2)
                    x3 = _bf16x2_add_rn(x3, e3)
                    y0 = _bf16x2_add_rn(y0, f0)
                    y1 = _bf16x2_add_rn(y1, f1)
                    y2 = _bf16x2_add_rn(y2, f2)
                    y3 = _bf16x2_add_rn(y3, f3)
                a0 = _bf16x2_add_rn(x0, r0)
                a1 = _bf16x2_add_rn(x1, r1)
                a2 = _bf16x2_add_rn(x2, r2)
                a3 = _bf16x2_add_rn(x3, r3)
                b0 = _bf16x2_add_rn(y0, q0)
                b1 = _bf16x2_add_rn(y1, q1)
                b2 = _bf16x2_add_rn(y2, q2)
                b3 = _bf16x2_add_rn(y3, q3)
                st_global_cs_v4_u32(ap + o0, a0, a1, a2, a3)
                st_shared_v4_u32(sp + u0, a0, a1, a2, a3)
                st_global_cs_v4_u32(ap + o1, b0, b1, b2, b3)
                st_shared_v4_u32(sp + u1, b0, b1, b2, b3)
                return _add_rn(
                    _warp_sum_f32(_chunk_sum_sq(a0, a1, a2, a3)),
                    _warp_sum_f32(_chunk_sum_sq(b0, b1, b2, b3)),
                )

            p0 = _add_pair_sum(0, 1)
            p1 = _add_pair_sum(2, 3)
            p2 = _add_pair_sum(4, 5)
            p3 = _add_pair_sum(6, 7)
            p4 = _add_store_sum_chunk(xp, rp, ep, ap, sp, 8, self.has_extra)

            inv = _finish_5slice_inv(sr_base, wid, lane, p0, p1, p2, p3, p4, eps)

            w_elem_bytes = Int64(4) if cutlass.const_expr(self.w_is_fp32) else Int64(2)
            wp = w_base + col0 * w_elem_bytes
            w_step = Int64(512) * w_elem_bytes
            yp = y_base + (row64 * Int64(4608) + col0) * Int64(2)
            for k in cutlass.range_constexpr(9):
                u0, u1, u2, u3 = ld_shared_v4_u32(sp + Uint32(k * 1024))
                _emit_chunk(
                    u0,
                    u1,
                    u2,
                    u3,
                    wp + Int64(k) * w_step,
                    inv,
                    yp + Int64(k * 1024),
                    self.has_weight,
                    self.w_is_fp32,
                    self.zero_centered,
                )

    return _Sm100RmsNorm4608Fwd, _Sm100FusedAddRmsNorm4608Fwd


def _get_cute_4608_fwd_runner(
    has_weight: bool,
    w_is_fp32: bool,
    zero_centered: bool,
    has_3d_stride: bool,
) -> Any:
    eff_w_fp32 = bool(w_is_fp32 and has_weight)
    eff_zc = bool(zero_centered and has_weight)
    key = ("fwd", bool(has_weight), eff_w_fp32, eff_zc, bool(has_3d_stride))
    cache = _cute_4608_cache()
    runner = cache.get(key)
    if runner is not None:
        return runner
    with _CUTE_4608_COMPILE_LOCK:
        runner = cache.get(key)
        if runner is not None:
            return runner

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            holder = _cute_4608_cls_holder()
            if holder[0] is None:
                holder[0] = _build_cute_4608_fwd_classes()
            cls = holder[0][0]
            bf16 = cutlass.BFloat16
            f32 = cutlass.Float32
            wdtype = f32 if eff_w_fp32 else bf16
            mX = cute.runtime.make_fake_tensor(
                bf16, (1, _CUTE_4608_WIDTH), stride=(_CUTE_4608_WIDTH, 1), assumed_align=16
            )
            mW = cute.runtime.make_fake_tensor(
                wdtype, (_CUTE_4608_WIDTH,), stride=(1,), assumed_align=16
            )
            mY = cute.runtime.make_fake_tensor(
                bf16, (1, _CUTE_4608_WIDTH), stride=(_CUTE_4608_WIDTH, 1), assumed_align=16
            )
            return cute.compile(
                cls(has_weight, eff_w_fp32, eff_zc, has_3d_stride),
                mX,
                mW,
                mY,
                cutlass.Int32(1),
                cutlass.Int64(_CUTE_4608_WIDTH),
                cutlass.Int64(0),
                cutlass.Int32(0),
                f32(1e-6),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )

        runner = load_or_compile_cute_aot(
            key_parts=("sm100_rms_norm_4608_fwd_v1", *key),
            source_files=(
                Path(__file__),
                Path(__file__).with_name("cute_ptx_math.py"),
                Path(__file__).with_name("cute_ptx_mem.py"),
            ),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        cache[key] = runner
        return runner


def _get_cute_4608_fused_add_runner(
    has_weight: bool,
    w_is_fp32: bool,
    zero_centered: bool,
    has_extra: bool,
) -> Any:
    eff_w_fp32 = bool(w_is_fp32 and has_weight)
    eff_zc = bool(zero_centered and has_weight)
    key = ("fused_add", bool(has_weight), eff_w_fp32, eff_zc, bool(has_extra))
    cache = _cute_4608_cache()
    runner = cache.get(key)
    if runner is not None:
        return runner
    with _CUTE_4608_COMPILE_LOCK:
        runner = cache.get(key)
        if runner is not None:
            return runner

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            holder = _cute_4608_cls_holder()
            if holder[0] is None:
                holder[0] = _build_cute_4608_fwd_classes()
            cls = holder[0][1]
            bf16 = cutlass.BFloat16
            f32 = cutlass.Float32
            wdtype = f32 if eff_w_fp32 else bf16
            mX = cute.runtime.make_fake_tensor(
                bf16, (1, _CUTE_4608_WIDTH), stride=(_CUTE_4608_WIDTH, 1), assumed_align=16
            )
            mR = cute.runtime.make_fake_tensor(
                bf16, (1, _CUTE_4608_WIDTH), stride=(_CUTE_4608_WIDTH, 1), assumed_align=16
            )
            mW = cute.runtime.make_fake_tensor(
                wdtype, (_CUTE_4608_WIDTH,), stride=(1,), assumed_align=16
            )
            mE = cute.runtime.make_fake_tensor(
                bf16, (1, _CUTE_4608_WIDTH), stride=(_CUTE_4608_WIDTH, 1), assumed_align=16
            )
            mY = cute.runtime.make_fake_tensor(
                bf16, (1, _CUTE_4608_WIDTH), stride=(_CUTE_4608_WIDTH, 1), assumed_align=16
            )
            mAdded = cute.runtime.make_fake_tensor(
                bf16, (1, _CUTE_4608_WIDTH), stride=(_CUTE_4608_WIDTH, 1), assumed_align=16
            )
            return cute.compile(
                cls(has_weight, eff_w_fp32, eff_zc, has_extra),
                mX,
                mR,
                mW,
                mE,
                mY,
                mAdded,
                cutlass.Int32(1),
                cutlass.Int64(_CUTE_4608_WIDTH),
                cutlass.Int64(_CUTE_4608_WIDTH),
                cutlass.Int64(_CUTE_4608_WIDTH),
                f32(1e-6),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )

        runner = load_or_compile_cute_aot(
            key_parts=("sm100_fused_add_rms_norm_4608_fwd_v1", *key),
            source_files=(
                Path(__file__),
                Path(__file__).with_name("cute_ptx_math.py"),
                Path(__file__).with_name("cute_ptx_mem.py"),
            ),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        cache[key] = runner
        return runner


def precompile_sm100_rms_norm_4608(
    device: torch.device | int | None = None,
) -> int:
    """Precompile production Inkling-2 SM100 CuTe H=4608 RMSNorm AOT binaries."""
    if device is not None:
        torch.cuda.set_device(device)
    configs = (
        (True, False, False, False),  # BF16 weight, contiguous / uniform stride
        (True, True, False, False),   # FP32 weight, contiguous / uniform stride
    )
    for cfg in configs:
        _get_cute_4608_fwd_runner(*cfg)
    return len(configs)


def sm100_rms_norm_forward(
    hidden_states: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float = 1e-6,
    *,
    zero_centered: bool = False,
    use_rsqrt: bool = True,
    use_gemma_sum: bool = True,
    resolved_layout: tuple[torch.Tensor, bool, int, int, int] | None = None,
) -> torch.Tensor:
    """Execute invariant SM100 RMSNorm forward on contiguous or 3D strided views.

    Expects validated CUDA BF16 ``hidden_states`` on SM(10, 0) with ``shape[-1]``
    in ``SM100_RMS_NORM_WIDTHS``.
    """
    if hidden_states.ndim == 0:
        raise ValueError("SM100 RMSNorm requires at least 1D hidden_states")
    width = int(hidden_states.shape[-1])
    _validate_sm100_rms_norm_width(width, operation="SM100 RMSNorm")
    out = torch.empty(hidden_states.shape, device=hidden_states.device, dtype=hidden_states.dtype)
    if hidden_states.numel() == 0:
        return out
    rows = hidden_states.numel() // width
    if resolved_layout is None:
        x, is_contig, heads, token_stride, row_stride = resolve_rms_norm_layout(hidden_states, width)
    else:
        x, is_contig, heads, token_stride, row_stride = resolved_layout
    has_weight = weight is not None
    w = weight.contiguous() if has_weight else x
    use_int32 = can_use_int32_offsets(rows, width, is_contig, heads, row_stride, token_stride)

    evict_w = rows > 256
    with torch.cuda.device(x.device):
        # Triton num_warps=4 matches H=4608 P-D-F 0-ULP and beats the 2-warp CuTe 4608 fwd schedule
        # on both B200 (36.91->34.80us) and GB300 (36.00->33.89us); fused-add also uses Triton for 0-ULP parity.
        if width > 1024:
            if width <= 4096:
                block_size = 2048 if (width == 2048 and use_rsqrt) else 4096
                num_warps = 8 if (block_size == 2048 and use_gemma_sum and rows <= 256) else 4
            elif width <= 8192:
                block_size = 8192
                num_warps = 4
            else:
                raise ValueError(f"unsupported SM100 RMSNorm width: {width}")
            if width > block_size:
                raise ValueError(
                    f"SM100 RMSNorm width {width} exceeds block size {block_size}"
                )
            _sm100_rms_norm_resident_fast[(rows,)](
                x,
                w,
                out,
                float(eps),
                row_stride,
                token_stride,
                H=width,
                HAS_WEIGHT=has_weight,
                B=block_size,
                ZERO_CENTERED=zero_centered,
                USE_RSQRT=use_rsqrt,
                USE_GEMMA_SUM=use_gemma_sum,
                IS_CONTIG=is_contig,
                HEADS=heads,
                USE_INT32=use_int32,
                EVICT_W=evict_w,
                num_warps=num_warps,
            )
            return out

        if width == 128:
            if rows == 1:
                _sm100_rms_norm_resident_fast[(1,)](
                    x,
                    w,
                    out,
                    float(eps),
                    row_stride,
                    token_stride,
                    H=128,
                    HAS_WEIGHT=has_weight,
                    B=128,
                    ZERO_CENTERED=zero_centered,
                    USE_RSQRT=use_rsqrt,
                    USE_GEMMA_SUM=use_gemma_sum,
                    IS_CONTIG=is_contig,
                    HEADS=heads,
                    USE_INT32=use_int32,
                    EVICT_W=False,
                    num_warps=1,
                )
                return out
            # Keep block_r == num_warps so every 128-wide row maps onto a single
            # 32-lane warp (4 elems/thread, 5-stage butterfly, zero bar.sync),
            # matching rows == 1 (B=128, num_warps=1) at exact FP32 0-ULP.
            # Using block_r > num_warps (e.g. 8, 4) splits a warp across 2 rows
            # (16 lanes/row, 4-stage butterfly), changing the FP32 reduction tree.
            if rows < 32:
                block_r, num_warps = 2, 2
            elif rows <= 2048:
                block_r, num_warps = 4, 4
            else:
                block_r, num_warps = 8, 8
        elif width == 256:
            if rows == 1:
                _sm100_rms_norm_resident_fast[(1,)](
                    x,
                    w,
                    out,
                    float(eps),
                    row_stride,
                    token_stride,
                    H=256,
                    HAS_WEIGHT=has_weight,
                    B=256,
                    ZERO_CENTERED=zero_centered,
                    USE_RSQRT=use_rsqrt,
                    USE_GEMMA_SUM=use_gemma_sum,
                    IS_CONTIG=is_contig,
                    HEADS=heads,
                    USE_INT32=use_int32,
                    EVICT_W=False,
                    num_warps=1,
                )
                return out
            if rows < 32:
                block_r, num_warps = 2, 2
            elif rows <= 2048:
                block_r, num_warps = 4, 4
            else:
                block_r = 8
                num_warps = 4 if (not has_weight and rows >= 524288) else 2
        elif width == 512:
            if rows == 1:
                _sm100_rms_norm_resident_fast[(1,)](
                    x,
                    w,
                    out,
                    float(eps),
                    row_stride,
                    token_stride,
                    H=512,
                    HAS_WEIGHT=has_weight,
                    B=512,
                    ZERO_CENTERED=zero_centered,
                    USE_RSQRT=use_rsqrt,
                    USE_GEMMA_SUM=use_gemma_sum,
                    IS_CONTIG=is_contig,
                    HEADS=heads,
                    USE_INT32=use_int32,
                    EVICT_W=False,
                    num_warps=2,
                )
                return out
            if rows <= 256:
                block_r = 4 if (rows == 256 and not has_weight) else 2
                num_warps = 4
            elif not has_weight:
                block_r, num_warps = 4, 4
            elif rows <= 2048:
                block_r, num_warps = 4, 2
            elif rows <= 1048576:
                block_r, num_warps = 8, 4
            else:
                block_r, num_warps = 16, 8
        else:
            raise ValueError(f"unsupported SM100 RMSNorm width: {width}")

        _sm100_rms_norm_block_2d_direct[(triton.cdiv(rows, block_r),)](
            x,
            w,
            out,
            rows,
            float(eps),
            row_stride,
            token_stride,
            H=width,
            HAS_WEIGHT=has_weight,
            ZERO_CENTERED=zero_centered,
            USE_RSQRT=use_rsqrt,
            IS_CONTIG=is_contig,
            HEADS=heads,
            BLOCK_R=block_r,
            USE_INT32=use_int32,
            ALIGNED=(rows % block_r == 0),
            EVICT_W=evict_w,
            DIRECT_W=(width <= 256 or block_r <= num_warps),
            num_warps=num_warps,
        )
    return out


def _resolve_uniform_row_layout(
    tensor: torch.Tensor,
    width: int,
) -> tuple[torch.Tensor, bool, int]:
    """Resolve ``tensor`` into ``(view_or_packed, is_contig, row_stride)``."""
    if tensor.is_contiguous():
        return tensor, True, width
    row_stride = uniform_rms_norm_row_stride(tensor, width)
    if row_stride is not None:
        return tensor, False, row_stride
    packed = tensor.reshape(-1, width).contiguous()
    return packed, True, width


def sm100_fused_add_rms_norm_forward(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float = 1e-6,
    *,
    extra: torch.Tensor | None = None,
    zero_centered: bool = False,
    use_rsqrt: bool = True,
    use_gemma_sum: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute fused residual-add + SM100 RMSNorm forward with exact training parity.

    Matches ``added = ((x + extra).bfloat16() + residual).bfloat16()`` (or
    ``(x + residual).bfloat16()`` when ``extra is None``) followed by
    ``sm100_rms_norm_forward(added, weight, eps, ...)`` at 0-ULP.
    """
    if hidden_states.ndim == 0:
        raise ValueError("SM100 fused-add RMSNorm requires at least 1D hidden_states")
    width = int(hidden_states.shape[-1])
    _validate_sm100_rms_norm_width(width, operation="SM100 fused-add RMSNorm")
    out = torch.empty(hidden_states.shape, device=hidden_states.device, dtype=hidden_states.dtype)
    added = torch.empty(hidden_states.shape, device=hidden_states.device, dtype=hidden_states.dtype)
    if hidden_states.numel() == 0:
        return out, added

    rows = hidden_states.numel() // width
    x, x_contig, x_rs = _resolve_uniform_row_layout(hidden_states, width)
    r, r_contig, r_rs = _resolve_uniform_row_layout(residual, width)
    has_extra = extra is not None
    if has_extra:
        e, e_contig, e_rs = _resolve_uniform_row_layout(extra, width)
    else:
        e, e_contig, e_rs = x, True, width

    has_weight = weight is not None
    w = weight.contiguous() if has_weight else x

    if width > 4096:
        if width <= 8192:
            block_size = 8192
            num_warps = 4
            num_stages = 1
        else:
            raise ValueError(f"unsupported SM100 fused-add RMSNorm width: {width}")
    elif width > 1024:
        block_size = 2048 if (width == 2048 and use_rsqrt) else 4096
        if block_size == 2048 and use_gemma_sum:
            num_warps = 8 if (rows <= 256 or rows > 32768) else 4
            num_stages = 2
        else:
            num_warps = 4
            num_stages = 1
    elif width == 128:
        block_size = 128
        num_warps = 1
        num_stages = 1
    elif width == 256:
        block_size = 256
        num_warps = 1
        num_stages = 1
    elif width == 512:
        block_size = 512
        num_warps = 2
        num_stages = 1
    else:
        raise ValueError(f"unsupported SM100 fused-add RMSNorm width: {width}")
    if width > block_size:
        raise ValueError(
            f"SM100 fused-add RMSNorm width {width} exceeds block size {block_size}"
        )

    use_int32 = (
        can_use_int32_offsets(rows, block_size, x_contig, 0, x_rs, 0)
        and can_use_int32_offsets(rows, block_size, r_contig, 0, r_rs, 0)
        and (not has_extra or can_use_int32_offsets(rows, block_size, e_contig, 0, e_rs, 0))
    )

    evict_w = rows > 256
    with torch.cuda.device(x.device):
        # Triton num_warps=4 matches sm100_rms_norm_forward(added) at 0-ULP and beats CuTe fused-add 4608
        # by -12.3us B200 / -12.5us GB300 (54.29/50.56us vs 66.61/63.10us) via evict_first + max_contiguous(16).
        _sm100_fused_add_rms_norm_resident_fast[(rows,)](
            x,
            r,
            w,
            e,
            out,
            added,
            float(eps),
            x_rs,
            r_rs,
            e_rs,
            H=width,
            HAS_WEIGHT=has_weight,
            HAS_EXTRA=has_extra,
            B=block_size,
            ZERO_CENTERED=zero_centered,
            USE_RSQRT=use_rsqrt,
            USE_GEMMA_SUM=use_gemma_sum,
            X_CONTIG=x_contig,
            R_CONTIG=r_contig,
            E_CONTIG=e_contig,
            USE_INT32=use_int32,
            EVICT_W=evict_w,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out, added


def sm100_rms_norm_backward(
    hidden_states: torch.Tensor,
    grad_output: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    *,
    needs_input_grad: bool,
    needs_weight_grad: bool,
    zero_centered: bool = False,
    round_weight_to_input: bool = False,
    cast_dw_to_input_dtype: bool = False,
    wide_schedule: str = "fast",
    grad_added: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Execute dynamic fused SM100 RMSNorm backward on contiguous or 3D strided views.

    Expects validated CUDA BF16 ``hidden_states`` and ``grad_output`` of matching shape
    on SM(10, 0). Returns ``(dx, dw)`` with optional ``None`` entries when skipped.
    """
    if hidden_states.ndim == 0:
        raise ValueError("SM100 RMSNorm backward requires at least 1D hidden_states")
    width = int(hidden_states.shape[-1])
    _validate_sm100_rms_norm_width(width, operation="SM100 RMSNorm backward")
    need_dx = bool(needs_input_grad)
    has_weight = weight is not None
    need_dw = bool(needs_weight_grad and has_weight)
    if not need_dx and not need_dw:
        return None, None

    rows = hidden_states.numel() // width
    if rows == 0:
        dx = torch.empty(hidden_states.shape, device=hidden_states.device, dtype=hidden_states.dtype) if need_dx else None
        dw = torch.zeros_like(weight) if need_dw else None
        return dx, dw

    x, x_contig, x_heads, x_ts, x_rs = resolve_rms_norm_layout(hidden_states, width)
    g, g_contig, g_heads, g_ts, g_rs = resolve_rms_norm_layout(grad_output, width)
    w = weight.contiguous() if has_weight else x
    dx = torch.empty(hidden_states.shape, device=hidden_states.device, dtype=hidden_states.dtype) if need_dx else None
    dw = torch.empty_like(weight) if need_dw else None
    dx_ptr = x if dx is None else dx

    sm_count = _arch_sm_count(x.device)
    grad_added_fused = False
    with torch.cuda.device(x.device):
        if is_sm100_cute_rms_norm_bwd_eligible(
            width,
            x,
            g,
            w if has_weight else None,
            dx,
            dw,
            x_heads=x_heads,
            g_heads=g_heads,
            x_rs=x_rs,
            g_rs=g_rs,
            x_ts=x_ts,
            g_ts=g_ts,
        ):
            if width <= 512:
                sm100_cute_rms_norm_backward_narrow(
                    x,
                    g,
                    w if has_weight else None,
                    dx,
                    dw,
                    rows,
                    width,
                    eps,
                    x_rs=x_rs,
                    x_ts=x_ts,
                    x_heads=x_heads,
                    g_rs=g_rs,
                    g_ts=g_ts,
                    g_heads=g_heads,
                    has_weight=has_weight,
                    zero_centered=zero_centered,
                    round_weight_to_input=round_weight_to_input,
                    cast_dw_to_input_dtype=cast_dw_to_input_dtype,
                    need_dx=need_dx,
                    need_dw=need_dw,
                )
            else:
                grad_added_fused = sm100_cute_rms_norm_backward_wide(
                    x,
                    g,
                    w if has_weight else None,
                    dx,
                    dw,
                    rows,
                    width,
                    eps,
                    x_contig=x_contig,
                    x_rs=x_rs,
                    g_contig=g_contig,
                    g_rs=g_rs,
                    has_weight=has_weight,
                    zero_centered=zero_centered,
                    round_weight_to_input=round_weight_to_input,
                    cast_dw_to_input_dtype=cast_dw_to_input_dtype,
                    need_dx=need_dx,
                    need_dw=need_dw,
                    grad_added=grad_added,
                )
            if need_dx and dx is not None and grad_added is not None and not grad_added_fused:
                dx.add_(grad_added)
            return dx, dw
        elif width <= 512:
            if rows <= 256:
                block_r = 1
                num_warps = 1 if width <= 256 else 2
            elif need_dw:
                block_r = (16 if rows <= 16384 else 8) if width <= 256 else 4
                num_warps = 2
            else:
                block_r = 16 if width <= 256 else 8
                num_warps = 4
            groups = min(triton.cdiv(rows, block_r), sm_count * 8)
            partial = (
                torch.empty((groups, width), device=x.device, dtype=torch.float32)
                if need_dw
                else dx_ptr
            )
            _sm100_rms_norm_bwd_2d[(groups,)](
                x,
                g,
                w,
                dx_ptr,
                partial,
                rows,
                float(eps),
                x_rs,
                x_ts,
                g_rs,
                g_ts,
                D=width,
                HAS_WEIGHT=has_weight,
                ZERO_CENTERED=zero_centered,
                ROUND_W_TO_INPUT=round_weight_to_input,
                NEED_DX=need_dx,
                NEED_DW=need_dw,
                X_CONTIG=x_contig,
                X_HEADS=x_heads,
                G_CONTIG=g_contig,
                G_HEADS=g_heads,
                BLOCK_R=block_r,
                num_warps=num_warps,
                enable_fp_fusion=False,
            )
        else:
            if width <= 2048:
                block_size = 2048
            elif width <= 4096:
                block_size = 4096
            elif width <= 8192:
                block_size = 8192
            else:
                raise ValueError(f"unsupported SM100 RMSNorm backward width: {width}")
            if width > block_size:
                raise ValueError(
                    f"SM100 RMSNorm backward width {width} exceeds block size {block_size}"
                )
            if wide_schedule == "gemma4":
                if need_dw:
                    groups = min(rows, 256 if rows <= 2048 else sm_count * 2)
                    num_warps = 16
                else:
                    groups = min(rows, sm_count * 8)
                    num_warps = 8
            else:
                if width <= 2048:
                    groups = min(rows, 256 if (rows <= 2048 and need_dw) else (sm_count * 4 if need_dw else sm_count * 8))
                    num_warps = 8
                elif width <= 4096:
                    groups = min(rows, 256 if (rows <= 2048 and need_dw) else (sm_count * 4 if need_dw else sm_count * 8))
                    num_warps = 4
                else:
                    groups = min(rows, 256 if (rows <= 2048 and need_dw) else (sm_count * 4 if need_dw else sm_count * 8))
                    num_warps = 8
            partial = (
                torch.empty((groups, width), device=x.device, dtype=torch.float32)
                if need_dw
                else dx_ptr
            )
            _sm100_rms_norm_bwd_wide[(groups,)](
                x,
                g,
                w,
                dx_ptr,
                partial,
                rows,
                float(eps),
                x_rs,
                x_ts,
                g_rs,
                g_ts,
                D=width,
                B=block_size,
                HAS_WEIGHT=has_weight,
                ZERO_CENTERED=zero_centered,
                ROUND_W_TO_INPUT=round_weight_to_input,
                NEED_DX=need_dx,
                NEED_DW=need_dw,
                X_CONTIG=x_contig,
                X_HEADS=x_heads,
                G_CONTIG=g_contig,
                G_HEADS=g_heads,
                num_warps=num_warps,
                enable_fp_fusion=False,
            )
        if need_dw:
            block_c = 32
            block_g = 64
            _sm100_rms_norm_reduce_weight[(triton.cdiv(width, block_c),)](
                partial,
                dw,
                D=width,
                GROUPS=groups,
                INPUT_DTYPE=tl.bfloat16,
                CAST_DW_TO_INPUT=cast_dw_to_input_dtype,
                BLOCK_G=block_g,
                BLOCK_C=block_c,
                num_warps=4,
                enable_fp_fusion=False,
            )
    if need_dx and dx is not None and grad_added is not None and not grad_added_fused:
        dx.add_(grad_added)
    return dx, dw


__all__ = [
    "SM100_RMS_NORM_WIDTHS",
    "_int64_block_rms_norm_forward_kernel",
    "can_use_int32_offsets",
    "is_sm100_cute_fused_add_rms_norm_4608_eligible",
    "is_sm100_cute_rms_norm_4608_eligible",
    "precompile_sm100_rms_norm_4608",
    "resolve_rms_norm_layout",
    "sm100_fused_add_rms_norm_forward",
    "sm100_rms_norm_backward",
    "sm100_rms_norm_forward",
    "uniform_rms_norm_row_stride",
]
