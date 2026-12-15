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

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice as _extra_libdevice
from triton.language.extra.cuda import libdevice

from .arch import sm_count as _arch_sm_count
from .rms_norm_cute_bwd import (
    is_sm100_cute_rms_norm_bwd_eligible,
    sm100_cute_rms_norm_backward_narrow,
    sm100_cute_rms_norm_backward_wide,
)


SM100_RMS_NORM_WIDTHS = (256, 512, 2048, 2560, 2816, 6144)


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


@triton.jit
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
        # Ordered 1024-wide tile reduction inside an 8192-wide block (GLM-5.3 D=6144 -> 6 tiles).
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
        v = tl.load(X + base + c).to(tl.float32)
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
        v = tl.load(X + base + c, ok, 0).to(tl.float32)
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
        x_raw = tl.load(X + x_base + c)
        res_raw = tl.load(R + r_base + c)
        if HAS_WEIGHT:
            if EVICT_W:
                w = tl.load(W + c, eviction_policy="evict_last").to(tl.float32)
            else:
                w = tl.load(W + c).to(tl.float32)
        if HAS_EXTRA:
            # Native BF16 add rounds to nearest-even BF16 identically to (x.f32 + extra.f32).bf16.
            x_raw = x_raw + tl.load(E + e_base + c)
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
        x_raw = tl.load(X + x_base + c, ok, 0)
        res_raw = tl.load(R + r_base + c, ok, 0)
        if HAS_WEIGHT:
            if EVICT_W:
                w = tl.load(W + c, ok, 1, eviction_policy="evict_last").to(tl.float32)
            else:
                w = tl.load(W + c, ok, 1).to(tl.float32)
        if HAS_EXTRA:
            x_raw = x_raw + tl.load(E + e_base + c, ok, 0)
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
    total = tl.sum(v * v, 1)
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
        if width > 1024:
            if width <= 4096:
                block_size = 2048 if (width == 2048 and use_rsqrt) else 4096
                num_warps = 8 if (block_size == 2048 and use_gemma_sum and rows <= 256) else 4
            elif width <= 8192:
                block_size = 8192
                num_warps = 8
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

        if width == 256:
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
            DIRECT_W=(width == 256 or block_r <= num_warps),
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
            num_warps = 8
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
                sm100_cute_rms_norm_backward_wide(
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
                )
            return dx, dw
        elif width <= 512:
            if rows <= 256:
                block_r = 1
                num_warps = 1 if width == 256 else 2
            elif need_dw:
                block_r = (16 if rows <= 16384 else 8) if width == 256 else 4
                num_warps = 2
            else:
                block_r = 16 if width == 256 else 8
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
    return dx, dw


__all__ = [
    "SM100_RMS_NORM_WIDTHS",
    "_int64_block_rms_norm_forward_kernel",
    "can_use_int32_offsets",
    "resolve_rms_norm_layout",
    "sm100_fused_add_rms_norm_forward",
    "sm100_rms_norm_backward",
    "sm100_rms_norm_forward",
    "uniform_rms_norm_row_stride",
]
