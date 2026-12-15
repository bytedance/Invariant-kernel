# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Byte-exact launch fusion for ``native_matched_prep``.

The canonical boundary preparation stays defined by ``gdn_chunk_synced.native_matched_prep``:
1. For ``D == 128`` contiguous BF16 keys on SM90/SM100, ``l2_norm_d128_1pass`` assigns one full
   32-thread warp per 128-wide row (``BLOCK_M=8, num_warps=8``), reproducing PyTorch ATen's exact
   FP32 ``square.sum(dim=-1)`` reduction tree bit-for-bit in a single pass with zero FP32 HBM
   workspace.
2. ``maybe_matched_prep_fused_gate`` collapses the eager ``a/b -> g/beta`` expression into one
   Triton launch with exact ``div.rn.f32`` sigmoid and ``-0``-preserving negation.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ..common.arch import is_sm90, is_sm100

_L2_MIN_ELEMENTS = 8 * 1024 * 1024

_COUNTS = {"gate_served": 0, "gate_declined": 0, "l2_served": 0, "l2_declined": 0}


@triton.jit
def _l2_norm_d128_1pass_kernel(
    x_ptr,
    out_ptr,
    n_rows,
    BLOCK_M: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    col = tl.arange(0, 128)
    mask = row[:, None] < n_rows
    x = tl.load(x_ptr + row[:, None] * 128 + col[None, :], mask=mask, other=0.0).to(tl.float32)
    square_sum = tl.sum(x * x, axis=1)
    y = x * tl.rsqrt(square_sum + 1e-6)[:, None]
    tl.store(out_ptr + row[:, None] * 128 + col[None, :], y.to(tl.bfloat16), mask=mask)


def l2_norm_d128_1pass(k_raw: torch.Tensor) -> torch.Tensor:
    """Single-pass 0-ULP L2 normalisation for contiguous CUDA BF16 ``[..., 128]``."""
    out = torch.empty_like(k_raw)
    n_rows = k_raw.numel() // 128
    if n_rows > 0:
        _l2_norm_d128_1pass_kernel[(triton.cdiv(n_rows, 8),)](
            k_raw,
            out,
            n_rows,
            BLOCK_M=8,
            num_warps=8,
            enable_fp_fusion=False,
        )
    return out


@triton.jit(do_not_specialize=["N"])
def _matched_prep_square_kernel(x_ptr, square_ptr, N, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    x = tl.load(x_ptr + i, mask=mask, other=0.0).to(tl.float32)
    tl.store(square_ptr + i, x * x, mask=mask)


@triton.jit(do_not_specialize=["N"])
def _matched_prep_finish_l2_kernel(
    x_ptr,
    square_sum_ptr,
    out_ptr,
    N,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    x = tl.load(x_ptr + i, mask=mask, other=0.0).to(tl.float32)
    square_sum = tl.load(square_sum_ptr + i // K, mask=mask, other=0.0)
    # Canonical post-reduction sequence: add eps, rsqrt, multiply, wire cast.
    y = x * tl.rsqrt(square_sum + 1e-6)
    tl.store(out_ptr + i, y, mask=mask)


def l2_norm_2pass(k_raw: torch.Tensor) -> torch.Tensor:
    """Two-pass exact L2 normalisation preserving PyTorch's FP32 ``square.sum`` tree."""
    square = torch.empty_like(k_raw, dtype=torch.float32)
    out = torch.empty_like(k_raw)
    n = k_raw.numel()
    block = 256
    _matched_prep_square_kernel[(triton.cdiv(n, block),)](
        k_raw,
        square,
        n,
        BLOCK=block,
        num_warps=4,
        enable_fp_fusion=False,
    )
    square_sum = square.sum(dim=-1, keepdim=True)
    _matched_prep_finish_l2_kernel[(triton.cdiv(n, block),)](
        k_raw,
        square_sum,
        out,
        n,
        K=k_raw.shape[-1],
        BLOCK=block,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


def maybe_matched_prep_fused_l2(k_raw: torch.Tensor, *, force: bool = False) -> torch.Tensor | None:
    """Exact key normalisation with PyTorch's reduction association preserved."""
    if (
        k_raw.device.type == "cuda"
        and k_raw.dtype == torch.bfloat16
        and k_raw.ndim >= 2
        and k_raw.shape[-1] == 128
        and k_raw.is_contiguous()
        and k_raw.numel() > 0
        and (force or is_sm100(k_raw) or is_sm90(k_raw))
    ):
        _COUNTS["l2_served"] += 1
        return l2_norm_d128_1pass(k_raw)
    if (
        k_raw.device.type != "cuda"
        or k_raw.dtype not in (torch.bfloat16, torch.float32)
        or k_raw.ndim < 2
        or k_raw.shape[-1] <= 0
        or not k_raw.is_contiguous()
        or k_raw.numel() == 0
        or (not force and (k_raw.dtype != torch.bfloat16 or k_raw.numel() < _L2_MIN_ELEMENTS))
        or (not force and not is_sm90(k_raw))
    ):
        _COUNTS["l2_declined"] += 1
        return None
    out = l2_norm_2pass(k_raw)
    _COUNTS["l2_served"] += 1
    return out


@triton.jit
def _div_rn_nonftz(a, b):
    # Triton's `/` is reciprocal-approximate and libdevice div flushes subnormal quotients; ATen
    # sigmoid does neither. Same contract as gdn_fused_prep._sigmoid, signed zeros included.
    return tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;",
        "=r,r,r",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _neg_preserve_zero(a):
    """Flip the fp32 sign bit without letting LLVM reassociate ``-(a*b)``."""
    return tl.inline_asm_elementwise(
        "xor.b32 $0, $1, 0x80000000;",
        "=r,r",
        [a],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _matched_prep_gate_kernel(
    a_ptr,
    b_ptr,
    A_log_ptr,
    dt_bias_ptr,
    g_ptr,
    beta_ptr,
    T,
    H: tl.constexpr,
    A_STRIDE_T: tl.constexpr,
    B_STRIDE_T: tl.constexpr,
    A_LOG_STRIDE_T: tl.constexpr,
    DT_STRIDE_T: tl.constexpr,
    A_TOKENWISE: tl.constexpr,
    DT_TOKENWISE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = (tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T))[:, None]
    h = tl.arange(0, BLOCK_H)[None, :]
    mask = (t < T) & (h < H)
    i = t * H + h

    av = tl.load(a_ptr + t * A_STRIDE_T + h, mask=mask, other=0.0).to(tl.float32)
    bv = tl.load(b_ptr + t * B_STRIDE_T + h, mask=mask, other=0.0).to(tl.float32)
    param_mask = mask if A_TOKENWISE else h < H
    al = tl.load(
        A_log_ptr + (t * A_LOG_STRIDE_T + h if A_TOKENWISE else h),
        mask=param_mask,
        other=0.0,
    ).to(tl.float32)
    param_mask = mask if DT_TOKENWISE else h < H
    db = tl.load(
        dt_bias_ptr + (t * DT_STRIDE_T + h if DT_TOKENWISE else h),
        mask=param_mask,
        other=0.0,
    ).to(tl.float32)

    x = av + db
    ex = libdevice.exp(x)
    softplus = tl.where(x <= 20.0, libdevice.log(1.0 + ex), x)
    g = _neg_preserve_zero(libdevice.exp(al)) * softplus
    beta = _div_rn_nonftz(tl.full(x.shape, 1.0, tl.float32), 1.0 + libdevice.exp(-bv))

    tl.store(g_ptr + i, g, mask=mask)
    tl.store(beta_ptr + i, beta, mask=mask)


def maybe_matched_prep_fused_gate(
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    beta_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return exact ``(g fp32, beta out_dtype)``, or ``None`` for the eager fallback."""
    out_beta_dtype = b.dtype if beta_dtype is None else beta_dtype
    if out_beta_dtype not in (torch.bfloat16, torch.float32):
        _COUNTS["gate_declined"] += 1
        return None

    if a.ndim not in (2, 3) or (a.ndim == 3 and a.shape[0] != 1) or b.shape != a.shape:
        _COUNTS["gate_declined"] += 1
        return None
    try:
        a_rows = a.view(-1, a.shape[-1])
        b_rows = b.view(-1, b.shape[-1])
    except (RuntimeError, ValueError):
        _COUNTS["gate_declined"] += 1
        return None

    def _dense_rows(t: torch.Tensor) -> bool:
        return t.ndim == 2 and t.stride(1) == 1 and t.stride(0) >= t.shape[1]

    def _parameter_rows(t: torch.Tensor) -> torch.Tensor | None:
        if t.numel() == a_rows.shape[1] and t.shape[-1:] == (a_rows.shape[1],):
            try:
                broadcast = t.view(a_rows.shape[1])
            except (RuntimeError, ValueError):
                return None
            return broadcast if broadcast.stride(0) == 1 else None
        if t.numel() != a_rows.numel() or t.shape[-1:] != (a_rows.shape[1],):
            return None
        try:
            rows = t.view_as(a_rows)
        except (RuntimeError, ValueError):
            return None
        return rows if _dense_rows(rows) else None

    A_log_rows = _parameter_rows(A_log)
    dt_bias_rows = _parameter_rows(dt_bias)
    if (
        a.device.type != "cuda"
        or b.shape != a.shape
        or a.dtype not in (torch.bfloat16, torch.float32)
        or b.dtype not in (torch.bfloat16, torch.float32)
        or A_log_rows is None
        or dt_bias_rows is None
        or A_log.dtype not in (torch.bfloat16, torch.float32)
        or dt_bias.dtype not in (torch.bfloat16, torch.float32)
        or any(t.device != a.device for t in (b, A_log, dt_bias))
        or not _dense_rows(a_rows)
        or not _dense_rows(b_rows)
        or a.numel() == 0
    ):
        _COUNTS["gate_declined"] += 1
        return None

    g = torch.empty(a_rows.shape, dtype=torch.float32, device=a.device)
    beta = torch.empty(a_rows.shape, dtype=out_beta_dtype, device=b.device)
    block_t = 64
    _matched_prep_gate_kernel[(triton.cdiv(a_rows.shape[0], block_t),)](
        a_rows,
        b_rows,
        A_log_rows,
        dt_bias_rows,
        g,
        beta,
        T=a_rows.shape[0],
        H=a_rows.shape[1],
        A_STRIDE_T=a_rows.stride(0),
        B_STRIDE_T=b_rows.stride(0),
        A_LOG_STRIDE_T=A_log_rows.stride(0) if A_log_rows.ndim == 2 else 0,
        DT_STRIDE_T=dt_bias_rows.stride(0) if dt_bias_rows.ndim == 2 else 0,
        A_TOKENWISE=A_log_rows.ndim == 2,
        DT_TOKENWISE=dt_bias_rows.ndim == 2,
        BLOCK_T=block_t,
        BLOCK_H=triton.next_power_of_2(a_rows.shape[1]),
        num_warps=4,
        enable_fp_fusion=False,
    )
    _COUNTS["gate_served"] += 1
    return g.view(a.shape), beta.view(b.shape)


@triton.jit
def _matched_prep_gate_cumsum_scalar_kernel(
    a_ptr,
    b_ptr,
    A_log_ptr,
    dt_bias_ptr,
    g_cs_ptr,
    beta_ptr,
    cu_seqlens_ptr,
    chunk_indices_ptr,
    H: tl.constexpr,
    A_STRIDE_T: tl.constexpr,
    B_STRIDE_T: tl.constexpr,
    BT: tl.constexpr,
):
    """0-ULP fusion of ``_matched_prep_gate_kernel`` + ``chunk_local_cumsum_scalar_kernel``."""
    i_c = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)
    i_n = tl.load(chunk_indices_ptr + i_c * 2).to(tl.int64)
    i_t = tl.load(chunk_indices_ptr + i_c * 2 + 1).to(tl.int64)
    bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)

    tok = bos + i_t * BT + tl.arange(0, BT).to(tl.int64)
    mask = tok < eos

    av = tl.load(a_ptr + tok * A_STRIDE_T + i_h, mask=mask, other=0.0).to(tl.float32)
    bv = tl.load(b_ptr + tok * B_STRIDE_T + i_h, mask=mask, other=0.0).to(tl.float32)
    al = tl.load(A_log_ptr + i_h).to(tl.float32)
    db = tl.load(dt_bias_ptr + i_h).to(tl.float32)

    x = av + db
    ex = libdevice.exp(x)
    softplus = tl.where(x <= 20.0, libdevice.log(1.0 + ex), x)
    g = tl.where(mask, _neg_preserve_zero(libdevice.exp(al)) * softplus, 0.0)
    g_cs = tl.cumsum(g, axis=0)
    beta = _div_rn_nonftz(tl.full(x.shape, 1.0, tl.float32), 1.0 + libdevice.exp(-bv))

    out_idx = tok * H + i_h
    tl.store(g_cs_ptr + out_idx, g_cs, mask=mask)
    tl.store(beta_ptr + out_idx, beta, mask=mask)


def maybe_matched_prep_fused_gate_cumsum(
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    chunk_size: int = 64,
    beta_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return 0-ULP ``(g_cs [1, T, H] fp32, beta [1, T, H] beta_dtype)`` in one launch."""
    if chunk_size != 64:
        return None
    if a.ndim not in (2, 3) or (a.ndim == 3 and a.shape[0] != 1) or b.shape != a.shape:
        return None
    if beta_dtype not in (torch.bfloat16, torch.float32):
        return None
    try:
        a_rows = a.view(-1, a.shape[-1])
        b_rows = b.view(-1, b.shape[-1])
    except (RuntimeError, ValueError):
        return None
    T, H = a_rows.shape
    if (
        a.device.type != "cuda"
        or T == 0
        or a.dtype not in (torch.bfloat16, torch.float32)
        or b.dtype not in (torch.bfloat16, torch.float32)
        or A_log.dtype not in (torch.bfloat16, torch.float32)
        or dt_bias.dtype not in (torch.bfloat16, torch.float32)
        or A_log.numel() != H
        or dt_bias.numel() != H
        or any(t.device != a.device for t in (b, A_log, dt_bias, cu_seqlens, chunk_indices))
        or a_rows.stride(1) != 1
        or a_rows.stride(0) < H
        or b_rows.stride(1) != 1
        or b_rows.stride(0) < H
    ):
        return None
    A_log_1d = A_log.reshape(H)
    dt_bias_1d = dt_bias.reshape(H)
    if A_log_1d.stride(0) != 1 or dt_bias_1d.stride(0) != 1:
        return None

    g_cs = torch.empty((1, T, H), dtype=torch.float32, device=a.device)
    beta = torch.empty((1, T, H), dtype=beta_dtype, device=b.device)
    nt = int(chunk_indices.shape[0])
    if nt > 0:
        _matched_prep_gate_cumsum_scalar_kernel[(nt, H)](
            a_rows,
            b_rows,
            A_log_1d,
            dt_bias_1d,
            g_cs,
            beta,
            cu_seqlens,
            chunk_indices,
            H=H,
            A_STRIDE_T=a_rows.stride(0),
            B_STRIDE_T=b_rows.stride(0),
            BT=64,
            num_warps=1,
            enable_fp_fusion=False,
        )
    _COUNTS["gate_served"] += 1
    return g_cs, beta
