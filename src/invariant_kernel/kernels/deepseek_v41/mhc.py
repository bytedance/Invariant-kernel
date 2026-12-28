# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 0-ULP Single-Pass mHC (Manifold-Constrained Hyper-Connections) for DeepSeek-V4.1.

Implements the exact DeepSeek-V4.1-Flash hyper-connection arithmetic (``hc_mult=4``,
``hidden_size=5120``, ``hc_dim=20480``, ``mix_hc=24``, ``hc_sinkhorn_iters=20``,
``hc_eps=1e-6``, ``norm_eps=1e-20``) with bitwise batch invariance (``0-ULP`` across
``T=1 == T=17 == T=4096`` and across prefill ``P``, decode ``D``, and training ``F``)
plus fast zero-materialization SM100 autograd backward:

1. **Single-Pass ``mhc_mixes``** (fused unweighted RMSNorm + IEEE FP32 ``hc_fn`` linear
   + split/sigmoid/softmax + 20-iter Sinkhorn):
   - Computes ``sum_sq`` and ``raw_mixes = x @ hc_fn^T`` in a **single pass** over the
     ``[T, 20480]`` BF16 residual stream with zero ``[T, 20480]`` FP32 ``x_norm``
     materialization in HBM, using a frozen left-to-right reduction DAG
     (``CHUNK_K=1024``, split-K ``T <= 2048`` == single-pass ``T > 2048`` on the SM100
     BF16 packed-TMEM path; ``CHUNK_K=512``, ``T <= 128`` vs ``T > 128`` on the IEEE
     FP32 fallback path) so prefill, decode, and training match at ``0-ULP``.
   - Backward saves only ``196 B/token`` of compact FP32 states (no ``[T, 20480]`` FP32
     ``x_norm``, no persistent ``[T, 40, 4, 4]`` Sinkhorn trajectory), recomputes
     Sinkhorn states ephemerally inside ``backward()``, and uses the exact algebraic
     identity ``sum_j d_xnorm[j] * x[j] == sum_n d_mixes[n] * raw_mixes[n]`` for a
     single-pass ``dx`` kernel and register-cast ``d_fn`` kernel.
2. **Modular Building Blocks**:
   - :func:`mhc_unweighted_rms_norm`, :func:`mhc_mix_linear`, and
     :func:`mhc_split_sinkhorn` expose the exact standalone stages with ``0-ULP``
     batch invariance and full autograd backward.
3. **Stream Collapse & Post-Expand**:
   - :func:`mhc_pre_collapse`: ``y[..., d] = sum_k pre[..., k] * x[..., k, d]`` in FP32
     with fixed left-to-right stream order (``0-ULP`` across all ``T``) and single-pass
     zero-scratch backward for ``hc <= 4``.
   - :func:`mhc_post_expand`: DeepSeek-V4.1 exact index orientation
     ``y[..., h, d] = post[..., h] * x[..., d] + sum_k comb[..., k, h] * res[..., k, d]``
     in FP32 with fixed left-to-right stream order (``0-ULP`` across all ``T``) and
     single-pass zero-scratch backward for ``hc <= 4``.

All global offsets use 64-bit ``int64`` addressing (safe through ``512K+`` tokens),
zero non-I/O environment knobs, and strictly acyclic imports from ``kernels.common``.
"""

from __future__ import annotations

import sys
from typing import Any

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl

from ..common.arch import is_sm100
from ..common.dummy_buf import get_dummy_out_buf


# ---------------------------------------------------------------------------
# Frozen DeepSeek-V4.1-Flash mHC architecture constants
# ---------------------------------------------------------------------------

DSV41_HIDDEN_SIZE: int = 5120
DSV41_HC_MULT: int = 4
DSV41_HC_DIM: int = DSV41_HC_MULT * DSV41_HIDDEN_SIZE  # 20480
DSV41_MHC_MIX_DIM: int = (2 + DSV41_HC_MULT) * DSV41_HC_MULT  # 24
DSV41_HC_SINKHORN_ITERS: int = 20
DSV41_HC_EPS: float = 1e-6
DSV41_NORM_EPS: float = 1e-20
DSV41_MHC_POST_MULTIPLIER: float = 2.0

# Frozen 0-ULP reduction DAG parameters.
# SM100 BF16 packed IN-TMEM path uses CHUNK_K=1024 (20480 = 20 * 1024, 1024 = 8 * 128)
# so split-K (T <= 2048) and single-pass (T > 2048) match bit-for-bit (0-ULP).
# IEEE FP32 path (for FP32 x, N > 32, or non-SM100) uses CHUNK_K=512 (20480 = 40 * 512).
DSV41_MHC_CHUNK_K: int = 1024
_MHC_TMEM_BLOCK_M_SINGLE: int = 64
_MHC_TMEM_BLOCK_M_SPLITK: int = 16
_MHC_TMEM_BLOCK_K: int = 128
_MHC_TMEM_SPLITK_MAX_ROWS: int = 2048

_MHC_IEEE_CHUNK_K: int = 512
_MHC_BLOCK_M: int = 16
_MHC_BLOCK_N: int = 32
_MHC_BLOCK_K: int = 64
_MHC_SPLITK_MAX_ROWS: int = 128

_MHC_SINKHORN_BLOCK_ROWS: int = 16
_MHC_SINKHORN_BWD_FUSED_BLOCK_ROWS: int = 64
_MHC_STREAM_1D_BLOCK_D: int = 1024
_MHC_POST_BWD_1D_BLOCK_D: int = 512
_MHC_STREAM_FWD_BLOCK_M: int = 16
_MHC_STREAM_FWD_BLOCK_D: int = 128
_MHC_STREAM_BWD_BLOCK_D: int = 256
_MHC_BWD_DX_BLOCK_M: int = 32
_MHC_BWD_DX_BLOCK_D: int = 128
_MHC_BWD_DW_BLOCK_M: int = 64
_MHC_BWD_DW_BLOCK_D: int = 128

_SUPPORTED_HC_MULTS: tuple[int, ...] = (1, 2, 4, 8)


def _leading_rows(shape: torch.Size, trailing: int) -> int:
    rows = 1
    for dim in shape[: len(shape) - trailing]:
        rows *= int(dim)
    return rows


def _validate_hc_mult(hc_mult: int) -> int:
    k = int(hc_mult)
    if k not in _SUPPORTED_HC_MULTS:
        raise ValueError(f"mHC supports hc_mult in {_SUPPORTED_HC_MULTS}, got {hc_mult}")
    return k


def _validate_stream_tensor(x: torch.Tensor, hc_mult: int | None = None, *, name: str = "x") -> tuple[int, int, int]:
    if x.ndim < 3:
        raise ValueError(f"{name} must have ndim >= 3 ([..., hc, D]), got {tuple(x.shape)}")
    k = int(x.shape[-2])
    d = int(x.shape[-1])
    _validate_hc_mult(k)
    if hc_mult is not None and k != int(hc_mult):
        raise ValueError(f"{name} stream dim {k} does not match hc_mult={hc_mult}")
    if d <= 0:
        raise ValueError(f"{name} hidden dim must be positive, got {d}")
    rows = _leading_rows(x.shape, 2)
    return rows, k, d


def make_identity_pre_mix(x: torch.Tensor, hc_mult: int = DSV41_HC_MULT) -> torch.Tensor:
    """Return initial one-hot FP32 ``pre_mix`` ``[*leading, hc_mult]`` selecting stream 0."""
    _validate_hc_mult(hc_mult)
    if x.ndim < 2:
        raise ValueError(f"make_identity_pre_mix expects ndim >= 2, got {tuple(x.shape)}")
    # Accept either [..., hc, D] or [..., D].
    leading = x.shape[:-2] if (x.ndim >= 3 and int(x.shape[-2]) == hc_mult) else x.shape[:-1]
    pre_mix = x.new_zeros((*leading, hc_mult), dtype=torch.float32)
    pre_mix[..., 0] = 1.0
    return pre_mix


def expand_to_streams(hidden_states: torch.Tensor, hc_mult: int = DSV41_HC_MULT) -> torch.Tensor:
    """Expand ``[..., D]`` hidden states to ``[..., hc_mult, D]`` contiguous residual streams."""
    _validate_hc_mult(hc_mult)
    if hidden_states.ndim < 2:
        raise ValueError(f"expand_to_streams expects ndim >= 2, got {tuple(hidden_states.shape)}")
    return (
        hidden_states.unsqueeze(-2)
        .expand(*hidden_states.shape[:-1], hc_mult, hidden_states.shape[-1])
        .contiguous()
    )


# ---------------------------------------------------------------------------
# Triton Kernels: Fixed-Tile Unweighted RMSNorm (0-ULP across all M)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["M", "eps"])
def _mhc_unweighted_rms_fwd_kernel(
    X_PTR,
    OUT_PTR,
    RSTD_PTR,
    M,
    D,
    eps,
    CHUNK_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fixed-chunk (CHUNK_K=512) FP32 unweighted RMSNorm with 64-bit row offsets."""
    row = tl.program_id(0).to(tl.int64)
    if row >= (M + tl.zeros((), dtype=tl.int64)):
        return
    d64 = D + tl.zeros((), dtype=tl.int64)
    row_base = row * d64
    num_chunks = tl.cdiv(D, CHUNK_K)
    sub_steps: tl.constexpr = CHUNK_K // BLOCK_K
    offs_k_local = tl.arange(0, BLOCK_K).to(tl.int64)

    total_sq = tl.zeros((), dtype=tl.float32)
    for c in range(0, num_chunks):
        chunk_sq = tl.zeros((), dtype=tl.float32)
        c_base = c.to(tl.int64) * CHUNK_K
        for sub in tl.static_range(sub_steps):
            cols = c_base + sub * BLOCK_K + offs_k_local
            mask = cols < d64
            x = tl.load(X_PTR + row_base + cols, mask=mask, other=0.0).to(tl.float32)
            chunk_sq = chunk_sq + tl.sum(x * x, axis=0)
        total_sq = total_sq + chunk_sq

    d_f32 = D + tl.zeros((), dtype=tl.float32)
    rstd = tl.math.rsqrt(tl.div_rn(total_sq, d_f32) + eps)
    tl.store(RSTD_PTR + row, rstd)

    for c in range(0, num_chunks):
        c_base = c.to(tl.int64) * CHUNK_K
        for sub in tl.static_range(sub_steps):
            cols = c_base + sub * BLOCK_K + offs_k_local
            mask = cols < d64
            x = tl.load(X_PTR + row_base + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(OUT_PTR + row_base + cols, x * rstd, mask=mask)


@triton.jit(do_not_specialize=["M"])
def _mhc_unweighted_rms_bwd_kernel(
    X_PTR,
    RSTD_PTR,
    DY_PTR,
    DX_PTR,
    M,
    D,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= (M + tl.zeros((), dtype=tl.int64)):
        return
    d64 = D + tl.zeros((), dtype=tl.int64)
    row_base = row * d64
    rstd = tl.load(RSTD_PTR + row).to(tl.float32)
    offs_k = tl.arange(0, BLOCK_K).to(tl.int64)

    c_sum = tl.zeros((), dtype=tl.float32)
    for off in range(0, D, BLOCK_K):
        cols = off.to(tl.int64) + offs_k
        mask = cols < d64
        x = tl.load(X_PTR + row_base + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY_PTR + row_base + cols, mask=mask, other=0.0).to(tl.float32)
        c_sum = c_sum + tl.sum(dy * x, axis=0)

    d_f32 = D + tl.zeros((), dtype=tl.float32)
    coef = tl.div_rn(rstd * rstd * rstd * c_sum, d_f32)
    for off in range(0, D, BLOCK_K):
        cols = off.to(tl.int64) + offs_k
        mask = cols < d64
        x = tl.load(X_PTR + row_base + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY_PTR + row_base + cols, mask=mask, other=0.0).to(tl.float32)
        dx = rstd * dy - x * coef
        tl.store(DX_PTR + row_base + cols, dx.to(DX_PTR.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# Triton Kernels: Single-Pass & Split-K 0-ULP Norm + IEEE FP32 Linear
# ---------------------------------------------------------------------------


@triton.jit
def _mhc_chunk_norm_dot_ieee(
    X_PTR,
    FN_PTR,
    row_offs,
    n_offs,
    row_mask,
    n_mask,
    chunk_idx,
    k64,
    COMPUTE_SQ: tl.constexpr,
    CHUNK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Exact frozen-DAG chunk helper shared by Split-K and Single-Pass kernels.

    Executes ``CHUNK_K // BLOCK_K`` (8) steps of IEEE FP32 ``tl.dot`` and row-sq
    reduction in identical order so Split-K (decode) and Single-Pass (prefill/train)
    produce bit-identical FP32 accumulators (``0-ULP``).
    """
    sub_steps: tl.constexpr = CHUNK_K // BLOCK_K
    k_local = tl.arange(0, BLOCK_K).to(tl.int64)
    chunk_base = chunk_idx * CHUNK_K

    chunk_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
    chunk_dot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for sub in tl.static_range(sub_steps):
        k_offs = chunk_base + sub * BLOCK_K + k_local
        k_mask = k_offs < k64
        x_tile = tl.load(
            X_PTR + row_offs[:, None] * k64 + k_offs[None, :],
            mask=row_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        w_tile = tl.load(
            FN_PTR + n_offs[:, None] * k64 + k_offs[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        if COMPUTE_SQ:
            chunk_sq = chunk_sq + tl.sum(x_tile * x_tile, axis=1)
        chunk_dot = tl.dot(x_tile, tl.trans(w_tile), chunk_dot, input_precision="ieee")
    return chunk_sq, chunk_dot


@triton.jit(do_not_specialize=["M"])
def _mhc_norm_linear_splitk_kernel(
    X_PTR,
    FN_PTR,
    PARTIAL_SQ_PTR,
    PARTIAL_DOT_PTR,
    M,
    N,
    K,
    NUM_CHUNKS,
    COMPUTE_SQ: tl.constexpr,
    CHUNK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Split-K chunk producer for small-M decode (grid: ``(cdiv(M,BM), num_chunks, cdiv(N,BN))``)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_n = tl.program_id(2).to(tl.int64)

    m64 = (M + tl.zeros((), dtype=tl.int64))
    n64 = N + tl.zeros((), dtype=tl.int64)
    k64 = K + tl.zeros((), dtype=tl.int64)
    nc64 = NUM_CHUNKS + tl.zeros((), dtype=tl.int64)

    row_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    row_mask = row_offs < m64
    n_mask = n_offs < n64

    chunk_sq, chunk_dot = _mhc_chunk_norm_dot_ieee(
        X_PTR,
        FN_PTR,
        row_offs,
        n_offs,
        row_mask,
        n_mask,
        pid_c,
        k64,
        COMPUTE_SQ=COMPUTE_SQ,
        CHUNK_K=CHUNK_K,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
    )

    if COMPUTE_SQ:
        if pid_n == 0:
            tl.store(PARTIAL_SQ_PTR + row_offs * nc64 + pid_c, chunk_sq, mask=row_mask)
    tl.store(
        PARTIAL_DOT_PTR + (row_offs[:, None] * nc64 + pid_c) * n64 + n_offs[None, :],
        chunk_dot,
        mask=row_mask[:, None] & n_mask[None, :],
    )


@triton.jit(do_not_specialize=["M", "norm_eps"])
def _mhc_norm_linear_fold_kernel(
    PARTIAL_SQ_PTR,
    PARTIAL_DOT_PTR,
    RSTD_PTR,
    RAW_MIXES_PTR,
    MIXES_PTR,
    M,
    N,
    K,
    NUM_CHUNKS,
    norm_eps,
    APPLY_RSTD: tl.constexpr,
    STORE_RAW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Left-to-right chunk fold matching single-pass accumulation bit-for-bit."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    z64 = tl.zeros((), dtype=tl.int64)
    m64 = M + z64
    n64 = N + z64
    nc64 = NUM_CHUNKS + z64

    row_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    row_mask = row_offs < m64
    n_mask = n_offs < n64
    mn_mask = row_mask[:, None] & n_mask[None, :]

    total_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
    total_dot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for c in range(0, NUM_CHUNKS):
        c64 = c.to(tl.int64)
        if APPLY_RSTD:
            csq = tl.load(PARTIAL_SQ_PTR + row_offs * nc64 + c64, mask=row_mask, other=0.0)
            total_sq = total_sq + csq
        cdot = tl.load(
            PARTIAL_DOT_PTR + (row_offs[:, None] * nc64 + c64) * n64 + n_offs[None, :],
            mask=mn_mask,
            other=0.0,
        )
        total_dot = total_dot + cdot

    out_ptrs = row_offs[:, None] * n64 + n_offs[None, :]
    if APPLY_RSTD:
        k_f32 = K + tl.zeros((), dtype=tl.float32)
        rstd = tl.math.rsqrt(tl.div_rn(total_sq, k_f32) + norm_eps)
        if pid_n == 0:
            tl.store(RSTD_PTR + row_offs, rstd, mask=row_mask)
        if STORE_RAW:
            tl.store(RAW_MIXES_PTR + out_ptrs, total_dot, mask=mn_mask)
        tl.store(MIXES_PTR + out_ptrs, total_dot * rstd[:, None], mask=mn_mask)
    else:
        tl.store(MIXES_PTR + out_ptrs, total_dot, mask=mn_mask)


@triton.jit(do_not_specialize=["M", "norm_eps"])
def _mhc_norm_linear_single_pass_kernel(
    X_PTR,
    FN_PTR,
    RSTD_PTR,
    RAW_MIXES_PTR,
    MIXES_PTR,
    M,
    N,
    K,
    norm_eps,
    APPLY_RSTD: tl.constexpr,
    STORE_RAW: tl.constexpr,
    CHUNK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-pass fused unweighted RMSNorm + IEEE FP32 ``hc_fn`` linear.

    Reads ``x [M, K]`` ONCE without materializing FP32 ``x_norm``. Uses the exact
    same chunk helper and left-to-right fold order as Split-K for ``0-ULP`` parity.
    """
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    z64 = tl.zeros((), dtype=tl.int64)
    m64 = M + z64
    n64 = N + z64
    k64 = K + z64
    num_chunks = tl.cdiv(K, CHUNK_K)

    row_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    row_mask = row_offs < m64
    n_mask = n_offs < n64
    mn_mask = row_mask[:, None] & n_mask[None, :]

    total_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
    total_dot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for c in range(0, num_chunks):
        chunk_sq, chunk_dot = _mhc_chunk_norm_dot_ieee(
            X_PTR,
            FN_PTR,
            row_offs,
            n_offs,
            row_mask,
            n_mask,
            c.to(tl.int64),
            k64,
            COMPUTE_SQ=APPLY_RSTD,
            CHUNK_K=CHUNK_K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        if APPLY_RSTD:
            total_sq = total_sq + chunk_sq
        total_dot = total_dot + chunk_dot

    out_ptrs = row_offs[:, None] * n64 + n_offs[None, :]
    if APPLY_RSTD:
        k_f32 = K + tl.zeros((), dtype=tl.float32)
        rstd = tl.math.rsqrt(tl.div_rn(total_sq, k_f32) + norm_eps)
        if pid_n == 0:
            tl.store(RSTD_PTR + row_offs, rstd, mask=row_mask)
        if STORE_RAW:
            tl.store(RAW_MIXES_PTR + out_ptrs, total_dot, mask=mn_mask)
        tl.store(MIXES_PTR + out_ptrs, total_dot * rstd[:, None], mask=mn_mask)
    else:
        tl.store(MIXES_PTR + out_ptrs, total_dot, mask=mn_mask)


# ---------------------------------------------------------------------------
# Triton Kernels: Split + Sinkhorn Forward & Recompute-Backed Backward
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["N", "hc_eps"])
def _mhc_split_sinkhorn_fwd_kernel(
    MIXES_PTR,
    SCALE_PTR,
    BASE_PTR,
    PRE_PTR,
    POST_PTR,
    COMB_PTR,
    PRE_SIG_PTR,
    POST_SIG_PTR,
    COMB_SM_PTR,
    N,
    hc_eps,
    POST_MULT: tl.constexpr,
    K: tl.constexpr,
    N_ITERS: tl.constexpr,
    SAVE_STATES: tl.constexpr,
    BLOCK_LEADING: tl.constexpr,
):
    """Fused split + sigmoid/softmax + Sinkhorn with fixed ``BLOCK_LEADING`` (0-ULP)."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_LEADING + tl.arange(0, BLOCK_LEADING).to(tl.int64)
    mask = offs < N.to(tl.int64)
    k_idx = tl.arange(0, K).to(tl.int64)
    KK: tl.constexpr = K * K
    ROW: tl.constexpr = (2 + K) * K

    scale0 = tl.load(SCALE_PTR + 0).to(tl.float32)
    scale1 = tl.load(SCALE_PTR + 1).to(tl.float32)
    scale2 = tl.load(SCALE_PTR + 2).to(tl.float32)
    base_pre = tl.load(BASE_PTR + k_idx).to(tl.float32)
    base_post = tl.load(BASE_PTR + K + k_idx).to(tl.float32)
    base_comb = tl.load(BASE_PTR + 2 * K + k_idx[:, None] * K + k_idx[None, :]).to(tl.float32)

    pre_logit = tl.load(
        MIXES_PTR + offs[:, None] * ROW + k_idx[None, :],
        mask=mask[:, None],
        other=0.0,
    ).to(tl.float32)
    post_logit = tl.load(
        MIXES_PTR + offs[:, None] * ROW + K + k_idx[None, :],
        mask=mask[:, None],
        other=0.0,
    ).to(tl.float32)
    comb_logit = tl.load(
        MIXES_PTR + offs[:, None, None] * ROW + 2 * K + k_idx[None, :, None] * K + k_idx[None, None, :],
        mask=mask[:, None, None],
        other=0.0,
    ).to(tl.float32)

    pre_sig = tl.sigmoid(pre_logit * scale0 + base_pre[None, :])
    post_sig = tl.sigmoid(post_logit * scale1 + base_post[None, :])

    c = comb_logit * scale2 + base_comb[None, :, :]
    c_max = tl.max(c, axis=2, keep_dims=True)
    c_exp = tl.exp(c - c_max)
    c_sm = tl.div_rn(c_exp, tl.sum(c_exp, axis=2, keep_dims=True))

    row_k = offs[:, None] * K + k_idx[None, :]
    row_kk = offs[:, None, None] * KK + k_idx[None, :, None] * K + k_idx[None, None, :]
    if SAVE_STATES:
        tl.store(PRE_SIG_PTR + row_k, pre_sig, mask=mask[:, None])
        tl.store(POST_SIG_PTR + row_k, post_sig, mask=mask[:, None])
        tl.store(COMB_SM_PTR + row_kk, c_sm, mask=mask[:, None, None])

    tl.store(PRE_PTR + row_k, pre_sig + hc_eps, mask=mask[:, None])
    tl.store(POST_PTR + row_k, POST_MULT * post_sig, mask=mask[:, None])

    # Sinkhorn: initial softmax + eps, then leading col-norm (axis=1), then
    # (N_ITERS - 1) alternating row-norm (axis=2) and col-norm (axis=1).
    m = c_sm + hc_eps
    m = tl.div_rn(m, tl.sum(m, axis=1, keep_dims=True) + hc_eps)
    for _ in tl.static_range(N_ITERS - 1):
        m = tl.div_rn(m, tl.sum(m, axis=2, keep_dims=True) + hc_eps)
        m = tl.div_rn(m, tl.sum(m, axis=1, keep_dims=True) + hc_eps)

    tl.store(COMB_PTR + row_kk, m, mask=mask[:, None, None])


@triton.jit(do_not_specialize=["N", "hc_eps"])
def _mhc_sinkhorn_replay_states_kernel(
    COMB_SM_PTR,
    STATES_PTR,
    N,
    hc_eps,
    K: tl.constexpr,
    N_ITERS: tl.constexpr,
    BLOCK_LEADING: tl.constexpr,
):
    """Ephemerally replay Sinkhorn trajectory from ``comb_sm`` during backward."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_LEADING + tl.arange(0, BLOCK_LEADING).to(tl.int64)
    mask = offs[:, None, None] < N.to(tl.int64)
    r_offs = tl.arange(0, K).to(tl.int64)
    c_offs = tl.arange(0, K).to(tl.int64)
    KK: tl.constexpr = K * K
    STATE_STRIDE: tl.constexpr = 2 * N_ITERS * KK
    base = offs[:, None, None] * KK + r_offs[None, :, None] * K + c_offs[None, None, :]
    state_base = offs[:, None, None] * STATE_STRIDE + r_offs[None, :, None] * K + c_offs[None, None, :]

    m = tl.load(COMB_SM_PTR + base, mask=mask, other=0.0).to(tl.float32) + hc_eps
    tl.store(STATES_PTR + state_base, m, mask=mask)
    m = tl.div_rn(m, tl.sum(m, axis=1, keep_dims=True) + hc_eps)
    tl.store(STATES_PTR + state_base + KK, m, mask=mask)
    for it in tl.static_range(N_ITERS - 1):
        m = tl.div_rn(m, tl.sum(m, axis=2, keep_dims=True) + hc_eps)
        tl.store(STATES_PTR + state_base + (2 + 2 * it) * KK, m, mask=mask)
        m = tl.div_rn(m, tl.sum(m, axis=1, keep_dims=True) + hc_eps)
        tl.store(STATES_PTR + state_base + (3 + 2 * it) * KK, m, mask=mask)


@triton.jit(do_not_specialize=["N", "hc_eps"])
def _mhc_split_sinkhorn_bwd_kernel(
    STATES_PTR,
    DPRE_PTR,
    DPOST_PTR,
    DCOMB_PTR,
    PRE_SIG_PTR,
    POST_SIG_PTR,
    COMB_SM_PTR,
    SCALE_PTR,
    DMIXES_PTR,
    DLOGIT_PTR,
    N,
    hc_eps,
    POST_MULT: tl.constexpr,
    K: tl.constexpr,
    N_ITERS: tl.constexpr,
    BLOCK_LEADING: tl.constexpr,
):
    """Fused Sinkhorn + split-tail backward producing ``(d_mixes, d_logit)``."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_LEADING + tl.arange(0, BLOCK_LEADING).to(tl.int64)
    mask = offs < N.to(tl.int64)
    k_idx = tl.arange(0, K).to(tl.int64)
    KK: tl.constexpr = K * K
    ROW: tl.constexpr = (2 + K) * K
    STATE_STRIDE: tl.constexpr = 2 * N_ITERS * KK

    mask2 = mask[:, None]
    mask3 = mask[:, None, None]
    row_k = offs[:, None] * K + k_idx[None, :]
    row_kk = offs[:, None, None] * KK + k_idx[None, :, None] * K + k_idx[None, None, :]
    state_base = offs[:, None, None] * STATE_STRIDE + k_idx[None, :, None] * K + k_idx[None, None, :]

    # Walk Sinkhorn steps backward from step (2 * N_ITERS - 1) down to 0.
    dm = tl.load(DCOMB_PTR + row_kk, mask=mask3, other=0.0).to(tl.float32)
    after = tl.load(STATES_PTR + state_base + (2 * N_ITERS - 1) * KK, mask=mask3, other=0.0)
    for i in range(N_ITERS - 1):
        col_step = 2 * N_ITERS - 1 - 2 * i
        before = tl.load(STATES_PTR + state_base + (col_step - 1) * KK, mask=mask3, other=0.0)
        dm = tl.div_rn(dm - tl.sum(dm * after, axis=1, keep_dims=True), tl.sum(before, axis=1, keep_dims=True) + hc_eps)
        after = before
        before = tl.load(STATES_PTR + state_base + (col_step - 2) * KK, mask=mask3, other=0.0)
        dm = tl.div_rn(dm - tl.sum(dm * after, axis=2, keep_dims=True), tl.sum(before, axis=2, keep_dims=True) + hc_eps)
        after = before
    before = tl.load(STATES_PTR + state_base, mask=mask3, other=0.0)
    dm = tl.div_rn(dm - tl.sum(dm * after, axis=1, keep_dims=True), tl.sum(before, axis=1, keep_dims=True) + hc_eps)

    # Backprop through softmax (comb_sm) and sigmoids (pre_sig, post_sig).
    scale0 = tl.load(SCALE_PTR + 0).to(tl.float32)
    scale1 = tl.load(SCALE_PTR + 1).to(tl.float32)
    scale2 = tl.load(SCALE_PTR + 2).to(tl.float32)

    pre_sig = tl.load(PRE_SIG_PTR + row_k, mask=mask2, other=0.0).to(tl.float32)
    post_sig = tl.load(POST_SIG_PTR + row_k, mask=mask2, other=0.0).to(tl.float32)
    comb_sm = tl.load(COMB_SM_PTR + row_kk, mask=mask3, other=0.0).to(tl.float32)
    d_pre = tl.load(DPRE_PTR + row_k, mask=mask2, other=0.0).to(tl.float32)
    d_post = tl.load(DPOST_PTR + row_k, mask=mask2, other=0.0).to(tl.float32)

    d_pre_logit = d_pre * pre_sig * (1.0 - pre_sig)
    d_post_logit = d_post * POST_MULT * post_sig * (1.0 - post_sig)
    d_comb_logit = comb_sm * (dm - tl.sum(dm * comb_sm, axis=2, keep_dims=True))

    mix_k = offs[:, None] * ROW + k_idx[None, :]
    mix_kk = offs[:, None, None] * ROW + 2 * K + k_idx[None, :, None] * K + k_idx[None, None, :]
    tl.store(DMIXES_PTR + mix_k, d_pre_logit * scale0, mask=mask2)
    tl.store(DMIXES_PTR + mix_k + K, d_post_logit * scale1, mask=mask2)
    tl.store(DMIXES_PTR + mix_kk, d_comb_logit * scale2, mask=mask3)
    tl.store(DLOGIT_PTR + mix_k, d_pre_logit, mask=mask2)
    tl.store(DLOGIT_PTR + mix_k + K, d_post_logit, mask=mask2)
    tl.store(DLOGIT_PTR + mix_kk, d_comb_logit, mask=mask3)


@triton.jit(do_not_specialize=["N", "hc_eps"])
def _mhc_split_sinkhorn_bwd_fused_kernel(
    STATES_PTR,
    DPRE_PTR,
    DPOST_PTR,
    DCOMB_PTR,
    PRE_SIG_PTR,
    POST_SIG_PTR,
    COMB_SM_PTR,
    SCALE_PTR,
    RSTD_PTR,
    RAW_MIXES_PTR,
    G_SCALED_PTR,
    G_HI_PACK_PTR,
    G_LO_PTR,
    C_COEF_PTR,
    DSCALE_PARTIAL_PTR,
    DBASE_PARTIAL_PTR,
    N,
    HC_DIM,
    hc_eps,
    POST_MULT: tl.constexpr,
    K: tl.constexpr,
    N_ITERS: tl.constexpr,
    PACK_N: tl.constexpr,
    BLOCK_LEADING: tl.constexpr,
    NEED_GSCALED: tl.constexpr,
    NEED_GHI_PACK: tl.constexpr,
    NEED_GLO: tl.constexpr,
    NEED_CCOEF: tl.constexpr,
    NEED_DSCALE: tl.constexpr,
    NEED_DBASE: tl.constexpr,
):
    """Fused Sinkhorn backward + scalar epilogue (``g_scaled``/``g_hi_pack``/``g_lo``/``c_coef``/``d_scale``/``d_base``)."""
    pid = tl.program_id(0).to(tl.int64)
    n64 = N + tl.zeros((), dtype=tl.int64)
    offs = pid * BLOCK_LEADING + tl.arange(0, BLOCK_LEADING).to(tl.int64)
    mask = offs < n64
    k_idx = tl.arange(0, K).to(tl.int64)
    KK: tl.constexpr = K * K
    ROW: tl.constexpr = (2 + K) * K
    STATE_STRIDE: tl.constexpr = 2 * N_ITERS * KK

    mask2 = mask[:, None]
    mask3 = mask[:, None, None]
    row_k = offs[:, None] * K + k_idx[None, :]
    row_kk = offs[:, None, None] * KK + k_idx[None, :, None] * K + k_idx[None, None, :]
    state_base = offs[:, None, None] * STATE_STRIDE + k_idx[None, :, None] * K + k_idx[None, None, :]

    # Walk Sinkhorn steps backward from step (2 * N_ITERS - 1) down to 0.
    dm = tl.load(DCOMB_PTR + row_kk, mask=mask3, other=0.0).to(tl.float32)
    after = tl.load(STATES_PTR + state_base + (2 * N_ITERS - 1) * KK, mask=mask3, other=0.0)
    for i in range(N_ITERS - 1):
        col_step = 2 * N_ITERS - 1 - 2 * i
        before = tl.load(STATES_PTR + state_base + (col_step - 1) * KK, mask=mask3, other=0.0)
        dm = tl.div_rn(
            dm - tl.sum(dm * after, axis=1, keep_dims=True),
            tl.sum(before, axis=1, keep_dims=True) + hc_eps,
        )
        after = before
        before = tl.load(STATES_PTR + state_base + (col_step - 2) * KK, mask=mask3, other=0.0)
        dm = tl.div_rn(
            dm - tl.sum(dm * after, axis=2, keep_dims=True),
            tl.sum(before, axis=2, keep_dims=True) + hc_eps,
        )
        after = before
    before = tl.load(STATES_PTR + state_base, mask=mask3, other=0.0)
    dm = tl.div_rn(
        dm - tl.sum(dm * after, axis=1, keep_dims=True),
        tl.sum(before, axis=1, keep_dims=True) + hc_eps,
    )

    scale0 = tl.load(SCALE_PTR + 0).to(tl.float32)
    scale1 = tl.load(SCALE_PTR + 1).to(tl.float32)
    scale2 = tl.load(SCALE_PTR + 2).to(tl.float32)

    pre_sig = tl.load(PRE_SIG_PTR + row_k, mask=mask2, other=0.0).to(tl.float32)
    post_sig = tl.load(POST_SIG_PTR + row_k, mask=mask2, other=0.0).to(tl.float32)
    comb_sm = tl.load(COMB_SM_PTR + row_kk, mask=mask3, other=0.0).to(tl.float32)
    d_pre = tl.load(DPRE_PTR + row_k, mask=mask2, other=0.0).to(tl.float32)
    d_post = tl.load(DPOST_PTR + row_k, mask=mask2, other=0.0).to(tl.float32)

    d_pre_logit = tl.where(mask2, d_pre * pre_sig * (1.0 - pre_sig), 0.0)
    d_post_logit = tl.where(mask2, d_post * POST_MULT * post_sig * (1.0 - post_sig), 0.0)
    d_comb_logit = tl.where(mask3, comb_sm * (dm - tl.sum(dm * comb_sm, axis=2, keep_dims=True)), 0.0)

    d_pre_mix = d_pre_logit * scale0
    d_post_mix = d_post_logit * scale1
    d_comb_mix = d_comb_logit * scale2

    rstd = tl.load(RSTD_PTR + offs, mask=mask, other=0.0).to(tl.float32)
    g_pre = d_pre_mix * rstd[:, None]
    g_post = d_post_mix * rstd[:, None]
    g_comb = d_comb_mix * rstd[:, None, None]

    mix_k = offs[:, None] * ROW + k_idx[None, :]
    mix_kk = offs[:, None, None] * ROW + 2 * K + k_idx[None, :, None] * K + k_idx[None, None, :]

    if NEED_GSCALED:
        tl.store(G_SCALED_PTR + mix_k, g_pre, mask=mask2)
        tl.store(G_SCALED_PTR + mix_k + K, g_post, mask=mask2)
        tl.store(G_SCALED_PTR + mix_kk, g_comb, mask=mask3)

    if NEED_GHI_PACK:
        g_pre_hi = g_pre.to(tl.bfloat16)
        g_post_hi = g_post.to(tl.bfloat16)
        g_comb_hi = g_comb.to(tl.bfloat16)
        pack_k = offs[:, None] * PACK_N + k_idx[None, :]
        pack_kk = offs[:, None, None] * PACK_N + 2 * K + k_idx[None, :, None] * K + k_idx[None, None, :]
        tl.store(G_HI_PACK_PTR + pack_k, g_pre_hi, mask=mask2)
        tl.store(G_HI_PACK_PTR + pack_k + K, g_post_hi, mask=mask2)
        tl.store(G_HI_PACK_PTR + pack_kk, g_comb_hi, mask=mask3)
        if PACK_N > ROW:
            rn_pad = ROW + tl.arange(0, PACK_N).to(tl.int64)
            pad_mask = mask[:, None] & (rn_pad[None, :] < PACK_N)
            tl.store(
                G_HI_PACK_PTR + offs[:, None] * PACK_N + rn_pad[None, :],
                tl.zeros((BLOCK_LEADING, PACK_N), dtype=tl.bfloat16),
                mask=pad_mask,
            )
        if NEED_GLO:
            tl.store(G_LO_PTR + mix_k, (g_pre - g_pre_hi.to(tl.float32)).to(tl.bfloat16), mask=mask2)
            tl.store(G_LO_PTR + mix_k + K, (g_post - g_post_hi.to(tl.float32)).to(tl.bfloat16), mask=mask2)
            tl.store(G_LO_PTR + mix_kk, (g_comb - g_comb_hi.to(tl.float32)).to(tl.bfloat16), mask=mask3)
    elif NEED_GLO:
        g_pre_hi = g_pre.to(tl.bfloat16)
        g_post_hi = g_post.to(tl.bfloat16)
        g_comb_hi = g_comb.to(tl.bfloat16)
        tl.store(G_LO_PTR + mix_k, (g_pre - g_pre_hi.to(tl.float32)).to(tl.bfloat16), mask=mask2)
        tl.store(G_LO_PTR + mix_k + K, (g_post - g_post_hi.to(tl.float32)).to(tl.bfloat16), mask=mask2)
        tl.store(G_LO_PTR + mix_kk, (g_comb - g_comb_hi.to(tl.float32)).to(tl.bfloat16), mask=mask3)

    if NEED_CCOEF or NEED_DSCALE:
        raw_pre = tl.load(RAW_MIXES_PTR + mix_k, mask=mask2, other=0.0).to(tl.float32)
        raw_post = tl.load(RAW_MIXES_PTR + mix_k + K, mask=mask2, other=0.0).to(tl.float32)
        raw_comb = tl.load(RAW_MIXES_PTR + mix_kk, mask=mask3, other=0.0).to(tl.float32)
        if NEED_CCOEF:
            dot_val = (
                tl.sum(d_pre_mix * raw_pre, axis=1)
                + tl.sum(d_post_mix * raw_post, axis=1)
                + tl.sum(tl.reshape(d_comb_mix * raw_comb, (BLOCK_LEADING, KK)), axis=1)
            )
            hc_dim_f32 = HC_DIM + tl.zeros((), dtype=tl.float32)
            c_val = tl.div_rn(dot_val * (rstd * rstd * rstd), hc_dim_f32)
            tl.store(C_COEF_PTR + offs, c_val, mask=mask)
        if NEED_DSCALE:
            ds0 = tl.sum(raw_pre * rstd[:, None] * d_pre_logit)
            ds1 = tl.sum(raw_post * rstd[:, None] * d_post_logit)
            ds2 = tl.sum(raw_comb * rstd[:, None, None] * d_comb_logit)
            tl.store(DSCALE_PARTIAL_PTR + pid * 3 + 0, ds0)
            tl.store(DSCALE_PARTIAL_PTR + pid * 3 + 1, ds1)
            tl.store(DSCALE_PARTIAL_PTR + pid * 3 + 2, ds2)

    if NEED_DBASE:
        db_pre = tl.sum(d_pre_logit, axis=0)
        db_post = tl.sum(d_post_logit, axis=0)
        db_comb = tl.sum(d_comb_logit, axis=0)
        db_base = pid * ROW
        tl.store(DBASE_PARTIAL_PTR + db_base + k_idx, db_pre)
        tl.store(DBASE_PARTIAL_PTR + db_base + K + k_idx, db_post)
        tl.store(DBASE_PARTIAL_PTR + db_base + 2 * K + k_idx[:, None] * K + k_idx[None, :], db_comb)


@triton.jit(do_not_specialize=["NUM_BLOCKS"])
def _mhc_fold_dscale_dbase_kernel(
    DSCALE_PARTIAL_PTR,
    DBASE_PARTIAL_PTR,
    DSCALE_PTR,
    DBASE_PTR,
    NUM_BLOCKS,
    ROW: tl.constexpr,
    ROW_POW2: tl.constexpr,
    BLOCK_B: tl.constexpr,
    NEED_DSCALE: tl.constexpr,
    NEED_DBASE: tl.constexpr,
):
    """Deterministic single-CTA fold of Sinkhorn backward partials into ``(d_scale, d_base)``."""
    nb64 = NUM_BLOCKS + tl.zeros((), dtype=tl.int64)
    rb_local = tl.arange(0, BLOCK_B).to(tl.int64)

    if NEED_DSCALE:
        o4 = tl.arange(0, 4).to(tl.int64)
        m3 = o4 < 3
        acc_s = tl.zeros((4,), dtype=tl.float32)
        b0 = tl.zeros((), dtype=tl.int64)
        while b0 < nb64:
            rb = b0 + rb_local
            mb = (rb[:, None] < nb64) & m3[None, :]
            vals = tl.load(DSCALE_PARTIAL_PTR + rb[:, None] * 3 + o4[None, :], mask=mb, other=0.0)
            acc_s = acc_s + tl.sum(vals, axis=0)
            b0 = b0 + BLOCK_B
        tl.store(DSCALE_PTR + o4, acc_s.to(DSCALE_PTR.dtype.element_ty), mask=m3)

    if NEED_DBASE:
        orow = tl.arange(0, ROW_POW2).to(tl.int64)
        mrow = orow < ROW
        acc_b = tl.zeros((ROW_POW2,), dtype=tl.float32)
        b0 = tl.zeros((), dtype=tl.int64)
        while b0 < nb64:
            rb = b0 + rb_local
            mb = (rb[:, None] < nb64) & mrow[None, :]
            vals = tl.load(DBASE_PARTIAL_PTR + rb[:, None] * ROW + orow[None, :], mask=mb, other=0.0)
            acc_b = acc_b + tl.sum(vals, axis=0)
            b0 = b0 + BLOCK_B
        tl.store(DBASE_PTR + orow, acc_b.to(DBASE_PTR.dtype.element_ty), mask=mrow)


# ---------------------------------------------------------------------------
# Triton Kernels: Single-Pass Backward for Fused Norm + Linear (dx, d_fn)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["M"])
def _mhc_norm_linear_bwd_dx_kernel(
    G_SCALED_PTR,
    C_COEF_PTR,
    X_PTR,
    FN_PTR,
    DX_PTR,
    M,
    N,
    K,
    HAS_NORM_TERM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Single-pass ``dx = (rstd * d_mixes) @ fn - c_coef[:, None] * x`` without FP32 ``x_norm``."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    z64 = tl.zeros((), dtype=tl.int64)
    m64 = M + z64
    n64 = N + z64
    k64 = K + z64

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    rd = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    mask_m = rm < m64
    mask_d = rd < k64
    mask_md = mask_m[:, None] & mask_d[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    n_local = tl.arange(0, BLOCK_N).to(tl.int64)
    for n0 in range(0, N, BLOCK_N):
        rn = n0.to(tl.int64) + n_local
        mask_n = rn < n64
        g = tl.load(
            G_SCALED_PTR + rm[:, None] * n64 + rn[None, :],
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        w = tl.load(
            FN_PTR + rn[:, None] * k64 + rd[None, :],
            mask=mask_n[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = tl.dot(g, w, acc, input_precision="ieee")

    if HAS_NORM_TERM:
        c = tl.load(C_COEF_PTR + rm, mask=mask_m, other=0.0).to(tl.float32)
        x = tl.load(X_PTR + rm[:, None] * k64 + rd[None, :], mask=mask_md, other=0.0).to(tl.float32)
        acc = acc - c[:, None] * x

    tl.store(DX_PTR + rm[:, None] * k64 + rd[None, :], acc.to(DX_PTR.dtype.element_ty), mask=mask_md)


@triton.jit(do_not_specialize=["M", "M_CHUNK"])
def _mhc_norm_linear_bwd_dw_partial_kernel(
    G_SCALED_PTR,
    X_PTR,
    DW_PARTIAL_PTR,
    M,
    N,
    K,
    M_CHUNK,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Register-cast split-M accumulation for ``d_fn = (rstd * d_mixes)^T @ x`` (zero FP32 ``x`` HBM)."""
    pid_s = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    pid_n = tl.program_id(2).to(tl.int64)

    z64 = tl.zeros((), dtype=tl.int64)
    m64 = M + z64
    n64 = N + z64
    k64 = K + z64
    mc64 = M_CHUNK + z64
    m_start = pid_s * mc64
    m_end = tl.minimum(m_start + mc64, m64)

    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    rd = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    mask_n = rn < n64
    mask_d = rd < k64

    acc = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
    m_local = tl.arange(0, BLOCK_M).to(tl.int64)
    m_cur = m_start
    while m_cur < m_end:
        rm = m_cur + m_local
        mask_m = rm < m_end
        g = tl.load(
            G_SCALED_PTR + rm[:, None] * n64 + rn[None, :],
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        x = tl.load(
            X_PTR + rm[:, None] * k64 + rd[None, :],
            mask=mask_m[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = tl.dot(tl.trans(g), x, acc, input_precision="ieee")
        m_cur = m_cur + BLOCK_M

    tl.store(
        DW_PARTIAL_PTR + (pid_s * n64 + rn[:, None]) * k64 + rd[None, :],
        acc,
        mask=mask_n[:, None] & mask_d[None, :],
    )


# ---------------------------------------------------------------------------
# Triton Kernels: mHC Pre-Collapse & Post-Expand (0-ULP + Zero-Scratch Bwd)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["M"])
def _mhc_pre_collapse_fwd_1d_k4_kernel(
    X_PTR,
    PRE_PTR,
    OUT_PTR,
    M,
    D,
    BLOCK_D: tl.constexpr,
):
    """Coalesced 1D ``LDG.128`` stream collapse for ``K == 4`` (``0-ULP`` across all ``M``)."""
    t = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    if t >= (M + tl.zeros((), dtype=tl.int64)):
        return
    d64 = D + tl.zeros((), dtype=tl.int64)
    cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    mask = cols < d64
    base = t * (4 * d64) + cols
    p0 = tl.load(PRE_PTR + t * 4 + 0).to(tl.float32)
    p1 = tl.load(PRE_PTR + t * 4 + 1).to(tl.float32)
    p2 = tl.load(PRE_PTR + t * 4 + 2).to(tl.float32)
    p3 = tl.load(PRE_PTR + t * 4 + 3).to(tl.float32)
    x0 = tl.load(X_PTR + base + 0 * d64, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x1 = tl.load(X_PTR + base + 1 * d64, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x2 = tl.load(X_PTR + base + 2 * d64, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x3 = tl.load(X_PTR + base + 3 * d64, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    out = ((p0 * x0 + p1 * x1) + p2 * x2) + p3 * x3
    tl.store(OUT_PTR + t * d64 + cols, out.to(OUT_PTR.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["M"])
def _mhc_pre_collapse_bwd_1d_k4_kernel(
    G_PTR,
    X_PTR,
    PRE_PTR,
    DX_PTR,
    DPRE_PARTIAL_PTR,
    M,
    D,
    NEED_DX: tl.constexpr,
    NEED_DPRE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Coalesced 1D ``LDG.128`` collapse backward for ``K == 4``."""
    t = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    if t >= (M + tl.zeros((), dtype=tl.int64)):
        return
    num_d = tl.num_programs(1).to(tl.int64)
    d64 = D + tl.zeros((), dtype=tl.int64)
    cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    mask = cols < d64
    base = t * (4 * d64) + cols
    g = tl.load(G_PTR + t * d64 + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    dp_base = (t * num_d + pid_d) * 4
    for k in tl.static_range(4):
        if NEED_DX:
            pk = tl.load(PRE_PTR + t * 4 + k).to(tl.float32)
            tl.store(DX_PTR + base + k * d64, (pk * g).to(DX_PTR.dtype.element_ty), mask=mask)
        if NEED_DPRE:
            xk = tl.load(X_PTR + base + k * d64, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            tl.store(DPRE_PARTIAL_PTR + dp_base + k, tl.sum(xk * g, axis=0))


@triton.jit(do_not_specialize=["M"])
def _mhc_fold_dpre_k4_kernel(
    DPRE_PARTIAL_PTR,
    DPRE_PTR,
    M,
    NUM_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    rm = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    mask = rm < (M + tl.zeros((), dtype=tl.int64))
    o4 = tl.arange(0, 4).to(tl.int64)
    acc = tl.zeros((BLOCK_M, 4), dtype=tl.float32)
    for d in tl.static_range(NUM_D):
        acc = acc + tl.load(DPRE_PARTIAL_PTR + (rm[:, None] * NUM_D + d) * 4 + o4[None, :], mask=mask[:, None], other=0.0)
    tl.store(DPRE_PTR + rm[:, None] * 4 + o4[None, :], acc.to(DPRE_PTR.dtype.element_ty), mask=mask[:, None])


@triton.jit(do_not_specialize=["M"])
def _mhc_post_expand_fwd_1d_k4_kernel(
    X_PTR,
    RES_PTR,
    POST_PTR,
    COMB_PTR,
    OUT_PTR,
    NEXT_PRE_PTR,
    NEXT_X_PTR,
    M,
    D,
    BLOCK_D: tl.constexpr,
    EMIT_NEXT_X: tl.constexpr = False,
):
    """Coalesced 1D ``LDG.128`` DeepSeek-V4.1 ``hc_post`` for ``K == 4`` (``0-ULP`` across all ``M``).

    When ``EMIT_NEXT_X=True``, also computes the next sublayer's pre-collapse
    ``((p0*y0 + p1*y1) + p2*y2) + p3*y3`` from the exact BF16-rounded output streams
    in registers, matching a separate ``mhc_pre_collapse`` call at ``0-ULP``.
    """
    t = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    if t >= (M + tl.zeros((), dtype=tl.int64)):
        return
    d64 = D + tl.zeros((), dtype=tl.int64)
    cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    mask = cols < d64
    base = t * (4 * d64) + cols
    s = tl.load(X_PTR + t * d64 + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    r0 = tl.load(RES_PTR + base + 0 * d64, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    r1 = tl.load(RES_PTR + base + 1 * d64, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    r2 = tl.load(RES_PTR + base + 2 * d64, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    r3 = tl.load(RES_PTR + base + 3 * d64, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    po = POST_PTR + t * 4
    cb = COMB_PTR + t * 16
    if EMIT_NEXT_X:
        next_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for h in tl.static_range(4):
        ph = tl.load(po + h).to(tl.float32)
        c0 = tl.load(cb + 0 * 4 + h).to(tl.float32)
        c1 = tl.load(cb + 1 * 4 + h).to(tl.float32)
        c2 = tl.load(cb + 2 * 4 + h).to(tl.float32)
        c3 = tl.load(cb + 3 * 4 + h).to(tl.float32)
        res_sum = ((c0 * r0 + c1 * r1) + c2 * r2) + c3 * r3
        y = ph * s + res_sum
        y_cast = y.to(OUT_PTR.dtype.element_ty)
        tl.store(OUT_PTR + base + h * d64, y_cast, mask=mask)
        if EMIT_NEXT_X:
            np_h = tl.load(NEXT_PRE_PTR + t * 4 + h).to(tl.float32)
            y_f32 = y_cast.to(tl.float32)
            next_acc = (np_h * y_f32) if h == 0 else (next_acc + np_h * y_f32)
    if EMIT_NEXT_X:
        tl.store(NEXT_X_PTR + t * d64 + cols, next_acc.to(OUT_PTR.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["M"])
def _mhc_post_expand_bwd_1d_k4_kernel(
    G_PTR,
    X_PTR,
    RES_PTR,
    POST_PTR,
    COMB_PTR,
    DX_PTR,
    DRES_PTR,
    DPOST_PARTIAL_PTR,
    DCOMB_PARTIAL_PTR,
    M,
    D,
    NEED_DX: tl.constexpr,
    NEED_DRES: tl.constexpr,
    NEED_DPOST: tl.constexpr,
    NEED_DCOMB: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Single-warp (zero SMEM ``bar.sync``) coalesced 1D ``hc_post`` backward for ``K == 4``."""
    t = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    if t >= (M + tl.zeros((), dtype=tl.int64)):
        return
    num_d = tl.num_programs(1).to(tl.int64)
    d64 = D + tl.zeros((), dtype=tl.int64)
    cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    mask = cols < d64
    base = t * (4 * d64) + cols

    g0 = tl.load(G_PTR + base + 0 * d64, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    g1 = tl.load(G_PTR + base + 1 * d64, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    g2 = tl.load(G_PTR + base + 2 * d64, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    g3 = tl.load(G_PTR + base + 3 * d64, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    if NEED_DX:
        po = POST_PTR + t * 4
        p0 = tl.load(po + 0).to(tl.float32)
        p1 = tl.load(po + 1).to(tl.float32)
        p2 = tl.load(po + 2).to(tl.float32)
        p3 = tl.load(po + 3).to(tl.float32)
        dx = p0 * g0 + p1 * g1 + p2 * g2 + p3 * g3
        tl.store(DX_PTR + t * d64 + cols, dx.to(DX_PTR.dtype.element_ty), mask=mask)

    if NEED_DPOST:
        s = tl.load(X_PTR + t * d64 + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        dpo_base = (t * num_d + pid_d) * 4
        tl.store(DPOST_PARTIAL_PTR + dpo_base + 0, tl.sum(s * g0, axis=0))
        tl.store(DPOST_PARTIAL_PTR + dpo_base + 1, tl.sum(s * g1, axis=0))
        tl.store(DPOST_PARTIAL_PTR + dpo_base + 2, tl.sum(s * g2, axis=0))
        tl.store(DPOST_PARTIAL_PTR + dpo_base + 3, tl.sum(s * g3, axis=0))

    if NEED_DRES or NEED_DCOMB:
        cb = COMB_PTR + t * 16
        dco_base = (t * num_d + pid_d) * 16
        for k in tl.static_range(4):
            if NEED_DRES:
                c0 = tl.load(cb + k * 4 + 0).to(tl.float32)
                c1 = tl.load(cb + k * 4 + 1).to(tl.float32)
                c2 = tl.load(cb + k * 4 + 2).to(tl.float32)
                c3 = tl.load(cb + k * 4 + 3).to(tl.float32)
                drk = c0 * g0 + c1 * g1 + c2 * g2 + c3 * g3
                tl.store(DRES_PTR + base + k * d64, drk.to(DRES_PTR.dtype.element_ty), mask=mask)
            if NEED_DCOMB:
                rk = tl.load(RES_PTR + base + k * d64, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                tl.store(DCOMB_PARTIAL_PTR + dco_base + k * 4 + 0, tl.sum(rk * g0, axis=0))
                tl.store(DCOMB_PARTIAL_PTR + dco_base + k * 4 + 1, tl.sum(rk * g1, axis=0))
                tl.store(DCOMB_PARTIAL_PTR + dco_base + k * 4 + 2, tl.sum(rk * g2, axis=0))
                tl.store(DCOMB_PARTIAL_PTR + dco_base + k * 4 + 3, tl.sum(rk * g3, axis=0))


@triton.jit(do_not_specialize=["M"])
def _mhc_fold_dpost_dcomb_k4_kernel(
    DPOST_PARTIAL_PTR,
    DCOMB_PARTIAL_PTR,
    DPOST_PTR,
    DCOMB_PTR,
    M,
    NEED_DPOST: tl.constexpr,
    NEED_DCOMB: tl.constexpr,
    NUM_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    rm = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    mask = rm < (M + tl.zeros((), dtype=tl.int64))
    if NEED_DPOST:
        o4 = tl.arange(0, 4).to(tl.int64)
        ap = tl.zeros((BLOCK_M, 4), dtype=tl.float32)
        for d in tl.static_range(NUM_D):
            ap = ap + tl.load(
                DPOST_PARTIAL_PTR + (rm[:, None] * NUM_D + d) * 4 + o4[None, :],
                mask=mask[:, None],
                other=0.0,
            )
        tl.store(DPOST_PTR + rm[:, None] * 4 + o4[None, :], ap.to(DPOST_PTR.dtype.element_ty), mask=mask[:, None])
    if NEED_DCOMB:
        o16 = tl.arange(0, 16).to(tl.int64)
        ac = tl.zeros((BLOCK_M, 16), dtype=tl.float32)
        for d in tl.static_range(NUM_D):
            ac = ac + tl.load(
                DCOMB_PARTIAL_PTR + (rm[:, None] * NUM_D + d) * 16 + o16[None, :],
                mask=mask[:, None],
                other=0.0,
            )
        tl.store(DCOMB_PTR + rm[:, None] * 16 + o16[None, :], ac.to(DCOMB_PTR.dtype.element_ty), mask=mask[:, None])


@triton.jit(do_not_specialize=["M"])
def _mhc_pre_collapse_fwd_kernel(
    X_PTR,
    PRE_PTR,
    OUT_PTR,
    M,
    D,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fixed left-to-right stream collapse ``y[m, d] = sum_k pre[m, k] * x[m, k, d]``."""
    z64 = tl.zeros((), dtype=tl.int64)
    m64 = M + z64
    d64 = D + z64
    rm = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    rd = tl.program_id(1).to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    mask_m = rm < m64
    mask_d = rd < d64
    mask2 = mask_m[:, None] & mask_d[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    for k in tl.static_range(K):
        p_k = tl.load(PRE_PTR + rm * K + k, mask=mask_m, other=0.0).to(tl.float32)
        x_k = tl.load(
            X_PTR + rm[:, None] * (K * d64) + k * d64 + rd[None, :],
            mask=mask2,
            other=0.0,
        ).to(tl.float32)
        acc = acc + p_k[:, None] * x_k

    tl.store(OUT_PTR + rm[:, None] * d64 + rd[None, :], acc.to(OUT_PTR.dtype.element_ty), mask=mask2)


@triton.jit(do_not_specialize=["M"])
def _mhc_pre_collapse_bwd_1pass_kernel(
    G_PTR,
    X_PTR,
    PRE_PTR,
    DX_PTR,
    DPRE_PTR,
    M,
    D,
    K: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DPRE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Zero-scratch single-pass collapse backward reading ``(g, x)`` strictly ONCE."""
    row = tl.program_id(0).to(tl.int64)
    z64 = tl.zeros((), dtype=tl.int64)
    if row >= (M + z64):
        return
    d64 = D + z64
    x_row = X_PTR + row * (K * d64)
    dx_row = DX_PTR + row * (K * d64)
    g_row = G_PTR + row * d64
    pre_row = PRE_PTR + row * K
    dpre_row = DPRE_PTR + row * K
    offs_d = tl.arange(0, BLOCK_D).to(tl.int64)

    if K == 4:
        p0 = tl.load(pre_row + 0).to(tl.float32)
        p1 = tl.load(pre_row + 1).to(tl.float32)
        p2 = tl.load(pre_row + 2).to(tl.float32)
        p3 = tl.load(pre_row + 3).to(tl.float32)
        dp0 = tl.zeros((), dtype=tl.float32)
        dp1 = tl.zeros((), dtype=tl.float32)
        dp2 = tl.zeros((), dtype=tl.float32)
        dp3 = tl.zeros((), dtype=tl.float32)
        for off in range(0, D, BLOCK_D):
            cols = off.to(tl.int64) + offs_d
            mask = cols < d64
            g = tl.load(g_row + cols, mask=mask, other=0.0).to(tl.float32)
            if NEED_DX:
                tl.store(dx_row + 0 * d64 + cols, (p0 * g).to(DX_PTR.dtype.element_ty), mask=mask)
                tl.store(dx_row + 1 * d64 + cols, (p1 * g).to(DX_PTR.dtype.element_ty), mask=mask)
                tl.store(dx_row + 2 * d64 + cols, (p2 * g).to(DX_PTR.dtype.element_ty), mask=mask)
                tl.store(dx_row + 3 * d64 + cols, (p3 * g).to(DX_PTR.dtype.element_ty), mask=mask)
            if NEED_DPRE:
                x0 = tl.load(x_row + 0 * d64 + cols, mask=mask, other=0.0).to(tl.float32)
                x1 = tl.load(x_row + 1 * d64 + cols, mask=mask, other=0.0).to(tl.float32)
                x2 = tl.load(x_row + 2 * d64 + cols, mask=mask, other=0.0).to(tl.float32)
                x3 = tl.load(x_row + 3 * d64 + cols, mask=mask, other=0.0).to(tl.float32)
                dp0 = dp0 + tl.sum(x0 * g, axis=0)
                dp1 = dp1 + tl.sum(x1 * g, axis=0)
                dp2 = dp2 + tl.sum(x2 * g, axis=0)
                dp3 = dp3 + tl.sum(x3 * g, axis=0)
        if NEED_DPRE:
            tl.store(dpre_row + 0, dp0.to(DPRE_PTR.dtype.element_ty))
            tl.store(dpre_row + 1, dp1.to(DPRE_PTR.dtype.element_ty))
            tl.store(dpre_row + 2, dp2.to(DPRE_PTR.dtype.element_ty))
            tl.store(dpre_row + 3, dp3.to(DPRE_PTR.dtype.element_ty))
        return

    for k in tl.static_range(K):
        p_k = tl.load(pre_row + k).to(tl.float32)
        dpre_acc = tl.zeros((), dtype=tl.float32)
        for off in range(0, D, BLOCK_D):
            cols = off.to(tl.int64) + offs_d
            mask = cols < d64
            g = tl.load(g_row + cols, mask=mask, other=0.0).to(tl.float32)
            if NEED_DX:
                tl.store(dx_row + k * d64 + cols, (p_k * g).to(DX_PTR.dtype.element_ty), mask=mask)
            if NEED_DPRE:
                x_k = tl.load(x_row + k * d64 + cols, mask=mask, other=0.0).to(tl.float32)
                dpre_acc = dpre_acc + tl.sum(x_k * g, axis=0)
        if NEED_DPRE:
            tl.store(dpre_row + k, dpre_acc.to(DPRE_PTR.dtype.element_ty))


@triton.jit(do_not_specialize=["M"])
def _mhc_post_expand_fwd_kernel(
    X_PTR,
    RES_PTR,
    POST_PTR,
    COMB_PTR,
    OUT_PTR,
    M,
    D,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """DeepSeek-V4.1 ``hc_post``: ``y[m,h,d] = post[m,h]*x[m,d] + sum_k comb[m,k,h]*res[m,k,d]``.

    Specialized ``K == 4`` path loads each residual stream tile strictly ONCE in registers
    while preserving exact left-to-right ``k=0..3`` summation order (``0-ULP``).
    """
    z64 = tl.zeros((), dtype=tl.int64)
    m64 = M + z64
    d64 = D + z64
    rm = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    rd = tl.program_id(1).to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    mask_m = rm < m64
    mask_d = rd < d64
    mask2 = mask_m[:, None] & mask_d[None, :]

    x_tile = tl.load(X_PTR + rm[:, None] * d64 + rd[None, :], mask=mask2, other=0.0).to(tl.float32)
    if K == 4:
        res_base = RES_PTR + rm[:, None] * (4 * d64) + rd[None, :]
        out_base = OUT_PTR + rm[:, None] * (4 * d64) + rd[None, :]
        r0 = tl.load(res_base + 0 * d64, mask=mask2, other=0.0).to(tl.float32)
        r1 = tl.load(res_base + 1 * d64, mask=mask2, other=0.0).to(tl.float32)
        r2 = tl.load(res_base + 2 * d64, mask=mask2, other=0.0).to(tl.float32)
        r3 = tl.load(res_base + 3 * d64, mask=mask2, other=0.0).to(tl.float32)
        for h in tl.static_range(4):
            post_h = tl.load(POST_PTR + rm * 4 + h, mask=mask_m, other=0.0).to(tl.float32)
            c0h = tl.load(COMB_PTR + rm * 16 + 0 * 4 + h, mask=mask_m, other=0.0).to(tl.float32)
            c1h = tl.load(COMB_PTR + rm * 16 + 1 * 4 + h, mask=mask_m, other=0.0).to(tl.float32)
            c2h = tl.load(COMB_PTR + rm * 16 + 2 * 4 + h, mask=mask_m, other=0.0).to(tl.float32)
            c3h = tl.load(COMB_PTR + rm * 16 + 3 * 4 + h, mask=mask_m, other=0.0).to(tl.float32)
            res_sum = ((c0h[:, None] * r0 + c1h[:, None] * r1) + c2h[:, None] * r2) + c3h[:, None] * r3
            y_h = post_h[:, None] * x_tile + res_sum
            tl.store(out_base + h * d64, y_h.to(OUT_PTR.dtype.element_ty), mask=mask2)
        return

    for h in tl.static_range(K):
        post_h = tl.load(POST_PTR + rm * K + h, mask=mask_m, other=0.0).to(tl.float32)
        res_sum = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        for k in tl.static_range(K):
            c_kh = tl.load(COMB_PTR + rm * (K * K) + k * K + h, mask=mask_m, other=0.0).to(tl.float32)
            r_k = tl.load(
                RES_PTR + rm[:, None] * (K * d64) + k * d64 + rd[None, :],
                mask=mask2,
                other=0.0,
            ).to(tl.float32)
            res_sum = res_sum + c_kh[:, None] * r_k
        y_h = post_h[:, None] * x_tile + res_sum
        tl.store(
            OUT_PTR + rm[:, None] * (K * d64) + h * d64 + rd[None, :],
            y_h.to(OUT_PTR.dtype.element_ty),
            mask=mask2,
        )


@triton.jit(do_not_specialize=["M"])
def _mhc_post_expand_bwd_1pass_kernel(
    G_PTR,
    X_PTR,
    RES_PTR,
    POST_PTR,
    COMB_PTR,
    DX_PTR,
    DRES_PTR,
    DPOST_PTR,
    DCOMB_PTR,
    M,
    D,
    K: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DRES: tl.constexpr,
    NEED_DPOST: tl.constexpr,
    NEED_DCOMB: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Single-pass zero-scratch backward for ``hc_post`` reading ``(g, res, x)`` ONCE for ``K==4``."""
    row = tl.program_id(0).to(tl.int64)
    z64 = tl.zeros((), dtype=tl.int64)
    if row >= (M + z64):
        return
    d64 = D + z64
    g_row = G_PTR + row * (K * d64)
    res_row = RES_PTR + row * (K * d64)
    dres_row = DRES_PTR + row * (K * d64)
    x_row = X_PTR + row * d64
    dx_row = DX_PTR + row * d64
    post_row = POST_PTR + row * K
    comb_row = COMB_PTR + row * (K * K)
    dpost_row = DPOST_PTR + row * K
    dcomb_row = DCOMB_PTR + row * (K * K)
    offs_d = tl.arange(0, BLOCK_D).to(tl.int64)

    if K == 4:
        p0 = tl.load(post_row + 0).to(tl.float32)
        p1 = tl.load(post_row + 1).to(tl.float32)
        p2 = tl.load(post_row + 2).to(tl.float32)
        p3 = tl.load(post_row + 3).to(tl.float32)
        c00 = tl.load(comb_row + 0).to(tl.float32)
        c01 = tl.load(comb_row + 1).to(tl.float32)
        c02 = tl.load(comb_row + 2).to(tl.float32)
        c03 = tl.load(comb_row + 3).to(tl.float32)
        c10 = tl.load(comb_row + 4).to(tl.float32)
        c11 = tl.load(comb_row + 5).to(tl.float32)
        c12 = tl.load(comb_row + 6).to(tl.float32)
        c13 = tl.load(comb_row + 7).to(tl.float32)
        c20 = tl.load(comb_row + 8).to(tl.float32)
        c21 = tl.load(comb_row + 9).to(tl.float32)
        c22 = tl.load(comb_row + 10).to(tl.float32)
        c23 = tl.load(comb_row + 11).to(tl.float32)
        c30 = tl.load(comb_row + 12).to(tl.float32)
        c31 = tl.load(comb_row + 13).to(tl.float32)
        c32 = tl.load(comb_row + 14).to(tl.float32)
        c33 = tl.load(comb_row + 15).to(tl.float32)

        dp0 = tl.zeros((), dtype=tl.float32)
        dp1 = tl.zeros((), dtype=tl.float32)
        dp2 = tl.zeros((), dtype=tl.float32)
        dp3 = tl.zeros((), dtype=tl.float32)
        dc00 = tl.zeros((), dtype=tl.float32)
        dc01 = tl.zeros((), dtype=tl.float32)
        dc02 = tl.zeros((), dtype=tl.float32)
        dc03 = tl.zeros((), dtype=tl.float32)
        dc10 = tl.zeros((), dtype=tl.float32)
        dc11 = tl.zeros((), dtype=tl.float32)
        dc12 = tl.zeros((), dtype=tl.float32)
        dc13 = tl.zeros((), dtype=tl.float32)
        dc20 = tl.zeros((), dtype=tl.float32)
        dc21 = tl.zeros((), dtype=tl.float32)
        dc22 = tl.zeros((), dtype=tl.float32)
        dc23 = tl.zeros((), dtype=tl.float32)
        dc30 = tl.zeros((), dtype=tl.float32)
        dc31 = tl.zeros((), dtype=tl.float32)
        dc32 = tl.zeros((), dtype=tl.float32)
        dc33 = tl.zeros((), dtype=tl.float32)

        for off in range(0, D, BLOCK_D):
            cols = off.to(tl.int64) + offs_d
            mask = cols < d64
            g0 = tl.load(g_row + 0 * d64 + cols, mask=mask, other=0.0).to(tl.float32)
            g1 = tl.load(g_row + 1 * d64 + cols, mask=mask, other=0.0).to(tl.float32)
            g2 = tl.load(g_row + 2 * d64 + cols, mask=mask, other=0.0).to(tl.float32)
            g3 = tl.load(g_row + 3 * d64 + cols, mask=mask, other=0.0).to(tl.float32)

            if NEED_DX:
                dx_val = p0 * g0 + p1 * g1 + p2 * g2 + p3 * g3
                tl.store(dx_row + cols, dx_val.to(DX_PTR.dtype.element_ty), mask=mask)

            if NEED_DPOST:
                x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
                dp0 = dp0 + tl.sum(x * g0, axis=0)
                dp1 = dp1 + tl.sum(x * g1, axis=0)
                dp2 = dp2 + tl.sum(x * g2, axis=0)
                dp3 = dp3 + tl.sum(x * g3, axis=0)

            if NEED_DRES:
                dr0 = c00 * g0 + c01 * g1 + c02 * g2 + c03 * g3
                dr1 = c10 * g0 + c11 * g1 + c12 * g2 + c13 * g3
                dr2 = c20 * g0 + c21 * g1 + c22 * g2 + c23 * g3
                dr3 = c30 * g0 + c31 * g1 + c32 * g2 + c33 * g3
                tl.store(dres_row + 0 * d64 + cols, dr0.to(DRES_PTR.dtype.element_ty), mask=mask)
                tl.store(dres_row + 1 * d64 + cols, dr1.to(DRES_PTR.dtype.element_ty), mask=mask)
                tl.store(dres_row + 2 * d64 + cols, dr2.to(DRES_PTR.dtype.element_ty), mask=mask)
                tl.store(dres_row + 3 * d64 + cols, dr3.to(DRES_PTR.dtype.element_ty), mask=mask)

            if NEED_DCOMB:
                r0 = tl.load(res_row + 0 * d64 + cols, mask=mask, other=0.0).to(tl.float32)
                r1 = tl.load(res_row + 1 * d64 + cols, mask=mask, other=0.0).to(tl.float32)
                r2 = tl.load(res_row + 2 * d64 + cols, mask=mask, other=0.0).to(tl.float32)
                r3 = tl.load(res_row + 3 * d64 + cols, mask=mask, other=0.0).to(tl.float32)
                dc00 = dc00 + tl.sum(r0 * g0, axis=0)
                dc01 = dc01 + tl.sum(r0 * g1, axis=0)
                dc02 = dc02 + tl.sum(r0 * g2, axis=0)
                dc03 = dc03 + tl.sum(r0 * g3, axis=0)
                dc10 = dc10 + tl.sum(r1 * g0, axis=0)
                dc11 = dc11 + tl.sum(r1 * g1, axis=0)
                dc12 = dc12 + tl.sum(r1 * g2, axis=0)
                dc13 = dc13 + tl.sum(r1 * g3, axis=0)
                dc20 = dc20 + tl.sum(r2 * g0, axis=0)
                dc21 = dc21 + tl.sum(r2 * g1, axis=0)
                dc22 = dc22 + tl.sum(r2 * g2, axis=0)
                dc23 = dc23 + tl.sum(r2 * g3, axis=0)
                dc30 = dc30 + tl.sum(r3 * g0, axis=0)
                dc31 = dc31 + tl.sum(r3 * g1, axis=0)
                dc32 = dc32 + tl.sum(r3 * g2, axis=0)
                dc33 = dc33 + tl.sum(r3 * g3, axis=0)

        if NEED_DPOST:
            tl.store(dpost_row + 0, dp0.to(DPOST_PTR.dtype.element_ty))
            tl.store(dpost_row + 1, dp1.to(DPOST_PTR.dtype.element_ty))
            tl.store(dpost_row + 2, dp2.to(DPOST_PTR.dtype.element_ty))
            tl.store(dpost_row + 3, dp3.to(DPOST_PTR.dtype.element_ty))
        if NEED_DCOMB:
            tl.store(dcomb_row + 0, dc00.to(DCOMB_PTR.dtype.element_ty))
            tl.store(dcomb_row + 1, dc01.to(DCOMB_PTR.dtype.element_ty))
            tl.store(dcomb_row + 2, dc02.to(DCOMB_PTR.dtype.element_ty))
            tl.store(dcomb_row + 3, dc03.to(DCOMB_PTR.dtype.element_ty))
            tl.store(dcomb_row + 4, dc10.to(DCOMB_PTR.dtype.element_ty))
            tl.store(dcomb_row + 5, dc11.to(DCOMB_PTR.dtype.element_ty))
            tl.store(dcomb_row + 6, dc12.to(DCOMB_PTR.dtype.element_ty))
            tl.store(dcomb_row + 7, dc13.to(DCOMB_PTR.dtype.element_ty))
            tl.store(dcomb_row + 8, dc20.to(DCOMB_PTR.dtype.element_ty))
            tl.store(dcomb_row + 9, dc21.to(DCOMB_PTR.dtype.element_ty))
            tl.store(dcomb_row + 10, dc22.to(DCOMB_PTR.dtype.element_ty))
            tl.store(dcomb_row + 11, dc23.to(DCOMB_PTR.dtype.element_ty))
            tl.store(dcomb_row + 12, dc30.to(DCOMB_PTR.dtype.element_ty))
            tl.store(dcomb_row + 13, dc31.to(DCOMB_PTR.dtype.element_ty))
            tl.store(dcomb_row + 14, dc32.to(DCOMB_PTR.dtype.element_ty))
            tl.store(dcomb_row + 15, dc33.to(DCOMB_PTR.dtype.element_ty))
        return

    # General fallback for K != 4 (1, 2, 8).
    if NEED_DX:
        for off in range(0, D, BLOCK_D):
            cols = off.to(tl.int64) + offs_d
            mask = cols < d64
            dx_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for h in tl.static_range(K):
                p_h = tl.load(post_row + h).to(tl.float32)
                g_h = tl.load(g_row + h * d64 + cols, mask=mask, other=0.0).to(tl.float32)
                dx_acc = dx_acc + p_h * g_h
            tl.store(dx_row + cols, dx_acc.to(DX_PTR.dtype.element_ty), mask=mask)

    if NEED_DPOST:
        for h in tl.static_range(K):
            dp = tl.zeros((), dtype=tl.float32)
            for off in range(0, D, BLOCK_D):
                cols = off.to(tl.int64) + offs_d
                mask = cols < d64
                x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
                g_h = tl.load(g_row + h * d64 + cols, mask=mask, other=0.0).to(tl.float32)
                dp = dp + tl.sum(x * g_h, axis=0)
            tl.store(dpost_row + h, dp.to(DPOST_PTR.dtype.element_ty))

    if NEED_DRES:
        for off in range(0, D, BLOCK_D):
            cols = off.to(tl.int64) + offs_d
            mask = cols < d64
            for k in tl.static_range(K):
                dr_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
                for h in tl.static_range(K):
                    c_kh = tl.load(comb_row + k * K + h).to(tl.float32)
                    g_h = tl.load(g_row + h * d64 + cols, mask=mask, other=0.0).to(tl.float32)
                    dr_acc = dr_acc + c_kh * g_h
                tl.store(dres_row + k * d64 + cols, dr_acc.to(DRES_PTR.dtype.element_ty), mask=mask)

    if NEED_DCOMB:
        for k in tl.static_range(K):
            for h in tl.static_range(K):
                dc = tl.zeros((), dtype=tl.float32)
                for off in range(0, D, BLOCK_D):
                    cols = off.to(tl.int64) + offs_d
                    mask = cols < d64
                    r_k = tl.load(res_row + k * d64 + cols, mask=mask, other=0.0).to(tl.float32)
                    g_h = tl.load(g_row + h * d64 + cols, mask=mask, other=0.0).to(tl.float32)
                    dc = dc + tl.sum(r_k * g_h, axis=0)
                tl.store(dcomb_row + k * K + h, dc.to(DCOMB_PTR.dtype.element_ty))


# ---------------------------------------------------------------------------
# SM100 Packed In-TMEM Tensor Core Norm+Linear Forward & Backward Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _mhc_pack_fn_tmem_kernel(
    FN_PTR,
    WP_PTR,
    N,
    K,
    N_TERMS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Pack ``hc_fn [N, K]`` into transposed ``[K, BLOCK_N]`` BF16 (1-term or ``[W_hi | W_lo]``)."""
    pid_k = tl.program_id(0).to(tl.int64)
    n64 = N + tl.zeros((), dtype=tl.int64)
    k64 = K + tl.zeros((), dtype=tl.int64)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
    rn32 = tl.arange(0, 32).to(tl.int64)
    k_mask = k_offs < k64
    n_mask = rn32 < n64
    w_f32 = tl.load(
        FN_PTR + rn32[:, None] * k64 + k_offs[None, :],
        mask=n_mask[:, None] & k_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    w_hi = w_f32.to(tl.bfloat16)
    tl.store(
        WP_PTR + k_offs[:, None] * BLOCK_N + rn32[None, :],
        tl.trans(w_hi),
        mask=k_mask[:, None],
    )
    if N_TERMS >= 2:
        w_lo = (w_f32 - w_hi.to(tl.float32)).to(tl.bfloat16)
        tl.store(
            WP_PTR + k_offs[:, None] * BLOCK_N + (32 + rn32[None, :]),
            tl.trans(w_lo),
            mask=k_mask[:, None],
        )


@triton.jit(do_not_specialize=["M", "norm_eps"])
def _mhc_norm_linear_tmem_single_kernel(
    X_PTR,
    WP_PTR,
    RSTD_PTR,
    RAW_MIXES_PTR,
    MIXES_PTR,
    M,
    N,
    K,
    norm_eps,
    APPLY_RSTD: tl.constexpr,
    STORE_RAW: tl.constexpr,
    N_TERMS: tl.constexpr,
    CHUNK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-pass SM100 IN-TMEM Tensor Core fused RMSNorm + ``hc_fn`` projection.

    Accumulates each ``CHUNK_K`` (``1024``) block inside TMEM via ``tl.dot(..., acc)``
    with zero mid-chunk TMEM drains, matching :func:`_mhc_norm_linear_tmem_splitk_kernel`
    bit-for-bit (``0-ULP`` across ``T=1 == T=17 == T=4096 == T=65536``).
    """
    pid_m = tl.program_id(0).to(tl.int64)
    m64 = (M + tl.zeros((), dtype=tl.int64))
    n64 = N + tl.zeros((), dtype=tl.int64)
    k64 = K + tl.zeros((), dtype=tl.int64)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    rn = tl.arange(0, BLOCK_N).to(tl.int64)
    rk = tl.arange(0, BLOCK_K).to(tl.int64)
    row_mask = rm < m64
    num_chunks = tl.cdiv(K, CHUNK_K)
    steps_per_chunk: tl.constexpr = CHUNK_K // BLOCK_K

    total_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for c in range(0, num_chunks):
        c_base = c.to(tl.int64) * CHUNK_K
        c_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        c_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for s in range(0, steps_per_chunk):
            k_offs = c_base + s.to(tl.int64) * BLOCK_K + rk
            k_mask = k_offs < k64
            x = tl.load(
                X_PTR + rm[:, None] * k64 + k_offs[None, :],
                mask=row_mask[:, None] & k_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
            wp = tl.load(WP_PTR + k_offs[:, None] * BLOCK_N + rn[None, :], mask=k_mask[:, None], other=0.0)
            c_acc = tl.dot(x, wp, c_acc, out_dtype=tl.float32)
            if APPLY_RSTD:
                xf = x.to(tl.float32)
                c_sq = c_sq + tl.sum(xf * xf, axis=1)
        total_acc = total_acc + c_acc
        if APPLY_RSTD:
            total_sq = total_sq + c_sq

    if N_TERMS == 1:
        raw = total_acc
    else:
        raw = tl.sum(tl.reshape(total_acc, (BLOCK_M, 2, 32)), axis=1)

    rn32 = tl.arange(0, 32).to(tl.int64)
    mn_mask = row_mask[:, None] & (rn32[None, :] < n64)
    out_ptrs = rm[:, None] * n64 + rn32[None, :]
    if APPLY_RSTD:
        k_f32 = K + tl.zeros((), dtype=tl.float32)
        rstd = tl.math.rsqrt(tl.div_rn(total_sq, k_f32) + norm_eps)
        tl.store(RSTD_PTR + rm, rstd, mask=row_mask)
        if STORE_RAW:
            tl.store(RAW_MIXES_PTR + out_ptrs, raw, mask=mn_mask)
        tl.store(MIXES_PTR + out_ptrs, raw * rstd[:, None], mask=mn_mask)
    else:
        tl.store(MIXES_PTR + out_ptrs, raw, mask=mn_mask)


@triton.jit(do_not_specialize=["M"])
def _mhc_norm_linear_tmem_splitk_kernel(
    X_PTR,
    WP_PTR,
    PARTIAL_SQ_PTR,
    PARTIAL_DOT_PTR,
    M,
    K,
    NUM_CHUNKS,
    COMPUTE_SQ: tl.constexpr,
    CHUNK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Split-K decode producer bit-identical (``0-ULP``) to single-pass TMEM kernel."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    m64 = (M + tl.zeros((), dtype=tl.int64))
    k64 = K + tl.zeros((), dtype=tl.int64)
    nc64 = NUM_CHUNKS + tl.zeros((), dtype=tl.int64)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    rn = tl.arange(0, BLOCK_N).to(tl.int64)
    rk = tl.arange(0, BLOCK_K).to(tl.int64)
    row_mask = rm < m64
    c_base = pid_c * CHUNK_K
    steps_per_chunk: tl.constexpr = CHUNK_K // BLOCK_K

    c_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    c_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for s in range(0, steps_per_chunk):
        k_offs = c_base + s.to(tl.int64) * BLOCK_K + rk
        k_mask = k_offs < k64
        x = tl.load(X_PTR + rm[:, None] * k64 + k_offs[None, :], mask=row_mask[:, None] & k_mask[None, :], other=0.0)
        wp = tl.load(WP_PTR + k_offs[:, None] * BLOCK_N + rn[None, :], mask=k_mask[:, None], other=0.0)
        c_acc = tl.dot(x, wp, c_acc, out_dtype=tl.float32)
        if COMPUTE_SQ:
            xf = x.to(tl.float32)
            c_sq = c_sq + tl.sum(xf * xf, axis=1)

    if COMPUTE_SQ:
        tl.store(PARTIAL_SQ_PTR + rm * nc64 + pid_c, c_sq, mask=row_mask)
    tl.store(
        PARTIAL_DOT_PTR + (rm[:, None] * nc64 + pid_c) * BLOCK_N + rn[None, :],
        c_acc,
        mask=row_mask[:, None],
    )


@triton.jit(do_not_specialize=["M", "norm_eps"])
def _mhc_norm_linear_tmem_fold_kernel(
    PARTIAL_SQ_PTR,
    PARTIAL_DOT_PTR,
    RSTD_PTR,
    RAW_MIXES_PTR,
    MIXES_PTR,
    M,
    N,
    K,
    NUM_CHUNKS,
    norm_eps,
    APPLY_RSTD: tl.constexpr,
    STORE_RAW: tl.constexpr,
    N_TERMS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Left-to-right chunk fold matching single-pass TMEM accumulation bit-for-bit."""
    pid_m = tl.program_id(0).to(tl.int64)
    m64 = (M + tl.zeros((), dtype=tl.int64))
    n64 = N + tl.zeros((), dtype=tl.int64)
    nc64 = NUM_CHUNKS + tl.zeros((), dtype=tl.int64)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    rn = tl.arange(0, BLOCK_N).to(tl.int64)
    row_mask = rm < m64

    total_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
    total_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for c in range(0, NUM_CHUNKS):
        c64 = c.to(tl.int64)
        if APPLY_RSTD:
            total_sq = total_sq + tl.load(PARTIAL_SQ_PTR + rm * nc64 + c64, mask=row_mask, other=0.0)
        total_acc = total_acc + tl.load(
            PARTIAL_DOT_PTR + (rm[:, None] * nc64 + c64) * BLOCK_N + rn[None, :],
            mask=row_mask[:, None],
            other=0.0,
        )

    if N_TERMS == 1:
        raw = total_acc
    else:
        raw = tl.sum(tl.reshape(total_acc, (BLOCK_M, 2, 32)), axis=1)

    rn32 = tl.arange(0, 32).to(tl.int64)
    mn_mask = row_mask[:, None] & (rn32[None, :] < n64)
    out_ptrs = rm[:, None] * n64 + rn32[None, :]
    if APPLY_RSTD:
        k_f32 = K + tl.zeros((), dtype=tl.float32)
        rstd = tl.math.rsqrt(tl.div_rn(total_sq, k_f32) + norm_eps)
        tl.store(RSTD_PTR + rm, rstd, mask=row_mask)
        if STORE_RAW:
            tl.store(RAW_MIXES_PTR + out_ptrs, raw, mask=mn_mask)
        tl.store(MIXES_PTR + out_ptrs, raw * rstd[:, None], mask=mn_mask)
    else:
        tl.store(MIXES_PTR + out_ptrs, raw, mask=mn_mask)


@triton.jit(do_not_specialize=["M"])
def _mhc_bwd_dx_packed_kernel(
    X_PTR,
    WP_ROW_PTR,
    DM_PACK_PTR,
    COEF_PTR,
    DX_PTR,
    M,
    K,
    HAS_NORM_TERM: tl.constexpr,
    PACK_N: tl.constexpr,
    K_CHUNK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-dot Tensor Core ``dx = g_scaled @ hc_fn - coef * x`` (zero FP32 ``d_xnorm``)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_kc = tl.program_id(1).to(tl.int64)
    m64 = (M + tl.zeros((), dtype=tl.int64))
    k64 = K + tl.zeros((), dtype=tl.int64)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    rn = tl.arange(0, PACK_N).to(tl.int64)
    rk = tl.arange(0, BLOCK_K).to(tl.int64)
    row_mask = rm < m64
    coef = tl.load(COEF_PTR + rm, mask=row_mask, other=0.0).to(tl.float32) if HAS_NORM_TERM else tl.zeros((BLOCK_M,), dtype=tl.float32)
    dmp = tl.load(DM_PACK_PTR + rm[:, None] * PACK_N + rn[None, :], mask=row_mask[:, None], other=0.0)
    k_base = pid_kc * K_CHUNK
    for k_sub in range(0, K_CHUNK // BLOCK_K):
        k_offs = k_base + k_sub.to(tl.int64) * BLOCK_K + rk
        k_mask = k_offs < k64
        mk = row_mask[:, None] & k_mask[None, :]
        wp = tl.load(WP_ROW_PTR + rn[:, None] * k64 + k_offs[None, :], mask=k_mask[None, :], other=0.0)
        d_xn = tl.dot(dmp, wp, out_dtype=tl.float32)
        if HAS_NORM_TERM:
            x = tl.load(
                X_PTR + rm[:, None] * k64 + k_offs[None, :],
                mask=mk,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            dx = d_xn - x * coef[:, None]
        else:
            dx = d_xn
        tl.store(DX_PTR + rm[:, None] * k64 + k_offs[None, :], dx.to(DX_PTR.dtype.element_ty), mask=mk)


@triton.jit(do_not_specialize=["M"])
def _mhc_bwd_dx_pre_accum_kernel(
    X_PTR,
    WP_ROW_PTR,
    DM_PACK_PTR,
    COEF_PTR,
    G_PRE_PTR,
    PRE_PTR,
    DH_RES_PTR,
    DX_PTR,
    DPRE_PARTIAL_PTR,
    M,
    D,
    NUM_D_CHUNKS,
    PACK_N: tl.constexpr,
    K_CHUNK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NEED_MIX: tl.constexpr,
    NEED_PRE_DX: tl.constexpr,
    NEED_DPRE: tl.constexpr,
    HAS_DH_RES: tl.constexpr,
    NEED_DX: tl.constexpr,
):
    """Single-read fused backward for ``mhc_sublayer_prepare`` (``K == 4``, BF16 ``x``).

    Reads ``x`` ONCE per CTA tile and simultaneously computes:
    - ``dx = dh_res + (dm_pack @ wp_row - coef * x) + pre_k * g_pre`` (supports in-place
      ``DX_PTR == DH_RES_PTR`` because each CTA owns a disjoint ``(rm, k_stream, d_chunk)`` tile),
    - ``dpre_partial[(rm * NUM_D_CHUNKS + d_chunk) * 4 + k_stream] = sum_d(x * g_pre)``.

    Note: only ``M`` is in ``do_not_specialize`` so ``D`` retains Triton ``divisible_by_16``
    specialization for 128-bit ``LDG.128``/``STG.128`` vectorization; ``dpre_tile`` is
    accumulated across ``k_sub`` and reduced once after the loop to avoid repeated SMEM
    layout conversions inside the Tensor Core loop.
    """
    pid_m = tl.program_id(0).to(tl.int64)
    pid_kc = tl.program_id(1).to(tl.int64)
    m64 = M + tl.zeros((), dtype=tl.int64)
    d64 = D + tl.zeros((), dtype=tl.int64)
    hc_dim64 = 4 * d64
    num_d64 = NUM_D_CHUNKS + tl.zeros((), dtype=tl.int64)

    k_stream = pid_kc // num_d64
    d_chunk = pid_kc % num_d64

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    rn = tl.arange(0, PACK_N).to(tl.int64)
    rk = tl.arange(0, BLOCK_K).to(tl.int64)
    row_mask = rm < m64

    if NEED_MIX:
        coef = tl.load(COEF_PTR + rm, mask=row_mask, other=0.0).to(tl.float32)
        dmp = tl.load(DM_PACK_PTR + rm[:, None] * PACK_N + rn[None, :], mask=row_mask[:, None], other=0.0)
    if NEED_PRE_DX:
        pre_k = tl.load(PRE_PTR + rm * 4 + k_stream, mask=row_mask, other=0.0).to(tl.float32)
    if NEED_DPRE:
        dpre_tile = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)

    d_base = d_chunk * K_CHUNK
    for k_sub in range(0, K_CHUNK // BLOCK_K):
        d_offs = d_base + k_sub.to(tl.int64) * BLOCK_K + rk
        d_mask = d_offs < d64
        mk = row_mask[:, None] & d_mask[None, :]
        k_offs = k_stream * d64 + d_offs

        if NEED_DX:
            if NEED_MIX:
                wp = tl.load(
                    WP_ROW_PTR + rn[:, None] * hc_dim64 + k_offs[None, :],
                    mask=d_mask[None, :],
                    other=0.0,
                )
                dx = tl.dot(dmp, wp, out_dtype=tl.float32)
            else:
                dx = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)

        if NEED_MIX or NEED_DPRE:
            x = tl.load(
                X_PTR + rm[:, None] * hc_dim64 + k_offs[None, :],
                mask=mk,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            if NEED_DX and NEED_MIX:
                dx = dx - x * coef[:, None]

        if NEED_PRE_DX or NEED_DPRE:
            g_pre = tl.load(
                G_PRE_PTR + rm[:, None] * d64 + d_offs[None, :],
                mask=mk,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            if NEED_DX and NEED_PRE_DX:
                dx = dx + pre_k[:, None] * g_pre
            if NEED_DPRE:
                dpre_tile = dpre_tile + x * g_pre

        if NEED_DX:
            if HAS_DH_RES:
                dh = tl.load(
                    DH_RES_PTR + rm[:, None] * hc_dim64 + k_offs[None, :],
                    mask=mk,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                dx = dx + dh
            tl.store(
                DX_PTR + rm[:, None] * hc_dim64 + k_offs[None, :],
                dx.to(DX_PTR.dtype.element_ty),
                mask=mk,
            )

    if NEED_DPRE:
        tl.store(
            DPRE_PARTIAL_PTR + (rm * num_d64 + d_chunk) * 4 + k_stream,
            tl.sum(dpre_tile, axis=1),
            mask=row_mask,
        )


# ---------------------------------------------------------------------------
# Internal Launch & Reference Helpers
# ---------------------------------------------------------------------------


def _pack_fn_tmem(fn_c: torch.Tensor, *, n_terms: int) -> torch.Tensor:
    n, k = int(fn_c.shape[0]), int(fn_c.shape[1])
    block_n = 32 if n_terms == 1 else 64
    wp = torch.empty((k, block_n), dtype=torch.bfloat16, device=fn_c.device)
    if k > 0:
        _mhc_pack_fn_tmem_kernel[(triton.cdiv(k, 256),)](
            fn_c,
            wp,
            n,
            k,
            N_TERMS=n_terms,
            BLOCK_N=block_n,
            BLOCK_K=256,
            num_warps=4,
        )
    return wp


def _launch_norm_linear_fwd(
    x_2d: torch.Tensor,
    fn_c: torch.Tensor,
    *,
    norm_eps: float,
    apply_rstd: bool,
    store_raw: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    """Dispatch SM100 packed IN-TMEM TC (BF16 ``x``, ``N <= 32``) or IEEE FP32 on CUDA."""
    rows, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    n = int(fn_c.shape[0])
    device = x_2d.device
    rstd = torch.empty((rows,), dtype=torch.float32, device=device) if apply_rstd else None
    raw_mixes = (
        torch.empty((rows, n), dtype=torch.float32, device=device)
        if (apply_rstd and store_raw)
        else None
    )
    mixes = torch.empty((rows, n), dtype=torch.float32, device=device)
    if rows == 0 or n == 0:
        return rstd, raw_mixes, mixes

    dummy_f32 = get_dummy_out_buf(device, torch.float32)

    # Fast SM100 BF16 Tensor Core packed IN-TMEM path (0-ULP across ALL T: 1..512K!).
    if x_2d.dtype is torch.bfloat16 and n <= 32 and is_sm100(device):
        n_terms = 1 if fn_c.dtype is torch.bfloat16 else 2
        block_n = 32 if n_terms == 1 else 64
        num_chunks = triton.cdiv(k, DSV41_MHC_CHUNK_K)
        with torch.cuda.device(device):
            wp = _pack_fn_tmem(fn_c, n_terms=n_terms)
            if rows <= _MHC_TMEM_SPLITK_MAX_ROWS and num_chunks > 1:
                bm = _MHC_TMEM_BLOCK_M_SPLITK
                grid_m = triton.cdiv(rows, bm)
                partial_sq = (
                    torch.empty((rows, num_chunks), dtype=torch.float32, device=device)
                    if apply_rstd
                    else dummy_f32
                )
                partial_dot = torch.empty((rows, num_chunks, block_n), dtype=torch.float32, device=device)
                _mhc_norm_linear_tmem_splitk_kernel[(grid_m, num_chunks)](
                    x_2d,
                    wp,
                    partial_sq,
                    partial_dot,
                    rows,
                    k,
                    num_chunks,
                    COMPUTE_SQ=apply_rstd,
                    CHUNK_K=DSV41_MHC_CHUNK_K,
                    BLOCK_M=bm,
                    BLOCK_N=block_n,
                    BLOCK_K=_MHC_TMEM_BLOCK_K,
                    num_warps=4,
                    num_stages=3,
                    enable_fp_fusion=False,
                )
                _mhc_norm_linear_tmem_fold_kernel[(grid_m,)](
                    partial_sq,
                    partial_dot,
                    rstd if rstd is not None else dummy_f32,
                    raw_mixes if raw_mixes is not None else dummy_f32,
                    mixes,
                    rows,
                    n,
                    k,
                    num_chunks,
                    float(norm_eps),
                    APPLY_RSTD=apply_rstd,
                    STORE_RAW=bool(apply_rstd and store_raw),
                    N_TERMS=n_terms,
                    BLOCK_M=bm,
                    BLOCK_N=block_n,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            else:
                bm = _MHC_TMEM_BLOCK_M_SINGLE
                grid_m = triton.cdiv(rows, bm)
                _mhc_norm_linear_tmem_single_kernel[(grid_m,)](
                    x_2d,
                    wp,
                    rstd if rstd is not None else dummy_f32,
                    raw_mixes if raw_mixes is not None else dummy_f32,
                    mixes,
                    rows,
                    n,
                    k,
                    float(norm_eps),
                    APPLY_RSTD=apply_rstd,
                    STORE_RAW=bool(apply_rstd and store_raw),
                    N_TERMS=n_terms,
                    CHUNK_K=DSV41_MHC_CHUNK_K,
                    BLOCK_M=bm,
                    BLOCK_N=block_n,
                    BLOCK_K=_MHC_TMEM_BLOCK_K,
                    num_warps=4,
                    num_stages=3,
                    enable_fp_fusion=False,
                )
        return rstd, raw_mixes, mixes

    # Exact IEEE FP32 path for FP32 inputs (e.g. mhc_mix_linear after unweighted_rms_norm) or N > 32.
    fn_f32 = fn_c.to(torch.float32).contiguous()
    num_chunks = triton.cdiv(k, _MHC_IEEE_CHUNK_K)
    grid_m = triton.cdiv(rows, _MHC_BLOCK_M)
    grid_n = triton.cdiv(n, _MHC_BLOCK_N)

    with torch.cuda.device(device):
        if rows <= _MHC_SPLITK_MAX_ROWS and num_chunks > 1:
            partial_sq = (
                torch.empty((rows, num_chunks), dtype=torch.float32, device=device)
                if apply_rstd
                else dummy_f32
            )
            partial_dot = torch.empty((rows, num_chunks, n), dtype=torch.float32, device=device)
            _mhc_norm_linear_splitk_kernel[(grid_m, num_chunks, grid_n)](
                x_2d,
                fn_f32,
                partial_sq,
                partial_dot,
                rows,
                n,
                k,
                num_chunks,
                COMPUTE_SQ=apply_rstd,
                CHUNK_K=_MHC_IEEE_CHUNK_K,
                BLOCK_M=_MHC_BLOCK_M,
                BLOCK_N=_MHC_BLOCK_N,
                BLOCK_K=_MHC_BLOCK_K,
                num_warps=4,
                enable_fp_fusion=False,
            )
            _mhc_norm_linear_fold_kernel[(grid_m, grid_n)](
                partial_sq,
                partial_dot,
                rstd if rstd is not None else dummy_f32,
                raw_mixes if raw_mixes is not None else dummy_f32,
                mixes,
                rows,
                n,
                k,
                num_chunks,
                float(norm_eps),
                APPLY_RSTD=apply_rstd,
                STORE_RAW=bool(apply_rstd and store_raw),
                BLOCK_M=_MHC_BLOCK_M,
                BLOCK_N=_MHC_BLOCK_N,
                num_warps=4,
                enable_fp_fusion=False,
            )
        else:
            _mhc_norm_linear_single_pass_kernel[(grid_m, grid_n)](
                x_2d,
                fn_f32,
                rstd if rstd is not None else dummy_f32,
                raw_mixes if raw_mixes is not None else dummy_f32,
                mixes,
                rows,
                n,
                k,
                float(norm_eps),
                APPLY_RSTD=apply_rstd,
                STORE_RAW=bool(apply_rstd and store_raw),
                CHUNK_K=_MHC_IEEE_CHUNK_K,
                BLOCK_M=_MHC_BLOCK_M,
                BLOCK_N=_MHC_BLOCK_N,
                BLOCK_K=_MHC_BLOCK_K,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return rstd, raw_mixes, mixes


def _launch_norm_linear_bwd(
    g_scaled: torch.Tensor,
    c_coef: torch.Tensor | None,
    x_2d: torch.Tensor,
    fn_c: torch.Tensor,
    *,
    need_dx: bool,
    need_dfn: bool,
    x_dtype: torch.dtype,
    fn_dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    rows, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    n = int(fn_c.shape[0])
    device = x_2d.device
    dx: torch.Tensor | None = None
    d_fn: torch.Tensor | None = None

    if rows == 0:
        if need_dx:
            dx = torch.zeros_like(x_2d, dtype=x_dtype)
        if need_dfn:
            d_fn = torch.zeros((n, k), dtype=fn_dtype, device=device)
        return dx, d_fn

    # Fast SM100 Tensor Core backward for BF16 x & N <= 32 (zero FP32 x_norm/d_xnorm!).
    if x_2d.dtype is torch.bfloat16 and n <= 32 and is_sm100(device):
        with torch.cuda.device(device):
            g_hi = g_scaled.to(torch.bfloat16)
            if need_dx:
                dx = torch.empty((rows, k), dtype=x_dtype, device=device)
                has_norm = c_coef is not None
                c_arg = c_coef if has_norm else get_dummy_out_buf(device, torch.float32)
                if x_dtype is torch.bfloat16:
                    # Output dx is BF16 (7-bit mantissa): 32-wide [g_hi] @ [w_hi] hits half-ULP
                    # BF16 parity against FP64 while eliminating 128-wide padding/copy overhead.
                    pack_n = 32
                    dm_pack = F.pad(g_hi, (0, pack_n - n)) if n < pack_n else g_hi
                    w_hi = fn_c if fn_c.dtype is torch.bfloat16 else fn_c.to(torch.bfloat16)
                    wp_row = F.pad(w_hi, (0, 0, 0, pack_n - n)) if n < pack_n else w_hi
                    bm, bk, kc, nw = 64, 128, 1024, 4
                else:
                    pack_n = 128
                    g_lo = (g_scaled - g_hi.to(torch.float32)).to(torch.bfloat16)
                    fn_f32 = fn_c.to(torch.float32)
                    w_hi = fn_f32.to(torch.bfloat16)
                    w_lo = (fn_f32 - w_hi.to(torch.float32)).to(torch.bfloat16)
                    dm_pack = torch.zeros((rows, pack_n), dtype=torch.bfloat16, device=device)
                    dm_pack[:, :n] = g_hi
                    dm_pack[:, 32 : 32 + n] = g_hi
                    dm_pack[:, 64 : 64 + n] = g_lo
                    wp_row = torch.zeros((pack_n, k), dtype=torch.bfloat16, device=device)
                    wp_row[:n] = w_hi
                    wp_row[32 : 32 + n] = w_lo
                    wp_row[64 : 64 + n] = w_hi
                    bm, bk, kc, nw = 64, 256, 2048, 8
                _mhc_bwd_dx_packed_kernel[(triton.cdiv(rows, bm), triton.cdiv(k, kc))](
                    x_2d,
                    wp_row,
                    dm_pack,
                    c_arg,
                    dx,
                    rows,
                    k,
                    HAS_NORM_TERM=has_norm,
                    PACK_N=pack_n,
                    K_CHUNK=kc,
                    BLOCK_M=bm,
                    BLOCK_K=bk,
                    num_warps=nw,
                )
            if need_dfn:
                if fn_dtype is torch.bfloat16:
                    d_fn = torch.mm(g_hi.T, x_2d).to(fn_dtype)
                else:
                    g_lo = (g_scaled - g_hi.to(torch.float32)).to(torch.bfloat16)
                    d_fn = (
                        torch.mm(g_hi.T, x_2d, out_dtype=torch.float32)
                        + torch.mm(g_lo.T, x_2d, out_dtype=torch.float32)
                    ).to(fn_dtype)
        return dx, d_fn

    fn_f32 = fn_c.to(torch.float32).contiguous()
    with torch.cuda.device(device):
        if need_dx:
            dx = torch.empty((rows, k), dtype=x_dtype, device=device)
            has_norm = c_coef is not None
            c_arg = c_coef if has_norm else get_dummy_out_buf(device, torch.float32)
            _mhc_norm_linear_bwd_dx_kernel[
                (triton.cdiv(rows, _MHC_BWD_DX_BLOCK_M), triton.cdiv(k, _MHC_BWD_DX_BLOCK_D))
            ](
                g_scaled,
                c_arg,
                x_2d,
                fn_f32,
                dx,
                rows,
                n,
                k,
                HAS_NORM_TERM=has_norm,
                BLOCK_M=_MHC_BWD_DX_BLOCK_M,
                BLOCK_D=_MHC_BWD_DX_BLOCK_D,
                BLOCK_N=_MHC_BLOCK_N,
                num_warps=4,
            )
        if need_dfn:
            max_splits = 8 if is_sm100(device) else 4
            m_chunk = max(_MHC_BWD_DW_BLOCK_M, triton.cdiv(rows, max_splits))
            num_splits = triton.cdiv(rows, m_chunk)
            dw_partial = torch.empty((num_splits, n, k), dtype=torch.float32, device=device)
            _mhc_norm_linear_bwd_dw_partial_kernel[
                (num_splits, triton.cdiv(k, _MHC_BWD_DW_BLOCK_D), triton.cdiv(n, _MHC_BLOCK_N))
            ](
                g_scaled,
                x_2d,
                dw_partial,
                rows,
                n,
                k,
                m_chunk,
                BLOCK_M=_MHC_BWD_DW_BLOCK_M,
                BLOCK_N=_MHC_BLOCK_N,
                BLOCK_D=_MHC_BWD_DW_BLOCK_D,
                num_warps=4,
            )
            d_fn = dw_partial.sum(dim=0).to(fn_dtype)
    return dx, d_fn


def _launch_fused_sinkhorn_bwd(
    comb_sm: torch.Tensor,
    pre_sig: torch.Tensor,
    post_sig: torch.Tensor,
    scale_c: torch.Tensor,
    rstd: torch.Tensor,
    raw_mixes: torch.Tensor,
    d_pre_c: torch.Tensor,
    d_post_c: torch.Tensor,
    d_comb_c: torch.Tensor,
    *,
    rows: int,
    hc_dim: int,
    k: int,
    iters: int,
    hc_eps: float,
    scale_dtype: torch.dtype,
    base_dtype: torch.dtype,
    need_s: bool,
    need_b: bool,
    need_gscaled: bool,
    need_ghi_pack: bool,
    need_glo: bool,
    need_ccoef: bool,
    pack_n: int = 32,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Replay Sinkhorn states ephemerally and run fused backward + deterministic fold."""
    device = comb_sm.device
    mix_dim = (2 + k) * k
    dummy_f32 = get_dummy_out_buf(device, torch.float32)
    dummy_bf16 = get_dummy_out_buf(device, torch.bfloat16)

    num_blocks = triton.cdiv(rows, _MHC_SINKHORN_BWD_FUSED_BLOCK_ROWS)
    states = torch.empty((rows, 2 * iters, k, k), dtype=torch.float32, device=device)
    g_scaled = torch.empty((rows, mix_dim), dtype=torch.float32, device=device) if need_gscaled else None
    g_hi_pack = torch.empty((rows, pack_n), dtype=torch.bfloat16, device=device) if need_ghi_pack else None
    g_lo = torch.empty((rows, mix_dim), dtype=torch.bfloat16, device=device) if need_glo else None
    c_coef = torch.empty((rows,), dtype=torch.float32, device=device) if need_ccoef else None
    dscale_partial = torch.empty((num_blocks, 3), dtype=torch.float32, device=device) if need_s else None
    dbase_partial = torch.empty((num_blocks, mix_dim), dtype=torch.float32, device=device) if need_b else None

    with torch.cuda.device(device):
        _mhc_sinkhorn_replay_states_kernel[(triton.cdiv(rows, _MHC_SINKHORN_BLOCK_ROWS),)](
            comb_sm,
            states,
            rows,
            float(hc_eps),
            K=k,
            N_ITERS=iters,
            BLOCK_LEADING=_MHC_SINKHORN_BLOCK_ROWS,
            num_warps=4,
            enable_fp_fusion=False,
        )
        _mhc_split_sinkhorn_bwd_fused_kernel[(num_blocks,)](
            states,
            d_pre_c,
            d_post_c,
            d_comb_c,
            pre_sig,
            post_sig,
            comb_sm,
            scale_c,
            rstd,
            raw_mixes,
            g_scaled if g_scaled is not None else dummy_f32,
            g_hi_pack if g_hi_pack is not None else dummy_bf16,
            g_lo if g_lo is not None else dummy_bf16,
            c_coef if c_coef is not None else dummy_f32,
            dscale_partial if dscale_partial is not None else dummy_f32,
            dbase_partial if dbase_partial is not None else dummy_f32,
            rows,
            hc_dim,
            float(hc_eps),
            POST_MULT=DSV41_MHC_POST_MULTIPLIER,
            K=k,
            N_ITERS=iters,
            PACK_N=pack_n,
            BLOCK_LEADING=_MHC_SINKHORN_BWD_FUSED_BLOCK_ROWS,
            NEED_GSCALED=need_gscaled,
            NEED_GHI_PACK=need_ghi_pack,
            NEED_GLO=need_glo,
            NEED_CCOEF=need_ccoef,
            NEED_DSCALE=need_s,
            NEED_DBASE=need_b,
            num_warps=4,
        )
        del states

        d_scale: torch.Tensor | None = None
        d_base: torch.Tensor | None = None
        if need_s or need_b:
            d_scale = torch.empty((3,), dtype=scale_dtype, device=device) if need_s else None
            d_base = torch.empty((mix_dim,), dtype=base_dtype, device=device) if need_b else None
            row_pow2 = 1 << (mix_dim - 1).bit_length()
            _mhc_fold_dscale_dbase_kernel[(1,)](
                dscale_partial if dscale_partial is not None else dummy_f32,
                dbase_partial if dbase_partial is not None else dummy_f32,
                d_scale if d_scale is not None else get_dummy_out_buf(device, scale_dtype),
                d_base if d_base is not None else get_dummy_out_buf(device, base_dtype),
                num_blocks,
                ROW=mix_dim,
                ROW_POW2=row_pow2,
                BLOCK_B=64,
                NEED_DSCALE=need_s,
                NEED_DBASE=need_b,
                num_warps=4,
            )

    return g_scaled, g_hi_pack, g_lo, c_coef, d_scale, d_base


def _split_sinkhorn_cpu_ref(
    mixes: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    hc_mult: int,
    sinkhorn_iters: int,
    hc_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    k = hc_mult
    m = mixes.to(torch.float32)
    s = scale.to(torch.float32)
    b = base.to(torch.float32)
    pre_w, post_w, comb_w = m.split([k, k, k * k], dim=-1)
    pre_b, post_b, comb_b = b.split([k, k, k * k], dim=-1)
    pre = torch.sigmoid(pre_w * s[0] + pre_b) + float(hc_eps)
    post = DSV41_MHC_POST_MULTIPLIER * torch.sigmoid(post_w * s[1] + post_b)
    comb_logits = comb_w.reshape(*m.shape[:-1], k, k) * s[2] + comb_b.reshape(k, k)
    comb = torch.softmax(comb_logits, dim=-1) + float(hc_eps)
    comb = comb / (comb.sum(dim=-2, keepdim=True) + float(hc_eps))
    for _ in range(max(int(sinkhorn_iters), 1) - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + float(hc_eps))
        comb = comb / (comb.sum(dim=-2, keepdim=True) + float(hc_eps))
    return pre, post, comb


# ---------------------------------------------------------------------------
# Autograd Functions & Public Modular Operators
# ---------------------------------------------------------------------------


class _MhcUnweightedRmsNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, eps: float) -> torch.Tensor:
        d = int(x.shape[-1])
        x2 = x.reshape(-1, d).contiguous()
        rows = int(x2.shape[0])
        out = torch.empty((rows, d), dtype=torch.float32, device=x.device)
        rstd = torch.empty((rows,), dtype=torch.float32, device=x.device)
        if rows > 0:
            with torch.cuda.device(x.device):
                _mhc_unweighted_rms_fwd_kernel[(rows,)](
                    x2,
                    out,
                    rstd,
                    rows,
                    d,
                    float(eps),
                    CHUNK_K=DSV41_MHC_CHUNK_K,
                    BLOCK_K=_MHC_BLOCK_K,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(x2, rstd)
        return out.reshape(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None
        x2, rstd = ctx.saved_tensors
        rows, d = int(x2.shape[0]), int(x2.shape[1])
        dy = grad_output.reshape(rows, d).contiguous()
        dx = torch.empty((rows, d), dtype=ctx.x_dtype, device=x2.device)
        if rows > 0:
            with torch.cuda.device(x2.device):
                _mhc_unweighted_rms_bwd_kernel[(rows,)](
                    x2,
                    rstd,
                    dy,
                    dx,
                    rows,
                    d,
                    BLOCK_K=512,
                    num_warps=4,
                )
        return dx.reshape(ctx.x_shape), None


def mhc_unweighted_rms_norm(x: torch.Tensor, eps: float = DSV41_NORM_EPS) -> torch.Tensor:
    """Fixed-tile ``0-ULP`` FP32 unweighted RMSNorm ``x.float() * rsqrt(mean(x^2) + eps)``."""
    if x.ndim < 2 or int(x.shape[-1]) <= 0:
        raise ValueError(f"mhc_unweighted_rms_norm expects ndim >= 2 with D > 0, got {tuple(x.shape)}")
    if x.is_cuda:
        return _MhcUnweightedRmsNormFn.apply(x, float(eps))
    xf = x.to(torch.float32)
    rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps))
    return xf * rstd


class _MhcMixLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x_norm: torch.Tensor, hc_fn: torch.Tensor) -> torch.Tensor:
        orig_shape = x_norm.shape
        k = int(x_norm.shape[-1])
        n = int(hc_fn.shape[0])
        x2 = x_norm.reshape(-1, k).contiguous()
        fn_f32 = hc_fn.to(torch.float32).contiguous()
        _, _, mixes = _launch_norm_linear_fwd(
            x2,
            fn_f32,
            norm_eps=0.0,
            apply_rstd=False,
            store_raw=False,
        )
        ctx.x_shape = orig_shape
        ctx.x_dtype = x_norm.dtype
        ctx.fn_dtype = hc_fn.dtype
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(x2, fn_f32)
        return mixes.reshape(*orig_shape[:-1], n)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor):
        need_x, need_fn = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        if not (need_x or need_fn):
            return None, None
        x2, fn_f32 = ctx.saved_tensors
        rows = int(x2.shape[0])
        n = int(fn_f32.shape[0])
        g2 = grad_output.reshape(rows, n).to(torch.float32).contiguous()
        dx, d_fn = _launch_norm_linear_bwd(
            g2,
            None,
            x2,
            fn_f32,
            need_dx=need_x,
            need_dfn=need_fn,
            x_dtype=ctx.x_dtype,
            fn_dtype=ctx.fn_dtype,
        )
        return (None if dx is None else dx.reshape(ctx.x_shape)), d_fn


def mhc_mix_linear(x_norm: torch.Tensor, hc_fn: torch.Tensor) -> torch.Tensor:
    """Fixed-chunk ``0-ULP`` IEEE FP32 projection ``x_norm @ hc_fn^T``."""
    if x_norm.ndim < 2 or hc_fn.ndim != 2:
        raise ValueError(
            f"mhc_mix_linear expects x_norm.ndim >= 2 and 2D hc_fn, got "
            f"{tuple(x_norm.shape)} and {tuple(hc_fn.shape)}"
        )
    if int(x_norm.shape[-1]) != int(hc_fn.shape[1]):
        raise ValueError(
            f"mhc_mix_linear K mismatch: x_norm has {int(x_norm.shape[-1])}, hc_fn has {int(hc_fn.shape[1])}"
        )
    if x_norm.device != hc_fn.device:
        raise ValueError("x_norm and hc_fn must be on the same device")
    if x_norm.is_cuda:
        return _MhcMixLinearFn.apply(x_norm, hc_fn)
    return F.linear(x_norm.to(torch.float32), hc_fn.to(torch.float32))


class _MhcSplitSinkhornFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        mixes: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        hc_mult: int,
        sinkhorn_iters: int,
        hc_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k = hc_mult
        iters = max(int(sinkhorn_iters), 1)
        leading = mixes.shape[:-1]
        rows = _leading_rows(mixes.shape, 1)
        device = mixes.device

        mixes_c = mixes.to(torch.float32).contiguous()
        scale_c = hc_scale.to(torch.float32).contiguous()
        base_c = hc_base.to(torch.float32).contiguous()
        save_states = bool(any(ctx.needs_input_grad[:3]))

        pre = torch.empty((*leading, k), dtype=torch.float32, device=device)
        post = torch.empty((*leading, k), dtype=torch.float32, device=device)
        comb = torch.empty((*leading, k, k), dtype=torch.float32, device=device)

        if save_states:
            pre_sig = torch.empty((rows, k), dtype=torch.float32, device=device)
            post_sig = torch.empty((rows, k), dtype=torch.float32, device=device)
            comb_sm = torch.empty((rows, k, k), dtype=torch.float32, device=device)
        else:
            dummy = get_dummy_out_buf(device, torch.float32)
            pre_sig = post_sig = comb_sm = dummy

        if rows > 0:
            with torch.cuda.device(device):
                _mhc_split_sinkhorn_fwd_kernel[(triton.cdiv(rows, _MHC_SINKHORN_BLOCK_ROWS),)](
                    mixes_c,
                    scale_c,
                    base_c,
                    pre,
                    post,
                    comb,
                    pre_sig,
                    post_sig,
                    comb_sm,
                    rows,
                    float(hc_eps),
                    POST_MULT=DSV41_MHC_POST_MULTIPLIER,
                    K=k,
                    N_ITERS=iters,
                    SAVE_STATES=save_states,
                    BLOCK_LEADING=_MHC_SINKHORN_BLOCK_ROWS,
                    num_warps=4,
                    enable_fp_fusion=False,
                )

        ctx.hc_mult = k
        ctx.iters = iters
        ctx.hc_eps = float(hc_eps)
        ctx.leading = tuple(leading)
        ctx.dtypes = (mixes.dtype, hc_scale.dtype, hc_base.dtype)
        if save_states:
            ctx.save_for_backward(mixes_c, scale_c, pre_sig, post_sig, comb_sm)
        return pre, post, comb

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, d_pre: torch.Tensor | None, d_post: torch.Tensor | None, d_comb: torch.Tensor | None):
        need_m, need_s, need_b = (bool(ctx.needs_input_grad[i]) for i in range(3))
        if not (need_m or need_s or need_b):
            return None, None, None, None, None, None
        mixes_c, scale_c, pre_sig, post_sig, comb_sm = ctx.saved_tensors
        k = ctx.hc_mult
        iters = ctx.iters
        rows = int(pre_sig.shape[0])
        mix_dim = (2 + k) * k
        device = mixes_c.device
        mixes_dtype, scale_dtype, base_dtype = ctx.dtypes

        if rows == 0:
            return (
                torch.zeros((*ctx.leading, mix_dim), dtype=mixes_dtype, device=device) if need_m else None,
                torch.zeros((3,), dtype=scale_dtype, device=device) if need_s else None,
                torch.zeros((mix_dim,), dtype=base_dtype, device=device) if need_b else None,
                None,
                None,
                None,
            )

        d_pre_c = torch.zeros_like(pre_sig) if d_pre is None else d_pre.reshape(rows, k).to(torch.float32).contiguous()
        d_post_c = (
            torch.zeros_like(post_sig) if d_post is None else d_post.reshape(rows, k).to(torch.float32).contiguous()
        )
        d_comb_c = (
            torch.zeros_like(comb_sm) if d_comb is None else d_comb.reshape(rows, k, k).to(torch.float32).contiguous()
        )

        # Ephemerally reconstruct Sinkhorn trajectory in HBM only during backward.
        states = torch.empty((rows, 2 * iters, k, k), dtype=torch.float32, device=device)
        d_mixes = torch.empty((rows, mix_dim), dtype=torch.float32, device=device)
        d_logit = torch.empty((rows, mix_dim), dtype=torch.float32, device=device)
        grid = (triton.cdiv(rows, _MHC_SINKHORN_BLOCK_ROWS),)
        with torch.cuda.device(device):
            _mhc_sinkhorn_replay_states_kernel[grid](
                comb_sm,
                states,
                rows,
                ctx.hc_eps,
                K=k,
                N_ITERS=iters,
                BLOCK_LEADING=_MHC_SINKHORN_BLOCK_ROWS,
                num_warps=4,
                enable_fp_fusion=False,
            )
            _mhc_split_sinkhorn_bwd_kernel[grid](
                states,
                d_pre_c,
                d_post_c,
                d_comb_c,
                pre_sig,
                post_sig,
                comb_sm,
                scale_c,
                d_mixes,
                d_logit,
                rows,
                ctx.hc_eps,
                POST_MULT=DSV41_MHC_POST_MULTIPLIER,
                K=k,
                N_ITERS=iters,
                BLOCK_LEADING=_MHC_SINKHORN_BLOCK_ROWS,
                num_warps=4,
            )
        del states

        d_scale: torch.Tensor | None = None
        if need_s:
            mixes_flat = mixes_c.reshape(rows, mix_dim)
            d_scale = torch.stack(
                (
                    (mixes_flat[:, :k] * d_logit[:, :k]).sum(),
                    (mixes_flat[:, k : 2 * k] * d_logit[:, k : 2 * k]).sum(),
                    (mixes_flat[:, 2 * k :] * d_logit[:, 2 * k :]).sum(),
                )
            ).to(scale_dtype)
        d_base = d_logit.sum(dim=0).to(base_dtype) if need_b else None
        out_dm = d_mixes.reshape(*ctx.leading, mix_dim).to(mixes_dtype) if need_m else None
        return out_dm, d_scale, d_base, None, None, None


def mhc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    hc_mult: int = DSV41_HC_MULT,
    sinkhorn_iters: int = DSV41_HC_SINKHORN_ITERS,
    hc_eps: float = DSV41_HC_EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split ``mixes [..., (2+hc)*hc]`` into FP32 ``(pre, post, comb)`` with Sinkhorn projection."""
    k = _validate_hc_mult(hc_mult)
    expected_mix = (2 + k) * k
    if mixes.ndim < 2 or int(mixes.shape[-1]) != expected_mix:
        raise ValueError(f"mixes last dim must be {expected_mix}, got {tuple(mixes.shape)}")
    if tuple(hc_scale.shape) != (3,):
        raise ValueError(f"hc_scale must have shape (3,), got {tuple(hc_scale.shape)}")
    if tuple(hc_base.shape) != (expected_mix,):
        raise ValueError(f"hc_base must have shape ({expected_mix},), got {tuple(hc_base.shape)}")
    if hc_scale.device != mixes.device or hc_base.device != mixes.device:
        raise ValueError("mixes, hc_scale, and hc_base must share one device")
    if mixes.is_cuda:
        if not torch.is_grad_enabled():
            mixes, hc_scale, hc_base = mixes.detach(), hc_scale.detach(), hc_base.detach()
        return _MhcSplitSinkhornFn.apply(mixes, hc_scale, hc_base, k, int(sinkhorn_iters), float(hc_eps))
    return _split_sinkhorn_cpu_ref(mixes, hc_scale, hc_base, k, int(sinkhorn_iters), float(hc_eps))


class _MhcMixesFusedFn(torch.autograd.Function):
    """Fused single-pass mHC mixes: norm + linear + split + Sinkhorn with zero FP32 ``x_norm``."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_eps: float,
        hc_mult: int,
        sinkhorn_iters: int,
        hc_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k = hc_mult
        iters = max(int(sinkhorn_iters), 1)
        leading = x.shape[:-2]
        hc_dim = int(x.shape[-2]) * int(x.shape[-1])
        mix_dim = (2 + k) * k
        rows = _leading_rows(x.shape, 2)
        device = x.device

        x_2d = x.reshape(rows, hc_dim).contiguous()
        fn_c = hc_fn.contiguous()
        scale_c = hc_scale.to(torch.float32).contiguous()
        base_c = hc_base.to(torch.float32).contiguous()
        save_states = bool(any(ctx.needs_input_grad[:4]))

        rstd, raw_mixes, mixes = _launch_norm_linear_fwd(
            x_2d,
            fn_c,
            norm_eps=float(norm_eps),
            apply_rstd=True,
            store_raw=save_states,
        )
        assert rstd is not None

        pre = torch.empty((*leading, k), dtype=torch.float32, device=device)
        post = torch.empty((*leading, k), dtype=torch.float32, device=device)
        comb = torch.empty((*leading, k, k), dtype=torch.float32, device=device)

        if save_states:
            pre_sig = torch.empty((rows, k), dtype=torch.float32, device=device)
            post_sig = torch.empty((rows, k), dtype=torch.float32, device=device)
            comb_sm = torch.empty((rows, k, k), dtype=torch.float32, device=device)
        else:
            dummy = get_dummy_out_buf(device, torch.float32)
            pre_sig = post_sig = comb_sm = dummy

        if rows > 0:
            with torch.cuda.device(device):
                _mhc_split_sinkhorn_fwd_kernel[(triton.cdiv(rows, _MHC_SINKHORN_BLOCK_ROWS),)](
                    mixes,
                    scale_c,
                    base_c,
                    pre,
                    post,
                    comb,
                    pre_sig,
                    post_sig,
                    comb_sm,
                    rows,
                    float(hc_eps),
                    POST_MULT=DSV41_MHC_POST_MULTIPLIER,
                    K=k,
                    N_ITERS=iters,
                    SAVE_STATES=save_states,
                    BLOCK_LEADING=_MHC_SINKHORN_BLOCK_ROWS,
                    num_warps=4,
                    enable_fp_fusion=False,
                )

        ctx.x_shape = x.shape
        ctx.hc_mult = k
        ctx.iters = iters
        ctx.hc_eps = float(hc_eps)
        ctx.dtypes = (x.dtype, hc_fn.dtype, hc_scale.dtype, hc_base.dtype)
        if save_states:
            assert raw_mixes is not None
            ctx.save_for_backward(x_2d, fn_c, scale_c, rstd, raw_mixes, pre_sig, post_sig, comb_sm)
        return pre, post, comb

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, d_pre: torch.Tensor | None, d_post: torch.Tensor | None, d_comb: torch.Tensor | None):
        need_x, need_fn, need_s, need_b = (bool(ctx.needs_input_grad[i]) for i in range(4))
        if not (need_x or need_fn or need_s or need_b):
            return None, None, None, None, None, None, None, None

        x_2d, fn_c, scale_c, rstd, raw_mixes, pre_sig, post_sig, comb_sm = ctx.saved_tensors
        k = ctx.hc_mult
        iters = ctx.iters
        rows, hc_dim = int(x_2d.shape[0]), int(x_2d.shape[1])
        mix_dim = (2 + k) * k
        device = x_2d.device
        x_dtype, fn_dtype, scale_dtype, base_dtype = ctx.dtypes

        if rows == 0:
            return (
                torch.zeros(ctx.x_shape, dtype=x_dtype, device=device) if need_x else None,
                torch.zeros((mix_dim, hc_dim), dtype=fn_dtype, device=device) if need_fn else None,
                torch.zeros((3,), dtype=scale_dtype, device=device) if need_s else None,
                torch.zeros((mix_dim,), dtype=base_dtype, device=device) if need_b else None,
                None,
                None,
                None,
                None,
            )

        d_pre_c = torch.zeros_like(pre_sig) if d_pre is None else d_pre.reshape(rows, k).to(torch.float32).contiguous()
        d_post_c = (
            torch.zeros_like(post_sig) if d_post is None else d_post.reshape(rows, k).to(torch.float32).contiguous()
        )
        d_comb_c = (
            torch.zeros_like(comb_sm) if d_comb is None else d_comb.reshape(rows, k, k).to(torch.float32).contiguous()
        )

        sm100_bf16_fast = (
            x_2d.dtype is torch.bfloat16
            and x_dtype is torch.bfloat16
            and mix_dim <= 32
            and is_sm100(device)
        )
        g_scaled, g_hi_pack, g_lo, c_coef, d_scale, d_base = _launch_fused_sinkhorn_bwd(
            comb_sm,
            pre_sig,
            post_sig,
            scale_c,
            rstd,
            raw_mixes,
            d_pre_c,
            d_post_c,
            d_comb_c,
            rows=rows,
            hc_dim=hc_dim,
            k=k,
            iters=iters,
            hc_eps=ctx.hc_eps,
            scale_dtype=scale_dtype,
            base_dtype=base_dtype,
            need_s=need_s,
            need_b=need_b,
            need_gscaled=bool((need_x or need_fn) and not sm100_bf16_fast),
            need_ghi_pack=bool((need_x or need_fn) and sm100_bf16_fast),
            need_glo=bool(need_fn and sm100_bf16_fast and fn_dtype is not torch.bfloat16),
            need_ccoef=need_x,
            pack_n=32,
        )

        dx: torch.Tensor | None = None
        d_fn: torch.Tensor | None = None
        if need_x or need_fn:
            if sm100_bf16_fast:
                assert g_hi_pack is not None
                with torch.cuda.device(device):
                    if need_x:
                        assert c_coef is not None
                        dx_2d = torch.empty((rows, hc_dim), dtype=x_dtype, device=device)
                        w_hi = fn_c if fn_c.dtype is torch.bfloat16 else fn_c.to(torch.bfloat16)
                        wp_row = F.pad(w_hi, (0, 0, 0, 32 - mix_dim)) if mix_dim < 32 else w_hi
                        _mhc_bwd_dx_packed_kernel[(triton.cdiv(rows, 64), triton.cdiv(hc_dim, 1024))](
                            x_2d,
                            wp_row,
                            g_hi_pack,
                            c_coef,
                            dx_2d,
                            rows,
                            hc_dim,
                            HAS_NORM_TERM=True,
                            PACK_N=32,
                            K_CHUNK=1024,
                            BLOCK_M=64,
                            BLOCK_K=128,
                            num_warps=4,
                        )
                        dx = dx_2d.reshape(ctx.x_shape)
                    if need_fn:
                        g_hi = g_hi_pack[:, :mix_dim]
                        if fn_dtype is torch.bfloat16:
                            d_fn = torch.mm(g_hi.T, x_2d).to(fn_dtype)
                        else:
                            assert g_lo is not None
                            d_fn = (
                                torch.mm(g_hi.T, x_2d, out_dtype=torch.float32)
                                + torch.mm(g_lo.T, x_2d, out_dtype=torch.float32)
                            ).to(fn_dtype)
            else:
                assert g_scaled is not None
                dx_2d, d_fn = _launch_norm_linear_bwd(
                    g_scaled,
                    c_coef,
                    x_2d,
                    fn_c,
                    need_dx=need_x,
                    need_dfn=need_fn,
                    x_dtype=x_dtype,
                    fn_dtype=fn_dtype,
                )
                if dx_2d is not None:
                    dx = dx_2d.reshape(ctx.x_shape)

        return dx, d_fn, d_scale, d_base, None, None, None, None


def mhc_mixes(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    norm_eps: float = DSV41_NORM_EPS,
    hc_mult: int = DSV41_HC_MULT,
    sinkhorn_iters: int = DSV41_HC_SINKHORN_ITERS,
    hc_eps: float = DSV41_HC_EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass ``0-ULP`` DeepSeek-V4.1 mHC mixes ``(pre, post, comb)`` from ``x [..., hc, D]``.

    Matches the official DeepSeek-V4.1 ``Block.hc_mixes`` contract and produces bitwise identical
    FP32 outputs across arbitrary token counts ``T=1 == T=17 == T=4096``.
    """
    _, k, d = _validate_stream_tensor(x, hc_mult, name="x")
    hc_dim = k * d
    mix_dim = (2 + k) * k
    if tuple(hc_fn.shape) != (mix_dim, hc_dim):
        raise ValueError(f"hc_fn must have shape {(mix_dim, hc_dim)}, got {tuple(hc_fn.shape)}")
    if tuple(hc_scale.shape) != (3,):
        raise ValueError(f"hc_scale must have shape (3,), got {tuple(hc_scale.shape)}")
    if tuple(hc_base.shape) != (mix_dim,):
        raise ValueError(f"hc_base must have shape ({mix_dim},), got {tuple(hc_base.shape)}")
    if hc_fn.device != x.device or hc_scale.device != x.device or hc_base.device != x.device:
        raise ValueError("x, hc_fn, hc_scale, and hc_base must share one device")

    if x.is_cuda:
        if not torch.is_grad_enabled():
            x, hc_fn, hc_scale, hc_base = x.detach(), hc_fn.detach(), hc_scale.detach(), hc_base.detach()
        return _MhcMixesFusedFn.apply(
            x,
            hc_fn,
            hc_scale,
            hc_base,
            float(norm_eps),
            k,
            int(sinkhorn_iters),
            float(hc_eps),
        )

    flat = x.reshape(*x.shape[:-2], hc_dim).to(torch.float32)
    rstd = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + float(norm_eps))
    mixes = F.linear(flat, hc_fn.to(torch.float32)) * rstd
    return _split_sinkhorn_cpu_ref(mixes, hc_scale, hc_base, k, int(sinkhorn_iters), float(hc_eps))


class _MhcPreCollapseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        rows, k, d = _validate_stream_tensor(x, name="x")
        x_c = x.contiguous()
        pre_c = pre_mix.to(torch.float32).contiguous()
        out = torch.empty((*x.shape[:-2], d), dtype=x.dtype, device=x.device)
        if rows > 0:
            with torch.cuda.device(x.device):
                if k == 4:
                    num_d = triton.cdiv(d, _MHC_STREAM_1D_BLOCK_D)
                    _mhc_pre_collapse_fwd_1d_k4_kernel[(rows, num_d)](
                        x_c,
                        pre_c,
                        out,
                        rows,
                        d,
                        BLOCK_D=_MHC_STREAM_1D_BLOCK_D,
                        num_warps=4,
                        enable_fp_fusion=False,
                    )
                else:
                    grid = (
                        triton.cdiv(rows, _MHC_STREAM_FWD_BLOCK_M),
                        triton.cdiv(d, _MHC_STREAM_FWD_BLOCK_D),
                    )
                    _mhc_pre_collapse_fwd_kernel[grid](
                        x_c,
                        pre_c,
                        out,
                        rows,
                        d,
                        K=k,
                        BLOCK_M=_MHC_STREAM_FWD_BLOCK_M,
                        BLOCK_D=_MHC_STREAM_FWD_BLOCK_D,
                        num_warps=4,
                        enable_fp_fusion=False,
                    )
        ctx.x_shape = x.shape
        ctx.pre_shape = pre_mix.shape
        ctx.pre_dtype = pre_mix.dtype
        ctx.k = k
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(x_c, pre_c)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor):
        need_x, need_pre = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        if not (need_x or need_pre):
            return None, None
        x_c, pre_c = ctx.saved_tensors
        k = ctx.k
        d = int(x_c.shape[-1])
        rows = _leading_rows(x_c.shape, 2)
        device = x_c.device

        if rows == 0:
            return (
                torch.zeros(ctx.x_shape, dtype=x_c.dtype, device=device) if need_x else None,
                torch.zeros(ctx.pre_shape, dtype=ctx.pre_dtype, device=device) if need_pre else None,
            )

        g_c = grad_output.reshape(rows, d).contiguous()
        dx = torch.empty_like(x_c) if need_x else get_dummy_out_buf(device, x_c.dtype)
        dpre = (
            torch.empty((rows, k), dtype=ctx.pre_dtype, device=device)
            if need_pre
            else get_dummy_out_buf(device, ctx.pre_dtype)
        )
        with torch.cuda.device(device):
            if k == 4:
                num_d = triton.cdiv(d, _MHC_STREAM_1D_BLOCK_D)
                dpre_partial = (
                    torch.empty((rows, num_d, 4), dtype=torch.float32, device=device)
                    if need_pre
                    else get_dummy_out_buf(device, torch.float32)
                )
                _mhc_pre_collapse_bwd_1d_k4_kernel[(rows, num_d)](
                    g_c,
                    x_c,
                    pre_c,
                    dx,
                    dpre_partial,
                    rows,
                    d,
                    NEED_DX=need_x,
                    NEED_DPRE=need_pre,
                    BLOCK_D=_MHC_STREAM_1D_BLOCK_D,
                    num_warps=4,
                )
                if need_pre:
                    _mhc_fold_dpre_k4_kernel[(triton.cdiv(rows, 64),)](
                        dpre_partial,
                        dpre,
                        rows,
                        NUM_D=num_d,
                        BLOCK_M=64,
                        num_warps=4,
                    )
            else:
                _mhc_pre_collapse_bwd_1pass_kernel[(rows,)](
                    g_c,
                    x_c,
                    pre_c,
                    dx,
                    dpre,
                    rows,
                    d,
                    K=k,
                    NEED_DX=need_x,
                    NEED_DPRE=need_pre,
                    BLOCK_D=_MHC_STREAM_BWD_BLOCK_D,
                    num_warps=4,
                )
        return (
            dx.reshape(ctx.x_shape) if need_x else None,
            dpre.reshape(ctx.pre_shape) if need_pre else None,
        )


def mhc_pre_collapse(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """Collapse ``x [..., hc, D]`` using FP32 ``pre_mix [..., hc]`` -> ``[..., D]`` in ``x.dtype``."""
    _, k, _ = _validate_stream_tensor(x, name="x")
    expected_pre = (*x.shape[:-2], k)
    if tuple(pre_mix.shape) != expected_pre:
        raise ValueError(f"pre_mix must have shape {expected_pre}, got {tuple(pre_mix.shape)}")
    if pre_mix.device != x.device:
        raise ValueError("x and pre_mix must share one device")
    if x.is_cuda:
        if not torch.is_grad_enabled():
            x, pre_mix = x.detach(), pre_mix.detach()
        return _MhcPreCollapseFn.apply(x, pre_mix)
    y = (pre_mix.to(torch.float32).unsqueeze(-1) * x.to(torch.float32)).sum(dim=-2)
    return y.to(x.dtype)


def _launch_post_expand_bwd(
    ctx: Any,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    need_x, need_res, need_post, need_comb = (bool(ctx.needs_input_grad[i]) for i in range(4))
    if not (need_x or need_res or need_post or need_comb):
        return None, None, None, None
    x_c, res_c, post_c, comb_c = ctx.saved_tensors
    k = ctx.k
    d = int(res_c.shape[-1])
    rows = _leading_rows(res_c.shape, 2)
    device = res_c.device
    x_dtype, res_dtype, post_dtype, comb_dtype = ctx.dtypes

    if rows == 0:
        return (
            torch.zeros(ctx.x_shape, dtype=x_dtype, device=device) if need_x else None,
            torch.zeros(ctx.res_shape, dtype=res_dtype, device=device) if need_res else None,
            torch.zeros(ctx.post_shape, dtype=post_dtype, device=device) if need_post else None,
            torch.zeros(ctx.comb_shape, dtype=comb_dtype, device=device) if need_comb else None,
        )

    g_c = grad_output.reshape(rows, k, d).contiguous()
    dx = torch.empty(ctx.x_shape, dtype=x_dtype, device=device) if need_x else get_dummy_out_buf(device, x_dtype)
    dres = (
        torch.empty(ctx.res_shape, dtype=res_dtype, device=device)
        if need_res
        else get_dummy_out_buf(device, res_dtype)
    )
    dpost = (
        torch.empty(ctx.post_shape, dtype=post_dtype, device=device)
        if need_post
        else get_dummy_out_buf(device, post_dtype)
    )
    dcomb = (
        torch.empty(ctx.comb_shape, dtype=comb_dtype, device=device)
        if need_comb
        else get_dummy_out_buf(device, comb_dtype)
    )

    with torch.cuda.device(device):
        if k == 4:
            num_d = triton.cdiv(d, _MHC_POST_BWD_1D_BLOCK_D)
            dpost_partial = (
                torch.empty((rows, num_d, 4), dtype=torch.float32, device=device)
                if need_post
                else get_dummy_out_buf(device, torch.float32)
            )
            dcomb_partial = (
                torch.empty((rows, num_d, 16), dtype=torch.float32, device=device)
                if need_comb
                else get_dummy_out_buf(device, torch.float32)
            )
            _mhc_post_expand_bwd_1d_k4_kernel[(rows, num_d)](
                g_c,
                x_c,
                res_c,
                post_c,
                comb_c,
                dx,
                dres,
                dpost_partial,
                dcomb_partial,
                rows,
                d,
                NEED_DX=need_x,
                NEED_DRES=need_res,
                NEED_DPOST=need_post,
                NEED_DCOMB=need_comb,
                BLOCK_D=_MHC_POST_BWD_1D_BLOCK_D,
                num_warps=1,
            )
            if need_post or need_comb:
                _mhc_fold_dpost_dcomb_k4_kernel[(triton.cdiv(rows, 64),)](
                    dpost_partial,
                    dcomb_partial,
                    dpost,
                    dcomb,
                    rows,
                    NEED_DPOST=need_post,
                    NEED_DCOMB=need_comb,
                    NUM_D=num_d,
                    BLOCK_M=64,
                    num_warps=4,
                )
        else:
            _mhc_post_expand_bwd_1pass_kernel[(rows,)](
                g_c,
                x_c,
                res_c,
                post_c,
                comb_c,
                dx,
                dres,
                dpost,
                dcomb,
                rows,
                d,
                K=k,
                NEED_DX=need_x,
                NEED_DRES=need_res,
                NEED_DPOST=need_post,
                NEED_DCOMB=need_comb,
                BLOCK_D=_MHC_STREAM_BWD_BLOCK_D,
                num_warps=4,
            )
    return (
        dx if need_x else None,
        dres if need_res else None,
        dpost if need_post else None,
        dcomb if need_comb else None,
    )


class _MhcPostExpandFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        rows, k, d = _validate_stream_tensor(residual, name="residual")
        x_c = x.contiguous()
        res_c = residual.contiguous()
        post_c = post.to(torch.float32).contiguous()
        comb_c = comb.to(torch.float32).contiguous()
        out = torch.empty(res_c.shape, dtype=x.dtype, device=x.device)
        if rows > 0:
            with torch.cuda.device(x.device):
                if k == 4:
                    num_d = triton.cdiv(d, _MHC_STREAM_1D_BLOCK_D)
                    dummy_f32 = get_dummy_out_buf(x.device, torch.float32)
                    dummy_out = get_dummy_out_buf(x.device, x.dtype)
                    _mhc_post_expand_fwd_1d_k4_kernel[(rows, num_d)](
                        x_c,
                        res_c,
                        post_c,
                        comb_c,
                        out,
                        dummy_f32,
                        dummy_out,
                        rows,
                        d,
                        BLOCK_D=_MHC_STREAM_1D_BLOCK_D,
                        EMIT_NEXT_X=False,
                        num_warps=4,
                        enable_fp_fusion=False,
                    )
                else:
                    grid = (
                        triton.cdiv(rows, _MHC_STREAM_FWD_BLOCK_M),
                        triton.cdiv(d, _MHC_STREAM_FWD_BLOCK_D),
                    )
                    _mhc_post_expand_fwd_kernel[grid](
                        x_c,
                        res_c,
                        post_c,
                        comb_c,
                        out,
                        rows,
                        d,
                        K=k,
                        BLOCK_M=_MHC_STREAM_FWD_BLOCK_M,
                        BLOCK_D=_MHC_STREAM_FWD_BLOCK_D,
                        num_warps=4,
                        enable_fp_fusion=False,
                    )
        ctx.x_shape = x.shape
        ctx.res_shape = residual.shape
        ctx.post_shape = post.shape
        ctx.comb_shape = comb.shape
        ctx.dtypes = (x.dtype, residual.dtype, post.dtype, comb.dtype)
        ctx.k = k
        if any(ctx.needs_input_grad[:4]):
            ctx.save_for_backward(x_c, res_c, post_c, comb_c)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor):
        return _launch_post_expand_bwd(ctx, grad_output)


class _MhcPostExpandWithNextXFn(torch.autograd.Function):
    """``mhc_post_expand`` fused with next-sublayer ``mhc_pre_collapse`` (``0-ULP`` side output)."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        next_pre_detached: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows, k, d = _validate_stream_tensor(residual, name="residual")
        x_c = x.contiguous()
        res_c = residual.contiguous()
        post_c = post.to(torch.float32).contiguous()
        comb_c = comb.to(torch.float32).contiguous()
        next_pre_c = next_pre_detached.to(torch.float32).contiguous()
        out = torch.empty(res_c.shape, dtype=x.dtype, device=x.device)
        next_x = torch.empty((*residual.shape[:-2], d), dtype=x.dtype, device=x.device)
        if rows > 0:
            with torch.cuda.device(x.device):
                assert k == 4
                num_d = triton.cdiv(d, _MHC_STREAM_1D_BLOCK_D)
                _mhc_post_expand_fwd_1d_k4_kernel[(rows, num_d)](
                    x_c,
                    res_c,
                    post_c,
                    comb_c,
                    out,
                    next_pre_c,
                    next_x,
                    rows,
                    d,
                    BLOCK_D=_MHC_STREAM_1D_BLOCK_D,
                    EMIT_NEXT_X=True,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
        ctx.mark_non_differentiable(next_x)
        ctx.x_shape = x.shape
        ctx.res_shape = residual.shape
        ctx.post_shape = post.shape
        ctx.comb_shape = comb.shape
        ctx.dtypes = (x.dtype, residual.dtype, post.dtype, comb.dtype)
        ctx.k = k
        if any(ctx.needs_input_grad[:4]):
            ctx.save_for_backward(x_c, res_c, post_c, comb_c)
        return out, next_x

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor, _grad_next_x: torch.Tensor | None):
        dx, dres, dpost, dcomb = _launch_post_expand_bwd(ctx, grad_output)
        return dx, dres, dpost, dcomb, None


def mhc_post_expand_with_next_x(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    next_pre_mix: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``mhc_post_expand`` and emit a detached ``0-ULP`` pre-collapse for the next sublayer.

    Returns ``(h_out, next_x_detached)``. ``next_x_detached`` has ``requires_grad=False`` and
    must be passed as ``precomputed_x_collapsed`` to the next :func:`mhc_sublayer_prepare` so
    autograd flows cleanly through a single residual-stream consumer without creating a
    multi-consumer ``AddBackward0`` fanout on ``h_out``.
    """
    _, k, d = _validate_stream_tensor(residual, name="residual")
    leading = residual.shape[:-2]
    if tuple(x.shape) != (*leading, d):
        raise ValueError(f"x must have shape {(*leading, d)}, got {tuple(x.shape)}")
    if tuple(post.shape) != (*leading, k):
        raise ValueError(f"post must have shape {(*leading, k)}, got {tuple(post.shape)}")
    if tuple(comb.shape) != (*leading, k, k):
        raise ValueError(f"comb must have shape {(*leading, k, k)}, got {tuple(comb.shape)}")
    if tuple(next_pre_mix.shape) != (*leading, k):
        raise ValueError(f"next_pre_mix must have shape {(*leading, k)}, got {tuple(next_pre_mix.shape)}")
    if (
        x.device != residual.device
        or post.device != residual.device
        or comb.device != residual.device
        or next_pre_mix.device != residual.device
    ):
        raise ValueError("x, residual, post, comb, and next_pre_mix must share one device")

    if x.is_cuda and k == 4:
        next_pre_det = next_pre_mix.detach()
        if not torch.is_grad_enabled():
            x, residual, post, comb = x.detach(), residual.detach(), post.detach(), comb.detach()
        return _MhcPostExpandWithNextXFn.apply(x, residual, post, comb, next_pre_det)

    h_out = mhc_post_expand(x, residual, post, comb)
    with torch.no_grad():
        next_x = mhc_pre_collapse(h_out.detach(), next_pre_mix.detach())
    return h_out, next_x


_STORAGE_USE_COUNT = getattr(torch._C, "_storage_Use_Count", None)


def _can_mutate_dh_inplace(
    grad: torch.Tensor | None,
    expected_shape: torch.Size,
    expected_dtype: torch.dtype,
) -> bool:
    """Return True iff ``grad`` is an exclusively owned non-view contiguous buffer safe to reuse in-place."""
    if (
        grad is None
        or type(grad) is not torch.Tensor
        or torch._is_functional_tensor(grad)
        or grad.requires_grad
        or grad._base is not None
        or not grad.is_contiguous()
        or grad.dtype is not expected_dtype
        or tuple(grad.shape) != tuple(expected_shape)
    ):
        return False
    # Check Python refcount before creating any bound-method temporary referencing `grad`:
    # autograd tuple + @once_differentiable *args + backward local + call arg + helper local + getrefcount <= 6.
    if sys.getrefcount(grad) > 6:
        return False
    if not hasattr(grad, "_use_count") or int(grad._use_count()) != 1:
        return False
    if _STORAGE_USE_COUNT is None:
        return False
    if int(_STORAGE_USE_COUNT(grad.untyped_storage()._cdata)) != 2:
        return False
    return True


class _MhcSublayerPrepareFn(torch.autograd.Function):
    """Single-consumer autograd node fusing ``mhc_mixes`` + ``mhc_pre_collapse`` + ``h_res`` passthrough.

    Eliminates PyTorch's ``AddBackward0`` multi-consumer fanout on the ``[T, hc, D]``
    residual stream ``h`` by routing all three sublayer consumers (``mhc_pre_collapse``,
    ``mhc_mixes``, and the residual passthrough into ``mhc_post_expand``) through one
    backward node that accumulates ``d_h_res + dx_mix + dx_pre`` in a single pass over ``h``.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        pre_mix: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        precomputed_x_collapsed: torch.Tensor | None,
        norm_eps: float,
        hc_mult: int,
        sinkhorn_iters: int,
        hc_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        k = hc_mult
        iters = max(int(sinkhorn_iters), 1)
        leading = x.shape[:-2]
        d = int(x.shape[-1])
        hc_dim = k * d
        rows = _leading_rows(x.shape, 2)
        device = x.device

        x_c = x.contiguous()
        pre_c = pre_mix.to(torch.float32).contiguous()
        fn_c = hc_fn.contiguous()
        scale_c = hc_scale.to(torch.float32).contiguous()
        base_c = hc_base.to(torch.float32).contiguous()
        save_states = bool(any(ctx.needs_input_grad[:5]))

        h_res = x_c.view(x.shape)

        if x.is_cuda:
            x_2d = x_c.reshape(rows, hc_dim)
            rstd, raw_mixes, mixes = _launch_norm_linear_fwd(
                x_2d,
                fn_c,
                norm_eps=float(norm_eps),
                apply_rstd=True,
                store_raw=save_states,
            )
            assert rstd is not None

            next_pre = torch.empty((*leading, k), dtype=torch.float32, device=device)
            post = torch.empty((*leading, k), dtype=torch.float32, device=device)
            comb = torch.empty((*leading, k, k), dtype=torch.float32, device=device)

            if save_states:
                pre_sig = torch.empty((rows, k), dtype=torch.float32, device=device)
                post_sig = torch.empty((rows, k), dtype=torch.float32, device=device)
                comb_sm = torch.empty((rows, k, k), dtype=torch.float32, device=device)
            else:
                dummy = get_dummy_out_buf(device, torch.float32)
                pre_sig = post_sig = comb_sm = dummy

            if rows > 0:
                with torch.cuda.device(device):
                    _mhc_split_sinkhorn_fwd_kernel[(triton.cdiv(rows, _MHC_SINKHORN_BLOCK_ROWS),)](
                        mixes,
                        scale_c,
                        base_c,
                        next_pre,
                        post,
                        comb,
                        pre_sig,
                        post_sig,
                        comb_sm,
                        rows,
                        float(hc_eps),
                        POST_MULT=DSV41_MHC_POST_MULTIPLIER,
                        K=k,
                        N_ITERS=iters,
                        SAVE_STATES=save_states,
                        BLOCK_LEADING=_MHC_SINKHORN_BLOCK_ROWS,
                        num_warps=4,
                        enable_fp_fusion=False,
                    )

            if precomputed_x_collapsed is not None:
                x_collapsed = precomputed_x_collapsed.view_as(precomputed_x_collapsed)
            else:
                x_collapsed = torch.empty((*leading, d), dtype=x.dtype, device=device)
                if rows > 0:
                    with torch.cuda.device(device):
                        if k == 4:
                            num_d = triton.cdiv(d, _MHC_STREAM_1D_BLOCK_D)
                            _mhc_pre_collapse_fwd_1d_k4_kernel[(rows, num_d)](
                                x_c,
                                pre_c,
                                x_collapsed,
                                rows,
                                d,
                                BLOCK_D=_MHC_STREAM_1D_BLOCK_D,
                                num_warps=4,
                                enable_fp_fusion=False,
                            )
                        else:
                            grid = (
                                triton.cdiv(rows, _MHC_STREAM_FWD_BLOCK_M),
                                triton.cdiv(d, _MHC_STREAM_FWD_BLOCK_D),
                            )
                            _mhc_pre_collapse_fwd_kernel[grid](
                                x_c,
                                pre_c,
                                x_collapsed,
                                rows,
                                d,
                                K=k,
                                BLOCK_M=_MHC_STREAM_FWD_BLOCK_M,
                                BLOCK_D=_MHC_STREAM_FWD_BLOCK_D,
                                num_warps=4,
                                enable_fp_fusion=False,
                            )

            ctx.is_cuda = True
            ctx.x_shape = x.shape
            ctx.pre_shape = pre_mix.shape
            ctx.hc_mult = k
            ctx.iters = iters
            ctx.norm_eps = float(norm_eps)
            ctx.hc_eps = float(hc_eps)
            ctx.dtypes = (x.dtype, pre_mix.dtype, hc_fn.dtype, hc_scale.dtype, hc_base.dtype)
            if save_states:
                assert raw_mixes is not None
                ctx.save_for_backward(x_c, pre_c, fn_c, scale_c, rstd, raw_mixes, pre_sig, post_sig, comb_sm)
            return x_collapsed, h_res, next_pre, post, comb

        # CPU path: shares exact single-consumer autograd topology with CUDA.
        flat = x_c.reshape(*leading, hc_dim).to(torch.float32)
        rstd_cpu = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + float(norm_eps))
        mixes_cpu = F.linear(flat, fn_c.to(torch.float32)) * rstd_cpu
        next_pre, post, comb = _split_sinkhorn_cpu_ref(mixes_cpu, scale_c, base_c, k, iters, float(hc_eps))
        if precomputed_x_collapsed is not None:
            x_collapsed = precomputed_x_collapsed.view_as(precomputed_x_collapsed)
        else:
            x_collapsed = (pre_c.unsqueeze(-1) * x_c.to(torch.float32)).sum(dim=-2).to(x.dtype)

        ctx.is_cuda = False
        ctx.x_shape = x.shape
        ctx.pre_shape = pre_mix.shape
        ctx.hc_mult = k
        ctx.iters = iters
        ctx.norm_eps = float(norm_eps)
        ctx.hc_eps = float(hc_eps)
        ctx.dtypes = (x.dtype, pre_mix.dtype, hc_fn.dtype, hc_scale.dtype, hc_base.dtype)
        if save_states:
            ctx.save_for_backward(x_c, pre_c, fn_c, scale_c, base_c)
        return x_collapsed, h_res, next_pre, post, comb

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any,
        d_x_collapsed: torch.Tensor | None,
        d_h_res: torch.Tensor | None,
        d_next_pre: torch.Tensor | None,
        d_post: torch.Tensor | None,
        d_comb: torch.Tensor | None,
    ):
        need_x, need_pre, need_fn, need_s, need_b = (bool(ctx.needs_input_grad[i]) for i in range(5))
        if not (need_x or need_pre or need_fn or need_s or need_b):
            return (None,) * 10

        k = ctx.hc_mult
        iters = ctx.iters
        x_dtype, pre_dtype, fn_dtype, scale_dtype, base_dtype = ctx.dtypes
        mix_dim = (2 + k) * k

        if not ctx.is_cuda:
            x_c, pre_c, fn_c, scale_c, base_c = ctx.saved_tensors
            rows = _leading_rows(x_c.shape, 2)
            d = int(x_c.shape[-1])
            hc_dim = k * d
            if rows == 0:
                return (
                    torch.zeros(ctx.x_shape, dtype=x_dtype) if need_x else None,
                    torch.zeros(ctx.pre_shape, dtype=pre_dtype) if need_pre else None,
                    torch.zeros((mix_dim, hc_dim), dtype=fn_dtype) if need_fn else None,
                    torch.zeros((3,), dtype=scale_dtype) if need_s else None,
                    torch.zeros((mix_dim,), dtype=base_dtype) if need_b else None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            with torch.enable_grad():
                x_ref = x_c.detach().to(torch.float32).requires_grad_(need_x)
                pre_ref = pre_c.detach().to(torch.float32).requires_grad_(need_pre)
                fn_ref = fn_c.detach().to(torch.float32).requires_grad_(need_fn)
                s_ref = scale_c.detach().to(torch.float32).requires_grad_(need_s)
                b_ref = base_c.detach().to(torch.float32).requires_grad_(need_b)

                outs: list[torch.Tensor] = []
                grads: list[torch.Tensor] = []
                if d_x_collapsed is not None:
                    x_col_ref = (pre_ref.unsqueeze(-1) * x_ref).sum(dim=-2)
                    if x_col_ref.requires_grad:
                        outs.append(x_col_ref)
                        grads.append(d_x_collapsed.reshape(x_col_ref.shape).to(torch.float32))
                if d_next_pre is not None or d_post is not None or d_comb is not None:
                    flat = x_ref.reshape(*x_ref.shape[:-2], hc_dim)
                    rstd_r = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + ctx.norm_eps)
                    mixes_r = F.linear(flat, fn_ref) * rstd_r
                    np_r, po_r, cb_r = _split_sinkhorn_cpu_ref(mixes_r, s_ref, b_ref, k, iters, ctx.hc_eps)
                    if d_next_pre is not None and np_r.requires_grad:
                        outs.append(np_r)
                        grads.append(d_next_pre.reshape(np_r.shape).to(torch.float32))
                    if d_post is not None and po_r.requires_grad:
                        outs.append(po_r)
                        grads.append(d_post.reshape(po_r.shape).to(torch.float32))
                    if d_comb is not None and cb_r.requires_grad:
                        outs.append(cb_r)
                        grads.append(d_comb.reshape(cb_r.shape).to(torch.float32))

                active_inputs: list[tuple[int, torch.Tensor]] = []
                for idx, (flag, tensor) in enumerate(
                    ((need_x, x_ref), (need_pre, pre_ref), (need_fn, fn_ref), (need_s, s_ref), (need_b, b_ref))
                ):
                    if flag:
                        active_inputs.append((idx, tensor))

                computed: dict[int, torch.Tensor | None] = {}
                if outs and active_inputs:
                    got = torch.autograd.grad(
                        outs,
                        [t for _, t in active_inputs],
                        grad_outputs=grads,
                        allow_unused=True,
                    )
                    for (idx, _), g_val in zip(active_inputs, got):
                        computed[idx] = g_val

            dx_f32 = computed.get(0)
            if need_x and d_h_res is not None:
                dh_f32 = d_h_res.reshape(ctx.x_shape).to(torch.float32)
                dx_f32 = dh_f32 if dx_f32 is None else (dx_f32 + dh_f32)
            dx_out = dx_f32.to(x_dtype) if (need_x and dx_f32 is not None) else None
            dpre_out = (
                computed[1].reshape(ctx.pre_shape).to(pre_dtype)
                if (need_pre and computed.get(1) is not None)
                else None
            )
            dfn_out = computed[2].to(fn_dtype) if (need_fn and computed.get(2) is not None) else None
            ds_out = computed[3].to(scale_dtype) if (need_s and computed.get(3) is not None) else None
            db_out = computed[4].to(base_dtype) if (need_b and computed.get(4) is not None) else None
            return dx_out, dpre_out, dfn_out, ds_out, db_out, None, None, None, None, None

        x_c, pre_c, fn_c, scale_c, rstd, raw_mixes, pre_sig, post_sig, comb_sm = ctx.saved_tensors
        rows = _leading_rows(x_c.shape, 2)
        d = int(x_c.shape[-1])
        hc_dim = k * d
        device = x_c.device

        if rows == 0:
            return (
                torch.zeros(ctx.x_shape, dtype=x_dtype, device=device) if need_x else None,
                torch.zeros(ctx.pre_shape, dtype=pre_dtype, device=device) if need_pre else None,
                torch.zeros((mix_dim, hc_dim), dtype=fn_dtype, device=device) if need_fn else None,
                torch.zeros((3,), dtype=scale_dtype, device=device) if need_s else None,
                torch.zeros((mix_dim,), dtype=base_dtype, device=device) if need_b else None,
                None,
                None,
                None,
                None,
                None,
            )

        has_mix_grad = (d_next_pre is not None) or (d_post is not None) or (d_comb is not None)
        has_pre_grad = d_x_collapsed is not None
        has_dh_res = d_h_res is not None
        x_2d = x_c.reshape(rows, hc_dim)

        sm100_fused_k4 = (
            k == 4
            and x_c.dtype is torch.bfloat16
            and x_dtype is torch.bfloat16
            and is_sm100(device)
        )

        g_scaled: torch.Tensor | None = None
        g_hi_pack: torch.Tensor | None = None
        g_lo: torch.Tensor | None = None
        c_coef: torch.Tensor | None = None
        d_scale: torch.Tensor | None = None
        d_base: torch.Tensor | None = None
        if has_mix_grad and (need_x or need_fn or need_s or need_b):
            d_pre_c = (
                torch.zeros_like(pre_sig)
                if d_next_pre is None
                else d_next_pre.reshape(rows, k).to(torch.float32).contiguous()
            )
            d_post_c = (
                torch.zeros_like(post_sig)
                if d_post is None
                else d_post.reshape(rows, k).to(torch.float32).contiguous()
            )
            d_comb_c = (
                torch.zeros_like(comb_sm)
                if d_comb is None
                else d_comb.reshape(rows, k, k).to(torch.float32).contiguous()
            )
            g_scaled, g_hi_pack, g_lo, c_coef, d_scale, d_base = _launch_fused_sinkhorn_bwd(
                comb_sm,
                pre_sig,
                post_sig,
                scale_c,
                rstd,
                raw_mixes,
                d_pre_c,
                d_post_c,
                d_comb_c,
                rows=rows,
                hc_dim=hc_dim,
                k=k,
                iters=iters,
                hc_eps=ctx.hc_eps,
                scale_dtype=scale_dtype,
                base_dtype=base_dtype,
                need_s=need_s,
                need_b=need_b,
                need_gscaled=bool((need_x or need_fn) and not sm100_fused_k4),
                need_ghi_pack=bool((need_x or need_fn) and sm100_fused_k4),
                need_glo=bool(need_fn and sm100_fused_k4 and fn_dtype is not torch.bfloat16),
                need_ccoef=need_x,
                pack_n=32,
            )

        dx: torch.Tensor | None = None
        d_pre: torch.Tensor | None = None
        d_fn: torch.Tensor | None = None

        if sm100_fused_k4:
            need_mix_dx = bool(need_x and has_mix_grad)
            need_pre_dx = bool(need_x and has_pre_grad)
            need_dpre_here = bool(need_pre and has_pre_grad)
            need_dx_here = bool(need_x and (has_dh_res or has_mix_grad or has_pre_grad))

            with torch.cuda.device(device):
                if need_dx_here or need_dpre_here:
                    k_chunk = 1024
                    num_d_chunks = triton.cdiv(d, k_chunk)
                    dummy_f32 = get_dummy_out_buf(device, torch.float32)
                    dummy_bf16 = get_dummy_out_buf(device, torch.bfloat16)

                    if need_dx_here:
                        can_inplace_dh = has_dh_res and _can_mutate_dh_inplace(
                            d_h_res, ctx.x_shape, x_dtype
                        )
                        if can_inplace_dh:
                            assert d_h_res is not None
                            dx = d_h_res
                            dh_arg = d_h_res
                        else:
                            dx = torch.empty(ctx.x_shape, dtype=x_dtype, device=device)
                            dh_arg = (
                                d_h_res.reshape(rows, hc_dim).contiguous()
                                if (has_dh_res and d_h_res is not None)
                                else dummy_bf16
                            )
                        dx_arg = dx
                    else:
                        dx_arg = dummy_bf16
                        dh_arg = dummy_bf16

                    if need_mix_dx:
                        assert g_hi_pack is not None and c_coef is not None
                        w_hi = fn_c if fn_c.dtype is torch.bfloat16 else fn_c.to(torch.bfloat16)
                        wp_row = F.pad(w_hi, (0, 0, 0, 32 - mix_dim)) if mix_dim < 32 else w_hi
                        dm_pack_arg = g_hi_pack
                        coef_arg = c_coef
                    else:
                        wp_row = dummy_bf16
                        dm_pack_arg = dummy_bf16
                        coef_arg = dummy_f32

                    g_pre_arg = (
                        d_x_collapsed.reshape(rows, d).contiguous()
                        if (has_pre_grad and d_x_collapsed is not None)
                        else dummy_bf16
                    )
                    dpre_partial = (
                        torch.empty((rows, num_d_chunks, 4), dtype=torch.float32, device=device)
                        if need_dpre_here
                        else dummy_f32
                    )

                    _mhc_bwd_dx_pre_accum_kernel[(triton.cdiv(rows, 64), 4 * num_d_chunks)](
                        x_2d,
                        wp_row,
                        dm_pack_arg,
                        coef_arg,
                        g_pre_arg,
                        pre_c,
                        dh_arg,
                        dx_arg,
                        dpre_partial,
                        rows,
                        d,
                        num_d_chunks,
                        PACK_N=32,
                        K_CHUNK=k_chunk,
                        BLOCK_M=64,
                        BLOCK_K=128,
                        NEED_MIX=need_mix_dx,
                        NEED_PRE_DX=need_pre_dx,
                        NEED_DPRE=need_dpre_here,
                        HAS_DH_RES=bool(need_dx_here and has_dh_res),
                        NEED_DX=need_dx_here,
                        num_warps=8 if need_dpre_here else 4,
                    )

                    if need_dpre_here:
                        d_pre = torch.empty(ctx.pre_shape, dtype=pre_dtype, device=device)
                        _mhc_fold_dpre_k4_kernel[(triton.cdiv(rows, 64),)](
                            dpre_partial,
                            d_pre,
                            rows,
                            NUM_D=num_d_chunks,
                            BLOCK_M=64,
                            num_warps=4,
                        )

                if need_fn and has_mix_grad:
                    assert g_hi_pack is not None
                    g_hi = g_hi_pack[:, :mix_dim]
                    if fn_dtype is torch.bfloat16:
                        d_fn = torch.mm(g_hi.T, x_2d).to(fn_dtype)
                    else:
                        assert g_lo is not None
                        d_fn = (
                            torch.mm(g_hi.T, x_2d, out_dtype=torch.float32)
                            + torch.mm(g_lo.T, x_2d, out_dtype=torch.float32)
                        ).to(fn_dtype)

            return dx, d_pre, d_fn, d_scale, d_base, None, None, None, None, None

        # General CUDA fallback (non-SM100, k != 4, or non-BF16 x).
        dx_acc: torch.Tensor | None = None
        if need_x and has_dh_res and d_h_res is not None:
            dx_acc = d_h_res.reshape(ctx.x_shape).to(x_dtype).clone()

        if has_mix_grad and (need_x or need_fn):
            assert g_scaled is not None
            dx_mix_2d, d_fn = _launch_norm_linear_bwd(
                g_scaled,
                c_coef,
                x_2d,
                fn_c,
                need_dx=need_x,
                need_dfn=need_fn,
                x_dtype=x_dtype,
                fn_dtype=fn_dtype,
            )
            if dx_mix_2d is not None:
                dx_mix = dx_mix_2d.reshape(ctx.x_shape)
                dx_acc = dx_mix if dx_acc is None else (dx_acc + dx_mix)

        if has_pre_grad and d_x_collapsed is not None and (need_x or need_pre):
            g_c = d_x_collapsed.reshape(rows, d).contiguous()
            dx_pre_buf = torch.empty_like(x_c) if need_x else get_dummy_out_buf(device, x_c.dtype)
            dpre_buf = (
                torch.empty(ctx.pre_shape, dtype=pre_dtype, device=device)
                if need_pre
                else get_dummy_out_buf(device, pre_dtype)
            )
            with torch.cuda.device(device):
                if k == 4:
                    num_d = triton.cdiv(d, _MHC_STREAM_1D_BLOCK_D)
                    dpre_partial = (
                        torch.empty((rows, num_d, 4), dtype=torch.float32, device=device)
                        if need_pre
                        else get_dummy_out_buf(device, torch.float32)
                    )
                    _mhc_pre_collapse_bwd_1d_k4_kernel[(rows, num_d)](
                        g_c,
                        x_c,
                        pre_c,
                        dx_pre_buf,
                        dpre_partial,
                        rows,
                        d,
                        NEED_DX=need_x,
                        NEED_DPRE=need_pre,
                        BLOCK_D=_MHC_STREAM_1D_BLOCK_D,
                        num_warps=4,
                    )
                    if need_pre:
                        _mhc_fold_dpre_k4_kernel[(triton.cdiv(rows, 64),)](
                            dpre_partial,
                            dpre_buf,
                            rows,
                            NUM_D=num_d,
                            BLOCK_M=64,
                            num_warps=4,
                        )
                else:
                    _mhc_pre_collapse_bwd_1pass_kernel[(rows,)](
                        g_c,
                        x_c,
                        pre_c,
                        dx_pre_buf,
                        dpre_buf,
                        rows,
                        d,
                        K=k,
                        NEED_DX=need_x,
                        NEED_DPRE=need_pre,
                        BLOCK_D=_MHC_STREAM_BWD_BLOCK_D,
                        num_warps=4,
                    )
            if need_x:
                dx_pre = dx_pre_buf.reshape(ctx.x_shape).to(x_dtype)
                dx_acc = dx_pre if dx_acc is None else (dx_acc + dx_pre)
            if need_pre:
                d_pre = dpre_buf

        return dx_acc, d_pre, d_fn, d_scale, d_base, None, None, None, None, None


def mhc_sublayer_prepare(
    x: torch.Tensor,
    pre_mix: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    norm_eps: float = DSV41_NORM_EPS,
    hc_mult: int = DSV41_HC_MULT,
    sinkhorn_iters: int = DSV41_HC_SINKHORN_ITERS,
    hc_eps: float = DSV41_HC_EPS,
    precomputed_x_collapsed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-consumer sublayer prelude returning ``(x_collapsed, h_res, next_pre, post, comb)``.

    Bitwise identical (``0-ULP``) in forward to calling :func:`mhc_mixes` and
    :func:`mhc_pre_collapse` separately, while eliminating PyTorch's multi-consumer
    ``AddBackward0`` fanout on ``x`` and fusing ``d_h_res + dx_mix + dx_pre`` + ``dpre``
    into a single read over ``x`` during backward. When ``precomputed_x_collapsed`` is
    supplied (from :func:`mhc_post_expand_with_next_x`), skips the forward pre-collapse
    read completely while preserving exact autograd gradients.
    """
    _, k, d = _validate_stream_tensor(x, hc_mult, name="x")
    leading = x.shape[:-2]
    expected_pre = (*leading, k)
    hc_dim = k * d
    mix_dim = (2 + k) * k
    if tuple(pre_mix.shape) != expected_pre:
        raise ValueError(f"pre_mix must have shape {expected_pre}, got {tuple(pre_mix.shape)}")
    if tuple(hc_fn.shape) != (mix_dim, hc_dim):
        raise ValueError(f"hc_fn must have shape {(mix_dim, hc_dim)}, got {tuple(hc_fn.shape)}")
    if tuple(hc_scale.shape) != (3,):
        raise ValueError(f"hc_scale must have shape (3,), got {tuple(hc_scale.shape)}")
    if tuple(hc_base.shape) != (mix_dim,):
        raise ValueError(f"hc_base must have shape ({mix_dim},), got {tuple(hc_base.shape)}")
    if (
        pre_mix.device != x.device
        or hc_fn.device != x.device
        or hc_scale.device != x.device
        or hc_base.device != x.device
    ):
        raise ValueError("x, pre_mix, hc_fn, hc_scale, and hc_base must share one device")
    precomp_arg: torch.Tensor | None = None
    if precomputed_x_collapsed is not None:
        if tuple(precomputed_x_collapsed.shape) != (*leading, d):
            raise ValueError(
                f"precomputed_x_collapsed must have shape {(*leading, d)}, "
                f"got {tuple(precomputed_x_collapsed.shape)}"
            )
        if precomputed_x_collapsed.dtype != x.dtype or precomputed_x_collapsed.device != x.device:
            raise ValueError("precomputed_x_collapsed must match x dtype and device")
        precomp_arg = precomputed_x_collapsed.detach()

    if not torch.is_grad_enabled():
        x, pre_mix, hc_fn, hc_scale, hc_base = (
            x.detach(),
            pre_mix.detach(),
            hc_fn.detach(),
            hc_scale.detach(),
            hc_base.detach(),
        )
    return _MhcSublayerPrepareFn.apply(
        x,
        pre_mix,
        hc_fn,
        hc_scale,
        hc_base,
        precomp_arg,
        float(norm_eps),
        k,
        int(sinkhorn_iters),
        float(hc_eps),
    )


def mhc_post_expand(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    """Expand ``x [..., D]`` and mix ``residual [..., hc, D]`` through ``comb [..., hc, hc]``.

    Uses exact DeepSeek-V4.1 index orientation (``Block.hc_post``):
    ``y[..., h, d] = post[..., h] * x[..., d] + sum_k comb[..., k, h] * residual[..., k, d]``.
    """
    _, k, d = _validate_stream_tensor(residual, name="residual")
    leading = residual.shape[:-2]
    if tuple(x.shape) != (*leading, d):
        raise ValueError(f"x must have shape {(*leading, d)}, got {tuple(x.shape)}")
    if tuple(post.shape) != (*leading, k):
        raise ValueError(f"post must have shape {(*leading, k)}, got {tuple(post.shape)}")
    if tuple(comb.shape) != (*leading, k, k):
        raise ValueError(f"comb must have shape {(*leading, k, k)}, got {tuple(comb.shape)}")
    if x.device != residual.device or post.device != residual.device or comb.device != residual.device:
        raise ValueError("x, residual, post, and comb must share one device")
    if x.is_cuda:
        if not torch.is_grad_enabled():
            x, residual, post, comb = x.detach(), residual.detach(), post.detach(), comb.detach()
        return _MhcPostExpandFn.apply(x, residual, post, comb)

    # Exact FP32 reference matching DeepSeek-V4.1 Block.hc_post.
    y = post.to(torch.float32).unsqueeze(-1) * x.to(torch.float32).unsqueeze(-2) + torch.sum(
        comb.to(torch.float32).unsqueeze(-1) * residual.to(torch.float32).unsqueeze(-2),
        dim=-3,
    )
    return y.to(x.dtype)


__all__ = [
    "DSV41_HC_DIM",
    "DSV41_HC_EPS",
    "DSV41_HC_MULT",
    "DSV41_HC_SINKHORN_ITERS",
    "DSV41_HIDDEN_SIZE",
    "DSV41_MHC_CHUNK_K",
    "DSV41_MHC_MIX_DIM",
    "DSV41_MHC_POST_MULTIPLIER",
    "DSV41_NORM_EPS",
    "expand_to_streams",
    "make_identity_pre_mix",
    "mhc_mix_linear",
    "mhc_mixes",
    "mhc_post_expand",
    "mhc_post_expand_with_next_x",
    "mhc_pre_collapse",
    "mhc_split_sinkhorn",
    "mhc_sublayer_prepare",
    "mhc_unweighted_rms_norm",
]
