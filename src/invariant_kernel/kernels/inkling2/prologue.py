# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fused 0-ULP Q/K/V/R attention prologue and analytical backward for Inkling-2.

Implements the exact Inkling-2 attention input preparation shared across
prefill (``P``), decode (``D``), and training forward/backward (``F``/``B``):

1. Position log-scaling :func:`compute_log_scaling_tau` (full layers only):
   ``tau(pos) = 1.0 + alpha * log(max((pos + 1) / n_floor, 1.0))`` with
   ``n_floor = 8192``, ``alpha = 0.1`` (config.json override; never ``128000``).
2. Query scaled L2 clip + optional double-BF16-round ``tau`` scaling
   (:func:`inkling2_q_l2_clip`, ``threshold = 22.627416997969522 = 16*sqrt(2)``).
3. Key unscaled L2 clip (:func:`inkling2_k_l2_clip`, no gamma, no RMSNorm).
4. Value weightless RMSNorm (:func:`inkling2_v_rms_norm`, ``use_value_norm_no_gamma=True``).
5. Relative state scaled L2 clip (``threshold = 8.0``) + optional double-BF16-round
   ``tau`` scaling + single-K-step ``K = d_rel = 16`` direct (unsheared) projection
   ``rel_logits = r_eff @ rel_proj`` (:func:`inkling2_r_rel_logits`, shape
   ``[..., HQ, 1024]`` BF16 — zero chunk-boundary shearing dependence).
6. Unified :func:`inkling2_attention_prologue` entry point.

All SM100 Triton kernels use ``int64`` row/token indexing (safe through 320K+),
fixed ``num_warps`` reduction trees (invariant across batch sizes and ``TP``),
``enable_fp_fusion=False`` on scalar FP32 ops, non-FTZ ``rsqrt.approx.f32`` and
``div.rn.f32``, zero host synchronization, and zero non-I/O env knobs.
"""

from __future__ import annotations

from typing import Any

import torch

from .spec import (
    CLIP_EPS,
    C_QK,
    C_REL,
    D_REL,
    LOG_SCALING_ALPHA,
    LOG_SCALING_N_FLOOR,
    REL_EXTENT,
    RMS_NORM_EPS,
)

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice as _tl_libdevice

    from ..common.triton_ptx_math import tl_rsqrt_approx

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _tl_libdevice = None  # type: ignore[assignment]
    tl_rsqrt_approx = None  # type: ignore[assignment]
    _HAS_TRITON = False


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _flatten_leading(x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Flatten ``[B, T, H, D]`` or ``[T, H, D]`` to 3D ``[N_tok, H, D]`` without copying when possible."""
    if x.ndim == 3:
        return x, (x.shape[0],)
    if x.ndim == 4:
        b, t, h, d = x.shape
        lead = (b, t)
        if x.stride(0) == t * x.stride(1):
            return x.as_strided((b * t, h, d), (x.stride(1), x.stride(2), x.stride(3))), lead
        return x.reshape(b * t, h, d), lead
    raise ValueError(f"Expected 3D [T, H, D] or 4D [B, T, H, D] tensor, got shape {tuple(x.shape)}")


def _flatten_tau(tau: torch.Tensor | None, num_tokens: int, device: torch.device) -> torch.Tensor | None:
    if tau is None:
        return None
    if tau.device != device:
        raise ValueError(f"tau device {tau.device} does not match input device {device}")
    t_flat = tau.reshape(-1)
    if t_flat.numel() != num_tokens:
        raise ValueError(f"tau numel {t_flat.numel()} does not match num_tokens {num_tokens}")
    if t_flat.dtype != torch.float32 or not t_flat.is_contiguous():
        t_flat = t_flat.to(dtype=torch.float32).contiguous()
    return t_flat


# ============================================================================
# Triton SM100 0-ULP Kernels
# ============================================================================

if _HAS_TRITON:

    @triton.jit(do_not_specialize=["n"])
    def _inkling2_log_scaling_tau_kernel(
        Pos_ptr,
        Out_ptr,
        n,
        INV_FLOOR: tl.constexpr,
        ALPHA: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        n_i64 = n + tl.zeros((), dtype=tl.int64)
        mask = idx < n_i64
        pos = tl.load(Pos_ptr + idx, mask=mask, other=0)
        ratio = tl.maximum((pos + 1).to(tl.float32) * INV_FLOOR, 1.0)
        tau = 1.0 + ALPHA * _tl_libdevice.log(ratio)
        tl.store(Out_ptr + idx, tau, mask=mask)

    @triton.jit(do_not_specialize=["num_tokens"])
    def _inkling2_l2_clip_fwd_kernel(
        X_ptr,
        Scale_ptr,
        Tau_ptr,
        Out_ptr,
        num_tokens,
        stride_x_t,
        stride_x_h,
        stride_s_h,
        stride_o_t,
        stride_o_h,
        threshold,
        eps,
        H: tl.constexpr,
        D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        HAS_TAU: tl.constexpr,
    ) -> None:
        """Tiled 1-warp-per-CTA L2 clip (Q, K, or R) preserving bit-exact 0-ULP per-row reduction.

        Grid: ``(cdiv(num_tokens, ROWS_PER_CTA), H)`` (dynamic ``num_tokens`` on ``gridDim.x``
        for 320K+ safety). Loads ``Scale[h, :]`` once per CTA and loops ``ROWS_PER_CTA`` tokens
        using the identical 1-warp 1D ``tl.sum(x * x, axis=0)`` tree per row (``0-ULP`` across
        all batch sizes ``T = 1..327680+``).
        """
        t0 = tl.program_id(0).to(tl.int64) * ROWS_PER_CTA
        h = tl.program_id(1).to(tl.int64)
        n_tok_i64 = num_tokens + tl.zeros((), dtype=tl.int64)
        if t0 >= n_tok_i64:
            return

        s_xt = stride_x_t + tl.zeros((), dtype=tl.int64)
        s_xh = stride_x_h + tl.zeros((), dtype=tl.int64)
        s_ot = stride_o_t + tl.zeros((), dtype=tl.int64)
        s_oh = stride_o_h + tl.zeros((), dtype=tl.int64)
        cols = tl.arange(0, D).to(tl.int64)

        x_h_off = h * s_xh
        o_h_off = h * s_oh
        if HAS_SCALE:
            s_sh = stride_s_h + tl.zeros((), dtype=tl.int64)
            scale = tl.load(Scale_ptr + h * s_sh + cols).to(tl.float32)

        for r_i in tl.range(ROWS_PER_CTA):
            t = t0 + r_i
            if t < n_tok_i64:
                x = tl.load(X_ptr + t * s_xt + x_h_off + cols).to(tl.float32)
                if HAS_SCALE:
                    x = x * scale

                sum_sq = tl.sum(x * x, axis=0)
                norm = tl.where(sum_sq > 0.0, sum_sq * tl_rsqrt_approx(sum_sq), 0.0)
                factor = tl.minimum(tl.div_rn(threshold, norm + eps), 1.0)
                y_bf16 = (x * factor).to(tl.bfloat16)
                if HAS_TAU:
                    tau = tl.load(Tau_ptr + t).to(tl.float32)
                    y_bf16 = (y_bf16.to(tl.float32) * tau).to(tl.bfloat16)

                tl.store(Out_ptr + t * s_ot + o_h_off + cols, y_bf16)

    @triton.jit(do_not_specialize=["num_tokens", "tokens_per_chunk"])
    def _inkling2_l2_clip_bwd_kernel(
        DY_ptr,
        X_ptr,
        Scale_ptr,
        Tau_ptr,
        DX_ptr,
        DScalePart_ptr,
        num_tokens,
        tokens_per_chunk,
        stride_dy_t,
        stride_dy_h,
        stride_x_t,
        stride_x_h,
        stride_s_h,
        stride_dx_t,
        stride_dx_h,
        stride_dsp_c,
        stride_dsp_h,
        threshold,
        eps,
        H: tl.constexpr,
        D: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        HAS_TAU: tl.constexpr,
    ) -> None:
        """Deterministic atomic-free backward for scaled/unscaled L2 clip (+ optional tau).

        Grid: ``(num_chunks, H)``. Each CTA loops over ``[t_start, t_end)`` tokens for
        one head ``h``, writes ``DX``, and accumulates ``d_scale`` in FP32 registers
        before a single coalesced store into ``DScalePart[chunk, h, :]``.
        """
        chunk_id = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        t_start = chunk_id * tokens_per_chunk
        t_end = tl.minimum(t_start + tokens_per_chunk, num_tokens)

        s_dyt = stride_dy_t + tl.zeros((), dtype=tl.int64)
        s_dyh = stride_dy_h + tl.zeros((), dtype=tl.int64)
        s_xt = stride_x_t + tl.zeros((), dtype=tl.int64)
        s_xh = stride_x_h + tl.zeros((), dtype=tl.int64)
        s_dxt = stride_dx_t + tl.zeros((), dtype=tl.int64)
        s_dxh = stride_dx_h + tl.zeros((), dtype=tl.int64)
        cols = tl.arange(0, D).to(tl.int64)

        if HAS_SCALE:
            s_sh = stride_s_h + tl.zeros((), dtype=tl.int64)
            scale = tl.load(Scale_ptr + h * s_sh + cols).to(tl.float32)
            ds_acc = tl.zeros([D], dtype=tl.float32)

        for t in range(t_start, t_end):
            t64 = t.to(tl.int64)
            x_raw = tl.load(X_ptr + t64 * s_xt + h * s_xh + cols).to(tl.float32)
            dy = tl.load(DY_ptr + t64 * s_dyt + h * s_dyh + cols).to(tl.float32)
            if HAS_TAU:
                tau = tl.load(Tau_ptr + t64).to(tl.float32)
                g = dy * tau
            else:
                g = dy

            if HAS_SCALE:
                x = x_raw * scale
            else:
                x = x_raw

            sum_sq = tl.sum(x * x, axis=0)
            norm = tl.where(sum_sq > 0.0, sum_sq * tl_rsqrt_approx(sum_sq), 0.0)
            c = tl.div_rn(threshold, norm + eps)
            clipped = (c < 1.0) & (norm > 0.0)
            dot_gx = tl.sum(g * x, axis=0)
            denom = tl.where(clipped, norm * (norm + eps), 1.0)
            coeff = tl.where(clipped, tl.div_rn(c * dot_gx, denom), 0.0)
            dx_scaled = tl.where(clipped, c * g - coeff * x, g)

            if HAS_SCALE:
                dx_out = dx_scaled * scale
                ds_acc += dx_scaled * x_raw
            else:
                dx_out = dx_scaled

            tl.store(DX_ptr + t64 * s_dxt + h * s_dxh + cols, dx_out.to(DX_ptr.dtype.element_ty))

        if HAS_SCALE:
            s_dsp_c = stride_dsp_c + tl.zeros((), dtype=tl.int64)
            s_dsp_h = stride_dsp_h + tl.zeros((), dtype=tl.int64)
            tl.store(DScalePart_ptr + chunk_id.to(tl.int64) * s_dsp_c + h * s_dsp_h + cols, ds_acc)

    @triton.jit(do_not_specialize=["num_tokens"])
    def _inkling2_v_rms_norm_fwd_kernel(
        V_ptr,
        Out_ptr,
        num_tokens,
        stride_v_t,
        stride_v_h,
        stride_o_t,
        stride_o_h,
        eps,
        H: tl.constexpr,
        D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ) -> None:
        """Tiled 1-warp-per-CTA weightless RMSNorm on V (bit-exact 0-ULP per-row reduction)."""
        t0 = tl.program_id(0).to(tl.int64) * ROWS_PER_CTA
        h = tl.program_id(1).to(tl.int64)
        n_tok_i64 = num_tokens + tl.zeros((), dtype=tl.int64)
        if t0 >= n_tok_i64:
            return

        s_vt = stride_v_t + tl.zeros((), dtype=tl.int64)
        s_vh = stride_v_h + tl.zeros((), dtype=tl.int64)
        s_ot = stride_o_t + tl.zeros((), dtype=tl.int64)
        s_oh = stride_o_h + tl.zeros((), dtype=tl.int64)
        cols = tl.arange(0, D).to(tl.int64)
        v_h_off = h * s_vh
        o_h_off = h * s_oh

        for r_i in tl.range(ROWS_PER_CTA):
            t = t0 + r_i
            if t < n_tok_i64:
                x = tl.load(V_ptr + t * s_vt + v_h_off + cols).to(tl.float32)
                sum_sq = tl.sum(x * x, axis=0)
                rstd = tl_rsqrt_approx(tl.div_rn(sum_sq, float(D)) + eps)
                y_bf16 = (x * rstd).to(tl.bfloat16)
                tl.store(Out_ptr + t * s_ot + o_h_off + cols, y_bf16)

    @triton.jit(do_not_specialize=["num_tokens"])
    def _inkling2_v_rms_norm_bwd_kernel(
        DY_ptr,
        V_ptr,
        DV_ptr,
        num_tokens,
        stride_dy_t,
        stride_dy_h,
        stride_v_t,
        stride_v_h,
        stride_dv_t,
        stride_dv_h,
        eps,
        H: tl.constexpr,
        D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ) -> None:
        """Tiled exact analytical backward for weightless RMSNorm on V."""
        t0 = tl.program_id(0).to(tl.int64) * ROWS_PER_CTA
        h = tl.program_id(1).to(tl.int64)
        n_tok_i64 = num_tokens + tl.zeros((), dtype=tl.int64)
        if t0 >= n_tok_i64:
            return

        s_dyt = stride_dy_t + tl.zeros((), dtype=tl.int64)
        s_dyh = stride_dy_h + tl.zeros((), dtype=tl.int64)
        s_vt = stride_v_t + tl.zeros((), dtype=tl.int64)
        s_vh = stride_v_h + tl.zeros((), dtype=tl.int64)
        s_dvt = stride_dv_t + tl.zeros((), dtype=tl.int64)
        s_dvh = stride_dv_h + tl.zeros((), dtype=tl.int64)
        cols = tl.arange(0, D).to(tl.int64)
        dy_h_off = h * s_dyh
        v_h_off = h * s_vh
        dv_h_off = h * s_dvh

        for r_i in tl.range(ROWS_PER_CTA):
            t = t0 + r_i
            if t < n_tok_i64:
                x = tl.load(V_ptr + t * s_vt + v_h_off + cols).to(tl.float32)
                g = tl.load(DY_ptr + t * s_dyt + dy_h_off + cols).to(tl.float32)
                sum_sq = tl.sum(x * x, axis=0)
                rstd = tl_rsqrt_approx(tl.div_rn(sum_sq, float(D)) + eps)
                dot_gx = tl.sum(g * x, axis=0)
                scale_x = tl.div_rn(rstd * rstd * dot_gx, float(D))
                dv = rstd * (g - scale_x * x)
                tl.store(DV_ptr + t * s_dvt + dv_h_off + cols, dv.to(DV_ptr.dtype.element_ty))

    @triton.jit(do_not_specialize=["M", "E"])
    def _inkling2_rel_logits_gemm_kernel(
        R_ptr,
        Proj_ptr,
        Out_ptr,
        M,
        E,
        stride_r_m,
        stride_p_k,
        stride_o_m,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ) -> None:
        """Fixed single-K-step (``K = d_rel = 16``) BF16->FP32->BF16 GEMM for ``r_eff @ rel_proj``.

        Uses a single frozen ``(BLOCK_M=64, BLOCK_N=128, BLOCK_K=16, num_warps=4)``
        tcgen05 MMA shape for every ``M = T * HQ`` (from ``M=6`` TP=8 decode to
        ``M=196608`` training), guaranteeing ``0-ULP`` ``P == D == F`` parity with
        zero K-split ambiguity and zero cuBLAS heuristic drift.
        """
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        m_i64 = M + tl.zeros((), dtype=tl.int64)
        e_i64 = E + tl.zeros((), dtype=tl.int64)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)

        s_rm = stride_r_m + tl.zeros((), dtype=tl.int64)
        s_pk = stride_p_k + tl.zeros((), dtype=tl.int64)
        s_om = stride_o_m + tl.zeros((), dtype=tl.int64)

        m_mask = offs_m < m_i64
        n_mask = offs_n < e_i64

        r_blk = tl.load(
            R_ptr + offs_m[:, None] * s_rm + offs_k[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        p_blk = tl.load(
            Proj_ptr + offs_k[:, None] * s_pk + offs_n[None, :],
            mask=n_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(r_blk, p_blk, out_dtype=tl.float32)
        tl.store(
            Out_ptr + offs_m[:, None] * s_om + offs_n[None, :],
            acc.to(tl.bfloat16),
            mask=m_mask[:, None] & n_mask[None, :],
        )


# ============================================================================
# Pure-PyTorch Reference Primitives (CPU & FP32/FP64 Gradcheck)
# ============================================================================


def _ref_compute_log_scaling_tau(
    positions: torch.Tensor,
    *,
    n_floor: int = LOG_SCALING_N_FLOOR,
    alpha: float = LOG_SCALING_ALPHA,
) -> torch.Tensor:
    inv_floor = torch.tensor(1.0 / float(n_floor), dtype=torch.float32, device=positions.device)
    ratio = torch.clamp((positions + 1).to(torch.float32) * inv_floor, min=1.0)
    return 1.0 + float(alpha) * torch.log(ratio)


def _ref_l2_clip_fwd(
    x: torch.Tensor,
    scale: torch.Tensor | None,
    tau: torch.Tensor | None,
    *,
    threshold: float,
    eps: float,
) -> torch.Tensor:
    """Reference L2 clip matching exact BF16 double-round when ``x.dtype == bfloat16``."""
    orig_dtype = x.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    xf = x.to(work_dtype)
    if scale is not None:
        xf = xf * scale.to(work_dtype)
    sum_sq = (xf * xf).sum(dim=-1, keepdim=True)
    norm = torch.where(sum_sq > 0, torch.sqrt(sum_sq), torch.zeros_like(sum_sq))
    factor = torch.clamp(float(threshold) / (norm + float(eps)), max=1.0)
    y = (xf * factor).to(orig_dtype)
    if tau is not None:
        tau_view = tau.to(work_dtype).view(*tau.shape, 1, 1) if tau.ndim == x.ndim - 2 else tau.to(work_dtype).view(-1, 1, 1)
        y = (y.to(work_dtype) * tau_view).to(orig_dtype)
    return y


def _ref_l2_clip_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    scale: torch.Tensor | None,
    tau: torch.Tensor | None,
    *,
    threshold: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    orig_dtype = x.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    x_raw = x.to(work_dtype)
    g = dy.to(work_dtype)
    if tau is not None:
        tau_view = tau.to(work_dtype).view(*tau.shape, 1, 1) if tau.ndim == x.ndim - 2 else tau.to(work_dtype).view(-1, 1, 1)
        g = g * tau_view
    if scale is not None:
        s = scale.to(work_dtype)
        xf = x_raw * s
    else:
        s = None
        xf = x_raw
    sum_sq = (xf * xf).sum(dim=-1, keepdim=True)
    norm = torch.where(sum_sq > 0, torch.sqrt(sum_sq), torch.zeros_like(sum_sq))
    c = float(threshold) / (norm + float(eps))
    clipped = (c < 1.0) & (norm > 0.0)
    dot_gx = (g * xf).sum(dim=-1, keepdim=True)
    denom = torch.where(clipped, norm * (norm + float(eps)), torch.ones_like(norm))
    coeff = torch.where(clipped, (c * dot_gx) / denom, torch.zeros_like(norm))
    dx_scaled = torch.where(clipped, c * g - coeff * xf, g)
    if s is not None:
        dx = (dx_scaled * s).to(orig_dtype)
        reduce_dims = tuple(range(x.ndim - 2))
        d_scale = (dx_scaled * x_raw).sum(dim=reduce_dims).to(scale.dtype)
        return dx, d_scale
    return dx_scaled.to(orig_dtype), None


def _ref_v_rms_norm_fwd(v: torch.Tensor, *, eps: float) -> torch.Tensor:
    orig_dtype = v.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    vf = v.to(work_dtype)
    rstd = torch.rsqrt((vf * vf).mean(dim=-1, keepdim=True) + float(eps))
    return (vf * rstd).to(orig_dtype)


def _ref_v_rms_norm_bwd(dy: torch.Tensor, v: torch.Tensor, *, eps: float) -> torch.Tensor:
    orig_dtype = v.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    vf = v.to(work_dtype)
    g = dy.to(work_dtype)
    d = float(v.shape[-1])
    rstd = torch.rsqrt((vf * vf).mean(dim=-1, keepdim=True) + float(eps))
    dot_gv = (g * vf).sum(dim=-1, keepdim=True)
    dv = rstd * (g - (rstd * rstd * dot_gv / d) * vf)
    return dv.to(orig_dtype)


# ============================================================================
# Device Dispatch Helpers
# ============================================================================


def compute_log_scaling_tau(
    positions: torch.Tensor,
    *,
    n_floor: int = LOG_SCALING_N_FLOOR,
    alpha: float = LOG_SCALING_ALPHA,
) -> torch.Tensor:
    """Return FP32 ``1 + alpha * log(max((positions + 1) / n_floor, 1))``.

    Default constants follow Inkling-2-Small ``config.json`` (``n_floor=8192``,
    ``alpha=0.1``). Runs the frozen Triton kernel on CUDA and pure PyTorch on CPU.
    """
    if n_floor <= 0:
        raise ValueError(f"n_floor must be positive, got {n_floor}")
    if positions.numel() == 0:
        return torch.empty(positions.shape, dtype=torch.float32, device=positions.device)
    if positions.is_cuda and _HAS_TRITON:
        pos_c = positions.contiguous()
        out = torch.empty(pos_c.shape, dtype=torch.float32, device=pos_c.device)
        n = pos_c.numel()
        block = 256
        with torch.cuda.device(pos_c.device):
            _inkling2_log_scaling_tau_kernel[(triton.cdiv(n, block),)](
                pos_c,
                out,
                n,
                INV_FLOOR=1.0 / float(n_floor),
                ALPHA=float(alpha),
                BLOCK=block,
                enable_fp_fusion=False,
                num_warps=4,
            )
        return out
    return _ref_compute_log_scaling_tau(positions, n_floor=n_floor, alpha=alpha)


def _l2_clip_fwd_impl(
    x: torch.Tensor,
    scale: torch.Tensor | None,
    tau: torch.Tensor | None,
    *,
    threshold: float,
    eps: float,
) -> torch.Tensor:
    x3d, lead = _flatten_leading(x)
    num_tokens, num_heads, head_dim = x3d.shape
    if scale is not None:
        if scale.shape != (num_heads, head_dim):
            raise ValueError(
                f"Expected scale shape {(num_heads, head_dim)}, got {tuple(scale.shape)}"
            )
        if scale.device != x.device:
            raise ValueError(f"scale device {scale.device} does not match input device {x.device}")
    tau_flat = _flatten_tau(tau, num_tokens, x.device)
    if num_tokens == 0:
        return torch.empty_like(x)

    if x.is_cuda and _HAS_TRITON and x.dtype == torch.bfloat16:
        if not _is_power_of_two(head_dim):
            raise ValueError(f"SM100 Inkling-2 L2 clip requires power-of-2 head_dim, got {head_dim}")
        if x3d.stride(-1) != 1:
            x3d = x3d.contiguous()
        scale_c = scale if (scale is None or scale.stride(-1) == 1) else scale.contiguous()
        out3d = torch.empty((num_tokens, num_heads, head_dim), dtype=torch.bfloat16, device=x.device)
        rows_per_cta = 32 if head_dim <= 32 else 16
        with torch.cuda.device(x.device):
            _inkling2_l2_clip_fwd_kernel[(triton.cdiv(num_tokens, rows_per_cta), num_heads)](
                x3d,
                scale_c if scale_c is not None else x3d,
                tau_flat if tau_flat is not None else x3d,
                out3d,
                num_tokens,
                x3d.stride(0),
                x3d.stride(1),
                scale_c.stride(0) if scale_c is not None else 0,
                out3d.stride(0),
                out3d.stride(1),
                float(threshold),
                float(eps),
                H=num_heads,
                D=head_dim,
                ROWS_PER_CTA=rows_per_cta,
                HAS_SCALE=scale_c is not None,
                HAS_TAU=tau_flat is not None,
                enable_fp_fusion=False,
                num_warps=1,
            )
        return out3d.view(*lead, num_heads, head_dim)

    out3d = _ref_l2_clip_fwd(x3d, scale, tau_flat, threshold=threshold, eps=eps)
    return out3d.view(*lead, num_heads, head_dim)


def _l2_clip_bwd_impl(
    dy: torch.Tensor,
    x: torch.Tensor,
    scale: torch.Tensor | None,
    tau: torch.Tensor | None,
    *,
    threshold: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    x3d, lead = _flatten_leading(x)
    dy3d, _ = _flatten_leading(dy)
    num_tokens, num_heads, head_dim = x3d.shape
    tau_flat = _flatten_tau(tau, num_tokens, x.device)
    if num_tokens == 0:
        dx0 = torch.empty_like(x)
        ds0 = torch.zeros_like(scale) if scale is not None else None
        return dx0, ds0

    if x.is_cuda and _HAS_TRITON and x.dtype == torch.bfloat16:
        if not _is_power_of_two(head_dim):
            raise ValueError(f"SM100 Inkling-2 L2 clip bwd requires power-of-2 head_dim, got {head_dim}")
        if x3d.stride(-1) != 1:
            x3d = x3d.contiguous()
        if dy3d.stride(-1) != 1:
            dy3d = dy3d.contiguous()
        scale_c = scale if (scale is None or scale.stride(-1) == 1) else scale.contiguous()
        dx3d = torch.empty((num_tokens, num_heads, head_dim), dtype=x.dtype, device=x.device)
        # Fixed chunked reduction: zero atomics, bounded scratch <= 128 chunks
        max_chunks = 128
        tokens_per_chunk = max(1, (num_tokens + max_chunks - 1) // max_chunks)
        num_chunks = (num_tokens + tokens_per_chunk - 1) // tokens_per_chunk
        if scale_c is not None:
            d_scale_part = torch.empty(
                (num_chunks, num_heads, head_dim), dtype=torch.float32, device=x.device
            )
        else:
            d_scale_part = dx3d
        with torch.cuda.device(x.device):
            _inkling2_l2_clip_bwd_kernel[(num_chunks, num_heads)](
                dy3d,
                x3d,
                scale_c if scale_c is not None else x3d,
                tau_flat if tau_flat is not None else x3d,
                dx3d,
                d_scale_part,
                num_tokens,
                tokens_per_chunk,
                dy3d.stride(0),
                dy3d.stride(1),
                x3d.stride(0),
                x3d.stride(1),
                scale_c.stride(0) if scale_c is not None else 0,
                dx3d.stride(0),
                dx3d.stride(1),
                d_scale_part.stride(0) if scale_c is not None else 0,
                d_scale_part.stride(1) if scale_c is not None else 0,
                float(threshold),
                float(eps),
                H=num_heads,
                D=head_dim,
                HAS_SCALE=scale_c is not None,
                HAS_TAU=tau_flat is not None,
                enable_fp_fusion=False,
                num_warps=1,
            )
        d_scale = d_scale_part.sum(dim=0).to(scale.dtype) if scale is not None else None
        return dx3d.view(*lead, num_heads, head_dim), d_scale

    dx3d, d_scale = _ref_l2_clip_bwd(dy3d, x3d, scale, tau_flat, threshold=threshold, eps=eps)
    return dx3d.view(*lead, num_heads, head_dim), d_scale


def _v_rms_norm_fwd_impl(v: torch.Tensor, *, eps: float) -> torch.Tensor:
    v3d, lead = _flatten_leading(v)
    num_tokens, num_heads, head_dim = v3d.shape
    if num_tokens == 0:
        return torch.empty_like(v)

    if v.is_cuda and _HAS_TRITON and v.dtype == torch.bfloat16:
        if not _is_power_of_two(head_dim):
            raise ValueError(f"SM100 Inkling-2 V RMSNorm requires power-of-2 head_dim, got {head_dim}")
        if v3d.stride(-1) != 1:
            v3d = v3d.contiguous()
        out3d = torch.empty((num_tokens, num_heads, head_dim), dtype=torch.bfloat16, device=v.device)
        rows_per_cta = 16
        with torch.cuda.device(v.device):
            _inkling2_v_rms_norm_fwd_kernel[(triton.cdiv(num_tokens, rows_per_cta), num_heads)](
                v3d,
                out3d,
                num_tokens,
                v3d.stride(0),
                v3d.stride(1),
                out3d.stride(0),
                out3d.stride(1),
                float(eps),
                H=num_heads,
                D=head_dim,
                ROWS_PER_CTA=rows_per_cta,
                enable_fp_fusion=False,
                num_warps=1,
            )
        return out3d.view(*lead, num_heads, head_dim)

    return _ref_v_rms_norm_fwd(v3d, eps=eps).view(*lead, num_heads, head_dim)


def _v_rms_norm_bwd_impl(dy: torch.Tensor, v: torch.Tensor, *, eps: float) -> torch.Tensor:
    v3d, lead = _flatten_leading(v)
    dy3d, _ = _flatten_leading(dy)
    num_tokens, num_heads, head_dim = v3d.shape
    if num_tokens == 0:
        return torch.empty_like(v)

    if v.is_cuda and _HAS_TRITON and v.dtype == torch.bfloat16:
        if not _is_power_of_two(head_dim):
            raise ValueError(f"SM100 Inkling-2 V RMSNorm bwd requires power-of-2 head_dim, got {head_dim}")
        if v3d.stride(-1) != 1:
            v3d = v3d.contiguous()
        if dy3d.stride(-1) != 1:
            dy3d = dy3d.contiguous()
        dv3d = torch.empty((num_tokens, num_heads, head_dim), dtype=v.dtype, device=v.device)
        rows_per_cta = 16
        with torch.cuda.device(v.device):
            _inkling2_v_rms_norm_bwd_kernel[(triton.cdiv(num_tokens, rows_per_cta), num_heads)](
                dy3d,
                v3d,
                dv3d,
                num_tokens,
                dy3d.stride(0),
                dy3d.stride(1),
                v3d.stride(0),
                v3d.stride(1),
                dv3d.stride(0),
                dv3d.stride(1),
                float(eps),
                H=num_heads,
                D=head_dim,
                ROWS_PER_CTA=rows_per_cta,
                enable_fp_fusion=False,
                num_warps=1,
            )
        return dv3d.view(*lead, num_heads, head_dim)

    return _ref_v_rms_norm_bwd(dy3d, v3d, eps=eps).view(*lead, num_heads, head_dim)


def _rel_logits_gemm_fwd_impl(r_eff: torch.Tensor, rel_proj: torch.Tensor) -> torch.Tensor:
    """Compute direct unsheared ``rel_logits = r_eff @ rel_proj`` (``[..., HQ, rel_extent]``)."""
    r3d, lead = _flatten_leading(r_eff)
    num_tokens, num_heads, d_rel = r3d.shape
    if rel_proj.ndim != 2 or rel_proj.shape[0] != d_rel:
        raise ValueError(
            f"Expected rel_proj shape ({d_rel}, rel_extent), got {tuple(rel_proj.shape)}"
        )
    if rel_proj.device != r_eff.device:
        raise ValueError(
            f"rel_proj device {rel_proj.device} does not match r_eff device {r_eff.device}"
        )
    rel_extent = rel_proj.shape[1]
    m_rows = num_tokens * num_heads
    if m_rows == 0:
        return torch.empty((*lead, num_heads, rel_extent), dtype=r_eff.dtype, device=r_eff.device)

    if r_eff.is_cuda and _HAS_TRITON and r_eff.dtype == torch.bfloat16 and rel_proj.dtype == torch.bfloat16:
        if d_rel != D_REL:
            raise ValueError(
                f"SM100 Inkling-2 rel_logits GEMM requires d_rel={D_REL}, got {d_rel}"
            )
        r2d = r3d.contiguous().view(m_rows, d_rel)
        p2d = rel_proj.contiguous()
        out2d = torch.empty((m_rows, rel_extent), dtype=torch.bfloat16, device=r_eff.device)
        block_m = 64
        block_n = 128
        with torch.cuda.device(r_eff.device):
            _inkling2_rel_logits_gemm_kernel[
                (triton.cdiv(m_rows, block_m), triton.cdiv(rel_extent, block_n))
            ](
                r2d,
                p2d,
                out2d,
                m_rows,
                rel_extent,
                r2d.stride(0),
                p2d.stride(0),
                out2d.stride(0),
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=D_REL,
                enable_fp_fusion=False,
                num_warps=4,
            )
        return out2d.view(*lead, num_heads, rel_extent)

    work_dtype = torch.float64 if r_eff.dtype == torch.float64 else torch.float32
    out = torch.matmul(r3d.to(work_dtype), rel_proj.to(work_dtype)).to(r_eff.dtype)
    return out.view(*lead, num_heads, rel_extent)


# ============================================================================
# Autograd Functions & Public API
# ============================================================================


class _Inkling2L2ClipFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        scale: torch.Tensor | None,
        tau: torch.Tensor | None,
        threshold: float,
        eps: float,
    ) -> torch.Tensor:
        out = _l2_clip_fwd_impl(x, scale, tau, threshold=threshold, eps=eps)
        ctx.threshold = float(threshold)
        ctx.eps = float(eps)
        ctx.has_scale = scale is not None
        ctx.has_tau = tau is not None
        ctx.save_for_backward(
            x,
            scale if scale is not None else torch.empty(0, device=x.device),
            tau if tau is not None else torch.empty(0, device=x.device),
        )
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        x, scale_saved, tau_saved = ctx.saved_tensors
        scale = scale_saved if ctx.has_scale else None
        tau = tau_saved if ctx.has_tau else None
        dx, d_scale = _l2_clip_bwd_impl(
            grad_out,
            x,
            scale,
            tau,
            threshold=ctx.threshold,
            eps=ctx.eps,
        )
        return dx, d_scale, None, None, None


class _Inkling2VRmsNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, v: torch.Tensor, eps: float) -> torch.Tensor:
        out = _v_rms_norm_fwd_impl(v, eps=eps)
        ctx.eps = float(eps)
        ctx.save_for_backward(v)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        (v,) = ctx.saved_tensors
        return _v_rms_norm_bwd_impl(grad_out, v, eps=ctx.eps), None


class _Inkling2RRelLogitsFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        r: torch.Tensor,
        r_scale: torch.Tensor,
        rel_proj: torch.Tensor,
        tau: torch.Tensor | None,
        threshold: float,
        eps: float,
    ) -> torch.Tensor:
        r_eff = _l2_clip_fwd_impl(r, r_scale, tau, threshold=threshold, eps=eps)
        rel_logits = _rel_logits_gemm_fwd_impl(r_eff, rel_proj)
        ctx.threshold = float(threshold)
        ctx.eps = float(eps)
        ctx.has_tau = tau is not None
        ctx.save_for_backward(
            r,
            r_scale,
            r_eff,
            rel_proj,
            tau if tau is not None else torch.empty(0, device=r.device),
        )
        return rel_logits

    @staticmethod
    def backward(ctx: Any, grad_rel_logits: torch.Tensor) -> tuple[Any, ...]:
        r, r_scale, r_eff, rel_proj, tau_saved = ctx.saved_tensors
        tau = tau_saved if ctx.has_tau else None
        r_eff_3d, lead = _flatten_leading(r_eff)
        num_tokens, num_heads, d_rel = r_eff_3d.shape
        rel_extent = rel_proj.shape[1]
        m_rows = num_tokens * num_heads

        g_rel_2d = grad_rel_logits.reshape(m_rows, rel_extent)
        r_eff_2d = r_eff_3d.reshape(m_rows, d_rel)
        if r.dtype == torch.float64:
            d_r_eff_2d = torch.matmul(g_rel_2d.to(torch.float64), rel_proj.to(torch.float64).t())
            d_rel_proj = torch.matmul(r_eff_2d.to(torch.float64).t(), g_rel_2d.to(torch.float64)).to(
                rel_proj.dtype
            )
        elif r.is_cuda:
            with torch.cuda.device(r.device):
                d_r_eff_2d = torch.matmul(
                    g_rel_2d.to(rel_proj.dtype), rel_proj.t()
                ).to(torch.float32)
                d_rel_proj = torch.matmul(
                    r_eff_2d.t(), g_rel_2d.to(r_eff.dtype)
                ).to(rel_proj.dtype)
        else:
            d_r_eff_2d = torch.matmul(
                g_rel_2d.to(rel_proj.dtype), rel_proj.t()
            ).to(torch.float32)
            d_rel_proj = torch.matmul(
                r_eff_2d.t(), g_rel_2d.to(r_eff.dtype)
            ).to(rel_proj.dtype)

        d_r_eff = d_r_eff_2d.view(*lead, num_heads, d_rel)
        d_r, d_r_scale = _l2_clip_bwd_impl(
            d_r_eff,
            r,
            r_scale,
            tau,
            threshold=ctx.threshold,
            eps=ctx.eps,
        )
        return d_r, d_r_scale, d_rel_proj, None, None, None


def inkling2_q_l2_clip(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    tau: torch.Tensor | None = None,
    *,
    threshold: float = C_QK,
    eps: float = CLIP_EPS,
) -> torch.Tensor:
    """Apply Inkling-2 scaled L2 clip (+ optional double-BF16-round ``tau``) to Q."""
    return _Inkling2L2ClipFn.apply(q, q_scale, tau, float(threshold), float(eps))


def inkling2_k_l2_clip(
    k: torch.Tensor,
    *,
    threshold: float = C_QK,
    eps: float = CLIP_EPS,
) -> torch.Tensor:
    """Apply Inkling-2 unscaled L2 clip (no gamma, no RMSNorm) to K."""
    return _Inkling2L2ClipFn.apply(k, None, None, float(threshold), float(eps))


def inkling2_v_rms_norm(
    v: torch.Tensor,
    *,
    eps: float = RMS_NORM_EPS,
) -> torch.Tensor:
    """Apply Inkling-2 weightless RMSNorm (``use_value_norm_no_gamma=True``) to V.

    Intentionally uses a dedicated 1-warp Triton kernel with non-FTZ
    ``rsqrt.approx.f32``, exact IEEE ``tl.div_rn``, and ``enable_fp_fusion=False``
    (rather than ``common/rms_norm.py``'s ``tl.rsqrt(total / H + EPS)``) to match
    vLLM Inkling-2 ``ops/norm.py`` at ``0-ULP`` across arbitrary power-of-2 ``D``.
    """
    return _Inkling2VRmsNormFn.apply(v, float(eps))


def inkling2_r_l2_clip(
    r: torch.Tensor,
    r_scale: torch.Tensor,
    tau: torch.Tensor | None = None,
    *,
    threshold: float = C_REL,
    eps: float = CLIP_EPS,
) -> torch.Tensor:
    """Apply Inkling-2 scaled L2 clip (+ optional double-BF16-round ``tau``) to R.

    Returns compact ``r_eff`` (``[..., HQ, 16]`` BF16) for on-the-fly ``r_eff @ rel_proj``
    consumption inside SM100 CuTe attention (``64x`` HBM savings over materialized
    ``rel_logits [..., HQ, 1024]``).
    """
    return _Inkling2L2ClipFn.apply(r, r_scale, tau, float(threshold), float(eps))


def inkling2_r_rel_logits(
    r: torch.Tensor,
    r_scale: torch.Tensor,
    rel_proj: torch.Tensor,
    tau: torch.Tensor | None = None,
    *,
    threshold: float = C_REL,
    eps: float = CLIP_EPS,
) -> torch.Tensor:
    """Apply scaled L2 clip (+ optional ``tau``) to R and project direct unsheared ``rel_logits``.

    Args:
        r: ``[T, HQ, 16]`` or ``[B, T, HQ, 16]`` relative states.
        r_scale: ``[HQ, 16]`` learned per-head scale (``rel_l2_clip.scale``).
        rel_proj: ``[16, rel_extent]`` relative bias bank (default ``[16, 1024]``).
        tau: Optional ``[T]`` or ``[B, T]`` FP32 log-scaling factors (full layers only).

    Returns:
        ``rel_logits`` of shape ``[..., HQ, rel_extent]`` with distance ``d = pos_q - pos_k``
        at index ``d`` (no chunk-boundary shearing).
    """
    return _Inkling2RRelLogitsFn.apply(r, r_scale, rel_proj, tau, float(threshold), float(eps))


def inkling2_attention_prologue(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r: torch.Tensor,
    q_scale: torch.Tensor,
    r_scale: torch.Tensor,
    rel_proj: torch.Tensor,
    positions: torch.Tensor | None = None,
    *,
    is_full_layer: bool = False,
    tau: torch.Tensor | None = None,
    qk_threshold: float = C_QK,
    rel_threshold: float = C_REL,
    clip_eps: float = CLIP_EPS,
    rms_norm_eps: float = RMS_NORM_EPS,
    log_scaling_n_floor: int = LOG_SCALING_N_FLOOR,
    log_scaling_alpha: float = LOG_SCALING_ALPHA,
    materialize_rel_logits: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Unified 0-ULP Q/K/V/R prologue for Inkling-2 local and full layers.

    On full layers (``is_full_layer=True``), computes ``tau(positions)`` if ``tau``
    is not precomputed and applies exact double-BF16-round ``tau`` scaling to ``q``
    and ``r``. When ``materialize_rel_logits=True`` (default), returns materialized
    ``rel_logits = r_eff @ rel_proj`` (``[..., HQ, 1024]``); when ``False``, returns
    compact ``r_eff`` (``[..., HQ, 16]``) for on-the-fly SM100 CuTe relative bias.
    """
    if is_full_layer:
        if tau is None:
            if positions is None:
                raise ValueError("Full-layer Inkling-2 prologue requires `positions` or precomputed `tau`")
            tau = compute_log_scaling_tau(
                positions, n_floor=log_scaling_n_floor, alpha=log_scaling_alpha
            )
    else:
        tau = None

    q_out = inkling2_q_l2_clip(q, q_scale, tau=tau, threshold=qk_threshold, eps=clip_eps)
    k_out = inkling2_k_l2_clip(k, threshold=qk_threshold, eps=clip_eps)
    v_out = inkling2_v_rms_norm(v, eps=rms_norm_eps)
    if materialize_rel_logits:
        rel_out = inkling2_r_rel_logits(
            r, r_scale, rel_proj, tau=tau, threshold=rel_threshold, eps=clip_eps
        )
    else:
        rel_out = inkling2_r_l2_clip(
            r, r_scale, tau=tau, threshold=rel_threshold, eps=clip_eps
        )
    return q_out, k_out, v_out, rel_out, tau


__all__ = [
    "REL_EXTENT",
    "compute_log_scaling_tau",
    "inkling2_attention_prologue",
    "inkling2_k_l2_clip",
    "inkling2_q_l2_clip",
    "inkling2_r_l2_clip",
    "inkling2_r_rel_logits",
    "inkling2_v_rms_norm",
]
