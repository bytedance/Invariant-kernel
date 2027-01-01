# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-11-20.
#
# Original file was released under the MIT License, with the full
# license text available at LICENSES/MIT-FLA.txt.
#
# This modified file is released under the same license.
#
# RMS statistics arithmetic adapted from flash-linear-attention
# ebf3a0cff2be3e6f2b2f99820b8fe4e28855ced0, fused_norm_gate.py.
"""Native Q35/Q38 gated RMSNorm backward statistics and fused SM100 backward."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from ..common.arch import is_sm100, sm_count as _arch_sm_count


@triton.jit
def _native_gated_rms_rstd_kernel(x, rstd, eps, T,
                                  BT: tl.constexpr, D: tl.constexpr):
    i_t = tl.program_id(0).to(tl.int64)
    rows = i_t * BT + tl.arange(0, BT)
    cols = tl.arange(0, D)
    b_x = tl.load(x + rows[:, None] * D + cols[None, :],
                  mask=rows[:, None] < T, other=0.0).to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=1) / D
    b_rstd = 1 / tl.sqrt(b_var + eps)
    tl.store(rstd + rows, b_rstd, mask=rows < T)


def native_gated_rms_rstd(x, eps, *, block_rows, num_warps):
    """Return native-primal FP32 rstd for contiguous CUDA BF16 [rows,128]."""
    if (x.ndim != 2 or x.shape[1] != 128 or x.dtype != torch.bfloat16
            or not x.is_cuda or not x.is_contiguous()):
        raise ValueError("native gated RMS statistics require contiguous CUDA BF16 [rows,128]")
    if block_rows not in (16, 32, 64) or num_warps not in (4, 8, 16):
        raise ValueError("native gated RMS statistics require a qualified FLA tile/warp configuration")
    result = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
    if x.shape[0]:
        _native_gated_rms_rstd_kernel[(triton.cdiv(x.shape[0], block_rows),)](
            x, result, eps, x.shape[0], BT=block_rows, D=128, num_warps=num_warps, num_stages=1)
    return result


@triton.jit(do_not_specialize=["T", "BS"])
def _sm100_gated_rms_norm_bwd_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    dy_ptr,
    dx_ptr,
    dg_ptr,
    dw_part_ptr,
    T,
    BS,
    eps: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    IS_SIGMOID: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DG: tl.constexpr,
    NEED_DW: tl.constexpr,
):
    i_s = tl.program_id(0).to(tl.int64)
    start = i_s * BS.to(tl.int64)
    T64 = T.to(tl.int64)
    end = tl.minimum(start + BS.to(tl.int64), T64)
    n_local = end - start
    o_d = tl.arange(0, D)
    if n_local <= 0:
        if NEED_DW:
            tl.store(dw_part_ptr + i_s * D + o_d, tl.zeros((D,), dtype=tl.float32))
        return

    if IS_SIGMOID:
        b_w = tl.load(w_ptr + o_d, eviction_policy="evict_last").to(tl.float32)
    else:
        b_w = tl.load(w_ptr + o_d, eviction_policy="evict_last").to(tl.bfloat16).to(tl.float32)
    b_dw = tl.zeros((BT, D), dtype=tl.float32)

    base_off = start * D
    n_loc_i32 = n_local.to(tl.int32)
    p_x = tl.make_block_ptr(x_ptr + base_off, (n_loc_i32, D), (D, 1), (0, 0), (BT, D), (1, 0))
    p_g = tl.make_block_ptr(g_ptr + base_off, (n_loc_i32, D), (D, 1), (0, 0), (BT, D), (1, 0))
    p_dy = tl.make_block_ptr(dy_ptr + base_off, (n_loc_i32, D), (D, 1), (0, 0), (BT, D), (1, 0))
    p_dx = tl.make_block_ptr(dx_ptr + base_off, (n_loc_i32, D), (D, 1), (0, 0), (BT, D), (1, 0))
    p_dg = tl.make_block_ptr(dg_ptr + base_off, (n_loc_i32, D), (D, 1), (0, 0), (BT, D), (1, 0))

    r_offs = tl.arange(0, BT)
    for i_t in range(0, n_loc_i32, BT):
        b_x = tl.load(p_x, boundary_check=(0,)).to(tl.float32)
        b_g = tl.load(p_g, boundary_check=(0,)).to(tl.float32)
        b_dy = tl.load(p_dy, boundary_check=(0,)).to(tl.float32)

        b_var = tl.sum(b_x * b_x, axis=1) / D
        b_rstd = 1.0 / tl.sqrt(b_var + eps)
        b_xhat = b_x * b_rstd[:, None]
        b_y = b_xhat * b_w[None, :]

        b_sig = tl.sigmoid(b_g)
        if IS_SIGMOID:
            b_dg = b_dy * b_y * b_sig * (1.0 - b_sig)
            b_dy_act = b_dy * b_sig
        else:
            b_dg = b_dy * b_y * (b_sig + b_g * b_sig * (1.0 - b_sig))
            b_dy_act = b_dy * b_g * b_sig

        if NEED_DW:
            m_t = (i_t + r_offs) < n_loc_i32
            b_dw += tl.where(m_t[:, None], b_dy_act * b_xhat, 0.0)
        if NEED_DX:
            b_wdy = b_dy_act * b_w[None, :]
            b_c1 = tl.sum(b_xhat * b_wdy, axis=1) / D
            b_dx = (b_wdy - b_xhat * b_c1[:, None]) * b_rstd[:, None]
            tl.store(p_dx, b_dx.to(p_dx.dtype.element_ty), boundary_check=(0,))
        if NEED_DG:
            tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), boundary_check=(0,))

        p_x = tl.advance(p_x, (BT, 0))
        p_g = tl.advance(p_g, (BT, 0))
        p_dy = tl.advance(p_dy, (BT, 0))
        p_dx = tl.advance(p_dx, (BT, 0))
        p_dg = tl.advance(p_dg, (BT, 0))

    if NEED_DW:
        tl.store(dw_part_ptr + i_s * D + o_d, tl.sum(b_dw, axis=0))


@triton.jit(do_not_specialize=["NS"])
def _sm100_reduce_dw_128_kernel(
    dw_part_ptr,
    dw_out_ptr,
    NS,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    o_d = pid * BLOCK_D + tl.arange(0, BLOCK_D)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for base in range(0, NS, BLOCK_S):
        o_s = base + tl.arange(0, BLOCK_S).to(tl.int64)
        vals = tl.load(
            dw_part_ptr + o_s[:, None] * D + o_d[None, :],
            mask=o_s[:, None] < NS,
            other=0.0,
        )
        acc += tl.sum(vals, axis=0)
    tl.store(dw_out_ptr + o_d, acc.to(dw_out_ptr.dtype.element_ty))


def sm100_gdn_gated_rms_norm_backward(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    grad_output: torch.Tensor,
    eps: float,
    *,
    activation: str = "swish",
    needs: tuple[bool, bool, bool] = (True, True, True),
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | None:
    """Fused SM100 gated RMSNorm backward recomputing rstd in-register.

    Eliminates the separate ``native_gated_rms_rstd`` pass and its ``[rows]``
    FP32 ``rstd`` allocation while matching FLA's native-primal FP32 RMSNorm +
    Swish/Sigmoid VJP. Returns ``None`` if ineligible so callers fall back.
    """
    if (
        not x.is_cuda
        or not is_sm100(x.device)
        or gate.device != x.device
        or grad_output.device != x.device
        or weight.device != x.device
        or x.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or grad_output.dtype != torch.bfloat16
        or x.shape[-1] != 128
        or gate.shape != x.shape
        or grad_output.shape != x.shape
        or weight.shape != (128,)
        or activation not in ("swish", "silu", "sigmoid")
    ):
        return None

    need_dx, need_dg, need_dw = (bool(needs[0]), bool(needs[1]), bool(needs[2]))
    shape = x.shape
    xx = x.reshape(-1, 128).contiguous()
    gg = gate.reshape_as(xx).contiguous()
    dy = grad_output.reshape_as(xx).contiguous()
    ww = weight.contiguous()
    T = xx.shape[0]

    dx_2d = torch.empty_like(xx) if need_dx else xx
    dg_2d = torch.empty_like(gg) if need_dg else gg
    dw_out = torch.empty((128,), dtype=weight.dtype, device=x.device) if need_dw else None

    if T == 0:
        return (
            dx_2d.reshape(shape) if need_dx else None,
            dg_2d.reshape(shape) if need_dg else None,
            torch.zeros((128,), dtype=weight.dtype, device=x.device) if need_dw else None,
        )

    if not (need_dx or need_dg or need_dw):
        return (None, None, None)

    sm_count = _arch_sm_count(x.device)
    # Guarantee per-CTA local block_ptr offsets stay well below int32 max (16M rows * 128 = 2.048e9 < 2^31).
    min_ns = triton.cdiv(T, 16_000_000)
    ns = min(T, max(sm_count, min_ns))
    bs = triton.cdiv(T, ns)
    ns = triton.cdiv(T, bs)
    dw_part = torch.empty((ns, 128), dtype=torch.float32, device=x.device) if need_dw else ww

    with torch.cuda.device(x.device):
        _sm100_gated_rms_norm_bwd_kernel[(ns,)](
            xx,
            gg,
            ww,
            dy,
            dx_2d,
            dg_2d,
            dw_part,
            T,
            bs,
            eps=float(eps),
            D=128,
            BT=64,
            IS_SIGMOID=(activation == "sigmoid"),
            NEED_DX=need_dx,
            NEED_DG=need_dg,
            NEED_DW=need_dw,
            num_warps=16,
            num_stages=2,
        )
        if need_dw:
            _sm100_reduce_dw_128_kernel[(4,)](
                dw_part,
                dw_out,
                ns,
                D=128,
                BLOCK_D=32,
                BLOCK_S=64,
                num_warps=4,
                num_stages=1,
            )

    return (
        dx_2d.reshape(shape) if need_dx else None,
        dg_2d.reshape(shape) if need_dg else None,
        dw_out if need_dw else None,
    )
