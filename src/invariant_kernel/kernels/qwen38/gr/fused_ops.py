# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fused 0-ULP SM100 kernels for Qwen3.8 Gated Residual cross-sublayer forward and backward.

Provides:
1. Fusion 1 (`_gr_inject_combine_norm_fwd_kernel` / `gr_inject_combine_norm_fwd`):
   Single-pass 0-ULP residual injection + 4-stream grouped zero-centered RMSNorm emitting
   ``(hyper_out, normed_out, rstd)`` without re-reading the ``[M, 10240]`` BF16 stream.
2. Vectorized standalone `_gr_inject_combine_fwd_kernel` (`gr_inject_combine_fwd`).
3. Fusion 3 SM100 CuTe AOT backward kernels (`GrRmsBwd4CtaSm100` and `GrInjectCombineBwdSm100`):
   4-CTA/group SMEM-cached `f32x2`-SIMD grouped RMSNorm backward (optionally fusing
   `d_inj @ w_inj` and `+ grad_residual`, exact 0-ULP vs Triton 5x512 `nw=4` reduction) and
   PDL-chained 128-thread/row inject-combine backward, with Triton fallbacks for partial
   grad masks or non-SM100 devices.
"""

from pathlib import Path
import threading
from typing import Any

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ...common.arch import (
    is_sm100,
    resolve_sm103_triton_4elem_sum_mode,
    sm_count as _arch_sm_count,
)
from ...common.cute_aot_cache import load_or_compile_cute_aot
from .gated_residual import (
    QWEN38_GR_HC_COUNT,
    QWEN38_GR_HYPER_HIDDEN_SIZE,
    _SUPPORTED_GR_HIDDEN_SIZES,
    _SUPPORTED_GR_HYPER_SIZES as _SUPPORTED_HYPER_SIZES,
    _qwen38_gr_grouped_rms_norm_reduce_dw,
)

_CUTE_LOCK = threading.Lock()
_RMS_BWD_RUNNERS: dict[tuple[bool, bool, int, bool], Any] = {}
_INJ_BWD_RUNNERS: dict[tuple[int, bool], Any] = {}
_RMS_BWD_CLS: type | None = None
_INJ_BWD_CLS: type | None = None


def _as_bf16_contig(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    if tensor.device == device and tensor.dtype is torch.bfloat16 and tensor.is_contiguous():
        return tensor
    return tensor.to(device=device, dtype=torch.bfloat16).contiguous()


# ---------------------------------------------------------------------------
# Triton Kernels (64-bit row addressing, strict enable_fp_fusion=False on fwd)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["rows"])
def _gr_inject_combine_fwd_kernel(
    R,
    B,
    W,
    O,
    rows,
    sr: tl.constexpr,
    sb: tl.constexpr,
    sw: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HIDDEN: tl.constexpr = 2560,
) -> None:
    """0-ULP fused GR residual injection: out[m, g, c] = bf16(R[m, g, c] + bf16(B[m, c] * W[m, g]))."""
    pid = tl.program_id(0).to(tl.int64)
    chunks_per_row: tl.constexpr = HIDDEN // BLOCK_C
    row = pid // chunks_per_row
    if row >= rows.to(tl.int64):
        return
    col = (pid % chunks_per_row) * BLOCK_C + tl.arange(0, BLOCK_C)
    sr64 = tl.full((), sr, tl.int64)
    sb64 = tl.full((), sb, tl.int64)
    sw64 = tl.full((), sw, tl.int64)

    b = tl.load(B + row * sb64 + col).to(tl.float32)
    w_base = W + row * sw64
    w0 = tl.load(w_base + 0).to(tl.float32)
    w1 = tl.load(w_base + 1).to(tl.float32)
    w2 = tl.load(w_base + 2).to(tl.float32)
    w3 = tl.load(w_base + 3).to(tl.float32)

    r_base = R + row * sr64 + col
    o_base = O + row * tl.full((), 4 * HIDDEN, tl.int64) + col

    r0 = tl.load(r_base + 0).to(tl.float32)
    d0 = (b * w0).to(tl.bfloat16).to(tl.float32)
    tl.store(o_base + 0, (r0 + d0).to(tl.bfloat16))

    r1 = tl.load(r_base + HIDDEN).to(tl.float32)
    d1 = (b * w1).to(tl.bfloat16).to(tl.float32)
    tl.store(o_base + HIDDEN, (r1 + d1).to(tl.bfloat16))

    r2 = tl.load(r_base + 2 * HIDDEN).to(tl.float32)
    d2 = (b * w2).to(tl.bfloat16).to(tl.float32)
    tl.store(o_base + 2 * HIDDEN, (r2 + d2).to(tl.bfloat16))

    r3 = tl.load(r_base + 3 * HIDDEN).to(tl.float32)
    d3 = (b * w3).to(tl.bfloat16).to(tl.float32)
    tl.store(o_base + 3 * HIDDEN, (r3 + d3).to(tl.bfloat16))


@triton.jit(do_not_specialize=["rows"])
def _gr_inject_combine_norm_fwd_kernel(
    R,
    B,
    IW,
    WN,
    O,
    N,
    RSTD,
    rows,
    SR: tl.constexpr,
    SB: tl.constexpr,
    SW: tl.constexpr,
    EPS: tl.constexpr,
    STORE_RSTD: tl.constexpr,
    HIDDEN: tl.constexpr = 2560,
    BLOCK_SIZE: tl.constexpr = 4096,
) -> None:
    """Single-pass 0-ULP fused GR residual injection + next-sublayer 4-stream grouped RMSNorm.

    Writes ``O`` (``hyper_out``), ``N`` (``normed_out``), and optional ``RSTD`` in one pass
    over HBM, matching ``_gr_inject_combine_fwd_kernel`` followed by
    ``_qwen38_gr_grouped_rms_norm_kernel`` bit-for-bit (`0-ULP`).
    """
    pid = tl.program_id(0).to(tl.int64)
    row = pid // 4
    if row >= rows.to(tl.int64):
        return
    group = pid % 4
    k = tl.arange(0, BLOCK_SIZE)
    mask = k < HIDDEN
    off = group * HIDDEN + k

    w_inj = tl.load(IW + row * SW + group).to(tl.float32)
    res = tl.load(R + row * SR + off, mask=mask, other=0.0).to(tl.float32)
    blk = tl.load(B + row * SB + k, mask=mask, other=0.0).to(tl.float32)
    wn = tl.load(WN + off, mask=mask, other=0.0).to(tl.float32)

    delta = (blk * w_inj).to(tl.bfloat16).to(tl.float32)
    combined = (res + delta).to(tl.bfloat16)

    out_row = row * tl.full((), 4 * HIDDEN, tl.int64)
    tl.store(O + out_row + off, combined, mask=mask)

    x = tl.where(mask, combined.to(tl.float32), 0.0)
    rrms = tl.rsqrt(tl.fma(tl.sum(x * x, 0), 1.0 / HIDDEN, EPS))
    if STORE_RSTD:
        tl.store(RSTD + pid, rrms)
    y = x * rrms
    y = tl.fma(y, wn, y)
    tl.store(N + out_row + off, y, mask=mask)


@triton.jit(do_not_specialize=["rows", "sgo", "sb", "sw"])
def _gr_inject_combine_bwd_kernel(
    GO,
    B,
    W,
    DB,
    DW,
    rows,
    sgo,
    sb,
    sw,
    NEED_DB: tl.constexpr,
    NEED_DW: tl.constexpr,
    CHUNKS: tl.constexpr = 5,
) -> None:
    """Single-pass Triton fallback backward for GR inject-combine."""
    HIDDEN: tl.constexpr = CHUNKS * 512
    row = tl.program_id(0).to(tl.int64)
    if row >= rows.to(tl.int64):
        return
    sgo64 = sgo.to(tl.int64)
    sb64 = sb.to(tl.int64)
    sw64 = sw.to(tl.int64)

    if NEED_DB:
        w_base = W + row * sw64
        w0 = tl.load(w_base + 0).to(tl.float32)
        w1 = tl.load(w_base + 1).to(tl.float32)
        w2 = tl.load(w_base + 2).to(tl.float32)
        w3 = tl.load(w_base + 3).to(tl.float32)
    if NEED_DW:
        acc0 = tl.zeros((512,), dtype=tl.float32)
        acc1 = tl.zeros((512,), dtype=tl.float32)
        acc2 = tl.zeros((512,), dtype=tl.float32)
        acc3 = tl.zeros((512,), dtype=tl.float32)

    go_row = GO + row * sgo64
    b_row = B + row * sb64
    db_row = DB + row * tl.full((), HIDDEN, tl.int64)
    offs = tl.arange(0, 512)

    for chunk in tl.static_range(CHUNKS):
        c = chunk * 512 + offs
        g0 = tl.load(go_row + c).to(tl.float32)
        g1 = tl.load(go_row + HIDDEN + c).to(tl.float32)
        g2 = tl.load(go_row + 2 * HIDDEN + c).to(tl.float32)
        g3 = tl.load(go_row + 3 * HIDDEN + c).to(tl.float32)
        if NEED_DB:
            db = g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3
            tl.store(db_row + c, db.to(tl.bfloat16))
        if NEED_DW:
            b = tl.load(b_row + c).to(tl.float32)
            acc0 += g0 * b
            acc1 += g1 * b
            acc2 += g2 * b
            acc3 += g3 * b

    if NEED_DW:
        dw_row = DW + row * tl.full((), 4, tl.int64)
        tl.store(dw_row + 0, tl.sum(acc0, axis=0).to(tl.bfloat16))
        tl.store(dw_row + 1, tl.sum(acc1, axis=0).to(tl.bfloat16))
        tl.store(dw_row + 2, tl.sum(acc2, axis=0).to(tl.bfloat16))
        tl.store(dw_row + 3, tl.sum(acc3, axis=0).to(tl.bfloat16))


@triton.jit(do_not_specialize=["M", "x_row_stride", "g_row_stride", "res_row_stride", "dinj_row_stride"])
def _qwen38_gr_grouped_rms_norm_bwd_add_5x512(
    X,
    G,
    W,
    RSTD,
    RES,
    DINJ,
    WINJ,
    DX,
    PARTIAL,
    M,
    EPS,
    x_row_stride,
    g_row_stride,
    res_row_stride,
    dinj_row_stride,
    HAS_RSTD: tl.constexpr,
    HAS_RES: tl.constexpr,
    HAS_INJ: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DW: tl.constexpr,
    USE_PDL: tl.constexpr,
    CHUNKS: tl.constexpr = 5,
) -> None:
    """Triton fallback grouped 4-stream RMSNorm backward optionally fusing `d_inj @ w_inj` and `+ grad_residual`."""
    HIDDEN: tl.constexpr = CHUNKS * 512
    HYPER: tl.constexpr = HIDDEN * 4
    pid = tl.program_id(0).to(tl.int64)
    stream_id = tl.program_id(1).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    cols = tl.arange(0, 512)
    s_base = stream_id * HIDDEN
    x_rs = x_row_stride.to(tl.int64)
    g_rs = g_row_stride.to(tl.int64)
    res_rs = res_row_stride.to(tl.int64)
    dinj_rs = dinj_row_stride.to(tl.int64)
    dx_rs = tl.full((), HYPER, tl.int64)

    if NEED_DX:
        w0 = 1.0 + tl.load(W + s_base + cols, eviction_policy="evict_last").to(tl.float32)
        w1 = 1.0 + tl.load(W + s_base + 512 + cols, eviction_policy="evict_last").to(tl.float32)
        w2 = 1.0 + tl.load(W + s_base + 1024 + cols, eviction_policy="evict_last").to(tl.float32)
        w3 = 1.0 + tl.load(W + s_base + 1536 + cols, eviction_policy="evict_last").to(tl.float32)
        if CHUNKS == 5:
            w4 = 1.0 + tl.load(W + s_base + 2048 + cols, eviction_policy="evict_last").to(tl.float32)
    if NEED_DW:
        dw0 = tl.zeros((512,), dtype=tl.float32)
        dw1 = tl.zeros((512,), dtype=tl.float32)
        dw2 = tl.zeros((512,), dtype=tl.float32)
        dw3 = tl.zeros((512,), dtype=tl.float32)
        if CHUNKS == 5:
            dw4 = tl.zeros((512,), dtype=tl.float32)

    inv_d = 1.0 / HIDDEN
    for m_row in range(pid, M, num_ctas):
        row64 = m_row.to(tl.int64)
        xb = X + row64 * x_rs + s_base
        gb = G + row64 * g_rs + s_base
        x0 = tl.load(xb + cols).to(tl.float32)
        x1 = tl.load(xb + 512 + cols).to(tl.float32)
        x2 = tl.load(xb + 1024 + cols).to(tl.float32)
        x3 = tl.load(xb + 1536 + cols).to(tl.float32)
        if CHUNKS == 5:
            x4 = tl.load(xb + 2048 + cols).to(tl.float32)
        g0 = tl.load(gb + cols).to(tl.float32)
        g1 = tl.load(gb + 512 + cols).to(tl.float32)
        g2 = tl.load(gb + 1024 + cols).to(tl.float32)
        g3 = tl.load(gb + 1536 + cols).to(tl.float32)
        if CHUNKS == 5:
            g4 = tl.load(gb + 2048 + cols).to(tl.float32)
        if HAS_INJ:
            dinj_b = DINJ + row64 * dinj_rs
            di0 = tl.load(dinj_b + 0).to(tl.float32)
            di1 = tl.load(dinj_b + 1).to(tl.float32)
            di2 = tl.load(dinj_b + 2).to(tl.float32)
            di3 = tl.load(dinj_b + 3).to(tl.float32)
            wi_s = WINJ + s_base
            g0 = (
                g0
                + di0 * tl.load(wi_s + cols, eviction_policy="evict_last").to(tl.float32)
                + di1 * tl.load(wi_s + HYPER + cols, eviction_policy="evict_last").to(tl.float32)
                + di2 * tl.load(wi_s + 2 * HYPER + cols, eviction_policy="evict_last").to(tl.float32)
                + di3 * tl.load(wi_s + 3 * HYPER + cols, eviction_policy="evict_last").to(tl.float32)
            )
            g1 = (
                g1
                + di0 * tl.load(wi_s + 512 + cols, eviction_policy="evict_last").to(tl.float32)
                + di1 * tl.load(wi_s + HYPER + 512 + cols, eviction_policy="evict_last").to(tl.float32)
                + di2 * tl.load(wi_s + 2 * HYPER + 512 + cols, eviction_policy="evict_last").to(tl.float32)
                + di3 * tl.load(wi_s + 3 * HYPER + 512 + cols, eviction_policy="evict_last").to(tl.float32)
            )
            g2 = (
                g2
                + di0 * tl.load(wi_s + 1024 + cols, eviction_policy="evict_last").to(tl.float32)
                + di1 * tl.load(wi_s + HYPER + 1024 + cols, eviction_policy="evict_last").to(tl.float32)
                + di2 * tl.load(wi_s + 2 * HYPER + 1024 + cols, eviction_policy="evict_last").to(tl.float32)
                + di3 * tl.load(wi_s + 3 * HYPER + 1024 + cols, eviction_policy="evict_last").to(tl.float32)
            )
            g3 = (
                g3
                + di0 * tl.load(wi_s + 1536 + cols, eviction_policy="evict_last").to(tl.float32)
                + di1 * tl.load(wi_s + HYPER + 1536 + cols, eviction_policy="evict_last").to(tl.float32)
                + di2 * tl.load(wi_s + 2 * HYPER + 1536 + cols, eviction_policy="evict_last").to(tl.float32)
                + di3 * tl.load(wi_s + 3 * HYPER + 1536 + cols, eviction_policy="evict_last").to(tl.float32)
            )
            if CHUNKS == 5:
                g4 = (
                    g4
                    + di0 * tl.load(wi_s + 2048 + cols, eviction_policy="evict_last").to(tl.float32)
                    + di1 * tl.load(wi_s + HYPER + 2048 + cols, eviction_policy="evict_last").to(tl.float32)
                    + di2 * tl.load(wi_s + 2 * HYPER + 2048 + cols, eviction_policy="evict_last").to(tl.float32)
                    + di3 * tl.load(wi_s + 3 * HYPER + 2048 + cols, eviction_policy="evict_last").to(tl.float32)
                )
        if HAS_RSTD:
            r = tl.load(RSTD + row64 * 4 + stream_id).to(tl.float32)
        else:
            ss_vec = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
            if CHUNKS == 5:
                ss_vec = ss_vec + x4 * x4
            ss = tl.sum(ss_vec, axis=0)
            r = libdevice.rsqrt(ss * inv_d + EPS)
        if NEED_DW:
            dw0 += g0 * (x0 * r)
            dw1 += g1 * (x1 * r)
            dw2 += g2 * (x2 * r)
            dw3 += g3 * (x3 * r)
            if CHUNKS == 5:
                dw4 += g4 * (x4 * r)
        if NEED_DX:
            u0 = g0 * w0
            u1 = g1 * w1
            u2 = g2 * w2
            u3 = g3 * w3
            ux_vec = u0 * x0 + u1 * x1 + u2 * x2 + u3 * x3
            if CHUNKS == 5:
                u4 = g4 * w4
                ux_vec = ux_vec + u4 * x4
            proj = tl.sum(ux_vec, axis=0) * inv_d
            r2 = r * r
            dx0 = r * (u0 - (x0 * r2) * proj)
            dx1 = r * (u1 - (x1 * r2) * proj)
            dx2 = r * (u2 - (x2 * r2) * proj)
            dx3 = r * (u3 - (x3 * r2) * proj)
            if CHUNKS == 5:
                dx4 = r * (u4 - (x4 * r2) * proj)
            if HAS_RES:
                resb = RES + row64 * res_rs + s_base
                dx0 = dx0 + tl.load(resb + cols).to(tl.float32)
                dx1 = dx1 + tl.load(resb + 512 + cols).to(tl.float32)
                dx2 = dx2 + tl.load(resb + 1024 + cols).to(tl.float32)
                dx3 = dx3 + tl.load(resb + 1536 + cols).to(tl.float32)
                if CHUNKS == 5:
                    dx4 = dx4 + tl.load(resb + 2048 + cols).to(tl.float32)
            dxb = DX + row64 * dx_rs + s_base
            tl.store(dxb + cols, dx0.to(tl.bfloat16))
            tl.store(dxb + 512 + cols, dx1.to(tl.bfloat16))
            tl.store(dxb + 1024 + cols, dx2.to(tl.bfloat16))
            tl.store(dxb + 1536 + cols, dx3.to(tl.bfloat16))
            if CHUNKS == 5:
                tl.store(dxb + 2048 + cols, dx4.to(tl.bfloat16))

    if NEED_DW:
        part_base = (stream_id * num_ctas + pid) * HIDDEN
        tl.store(PARTIAL + part_base + cols, dw0)
        tl.store(PARTIAL + part_base + 512 + cols, dw1)
        tl.store(PARTIAL + part_base + 1024 + cols, dw2)
        tl.store(PARTIAL + part_base + 1536 + cols, dw3)
        if CHUNKS == 5:
            tl.store(PARTIAL + part_base + 2048 + cols, dw4)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()


# ---------------------------------------------------------------------------
# SM100 CuTe DSL Backward Kernels (Fusion 3: exact 0-ULP vs Triton 5x512 nw=4)
# ---------------------------------------------------------------------------


def _build_gr_bwd_sm100_classes() -> tuple[type, type]:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64, Uint32, const_expr
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op

    from ...common.cute_ptx_math import add_rn, mul_rn, shfl_bfly_f32 as _gr_bwd_shfl_bfly_f32
    from ...common.cute_ptx_mem import st_global_v4_f32 as _gr_bwd_st_v4_f32

    @dsl_user_op
    def _gr_bwd_ld_v2_u32_cs(addr, *, loc=None, ip=None):
        struct_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 2)
        res = llvm.inline_asm(
            struct_ty,
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cs.v2.u32 {$0, $1}, [$2];",
            "=r,=r,l",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return (
            Uint32(llvm.extractvalue(Uint32.mlir_type, res, [0], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(Uint32.mlir_type, res, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _gr_bwd_ld_v2_u32_nc(addr, *, loc=None, ip=None):
        struct_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 2)
        res = llvm.inline_asm(
            struct_ty,
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.v2.u32 {$0, $1}, [$2];",
            "=r,=r,l",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return (
            Uint32(llvm.extractvalue(Uint32.mlir_type, res, [0], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(Uint32.mlir_type, res, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _gr_bwd_st_v2_u32_cs(addr, v0, v1, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint32(v0).ir_value(loc=loc, ip=ip),
                Uint32(v1).ir_value(loc=loc, ip=ip),
            ],
            "st.global.cs.v2.u32 [$0], {$1, $2};",
            "l,r,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _gr_bwd_prefetch_l2(addr, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "prefetch.global.L2 [$0];",
            "l",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _gr_bwd_ld_shared_v2_u32(addr_u32, *, loc=None, ip=None):
        struct_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 2)
        res = llvm.inline_asm(
            struct_ty,
            [Uint32(addr_u32).ir_value(loc=loc, ip=ip)],
            "ld.shared.v2.u32 {$0, $1}, [$2];",
            "=r,=r,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return (
            Uint32(llvm.extractvalue(Uint32.mlir_type, res, [0], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(Uint32.mlir_type, res, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _gr_bwd_st_shared_v2_u32(addr_u32, v0, v1, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [
                Uint32(addr_u32).ir_value(loc=loc, ip=ip),
                Uint32(v0).ir_value(loc=loc, ip=ip),
                Uint32(v1).ir_value(loc=loc, ip=ip),
            ],
            "st.shared.v2.u32 [$0], {$1, $2};",
            "r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _gr_bwd_ld_f32_nc(addr, *, loc=None, ip=None):
        return Float32(
            llvm.inline_asm(
                Float32.mlir_type,
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.nc.f32 $0, [$1];",
                "=f,l",
                has_side_effects=True,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _gr_bwd_unpack_bf16x4(r0, r1, *, loc=None, ip=None):
        struct_ty = llvm.StructType.get_literal([Float32.mlir_type] * 4)
        res = llvm.inline_asm(
            struct_ty,
            [Uint32(r0).ir_value(loc=loc, ip=ip), Uint32(r1).ir_value(loc=loc, ip=ip)],
            "{\n  .reg .b16 h0, h1, h2, h3;\n  mov.b32 {h0, h1}, $4; mov.b32 {h2, h3}, $5;\n"
            "  cvt.f32.bf16 $0, h0; cvt.f32.bf16 $1, h1; cvt.f32.bf16 $2, h2; cvt.f32.bf16 $3, h3;\n}",
            "=f,=f,=f,=f,r,r",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return tuple(
            Float32(llvm.extractvalue(Float32.mlir_type, res, [i], loc=loc, ip=ip))
            for i in range(4)
        )

    @dsl_user_op
    def _gr_bwd_add_mul_bf16x4_f32x2(g0, g1, g2, g3, s_f32, w01, w23, *, loc=None, ip=None):
        struct_ty = llvm.StructType.get_literal([Float32.mlir_type] * 4)
        asm = (
            "{\n"
            "  .reg .b16 h0, h1, h2, h3;\n"
            "  .reg .f32 w0, w1, w2, w3;\n"
            "  .reg .b64 ss, wa, wb, ga, gb, pa, pb, ra, rb;\n"
            "  mov.b32 {h0, h1}, $9; mov.b32 {h2, h3}, $10;\n"
            "  cvt.f32.bf16 w0, h0; cvt.f32.bf16 w1, h1; cvt.f32.bf16 w2, h2; cvt.f32.bf16 w3, h3;\n"
            "  mov.b64 ss, {$8, $8}; mov.b64 wa, {w0, w1}; mov.b64 wb, {w2, w3};\n"
            "  mov.b64 ga, {$4, $5}; mov.b64 gb, {$6, $7};\n"
            "  mul.rn.f32x2 pa, ss, wa; mul.rn.f32x2 pb, ss, wb;\n"
            "  add.rn.f32x2 ra, ga, pa; add.rn.f32x2 rb, gb, pb;\n"
            "  mov.b64 {$0, $1}, ra; mov.b64 {$2, $3}, rb;\n"
            "}"
        )
        res = llvm.inline_asm(
            struct_ty,
            [Float32(x).ir_value(loc=loc, ip=ip) for x in (g0, g1, g2, g3, s_f32)]
            + [Uint32(w01).ir_value(loc=loc, ip=ip), Uint32(w23).ir_value(loc=loc, ip=ip)],
            asm,
            "=f,=f,=f,=f,f,f,f,f,f,r,r",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return tuple(
            Float32(llvm.extractvalue(Float32.mlir_type, res, [i], loc=loc, ip=ip))
            for i in range(4)
        )

    @dsl_user_op
    def _gr_bwd_rms_pass1_f32x2(
        x01, x23, g0, g1, g2, g3, w01, w23, r, dw0, dw1, dw2, dw3, *, loc=None, ip=None
    ):
        struct_ty = llvm.StructType.get_literal([Float32.mlir_type] * 12)
        asm = (
            "{\n"
            "  .reg .b16 xh0, xh1, xh2, xh3, wh0, wh1, wh2, wh3;\n"
            "  .reg .f32 xf0, xf1, xf2, xf3, wf0, wf1, wf2, wf3, fone;\n"
            "  .reg .b64 xa, xb, wa, wb, ga, gb, rr, oo, dwa, dwb, xra, xrb, gxa, gxb, ndwa, ndwb, wea, web, ua, ub, uxa, uxb;\n"
            "  mov.f32 fone, 0f3F800000; mov.b64 oo, {fone, fone}; mov.b64 rr, {$20, $20};\n"
            "  mov.b32 {xh0, xh1}, $12; mov.b32 {xh2, xh3}, $13;\n"
            "  cvt.f32.bf16 xf0, xh0; cvt.f32.bf16 xf1, xh1; cvt.f32.bf16 xf2, xh2; cvt.f32.bf16 xf3, xh3;\n"
            "  mov.b32 {wh0, wh1}, $18; mov.b32 {wh2, wh3}, $19;\n"
            "  cvt.f32.bf16 wf0, wh0; cvt.f32.bf16 wf1, wh1; cvt.f32.bf16 wf2, wh2; cvt.f32.bf16 wf3, wh3;\n"
            "  mov.b64 xa, {xf0, xf1}; mov.b64 xb, {xf2, xf3};\n"
            "  mov.b64 wa, {wf0, wf1}; mov.b64 wb, {wf2, wf3};\n"
            "  mov.b64 ga, {$14, $15}; mov.b64 gb, {$16, $17};\n"
            "  mov.b64 dwa, {$21, $22}; mov.b64 dwb, {$23, $24};\n"
            "  mul.rn.f32x2 xra, xa, rr; mul.rn.f32x2 xrb, xb, rr;\n"
            "  mul.rn.f32x2 gxa, ga, xra; mul.rn.f32x2 gxb, gb, xrb;\n"
            "  add.rn.f32x2 ndwa, dwa, gxa; add.rn.f32x2 ndwb, dwb, gxb;\n"
            "  add.rn.f32x2 wea, oo, wa; add.rn.f32x2 web, oo, wb;\n"
            "  mul.rn.f32x2 ua, ga, wea; mul.rn.f32x2 ub, gb, web;\n"
            "  mul.rn.f32x2 uxa, ua, xa; mul.rn.f32x2 uxb, ub, xb;\n"
            "  mov.b64 {$0, $1}, ndwa; mov.b64 {$2, $3}, ndwb;\n"
            "  mov.b64 {$4, $5}, ua; mov.b64 {$6, $7}, ub;\n"
            "  mov.b64 {$8, $9}, uxa; mov.b64 {$10, $11}, uxb;\n"
            "}"
        )
        res = llvm.inline_asm(
            struct_ty,
            [Uint32(x01).ir_value(loc=loc, ip=ip), Uint32(x23).ir_value(loc=loc, ip=ip)]
            + [Float32(v).ir_value(loc=loc, ip=ip) for v in (g0, g1, g2, g3)]
            + [Uint32(w01).ir_value(loc=loc, ip=ip), Uint32(w23).ir_value(loc=loc, ip=ip)]
            + [Float32(v).ir_value(loc=loc, ip=ip) for v in (r, dw0, dw1, dw2, dw3)],
            asm,
            "=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,r,r,f,f,f,f,r,r,f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        vals = tuple(
            Float32(llvm.extractvalue(Float32.mlir_type, res, [i], loc=loc, ip=ip))
            for i in range(12)
        )
        return vals[0:4], vals[4:8], vals[8:12]

    @dsl_user_op
    def _gr_bwd_rms_pass2_res_f32x2(
        x01, x23, u0, u1, u2, u3, res01, res23, r, r2, proj, *, loc=None, ip=None
    ):
        struct_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 2)
        asm = (
            "{\n"
            "  .reg .b16 xh0, xh1, xh2, xh3, rh0, rh1, rh2, rh3;\n"
            "  .reg .f32 xf0, xf1, xf2, xf3, rf0, rf1, rf2, rf3, d0, d1, d2, d3;\n"
            "  .reg .b64 xa, xb, ua, ub, ra, rb, rr, rr2, pp, t1a, t1b, t2a, t2b, da, db, dxa, dxb, fa, fb;\n"
            "  mov.b32 {xh0, xh1}, $2; mov.b32 {xh2, xh3}, $3;\n"
            "  cvt.f32.bf16 xf0, xh0; cvt.f32.bf16 xf1, xh1; cvt.f32.bf16 xf2, xh2; cvt.f32.bf16 xf3, xh3;\n"
            "  mov.b32 {rh0, rh1}, $8; mov.b32 {rh2, rh3}, $9;\n"
            "  cvt.f32.bf16 rf0, rh0; cvt.f32.bf16 rf1, rh1; cvt.f32.bf16 rf2, rh2; cvt.f32.bf16 rf3, rh3;\n"
            "  mov.b64 xa, {xf0, xf1}; mov.b64 xb, {xf2, xf3};\n"
            "  mov.b64 ua, {$4, $5}; mov.b64 ub, {$6, $7};\n"
            "  mov.b64 ra, {rf0, rf1}; mov.b64 rb, {rf2, rf3};\n"
            "  mov.b64 rr, {$10, $10}; mov.b64 rr2, {$11, $11}; mov.b64 pp, {$12, $12};\n"
            "  mul.rn.f32x2 t1a, xa, rr2; mul.rn.f32x2 t1b, xb, rr2;\n"
            "  mul.rn.f32x2 t2a, t1a, pp; mul.rn.f32x2 t2b, t1b, pp;\n"
            "  sub.rn.f32x2 da, ua, t2a; sub.rn.f32x2 db, ub, t2b;\n"
            "  mul.rn.f32x2 dxa, rr, da; mul.rn.f32x2 dxb, rr, db;\n"
            "  add.rn.f32x2 fa, dxa, ra; add.rn.f32x2 fb, dxb, rb;\n"
            "  mov.b64 {d0, d1}, fa; mov.b64 {d2, d3}, fb;\n"
            "  cvt.rn.bf16x2.f32 $0, d1, d0; cvt.rn.bf16x2.f32 $1, d3, d2;\n"
            "}"
        )
        res = llvm.inline_asm(
            struct_ty,
            [Uint32(x01).ir_value(loc=loc, ip=ip), Uint32(x23).ir_value(loc=loc, ip=ip)]
            + [Float32(v).ir_value(loc=loc, ip=ip) for v in (u0, u1, u2, u3)]
            + [Uint32(res01).ir_value(loc=loc, ip=ip), Uint32(res23).ir_value(loc=loc, ip=ip)]
            + [Float32(v).ir_value(loc=loc, ip=ip) for v in (r, r2, proj)],
            asm,
            "=r,=r,r,r,f,f,f,f,r,r,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return (
            Uint32(llvm.extractvalue(Uint32.mlir_type, res, [0], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(Uint32.mlir_type, res, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _gr_bwd_rms_pass2_nores_f32x2(
        x01, x23, u0, u1, u2, u3, r, r2, proj, *, loc=None, ip=None
    ):
        struct_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 2)
        asm = (
            "{\n"
            "  .reg .b16 xh0, xh1, xh2, xh3;\n"
            "  .reg .f32 xf0, xf1, xf2, xf3, d0, d1, d2, d3;\n"
            "  .reg .b64 xa, xb, ua, ub, rr, rr2, pp, t1a, t1b, t2a, t2b, da, db, dxa, dxb;\n"
            "  mov.b32 {xh0, xh1}, $2; mov.b32 {xh2, xh3}, $3;\n"
            "  cvt.f32.bf16 xf0, xh0; cvt.f32.bf16 xf1, xh1; cvt.f32.bf16 xf2, xh2; cvt.f32.bf16 xf3, xh3;\n"
            "  mov.b64 xa, {xf0, xf1}; mov.b64 xb, {xf2, xf3};\n"
            "  mov.b64 ua, {$4, $5}; mov.b64 ub, {$6, $7};\n"
            "  mov.b64 rr, {$8, $8}; mov.b64 rr2, {$9, $9}; mov.b64 pp, {$10, $10};\n"
            "  mul.rn.f32x2 t1a, xa, rr2; mul.rn.f32x2 t1b, xb, rr2;\n"
            "  mul.rn.f32x2 t2a, t1a, pp; mul.rn.f32x2 t2b, t1b, pp;\n"
            "  sub.rn.f32x2 da, ua, t2a; sub.rn.f32x2 db, ub, t2b;\n"
            "  mul.rn.f32x2 dxa, rr, da; mul.rn.f32x2 dxb, rr, db;\n"
            "  mov.b64 {d0, d1}, dxa; mov.b64 {d2, d3}, dxb;\n"
            "  cvt.rn.bf16x2.f32 $0, d1, d0; cvt.rn.bf16x2.f32 $1, d3, d2;\n"
            "}"
        )
        res = llvm.inline_asm(
            struct_ty,
            [Uint32(x01).ir_value(loc=loc, ip=ip), Uint32(x23).ir_value(loc=loc, ip=ip)]
            + [Float32(v).ir_value(loc=loc, ip=ip) for v in (u0, u1, u2, u3, r, r2, proj)],
            asm,
            "=r,=r,r,r,f,f,f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return (
            Uint32(llvm.extractvalue(Uint32.mlir_type, res, [0], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(Uint32.mlir_type, res, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _gr_bwd_inj_4streams_f32x2(
        g0a, g0b, g1a, g1b, g2a, g2b, g3a, g3b, ba, bb, w0, w1, w2, w3, *, loc=None, ip=None
    ):
        struct_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 2 + [Float32.mlir_type] * 16)
        asm = (
            "{\n"
            "  .reg .b16 h<20>;\n"
            "  .reg .f32 f<20>, d0, d1, d2, d3;\n"
            "  .reg .b64 g0x, g0y, g1x, g1y, g2x, g2y, g3x, g3y, bx, by;\n"
            "  .reg .b64 ww0, ww1, ww2, ww3, t0x, t0y, t1x, t1y, t2x, t2y, t3x, t3y, sx, sy;\n"
            "  .reg .b64 p0x, p0y, p1x, p1y, p2x, p2y, p3x, p3y;\n"
            "  mov.b32 {h0, h1}, $18; mov.b32 {h2, h3}, $19;\n"
            "  mov.b32 {h4, h5}, $20; mov.b32 {h6, h7}, $21;\n"
            "  mov.b32 {h8, h9}, $22; mov.b32 {h10, h11}, $23;\n"
            "  mov.b32 {h12, h13}, $24; mov.b32 {h14, h15}, $25;\n"
            "  mov.b32 {h16, h17}, $26; mov.b32 {h18, h19}, $27;\n"
            "  cvt.f32.bf16 f0, h0; cvt.f32.bf16 f1, h1; cvt.f32.bf16 f2, h2; cvt.f32.bf16 f3, h3;\n"
            "  cvt.f32.bf16 f4, h4; cvt.f32.bf16 f5, h5; cvt.f32.bf16 f6, h6; cvt.f32.bf16 f7, h7;\n"
            "  cvt.f32.bf16 f8, h8; cvt.f32.bf16 f9, h9; cvt.f32.bf16 f10, h10; cvt.f32.bf16 f11, h11;\n"
            "  cvt.f32.bf16 f12, h12; cvt.f32.bf16 f13, h13; cvt.f32.bf16 f14, h14; cvt.f32.bf16 f15, h15;\n"
            "  cvt.f32.bf16 f16, h16; cvt.f32.bf16 f17, h17; cvt.f32.bf16 f18, h18; cvt.f32.bf16 f19, h19;\n"
            "  mov.b64 g0x, {f0, f1}; mov.b64 g0y, {f2, f3};\n"
            "  mov.b64 g1x, {f4, f5}; mov.b64 g1y, {f6, f7};\n"
            "  mov.b64 g2x, {f8, f9}; mov.b64 g2y, {f10, f11};\n"
            "  mov.b64 g3x, {f12, f13}; mov.b64 g3y, {f14, f15};\n"
            "  mov.b64 bx, {f16, f17}; mov.b64 by, {f18, f19};\n"
            "  mov.b64 ww0, {$28, $28}; mov.b64 ww1, {$29, $29}; mov.b64 ww2, {$30, $30}; mov.b64 ww3, {$31, $31};\n"
            "  mul.rn.f32x2 t0x, g0x, ww0; mul.rn.f32x2 t0y, g0y, ww0;\n"
            "  mul.rn.f32x2 t1x, g1x, ww1; mul.rn.f32x2 t1y, g1y, ww1;\n"
            "  mul.rn.f32x2 t2x, g2x, ww2; mul.rn.f32x2 t2y, g2y, ww2;\n"
            "  mul.rn.f32x2 t3x, g3x, ww3; mul.rn.f32x2 t3y, g3y, ww3;\n"
            "  add.rn.f32x2 sx, t0x, t1x; add.rn.f32x2 sy, t0y, t1y;\n"
            "  add.rn.f32x2 sx, sx, t2x; add.rn.f32x2 sy, sy, t2y;\n"
            "  add.rn.f32x2 sx, sx, t3x; add.rn.f32x2 sy, sy, t3y;\n"
            "  mov.b64 {d0, d1}, sx; mov.b64 {d2, d3}, sy;\n"
            "  cvt.rn.bf16x2.f32 $0, d1, d0; cvt.rn.bf16x2.f32 $1, d3, d2;\n"
            "  mul.rn.f32x2 p0x, g0x, bx; mul.rn.f32x2 p0y, g0y, by;\n"
            "  mul.rn.f32x2 p1x, g1x, bx; mul.rn.f32x2 p1y, g1y, by;\n"
            "  mul.rn.f32x2 p2x, g2x, bx; mul.rn.f32x2 p2y, g2y, by;\n"
            "  mul.rn.f32x2 p3x, g3x, bx; mul.rn.f32x2 p3y, g3y, by;\n"
            "  mov.b64 {$2, $3}, p0x; mov.b64 {$4, $5}, p0y;\n"
            "  mov.b64 {$6, $7}, p1x; mov.b64 {$8, $9}, p1y;\n"
            "  mov.b64 {$10, $11}, p2x; mov.b64 {$12, $13}, p2y;\n"
            "  mov.b64 {$14, $15}, p3x; mov.b64 {$16, $17}, p3y;\n"
            "}"
        )
        res = llvm.inline_asm(
            struct_ty,
            [
                Uint32(v).ir_value(loc=loc, ip=ip)
                for v in (g0a, g0b, g1a, g1b, g2a, g2b, g3a, g3b, ba, bb)
            ]
            + [Float32(v).ir_value(loc=loc, ip=ip) for v in (w0, w1, w2, w3)],
            asm,
            "=r,=r,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,r,r,r,r,r,r,r,r,r,r,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        q0 = Uint32(llvm.extractvalue(Uint32.mlir_type, res, [0], loc=loc, ip=ip))
        q1 = Uint32(llvm.extractvalue(Uint32.mlir_type, res, [1], loc=loc, ip=ip))
        ps = [
            Float32(llvm.extractvalue(Float32.mlir_type, res, [2 + i], loc=loc, ip=ip))
            for i in range(16)
        ]
        return (q0, q1), ps[0:4], ps[4:8], ps[8:12], ps[12:16]

    @dsl_user_op
    def _gr_bwd_st_v2_u32_dw(addr, f0, f1, f2, f3, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Float32(x).ir_value(loc=loc, ip=ip) for x in (f0, f1, f2, f3)],
            "{\n  .reg .b32 r0, r1;\n  cvt.rn.bf16x2.f32 r0, $2, $1;\n"
            "  cvt.rn.bf16x2.f32 r1, $4, $3;\n  st.global.v2.u32 [$0], {r0, r1};\n}",
            "l,f,f,f,f",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )

    class GrRmsBwd4CtaSm100:
        """4 independent 128-thread CTAs/group SM100 grouped RMSNorm backward (0-ULP vs Triton CHUNKSx512)."""

        def __init__(
            self,
            *,
            has_res: bool,
            has_inj: bool,
            hidden_size: int = 2560,
            pairwise_f32x2: bool = False,
        ):
            assert hidden_size in _SUPPORTED_GR_HIDDEN_SIZES
            self.has_res = has_res
            self.has_inj = has_inj
            self.hidden_size = int(hidden_size)
            self.pairwise_f32x2 = bool(pairwise_f32x2)
            self.chunks = self.hidden_size // 512
            self.hyper_size = self.hidden_size * 4
            self.stream_bytes = self.hidden_size * 2
            self.hyper_bytes = self.hyper_size * 2

        @cute.jit
        def __call__(
            self, mX, mG, mW, mRstd, mRes, mDinj, mWinj, mDX, mPartial, groups: Int32, stream
        ):
            self.kernel(
                mX, mG, mW, mRstd, mRes, mDinj, mWinj, mDX, mPartial, groups
            ).launch(
                grid=(groups, 4, 1),
                block=(128, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(self, mX, mG, mW, mRstd, mRes, mDinj, mWinj, mDX, mPartial, groups: Int32):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, bidy, _ = cute.arch.block_idx()
            warp_id = tidx >> 5
            lane = tidx & 31

            smem = cutlass.utils.SmemAllocator()
            s_red = smem.allocate_tensor(Float32, cute.make_layout((8,)))
            s_w = smem.allocate_tensor(Uint32, cute.make_layout((self.hidden_size // 2,)))
            s_w_u32 = Uint32(s_w.iterator.toint())
            if const_expr(self.has_inj):
                s_winj = smem.allocate_tensor(Uint32, cute.make_layout((2 * self.hidden_size,)))
                s_winj_u32 = Uint32(s_winj.iterator.toint())

            m_rows = Int64(cute.size(mX, mode=[0]))
            num_ctas = Int64(groups)
            pid = Int64(bidx)
            stream_id = Int64(bidy)
            s_base_bytes = stream_id * Int64(self.stream_bytes)
            col_bytes = Int64(tidx * 8)

            cute.arch.griddepcontrol_wait()
            w_base_g = mW.iterator.toint() + s_base_bytes + col_bytes
            sw_base = s_w_u32 + Uint32(tidx * 8)
            for ck in cutlass.range_constexpr(self.chunks):
                r0, r1 = _gr_bwd_ld_v2_u32_nc(w_base_g + Int64(ck * 1024))
                _gr_bwd_st_shared_v2_u32(sw_base + Uint32(ck * 1024), r0, r1)

            if const_expr(self.has_inj):
                winj_base_g = mWinj.iterator.toint() + s_base_bytes + col_bytes
                swi_base = s_winj_u32 + Uint32(tidx * 8)
                for j in cutlass.range_constexpr(4):
                    for ck in cutlass.range_constexpr(self.chunks):
                        r0, r1 = _gr_bwd_ld_v2_u32_nc(
                            winj_base_g + Int64(j * self.hyper_bytes + ck * 1024)
                        )
                        _gr_bwd_st_shared_v2_u32(
                            swi_base + Uint32(j * self.stream_bytes + ck * 1024), r0, r1
                        )

            dw = [[Float32(0.0) for _ in range(4)] for _ in range(self.chunks)]
            inv_d = Float32(1.0 / float(self.hidden_size))
            sx_bytes = Int64(mX.stride[0]) * Int64(2)
            sg_bytes = Int64(mG.stride[0]) * Int64(2)
            sres_bytes = Int64(mRes.stride[0]) * Int64(2)
            sdinj_bytes = Int64(mDinj.stride[0]) * Int64(2)

            row = pid
            iter_idx = Int32(0)
            while row < m_rows:
                xb = mX.iterator.toint() + row * sx_bytes + s_base_bytes + col_bytes
                gb = mG.iterator.toint() + row * sg_bytes + s_base_bytes + col_bytes
                xp = [_gr_bwd_ld_v2_u32_cs(xb + Int64(ck * 1024)) for ck in range(self.chunks)]
                gp = [_gr_bwd_ld_v2_u32_cs(gb + Int64(ck * 1024)) for ck in range(self.chunks)]
                if const_expr(self.has_res):
                    resb = mRes.iterator.toint() + row * sres_bytes + s_base_bytes + col_bytes
                    resp = [_gr_bwd_ld_v2_u32_cs(resb + Int64(ck * 1024)) for ck in range(self.chunks)]
                r = _gr_bwd_ld_f32_nc(
                    mRstd.iterator.toint() + (row * Int64(4) + stream_id) * Int64(4)
                )
                if const_expr(self.has_inj):
                    di01, di23 = _gr_bwd_ld_v2_u32_nc(mDinj.iterator.toint() + row * sdinj_bytes)
                    di = _gr_bwd_unpack_bf16x4(di01, di23)

                nxt = row + num_ctas
                if nxt < m_rows and (tidx & 15) == 0:
                    nxb = mX.iterator.toint() + nxt * sx_bytes + s_base_bytes + col_bytes
                    ngb = mG.iterator.toint() + nxt * sg_bytes + s_base_bytes + col_bytes
                    for ck in cutlass.range_constexpr(self.chunks):
                        _gr_bwd_prefetch_l2(nxb + Int64(ck * 1024))
                        _gr_bwd_prefetch_l2(ngb + Int64(ck * 1024))
                    if const_expr(self.has_res):
                        nrb = mRes.iterator.toint() + nxt * sres_bytes + s_base_bytes + col_bytes
                        for ck in cutlass.range_constexpr(self.chunks):
                            _gr_bwd_prefetch_l2(nrb + Int64(ck * 1024))

                sum_e = [Float32(0.0) for _ in range(4)]
                u_reg = [[Float32(0.0) for _ in range(4)] for _ in range(self.chunks)]
                for ck in cutlass.range_constexpr(self.chunks):
                    gv = _gr_bwd_unpack_bf16x4(gp[ck][0], gp[ck][1])
                    if const_expr(self.has_inj):
                        for j in cutlass.range_constexpr(4):
                            wi0, wi1 = _gr_bwd_ld_shared_v2_u32(
                                swi_base + Uint32(j * self.stream_bytes + ck * 1024)
                            )
                            gv = _gr_bwd_add_mul_bf16x4_f32x2(
                                gv[0], gv[1], gv[2], gv[3], di[j], wi0, wi1
                            )
                    wr0, wr1 = _gr_bwd_ld_shared_v2_u32(sw_base + Uint32(ck * 1024))
                    ndw, u4, ux4 = _gr_bwd_rms_pass1_f32x2(
                        xp[ck][0],
                        xp[ck][1],
                        gv[0],
                        gv[1],
                        gv[2],
                        gv[3],
                        wr0,
                        wr1,
                        r,
                        dw[ck][0],
                        dw[ck][1],
                        dw[ck][2],
                        dw[ck][3],
                    )
                    dw[ck][0], dw[ck][1], dw[ck][2], dw[ck][3] = (
                        ndw[0],
                        ndw[1],
                        ndw[2],
                        ndw[3],
                    )
                    u_reg[ck][0], u_reg[ck][1], u_reg[ck][2], u_reg[ck][3] = (
                        u4[0],
                        u4[1],
                        u4[2],
                        u4[3],
                    )
                    for e in cutlass.range_constexpr(4):
                        if const_expr(ck == 0):
                            sum_e[e] = ux4[e]
                        else:
                            sum_e[e] = add_rn(sum_e[e], ux4[e])

                # Exact Triton CHUNKSx512 nw=4 tl.sum reduction order
                if const_expr(self.pairwise_f32x2):
                    tsum = add_rn(add_rn(sum_e[0], sum_e[2]), add_rn(sum_e[1], sum_e[3]))
                else:
                    tsum = add_rn(add_rn(add_rn(sum_e[0], sum_e[1]), sum_e[2]), sum_e[3])
                tsum = add_rn(tsum, _gr_bwd_shfl_bfly_f32(tsum, Int32(16)))
                tsum = add_rn(tsum, _gr_bwd_shfl_bfly_f32(tsum, Int32(8)))
                tsum = add_rn(tsum, _gr_bwd_shfl_bfly_f32(tsum, Int32(4)))
                tsum = add_rn(tsum, _gr_bwd_shfl_bfly_f32(tsum, Int32(2)))
                tsum = add_rn(tsum, _gr_bwd_shfl_bfly_f32(tsum, Int32(1)))
                red_off = (iter_idx & Int32(1)) * Int32(4)
                if lane == 0:
                    s_red[red_off + warp_id] = tsum
                cute.arch.barrier()
                proj_sum = add_rn(
                    add_rn(s_red[red_off + Int32(0)], s_red[red_off + Int32(2)]),
                    add_rn(s_red[red_off + Int32(1)], s_red[red_off + Int32(3)]),
                )
                proj = mul_rn(proj_sum, inv_d)
                r2 = mul_rn(r, r)

                dxb = mDX.iterator.toint() + row * Int64(self.hyper_bytes) + s_base_bytes + col_bytes
                for ck in cutlass.range_constexpr(self.chunks):
                    if const_expr(self.has_res):
                        p0, p1 = _gr_bwd_rms_pass2_res_f32x2(
                            xp[ck][0],
                            xp[ck][1],
                            u_reg[ck][0],
                            u_reg[ck][1],
                            u_reg[ck][2],
                            u_reg[ck][3],
                            resp[ck][0],
                            resp[ck][1],
                            r,
                            r2,
                            proj,
                        )
                    else:
                        p0, p1 = _gr_bwd_rms_pass2_nores_f32x2(
                            xp[ck][0],
                            xp[ck][1],
                            u_reg[ck][0],
                            u_reg[ck][1],
                            u_reg[ck][2],
                            u_reg[ck][3],
                            r,
                            r2,
                            proj,
                        )
                    _gr_bwd_st_v2_u32_cs(dxb + Int64(ck * 1024), p0, p1)

                row = row + num_ctas
                iter_idx = iter_idx + Int32(1)

            part_base = (
                mPartial.iterator.toint()
                + ((stream_id * num_ctas + pid) * Int64(self.hidden_size) + Int64(tidx * 4)) * Int64(4)
            )
            for ck in cutlass.range_constexpr(self.chunks):
                _gr_bwd_st_v4_f32(
                    part_base + Int64(ck * 512 * 4),
                    dw[ck][0],
                    dw[ck][1],
                    dw[ck][2],
                    dw[ck][3],
                )
            cute.arch.griddepcontrol_launch_dependents()

    class GrInjectCombineBwdSm100:
        """128-thread/row CuTe PDL InjectCombine backward (0-ULP vs Triton)."""

        def __init__(self, *, hidden_size: int = 2560, pairwise_f32x2: bool = False):
            assert hidden_size in _SUPPORTED_GR_HIDDEN_SIZES
            self.hidden_size = int(hidden_size)
            self.pairwise_f32x2 = bool(pairwise_f32x2)
            self.chunks = self.hidden_size // 512
            self.stream_bytes = self.hidden_size * 2

        @cute.jit
        def __call__(self, mGO, mB, mW, mDB, mDW, stream):
            m_rows = cute.size(mGO, mode=[0])
            self.kernel(mGO, mB, mW, mDB, mDW).launch(
                grid=(m_rows, 1, 1),
                block=(128, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(self, mGO, mB, mW, mDB, mDW):
            tidx, _, _ = cute.arch.thread_idx()
            row = Int64(cute.arch.block_idx()[0])
            warp_id = tidx >> 5
            lane = tidx & 31

            smem = cutlass.utils.SmemAllocator()
            s_red = smem.allocate_tensor(Float32, cute.make_layout((16,)))

            sgo_b = Int64(mGO.stride[0]) * Int64(2)
            sb_b = Int64(mB.stride[0]) * Int64(2)
            sw_b = Int64(mW.stride[0]) * Int64(2)
            col_b = Int64(tidx * 8)
            sb = self.stream_bytes

            # Preload independent B and W before PDL wait on preceding RMSNorm backward
            w01, w23 = _gr_bwd_ld_v2_u32_nc(mW.iterator.toint() + row * sw_b)
            w = _gr_bwd_unpack_bf16x4(w01, w23)
            bb = mB.iterator.toint() + row * sb_b + col_b
            bp = [_gr_bwd_ld_v2_u32_cs(bb + Int64(ck * 1024)) for ck in range(self.chunks)]

            cute.arch.griddepcontrol_wait()

            gob = mGO.iterator.toint() + row * sgo_b + col_b
            dbb = mDB.iterator.toint() + row * Int64(sb) + col_b
            acc = [[Float32(0.0) for _ in range(4)] for _ in range(4)]

            for ck in cutlass.range_constexpr(self.chunks):
                off = Int64(ck * 1024)
                g0 = _gr_bwd_ld_v2_u32_cs(gob + off)
                g1 = _gr_bwd_ld_v2_u32_cs(gob + Int64(sb) + off)
                g2 = _gr_bwd_ld_v2_u32_cs(gob + Int64(2 * sb) + off)
                g3 = _gr_bwd_ld_v2_u32_cs(gob + Int64(3 * sb) + off)
                (q0, q1), p0, p1, p2, p3 = _gr_bwd_inj_4streams_f32x2(
                    g0[0],
                    g0[1],
                    g1[0],
                    g1[1],
                    g2[0],
                    g2[1],
                    g3[0],
                    g3[1],
                    bp[ck][0],
                    bp[ck][1],
                    w[0],
                    w[1],
                    w[2],
                    w[3],
                )
                _gr_bwd_st_v2_u32_cs(dbb + off, q0, q1)
                for e in cutlass.range_constexpr(4):
                    acc[0][e] = add_rn(acc[0][e], p0[e])
                    acc[1][e] = add_rn(acc[1][e], p1[e])
                    acc[2][e] = add_rn(acc[2][e], p2[e])
                    acc[3][e] = add_rn(acc[3][e], p3[e])

            for s in cutlass.range_constexpr(4):
                if const_expr(self.pairwise_f32x2):
                    ts = add_rn(add_rn(acc[s][0], acc[s][2]), add_rn(acc[s][1], acc[s][3]))
                else:
                    ts = add_rn(add_rn(add_rn(acc[s][0], acc[s][1]), acc[s][2]), acc[s][3])
                ts = add_rn(ts, _gr_bwd_shfl_bfly_f32(ts, Int32(16)))
                ts = add_rn(ts, _gr_bwd_shfl_bfly_f32(ts, Int32(8)))
                ts = add_rn(ts, _gr_bwd_shfl_bfly_f32(ts, Int32(4)))
                ts = add_rn(ts, _gr_bwd_shfl_bfly_f32(ts, Int32(2)))
                ts = add_rn(ts, _gr_bwd_shfl_bfly_f32(ts, Int32(1)))
                if lane == 0:
                    s_red[s * 4 + warp_id] = ts
            cute.arch.barrier()
            if tidx == 0:
                d0 = add_rn(add_rn(s_red[0], s_red[2]), add_rn(s_red[1], s_red[3]))
                d1 = add_rn(add_rn(s_red[4], s_red[6]), add_rn(s_red[5], s_red[7]))
                d2 = add_rn(add_rn(s_red[8], s_red[10]), add_rn(s_red[9], s_red[11]))
                d3 = add_rn(add_rn(s_red[12], s_red[14]), add_rn(s_red[13], s_red[15]))
                _gr_bwd_st_v2_u32_dw(mDW.iterator.toint() + row * Int64(8), d0, d1, d2, d3)
            cute.arch.griddepcontrol_launch_dependents()

    return GrRmsBwd4CtaSm100, GrInjectCombineBwdSm100


def _ensure_bwd_classes() -> tuple[type, type]:
    global _RMS_BWD_CLS, _INJ_BWD_CLS
    if _RMS_BWD_CLS is None or _INJ_BWD_CLS is None:
        _RMS_BWD_CLS, _INJ_BWD_CLS = _build_gr_bwd_sm100_classes()
    return _RMS_BWD_CLS, _INJ_BWD_CLS


def _get_rms_bwd_runner(
    has_res: bool,
    has_inj: bool,
    hidden_size: int = 2560,
    *,
    pairwise_f32x2: bool = False,
) -> Any:
    key = (bool(has_res), bool(has_inj), int(hidden_size), bool(pairwise_f32x2))
    runner = _RMS_BWD_RUNNERS.get(key)
    if runner is not None:
        return runner
    with _CUTE_LOCK:
        runner = _RMS_BWD_RUNNERS.get(key)
        if runner is not None:
            return runner

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            rms_cls, _ = _ensure_bwd_classes()
            bf16, f32 = cutlass.BFloat16, cutlass.Float32
            hyper_size = 4 * hidden_size
            m_sym, g_sym = cute.sym_int(), cute.sym_int()
            mX = cute.runtime.make_fake_tensor(
                bf16, (m_sym, hyper_size), stride=(cute.sym_int(divisibility=8), 1), assumed_align=16
            )
            mG = cute.runtime.make_fake_tensor(
                bf16, (m_sym, hyper_size), stride=(cute.sym_int(divisibility=8), 1), assumed_align=16
            )
            mW = cute.runtime.make_fake_compact_tensor(
                bf16, (hyper_size,), stride_order=(0,), assumed_align=16
            )
            mRstd = cute.runtime.make_fake_compact_tensor(
                f32, (m_sym, 4), stride_order=(1, 0), assumed_align=16
            )
            mRes = cute.runtime.make_fake_tensor(
                bf16, (m_sym, hyper_size), stride=(cute.sym_int(divisibility=8), 1), assumed_align=16
            )
            mDinj = cute.runtime.make_fake_tensor(
                bf16, (m_sym, 4), stride=(cute.sym_int(divisibility=4), 1), assumed_align=8
            )
            mWinj = cute.runtime.make_fake_compact_tensor(
                bf16, (4 * hyper_size,), stride_order=(0,), assumed_align=16
            )
            mDX = cute.runtime.make_fake_compact_tensor(
                bf16, (m_sym, hyper_size), stride_order=(1, 0), assumed_align=16
            )
            mPartial = cute.runtime.make_fake_compact_tensor(
                f32, (g_sym, hidden_size), stride_order=(1, 0), assumed_align=16
            )
            return cute.compile(
                rms_cls(
                    has_res=key[0],
                    has_inj=key[1],
                    hidden_size=hidden_size,
                    pairwise_f32x2=key[3],
                ),
                mX,
                mG,
                mW,
                mRstd,
                mRes,
                mDinj,
                mWinj,
                mDX,
                mPartial,
                cutlass.Int32(148),  # sm-count-ok: compile-time symbolic scalar placeholder (runtime passes arch.sm_count)
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )

        common_dir = Path(__file__).resolve().parents[2] / "common"
        aot_tag = (
            "qwen38_gr_rms_bwd_4cta_sm103_f32x2_v1"
            if key[3]
            else "qwen38_gr_rms_bwd_4cta_sm100_v2"
        )
        runner = load_or_compile_cute_aot(
            key_parts=(
                aot_tag,
                int(key[0]),
                int(key[1]),
                int(hidden_size),
            ),
            source_files=(Path(__file__), common_dir / "cute_ptx_math.py", common_dir / "cute_ptx_mem.py"),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _RMS_BWD_RUNNERS[key] = runner
        return runner


def _get_inj_bwd_runner(hidden_size: int = 2560, *, pairwise_f32x2: bool = False) -> Any:
    h = int(hidden_size)
    key = (h, bool(pairwise_f32x2))
    runner = _INJ_BWD_RUNNERS.get(key)
    if runner is not None:
        return runner
    with _CUTE_LOCK:
        runner = _INJ_BWD_RUNNERS.get(key)
        if runner is not None:
            return runner

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            _, inj_cls = _ensure_bwd_classes()
            bf16 = cutlass.BFloat16
            hyper_size = 4 * h
            m_sym = cute.sym_int()
            mGO = cute.runtime.make_fake_tensor(
                bf16, (m_sym, hyper_size), stride=(cute.sym_int(divisibility=8), 1), assumed_align=16
            )
            mB = cute.runtime.make_fake_tensor(
                bf16, (m_sym, h), stride=(cute.sym_int(divisibility=8), 1), assumed_align=16
            )
            mW = cute.runtime.make_fake_tensor(
                bf16, (m_sym, 4), stride=(cute.sym_int(divisibility=4), 1), assumed_align=8
            )
            mDB = cute.runtime.make_fake_compact_tensor(
                bf16, (m_sym, h), stride_order=(1, 0), assumed_align=16
            )
            mDW = cute.runtime.make_fake_compact_tensor(
                bf16, (m_sym, 4), stride_order=(1, 0), assumed_align=8
            )
            return cute.compile(
                inj_cls(hidden_size=h, pairwise_f32x2=key[1]),
                mGO,
                mB,
                mW,
                mDB,
                mDW,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )

        common_dir = Path(__file__).resolve().parents[2] / "common"
        aot_tag = "qwen38_gr_inj_bwd_pdl_sm103_f32x2_v1" if key[1] else "qwen38_gr_inj_bwd_pdl_sm100_v2"
        runner = load_or_compile_cute_aot(
            key_parts=(aot_tag, h),
            source_files=(Path(__file__), common_dir / "cute_ptx_math.py", common_dir / "cute_ptx_mem.py"),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _INJ_BWD_RUNNERS[key] = runner
        return runner


# ---------------------------------------------------------------------------
# Public Launchers (cache-hit-safe torch.cuda.set_device guards)
# ---------------------------------------------------------------------------


def _infer_hyper_hidden(tensor: torch.Tensor, fn_name: str) -> tuple[int, int]:
    hyper = int(tensor.shape[-1])
    if hyper not in _SUPPORTED_HYPER_SIZES:
        raise ValueError(
            f"{fn_name} requires hyper width in {sorted(_SUPPORTED_HYPER_SIZES)}, got {hyper}"
        )
    return hyper, hyper // QWEN38_GR_HC_COUNT


def gr_inject_combine_fwd(
    hyper_input: torch.Tensor,
    block_output: torch.Tensor,
    injection_weights: torch.Tensor,
) -> torch.Tensor:
    """0-ULP fused GR residual injection forward (contiguous-specialized Triton)."""
    orig_shape = hyper_input.shape
    hyper, hidden = _infer_hyper_hidden(hyper_input, "gr_inject_combine_fwd")
    r2 = hyper_input.reshape(-1, hyper)
    if r2.stride(1) != 1:
        r2 = r2.contiguous()
    b2 = block_output.reshape(-1, hidden)
    if b2.stride(1) != 1:
        b2 = b2.contiguous()
    w2 = injection_weights.reshape(-1, QWEN38_GR_HC_COUNT)
    if w2.stride(1) != 1:
        w2 = w2.contiguous()
    rows = r2.shape[0]
    out = torch.empty((rows, hyper), device=r2.device, dtype=torch.bfloat16)
    if rows > 0:
        block_c = 512
        with torch.cuda.device(r2.device):
            _gr_inject_combine_fwd_kernel[(rows * (hidden // block_c),)](
                r2,
                b2,
                w2,
                out,
                rows,
                r2.stride(0),
                b2.stride(0),
                w2.stride(0),
                BLOCK_C=block_c,
                HIDDEN=hidden,
                num_warps=4,
                num_stages=2,
                enable_fp_fusion=False,
            )
    return out.view(orig_shape)


def gr_inject_combine_norm_fwd(
    hyper_input: torch.Tensor,
    block_output: torch.Tensor,
    injection_weights: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    *,
    store_rstd: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fusion 1: Single-pass 0-ULP GR residual injection + next-sublayer 4-stream grouped RMSNorm."""
    orig_shape = hyper_input.shape
    hyper, hidden = _infer_hyper_hidden(hyper_input, "gr_inject_combine_norm_fwd")
    block_size = triton.next_power_of_2(hidden)
    r2 = hyper_input.reshape(-1, hyper)
    if r2.stride(1) != 1:
        r2 = r2.contiguous()
    b2 = block_output.reshape(-1, hidden)
    if b2.stride(1) != 1:
        b2 = b2.contiguous()
    w2 = injection_weights.reshape(-1, QWEN38_GR_HC_COUNT)
    if w2.stride(1) != 1:
        w2 = w2.contiguous()
    dev = r2.device
    wn = _as_bf16_contig(norm_weight.reshape(hyper), dev)
    rows = r2.shape[0]
    out_2d = torch.empty((rows, hyper), device=dev, dtype=torch.bfloat16)
    normed_2d = torch.empty((rows, hyper), device=dev, dtype=torch.bfloat16)
    rstd = (
        torch.empty((rows, QWEN38_GR_HC_COUNT), device=dev, dtype=torch.float32)
        if store_rstd
        else None
    )
    if rows > 0:
        rstd_arg = rstd if rstd is not None else normed_2d
        with torch.cuda.device(dev):
            _gr_inject_combine_norm_fwd_kernel[(rows * QWEN38_GR_HC_COUNT,)](
                r2,
                b2,
                w2,
                wn,
                out_2d,
                normed_2d,
                rstd_arg,
                rows,
                r2.stride(0),
                b2.stride(0),
                w2.stride(0),
                EPS=float(eps),
                STORE_RSTD=store_rstd,
                HIDDEN=hidden,
                BLOCK_SIZE=block_size,
                enable_fp_fusion=False,
                num_warps=4,
            )
    return out_2d.view(orig_shape), normed_2d, rstd


def gr_inject_combine_bwd_sm100(
    grad_out: torch.Tensor,
    block_output: torch.Tensor,
    injection_weights: torch.Tensor,
    *,
    need_db: bool,
    need_dw: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Fusion 3: SM100 CuTe PDL single-pass GR inject-combine backward (0-ULP vs Triton)."""
    if not need_db and not need_dw:
        return None, None
    b_shape = block_output.shape
    w_shape = injection_weights.shape
    hyper, hidden = _infer_hyper_hidden(grad_out, "gr_inject_combine_bwd_sm100")
    chunks = hidden // 512
    go2 = grad_out.reshape(-1, hyper)
    if go2.stride(1) != 1:
        go2 = go2.contiguous()
    b2 = block_output.reshape(-1, hidden)
    if b2.stride(1) != 1:
        b2 = b2.contiguous()
    w2 = injection_weights.reshape(-1, QWEN38_GR_HC_COUNT)
    if w2.stride(1) != 1:
        w2 = w2.contiguous()
    dev = go2.device
    rows = go2.shape[0]
    db = torch.empty(b_shape, device=dev, dtype=torch.bfloat16) if need_db else None
    dw = torch.empty(w_shape, device=dev, dtype=torch.bfloat16) if need_dw else None
    if rows == 0:
        return db, dw
    torch.cuda.set_device(dev)
    if (
        need_db
        and need_dw
        and is_sm100(dev)
        and go2.dtype is torch.bfloat16
        and b2.dtype is torch.bfloat16
        and w2.dtype is torch.bfloat16
        and (go2.data_ptr() & 15) == 0
        and (b2.data_ptr() & 15) == 0
        and (w2.data_ptr() & 7) == 0
        and (go2.stride(0) & 7) == 0
        and (b2.stride(0) & 7) == 0
        and (w2.stride(0) & 3) == 0
    ):
        sum_mode = resolve_sm103_triton_4elem_sum_mode(dev)
        if sum_mode != "triton":
            runner = _get_inj_bwd_runner(hidden, pairwise_f32x2=(sum_mode == "f32x2"))
            runner(go2, b2, w2, db.view(rows, hidden), dw.view(rows, QWEN38_GR_HC_COUNT))
            return db, dw
    db_ptr = b2 if db is None else db.view(rows, hidden)
    dw_ptr = w2 if dw is None else dw.view(rows, QWEN38_GR_HC_COUNT)
    _gr_inject_combine_bwd_kernel[(rows,)](
        go2,
        b2,
        w2,
        db_ptr,
        dw_ptr,
        rows,
        go2.stride(0),
        b2.stride(0),
        w2.stride(0),
        NEED_DB=need_db,
        NEED_DW=need_dw,
        CHUNKS=chunks,
        num_warps=4,
        num_stages=2,
    )
    return db, dw


_DUMMY_WINJ_BY_DEV: dict[tuple[int, int], torch.Tensor] = {}


def _get_dummy_winj_buf(device: torch.device, hyper_size: int = QWEN38_GR_HYPER_HIDDEN_SIZE) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, int(hyper_size))
    buf = _DUMMY_WINJ_BY_DEV.get(key)
    if buf is None or buf.device != device:
        buf = torch.empty(
            (QWEN38_GR_HC_COUNT * int(hyper_size),),
            device=device,
            dtype=torch.bfloat16,
        )
        _DUMMY_WINJ_BY_DEV[key] = buf
    return buf


def gr_grouped_rms_norm_bwd_add_res_sm100(
    hidden_states: torch.Tensor,
    grad_output: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    needs_input_grad: bool,
    needs_weight_grad: bool,
    rstd: torch.Tensor | None = None,
    grad_residual: torch.Tensor | None = None,
    d_inj_logits: torch.Tensor | None = None,
    w_inject: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Fusion 3: SM100 CuTe 4-CTA/group RMSNorm backward + residual/inject fusion (0-ULP vs Triton)."""
    need_dx = bool(needs_input_grad)
    need_dw = bool(needs_weight_grad)
    if not need_dx and not need_dw:
        return None, None
    orig_shape = hidden_states.shape
    hyper, hidden = _infer_hyper_hidden(hidden_states, "gr_grouped_rms_norm_bwd_add_res_sm100")
    chunks = hidden // 512
    rows = hidden_states.numel() // hyper
    if rows == 0:
        dx = torch.empty_like(hidden_states) if need_dx else None
        dw = torch.zeros_like(weight) if need_dw else None
        return dx, dw

    x2 = hidden_states.reshape(rows, hyper)
    if x2.stride(1) != 1:
        x2 = x2.contiguous()
    dev = x2.device
    torch.cuda.set_device(dev)

    g2 = grad_output.reshape(rows, hyper)
    if g2.stride(1) != 1:
        g2 = g2.contiguous()
    w_flat = _as_bf16_contig(weight.reshape(hyper), dev)

    has_res = need_dx and grad_residual is not None
    if has_res:
        res2 = grad_residual.reshape(rows, hyper)
        if res2.stride(1) != 1:
            res2 = res2.contiguous()
        res_stride = res2.stride(0)
    else:
        res2 = x2
        res_stride = x2.stride(0)

    has_inj = d_inj_logits is not None and w_inject is not None
    if has_inj:
        dinj2 = d_inj_logits.reshape(rows, QWEN38_GR_HC_COUNT)
        if dinj2.stride(1) != 1:
            dinj2 = dinj2.contiguous()
        dinj_stride = dinj2.stride(0)
        winj_flat = _as_bf16_contig(w_inject, dev).reshape(QWEN38_GR_HC_COUNT * hyper)
    else:
        dinj2 = x2
        dinj_stride = x2.stride(0)
        winj_flat = w_flat

    dx = torch.empty(orig_shape, device=dev, dtype=hidden_states.dtype) if need_dx else None
    dw = torch.empty_like(weight) if need_dw else None
    dx_ptr = x2 if dx is None else dx.view(rows, hyper)

    has_rstd = rstd is not None
    if has_rstd:
        rstd_2d = rstd.reshape(rows, QWEN38_GR_HC_COUNT)
        if not rstd_2d.is_contiguous():
            rstd_2d = rstd_2d.contiguous()
    else:
        rstd_2d = x2

    sm_count = _arch_sm_count(dev)
    max_groups = sm_count if need_dw else sm_count * 2
    groups = min(rows, max_groups)
    partial = (
        torch.empty(
            (QWEN38_GR_HC_COUNT * groups, hidden),
            device=dev,
            dtype=torch.float32,
        )
        if need_dw
        else dx_ptr
    )

    use_cute = (
        need_dx
        and need_dw
        and has_rstd
        and is_sm100(dev)
        and x2.dtype is torch.bfloat16
        and g2.dtype is torch.bfloat16
        and rstd_2d.dtype is torch.float32
        and (x2.data_ptr() & 15) == 0
        and (g2.data_ptr() & 15) == 0
        and (x2.stride(0) & 7) == 0
        and (g2.stride(0) & 7) == 0
        and (
            not has_res
            or (
                res2.dtype is torch.bfloat16
                and (res2.data_ptr() & 15) == 0
                and (res2.stride(0) & 7) == 0
            )
        )
        and (
            not has_inj
            or (
                dinj2.dtype is torch.bfloat16
                and (dinj2.data_ptr() & 7) == 0
                and (dinj2.stride(0) & 3) == 0
            )
        )
    )
    sum_mode = resolve_sm103_triton_4elem_sum_mode(dev) if use_cute else "triton"
    if use_cute and sum_mode != "triton":
        runner = _get_rms_bwd_runner(
            has_res, has_inj, hidden_size=hidden, pairwise_f32x2=(sum_mode == "f32x2")
        )
        # Provide valid dummy BF16 shapes for unused optional args so TVM-FFI schema matches.
        dinj_arg = dinj2 if has_inj else x2[:, :QWEN38_GR_HC_COUNT]
        winj_arg = winj_flat if has_inj else _get_dummy_winj_buf(dev, hyper)
        runner(x2, g2, w_flat, rstd_2d, res2, dinj_arg, winj_arg, dx_ptr, partial, groups)
    else:
        _qwen38_gr_grouped_rms_norm_bwd_add_5x512[(groups, QWEN38_GR_HC_COUNT)](
            x2,
            g2,
            w_flat,
            rstd_2d,
            res2,
            dinj2,
            winj_flat,
            dx_ptr,
            partial,
            rows,
            float(eps),
            x2.stride(0),
            g2.stride(0),
            res_stride,
            dinj_stride,
            HAS_RSTD=has_rstd,
            HAS_RES=has_res,
            HAS_INJ=has_inj,
            NEED_DX=need_dx,
            NEED_DW=need_dw,
            USE_PDL=need_dw,
            CHUNKS=chunks,
            num_warps=4,
            enable_fp_fusion=False,
            launch_pdl=need_dw,
        )
    if need_dw:
        block_c = 128
        _qwen38_gr_grouped_rms_norm_reduce_dw[
            (hidden // block_c, QWEN38_GR_HC_COUNT)
        ](
            partial,
            dw.view(hyper),
            groups,
            GROUP_SIZE=hidden,
            BLOCK_G=64,
            BLOCK_C=block_c,
            USE_PDL=True,
            num_warps=4,
            enable_fp_fusion=False,
            launch_pdl=True,
        )
    return dx, dw


__all__ = [
    "_gr_inject_combine_bwd_kernel",
    "_gr_inject_combine_fwd_kernel",
    "_gr_inject_combine_norm_fwd_kernel",
    "_qwen38_gr_grouped_rms_norm_bwd_add_5x512",
    "gr_grouped_rms_norm_bwd_add_res_sm100",
    "gr_inject_combine_bwd_sm100",
    "gr_inject_combine_fwd",
    "gr_inject_combine_norm_fwd",
]
