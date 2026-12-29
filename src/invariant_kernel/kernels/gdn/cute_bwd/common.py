# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared SM100 CuTe DSL (tcgen05 + TMEM + TMA) helpers for GDN backward kernels."""

from __future__ import annotations

import cutlass
from cutlass._mlir.dialects import llvm
import cutlass.cute as cute
from cutlass.cutlass_dsl import dsl_user_op
import cutlass.cute.nvgpu.cpasync as cpasync
import cutlass.cute.nvgpu.tcgen05 as tcgen05
from cutlass.cute.typing import BFloat16, Float32, Int32, Int64
import torch

from ...common.arch import cute_compile_options
from ...common.cute_ptx_math import _ex2_ftz

_LOG2E = 1.4426950408889634
_EVICT_FIRST = 0x12F0000000000000
def _gdn_compile_opts() -> str:
    return cute_compile_options("--opt-level 3 --enable-tvm-ffi")


# Canonical SM100 tcgen05 BF16xBF16->FP32 instruction descriptors (CtaGroup.ONE, K=16)
_IDESC_KK_64x64 = 0x04100490
_IDESC_MN_64x64 = 0x04118490
_IDESC_KMN_64x128 = 0x04210490
_IDESC_KK_64x128 = 0x04200490
_IDESC_MN_64x128 = 0x04218490
_IDESC_MN_128x128 = 0x08218490

# Canonical SM100 SW128 SMEM descriptor base bits (bits 14..63; start_addr = (smem_ptr >> 4) & 0x3fff)
_DESC_K = 0x4000404000010000
_DESC_MN_64 = 0x4000404000000000
_DESC_MN_128_R64 = 0x4000404002000000
_DESC_MN_128_R128 = 0x4000404004000000

_OFFS_K64 = (0x0, 0x2, 0x4, 0x6)
_OFFS_K128_64 = (0x0, 0x2, 0x4, 0x6, 0x200, 0x202, 0x204, 0x206)
_OFFS_K128_128 = (0x0, 0x2, 0x4, 0x6, 0x400, 0x402, 0x404, 0x406)
_OFFS_MN64 = (0x0, 0x80, 0x100, 0x180)
_OFFS_MN128 = (0x0, 0x80, 0x100, 0x180, 0x200, 0x280, 0x300, 0x380)

_UMMA_LABEL_SEQ = 0


@dsl_user_op
def _tcgen05_mma_commit_ptx(
    tmem_col,
    smem_a_addr,
    smem_b_addr,
    mbar_addr,
    zero_smem_addr,
    idesc: int,
    base_a: int,
    base_b: int,
    offs_a: tuple[int, ...],
    offs_b: tuple[int, ...],
    zero_init: bool,
    *,
    loc=None,
    ip=None,
):
    """Single-elect.sync SM100 tcgen05 UMMA K-loop + commit (zero ptxas LICM UR spills)."""
    global _UMMA_LABEL_SEQ
    uid = _UMMA_LABEL_SEQ
    _UMMA_LABEL_SEQ += 1
    lbl = f"L_gdn_umma_{uid}"
    p0 = 0 if zero_init else 1
    mma_first = "  tcgen05.mma.cta_group::1.kind::f16 [$0], %d_a0, %d_b0, %r_id, {%r_z, %r_z, %r_z, %r_z}, %p_acc;"
    mma_next = "  tcgen05.mma.cta_group::1.kind::f16 [$0], %d_a, %d_b, %r_id, {%r_z, %r_z, %r_z, %r_z}, %p_acc;"
    lines = [
        "{",
        "  .reg .pred %p_el, %p_acc;",
        "  .reg .u32 %r_a, %r_b, %r_z, %r_id;",
        "  .reg .u64 %d_a0, %d_b0, %d_a, %d_b;",
        "  elect.sync _|%p_el, -1;",
        f"  @!%p_el bra {lbl};",
        "  ld.shared.u32 %r_z, [$4];",
        "  add.u32 %r_a, $1, %r_z;",
        "  shr.u32 %r_a, %r_a, 4;",
        "  and.b32 %r_a, %r_a, 16383;",
        "  cvt.u64.u32 %d_a0, %r_a;",
        f"  or.b64 %d_a0, %d_a0, {int(base_a)};",
        "  add.u32 %r_b, $2, %r_z;",
        "  shr.u32 %r_b, %r_b, 4;",
        "  and.b32 %r_b, %r_b, 16383;",
        "  cvt.u64.u32 %d_b0, %r_b;",
        f"  or.b64 %d_b0, %d_b0, {int(base_b)};",
        f"  mov.b32 %r_id, {int(idesc)};",
        f"  mov.pred %p_acc, {p0};",
        mma_first,
        "  mov.pred %p_acc, 1;",
    ]
    for oa, ob in zip(offs_a[1:], offs_b[1:]):
        lines.append(f"  add.u64 %d_a, %d_a0, {int(oa)};")
        lines.append(f"  add.u64 %d_b, %d_b0, {int(ob)};")
        lines.append(mma_next)
    lines.append("  tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$3];")
    lines.append(f"{lbl}:")
    lines.append("}")
    llvm.inline_asm(
        llvm.mlir_void_type() if hasattr(llvm, "mlir_void_type") else cutlass._mlir.ir.Type.parse("!llvm.void"),
        [
            Int32(tmem_col).ir_value(loc=loc, ip=ip),
            Int32(smem_a_addr).ir_value(loc=loc, ip=ip),
            Int32(smem_b_addr).ir_value(loc=loc, ip=ip),
            Int32(mbar_addr).ir_value(loc=loc, ip=ip),
            Int32(zero_smem_addr).ir_value(loc=loc, ip=ip),
        ],
        "\n".join(lines),
        "r,r,r,r,r",
        has_side_effects=True,
    )


@cute.jit
def _make_sw128_2d(rows: cutlass.Constexpr[int], cols: cutlass.Constexpr[int]):
    """Canonical row-major SW128 SMEM layout compatible with K-major and MN-major tcgen05 & TMA."""
    atom = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, BFloat16)
    return cute.tile_to_shape(atom, (rows, cols), order=(0, 1))


@cute.jit
def _make_sw128_3d(
    rows: cutlass.Constexpr[int],
    cols: cutlass.Constexpr[int],
    stages: cutlass.Constexpr[int],
):
    atom = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, BFloat16)
    return cute.tile_to_shape(atom, (rows, cols, stages), order=(0, 1, 2))


@cute.jit
def _tma_g2s_3d_at_row(
    tma_atom,
    m_tma,
    s_tile_2d,
    row_start: Int32,
    head_idx: Int32,
    mbar_ptr,
    evict_first: cutlass.Constexpr[bool] = True,
):
    """TMA G2S copy of a 2D (64, C) tile starting at arbitrary token row ``row_start``."""
    g_slice = m_tma[None, None, head_idx]
    g_shifted = cute.domain_offset((row_start, Int32(0)), g_slice)
    g_tile = cute.local_tile(g_shifted, (64, cute.size(s_tile_2d, mode=[1])), (0, 0))
    tQs, tQg = cpasync.tma_partition(
        tma_atom,
        0,
        cute.make_layout(1),
        cute.group_modes(s_tile_2d, 0, 2),
        cute.group_modes(g_tile, 0, 2),
    )
    if cutlass.const_expr(evict_first):
        cute.copy(tma_atom, tQg, tQs, tma_bar_ptr=mbar_ptr, cache_policy=Int64(_EVICT_FIRST))
    else:
        cute.copy(tma_atom, tQg, tQs, tma_bar_ptr=mbar_ptr)


@cute.jit
def _tma_s2g_3d_at_row(
    tma_atom,
    m_tma,
    s_tile_2d,
    row_start: Int32,
    head_idx: Int32,
    evict_first: cutlass.Constexpr[bool] = True,
):
    """TMA S2G store of a 2D (64, C) tile starting at arbitrary token row ``row_start``."""
    g_slice = m_tma[None, None, head_idx]
    g_shifted = cute.domain_offset((row_start, Int32(0)), g_slice)
    g_tile = cute.local_tile(g_shifted, (64, cute.size(s_tile_2d, mode=[1])), (0, 0))
    tSs, tSg = cpasync.tma_partition(
        tma_atom,
        0,
        cute.make_layout(1),
        cute.group_modes(s_tile_2d, 0, 2),
        cute.group_modes(g_tile, 0, 2),
    )
    if cutlass.const_expr(evict_first):
        cute.copy(tma_atom, tSs, tSg, cache_policy=Int64(_EVICT_FIRST))
    else:
        cute.copy(tma_atom, tSs, tSg)


@cute.jit
def _tma_g2s_h_tile(tma_atom, m_tma, s_tile_2d, chunk_idx: Int32, head_idx: Int32, mbar_ptr):
    """TMA G2S load of a (128, 128) BF16 state tile from ``h[chunk_idx, head_idx]``."""
    g_slice = m_tma[None, None, head_idx, chunk_idx]
    g_tile = cute.local_tile(g_slice, (128, 128), (0, 0))
    tQs, tQg = cpasync.tma_partition(
        tma_atom,
        0,
        cute.make_layout(1),
        cute.group_modes(s_tile_2d, 0, 2),
        cute.group_modes(g_tile, 0, 2),
    )
    cute.copy(tma_atom, tQg, tQs, tma_bar_ptr=mbar_ptr, cache_policy=Int64(_EVICT_FIRST))


@cute.jit
def _tma_s2g_h_tile(
    tma_atom,
    m_tma,
    s_tile_2d,
    chunk_idx: Int32,
    head_idx: Int32,
    evict_first: cutlass.Constexpr[bool] = True,
):
    """TMA S2G store of a (128, 128) BF16 state tile into ``h[chunk_idx, head_idx]``."""
    g_slice = m_tma[None, None, head_idx, chunk_idx]
    g_tile = cute.local_tile(g_slice, (128, 128), (0, 0))
    tSs, tSg = cpasync.tma_partition(
        tma_atom,
        0,
        cute.make_layout(1),
        cute.group_modes(s_tile_2d, 0, 2),
        cute.group_modes(g_tile, 0, 2),
    )
    if cutlass.const_expr(evict_first):
        cute.copy(tma_atom, tSs, tSg, cache_policy=Int64(_EVICT_FIRST))
    else:
        cute.copy(tma_atom, tSs, tSg)


@cute.jit
def _store_s128_from_regs(rS_L, rS_R, r8_bf, sH_2d, tidx_wg: Int32):
    """Vectorized 128-bit STS.128 write of [128, 128] FP32 registers as BF16 (only 4 temp regs)."""
    rL_2d = cute.make_tensor(rS_L.iterator, cute.make_layout((8, 8), stride=(1, 8)))
    rR_2d = cute.make_tensor(rS_R.iterator, cute.make_layout((8, 8), stride=(1, 8)))
    s_row = sH_2d[tidx_wg, None]
    s_tiled = cute.flat_divide(s_row, (8,))
    for k8 in cutlass.range_constexpr(8):
        r8_bf.store(rL_2d[None, k8].load().to(BFloat16))
        cute.autovec_copy(r8_bf, s_tiled[None, k8])
    for k8 in cutlass.range_constexpr(8):
        r8_bf.store(rR_2d[None, k8].load().to(BFloat16))
        cute.autovec_copy(r8_bf, s_tiled[None, 8 + k8])


@cute.jit
def _load_s128_dot_acc(rS_L, rS_R, r8_bf, sH_2d, tidx_wg: Int32) -> Float32:
    """Vectorized 128-bit LDS.128 + packed FFMA2 dot product of FP32 ``rS`` with BF16 ``sH``."""
    rL_2d = cute.make_tensor(rS_L.iterator, cute.make_layout((8, 8), stride=(1, 8)))
    rR_2d = cute.make_tensor(rS_R.iterator, cute.make_layout((8, 8), stride=(1, 8)))
    s_row = sH_2d[tidx_wg, None]
    s_tiled = cute.flat_divide(s_row, (8,))
    acc = (Float32(0.0), Float32(0.0))
    for k8 in cutlass.range_constexpr(8):
        cute.autovec_copy(s_tiled[None, k8], r8_bf)
        for j in cutlass.range_constexpr(0, 8, 2):
            acc = cute.arch.fma_packed_f32x2(
                (rL_2d[j, k8], rL_2d[j + 1, k8]),
                (Float32(r8_bf[j]), Float32(r8_bf[j + 1])),
                acc,
            )
    for k8 in cutlass.range_constexpr(8):
        cute.autovec_copy(s_tiled[None, 8 + k8], r8_bf)
        for j in cutlass.range_constexpr(0, 8, 2):
            acc = cute.arch.fma_packed_f32x2(
                (rR_2d[j, k8], rR_2d[j + 1, k8]),
                (Float32(r8_bf[j]), Float32(r8_bf[j + 1])),
                acc,
            )
    return acc[0] + acc[1]


@dsl_user_op
def _fence_proxy_async_global(*, loc=None, ip=None):
    """Order prior generic global stores (STG) before subsequent async-proxy TMA G2S reads."""
    void_t = (
        llvm.mlir_void_type()
        if hasattr(llvm, "mlir_void_type")
        else cutlass._mlir.ir.Type.parse("!llvm.void")
    )
    llvm.inline_asm(
        void_t,
        [],
        "fence.proxy.async.global;",
        "",
        has_side_effects=True,
    )


@dsl_user_op
def _ldmatrix_x4_sw128(base_addr, xor_imm: int, add_imm: int, *, loc=None, ip=None):
    """16x16 BF16 ldmatrix.x4 from a single SW128 base register (zero hoisted addr regs)."""
    i32_t = Int32.mlir_type
    ret_t = llvm.StructType.get_literal([i32_t, i32_t, i32_t, i32_t])
    lines = ["{", "  .reg .u32 %a;"]
    if xor_imm != 0 and add_imm != 0:
        lines.append(f"  xor.b32 %a, $4, {int(xor_imm)};")
        lines.append(f"  add.u32 %a, %a, {int(add_imm)};")
        addr_op = "%a"
    elif xor_imm != 0:
        lines.append(f"  xor.b32 %a, $4, {int(xor_imm)};")
        addr_op = "%a"
    elif add_imm != 0:
        lines.append(f"  add.u32 %a, $4, {int(add_imm)};")
        addr_op = "%a"
    else:
        addr_op = "$4"
    lines.append(f"  ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{$0, $1, $2, $3}}, [{addr_op}];")
    lines.append("}")
    res = llvm.inline_asm(
        ret_t,
        [Int32(base_addr).ir_value(loc=loc, ip=ip)],
        "\n".join(lines),
        "=r,=r,=r,=r,r",
        has_side_effects=True,
    )
    return (
        Int32(llvm.extractvalue(i32_t, res, [0])),
        Int32(llvm.extractvalue(i32_t, res, [1])),
        Int32(llvm.extractvalue(i32_t, res, [2])),
        Int32(llvm.extractvalue(i32_t, res, [3])),
    )


@dsl_user_op
def _ldmatrix_x4_trans_sw128(base_addr, add_imm: int, *, loc=None, ip=None):
    """16x16 BF16 ldmatrix.x4.trans from a single SW128 transpose base register."""
    i32_t = Int32.mlir_type
    ret_t = llvm.StructType.get_literal([i32_t, i32_t, i32_t, i32_t])
    lines = ["{", "  .reg .u32 %a;"]
    if add_imm != 0:
        lines.append(f"  add.u32 %a, $4, {int(add_imm)};")
        addr_op = "%a"
    else:
        addr_op = "$4"
    lines.append(
        f"  ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{$0, $1, $2, $3}}, [{addr_op}];"
    )
    lines.append("}")
    res = llvm.inline_asm(
        ret_t,
        [Int32(base_addr).ir_value(loc=loc, ip=ip)],
        "\n".join(lines),
        "=r,=r,=r,=r,r",
        has_side_effects=True,
    )
    return (
        Int32(llvm.extractvalue(i32_t, res, [0])),
        Int32(llvm.extractvalue(i32_t, res, [1])),
        Int32(llvm.extractvalue(i32_t, res, [2])),
        Int32(llvm.extractvalue(i32_t, res, [3])),
    )


@dsl_user_op
def _stmatrix_x4_sw128(base_addr, xor_imm: int, add_imm: int, r0, r1, r2, r3, *, loc=None, ip=None):
    """16x16 BF16 stmatrix.x4 to a single SW128 base register (zero hoisted addr regs)."""
    void_t = (
        llvm.mlir_void_type()
        if hasattr(llvm, "mlir_void_type")
        else cutlass._mlir.ir.Type.parse("!llvm.void")
    )
    lines = ["{", "  .reg .u32 %a;"]
    if xor_imm != 0 and add_imm != 0:
        lines.append(f"  xor.b32 %a, $0, {int(xor_imm)};")
        lines.append(f"  add.u32 %a, %a, {int(add_imm)};")
        addr_op = "%a"
    elif xor_imm != 0:
        lines.append(f"  xor.b32 %a, $0, {int(xor_imm)};")
        addr_op = "%a"
    elif add_imm != 0:
        lines.append(f"  add.u32 %a, $0, {int(add_imm)};")
        addr_op = "%a"
    else:
        addr_op = "$0"
    lines.append(
        f"  stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [{addr_op}], {{$1, $2, $3, $4}};"
    )
    lines.append("}")
    llvm.inline_asm(
        void_t,
        [
            Int32(base_addr).ir_value(loc=loc, ip=ip),
            Int32(r0).ir_value(loc=loc, ip=ip),
            Int32(r1).ir_value(loc=loc, ip=ip),
            Int32(r2).ir_value(loc=loc, ip=ip),
            Int32(r3).ir_value(loc=loc, ip=ip),
        ],
        "\n".join(lines),
        "r,r,r,r,r",
        has_side_effects=True,
    )


@cute.jit
def _ldsm_64x128_sw128(a0: Int32, tile_off: cutlass.Constexpr[int], rBf):
    """Load (64, 128) BF16 K_SW128 tile into Ld16x256b(16) fragment using 1 live base reg."""
    rU = cute.recast_tensor(rBf, Int32)
    for blk in cutlass.range_constexpr(2):
        blk_off = tile_off + blk * 8192
        for j in cutlass.range_constexpr(4):
            rep = blk * 8 + j * 2
            d0, d1, d2, d3 = _ldmatrix_x4_sw128(a0, j * 32, blk_off)
            rU[((0, 0, rep), 0), 0, 0] = d0
            rU[((0, 1, rep), 0), 0, 0] = d1
            rU[((0, 0, rep + 1), 0), 0, 0] = d2
            rU[((0, 1, rep + 1), 0), 0, 0] = d3


@cute.jit
def _stsm_64x128_sw128(a0: Int32, tile_off: cutlass.Constexpr[int], rBf):
    """Store Ld16x256b(16) BF16 fragment into (64, 128) K_SW128 tile using 1 live base reg."""
    rU = cute.recast_tensor(rBf, Int32)
    for blk in cutlass.range_constexpr(2):
        blk_off = tile_off + blk * 8192
        for j in cutlass.range_constexpr(4):
            rep = blk * 8 + j * 2
            _stmatrix_x4_sw128(
                a0,
                j * 32,
                blk_off,
                rU[((0, 0, rep), 0), 0, 0],
                rU[((0, 1, rep), 0), 0, 0],
                rU[((0, 0, rep + 1), 0), 0, 0],
                rU[((0, 1, rep + 1), 0), 0, 0],
            )


@cute.jit
def _ldsm_64x64_sw128(b0: Int32, tile_off: cutlass.Constexpr[int], rBf):
    """Load (64, 64) BF16 K_SW128 tile into Ld16x256b(8) fragment using 1 live base reg."""
    rU = cute.recast_tensor(rBf, Int32)
    for j in cutlass.range_constexpr(4):
        rep = j * 2
        d0, d1, d2, d3 = _ldmatrix_x4_sw128(b0, j * 32, tile_off)
        rU[((0, 0, rep), 0), 0, 0] = d0
        rU[((0, 1, rep), 0), 0, 0] = d1
        rU[((0, 0, rep + 1), 0), 0, 0] = d2
        rU[((0, 1, rep + 1), 0), 0, 0] = d3


@cute.jit
def _stsm_64x64_sw128(b0: Int32, tile_off: cutlass.Constexpr[int], rBf):
    """Store Ld16x256b(8) BF16 fragment into (64, 64) K_SW128 tile using 1 live base reg."""
    rU = cute.recast_tensor(rBf, Int32)
    for j in cutlass.range_constexpr(4):
        rep = j * 2
        _stmatrix_x4_sw128(
            b0,
            j * 32,
            tile_off,
            rU[((0, 0, rep), 0), 0, 0],
            rU[((0, 1, rep), 0), 0, 0],
            rU[((0, 0, rep + 1), 0), 0, 0],
            rU[((0, 1, rep + 1), 0), 0, 0],
        )


@cute.jit
def _ldsm_64x64_sw128_trans(b0_tr: Int32, tile_off: cutlass.Constexpr[int], rBf):
    """Load transposed (64, 64) BF16 K_SW128 tile into Ld16x256b(8) fragment using 1 base reg."""
    rU = cute.recast_tensor(rBf, Int32)
    for j in cutlass.range_constexpr(4):
        rep = j * 2
        d0, d1, d2, d3 = _ldmatrix_x4_trans_sw128(b0_tr, tile_off + j * 2048)
        rU[((0, 0, rep), 0), 0, 0] = d0
        rU[((0, 1, rep), 0), 0, 0] = d1
        rU[((0, 0, rep + 1), 0), 0, 0] = d2
        rU[((0, 1, rep + 1), 0), 0, 0] = d3


@cute.jit
def _add_bf16_to_f32_128_inplace(rDst, rBf):
    """In-place packed FADD2 rDst += Float32(rBf) on (64, 128) Ld16x256b fragments (0 temp regs)."""
    for rep in cutlass.range_constexpr(16):
        v00, v01 = cute.arch.add_packed_f32x2(
            (rDst[((0, 0, rep), 0), 0, 0], rDst[((1, 0, rep), 0), 0, 0]),
            (Float32(rBf[((0, 0, rep), 0), 0, 0]), Float32(rBf[((1, 0, rep), 0), 0, 0])),
        )
        v10, v11 = cute.arch.add_packed_f32x2(
            (rDst[((0, 1, rep), 0), 0, 0], rDst[((1, 1, rep), 0), 0, 0]),
            (Float32(rBf[((0, 1, rep), 0), 0, 0]), Float32(rBf[((1, 1, rep), 0), 0, 0])),
        )
        rDst[((0, 0, rep), 0), 0, 0] = v00
        rDst[((1, 0, rep), 0), 0, 0] = v01
        rDst[((0, 1, rep), 0), 0, 0] = v10
        rDst[((1, 1, rep), 0), 0, 0] = v11


@cute.jit
def _l2norm_bwd_128_to_bf16(rAcc, rXnBf, rs0: Float32, rs1: Float32, dot0: Float32, dot1: Float32):
    """In-place L2-norm backward: rXnBf <- BF16(rstd * (rAcc - xn * dot)) (0 temp regs)."""
    nd0 = (-dot0, -dot0)
    nd1 = (-dot1, -dot1)
    p0 = (rs0, rs0)
    p1 = (rs1, rs1)
    for rep in cutlass.range_constexpr(16):
        t00, t01 = cute.arch.fma_packed_f32x2(
            (Float32(rXnBf[((0, 0, rep), 0), 0, 0]), Float32(rXnBf[((1, 0, rep), 0), 0, 0])),
            nd0,
            (rAcc[((0, 0, rep), 0), 0, 0], rAcc[((1, 0, rep), 0), 0, 0]),
        )
        t10, t11 = cute.arch.fma_packed_f32x2(
            (Float32(rXnBf[((0, 1, rep), 0), 0, 0]), Float32(rXnBf[((1, 1, rep), 0), 0, 0])),
            nd1,
            (rAcc[((0, 1, rep), 0), 0, 0], rAcc[((1, 1, rep), 0), 0, 0]),
        )
        o00, o01 = cute.arch.mul_packed_f32x2((t00, t01), p0)
        o10, o11 = cute.arch.mul_packed_f32x2((t10, t11), p1)
        rXnBf[((0, 0, rep), 0), 0, 0] = BFloat16(o00)
        rXnBf[((1, 0, rep), 0), 0, 0] = BFloat16(o01)
        rXnBf[((0, 1, rep), 0), 0, 0] = BFloat16(o10)
        rXnBf[((1, 1, rep), 0), 0, 0] = BFloat16(o11)


@cute.jit
def _l2norm_bwd_128_inplace(rAcc, rXnBf, rs0: Float32, rs1: Float32, dot0: Float32, dot1: Float32):
    """In-place FP32 L2-norm backward: rAcc <- rstd * (rAcc - xn * dot) (0 temp regs)."""
    nd0 = (-dot0, -dot0)
    nd1 = (-dot1, -dot1)
    p0 = (rs0, rs0)
    p1 = (rs1, rs1)
    for rep in cutlass.range_constexpr(16):
        t00, t01 = cute.arch.fma_packed_f32x2(
            (Float32(rXnBf[((0, 0, rep), 0), 0, 0]), Float32(rXnBf[((1, 0, rep), 0), 0, 0])),
            nd0,
            (rAcc[((0, 0, rep), 0), 0, 0], rAcc[((1, 0, rep), 0), 0, 0]),
        )
        t10, t11 = cute.arch.fma_packed_f32x2(
            (Float32(rXnBf[((0, 1, rep), 0), 0, 0]), Float32(rXnBf[((1, 1, rep), 0), 0, 0])),
            nd1,
            (rAcc[((0, 1, rep), 0), 0, 0], rAcc[((1, 1, rep), 0), 0, 0]),
        )
        o00, o01 = cute.arch.mul_packed_f32x2((t00, t01), p0)
        o10, o11 = cute.arch.mul_packed_f32x2((t10, t11), p1)
        rAcc[((0, 0, rep), 0), 0, 0] = o00
        rAcc[((1, 0, rep), 0), 0, 0] = o01
        rAcc[((0, 1, rep), 0), 0, 0] = o10
        rAcc[((1, 1, rep), 0), 0, 0] = o11


@cute.jit
def _scale_rows_128_inplace(rX, s0: Float32, s1: Float32):
    """In-place packed FMUL2 row scaling on a (64, 128) FP32 Ld16x256b fragment (0 temp regs)."""
    p0 = (s0, s0)
    p1 = (s1, s1)
    for rep in cutlass.range_constexpr(16):
        v00, v01 = cute.arch.mul_packed_f32x2(
            (rX[((0, 0, rep), 0), 0, 0], rX[((1, 0, rep), 0), 0, 0]), p0
        )
        v10, v11 = cute.arch.mul_packed_f32x2(
            (rX[((0, 1, rep), 0), 0, 0], rX[((1, 1, rep), 0), 0, 0]), p1
        )
        rX[((0, 0, rep), 0), 0, 0] = v00
        rX[((1, 0, rep), 0), 0, 0] = v01
        rX[((0, 1, rep), 0), 0, 0] = v10
        rX[((1, 1, rep), 0), 0, 0] = v11


@cute.jit
def _scale_rows_64_inplace(rX, s0: Float32, s1: Float32):
    """In-place packed FMUL2 row scaling on a (64, 64) FP32 Ld16x256b fragment (0 temp regs)."""
    p0 = (s0, s0)
    p1 = (s1, s1)
    for rep in cutlass.range_constexpr(8):
        v00, v01 = cute.arch.mul_packed_f32x2(
            (rX[((0, 0, rep), 0), 0, 0], rX[((1, 0, rep), 0), 0, 0]), p0
        )
        v10, v11 = cute.arch.mul_packed_f32x2(
            (rX[((0, 1, rep), 0), 0, 0], rX[((1, 1, rep), 0), 0, 0]), p1
        )
        rX[((0, 0, rep), 0), 0, 0] = v00
        rX[((1, 0, rep), 0), 0, 0] = v01
        rX[((0, 1, rep), 0), 0, 0] = v10
        rX[((1, 1, rep), 0), 0, 0] = v11


@cute.jit
def _cvt_f32_to_bf16_frag(rSrc, rDst, num_rep: cutlass.Constexpr[int]):
    """In-place element-wise FP32 -> BF16 conversion on a (64, 8*num_rep) fragment (0 temp regs)."""
    for rep in cutlass.range_constexpr(num_rep):
        rDst[((0, 0, rep), 0), 0, 0] = BFloat16(rSrc[((0, 0, rep), 0), 0, 0])
        rDst[((1, 0, rep), 0), 0, 0] = BFloat16(rSrc[((1, 0, rep), 0), 0, 0])
        rDst[((0, 1, rep), 0), 0, 0] = BFloat16(rSrc[((0, 1, rep), 0), 0, 0])
        rDst[((1, 1, rep), 0), 0, 0] = BFloat16(rSrc[((1, 1, rep), 0), 0, 0])


@cute.jit
def _mul_64_inplace(rDst, rSrc):
    """In-place packed FMUL2 rDst *= rSrc on (64, 64) FP32 Ld16x256b fragments (0 temp regs)."""
    for rep in cutlass.range_constexpr(8):
        v00, v01 = cute.arch.mul_packed_f32x2(
            (rDst[((0, 0, rep), 0), 0, 0], rDst[((1, 0, rep), 0), 0, 0]),
            (rSrc[((0, 0, rep), 0), 0, 0], rSrc[((1, 0, rep), 0), 0, 0]),
        )
        v10, v11 = cute.arch.mul_packed_f32x2(
            (rDst[((0, 1, rep), 0), 0, 0], rDst[((1, 1, rep), 0), 0, 0]),
            (rSrc[((0, 1, rep), 0), 0, 0], rSrc[((1, 1, rep), 0), 0, 0]),
        )
        rDst[((0, 0, rep), 0), 0, 0] = v00
        rDst[((1, 0, rep), 0), 0, 0] = v01
        rDst[((0, 1, rep), 0), 0, 0] = v10
        rDst[((1, 1, rep), 0), 0, 0] = v11


@cute.jit
def _dot_row_sum_128_ff(rA, rB):
    """Packed FFMA2 row dot product sum(rA * rB, axis=1) on (64, 128) FP32 fragments."""
    s0 = (Float32(0.0), Float32(0.0))
    s1 = (Float32(0.0), Float32(0.0))
    for rep in cutlass.range_constexpr(16):
        s0 = cute.arch.fma_packed_f32x2(
            (rA[((0, 0, rep), 0), 0, 0], rA[((1, 0, rep), 0), 0, 0]),
            (rB[((0, 0, rep), 0), 0, 0], rB[((1, 0, rep), 0), 0, 0]),
            s0,
        )
        s1 = cute.arch.fma_packed_f32x2(
            (rA[((0, 1, rep), 0), 0, 0], rA[((1, 1, rep), 0), 0, 0]),
            (rB[((0, 1, rep), 0), 0, 0], rB[((1, 1, rep), 0), 0, 0]),
            s1,
        )
    r0 = s0[0] + s0[1]
    r1 = s1[0] + s1[1]
    r0 = r0 + cute.arch.shuffle_sync_bfly(r0, offset=1)
    r0 = r0 + cute.arch.shuffle_sync_bfly(r0, offset=2)
    r1 = r1 + cute.arch.shuffle_sync_bfly(r1, offset=1)
    r1 = r1 + cute.arch.shuffle_sync_bfly(r1, offset=2)
    return r0, r1


@cute.jit
def _dot_row_sum_128_fbf(rA, rBf):
    """Packed FFMA2 row dot product sum(rA * Float32(rBf), axis=1) on (64, 128) fragments."""
    s0 = (Float32(0.0), Float32(0.0))
    s1 = (Float32(0.0), Float32(0.0))
    for rep in cutlass.range_constexpr(16):
        s0 = cute.arch.fma_packed_f32x2(
            (rA[((0, 0, rep), 0), 0, 0], rA[((1, 0, rep), 0), 0, 0]),
            (Float32(rBf[((0, 0, rep), 0), 0, 0]), Float32(rBf[((1, 0, rep), 0), 0, 0])),
            s0,
        )
        s1 = cute.arch.fma_packed_f32x2(
            (rA[((0, 1, rep), 0), 0, 0], rA[((1, 1, rep), 0), 0, 0]),
            (Float32(rBf[((0, 1, rep), 0), 0, 0]), Float32(rBf[((1, 1, rep), 0), 0, 0])),
            s1,
        )
    r0 = s0[0] + s0[1]
    r1 = s1[0] + s1[1]
    r0 = r0 + cute.arch.shuffle_sync_bfly(r0, offset=1)
    r0 = r0 + cute.arch.shuffle_sync_bfly(r0, offset=2)
    r1 = r1 + cute.arch.shuffle_sync_bfly(r1, offset=1)
    r1 = r1 + cute.arch.shuffle_sync_bfly(r1, offset=2)
    return r0, r1


@cute.jit
def _row_sum_tmem_64(rM, num_rep: cutlass.Constexpr[int]):
    """Packed FADD2 row reduction on a (64, 8*num_rep) Ld16x256b TMEM fragment -> (sum_r0, sum_r1)."""
    s0 = (Float32(0.0), Float32(0.0))
    s1 = (Float32(0.0), Float32(0.0))
    for rep in cutlass.range_constexpr(num_rep):
        s0 = cute.arch.add_packed_f32x2(
            s0, (rM[((0, 0, rep), 0), 0, 0], rM[((1, 0, rep), 0), 0, 0])
        )
        s1 = cute.arch.add_packed_f32x2(
            s1, (rM[((0, 1, rep), 0), 0, 0], rM[((1, 1, rep), 0), 0, 0])
        )
    r0 = s0[0] + s0[1]
    r1 = s1[0] + s1[1]
    r0 = r0 + cute.arch.shuffle_sync_bfly(r0, offset=1)
    r0 = r0 + cute.arch.shuffle_sync_bfly(r0, offset=2)
    r1 = r1 + cute.arch.shuffle_sync_bfly(r1, offset=1)
    r1 = r1 + cute.arch.shuffle_sync_bfly(r1, offset=2)
    return r0, r1


@cute.jit
def _col_sum_smem_64(
    rM,
    sCol32,
    sColPart,
    tidx_wg: Int32,
    w_local: Int32,
    lane_idx: Int32,
    row0: Int32,
    row1: Int32,
):
    """Zero-SHFL bank-conflict-free column reduction on (64, 64) using [32, 64] FP32 scratch."""
    r8 = w_local * Int32(8) + (lane_idx >> Int32(2))
    c_base = (lane_idx & Int32(3)) * Int32(2)
    swz = (r8 & Int32(3)) * Int32(8)
    for rep in cutlass.range_constexpr(8):
        v0, v1 = cute.arch.add_packed_f32x2(
            (rM[((0, 0, rep), 0), 0, 0], rM[((1, 0, rep), 0), 0, 0]),
            (rM[((0, 1, rep), 0), 0, 0], rM[((1, 1, rep), 0), 0, 0]),
        )
        c_swz = (c_base + Int32(rep * 8)) ^ swz
        sCol32[r8, c_swz] = v0
        sCol32[r8, c_swz + Int32(1)] = v1
    cute.arch.barrier(barrier_id=4, number_of_threads=128)

    col_t = tidx_wg & Int32(63)
    half_t = tidx_wg >> Int32(6)
    r_start = half_t * Int32(16)
    acc = (Float32(0.0), Float32(0.0))
    for k in cutlass.range_constexpr(0, 16, 2):
        ra = r_start + Int32(k)
        rb = ra + Int32(1)
        ca = col_t ^ ((ra & Int32(3)) * Int32(8))
        cb = col_t ^ ((rb & Int32(3)) * Int32(8))
        acc = cute.arch.add_packed_f32x2(acc, (sCol32[ra, ca], sCol32[rb, cb]))
    sColPart[half_t, col_t] = acc[0] + acc[1]
    cute.arch.barrier(barrier_id=4, number_of_threads=128)

    cs0 = sColPart[Int32(0), row0] + sColPart[Int32(1), row0]
    cs1 = sColPart[Int32(0), row1] + sColPart[Int32(1), row1]
    cute.arch.barrier(barrier_id=4, number_of_threads=128)
    return cs0, cs1


@cute.jit
def _fill_g_mat_64(rG, sEpos, sEneg, sGcur, is_fast: Int32, row0: Int32, row1: Int32, c_base: Int32):
    """Fill (64, 64) Ld16x256b fragment with G[i, j] = (i >= j) ? exp(g[i] - g[j]) : 0 (FMUL2)."""
    if is_fast != Int32(0):
        ep0 = sEpos[row0]
        ep1 = sEpos[row1]
        for rep in cutlass.range_constexpr(8):
            col0 = c_base + Int32(rep * 8)
            col1 = col0 + Int32(1)
            en = (sEneg[col0], sEneg[col1])
            p00, p01 = cute.arch.mul_packed_f32x2((ep0, ep0), en)
            p10, p11 = cute.arch.mul_packed_f32x2((ep1, ep1), en)
            rG[((0, 0, rep), 0), 0, 0] = p00 if (row0 >= col0) else Float32(0.0)
            rG[((1, 0, rep), 0), 0, 0] = p01 if (row0 >= col1) else Float32(0.0)
            rG[((0, 1, rep), 0), 0, 0] = p10 if (row1 >= col0) else Float32(0.0)
            rG[((1, 1, rep), 0), 0, 0] = p11 if (row1 >= col1) else Float32(0.0)
    else:
        g0 = sGcur[row0]
        g1 = sGcur[row1]
        for rep in cutlass.range_constexpr(8):
            for c2 in cutlass.range_constexpr(2):
                col = c_base + Int32(c2 + rep * 8)
                gc = sGcur[col]
                rG[((c2, 0, rep), 0), 0, 0] = (
                    _ex2_ftz((g0 - gc) * Float32(_LOG2E)) if (row0 >= col) else Float32(0.0)
                )
                rG[((c2, 1, rep), 0), 0, 0] = (
                    _ex2_ftz((g1 - gc) * Float32(_LOG2E)) if (row1 >= col) else Float32(0.0)
                )


def _mark_3d_tma(t: torch.Tensor, align: int = 16):
    # t has shape [T, D, H] (from view [T, H, D].transpose(1, 2)), dynamic dim 0 = T
    return cute.runtime.from_dlpack(t, assumed_align=align).mark_layout_dynamic(leading_dim=1)


def _mark_3d_flat(t: torch.Tensor, align: int = 16):
    return cute.runtime.from_dlpack(t, assumed_align=align).mark_compact_shape_dynamic(
        mode=0, stride_order=(0, 1, 2)
    )


def _mark_3d_strided(t: torch.Tensor, align: int = 16):
    # Supports outer-strided mixed slices [T, H, D] (stride=(conv_d, D, 1)).
    return cute.runtime.from_dlpack(t, assumed_align=align).mark_layout_dynamic(leading_dim=2)


def _as_3d_heads(t: torch.Tensor, heads: int, dim: int) -> torch.Tensor:
    """Zero-copy [T, H, D] view accepting contiguous or outer-strided [T, H, D] / [1, T, H, D]."""
    if t.ndim == 3 and t.shape[1] == heads and t.shape[2] == dim:
        return t
    if t.ndim == 4 and t.shape[0] == 1 and t.shape[2] == heads and t.shape[3] == dim:
        return t.squeeze(0)
    return t.view(-1, heads, dim)


def _mark_4d_h_tma(t: torch.Tensor, align: int = 16):
    # t has shape [128, 128, H, n_chunks] (from [n_chunks, H, 128, 128].permute(2, 3, 1, 0))
    return cute.runtime.from_dlpack(t, assumed_align=align).mark_layout_dynamic(leading_dim=1)


def _mark_4d_h0(t: torch.Tensor, align: int = 16):
    return cute.runtime.from_dlpack(t, assumed_align=align).mark_compact_shape_dynamic(
        mode=0, stride_order=(0, 1, 2, 3)
    )


def _mark_2d(t: torch.Tensor, align: int = 4):
    return cute.runtime.from_dlpack(t, assumed_align=align).mark_compact_shape_dynamic(
        mode=0, stride_order=(0, 1)
    )


def _mark_1d(t: torch.Tensor, align: int = 4):
    return cute.runtime.from_dlpack(t, assumed_align=align).mark_compact_shape_dynamic(
        mode=0, stride_order=(0,)
    )


_H0_DUMMY_CACHE: dict[tuple[int, int], torch.Tensor] = {}


def _get_h0_dummy(device: torch.device, H: int) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, H)
    buf = _H0_DUMMY_CACHE.get(key)
    if buf is None:
        with torch.cuda.device(device):
            buf = torch.empty((1, H, 128, 128), dtype=torch.float32, device=device)
        if not torch.cuda.is_current_stream_capturing():
            _H0_DUMMY_CACHE[key] = buf
    return buf
