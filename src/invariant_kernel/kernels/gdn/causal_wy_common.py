# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared 0-ULP device math, swizzle, and inline-PTX helpers for SM100 Causal-WY GDN (C=64).

Every shared inline-PTX arithmetic/MMA/memory primitive already defined in
``kernels/common/cute_ptx_math.py`` and ``kernels/common/cute_ptx_mem.py`` is imported
directly rather than redefined. Only Causal-WY-specific PTX intrinsics live here.
"""

from __future__ import annotations

import math

import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.cpasync as cpasync
import cutlass.cute.nvgpu.tcgen05 as tcgen05
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cute.typing import BFloat16, Float32, Int32, Int64
from cutlass.cutlass_dsl import T, dsl_user_op

from ..common.cute_ptx_math import (
    _add_rn,
    _cvt_bf16_rn,
    _ex2_ftz,
    _fma_rn,
    _mul_rn,
    _nv_logf,
    _sub_rn,
    pack_bf16x2 as _pack_bf16x2,
)
from ..common.cute_ptx_mem import st_shared_u32 as _st_shared_u32
from .cute_bwd.common import (
    _EVICT_FIRST,
    _OFFS_K64,
    _OFFS_K128_64,
    _OFFS_K128_128,
    _OFFS_MN64,
)

# ---------------------------------------------------------------------------
# Frozen Causal-WY C=64 arithmetic constants
# ---------------------------------------------------------------------------
CAUSAL_WY_CHUNK: int = 64
CAUSAL_WY_HEAD_DIM: int = 128
_LOG2E_F32: float = 1.4426950408889634
_EPS_F32: float = 1.0e-6
_INV_SQRT_128: float = 1.0 / math.sqrt(128.0)

# tcgen05 descriptor offsets (in 16-byte units!) for C=64 (others shared with cute_bwd.common)
_OFFS_K128_32 = (0x0, 0x2, 0x4, 0x6, 0x100, 0x102, 0x104, 0x106)
_OFFS_MN64_SW64 = (0x0, 0x40, 0x80, 0xC0)

# SM100 tcgen05 BF16xBF16->FP32 descriptors for Stage 2 V-split (BV=64, BV=32)
_IDESC_KK_64x32: int = 0x04080490
_IDESC_MN_128x64: int = 0x08118490
_IDESC_MN_128x32: int = 0x08098490
_DESC_MN_32_SW64: int = 0x8000402000000000


# ---------------------------------------------------------------------------
# Causal-WY-specific inline-PTX intrinsics (no overlap with cute_ptx_math / cute_ptx_mem)
# ---------------------------------------------------------------------------
@dsl_user_op
def _div_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rsqrt_ftz(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [a.ir_value(loc=loc, ip=ip)],
            "rsqrt.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _neg_f32(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [a.ir_value(loc=loc, ip=ip)],
            "neg.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ballot_sync(pred: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [pred.ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; setp.ne.u32 p, $1, 0; vote.sync.ballot.b32 $0, p, 0xffffffff; }",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _popc(x: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [x.ir_value(loc=loc, ip=ip)],
            "popc.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fns(mask: Int32, offset: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [mask.ir_value(loc=loc, ip=ip), offset.ir_value(loc=loc, ip=ip)],
            "fns.b32 $0, $1, 0, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cp_async_cg_16(smem_addr: Int32, gmem_addr: Int64, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [smem_addr.ir_value(loc=loc, ip=ip), gmem_addr.ir_value(loc=loc, ip=ip)],
        "cp.async.cg.shared.global.L2::128B [$0], [$1], 16;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_cg_16_pred(
    smem_addr: Int32, gmem_addr: Int64, src_size: Int32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            smem_addr.ir_value(loc=loc, ip=ip),
            gmem_addr.ir_value(loc=loc, ip=ip),
            src_size.ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::128B [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_cs_v2_f32(gmem_addr: Int64, *, loc=None, ip=None):
    st = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [gmem_addr.ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v2.f32 {$0,$1}, [$2];",
        "=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), st, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), st, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_global_cs_v2_f32(
    gmem_addr: Int64, v0: Float32, v1: Float32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            gmem_addr.ir_value(loc=loc, ip=ip),
            v0.ir_value(loc=loc, ip=ip),
            v1.ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v2.f32 [$0], {$1,$2};",
        "l,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_v4_u32(
    smem_addr, v0, v1, v2, v3, *, loc=None, ip=None
) -> None:
    from cutlass.cute.typing import Uint32

    llvm.inline_asm(
        None,
        [
            Uint32(smem_addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.u32 [$0], {$1,$2,$3,$4};",
        "r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# Frozen 0-ULP scalar/warp primitives shared across Prefill and Decode
# ---------------------------------------------------------------------------
@cute.jit
def canonicalize_f32(x: Float32) -> Float32:
    """Canonicalize -0.0f -> +0.0f via IEEE-754 add.rn.f32(x, +0.0f)."""
    return _add_rn(x, Float32(0.0))


@cute.jit
def exp_decay(x: Float32) -> Float32:
    """Frozen 0-ULP exponential: ex2.approx.ftz.f32(mul.rn.f32(x, LOG2E))."""
    return _ex2_ftz(_mul_rn(x, Float32(_LOG2E_F32)))


@cute.jit
def compute_gate_and_beta(
    a_bf16: BFloat16,
    b_bf16: BFloat16,
    a_log_f32: Float32,
    dt_bias_f32: Float32,
) -> tuple[Float32, Float32]:
    """Frozen 0-ULP GDN gate g_t and sigmoid beta_t (shared bit-for-bit across P == D == F)."""
    av = _add_rn(Float32(a_bf16), dt_bias_f32)
    sp = av
    if av <= Float32(20.0):
        ex = exp_decay(av)
        sp = _nv_logf(_add_rn(Float32(1.0), ex))
    g_t = _mul_rn(_neg_f32(exp_decay(a_log_f32)), sp)
    eb = exp_decay(_neg_f32(Float32(b_bf16)))
    beta_t = _div_rn(Float32(1.0), _add_rn(Float32(1.0), eb))
    return g_t, beta_t


@cute.jit
def l2norm_warp_128_4elem(
    x0: Float32, x1: Float32, x2: Float32, x3: Float32, extra_scale: Float32
) -> tuple[BFloat16, BFloat16, BFloat16, BFloat16]:
    """Frozen 0-ULP warp-level 128-dim L2Norm (32 lanes x 4 elems, fixed 16->8->4->2->1 tree)."""
    sq01 = _add_rn(_mul_rn(x0, x0), _mul_rn(x1, x1))
    sq23 = _add_rn(_mul_rn(x2, x2), _mul_rn(x3, x3))
    ss = _add_rn(sq01, sq23)
    for off in (16, 8, 4, 2, 1):
        ss = _add_rn(ss, cute.arch.shuffle_sync_bfly(ss, offset=off, mask=-1, mask_and_clamp=31))
    inv = _mul_rn(_rsqrt_ftz(_add_rn(ss, Float32(_EPS_F32))), extra_scale)
    y0 = _cvt_bf16_rn(_mul_rn(x0, inv))
    y1 = _cvt_bf16_rn(_mul_rn(x1, inv))
    y2 = _cvt_bf16_rn(_mul_rn(x2, inv))
    y3 = _cvt_bf16_rn(_mul_rn(x3, inv))
    return y0, y1, y2, y3


# ---------------------------------------------------------------------------
# Swizzle address helpers (Decode v3.5s) and compact-dynamic DLPack markers
# ---------------------------------------------------------------------------
@cute.jit
def _sw128_8x128(base: Int32, row: Int32, col8: Int32) -> Int32:
    return base + (row << Int32(8)) + ((col8 ^ (row & Int32(7))) << Int32(4))


@cute.jit
def _sw128_64(base: Int32, row: Int32, col_el: Int32) -> Int32:
    bo = (row << Int32(7)) + (col_el << Int32(1))
    return base + (bo ^ ((row & Int32(7)) << Int32(4)))


@cute.jit
def _sw64_32(base: Int32, row: Int32, col8: Int32) -> Int32:
    return base + (row << Int32(6)) + ((col8 ^ (row & Int32(3))) << Int32(4))


def mark_compact_1d(t, align: int = 4):
    return from_dlpack(t, assumed_align=align).mark_compact_shape_dynamic(
        mode=0, stride_order=(0,)
    )


def mark_compact_2d(t, align: int = 16):
    return from_dlpack(t, assumed_align=align).mark_compact_shape_dynamic(
        mode=0, stride_order=(0, 1)
    )


def mark_compact_3d(t, align: int = 16):
    return from_dlpack(t, assumed_align=align).mark_compact_shape_dynamic(
        mode=0, stride_order=(0, 1, 2)
    )


def mark_compact_4d(t, align: int = 16):
    return from_dlpack(t, assumed_align=align).mark_compact_shape_dynamic(
        mode=0, stride_order=(0, 1, 2, 3)
    )


def mark_compact_5d(t, align: int = 16):
    return from_dlpack(t, assumed_align=align).mark_compact_shape_dynamic(
        mode=0, stride_order=(0, 1, 2, 3, 4)
    )


# ---------------------------------------------------------------------------
# Stage 2 V-split SM100 SMEM layouts (K_SW64), column-offset TMA, and transpose store
# ---------------------------------------------------------------------------
@cute.jit
def _make_sw64_2d(rows: cutlass.Constexpr[int], cols: cutlass.Constexpr[int]):
    """Row-major SW64 SMEM layout for 32-col BF16 (64 B/row) tiles on SM100."""
    atom = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW64, BFloat16)
    return cute.tile_to_shape(atom, (rows, cols), order=(0, 1))


@cute.jit
def _make_sw64_3d(
    rows: cutlass.Constexpr[int],
    cols: cutlass.Constexpr[int],
    stages: cutlass.Constexpr[int],
):
    atom = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW64, BFloat16)
    return cute.tile_to_shape(atom, (rows, cols, stages), order=(0, 1, 2))


@cute.jit
def _tma_g2s_3d_at_row_col(
    tma_atom,
    m_tma,
    s_tile_2d,
    row_start: Int32,
    col_start: Int32,
    head_idx: Int32,
    mbar_ptr,
    evict_first: cutlass.Constexpr[bool] = True,
):
    """TMA G2S copy of a 2D (64, BV) tile at ``(row_start, col_start, head_idx)``."""
    g_slice = m_tma[None, None, head_idx]
    g_shifted = cute.domain_offset((row_start, col_start), g_slice)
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
def _tma_s2g_3d_at_row_col(
    tma_atom,
    m_tma,
    s_tile_2d,
    row_start: Int32,
    col_start: Int32,
    head_idx: Int32,
):
    """TMA S2G store of a 2D (64, BV) tile at ``(row_start, col_start, head_idx)``."""
    g_slice = m_tma[None, None, head_idx]
    g_shifted = cute.domain_offset((row_start, col_start), g_slice)
    g_tile = cute.local_tile(g_shifted, (64, cute.size(s_tile_2d, mode=[1])), (0, 0))
    tSs, tSg = cpasync.tma_partition(
        tma_atom,
        0,
        cute.make_layout(1),
        cute.group_modes(s_tile_2d, 0, 2),
        cute.group_modes(g_tile, 0, 2),
    )
    cute.copy(tma_atom, tSs, tSg, cache_policy=Int64(_EVICT_FIRST))


@cute.jit
def _tma_s2g_h_tile_v(
    tma_atom,
    m_tma,
    s_tile_2d,
    chunk_idx: Int32,
    head_idx: Int32,
    v_start: Int32,
):
    """TMA S2G store of a (BV, 128) BF16 state tile into ``h[chunk_idx, head_idx, v_start:v_start+BV, :]``."""
    g_slice = m_tma[None, None, head_idx, chunk_idx]
    g_shifted = cute.domain_offset((v_start, Int32(0)), g_slice)
    g_tile = cute.local_tile(g_shifted, (cute.size(s_tile_2d, mode=[0]), 128), (0, 0))
    tSs, tSg = cpasync.tma_partition(
        tma_atom,
        0,
        cute.make_layout(1),
        cute.group_modes(s_tile_2d, 0, 2),
        cute.group_modes(g_tile, 0, 2),
    )
    cute.copy(tma_atom, tSs, tSg, cache_policy=Int64(_EVICT_FIRST))


def _make_pitched_e_fake(Hv: int):
    """Build fake tensor spec for pitched/paged FP32 recurrent state ``[rows, Hv, D, D]``."""
    return cute.runtime.make_fake_tensor(
        Float32,
        (cute.sym_int64(), Hv, CAUSAL_WY_HEAD_DIM, CAUSAL_WY_HEAD_DIM),
        (cute.sym_int64(divisibility=4), CAUSAL_WY_HEAD_DIM * CAUSAL_WY_HEAD_DIM, CAUSAL_WY_HEAD_DIM, 1),
        assumed_align=16,
    )


@cute.jit
def _store_sH_transposed_sw128(
    rS,
    p_H: Int32,
    tidx: Int32,
    BV: cutlass.Constexpr[int],
):
    """Bank-conflict-free transpose store of ``rS[k=tidx, v=0..BV-1]`` into ``sH[BV, 128]`` ``K_SW128``.

    Pairs ``(v0, v0 + 4)`` across adjacent even/odd lanes via 1 ``shfl.sync.bfly(1)`` so all
    32 lanes hit 32 distinct SMEM banks in a single ``st.shared.u32`` (0 bank conflicts).
    """
    k_half = tidx >> Int32(6)
    k_loc = tidx & Int32(63)
    k_pair_loc = k_loc & Int32(62)
    k_blk8 = k_pair_loc >> Int32(3)
    k_in8_bytes = (k_pair_loc & Int32(7)) << Int32(1)
    is_even = (tidx & Int32(1)) == Int32(0)
    half_base = p_H + k_half * Int32(BV * 128) + k_in8_bytes

    for v_grp in cutlass.range_constexpr(BV // 8):
        for v_in in cutlass.range_constexpr(4):
            v0 = v_grp * 8 + v_in
            v1 = v0 + 4
            s0 = rS[v0]
            s1 = rS[v1]
            send = s1 if is_even else s0
            peer = cute.arch.shuffle_sync_bfly(send, offset=1)
            lo = s0 if is_even else peer
            hi = peer if is_even else s1
            v_dst = Int32(v0) if is_even else Int32(v1)
            swz_chunk = k_blk8 ^ (v_dst & Int32(7))
            addr = half_base + (v_dst << Int32(7)) + (swz_chunk << Int32(4))
            _st_shared_u32(addr, _pack_bf16x2(lo, hi))
