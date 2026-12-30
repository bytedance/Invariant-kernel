# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Blackwell (SM100/SM103) CuTe DSL fast path for Gemma-4 selected scoring VJP.

Uses hardware ``tanh.approx.bf16x2`` + ``mul.rn.bf16x2`` (2x SFU throughput on
Blackwell) with FP32 ``ex2.approx.ftz.f32`` and cache-streaming ``st.global.cs``.
"""
from __future__ import annotations

import math
from pathlib import Path
import struct
import threading
from typing import Any

import torch

from ...common.arch import cute_arch_tag, cute_compile_options, is_sm100
from ...common.cute_aot_cache import load_or_compile_cute_aot

_VOCAB = 262_144
_VECS_PER_ROW = _VOCAB // 8  # 32768 uint4s (8 BF16 each)
_STATS_CTAS = 16
_STATS_TILE_VECS = _VECS_PER_ROW // _STATS_CTAS  # 2048
_WRITE_CTAS = 32
_WRITE_TILE_VECS = _VECS_PER_ROW // _WRITE_CTAS  # 1024
_THREADS = 256
_NWARPS = _THREADS // 32  # 8
_LOG2E_F32 = 1.4426950408889634
_SUPPRESS_COL0 = 258_880

_LOCK = threading.Lock()
_RUNNERS: dict[tuple[Any, ...], Any] = {}

try:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64, Uint32
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op

    from ...common import cute_ptx_math as _ptx_math
    from ...common import cute_ptx_mem as _ptx_mem
    from ...common.cute_ptx_mem import (
        ld_global_f32,
        ld_global_nc_u64,
        ld_global_s32,
        mapa_shared_cluster_u32,
        st_global_cs_v4_u32,
        st_global_u32,
    )

    _SmemAllocator = (
        getattr(getattr(cutlass, "memory", None), "SmemAllocator", None)
        or cutlass.utils.SmemAllocator
    )
    _HAS_CUTE = True
    _AOT_SOURCES: tuple[Path, ...] = (
        Path(__file__).resolve(),
        Path(_ptx_math.__file__).resolve(),
        Path(_ptx_mem.__file__).resolve(),
    )
except Exception:  # pragma: no cover - CPU / non-CuTe environments
    _HAS_CUTE = False
    _AOT_SOURCES = (Path(__file__).resolve(),)


def _f32_to_bf16_u16_rn(val: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    rounding = 0x7FFF + ((bits >> 16) & 1)
    return ((bits + rounding) >> 16) & 0xFFFF


def _pack_bf16x2(val: float) -> int:
    u = _f32_to_bf16_u16_rn(val)
    return (u << 16) | u


if _HAS_CUTE:

    from ...common.cute_ptx_mem import ld_global_evict_first_v4_u32 as _ld_global_evict_first_v4_u32

    @dsl_user_op
    def _ld_global_v8_ef_l2last(addr_i64, *, loc=None, ip=None):
        u32 = Uint32.mlir_type
        st = llvm.StructType.get_literal([u32] * 8)
        res = llvm.inline_asm(
            st,
            [Int64(addr_i64).ir_value(loc=loc, ip=ip)],
            "ld.global.L1::evict_first.L2::evict_last.v8.b32 {$0,$1,$2,$3,$4,$5,$6,$7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return tuple(Uint32(llvm.extractvalue(u32, res, [i], loc=loc, ip=ip)) for i in range(8))

    @cute.jit
    def _emit_fused_v8_vec(
        col_i: Int32,
        w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32,
        w4: Uint32, w5: Uint32, w6: Uint32, w7: Uint32,
        bo: Int64,
        o_row: Int64,
        y_val: Int32,
        gm_v: Float32,
        nld_v: Float32,
        cap_x2: Uint32,
        inv_t: Float32,
        inv_t_l2e: Float32,
        up: Float32,
        neg_up: Float32,
        nup_inv_t: Float32,
        has_cap: cutlass.Constexpr[bool],
    ):
        col0 = col_i * Int32(16)
        cy = (col0 <= y_val) and (y_val < col0 + Int32(16))
        has_sup = (col0 == Int32(_SUPPRESS_COL0)) or ((col0 + Int32(8)) == Int32(_SUPPRESS_COL0))
        o = [Uint32(0)] * 8
        if (not cy) and (not has_sup) and (gm_v > Float32(-math.inf)):
            if cutlass.const_expr(has_cap):
                for p, tk in enumerate((w0, w1, w2, w3, w4, w5, w6, w7)):
                    o[p] = _write_tv_bf16sq_f32ex2(tk, cap_x2, gm_v, inv_t_l2e, nld_v, nup_inv_t)
            else:
                for p, tk in enumerate((w0, w1, w2, w3, w4, w5, w6, w7)):
                    o[p] = _write_u_f32ex2(tk, gm_v, inv_t_l2e, nld_v, nup_inv_t)
        else:
            for p, tk in enumerate((w0, w1, w2, w3, w4, w5, w6, w7)):
                cc = col0 + Int32(p * 2)
                sl = (cc == Int32(_SUPPRESS_COL0)) or (cc == Int32(_SUPPRESS_COL0 + 4))
                if cutlass.const_expr(has_cap):
                    tvf0, tvf1 = _bf16x2_to_f32_pair(tk)
                    f0, f1 = _bf16x2_to_f32_pair(_mul_rn_bf16x2(tk, cap_x2))
                else:
                    f0, f1 = _bf16x2_to_f32_pair(tk)
                    tvf0 = Float32(0.0)
                    tvf1 = Float32(0.0)
                p0 = (
                    Float32(0.0)
                    if (sl or gm_v == Float32(-math.inf))
                    else _ex2_ftz(_fma_rn_f32(_sub_rn_f32(f0, gm_v), inv_t_l2e, nld_v))
                )
                p1 = (
                    Float32(0.0)
                    if (gm_v == Float32(-math.inf))
                    else _ex2_ftz(_fma_rn_f32(_sub_rn_f32(f1, gm_v), inv_t_l2e, nld_v))
                )
                g0 = p0 * neg_up
                g1 = p1 * neg_up
                if cc == y_val:
                    g0 = g0 + up
                if (cc + Int32(1)) == y_val:
                    g1 = g1 + up
                if cutlass.const_expr(has_cap):
                    d0 = (g0 * inv_t) * (Float32(1.0) - tvf0 * tvf0)
                    d1 = (g1 * inv_t) * (Float32(1.0) - tvf1 * tvf1)
                else:
                    d0 = g0 * inv_t
                    d1 = g1 * inv_t
                o[p] = _f32_pair_to_bf16x2(d0, d1)
        if cutlass.const_expr(has_cap):
            _st_global_v8_cs(o_row + bo, o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7])
        else:
            _st_global_v8_wt(o_row + bo, o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7])

    @dsl_user_op
    def _ld_global_v8_ef_l2normal(addr_i64, *, loc=None, ip=None):
        u32 = Uint32.mlir_type
        st = llvm.StructType.get_literal([u32] * 8)
        res = llvm.inline_asm(
            st,
            [Int64(addr_i64).ir_value(loc=loc, ip=ip)],
            "ld.global.L1::evict_first.L2::evict_normal.v8.b32 {$0,$1,$2,$3,$4,$5,$6,$7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return tuple(Uint32(llvm.extractvalue(u32, res, [i], loc=loc, ip=ip)) for i in range(8))

    @dsl_user_op
    def _ld_global_v8_ef_l2first(addr_i64, *, loc=None, ip=None):
        u32 = Uint32.mlir_type
        st = llvm.StructType.get_literal([u32] * 8)
        res = llvm.inline_asm(
            st,
            [Int64(addr_i64).ir_value(loc=loc, ip=ip)],
            "ld.global.L1::evict_first.L2::evict_first.v8.b32 {$0,$1,$2,$3,$4,$5,$6,$7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return tuple(Uint32(llvm.extractvalue(u32, res, [i], loc=loc, ip=ip)) for i in range(8))

    @dsl_user_op
    def _st_global_v8_wb_l2last(
        addr_i64,
        v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32,
        v4: Uint32, v5: Uint32, v6: Uint32, v7: Uint32,
        *, loc=None, ip=None,
    ):
        llvm.inline_asm(
            None,
            [
                Int64(addr_i64).ir_value(loc=loc, ip=ip),
                Uint32(v0).ir_value(loc=loc, ip=ip), Uint32(v1).ir_value(loc=loc, ip=ip),
                Uint32(v2).ir_value(loc=loc, ip=ip), Uint32(v3).ir_value(loc=loc, ip=ip),
                Uint32(v4).ir_value(loc=loc, ip=ip), Uint32(v5).ir_value(loc=loc, ip=ip),
                Uint32(v6).ir_value(loc=loc, ip=ip), Uint32(v7).ir_value(loc=loc, ip=ip),
            ],
            "st.global.wb.L2::evict_last.v8.b32 [$0], {$1,$2,$3,$4,$5,$6,$7,$8};",
            "l,r,r,r,r,r,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_global_v8_wt(
        addr_i64,
        v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32,
        v4: Uint32, v5: Uint32, v6: Uint32, v7: Uint32,
        *, loc=None, ip=None,
    ):
        llvm.inline_asm(
            None,
            [
                Int64(addr_i64).ir_value(loc=loc, ip=ip),
                Uint32(v0).ir_value(loc=loc, ip=ip), Uint32(v1).ir_value(loc=loc, ip=ip),
                Uint32(v2).ir_value(loc=loc, ip=ip), Uint32(v3).ir_value(loc=loc, ip=ip),
                Uint32(v4).ir_value(loc=loc, ip=ip), Uint32(v5).ir_value(loc=loc, ip=ip),
                Uint32(v6).ir_value(loc=loc, ip=ip), Uint32(v7).ir_value(loc=loc, ip=ip),
            ],
            "st.global.wt.v8.b32 [$0], {$1,$2,$3,$4,$5,$6,$7,$8};",
            "l,r,r,r,r,r,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_global_v8_cs(
        addr_i64,
        v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32,
        v4: Uint32, v5: Uint32, v6: Uint32, v7: Uint32,
        *, loc=None, ip=None,
    ):
        llvm.inline_asm(
            None,
            [
                Int64(addr_i64).ir_value(loc=loc, ip=ip),
                Uint32(v0).ir_value(loc=loc, ip=ip), Uint32(v1).ir_value(loc=loc, ip=ip),
                Uint32(v2).ir_value(loc=loc, ip=ip), Uint32(v3).ir_value(loc=loc, ip=ip),
                Uint32(v4).ir_value(loc=loc, ip=ip), Uint32(v5).ir_value(loc=loc, ip=ip),
                Uint32(v6).ir_value(loc=loc, ip=ip), Uint32(v7).ir_value(loc=loc, ip=ip),
            ],
            "st.global.cs.v8.b32 [$0], {$1,$2,$3,$4,$5,$6,$7,$8};",
            "l,r,r,r,r,r,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _ld_global_nc_v8_u32(addr_i64, *, loc=None, ip=None):
        u32 = Uint32.mlir_type
        st = llvm.StructType.get_literal([u32] * 8)
        res = llvm.inline_asm(
            st,
            [Int64(addr_i64).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.v8.u32 {$0,$1,$2,$3,$4,$5,$6,$7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return tuple(Uint32(llvm.extractvalue(u32, res, [i], loc=loc, ip=ip)) for i in range(8))

    @dsl_user_op
    def _st_shared_cluster_f32(addr_u32: Uint32, val: Float32, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [Uint32(addr_u32).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
            "st.shared::cluster.f32 [$0], $1;",
            "r,f",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )

    from ...common.cute_ptx_mem import st_shared_v4_u32 as _st_shared_v4_u32

    @dsl_user_op
    def _ld_shared_v4_u32(saddr: Int32, *, loc=None, ip=None):
        u32 = Uint32.mlir_type
        st = llvm.StructType.get_literal([u32] * 4)
        res = llvm.inline_asm(
            st,
            [Int32(saddr).ir_value(loc=loc, ip=ip)],
            "ld.shared.v4.u32 {$0,$1,$2,$3}, [$4];",
            "=r,=r,=r,=r,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return tuple(Uint32(llvm.extractvalue(u32, res, [i], loc=loc, ip=ip)) for i in range(4))

    @dsl_user_op
    def _max_bf16x2(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            llvm.inline_asm(
                Uint32.mlir_type,
                [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
                "max.bf16x2 $0, $1, $2;",
                "=r,r,r",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _sub_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                Float32.mlir_type,
                [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
                "sub.rn.f32 $0, $1, $2;",
                "=f,f,f",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _pass1_ex2_sum8_mraw(
        a0: Uint32,
        a1: Uint32,
        a2: Uint32,
        a3: Uint32,
        m_raw: Float32,
        inv_t_l2e: Float32,
        *,
        loc=None,
        ip=None,
    ) -> Float32:
        # Explicit sub.rn + mul.rn prevents FMA contraction at tiny temperatures so
        # f == m_raw yields exact 0.0 (no +0.5/-0.5 ULP ex2 overshoot or undershoot).
        asm = """{
            .reg .b32 lo, hi;
            .reg .f32 f0, f1, s0, s1, e0, e1, acc;
            mov.f32 acc, 0f00000000;
            shl.b32 lo, $1, 16; and.b32 hi, $1, 0xffff0000;
            mov.b32 f0, lo; mov.b32 f1, hi;
            sub.rn.f32 s0, f0, $5; sub.rn.f32 s1, f1, $5;
            mul.rn.f32 s0, s0, $6; mul.rn.f32 s1, s1, $6;
            ex2.approx.ftz.f32 e0, s0; ex2.approx.ftz.f32 e1, s1;
            add.f32 acc, acc, e0; add.f32 acc, acc, e1;
            shl.b32 lo, $2, 16; and.b32 hi, $2, 0xffff0000;
            mov.b32 f0, lo; mov.b32 f1, hi;
            sub.rn.f32 s0, f0, $5; sub.rn.f32 s1, f1, $5;
            mul.rn.f32 s0, s0, $6; mul.rn.f32 s1, s1, $6;
            ex2.approx.ftz.f32 e0, s0; ex2.approx.ftz.f32 e1, s1;
            add.f32 acc, acc, e0; add.f32 acc, acc, e1;
            shl.b32 lo, $3, 16; and.b32 hi, $3, 0xffff0000;
            mov.b32 f0, lo; mov.b32 f1, hi;
            sub.rn.f32 s0, f0, $5; sub.rn.f32 s1, f1, $5;
            mul.rn.f32 s0, s0, $6; mul.rn.f32 s1, s1, $6;
            ex2.approx.ftz.f32 e0, s0; ex2.approx.ftz.f32 e1, s1;
            add.f32 acc, acc, e0; add.f32 acc, acc, e1;
            shl.b32 lo, $4, 16; and.b32 hi, $4, 0xffff0000;
            mov.b32 f0, lo; mov.b32 f1, hi;
            sub.rn.f32 s0, f0, $5; sub.rn.f32 s1, f1, $5;
            mul.rn.f32 s0, s0, $6; mul.rn.f32 s1, s1, $6;
            ex2.approx.ftz.f32 e0, s0; ex2.approx.ftz.f32 e1, s1;
            add.f32 acc, acc, e0; add.f32 $0, acc, e1;
        }"""
        return Float32(
            llvm.inline_asm(
                Float32.mlir_type,
                [
                    Uint32(a0).ir_value(loc=loc, ip=ip),
                    Uint32(a1).ir_value(loc=loc, ip=ip),
                    Uint32(a2).ir_value(loc=loc, ip=ip),
                    Uint32(a3).ir_value(loc=loc, ip=ip),
                    Float32(m_raw).ir_value(loc=loc, ip=ip),
                    Float32(inv_t_l2e).ir_value(loc=loc, ip=ip),
                ],
                asm,
                "=f,r,r,r,r,f,f",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _write_tv_bf16sq_f32ex2(
        tv: Uint32,
        cap_x2: Uint32,
        m_raw: Float32,
        inv_t_l2e: Float32,
        neg_lg2_d: Float32,
        nup_inv_t: Float32,
        *,
        loc=None,
        ip=None,
    ) -> Uint32:
        # Subtract raw BF16 max before scaling so f == m_raw yields exact 0.0 (no
        # +0.5 ULP overflow or -0.5 ULP undershoot at small temperatures).
        asm = """{
            .reg .b32 c, lo, hi, sq, one, pb;
            .reg .f32 f0, f1, x0, x1, p0, p1;
            mul.rn.bf16x2 c, $1, $2;
            shl.b32 lo, c, 16;
            and.b32 hi, c, 0xffff0000;
            mov.b32 f0, lo; mov.b32 f1, hi;
            sub.rn.f32 x0, f0, $3; sub.rn.f32 x1, f1, $3;
            fma.rn.f32 x0, x0, $4, $5; fma.rn.f32 x1, x1, $4, $5;
            ex2.approx.ftz.f32 p0, x0;
            ex2.approx.ftz.f32 p1, x1;
            mul.f32 p0, p0, $6; mul.f32 p1, p1, $6;
            cvt.rn.bf16x2.f32 pb, p1, p0;
            mov.b32 one, 0x3F803F80;
            mul.rn.bf16x2 sq, $1, $1;
            sub.rn.bf16x2 sq, one, sq;
            mul.rn.bf16x2 $0, pb, sq;
        }"""
        return Uint32(
            llvm.inline_asm(
                Uint32.mlir_type,
                [
                    Uint32(tv).ir_value(loc=loc, ip=ip),
                    Uint32(cap_x2).ir_value(loc=loc, ip=ip),
                    Float32(m_raw).ir_value(loc=loc, ip=ip),
                    Float32(inv_t_l2e).ir_value(loc=loc, ip=ip),
                    Float32(neg_lg2_d).ir_value(loc=loc, ip=ip),
                    Float32(nup_inv_t).ir_value(loc=loc, ip=ip),
                ],
                asm,
                "=r,r,r,f,f,f,f",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _write_u_f32ex2(
        u: Uint32,
        m_raw: Float32,
        inv_t_l2e: Float32,
        neg_lg2_d: Float32,
        nup_inv_t: Float32,
        *,
        loc=None,
        ip=None,
    ) -> Uint32:
        asm = """{
            .reg .b32 lo, hi;
            .reg .f32 f0, f1, x0, x1, p0, p1;
            shl.b32 lo, $1, 16;
            and.b32 hi, $1, 0xffff0000;
            mov.b32 f0, lo; mov.b32 f1, hi;
            sub.rn.f32 x0, f0, $2; sub.rn.f32 x1, f1, $2;
            fma.rn.f32 x0, x0, $3, $4; fma.rn.f32 x1, x1, $3, $4;
            ex2.approx.ftz.f32 p0, x0;
            ex2.approx.ftz.f32 p1, x1;
            mul.f32 p0, p0, $5; mul.f32 p1, p1, $5;
            cvt.rn.bf16x2.f32 $0, p1, p0;
        }"""
        return Uint32(
            llvm.inline_asm(
                Uint32.mlir_type,
                [
                    Uint32(u).ir_value(loc=loc, ip=ip),
                    Float32(m_raw).ir_value(loc=loc, ip=ip),
                    Float32(inv_t_l2e).ir_value(loc=loc, ip=ip),
                    Float32(neg_lg2_d).ir_value(loc=loc, ip=ip),
                    Float32(nup_inv_t).ir_value(loc=loc, ip=ip),
                ],
                asm,
                "=r,r,f,f,f,f",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _st_global_f32(addr_i64, val: Float32, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [Int64(addr_i64).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
            "st.global.f32 [$0], $1;",
            "l,f",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _tanh_approx_bf16x2(x: Uint32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            llvm.inline_asm(
                Uint32.mlir_type,
                [Uint32(x).ir_value(loc=loc, ip=ip)],
                "tanh.approx.bf16x2 $0, $1;",
                "=r,r",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _mul_rn_bf16x2(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            llvm.inline_asm(
                Uint32.mlir_type,
                [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
                "mul.rn.bf16x2 $0, $1, $2;",
                "=r,r,r",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    from ...common.cute_ptx_math import _ex2_ftz

    @dsl_user_op
    def _lg2_approx(x: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                Float32.mlir_type,
                [Float32(x).ir_value(loc=loc, ip=ip)],
                "lg2.approx.f32 $0, $1;",
                "=f,f",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _rcp_rn_f32(x: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                Float32.mlir_type,
                [Float32(x).ir_value(loc=loc, ip=ip)],
                "rcp.rn.f32 $0, $1;",
                "=f,f",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _shfl_xor_f32(val: Float32, mask: Int32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                Float32.mlir_type,
                [Float32(val).ir_value(loc=loc, ip=ip), Int32(mask).ir_value(loc=loc, ip=ip)],
                "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                "=f,f,r",
                has_side_effects=True,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _bf16x2_to_f32_pair(u: Uint32, *, loc=None, ip=None):
        f32 = Float32.mlir_type
        st = llvm.StructType.get_literal([f32, f32])
        res = llvm.inline_asm(
            st,
            [Uint32(u).ir_value(loc=loc, ip=ip)],
            "{\n  .reg .u32 lo, hi;\n"
            "  shl.b32 lo, $2, 16;\n"
            "  and.b32 hi, $2, 0xffff0000;\n"
            "  mov.b32 $0, lo;\n"
            "  mov.b32 $1, hi;\n}",
            "=f,=f,r",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return Float32(llvm.extractvalue(f32, res, [0], loc=loc, ip=ip)), Float32(
            llvm.extractvalue(f32, res, [1], loc=loc, ip=ip)
        )

    @dsl_user_op
    def _f32_pair_to_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            llvm.inline_asm(
                Uint32.mlir_type,
                [Float32(hi).ir_value(loc=loc, ip=ip), Float32(lo).ir_value(loc=loc, ip=ip)],
                "cvt.rn.bf16x2.f32 $0, $1, $2;",
                "=r,f,f",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _fmax_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                Float32.mlir_type,
                [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
                "max.f32 $0, $1, $2;",
                "=f,f,f",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _fma_rn_f32(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                Float32.mlir_type,
                [
                    Float32(a).ir_value(loc=loc, ip=ip),
                    Float32(b).ir_value(loc=loc, ip=ip),
                    Float32(c).ir_value(loc=loc, ip=ip),
                ],
                "fma.rn.f32 $0, $1, $2, $3;",
                "=f,f,f,f",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    @cute.jit
    def _warp_max_f32(v: Float32) -> Float32:
        x = v
        x = _fmax_f32(x, _shfl_xor_f32(x, Int32(16)))
        x = _fmax_f32(x, _shfl_xor_f32(x, Int32(8)))
        x = _fmax_f32(x, _shfl_xor_f32(x, Int32(4)))
        x = _fmax_f32(x, _shfl_xor_f32(x, Int32(2)))
        x = _fmax_f32(x, _shfl_xor_f32(x, Int32(1)))
        return x

    @cute.jit
    def _warp_sum_f32(v: Float32) -> Float32:
        x = v
        x = x + _shfl_xor_f32(x, Int32(16))
        x = x + _shfl_xor_f32(x, Int32(8))
        x = x + _shfl_xor_f32(x, Int32(4))
        x = x + _shfl_xor_f32(x, Int32(2))
        x = x + _shfl_xor_f32(x, Int32(1))
        return x

    @cute.jit
    def _cap_pair_raw(
        u: Uint32,
        inv_cap_x2: Uint32,
        cap_x2: Uint32,
        has_cap: cutlass.Constexpr[bool],
        suppress_lo: bool,
    ) -> Uint32:
        if cutlass.const_expr(has_cap):
            c = _mul_rn_bf16x2(_tanh_approx_bf16x2(_mul_rn_bf16x2(u, inv_cap_x2)), cap_x2)
        else:
            c = u
        return ((c & Uint32(0xFFFF0000)) | Uint32(0xFF80)) if suppress_lo else c

    class _Gemma4ScoringStatsSm100:
        def __init__(self, has_cap: bool = True):
            self.has_cap = bool(has_cap)

        @cute.jit
        def __call__(
            self,
            mZ: cute.Tensor,
            mT: cute.Tensor,
            mPM: cute.Tensor,
            mPD: cute.Tensor,
            inv_cap_x2: Uint32,
            cap_x2: Uint32,
            rows: Int32,
            stream,
        ):
            self.kernel(mZ, mT, mPM, mPD, inv_cap_x2, cap_x2).launch(
                grid=(_STATS_CTAS, rows, 1),
                block=(_THREADS, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(self, mZ, mT, mPM, mPD, inv_cap_x2: Uint32, cap_x2: Uint32):
            tid_x = cute.arch.block_idx()[0]
            row = cute.arch.block_idx()[1]
            tidx = cute.arch.thread_idx()[0]
            lane = tidx & 31
            wid = tidx >> 5

            smem = _SmemAllocator()
            s_m = smem.allocate_tensor(Float32, cute.make_layout((_NWARPS,)))
            s_d = smem.allocate_tensor(Float32, cute.make_layout((_NWARPS,)))

            z_base = Int64(mZ.iterator.toint())
            t_base = Int64(mT.iterator.toint())
            pm_base = Int64(mPM.iterator.toint())
            pd_base = Int64(mPD.iterator.toint())

            t_val = ld_global_f32(t_base + Int64(row) * Int64(4))
            inv_t_l2e = _rcp_rn_f32(t_val) * Float32(_LOG2E_F32)
            tile_vec_off = Int64(row) * Int64(_VECS_PER_ROW) + Int64(tid_x) * Int64(
                _STATS_TILE_VECS
            )
            col_base = tid_x * (_STATS_TILE_VECS * 8)
            sup_cta = tid_x == Int32(_SUPPRESS_COL0 // (_STATS_TILE_VECS * 8))

            m_acc = Float32(-math.inf)
            d_acc = Float32(0.0)
            i = tidx
            while i < _STATS_TILE_VECS:
                addr = z_base + (tile_vec_off + Int64(i)) * Int64(16)
                u0, u1, u2, u3 = _ld_global_evict_first_v4_u32(addr)
                is_sup = sup_cta and ((col_base + i * 8) == _SUPPRESS_COL0)
                c0 = _cap_pair_raw(u0, inv_cap_x2, cap_x2, self.has_cap, is_sup)
                c1 = _cap_pair_raw(u1, inv_cap_x2, cap_x2, self.has_cap, False)
                c2 = _cap_pair_raw(u2, inv_cap_x2, cap_x2, self.has_cap, is_sup)
                c3 = _cap_pair_raw(u3, inv_cap_x2, cap_x2, self.has_cap, False)
                mb2 = _max_bf16x2(_max_bf16x2(c0, c1), _max_bf16x2(c2, c3))
                ml, mh = _bf16x2_to_f32_pair(mb2)
                bm = _fmax_f32(ml, mh)
                if bm > m_acc:
                    sc = (
                        Float32(0.0)
                        if m_acc == Float32(-math.inf)
                        else _ex2_ftz(_sub_rn_f32(m_acc, bm) * inv_t_l2e)
                    )
                    d_acc = d_acc * sc
                    m_acc = bm
                if m_acc > Float32(-math.inf):
                    d_acc = d_acc + _pass1_ex2_sum8_mraw(c0, c1, c2, c3, m_acc, inv_t_l2e)
                i = i + _THREADS

            wm = _warp_max_f32(m_acc)
            wsc = (
                Float32(0.0)
                if (m_acc == Float32(-math.inf) or wm == Float32(-math.inf))
                else _ex2_ftz(_sub_rn_f32(m_acc, wm) * inv_t_l2e)
            )
            wd = _warp_sum_f32(d_acc * wsc)
            if lane == 0:
                s_m[wid] = wm
                s_d[wid] = wd
            cute.arch.barrier()
            if wid == 0:
                bm = s_m[lane] if lane < _NWARPS else Float32(-math.inf)
                bd = s_d[lane] if lane < _NWARPS else Float32(0.0)
                gm = _warp_max_f32(bm)
                gsc = (
                    Float32(0.0)
                    if (bm == Float32(-math.inf) or gm == Float32(-math.inf))
                    else _ex2_ftz(_sub_rn_f32(bm, gm) * inv_t_l2e)
                )
                gd = _warp_sum_f32(bd * gsc)
                if lane == 0:
                    out_off = (Int64(row) * Int64(_STATS_CTAS) + Int64(tid_x)) * Int64(4)
                    _st_global_f32(pm_base + out_off, gm)
                    _st_global_f32(pd_base + out_off, gd)

    class _Gemma4ScoringFoldSm100:
        @cute.jit
        def __call__(
            self,
            mPM: cute.Tensor,
            mPD: cute.Tensor,
            mT: cute.Tensor,
            mST: cute.Tensor,
            mSTd: cute.Tensor,
            rows: Int32,
            stream,
        ):
            self.kernel(mPM, mPD, mT, mST, mSTd).launch(
                grid=(rows, 1, 1), block=(32, 1, 1), stream=stream
            )

        @cute.kernel
        def kernel(self, mPM, mPD, mT, mST, mSTd):
            row = cute.arch.block_idx()[0]
            lane = cute.arch.thread_idx()[0]
            pm_base = Int64(mPM.iterator.toint())
            pd_base = Int64(mPD.iterator.toint())
            t_base = Int64(mT.iterator.toint())
            st_base = Int64(mST.iterator.toint())
            std_base = Int64(mSTd.iterator.toint())
            inv_t_l2e = _rcp_rn_f32(ld_global_f32(t_base + Int64(row) * Int64(4))) * Float32(_LOG2E_F32)
            off = (Int64(row) * Int64(_STATS_CTAS) + Int64(lane)) * Int64(4)
            bm = ld_global_f32(pm_base + off) if lane < _STATS_CTAS else Float32(-math.inf)
            bd = ld_global_f32(pd_base + off) if lane < _STATS_CTAS else Float32(0.0)
            gm = _warp_max_f32(bm)
            gsc = (
                Float32(0.0)
                if (bm == Float32(-math.inf) or gm == Float32(-math.inf))
                else _ex2_ftz(_sub_rn_f32(bm, gm) * inv_t_l2e)
            )
            gd = _warp_sum_f32(bd * gsc)
            if lane == 0:
                _st_global_f32(st_base + Int64(row) * Int64(4), gm)
                _st_global_f32(
                    std_base + Int64(row) * Int64(4),
                    (Float32(0.0) - _lg2_approx(gd)) if gm > Float32(-math.inf) else Float32(0.0),
                )

    @cute.jit
    def _process_pair_write(
        u: Uint32,
        inv_cap_x2: Uint32,
        cap_x2: Uint32,
        inv_t: Float32,
        inv_t_l2e: Float32,
        m_raw: Float32,
        neg_lg2_d: Float32,
        up: Float32,
        neg_up: Float32,
        y_val: Int32,
        c0: Int32,
        has_cap: cutlass.Constexpr[bool],
        suppress_lo: bool,
        check_y: bool,
    ) -> Uint32:
        if cutlass.const_expr(has_cap):
            dm = _mul_rn_bf16x2(u, inv_cap_x2)
            tv = _tanh_approx_bf16x2(dm)
            c = _mul_rn_bf16x2(tv, cap_x2)
            tv0, tv1 = _bf16x2_to_f32_pair(tv)
            f0, f1 = _bf16x2_to_f32_pair(c)
        else:
            f0, f1 = _bf16x2_to_f32_pair(u)
            tv0 = Float32(0.0)
            tv1 = Float32(0.0)
        p0 = (
            Float32(0.0)
            if (suppress_lo or m_raw == Float32(-math.inf))
            else _ex2_ftz(_fma_rn_f32(_sub_rn_f32(f0, m_raw), inv_t_l2e, neg_lg2_d))
        )
        p1 = (
            Float32(0.0)
            if (m_raw == Float32(-math.inf))
            else _ex2_ftz(_fma_rn_f32(_sub_rn_f32(f1, m_raw), inv_t_l2e, neg_lg2_d))
        )
        g0 = p0 * neg_up
        g1 = p1 * neg_up
        if check_y:
            if c0 == y_val:
                g0 = g0 + up
            if (c0 + Int32(1)) == y_val:
                g1 = g1 + up
        if cutlass.const_expr(has_cap):
            d0 = (g0 * inv_t) * (Float32(1.0) - tv0 * tv0)
            d1 = (g1 * inv_t) * (Float32(1.0) - tv1 * tv1)
        else:
            d0 = g0 * inv_t
            d1 = g1 * inv_t
        return _f32_pair_to_bf16x2(d0, d1)

    class _Gemma4ScoringWriteSm100:
        def __init__(self, has_cap: bool = True, lbl_is_i64: bool = True):
            self.has_cap = bool(has_cap)
            self.lbl_is_i64 = bool(lbl_is_i64)

        @cute.jit
        def __call__(
            self,
            mZ: cute.Tensor,
            mST: cute.Tensor,
            mSTd: cute.Tensor,
            mY: cute.Tensor,
            mT: cute.Tensor,
            mG: cute.Tensor,
            mOut: cute.Tensor,
            inv_cap_x2: Uint32,
            cap_x2: Uint32,
            rows: Int32,
            stream,
        ):
            self.kernel(mZ, mST, mSTd, mY, mT, mG, mOut, inv_cap_x2, cap_x2).launch(
                grid=(_WRITE_CTAS, rows, 1),
                block=(_THREADS, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(self, mZ, mST, mSTd, mY, mT, mG, mOut, inv_cap_x2: Uint32, cap_x2: Uint32):
            tid_x = cute.arch.block_idx()[0]
            row = cute.arch.block_idx()[1]
            tidx = cute.arch.thread_idx()[0]

            z_base = Int64(mZ.iterator.toint())
            st_base = Int64(mST.iterator.toint())
            std_base = Int64(mSTd.iterator.toint())
            y_base = Int64(mY.iterator.toint())
            t_base = Int64(mT.iterator.toint())
            g_base = Int64(mG.iterator.toint())
            o_base = Int64(mOut.iterator.toint())

            t_val = ld_global_f32(t_base + Int64(row) * Int64(4))
            inv_t = _rcp_rn_f32(t_val)
            inv_t_l2e = inv_t * Float32(_LOG2E_F32)
            m_raw = ld_global_f32(st_base + Int64(row) * Int64(4))
            neg_lg2_d = ld_global_f32(std_base + Int64(row) * Int64(4))
            up = ld_global_f32(g_base + Int64(row) * Int64(4))
            neg_up = Float32(0.0) - up
            if cutlass.const_expr(self.lbl_is_i64):
                y_i64 = Int64(ld_global_nc_u64(y_base + Int64(row) * Int64(8)))
                y_val = (
                    Int32(y_i64)
                    if (y_i64 >= Int64(0) and y_i64 < Int64(_VOCAB))
                    else Int32(-1)
                )
            else:
                y_val = ld_global_s32(y_base + Int64(row) * Int64(4))

            tile_vec_off = Int64(row) * Int64(_VECS_PER_ROW) + Int64(tid_x) * Int64(
                _WRITE_TILE_VECS
            )
            col_base = tid_x * (_WRITE_TILE_VECS * 8)
            y_rel = y_val - col_base
            has_y = (y_rel >= Int32(0)) and (y_rel < Int32(_WRITE_TILE_VECS * 8))

            i = tidx
            while i < _WRITE_TILE_VECS:
                byte_off = (tile_vec_off + Int64(i)) * Int64(16)
                u0, u1, u2, u3 = _ld_global_evict_first_v4_u32(z_base + byte_off)
                col = col_base + i * 8
                is_sup = col == _SUPPRESS_COL0
                check_y = has_y and (i * 8 <= y_rel) and (y_rel < i * 8 + 8)
                o0 = _process_pair_write(
                    u0, inv_cap_x2, cap_x2, inv_t, inv_t_l2e, m_raw, neg_lg2_d, up, neg_up,
                    y_val, col, self.has_cap, is_sup, check_y,
                )
                o1 = _process_pair_write(
                    u1, inv_cap_x2, cap_x2, inv_t, inv_t_l2e, m_raw, neg_lg2_d, up, neg_up,
                    y_val, col + Int32(2), self.has_cap, False, check_y,
                )
                o2 = _process_pair_write(
                    u2, inv_cap_x2, cap_x2, inv_t, inv_t_l2e, m_raw, neg_lg2_d, up, neg_up,
                    y_val, col + Int32(4), self.has_cap, is_sup, check_y,
                )
                o3 = _process_pair_write(
                    u3, inv_cap_x2, cap_x2, inv_t, inv_t_l2e, m_raw, neg_lg2_d, up, neg_up,
                    y_val, col + Int32(6), self.has_cap, False, check_y,
                )
                st_global_cs_v4_u32(o_base + byte_off, o0, o1, o2, o3)
                i = i + _THREADS


    @dsl_user_op
    def _ld_global_nc_u32(addr_i64, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            llvm.inline_asm(
                Uint32.mlir_type,
                [Int64(addr_i64).ir_value(loc=loc, ip=ip)],
                "ld.global.nc.u32 $0, [$1];",
                "=r,l",
                has_side_effects=True,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _tmem_alloc_512(s_taddr_ptr: Int32, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [Int32(s_taddr_ptr).ir_value(loc=loc, ip=ip)],
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$0], 512;",
            "r",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @dsl_user_op
    def _tmem_relinquish(*, loc=None, ip=None):
        llvm.inline_asm(
            None, [],
            "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;",
            "",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @dsl_user_op
    def _tmem_dealloc_512(tmem_base: Uint32, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [Uint32(tmem_base).ir_value(loc=loc, ip=ip)],
            "tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, 512;",
            "r",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @dsl_user_op
    def _tmem_st_32x32b_x8(
        taddr: Uint32,
        r0: Uint32, r1: Uint32, r2: Uint32, r3: Uint32,
        r4: Uint32, r5: Uint32, r6: Uint32, r7: Uint32,
        *, loc=None, ip=None,
    ):
        llvm.inline_asm(
            None,
            [Uint32(taddr).ir_value(loc=loc, ip=ip)]
            + [Uint32(x).ir_value(loc=loc, ip=ip) for x in (r0, r1, r2, r3, r4, r5, r6, r7)],
            "tcgen05.st.sync.aligned.32x32b.x8.b32 [$0], {$1,$2,$3,$4,$5,$6,$7,$8};",
            "r,r,r,r,r,r,r,r,r",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @dsl_user_op
    def _tmem_wait_st(*, loc=None, ip=None):
        llvm.inline_asm(
            None, [], "tcgen05.wait::st.sync.aligned;", "",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @dsl_user_op
    def _tmem_ld_32x32b_x8(taddr: Uint32, *, loc=None, ip=None):
        st = llvm.inline_asm(
            llvm.StructType.get_literal([Uint32.mlir_type] * 8),
            [Uint32(taddr).ir_value(loc=loc, ip=ip)],
            "tcgen05.ld.sync.aligned.32x32b.x8.b32 {$0,$1,$2,$3,$4,$5,$6,$7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,r",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
        return tuple(
            Uint32(llvm.extractvalue(Uint32.mlir_type, st, [i], loc=loc, ip=ip)) for i in range(8)
        )

    @dsl_user_op
    def _tmem_wait_ld(*, loc=None, ip=None):
        llvm.inline_asm(
            None, [], "tcgen05.wait::ld.sync.aligned;", "",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @dsl_user_op
    def _p1_batch4_mfixed_cap_bf16(
        t0: Uint32, t1: Uint32, t2: Uint32, t3: Uint32,
        cap_il2: Float32, *, loc=None, ip=None,
    ):
        # Fixed origin m=0 for bounded tanh*cap (caller guards inv_t * cap <= 60).
        asm = """{
            .reg .b32 lo,hi,sq,one,pb;
            .reg .f32 f0,f1,x0,x1,e0,e1,e2,e3,e4,e5,e6,e7,a0,a1,a2,a3;
            shl.b32 lo,$5,16; and.b32 hi,$5,0xffff0000; mov.b32 f0,lo; mov.b32 f1,hi;
            mul.rn.f32 x0,f0,$9; mul.rn.f32 x1,f1,$9; ex2.approx.ftz.f32 e0,x0; ex2.approx.ftz.f32 e1,x1;
            shl.b32 lo,$6,16; and.b32 hi,$6,0xffff0000; mov.b32 f0,lo; mov.b32 f1,hi;
            mul.rn.f32 x0,f0,$9; mul.rn.f32 x1,f1,$9; ex2.approx.ftz.f32 e2,x0; ex2.approx.ftz.f32 e3,x1;
            shl.b32 lo,$7,16; and.b32 hi,$7,0xffff0000; mov.b32 f0,lo; mov.b32 f1,hi;
            mul.rn.f32 x0,f0,$9; mul.rn.f32 x1,f1,$9; ex2.approx.ftz.f32 e4,x0; ex2.approx.ftz.f32 e5,x1;
            shl.b32 lo,$8,16; and.b32 hi,$8,0xffff0000; mov.b32 f0,lo; mov.b32 f1,hi;
            mul.rn.f32 x0,f0,$9; mul.rn.f32 x1,f1,$9; ex2.approx.ftz.f32 e6,x0; ex2.approx.ftz.f32 e7,x1;
            mov.b32 one, 0x3F803F80;
            add.f32 a0,e0,e1; cvt.rn.bf16x2.f32 pb,e1,e0; mul.rn.bf16x2 sq,$5,$5; sub.rn.bf16x2 sq,one,sq; mul.rn.bf16x2 $0,pb,sq;
            add.f32 a1,e2,e3; cvt.rn.bf16x2.f32 pb,e3,e2; mul.rn.bf16x2 sq,$6,$6; sub.rn.bf16x2 sq,one,sq; mul.rn.bf16x2 $1,pb,sq;
            add.f32 a2,e4,e5; cvt.rn.bf16x2.f32 pb,e5,e4; mul.rn.bf16x2 sq,$7,$7; sub.rn.bf16x2 sq,one,sq; mul.rn.bf16x2 $2,pb,sq;
            add.f32 a3,e6,e7; cvt.rn.bf16x2.f32 pb,e7,e6; mul.rn.bf16x2 sq,$8,$8; sub.rn.bf16x2 sq,one,sq; mul.rn.bf16x2 $3,pb,sq;
            add.f32 a0,a0,a1; add.f32 a2,a2,a3; add.f32 $4,a0,a2;
        }"""
        u32 = Uint32.mlir_type
        f32 = Float32.mlir_type
        st = llvm.StructType.get_literal([u32, u32, u32, u32, f32])
        res = llvm.inline_asm(
            st,
            [Uint32(x).ir_value(loc=loc, ip=ip) for x in (t0, t1, t2, t3)]
            + [Float32(cap_il2).ir_value(loc=loc, ip=ip)],
            asm,
            "=r,=r,=r,=r,=f,r,r,r,r,f",
            has_side_effects=False, is_align_stack=False, loc=loc, ip=ip,
        )
        return tuple(
            Uint32(llvm.extractvalue(u32, res, [i], loc=loc, ip=ip)) for i in range(4)
        ) + (Float32(llvm.extractvalue(f32, res, [4], loc=loc, ip=ip)),)

    @dsl_user_op
    def _p1_batch4_cap_bf16(
        t0: Uint32, t1: Uint32, t2: Uint32, t3: Uint32,
        cap_x2: Uint32, m_it: Float32, il2: Float32,
        *, loc=None, ip=None,
    ):
        # Issue all 8 ex2.approx before cvt/(1-tv^2)/mul to hide SFU latency.
        asm = """{
            .reg .b32 c0,c1,c2,c3,lo,hi,sq,one,pb;
            .reg .f32 f0,f1,x0,x1,e0,e1,e2,e3,e4,e5,e6,e7,a0,a1,a2,a3;
            mul.rn.bf16x2 c0, $5, $9; mul.rn.bf16x2 c1, $6, $9;
            mul.rn.bf16x2 c2, $7, $9; mul.rn.bf16x2 c3, $8, $9;
            shl.b32 lo,c0,16; and.b32 hi,c0,0xffff0000; mov.b32 f0,lo; mov.b32 f1,hi;
            sub.rn.f32 x0,f0,$10; sub.rn.f32 x1,f1,$10; mul.rn.f32 x0,x0,$11; mul.rn.f32 x1,x1,$11;
            ex2.approx.ftz.f32 e0,x0; ex2.approx.ftz.f32 e1,x1;
            shl.b32 lo,c1,16; and.b32 hi,c1,0xffff0000; mov.b32 f0,lo; mov.b32 f1,hi;
            sub.rn.f32 x0,f0,$10; sub.rn.f32 x1,f1,$10; mul.rn.f32 x0,x0,$11; mul.rn.f32 x1,x1,$11;
            ex2.approx.ftz.f32 e2,x0; ex2.approx.ftz.f32 e3,x1;
            shl.b32 lo,c2,16; and.b32 hi,c2,0xffff0000; mov.b32 f0,lo; mov.b32 f1,hi;
            sub.rn.f32 x0,f0,$10; sub.rn.f32 x1,f1,$10; mul.rn.f32 x0,x0,$11; mul.rn.f32 x1,x1,$11;
            ex2.approx.ftz.f32 e4,x0; ex2.approx.ftz.f32 e5,x1;
            shl.b32 lo,c3,16; and.b32 hi,c3,0xffff0000; mov.b32 f0,lo; mov.b32 f1,hi;
            sub.rn.f32 x0,f0,$10; sub.rn.f32 x1,f1,$10; mul.rn.f32 x0,x0,$11; mul.rn.f32 x1,x1,$11;
            ex2.approx.ftz.f32 e6,x0; ex2.approx.ftz.f32 e7,x1;
            mov.b32 one, 0x3F803F80;
            add.f32 a0, e0, e1; cvt.rn.bf16x2.f32 pb, e1, e0; mul.rn.bf16x2 sq, $5, $5; sub.rn.bf16x2 sq, one, sq; mul.rn.bf16x2 $0, pb, sq;
            add.f32 a1, e2, e3; cvt.rn.bf16x2.f32 pb, e3, e2; mul.rn.bf16x2 sq, $6, $6; sub.rn.bf16x2 sq, one, sq; mul.rn.bf16x2 $1, pb, sq;
            add.f32 a2, e4, e5; cvt.rn.bf16x2.f32 pb, e5, e4; mul.rn.bf16x2 sq, $7, $7; sub.rn.bf16x2 sq, one, sq; mul.rn.bf16x2 $2, pb, sq;
            add.f32 a3, e6, e7; cvt.rn.bf16x2.f32 pb, e7, e6; mul.rn.bf16x2 sq, $8, $8; sub.rn.bf16x2 sq, one, sq; mul.rn.bf16x2 $3, pb, sq;
            add.f32 a0, a0, a1; add.f32 a2, a2, a3; add.f32 $4, a0, a2;
        }"""
        u32 = Uint32.mlir_type
        f32 = Float32.mlir_type
        st = llvm.StructType.get_literal([u32, u32, u32, u32, f32])
        res = llvm.inline_asm(
            st,
            [
                Uint32(t0).ir_value(loc=loc, ip=ip),
                Uint32(t1).ir_value(loc=loc, ip=ip),
                Uint32(t2).ir_value(loc=loc, ip=ip),
                Uint32(t3).ir_value(loc=loc, ip=ip),
                Uint32(cap_x2).ir_value(loc=loc, ip=ip),
                Float32(m_it).ir_value(loc=loc, ip=ip),
                Float32(il2).ir_value(loc=loc, ip=ip),
            ],
            asm,
            "=r,=r,=r,=r,=f,r,r,r,r,r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return (
            Uint32(llvm.extractvalue(u32, res, [0], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(u32, res, [1], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(u32, res, [2], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(u32, res, [3], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(f32, res, [4], loc=loc, ip=ip)),
        )

    @cute.jit
    def _emit_cap_factor_v8_vec(
        col_i: Int32,
        w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32,
        w4: Uint32, w5: Uint32, w6: Uint32, w7: Uint32,
        bo: Int64, o_row: Int64, y_val: Int32, scale_it: Float32,
        cy_f: Float32, tvy_f: Float32, gm_v: Float32, il2: Float32,
        nld_v: Float32, up: Float32, neg_up: Float32, inv_t: Float32,
    ):
        col0 = col_i * Int32(16)
        cy = (col0 <= y_val) and (y_val < col0 + Int32(16))
        scx2 = _f32_pair_to_bf16x2(scale_it, scale_it)
        o0 = _mul_rn_bf16x2(w0, scx2); o1 = _mul_rn_bf16x2(w1, scx2)
        o2 = _mul_rn_bf16x2(w2, scx2); o3 = _mul_rn_bf16x2(w3, scx2)
        o4 = _mul_rn_bf16x2(w4, scx2); o5 = _mul_rn_bf16x2(w5, scx2)
        o6 = _mul_rn_bf16x2(w6, scx2); o7 = _mul_rn_bf16x2(w7, scx2)
        if cy:
            is_sup = (y_val == Int32(_SUPPRESS_COL0)) or (y_val == Int32(_SUPPRESS_COL0 + 4))
            py = (
                Float32(0.0)
                if (is_sup or gm_v == Float32(-math.inf))
                else _ex2_ftz(_fma_rn_f32(_sub_rn_f32(cy_f, gm_v), il2, nld_v))
            )
            yv = ((py * neg_up + up) * inv_t) * (Float32(1.0) - tvy_f * tvy_f)
            yu = _f32_pair_to_bf16x2(yv, yv)
            yl = yu & Uint32(0xFFFF)
            yh = yu & Uint32(0xFFFF0000)
            if col0 == y_val: o0 = (o0 & Uint32(0xFFFF0000)) | yl
            elif (col0 + Int32(1)) == y_val: o0 = (o0 & Uint32(0xFFFF)) | yh
            elif (col0 + Int32(2)) == y_val: o1 = (o1 & Uint32(0xFFFF0000)) | yl
            elif (col0 + Int32(3)) == y_val: o1 = (o1 & Uint32(0xFFFF)) | yh
            elif (col0 + Int32(4)) == y_val: o2 = (o2 & Uint32(0xFFFF0000)) | yl
            elif (col0 + Int32(5)) == y_val: o2 = (o2 & Uint32(0xFFFF)) | yh
            elif (col0 + Int32(6)) == y_val: o3 = (o3 & Uint32(0xFFFF0000)) | yl
            elif (col0 + Int32(7)) == y_val: o3 = (o3 & Uint32(0xFFFF)) | yh
            elif (col0 + Int32(8)) == y_val: o4 = (o4 & Uint32(0xFFFF0000)) | yl
            elif (col0 + Int32(9)) == y_val: o4 = (o4 & Uint32(0xFFFF)) | yh
            elif (col0 + Int32(10)) == y_val: o5 = (o5 & Uint32(0xFFFF0000)) | yl
            elif (col0 + Int32(11)) == y_val: o5 = (o5 & Uint32(0xFFFF)) | yh
            elif (col0 + Int32(12)) == y_val: o6 = (o6 & Uint32(0xFFFF0000)) | yl
            elif (col0 + Int32(13)) == y_val: o6 = (o6 & Uint32(0xFFFF)) | yh
            elif (col0 + Int32(14)) == y_val: o7 = (o7 & Uint32(0xFFFF0000)) | yl
            elif (col0 + Int32(15)) == y_val: o7 = (o7 & Uint32(0xFFFF)) | yh
        _st_global_v8_cs(o_row + bo, o0, o1, o2, o3, o4, o5, o6, o7)

    class _Gemma4ScoringFusedL2Sm100:
        """Persistent 1-CTA-per-row 256-bit V8 fused VJP with hybrid SMEM+RF+L2 row caching.

        Keeps 192 KB in SMEM (6 iters, preserving 64 KB L1 out of 256 KB unified SRAM) plus
        32 KB (cap) or 64 KB (nocap) in registers so only 256-288 KB/row spills to L2 (~38-43 MB
        across all SMs << 126.5 MB L2). Both passes software-pipeline ``ld.global.v8``; Pass 2
        drains L2 in reverse order (hottest lines first) before draining RF and SMEM.
        """

        _THREADS_FUSED = 1024
        _NWARPS_FUSED = 32
        _N_ITERS = _VECS_PER_ROW // (2 * _THREADS_FUSED)  # 16
        _SMEM_ITERS = 6  # 192 KB SMEM + 64 KB L1

        def __init__(self, has_cap: bool = True, lbl_is_i64: bool = True):
            self.has_cap = bool(has_cap)
            self.lbl_is_i64 = bool(lbl_is_i64)
            self.rf_iters = 1 if self.has_cap else 2

        @cute.jit
        def __call__(
            self,
            mZ: cute.Tensor,
            mY: cute.Tensor,
            mT: cute.Tensor,
            mG: cute.Tensor,
            mOut: cute.Tensor,
            inv_cap_x2: Uint32,
            cap_x2: Uint32,
            rows: Int32,
            grid_x: Int32,
            stream,
        ):
            smem_bytes = 1024 + self._SMEM_ITERS * self._THREADS_FUSED * 32
            self.kernel(mZ, mY, mT, mG, mOut, inv_cap_x2, cap_x2, rows, grid_x).launch(
                grid=(grid_x, 1, 1),
                block=(self._THREADS_FUSED, 1, 1),
                smem=smem_bytes,
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mZ,
            mY,
            mT,
            mG,
            mOut,
            inv_cap_x2: Uint32,
            cap_x2: Uint32,
            rows: Int32,
            grid_x: Int32,
        ):
            bid = cute.arch.block_idx()[0]
            tidx = cute.arch.thread_idx()[0]
            lane = tidx & Int32(31)
            wid = tidx >> Int32(5)
            th: cutlass.Constexpr[int] = self._THREADS_FUSED
            nw: cutlass.Constexpr[int] = self._NWARPS_FUSED
            nit: cutlass.Constexpr[int] = self._N_ITERS
            sit: cutlass.Constexpr[int] = self._SMEM_ITERS
            rfi: cutlass.Constexpr[int] = self.rf_iters
            hc: cutlass.Constexpr[bool] = self.has_cap
            s_half: cutlass.Constexpr[int] = th * 4

            smem = _SmemAllocator()
            s_m = smem.allocate_tensor(Float32, cute.make_layout((nw,)))
            s_d = smem.allocate_tensor(Float32, cute.make_layout((nw,)))
            s_gm = smem.allocate_tensor(Float32, cute.make_layout((1,)))
            s_ld = smem.allocate_tensor(Float32, cute.make_layout((1,)))
            s_taddr = smem.allocate_tensor(Uint32, cute.make_layout((1,)), byte_alignment=16)
            s_cache = smem.allocate_tensor(
                Uint32, cute.make_layout((sit * th * 8,)), byte_alignment=128
            )
            tit_c: cutlass.Constexpr[int] = 0 if hc else 8
            tbase = Uint32(0)
            wg = wid >> Int32(2)
            dp = (wid & Int32(3)) * Int32(32)
            if cutlass.const_expr(tit_c > 0):
                if wid == Int32(0):
                    _tmem_alloc_512(Int32(s_taddr.iterator.toint()))
                cute.arch.barrier()
                tbase = s_taddr[Int32(0)]
            t_wg = tbase + Uint32(dp * Int32(65536)) + Uint32(wg * Int32(64))

            z_base = Int64(mZ.iterator.toint())
            o_base = Int64(mOut.iterator.toint())
            t_base = Int64(mT.iterator.toint())
            g_base = Int64(mG.iterator.toint())
            y_base = Int64(mY.iterator.toint())

            row = bid
            while row < rows:
                z_row = z_base + Int64(row) * Int64(_VECS_PER_ROW * 16)
                o_row = o_base + Int64(row) * Int64(_VECS_PER_ROW * 16)
                inv_t = _rcp_rn_f32(ld_global_f32(t_base + Int64(row) * Int64(4)))
                inv_t_l2e = inv_t * Float32(_LOG2E_F32)
                up = ld_global_f32(g_base + Int64(row) * Int64(4))
                neg_up = Float32(0.0) - up
                if cutlass.const_expr(self.lbl_is_i64):
                    y_i64 = Int64(ld_global_nc_u64(y_base + Int64(row) * Int64(8)))
                    y_val = (
                        Int32(y_i64)
                        if (y_i64 >= Int64(0) and y_i64 < Int64(_VOCAB))
                        else Int32(-1)
                    )
                else:
                    y_val = ld_global_s32(y_base + Int64(row) * Int64(4))

                m_acc = Float32(-math.inf)
                d_acc = Float32(0.0)
                r0_0 = Uint32(0); r0_1 = Uint32(0); r0_2 = Uint32(0); r0_3 = Uint32(0)
                r0_4 = Uint32(0); r0_5 = Uint32(0); r0_6 = Uint32(0); r0_7 = Uint32(0)
                r1_0 = Uint32(0); r1_1 = Uint32(0); r1_2 = Uint32(0); r1_3 = Uint32(0)
                r1_4 = Uint32(0); r1_5 = Uint32(0); r1_6 = Uint32(0); r1_7 = Uint32(0)

                # 16/16 rows stay on-chip (no L2 reuse), so evict both L1 and L2 first.
                nu0, nu1, nu2, nu3, nu4, nu5, nu6, nu7 = _ld_global_v8_ef_l2first(
                    z_row + Int64(tidx) * Int64(32)
                )

                it = Int32(0)
                while it < Int32(nit):
                    i = it * Int32(th) + tidx
                    bo = Int64(i) * Int64(32)
                    u0, u1, u2, u3, u4, u5, u6, u7 = nu0, nu1, nu2, nu3, nu4, nu5, nu6, nu7
                    if it < Int32(nit - 1):
                        nbo = Int64(i + Int32(th)) * Int64(32)
                        nu0, nu1, nu2, nu3, nu4, nu5, nu6, nu7 = _ld_global_v8_ef_l2first(
                            z_row + nbo
                        )

                    if cutlass.const_expr(hc):
                        t0 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u0, inv_cap_x2))
                        t1 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u1, inv_cap_x2))
                        t2 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u2, inv_cap_x2))
                        t3 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u3, inv_cap_x2))
                        t4 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u4, inv_cap_x2))
                        t5 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u5, inv_cap_x2))
                        t6 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u6, inv_cap_x2))
                        t7 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u7, inv_cap_x2))
                        stored = Int32(0)
                        if it < Int32(sit):
                            b0 = (it * Int32(th * 2) + tidx) * Int32(4)
                            b1 = b0 + Int32(s_half)
                            s_cache[b0 + Int32(0)] = t0; s_cache[b0 + Int32(1)] = t1
                            s_cache[b0 + Int32(2)] = t2; s_cache[b0 + Int32(3)] = t3
                            s_cache[b1 + Int32(0)] = t4; s_cache[b1 + Int32(1)] = t5
                            s_cache[b1 + Int32(2)] = t6; s_cache[b1 + Int32(3)] = t7
                            stored = Int32(1)
                        if cutlass.const_expr(rfi >= 1):
                            if it == Int32(sit):
                                r0_0 = t0; r0_1 = t1; r0_2 = t2; r0_3 = t3
                                r0_4 = t4; r0_5 = t5; r0_6 = t6; r0_7 = t7
                                stored = Int32(1)
                        if stored == Int32(0):
                            _st_global_v8_wb_l2last(o_row + bo, t0, t1, t2, t3, t4, t5, t6, t7)
                        c0 = _mul_rn_bf16x2(t0, cap_x2); c1 = _mul_rn_bf16x2(t1, cap_x2)
                        c2 = _mul_rn_bf16x2(t2, cap_x2); c3 = _mul_rn_bf16x2(t3, cap_x2)
                        c4 = _mul_rn_bf16x2(t4, cap_x2); c5 = _mul_rn_bf16x2(t5, cap_x2)
                        c6 = _mul_rn_bf16x2(t6, cap_x2); c7 = _mul_rn_bf16x2(t7, cap_x2)
                    else:
                        c0, c1, c2, c3, c4, c5, c6, c7 = u0, u1, u2, u3, u4, u5, u6, u7
                        # NOCAP: 8 TMEM (it 0..7) + 6 SMEM (it 8..13) + 2 RF (it 14..15) = 512 KB (0 L2).
                        if it < Int32(tit_c):
                            _tmem_st_32x32b_x8(
                                t_wg + Uint32(it * Int32(8)),
                                c0, c1, c2, c3, c4, c5, c6, c7,
                            )
                        if it >= Int32(tit_c) and it < Int32(tit_c + sit):
                            si = it - Int32(tit_c)
                            b0 = (si * Int32(th * 2) + tidx) * Int32(4)
                            b1 = b0 + Int32(s_half)
                            s_cache[b0 + Int32(0)] = c0; s_cache[b0 + Int32(1)] = c1
                            s_cache[b0 + Int32(2)] = c2; s_cache[b0 + Int32(3)] = c3
                            s_cache[b1 + Int32(0)] = c4; s_cache[b1 + Int32(1)] = c5
                            s_cache[b1 + Int32(2)] = c6; s_cache[b1 + Int32(3)] = c7
                        if cutlass.const_expr(rfi >= 1):
                            if it == Int32(tit_c + sit):
                                r0_0 = c0; r0_1 = c1; r0_2 = c2; r0_3 = c3
                                r0_4 = c4; r0_5 = c5; r0_6 = c6; r0_7 = c7
                        if cutlass.const_expr(rfi >= 2):
                            if it == Int32(tit_c + sit + 1):
                                r1_0 = c0; r1_1 = c1; r1_2 = c2; r1_3 = c3
                                r1_4 = c4; r1_5 = c5; r1_6 = c6; r1_7 = c7

                    for p in cutlass.range_constexpr(2):
                        col = i * Int32(16) + Int32(p * 8)
                        is_sup = col == Int32(_SUPPRESS_COL0)
                        a0, a1 = (c0, c1) if p == 0 else (c4, c5)
                        a2, a3 = (c2, c3) if p == 0 else (c6, c7)
                        # Mask suppressed even lanes (258880/258884) to BF16 -inf (0xFF80).
                        m0 = ((a0 & Uint32(0xFFFF0000)) | Uint32(0xFF80)) if is_sup else a0
                        m2 = ((a2 & Uint32(0xFFFF0000)) | Uint32(0xFF80)) if is_sup else a2
                        mb2 = _max_bf16x2(_max_bf16x2(m0, a1), _max_bf16x2(m2, a3))
                        ml, mh = _bf16x2_to_f32_pair(mb2)
                        bm = _fmax_f32(ml, mh)
                        if bm > m_acc:
                            sc = (
                                Float32(0.0)
                                if m_acc == Float32(-math.inf)
                                else _ex2_ftz(_sub_rn_f32(m_acc, bm) * inv_t_l2e)
                            )
                            d_acc = d_acc * sc
                            m_acc = bm
                        if m_acc > Float32(-math.inf):
                            d_acc = d_acc + _pass1_ex2_sum8_mraw(m0, a1, m2, a3, m_acc, inv_t_l2e)
                    it = it + Int32(1)

                if cutlass.const_expr(tit_c > 0):
                    _tmem_wait_st()
                wm = _warp_max_f32(m_acc)
                wsc = (
                    Float32(0.0)
                    if (m_acc == Float32(-math.inf) or wm == Float32(-math.inf))
                    else _ex2_ftz(_sub_rn_f32(m_acc, wm) * inv_t_l2e)
                )
                wd = _warp_sum_f32(d_acc * wsc)
                if lane == Int32(0):
                    s_m[wid] = wm
                    s_d[wid] = wd
                cute.arch.barrier()
                if wid == Int32(0):
                    bm = s_m[lane] if lane < Int32(nw) else Float32(-math.inf)
                    bd = s_d[lane] if lane < Int32(nw) else Float32(0.0)
                    gm = _warp_max_f32(bm)
                    gsc = (
                        Float32(0.0)
                        if (bm == Float32(-math.inf) or gm == Float32(-math.inf))
                        else _ex2_ftz(_sub_rn_f32(bm, gm) * inv_t_l2e)
                    )
                    gd = _warp_sum_f32(bd * gsc)
                    if lane == Int32(0):
                        s_gm[Int32(0)] = gm
                        s_ld[Int32(0)] = (
                            (Float32(0.0) - _lg2_approx(gd))
                            if gm > Float32(-math.inf)
                            else Float32(0.0)
                        )
                cute.arch.barrier()
                gm_v = s_gm[Int32(0)]
                nld_v = s_ld[Int32(0)]
                nup_inv_t = neg_up * inv_t
                src_row = o_row if cutlass.const_expr(hc) else z_row

                # Drain L2 tail [15 .. tit_c+sit+rfi] in reverse order (skipped when 16/16 on-chip).
                g_start: cutlass.Constexpr[int] = tit_c + sit + rfi
                n_glob: cutlass.Constexpr[int] = nit - g_start
                if cutlass.const_expr(n_glob > 0):
                    first_bo = Int64(Int32(nit - 1) * Int32(th) + tidx) * Int64(32)
                    if cutlass.const_expr(hc):
                        nw0, nw1, nw2, nw3, nw4, nw5, nw6, nw7 = _ld_global_v8_ef_l2last(
                            src_row + first_bo
                        )
                    else:
                        nw0, nw1, nw2, nw3, nw4, nw5, nw6, nw7 = _ld_global_v8_ef_l2first(
                            src_row + first_bo
                        )
                    step = Int32(0)
                    while step < Int32(n_glob):
                        gi = (Int32(nit - 1) - step) * Int32(th) + tidx
                        bo = Int64(gi) * Int64(32)
                        w0, w1, w2, w3, w4, w5, w6, w7 = nw0, nw1, nw2, nw3, nw4, nw5, nw6, nw7
                        if step < Int32(n_glob - 1):
                            nbo = Int64((Int32(nit - 2) - step) * Int32(th) + tidx) * Int64(32)
                            if cutlass.const_expr(hc):
                                nw0, nw1, nw2, nw3, nw4, nw5, nw6, nw7 = _ld_global_v8_ef_l2last(
                                    src_row + nbo
                                )
                            else:
                                nw0, nw1, nw2, nw3, nw4, nw5, nw6, nw7 = _ld_global_v8_ef_l2first(
                                    src_row + nbo
                                )
                        _emit_fused_v8_vec(
                            gi, w0, w1, w2, w3, w4, w5, w6, w7, bo,
                            o_row, y_val, gm_v, nld_v, cap_x2, inv_t, inv_t_l2e, up, neg_up, nup_inv_t, hc,
                        )
                        step = step + Int32(1)

                # Drain register-cached slices (zero global/SMEM traffic).
                if cutlass.const_expr(rfi >= 1):
                    gi = Int32(tit_c + sit) * Int32(th) + tidx
                    _emit_fused_v8_vec(
                        gi, r0_0, r0_1, r0_2, r0_3, r0_4, r0_5, r0_6, r0_7, Int64(gi) * Int64(32),
                        o_row, y_val, gm_v, nld_v, cap_x2, inv_t, inv_t_l2e, up, neg_up, nup_inv_t, hc,
                    )
                if cutlass.const_expr(rfi >= 2):
                    gi = Int32(tit_c + sit + 1) * Int32(th) + tidx
                    _emit_fused_v8_vec(
                        gi, r1_0, r1_1, r1_2, r1_3, r1_4, r1_5, r1_6, r1_7, Int64(gi) * Int64(32),
                        o_row, y_val, gm_v, nld_v, cap_x2, inv_t, inv_t_l2e, up, neg_up, nup_inv_t, hc,
                    )

                # Drain SMEM-cached slices [tit_c .. tit_c+sit-1].
                it2 = Int32(0)
                while it2 < Int32(sit):
                    gi = (it2 + Int32(tit_c)) * Int32(th) + tidx
                    bo = Int64(gi) * Int64(32)
                    b0 = (it2 * Int32(th * 2) + tidx) * Int32(4)
                    b1 = b0 + Int32(s_half)
                    _emit_fused_v8_vec(
                        gi,
                        s_cache[b0 + Int32(0)], s_cache[b0 + Int32(1)],
                        s_cache[b0 + Int32(2)], s_cache[b0 + Int32(3)],
                        s_cache[b1 + Int32(0)], s_cache[b1 + Int32(1)],
                        s_cache[b1 + Int32(2)], s_cache[b1 + Int32(3)],
                        bo,
                        o_row, y_val, gm_v, nld_v, cap_x2, inv_t, inv_t_l2e, up, neg_up, nup_inv_t, hc,
                    )
                    it2 = it2 + Int32(1)
                # Drain TMEM-cached slices [0 .. tit_c-1].
                if cutlass.const_expr(tit_c > 0):
                    ti = Int32(0)
                    while ti < Int32(tit_c):
                        tw0, tw1, tw2, tw3, tw4, tw5, tw6, tw7 = _tmem_ld_32x32b_x8(
                            t_wg + Uint32(ti * Int32(8))
                        )
                        _tmem_wait_ld()
                        git = ti * Int32(th) + tidx
                        _emit_fused_v8_vec(
                            git, tw0, tw1, tw2, tw3, tw4, tw5, tw6, tw7, Int64(git) * Int64(32),
                            o_row, y_val, gm_v, nld_v, cap_x2, inv_t, inv_t_l2e, up, neg_up, nup_inv_t, hc,
                        )
                        ti = ti + Int32(1)
                cute.arch.barrier()
                row = row + grid_x
            if cutlass.const_expr(tit_c > 0):
                if wid == Int32(0):
                    _tmem_relinquish()
                    _tmem_dealloc_512(tbase)


    class _Gemma4ScoringClusterCapSm100:
        """Non-persistent 0-TMEM 8-CTA cluster CAP fused VJP (4 CTAs/SM on SM103, 5 CTAs/SM on SM100).

        Stores 5/8 of each CTA's 64 KB slice in SMEM (40 KB/CTA, v4) and 3/8 in RF (0 spills)
        so all 512 KB/row stay on-chip across ``cluster_arrive``/``cluster_wait``. Rows violating
        the optimistic ``m_fixed=0`` bounds set ``mBad[row]=1`` for ``_Gemma4ScoringFusedFactorCapFbSm100``.
        """

        _CLUSTER = 8
        _THREADS = 256
        _NWARPS = _THREADS // 32  # 8
        _N_ITERS = _VECS_PER_ROW // (2 * _THREADS * _CLUSTER)  # 8
        _SMEM_ITERS = 5
        _RF_ITERS = 3

        def __init__(self, lbl_is_i64: bool = True, min_blocks_per_mp: int = 4):
            self.lbl_is_i64 = bool(lbl_is_i64)
            self.min_blocks_per_mp = int(min_blocks_per_mp)

        @cute.jit
        def __call__(
            self,
            mZ: cute.Tensor, mY: cute.Tensor, mT: cute.Tensor, mG: cute.Tensor, mOut: cute.Tensor,
            mBad: cute.Tensor, inv_cap_x2: Uint32, cap_x2: Uint32, rows: Int32, stream,
        ):
            smem_bytes = 512 + self._SMEM_ITERS * self._THREADS * 32
            self.kernel(mZ, mY, mT, mG, mOut, mBad, inv_cap_x2, cap_x2, rows).launch(
                grid=(rows * Int32(self._CLUSTER), 1, 1),
                block=(self._THREADS, 1, 1),
                cluster=(self._CLUSTER, 1, 1),
                smem=smem_bytes,
                stream=stream,
                min_blocks_per_mp=self.min_blocks_per_mp,
            )

        @cute.kernel
        def kernel(self, mZ, mY, mT, mG, mOut, mBad, inv_cap_x2: Uint32, cap_x2: Uint32, rows: Int32):
            row = cute.arch.cluster_idx()[0]
            if row < rows:
                c_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
                tidx = cute.arch.thread_idx()[0]
                lane = tidx & Int32(31)
                wid = tidx >> Int32(5)
                C: cutlass.Constexpr[int] = self._CLUSTER
                th: cutlass.Constexpr[int] = self._THREADS
                nw: cutlass.Constexpr[int] = self._NWARPS
                nit: cutlass.Constexpr[int] = self._N_ITERS
                sit: cutlass.Constexpr[int] = self._SMEM_ITERS
                s_half: cutlass.Constexpr[int] = th * 4

                smem = _SmemAllocator()
                s_d = smem.allocate_tensor(Float32, cute.make_layout((nw,)))
                s_d_peer = smem.allocate_tensor(Float32, cute.make_layout((C,)))
                s_sc = smem.allocate_tensor(Float32, cute.make_layout((1,)))
                s_ld = smem.allocate_tensor(Float32, cute.make_layout((1,)))
                s_cache = smem.allocate_tensor(Uint32, cute.make_layout((sit * th * 8,)), byte_alignment=128)
                s_base_p = Int32(s_cache.iterator.toint())
                sd_peer_base = Uint32(s_d_peer.iterator.toint())

                cap_f, _ = _bf16x2_to_f32_pair(cap_x2)
                t_base = Int64(mT.iterator.toint())
                g_base = Int64(mG.iterator.toint())
                inv_t = _rcp_rn_f32(ld_global_f32(t_base + Int64(row) * Int64(4)))
                inv_t_l2e = inv_t * Float32(_LOG2E_F32)
                cap_il2 = cap_f * inv_t_l2e
                up = ld_global_f32(g_base + Int64(row) * Int64(4))
                neg_up = Float32(0.0) - up
                up_safe = (
                    (up == Float32(0.0))
                    or ((up >= Float32(1e-6)) and (up <= Float32(1e12)))
                    or ((up <= Float32(-1e-6)) and (up >= Float32(-1e12)))
                )
                use_mfixed = (inv_t > Float32(0.0)) and (inv_t * cap_f <= Float32(60.0)) and up_safe
                if c_rank == Int32(0) and tidx == Int32(0):
                    st_global_u32(
                        Int64(mBad.iterator.toint()) + Int64(row) * Int64(4),
                        Int32(0) if use_mfixed else Int32(1),
                    )
                if use_mfixed:
                    z_base = Int64(mZ.iterator.toint())
                    o_base = Int64(mOut.iterator.toint())
                    y_base = Int64(mY.iterator.toint())
                    cta_v8_off = c_rank * Int32(nit * th)
                    cta_b_off = Int64(cta_v8_off) * Int64(32)
                    cta_col0 = cta_v8_off * Int32(16)
                    z_row = z_base + Int64(row) * Int64(_VECS_PER_ROW * 16)
                    o_row = o_base + Int64(row) * Int64(_VECS_PER_ROW * 16)
                    if cutlass.const_expr(self.lbl_is_i64):
                        y_i64 = Int64(ld_global_nc_u64(y_base + Int64(row) * Int64(8)))
                        y_val = Int32(y_i64) if (y_i64 >= Int64(0) and y_i64 < Int64(_VOCAB)) else Int32(-1)
                    else:
                        y_raw = ld_global_s32(y_base + Int64(row) * Int64(4))
                        y_val = y_raw if (y_raw >= Int32(0) and y_raw < Int32(_VOCAB)) else Int32(-1)
                    cy_f = Float32(0.0)
                    tvy_f = Float32(0.0)
                    if (y_val >= cta_col0) and (y_val < cta_col0 + Int32(nit * th * 16)):
                        yp = _ld_global_nc_u32(z_row + Int64(y_val & Int32(-2)) * Int64(2))
                        zy_u = (yp >> Uint32(16)) if ((y_val & Int32(1)) != Int32(0)) else (yp & Uint32(0xFFFF))
                        tvy_u = _tanh_approx_bf16x2(_mul_rn_bf16x2(zy_u, inv_cap_x2))
                        tvy_f, _ = _bf16x2_to_f32_pair(tvy_u)
                        cy_f, _ = _bf16x2_to_f32_pair(_mul_rn_bf16x2(tvy_u, cap_x2))

                    d_acc = Float32(0.0)
                    r0_0 = Uint32(0); r0_1 = Uint32(0); r0_2 = Uint32(0); r0_3 = Uint32(0)
                    r0_4 = Uint32(0); r0_5 = Uint32(0); r0_6 = Uint32(0); r0_7 = Uint32(0)
                    r1_0 = Uint32(0); r1_1 = Uint32(0); r1_2 = Uint32(0); r1_3 = Uint32(0)
                    r1_4 = Uint32(0); r1_5 = Uint32(0); r1_6 = Uint32(0); r1_7 = Uint32(0)
                    r2_0 = Uint32(0); r2_1 = Uint32(0); r2_2 = Uint32(0); r2_3 = Uint32(0)
                    r2_4 = Uint32(0); r2_5 = Uint32(0); r2_6 = Uint32(0); r2_7 = Uint32(0)
                    nu0, nu1, nu2, nu3, nu4, nu5, nu6, nu7 = _ld_global_nc_v8_u32(
                        z_row + cta_b_off + Int64(tidx) * Int64(32)
                    )
                    it = Int32(0)
                    while it < Int32(nit):
                        gi = cta_v8_off + it * Int32(th) + tidx
                        u0, u1, u2, u3, u4, u5, u6, u7 = nu0, nu1, nu2, nu3, nu4, nu5, nu6, nu7
                        if it < Int32(nit - 1):
                            nu0, nu1, nu2, nu3, nu4, nu5, nu6, nu7 = _ld_global_nc_v8_u32(
                                z_row + Int64(gi + Int32(th)) * Int64(32)
                            )
                        t0 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u0, inv_cap_x2))
                        t1 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u1, inv_cap_x2))
                        t2 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u2, inv_cap_x2))
                        t3 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u3, inv_cap_x2))
                        t4 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u4, inv_cap_x2))
                        t5 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u5, inv_cap_x2))
                        t6 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u6, inv_cap_x2))
                        t7 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u7, inv_cap_x2))
                        col0 = gi * Int32(16)
                        is_sup0 = col0 == Int32(_SUPPRESS_COL0)
                        is_sup1 = (col0 + Int32(8)) == Int32(_SUPPRESS_COL0)
                        m0 = ((t0 & Uint32(0xFFFF0000)) | Uint32(0xFF80)) if is_sup0 else t0
                        m2 = ((t2 & Uint32(0xFFFF0000)) | Uint32(0xFF80)) if is_sup0 else t2
                        m4 = ((t4 & Uint32(0xFFFF0000)) | Uint32(0xFF80)) if is_sup1 else t4
                        m6 = ((t6 & Uint32(0xFFFF0000)) | Uint32(0xFF80)) if is_sup1 else t6
                        f0, f1, f2, f3, sa = _p1_batch4_mfixed_cap_bf16(m0, t1, m2, t3, cap_il2)
                        f4, f5, f6, f7, sb = _p1_batch4_mfixed_cap_bf16(m4, t5, m6, t7, cap_il2)
                        if is_sup0:
                            f0 = f0 & Uint32(0xFFFF0000)
                            f2 = f2 & Uint32(0xFFFF0000)
                        if is_sup1:
                            f4 = f4 & Uint32(0xFFFF0000)
                            f6 = f6 & Uint32(0xFFFF0000)
                        d_acc = d_acc + (sa + sb)
                        if it < Int32(sit):
                            b0 = (it * Int32(th * 2) + tidx) * Int32(4)
                            b1 = b0 + Int32(s_half)
                            _st_shared_v4_u32(s_base_p + b0 * Int32(4), f0, f1, f2, f3)
                            _st_shared_v4_u32(s_base_p + b1 * Int32(4), f4, f5, f6, f7)
                        if it == Int32(sit):
                            r0_0, r0_1, r0_2, r0_3 = f0, f1, f2, f3
                            r0_4, r0_5, r0_6, r0_7 = f4, f5, f6, f7
                        if it == Int32(sit + 1):
                            r1_0, r1_1, r1_2, r1_3 = f0, f1, f2, f3
                            r1_4, r1_5, r1_6, r1_7 = f4, f5, f6, f7
                        if it == Int32(sit + 2):
                            r2_0, r2_1, r2_2, r2_3 = f0, f1, f2, f3
                            r2_4, r2_5, r2_6, r2_7 = f4, f5, f6, f7
                        it = it + Int32(1)
                    wd = _warp_sum_f32(d_acc)
                    if lane == Int32(0):
                        s_d[wid] = wd
                    cute.arch.barrier()
                    if wid == Int32(0):
                        bd = s_d[lane] if lane < Int32(nw) else Float32(0.0)
                        d_cta = _warp_sum_f32(bd)
                        if lane == Int32(0):
                            my_off = sd_peer_base + Uint32(c_rank * Int32(4))
                            for peer in cutlass.range_constexpr(C):
                                _st_shared_cluster_f32(mapa_shared_cluster_u32(my_off, Int32(peer)), d_cta)
                    cute.arch.cluster_arrive()
                    cute.arch.cluster_wait()
                    if tidx == Int32(0):
                        gd = Float32(0.0)
                        for p in cutlass.range_constexpr(C):
                            gd = gd + s_d_peer[Int32(p)]
                        nld_f = (Float32(0.0) - _lg2_approx(gd)) if gd > Float32(0.0) else Float32(0.0)
                        s_ld[Int32(0)] = nld_f
                        s_sc[Int32(0)] = (_ex2_ftz(nld_f) * (neg_up * inv_t)) if gd > Float32(0.0) else Float32(0.0)
                    cute.arch.barrier()
                    nld_v = s_ld[Int32(0)]
                    sc_all = s_sc[Int32(0)]
                    gm_v = Float32(0.0)
                    gi0 = cta_v8_off + Int32(sit) * Int32(th) + tidx
                    _emit_cap_factor_v8_vec(
                        gi0, r0_0, r0_1, r0_2, r0_3, r0_4, r0_5, r0_6, r0_7, Int64(gi0) * Int64(32),
                        o_row, y_val, sc_all, cy_f, tvy_f, gm_v, inv_t_l2e, nld_v, up, neg_up, inv_t,
                    )
                    gi1 = cta_v8_off + Int32(sit + 1) * Int32(th) + tidx
                    _emit_cap_factor_v8_vec(
                        gi1, r1_0, r1_1, r1_2, r1_3, r1_4, r1_5, r1_6, r1_7, Int64(gi1) * Int64(32),
                        o_row, y_val, sc_all, cy_f, tvy_f, gm_v, inv_t_l2e, nld_v, up, neg_up, inv_t,
                    )
                    gi2_r = cta_v8_off + Int32(sit + 2) * Int32(th) + tidx
                    _emit_cap_factor_v8_vec(
                        gi2_r, r2_0, r2_1, r2_2, r2_3, r2_4, r2_5, r2_6, r2_7, Int64(gi2_r) * Int64(32),
                        o_row, y_val, sc_all, cy_f, tvy_f, gm_v, inv_t_l2e, nld_v, up, neg_up, inv_t,
                    )
                    si2 = Int32(0)
                    while si2 < Int32(sit):
                        gi2 = cta_v8_off + si2 * Int32(th) + tidx
                        b0 = (si2 * Int32(th * 2) + tidx) * Int32(4)
                        b1 = b0 + Int32(s_half)
                        a0, a1, a2, a3 = _ld_shared_v4_u32(s_base_p + b0 * Int32(4))
                        a4, a5, a6, a7 = _ld_shared_v4_u32(s_base_p + b1 * Int32(4))
                        _emit_cap_factor_v8_vec(
                            gi2, a0, a1, a2, a3, a4, a5, a6, a7, Int64(gi2) * Int64(32),
                            o_row, y_val, sc_all, cy_f, tvy_f, gm_v, inv_t_l2e, nld_v, up, neg_up, inv_t,
                        )
                        si2 = si2 + Int32(1)

    class _Gemma4ScoringFusedFactorCapFbSm100:
        """Zero-sync lightweight companion fallback for rows skipped by ``_Gemma4ScoringClusterCapSm100``.

        Uses 256 threads, 0 TMEM, and ~128 B SMEM so the normal all-clean path exits in ~1-2 us
        without forcing SMEM drain against the cluster kernel.
        """

        _THREADS_FB = 256
        _NWARPS_FB = _THREADS_FB // 32  # 8
        _N_ITERS = _VECS_PER_ROW // (2 * _THREADS_FB)  # 64

        def __init__(self, lbl_is_i64: bool = True, use_l2_evict_first: bool = True):
            self.lbl_is_i64 = bool(lbl_is_i64)
            self.use_l2_evict_first = bool(use_l2_evict_first)

        @cute.jit
        def __call__(
            self,
            mZ: cute.Tensor, mY: cute.Tensor, mT: cute.Tensor, mG: cute.Tensor, mOut: cute.Tensor,
            mBad: cute.Tensor, inv_cap_x2: Uint32, cap_x2: Uint32, rows: Int32, grid_x: Int32, stream,
        ):
            self.kernel(mZ, mY, mT, mG, mOut, mBad, inv_cap_x2, cap_x2, rows, grid_x).launch(
                grid=(grid_x, 1, 1), block=(self._THREADS_FB, 1, 1), smem=256, stream=stream,
            )

        @cute.kernel
        def kernel(self, mZ, mY, mT, mG, mOut, mBad, inv_cap_x2: Uint32, cap_x2: Uint32, rows: Int32, grid_x: Int32):
            bid = cute.arch.block_idx()[0]
            tidx = cute.arch.thread_idx()[0]
            lane = tidx & Int32(31)
            wid = tidx >> Int32(5)
            th: cutlass.Constexpr[int] = self._THREADS_FB
            nw: cutlass.Constexpr[int] = self._NWARPS_FB
            nit: cutlass.Constexpr[int] = self._N_ITERS

            bad_base = Int64(mBad.iterator.toint())
            smem = _SmemAllocator()
            s_need = smem.allocate_tensor(Int32, cute.make_layout((1,)))
            s_m = smem.allocate_tensor(Float32, cute.make_layout((nw,)))
            s_d = smem.allocate_tensor(Float32, cute.make_layout((nw,)))
            s_gm = smem.allocate_tensor(Float32, cute.make_layout((1,)))
            s_ld = smem.allocate_tensor(Float32, cute.make_layout((1,)))
            if tidx == Int32(0):
                s_need[Int32(0)] = Int32(0)
            cute.arch.barrier()
            r_scan = bid + tidx * grid_x
            while r_scan < rows:
                if ld_global_s32(bad_base + Int64(r_scan) * Int64(4)) != Int32(0):
                    s_need[Int32(0)] = Int32(1)
                r_scan = r_scan + grid_x * Int32(th)
            cute.arch.barrier()
            if s_need[Int32(0)] != Int32(0):
                z_base = Int64(mZ.iterator.toint())
                o_base = Int64(mOut.iterator.toint())
                t_base = Int64(mT.iterator.toint())
                g_base = Int64(mG.iterator.toint())
                y_base = Int64(mY.iterator.toint())
                row = bid
                while row < rows:
                    if ld_global_s32(bad_base + Int64(row) * Int64(4)) != Int32(0):
                        z_row = z_base + Int64(row) * Int64(_VECS_PER_ROW * 16)
                        o_row = o_base + Int64(row) * Int64(_VECS_PER_ROW * 16)
                        inv_t = _rcp_rn_f32(ld_global_f32(t_base + Int64(row) * Int64(4)))
                        inv_t_l2e = inv_t * Float32(_LOG2E_F32)
                        up = ld_global_f32(g_base + Int64(row) * Int64(4))
                        neg_up = Float32(0.0) - up
                        if cutlass.const_expr(self.lbl_is_i64):
                            y_i64 = Int64(ld_global_nc_u64(y_base + Int64(row) * Int64(8)))
                            y_val = Int32(y_i64) if (y_i64 >= Int64(0) and y_i64 < Int64(_VOCAB)) else Int32(-1)
                        else:
                            y_raw = ld_global_s32(y_base + Int64(row) * Int64(4))
                            y_val = y_raw if (y_raw >= Int32(0) and y_raw < Int32(_VOCAB)) else Int32(-1)

                        m_acc = Float32(-math.inf)
                        d_acc = Float32(0.0)
                        it = Int32(0)
                        while it < Int32(nit):
                            gi = it * Int32(th) + tidx
                            u0, u1, u2, u3, u4, u5, u6, u7 = _ld_global_nc_v8_u32(
                                z_row + Int64(gi) * Int64(32)
                            )
                            t0 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u0, inv_cap_x2))
                            t1 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u1, inv_cap_x2))
                            t2 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u2, inv_cap_x2))
                            t3 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u3, inv_cap_x2))
                            t4 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u4, inv_cap_x2))
                            t5 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u5, inv_cap_x2))
                            t6 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u6, inv_cap_x2))
                            t7 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u7, inv_cap_x2))
                            for p in cutlass.range_constexpr(2):
                                col = gi * Int32(16) + Int32(p * 8)
                                is_sup = col == Int32(_SUPPRESS_COL0)
                                a0, a1 = (t0, t1) if p == 0 else (t4, t5)
                                a2, a3 = (t2, t3) if p == 0 else (t6, t7)
                                m0 = ((a0 & Uint32(0xFFFF0000)) | Uint32(0xFF80)) if is_sup else a0
                                m2 = ((a2 & Uint32(0xFFFF0000)) | Uint32(0xFF80)) if is_sup else a2
                                mb = _mul_rn_bf16x2(
                                    _max_bf16x2(_max_bf16x2(m0, a1), _max_bf16x2(m2, a3)), cap_x2
                                )
                                ml, mh = _bf16x2_to_f32_pair(mb)
                                bm = _fmax_f32(ml, mh)
                                if bm > m_acc:
                                    sc = (
                                        Float32(0.0)
                                        if m_acc == Float32(-math.inf)
                                        else _ex2_ftz(_sub_rn_f32(m_acc, bm) * inv_t_l2e)
                                    )
                                    d_acc = d_acc * sc
                                    m_acc = bm
                                if m_acc > Float32(-math.inf):
                                    if inv_t_l2e > Float32(0.0):
                                        d_acc = d_acc + _pass1_ex2_sum8_mraw(
                                            _mul_rn_bf16x2(m0, cap_x2),
                                            _mul_rn_bf16x2(a1, cap_x2),
                                            _mul_rn_bf16x2(m2, cap_x2),
                                            _mul_rn_bf16x2(a3, cap_x2),
                                            m_acc,
                                            inv_t_l2e,
                                        )
                                    else:
                                        d_acc = d_acc + (Float32(7.0) if is_sup else Float32(8.0))
                            it = it + Int32(1)
                        wm = _warp_max_f32(m_acc)
                        wsc = (
                            Float32(0.0)
                            if (m_acc == Float32(-math.inf) or wm == Float32(-math.inf))
                            else _ex2_ftz(_sub_rn_f32(m_acc, wm) * inv_t_l2e)
                        )
                        wd = _warp_sum_f32(d_acc * wsc)
                        if lane == Int32(0):
                            s_m[wid] = wm
                            s_d[wid] = wd
                        cute.arch.barrier()
                        if wid == Int32(0):
                            bm = s_m[lane] if lane < Int32(nw) else Float32(-math.inf)
                            bd = s_d[lane] if lane < Int32(nw) else Float32(0.0)
                            gm = _warp_max_f32(bm)
                            gsc = (
                                Float32(0.0)
                                if (bm == Float32(-math.inf) or gm == Float32(-math.inf))
                                else _ex2_ftz(_sub_rn_f32(bm, gm) * inv_t_l2e)
                            )
                            gd = _warp_sum_f32(bd * gsc)
                            if lane == Int32(0):
                                s_gm[Int32(0)] = gm
                                s_ld[Int32(0)] = (
                                    (Float32(0.0) - _lg2_approx(gd)) if gm > Float32(-math.inf) else Float32(0.0)
                                )
                        cute.arch.barrier()
                        gm_v = s_gm[Int32(0)]
                        nld_v = s_ld[Int32(0)]
                        nup_inv_t = neg_up * inv_t
                        it2 = Int32(0)
                        while it2 < Int32(nit):
                            gi2 = it2 * Int32(th) + tidx
                            bo = Int64(gi2) * Int64(32)
                            u0, u1, u2, u3, u4, u5, u6, u7 = _ld_global_nc_v8_u32(z_row + bo)
                            t0 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u0, inv_cap_x2))
                            t1 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u1, inv_cap_x2))
                            t2 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u2, inv_cap_x2))
                            t3 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u3, inv_cap_x2))
                            t4 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u4, inv_cap_x2))
                            t5 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u5, inv_cap_x2))
                            t6 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u6, inv_cap_x2))
                            t7 = _tanh_approx_bf16x2(_mul_rn_bf16x2(u7, inv_cap_x2))
                            _emit_fused_v8_vec(
                                gi2, t0, t1, t2, t3, t4, t5, t6, t7, bo,
                                o_row, y_val, gm_v, nld_v, cap_x2, inv_t, inv_t_l2e, up, neg_up, nup_inv_t, True,
                            )
                            it2 = it2 + Int32(1)
                        cute.arch.barrier()
                    row = row + grid_x

def _get_runners(*, has_cap: bool, lbl_is_i64: bool, device: torch.device):
    arch_tag = cute_arch_tag(device)
    key = ("gemma4_scoring_vjp_bf16x2_sm100_v17", bool(has_cap), bool(lbl_is_i64), arch_tag)
    cached = _RUNNERS.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_current_stream_capturing():
        return None
    with _LOCK:
        cached = _RUNNERS.get(key)
        if cached is not None:
            return cached
        opts = cute_compile_options("--opt-level 3 --enable-tvm-ffi", device=device)

        def _build_stats():
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            fz = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (cute.sym_int64(), _VOCAB), (_VOCAB, 1), assumed_align=16
            )
            ft = cute.runtime.make_fake_tensor(Float32, (cute.sym_int64(),), (1,), assumed_align=4)
            fpm = cute.runtime.make_fake_tensor(
                Float32, (cute.sym_int64(), _STATS_CTAS), (_STATS_CTAS, 1), assumed_align=4
            )
            fpd = cute.runtime.make_fake_tensor(
                Float32, (cute.sym_int64(), _STATS_CTAS), (_STATS_CTAS, 1), assumed_align=4
            )
            return cute.compile(
                _Gemma4ScoringStatsSm100(has_cap=has_cap),
                fz, ft, fpm, fpd, Uint32(0), Uint32(0), Int32(1), stream, options=opts,
            )

        def _build_fold():
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            fpm = cute.runtime.make_fake_tensor(
                Float32, (cute.sym_int64(), _STATS_CTAS), (_STATS_CTAS, 1), assumed_align=4
            )
            fpd = cute.runtime.make_fake_tensor(
                Float32, (cute.sym_int64(), _STATS_CTAS), (_STATS_CTAS, 1), assumed_align=4
            )
            ft = cute.runtime.make_fake_tensor(Float32, (cute.sym_int64(),), (1,), assumed_align=4)
            fst = cute.runtime.make_fake_tensor(Float32, (cute.sym_int64(),), (1,), assumed_align=4)
            fstd = cute.runtime.make_fake_tensor(Float32, (cute.sym_int64(),), (1,), assumed_align=4)
            return cute.compile(
                _Gemma4ScoringFoldSm100(), fpm, fpd, ft, fst, fstd, Int32(1), stream, options=opts
            )

        def _build_write():
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            fz = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (cute.sym_int64(), _VOCAB), (_VOCAB, 1), assumed_align=16
            )
            fo = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (cute.sym_int64(), _VOCAB), (_VOCAB, 1), assumed_align=16
            )
            fst = cute.runtime.make_fake_tensor(Float32, (cute.sym_int64(),), (1,), assumed_align=4)
            fstd = cute.runtime.make_fake_tensor(Float32, (cute.sym_int64(),), (1,), assumed_align=4)
            ft = cute.runtime.make_fake_tensor(Float32, (cute.sym_int64(),), (1,), assumed_align=4)
            fg = cute.runtime.make_fake_tensor(Float32, (cute.sym_int64(),), (1,), assumed_align=4)
            fy = cute.runtime.make_fake_tensor(
                Int64 if lbl_is_i64 else Int32,
                (cute.sym_int64(),),
                (1,),
                assumed_align=8 if lbl_is_i64 else 4,
            )
            return cute.compile(
                _Gemma4ScoringWriteSm100(has_cap=has_cap, lbl_is_i64=lbl_is_i64),
                fz, fst, fstd, fy, ft, fg, fo, Uint32(0), Uint32(0), Int32(1), stream, options=opts,
            )

        def _build_fused_l2():
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            fz = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (cute.sym_int64(), _VOCAB), (_VOCAB, 1), assumed_align=16
            )
            fo = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (cute.sym_int64(), _VOCAB), (_VOCAB, 1), assumed_align=16
            )
            ft = cute.runtime.make_fake_tensor(Float32, (cute.sym_int64(),), (1,), assumed_align=4)
            fg = cute.runtime.make_fake_tensor(Float32, (cute.sym_int64(),), (1,), assumed_align=4)
            fy = cute.runtime.make_fake_tensor(
                Int64 if lbl_is_i64 else Int32,
                (cute.sym_int64(),),
                (1,),
                assumed_align=8 if lbl_is_i64 else 4,
            )
            if has_cap:
                fb = cute.runtime.make_fake_tensor(Int32, (cute.sym_int64(),), (1,), assumed_align=4)
                return cute.compile(
                    _Gemma4ScoringClusterCapSm100(
                        lbl_is_i64=lbl_is_i64,
                        min_blocks_per_mp=(4 if arch_tag.startswith("sm_103") else 5),
                    ),
                    fz, fy, ft, fg, fo, fb, Uint32(0), Uint32(0), Int32(1), stream, options=opts,
                )
            return cute.compile(
                _Gemma4ScoringFusedL2Sm100(has_cap=False, lbl_is_i64=lbl_is_i64),
                fz, fy, ft, fg, fo, Uint32(0), Uint32(0), Int32(1), Int32(1), stream, options=opts,
            )

        def _build_fused_cap_fb():
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            fz = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (cute.sym_int64(), _VOCAB), (_VOCAB, 1), assumed_align=16
            )
            fo = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (cute.sym_int64(), _VOCAB), (_VOCAB, 1), assumed_align=16
            )
            ft = cute.runtime.make_fake_tensor(Float32, (cute.sym_int64(),), (1,), assumed_align=4)
            fg = cute.runtime.make_fake_tensor(Float32, (cute.sym_int64(),), (1,), assumed_align=4)
            fy = cute.runtime.make_fake_tensor(
                Int64 if lbl_is_i64 else Int32,
                (cute.sym_int64(),),
                (1,),
                assumed_align=8 if lbl_is_i64 else 4,
            )
            fb = cute.runtime.make_fake_tensor(Int32, (cute.sym_int64(),), (1,), assumed_align=4)
            return cute.compile(
                _Gemma4ScoringFusedFactorCapFbSm100(lbl_is_i64=lbl_is_i64),
                fz, fy, ft, fg, fo, fb, Uint32(0), Uint32(0), Int32(1), Int32(1), stream, options=opts,
            )

        r_stats = load_or_compile_cute_aot(
            key_parts=(*key, "stats"),
            source_files=_AOT_SOURCES,
            compile_options=opts,
            cuda_arch=arch_tag,
            enable_tvm_ffi=True,
            build_fn=_build_stats,
        )
        r_fold = load_or_compile_cute_aot(
            key_parts=("gemma4_scoring_vjp_fold_sm100_v2", arch_tag),
            source_files=_AOT_SOURCES,
            compile_options=opts,
            cuda_arch=arch_tag,
            enable_tvm_ffi=True,
            build_fn=_build_fold,
        )
        r_write = load_or_compile_cute_aot(
            key_parts=(*key, "write"),
            source_files=_AOT_SOURCES,
            compile_options=opts,
            cuda_arch=arch_tag,
            enable_tvm_ffi=True,
            build_fn=_build_write,
        )
        r_fused = load_or_compile_cute_aot(
            key_parts=(*key, "fused_l2"),
            source_files=_AOT_SOURCES,
            compile_options=opts,
            cuda_arch=arch_tag,
            enable_tvm_ffi=True,
            build_fn=_build_fused_l2,
        )
        r_fused_fb = (
            load_or_compile_cute_aot(
                key_parts=(*key, "fused_cap_fb"),
                source_files=_AOT_SOURCES,
                compile_options=opts,
                cuda_arch=arch_tag,
                enable_tvm_ffi=True,
                build_fn=_build_fused_cap_fb,
            )
            if has_cap
            else None
        )
        pair = (r_stats, r_fold, r_write, r_fused, r_fused_fb)
        _RUNNERS[key] = pair
        return pair


def try_launch_gemma4_scoring_vjp_cute(
    logits: torch.Tensor,
    labels: torch.Tensor,
    temperatures: torch.Tensor,
    fast_cap: float | None,
    gs: torch.Tensor,
    output: torch.Tensor,
    workspace: dict[str, torch.Tensor] | None,
    ws_fn,
) -> bool:
    """Launch Blackwell CuTe bf16x2 3-kernel scoring VJP (supports in-place ``output is logits``)."""
    if not _HAS_CUTE or not is_sm100(logits.device):
        return False
    rows = int(logits.shape[0])
    if (
        rows <= 0
        or logits.shape[1] != _VOCAB
        or logits.dtype is not torch.bfloat16
        or output.dtype is not torch.bfloat16
        or (logits.data_ptr() & 15) != 0
        or (output.data_ptr() & 15) != 0
        or labels.dtype not in (torch.int32, torch.int64)
        or (labels.data_ptr() & (7 if labels.dtype is torch.int64 else 3)) != 0
        or temperatures.dtype is not torch.float32
        or gs.dtype is not torch.float32
        or (temperatures.data_ptr() & 3) != 0
        or (gs.data_ptr() & 3) != 0
    ):
        return False
    z_ptr = int(logits.data_ptr())
    o_ptr = int(output.data_ptr())
    nbytes = rows * _VOCAB * 2
    if z_ptr != o_ptr and max(z_ptr, o_ptr) < min(z_ptr + nbytes, o_ptr + nbytes):
        return False
    has_cap = fast_cap is not None
    if has_cap and float(fast_cap) <= 0.0:
        return False
    runners = _get_runners(
        has_cap=has_cap, lbl_is_i64=(labels.dtype is torch.int64), device=logits.device
    )
    if runners is None:
        return False
    r_stats, r_fold, r_write, r_fused, r_fused_fb = runners
    inv_cap_x2 = _pack_bf16x2(1.0 / fast_cap) if has_cap else 0
    cap_x2 = _pack_bf16x2(fast_cap) if has_cap else 0
    nsm = int(torch.cuda.get_device_properties(logits.device).multi_processor_count)
    with torch.cuda.device(logits.device):
        if rows >= nsm and (z_ptr & 31) == 0 and (o_ptr & 31) == 0:
            if has_cap:
                bad_flags = ws_fn(workspace, "cute_bad_flag_rows", (rows,), logits.device, torch.int32)
                r_fused(logits, labels, temperatures, gs, output, bad_flags, inv_cap_x2, cap_x2, rows)
                r_fused_fb(logits, labels, temperatures, gs, output, bad_flags, inv_cap_x2, cap_x2, rows, nsm)
            else:
                r_fused(logits, labels, temperatures, gs, output, inv_cap_x2, cap_x2, rows, nsm)
            return True
        chunk = min(rows, 4096)
        pm = ws_fn(workspace, "cute_pm", (chunk, _STATS_CTAS), logits.device, torch.float32)
        pd = ws_fn(workspace, "cute_pd", (chunk, _STATS_CTAS), logits.device, torch.float32)
        st = ws_fn(workspace, "cute_st", (chunk,), logits.device, torch.float32)
        st_d = ws_fn(workspace, "cute_st_d", (chunk,), logits.device, torch.float32)
        for start in range(0, rows, chunk):
            stop = min(rows, start + chunk)
            n = stop - start
            z_s = logits[start:stop]
            o_s = output[start:stop]
            t_s = temperatures[start:stop]
            y_s = labels[start:stop]
            g_s = gs[start:stop]
            pm_s = pm[:n]
            pd_s = pd[:n]
            st_s = st[:n]
            std_s = st_d[:n]
            r_stats(z_s, t_s, pm_s, pd_s, inv_cap_x2, cap_x2, n)
            r_fold(pm_s, pd_s, t_s, st_s, std_s, n)
            r_write(z_s, st_s, std_s, y_s, t_s, g_s, o_s, inv_cap_x2, cap_x2, n)
    return True
