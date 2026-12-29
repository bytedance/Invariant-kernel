# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Persistent 1-launch 0-ULP CuTe DSL fast path for SM100/SM103 selected logprobs (V=248,320, BF16).

Overlaps Pass 1 (HBM max scan of row r+NC) with Pass 2 (in-place SMEM + L2 exp2 sum of row r)
using 7x16KB single-buffered SMEM (WAR-safe per-thread read-before-overwrite) and K=4 HBM/L2
batching. Matches Triton ``_sm100_tile_exp_sum_kernel(..., num_warps=4, MAX_CONTIGUOUS_4=False)``
bit-for-bit (0-ULP, including NaN/+inf/-inf/sentinel/OOB rows) by mirroring Triton's reduction
tree (linear for Triton 3.6, pairwise for Triton 3.8) and verbatim ``__nv_logf`` PTX.
"""

from __future__ import annotations

import torch

_VOCAB = 248_320
_SS = 7
_TH = 1024
_SMEM_BYTES = _SS * _TH * 16 + 8192

_CUTE_AVAILABLE = False
try:
    import cutlass
    import cutlass.cute as cute
    import triton
    from cutlass import Float32, Int32, Int64, Uint32
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op

    try:
        from cutlass.memory import SmemAllocator as _SmemAllocator
    except ImportError:
        from cutlass.utils import SmemAllocator as _SmemAllocator

    from ..arch import cute_compile_options, sm_count
    from ..cute_ptx_math import _add_rn
    from ..cute_ptx_mem import ld_global_nc_u64

    _CUTE_AVAILABLE = True
except Exception:
    pass


def _resolve_triton_linear_reduce() -> bool | None:
    if not _CUTE_AVAILABLE:
        return None
    parts = triton.__version__.split("+")[0].split(".")
    if len(parts) < 2:
        return None
    try:
        ver = (int(parts[0]), int(parts[1]))
    except ValueError:
        return None
    if ver == (3, 6):
        return True
    if ver == (3, 8):
        return False
    return None


if _CUTE_AVAILABLE:

    @dsl_user_op
    def _ld_v4(a, mode: cutlass.Constexpr[int] = 0, *, loc=None, ip=None):
        asm = {
            1: "ld.global.nc.L1::evict_first.v4.u32 {$0,$1,$2,$3}, [$4];",
            2: "ld.global.nc.L1::no_allocate.v4.u32 {$0,$1,$2,$3}, [$4];",
            3: "ld.global.nc.L1::evict_last.v4.u32 {$0,$1,$2,$3}, [$4];",
            4: "ld.global.cs.v4.u32 {$0,$1,$2,$3}, [$4];",
        }[int(mode)]
        u32 = Uint32.mlir_type
        st = llvm.StructType.get_literal([u32] * 4)
        r = llvm.inline_asm(
            st, [Int64(a).ir_value(loc=loc, ip=ip)], asm, "=r,=r,=r,=r,l",
            has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
        )
        return tuple(Uint32(llvm.extractvalue(u32, r, [i], loc=loc, ip=ip)) for i in range(4))

    @dsl_user_op
    def _st_sv4(a: Uint32, u0: Uint32, u1: Uint32, u2: Uint32, u3: Uint32, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [
                Uint32(a).ir_value(loc=loc, ip=ip),
                Uint32(u0).ir_value(loc=loc, ip=ip),
                Uint32(u1).ir_value(loc=loc, ip=ip),
                Uint32(u2).ir_value(loc=loc, ip=ip),
                Uint32(u3).ir_value(loc=loc, ip=ip),
            ],
            "st.shared.v4.u32 [$0], {$1,$2,$3,$4};",
            "r,r,r,r,r",
            has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
        )

    @dsl_user_op
    def _ld_sv4(a: Uint32, *, loc=None, ip=None):
        u32 = Uint32.mlir_type
        st = llvm.StructType.get_literal([u32] * 4)
        r = llvm.inline_asm(
            st, [Uint32(a).ir_value(loc=loc, ip=ip)], "ld.shared.v4.u32 {$0,$1,$2,$3}, [$4];",
            "=r,=r,=r,=r,r", has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
        )
        return tuple(Uint32(llvm.extractvalue(u32, r, [i], loc=loc, ip=ip)) for i in range(4))

    @dsl_user_op
    def _ld_u16_f32(a, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                Float32.mlir_type, [Int64(a).ir_value(loc=loc, ip=ip)],
                "{ .reg .b16 %h; ld.global.nc.b16 %h, [$1]; mov.b32 $0, {0, %h}; }",
                "=f,l", has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
            )
        )

    @dsl_user_op
    def _bf16x2_f32(u: Uint32, *, loc=None, ip=None):
        f32 = Float32.mlir_type
        st = llvm.StructType.get_literal([f32, f32])
        r = llvm.inline_asm(
            st, [Uint32(u).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 %lo, %hi; shl.b32 %lo, $2, 16; and.b32 %hi, $2, 0xffff0000; mov.b32 $0, %lo; mov.b32 $1, %hi; }",
            "=f,=f,r", has_side_effects=False, is_align_stack=False, loc=loc, ip=ip,
        )
        return Float32(llvm.extractvalue(f32, r, [0], loc=loc, ip=ip)), Float32(llvm.extractvalue(f32, r, [1], loc=loc, ip=ip))

    @dsl_user_op
    def _max_bf16x2(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            llvm.inline_asm(
                Uint32.mlir_type, [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
                "max.bf16x2 $0, $1, $2;", "=r,r,r", has_side_effects=False, is_align_stack=False, loc=loc, ip=ip,
            )
        )

    @dsl_user_op
    def _sm_ex2(x: Float32, m: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                Float32.mlir_type, [Float32(x).ir_value(loc=loc, ip=ip), Float32(m).ir_value(loc=loc, ip=ip)],
                "{ .reg .f32 %d, %p; sub.f32 %d, $1, $2; mul.f32 %p, %d, 0f3FB8AA3B; ex2.approx.ftz.f32 $0, %p; }",
                "=f,f,f", has_side_effects=False, is_align_stack=False, loc=loc, ip=ip,
            )
        )

    @dsl_user_op
    def _st_f32(a, v: Float32, *, loc=None, ip=None):
        llvm.inline_asm(
            None, [Int64(a).ir_value(loc=loc, ip=ip), Float32(v).ir_value(loc=loc, ip=ip)],
            "st.global.f32 [$0], $1;", "l,f", has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
        )

    @dsl_user_op
    def _shfl_xor(v: Float32, m: Int32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                Float32.mlir_type, [Float32(v).ir_value(loc=loc, ip=ip), Int32(m).ir_value(loc=loc, ip=ip)],
                "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                "=f,f,r", has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
            )
        )

    @dsl_user_op
    def _fmax(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                Float32.mlir_type, [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
                "max.f32 $0, $1, $2;", "=f,f,f", has_side_effects=False, is_align_stack=False, loc=loc, ip=ip,
            )
        )

    @dsl_user_op
    def _nv_logf_ptx(x: Float32, *, loc=None, ip=None) -> Float32:
        ptx = """{
            .reg .pred %p2, %p3, %p7;
            .reg .f32 %r1, %r11, %r12, %r15f, %r16, %r17, %r18, %r19, %r20, %r21, %r22, %r23, %r24, %r25, %r26, %r27, %r28, %r29, %r30, %r31, %r32, %r33, %r34, %r35, %r36, %r37, %r38, %r39, %r40, %r47;
            .reg .s32 %r1i, %r13, %r14, %r15;
            .reg .u32 %r1u;
            setp.lt.f32 %p2, $1, 0f00800000;
            mul.f32 %r11, $1, 0f4B000000;
            selp.f32 %r1, %r11, $1, %p2;
            selp.f32 %r12, 0fC1B80000, 0f00000000, %p2;
            mov.b32 %r1i, %r1;
            add.s32 %r13, %r1i, -1059760811;
            and.b32 %r14, %r13, -8388608;
            sub.s32 %r15, %r1i, %r14;
            cvt.rn.f32.s32 %r16, %r14;
            mov.b32 %r17, 0f34000000;
            fma.rn.ftz.f32 %r18, %r16, %r17, %r12;
            mov.b32 %r15f, %r15;
            add.f32 %r19, %r15f, 0fBF800000;
            mov.b32 %r20, 0f3E1039F6; mov.b32 %r21, 0fBE055027; fma.rn.ftz.f32 %r22, %r21, %r19, %r20;
            mov.b32 %r23, 0fBDF8CDCC; fma.rn.ftz.f32 %r24, %r22, %r19, %r23;
            mov.b32 %r25, 0f3E0F2955; fma.rn.ftz.f32 %r26, %r24, %r19, %r25;
            mov.b32 %r27, 0fBE2AD8B9; fma.rn.ftz.f32 %r28, %r26, %r19, %r27;
            mov.b32 %r29, 0f3E4CED0B; fma.rn.ftz.f32 %r30, %r28, %r19, %r29;
            mov.b32 %r31, 0fBE7FFF22; fma.rn.ftz.f32 %r32, %r30, %r19, %r31;
            mov.b32 %r33, 0f3EAAAA78; fma.rn.ftz.f32 %r34, %r32, %r19, %r33;
            mov.b32 %r35, 0fBF000000; fma.rn.ftz.f32 %r36, %r34, %r19, %r35;
            mul.f32 %r37, %r19, %r36; fma.rn.ftz.f32 %r38, %r37, %r19, %r19;
            mov.b32 %r39, 0f3F317218; fma.rn.ftz.f32 %r47, %r18, %r39, %r38;
            mov.b32 %r1u, %r1; setp.lt.u32 %p3, %r1u, 2139095040; @%p3 bra L_LO;
            mov.b32 %r40, 0f7F800000; fma.rn.ftz.f32 %r47, %r1, %r40, %r40;
        L_LO:
            setp.eq.f32 %p7, %r1, 0f00000000; selp.f32 $0, 0fFF800000, %r47, %p7;
        }"""
        return Float32(
            llvm.inline_asm(
                Float32.mlir_type, [Float32(x).ir_value(loc=loc, ip=ip)],
                ptx, "=f,f", has_side_effects=False, is_align_stack=False, loc=loc, ip=ip,
            )
        )

    def _sum_v4_tri(u0, u1, u2, u3, gm: Float32, linear: bool) -> Float32:
        f0, f1 = _bf16x2_f32(u0)
        f2, f3 = _bf16x2_f32(u1)
        f4, f5 = _bf16x2_f32(u2)
        f6, f7 = _bf16x2_f32(u3)
        e0 = _sm_ex2(f0, gm)
        e1 = _sm_ex2(f1, gm)
        e2 = _sm_ex2(f2, gm)
        e3 = _sm_ex2(f3, gm)
        e4 = _sm_ex2(f4, gm)
        e5 = _sm_ex2(f5, gm)
        e6 = _sm_ex2(f6, gm)
        e7 = _sm_ex2(f7, gm)
        if cutlass.const_expr(linear):
            return _add_rn(_add_rn(_add_rn(_add_rn(_add_rn(_add_rn(_add_rn(e0, e1), e2), e3), e4), e5), e6), e7)
        return _add_rn(_add_rn(_add_rn(e0, e2), _add_rn(e4, e6)), _add_rn(_add_rn(e1, e3), _add_rn(e5, e7)))

    class _SM100SelectedLogprob0UlpSB7K4:
        """Persistent 1-launch 0-ULP kernel (SB7_K4_cs_na: P1_SM=cs, P1_L2=evict_last, P2_L2=no_allocate)."""

        def __init__(self, nc: int, linear: bool):
            self.NC = int(nc)
            self.LIN = bool(linear)

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mTok: cute.Tensor,
            mOut: cute.Tensor,
            rows: Int32,
            stride_elems: Int64,
            stream,
        ):
            self.kernel(mX, mTok, mOut, rows, stride_elems).launch(
                grid=(Int32(self.NC), 1, 1),
                block=(_TH, 1, 1),
                smem=_SMEM_BYTES,
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.kernel
        def kernel(self, mX, mTok, mOut, rows: Int32, stride_elems: Int64):
            NC: cutlass.Constexpr[int] = self.NC
            LIN: cutlass.Constexpr[bool] = self.LIN
            # P1S=4 (cs), P1L=3 (L1::evict_last), P2L=2 (L1::no_allocate)
            row0 = cute.arch.block_idx()[0]
            if row0 < rows:
                tidx = cute.arch.thread_idx()[0]
                grp = tidx >> Int32(7)
                gtid = tidx & Int32(127)
                wid = tidx >> Int32(5)
                lane = tidx & Int32(31)
                smem = _SmemAllocator()
                s_sb = smem.allocate_tensor(Uint32, cute.make_layout((_SS * 4096,)))
                sb_b = Uint32(s_sb.iterator.toint())
                s_mw = smem.allocate_tensor(Float32, cute.make_layout((32,)))
                s_cm = smem.allocate_tensor(Float32, cute.make_layout((2,)))
                s_psum = smem.allocate_tensor(Float32, cute.make_layout((2 * 248,)))
                s_wsum = smem.allocate_tensor(Float32, cute.make_layout((31 * 32,)))
                x_base = Int64(mX.iterator.toint())
                row_stride_b = stride_elems * Int64(2)

                # Prologue: K=4 batched Pass 1 for row0 (fills s_sb[0..6] via cs).
                r_cur = row0
                x_cur = x_base + Int64(r_cur) * row_stride_b
                mp_acc = Uint32(0xFF80FF80)
                sp_cb = Int64(grp * Int32(1024) + gtid * Int32(8)) * Int64(2)
                pa0, pa1, pa2, pa3 = _ld_v4(x_cur + sp_cb, 4)
                pb0, pb1, pb2, pb3 = _ld_v4(x_cur + sp_cb + Int64(16384), 4)
                pc0, pc1, pc2, pc3 = _ld_v4(x_cur + sp_cb + Int64(32768), 4)
                pd0, pd1, pd2, pd3 = _ld_v4(x_cur + sp_cb + Int64(49152), 4)
                psa = sb_b + Uint32(tidx * Int32(16))
                _st_sv4(psa, pa0, pa1, pa2, pa3)
                _st_sv4(psa + Uint32(16384), pb0, pb1, pb2, pb3)
                _st_sv4(psa + Uint32(32768), pc0, pc1, pc2, pc3)
                _st_sv4(psa + Uint32(49152), pd0, pd1, pd2, pd3)
                mp_acc = _max_bf16x2(mp_acc, _max_bf16x2(_max_bf16x2(pa0, pa1), _max_bf16x2(pa2, pa3)))
                mp_acc = _max_bf16x2(mp_acc, _max_bf16x2(_max_bf16x2(pb0, pb1), _max_bf16x2(pb2, pb3)))
                mp_acc = _max_bf16x2(mp_acc, _max_bf16x2(_max_bf16x2(pc0, pc1), _max_bf16x2(pc2, pc3)))
                mp_acc = _max_bf16x2(mp_acc, _max_bf16x2(_max_bf16x2(pd0, pd1), _max_bf16x2(pd2, pd3)))
                for spr in range(Int32(4), Int32(_SS)):
                    spr_cb = Int64((spr * Int32(8) + grp) * Int32(1024) + gtid * Int32(8)) * Int64(2)
                    pru0, pru1, pru2, pru3 = _ld_v4(x_cur + spr_cb, 4)
                    mp_acc = _max_bf16x2(mp_acc, _max_bf16x2(_max_bf16x2(pru0, pru1), _max_bf16x2(pru2, pru3)))
                    _st_sv4(sb_b + Uint32(spr * Int32(16384) + tidx * Int32(16)), pru0, pru1, pru2, pru3)
                for sq4 in range(Int32(_SS), Int32(27), Int32(4)):
                    sq_cb = Int64((sq4 * Int32(8) + grp) * Int32(1024) + gtid * Int32(8)) * Int64(2)
                    qa0, qa1, qa2, qa3 = _ld_v4(x_cur + sq_cb, 3)
                    qb0, qb1, qb2, qb3 = _ld_v4(x_cur + sq_cb + Int64(16384), 3)
                    qc0, qc1, qc2, qc3 = _ld_v4(x_cur + sq_cb + Int64(32768), 3)
                    qd0, qd1, qd2, qd3 = _ld_v4(x_cur + sq_cb + Int64(49152), 3)
                    mp_acc = _max_bf16x2(mp_acc, _max_bf16x2(_max_bf16x2(qa0, qa1), _max_bf16x2(qa2, qa3)))
                    mp_acc = _max_bf16x2(mp_acc, _max_bf16x2(_max_bf16x2(qb0, qb1), _max_bf16x2(qb2, qb3)))
                    mp_acc = _max_bf16x2(mp_acc, _max_bf16x2(_max_bf16x2(qc0, qc1), _max_bf16x2(qc2, qc3)))
                    mp_acc = _max_bf16x2(mp_acc, _max_bf16x2(_max_bf16x2(qd0, qd1), _max_bf16x2(qd2, qd3)))
                for sqr in range(Int32(27), Int32(31)):
                    qrt = sqr * Int32(8) + grp
                    if qrt < Int32(243):
                        qrc = qrt * Int32(1024) + gtid * Int32(8)
                        if qrc < Int32(_VOCAB):
                            qru0, qru1, qru2, qru3 = _ld_v4(x_cur + Int64(qrc) * Int64(2), 3)
                            mp_acc = _max_bf16x2(mp_acc, _max_bf16x2(_max_bf16x2(qru0, qru1), _max_bf16x2(qru2, qru3)))

                f0, f1 = _bf16x2_f32(mp_acc)
                mt = _fmax(f0, f1)
                for mask in (16, 8, 4, 2, 1):
                    mt = _fmax(mt, _shfl_xor(mt, Int32(mask)))
                if lane == Int32(0):
                    s_mw[wid] = mt
                cute.arch.barrier()
                if wid == Int32(0):
                    gm0 = s_mw[lane]
                    for mask in (16, 8, 4, 2, 1):
                        gm0 = _fmax(gm0, _shfl_xor(gm0, Int32(mask)))
                    if lane == Int32(0):
                        s_cm[Int32(0)] = gm0
                cute.arch.barrier()
                gm_cur = s_cm[Int32(0)]

                # Steady-state persistent loop: Pass 1(r_nxt) || Pass 2(r_cur) overlapped!
                it = Int32(0)
                while r_cur + Int32(NC) < rows:
                    ping = it & Int32(1)
                    pong = ping ^ Int32(1)
                    r_nxt = r_cur + Int32(NC)
                    x_cur = x_base + Int64(r_cur) * row_stride_b
                    x_nxt = x_base + Int64(r_nxt) * row_stride_b
                    mp_nxt = Uint32(0xFF80FF80)

                    # SMEM steps 0..3 (K=4 batched, WAR-safe in-place overwrite).
                    s4_cb0 = Int64(grp * Int32(1024) + gtid * Int32(8)) * Int64(2)
                    s4_na0, s4_na1, s4_na2, s4_na3 = _ld_v4(x_nxt + s4_cb0, 4)
                    s4_nb0, s4_nb1, s4_nb2, s4_nb3 = _ld_v4(x_nxt + s4_cb0 + Int64(16384), 4)
                    s4_nc0, s4_nc1, s4_nc2, s4_nc3 = _ld_v4(x_nxt + s4_cb0 + Int64(32768), 4)
                    s4_nd0, s4_nd1, s4_nd2, s4_nd3 = _ld_v4(x_nxt + s4_cb0 + Int64(49152), 4)
                    s4_sa0 = sb_b + Uint32(tidx * Int32(16))
                    s4_ua0, s4_ua1, s4_ua2, s4_ua3 = _ld_sv4(s4_sa0)
                    s4_t0 = _sum_v4_tri(s4_ua0, s4_ua1, s4_ua2, s4_ua3, gm_cur, LIN)
                    s4_ub0, s4_ub1, s4_ub2, s4_ub3 = _ld_sv4(s4_sa0 + Uint32(16384))
                    s4_t1 = _sum_v4_tri(s4_ub0, s4_ub1, s4_ub2, s4_ub3, gm_cur, LIN)
                    s4_uc0, s4_uc1, s4_uc2, s4_uc3 = _ld_sv4(s4_sa0 + Uint32(32768))
                    s4_t2 = _sum_v4_tri(s4_uc0, s4_uc1, s4_uc2, s4_uc3, gm_cur, LIN)
                    s4_ud0, s4_ud1, s4_ud2, s4_ud3 = _ld_sv4(s4_sa0 + Uint32(49152))
                    s4_t3 = _sum_v4_tri(s4_ud0, s4_ud1, s4_ud2, s4_ud3, gm_cur, LIN)
                    mp_nxt = _max_bf16x2(mp_nxt, _max_bf16x2(_max_bf16x2(s4_na0, s4_na1), _max_bf16x2(s4_na2, s4_na3)))
                    _st_sv4(s4_sa0, s4_na0, s4_na1, s4_na2, s4_na3)
                    mp_nxt = _max_bf16x2(mp_nxt, _max_bf16x2(_max_bf16x2(s4_nb0, s4_nb1), _max_bf16x2(s4_nb2, s4_nb3)))
                    _st_sv4(s4_sa0 + Uint32(16384), s4_nb0, s4_nb1, s4_nb2, s4_nb3)
                    mp_nxt = _max_bf16x2(mp_nxt, _max_bf16x2(_max_bf16x2(s4_nc0, s4_nc1), _max_bf16x2(s4_nc2, s4_nc3)))
                    _st_sv4(s4_sa0 + Uint32(32768), s4_nc0, s4_nc1, s4_nc2, s4_nc3)
                    mp_nxt = _max_bf16x2(mp_nxt, _max_bf16x2(_max_bf16x2(s4_nd0, s4_nd1), _max_bf16x2(s4_nd2, s4_nd3)))
                    _st_sv4(s4_sa0 + Uint32(49152), s4_nd0, s4_nd1, s4_nd2, s4_nd3)
                    for mask in (16, 8, 4, 2, 1):
                        s4_t0 = _add_rn(s4_t0, _shfl_xor(s4_t0, Int32(mask)))
                    for mask in (16, 8, 4, 2, 1):
                        s4_t1 = _add_rn(s4_t1, _shfl_xor(s4_t1, Int32(mask)))
                    for mask in (16, 8, 4, 2, 1):
                        s4_t2 = _add_rn(s4_t2, _shfl_xor(s4_t2, Int32(mask)))
                    for mask in (16, 8, 4, 2, 1):
                        s4_t3 = _add_rn(s4_t3, _shfl_xor(s4_t3, Int32(mask)))
                    if lane == Int32(0):
                        s_wsum[wid] = s4_t0
                        s_wsum[Int32(32) + wid] = s4_t1
                        s_wsum[Int32(64) + wid] = s4_t2
                        s_wsum[Int32(96) + wid] = s4_t3
                    for s4r in range(Int32(4), Int32(_SS)):
                        s4r_cb = Int64((s4r * Int32(8) + grp) * Int32(1024) + gtid * Int32(8)) * Int64(2)
                        s4r_n0, s4r_n1, s4r_n2, s4r_n3 = _ld_v4(x_nxt + s4r_cb, 4)
                        s4r_a = sb_b + Uint32(s4r * Int32(16384) + tidx * Int32(16))
                        s4r_u0, s4r_u1, s4r_u2, s4r_u3 = _ld_sv4(s4r_a)
                        s4r_t = _sum_v4_tri(s4r_u0, s4r_u1, s4r_u2, s4r_u3, gm_cur, LIN)
                        mp_nxt = _max_bf16x2(mp_nxt, _max_bf16x2(_max_bf16x2(s4r_n0, s4r_n1), _max_bf16x2(s4r_n2, s4r_n3)))
                        _st_sv4(s4r_a, s4r_n0, s4r_n1, s4r_n2, s4r_n3)
                        for mask in (16, 8, 4, 2, 1):
                            s4r_t = _add_rn(s4r_t, _shfl_xor(s4r_t, Int32(mask)))
                        if lane == Int32(0):
                            s_wsum[s4r * Int32(32) + wid] = s4r_t

                    # L2 steps 7..26 (K=4 batched, P1L=evict_last, P2L=no_allocate).
                    for l4i in range(Int32(_SS), Int32(27), Int32(4)):
                        l4_cb0 = Int64((l4i * Int32(8) + grp) * Int32(1024) + gtid * Int32(8)) * Int64(2)
                        l4_na0, l4_na1, l4_na2, l4_na3 = _ld_v4(x_nxt + l4_cb0, 3)
                        l4_nb0, l4_nb1, l4_nb2, l4_nb3 = _ld_v4(x_nxt + l4_cb0 + Int64(16384), 3)
                        l4_nc0, l4_nc1, l4_nc2, l4_nc3 = _ld_v4(x_nxt + l4_cb0 + Int64(32768), 3)
                        l4_nd0, l4_nd1, l4_nd2, l4_nd3 = _ld_v4(x_nxt + l4_cb0 + Int64(49152), 3)
                        l4_ua0, l4_ua1, l4_ua2, l4_ua3 = _ld_v4(x_cur + l4_cb0, 2)
                        l4_t0 = _sum_v4_tri(l4_ua0, l4_ua1, l4_ua2, l4_ua3, gm_cur, LIN)
                        l4_ub0, l4_ub1, l4_ub2, l4_ub3 = _ld_v4(x_cur + l4_cb0 + Int64(16384), 2)
                        l4_t1 = _sum_v4_tri(l4_ub0, l4_ub1, l4_ub2, l4_ub3, gm_cur, LIN)
                        l4_uc0, l4_uc1, l4_uc2, l4_uc3 = _ld_v4(x_cur + l4_cb0 + Int64(32768), 2)
                        l4_t2 = _sum_v4_tri(l4_uc0, l4_uc1, l4_uc2, l4_uc3, gm_cur, LIN)
                        l4_ud0, l4_ud1, l4_ud2, l4_ud3 = _ld_v4(x_cur + l4_cb0 + Int64(49152), 2)
                        l4_t3 = _sum_v4_tri(l4_ud0, l4_ud1, l4_ud2, l4_ud3, gm_cur, LIN)
                        mp_nxt = _max_bf16x2(mp_nxt, _max_bf16x2(_max_bf16x2(l4_na0, l4_na1), _max_bf16x2(l4_na2, l4_na3)))
                        mp_nxt = _max_bf16x2(mp_nxt, _max_bf16x2(_max_bf16x2(l4_nb0, l4_nb1), _max_bf16x2(l4_nb2, l4_nb3)))
                        mp_nxt = _max_bf16x2(mp_nxt, _max_bf16x2(_max_bf16x2(l4_nc0, l4_nc1), _max_bf16x2(l4_nc2, l4_nc3)))
                        mp_nxt = _max_bf16x2(mp_nxt, _max_bf16x2(_max_bf16x2(l4_nd0, l4_nd1), _max_bf16x2(l4_nd2, l4_nd3)))
                        for mask in (16, 8, 4, 2, 1):
                            l4_t0 = _add_rn(l4_t0, _shfl_xor(l4_t0, Int32(mask)))
                        for mask in (16, 8, 4, 2, 1):
                            l4_t1 = _add_rn(l4_t1, _shfl_xor(l4_t1, Int32(mask)))
                        for mask in (16, 8, 4, 2, 1):
                            l4_t2 = _add_rn(l4_t2, _shfl_xor(l4_t2, Int32(mask)))
                        for mask in (16, 8, 4, 2, 1):
                            l4_t3 = _add_rn(l4_t3, _shfl_xor(l4_t3, Int32(mask)))
                        if lane == Int32(0):
                            s_wsum[l4i * Int32(32) + wid] = l4_t0
                            s_wsum[(l4i + Int32(1)) * Int32(32) + wid] = l4_t1
                            s_wsum[(l4i + Int32(2)) * Int32(32) + wid] = l4_t2
                            s_wsum[(l4i + Int32(3)) * Int32(32) + wid] = l4_t3
                    for l4r in range(Int32(27), Int32(30)):
                        l4r_cb = Int64((l4r * Int32(8) + grp) * Int32(1024) + gtid * Int32(8)) * Int64(2)
                        l4r_n0, l4r_n1, l4r_n2, l4r_n3 = _ld_v4(x_nxt + l4r_cb, 3)
                        l4r_u0, l4r_u1, l4r_u2, l4r_u3 = _ld_v4(x_cur + l4r_cb, 2)
                        l4r_t = _sum_v4_tri(l4r_u0, l4r_u1, l4r_u2, l4r_u3, gm_cur, LIN)
                        mp_nxt = _max_bf16x2(mp_nxt, _max_bf16x2(_max_bf16x2(l4r_n0, l4r_n1), _max_bf16x2(l4r_n2, l4r_n3)))
                        for mask in (16, 8, 4, 2, 1):
                            l4r_t = _add_rn(l4r_t, _shfl_xor(l4r_t, Int32(mask)))
                        if lane == Int32(0):
                            s_wsum[l4r * Int32(32) + wid] = l4r_t

                    # Tail step 30 (tiles 240..242).
                    tl_tile = Int32(240) + grp
                    tl_t = Float32(0.0)
                    if tl_tile < Int32(243):
                        tl_col = tl_tile * Int32(1024) + gtid * Int32(8)
                        if tl_col < Int32(_VOCAB):
                            tl_cb = Int64(tl_col) * Int64(2)
                            tl_n0, tl_n1, tl_n2, tl_n3 = _ld_v4(x_nxt + tl_cb, 3)
                            tl_u0, tl_u1, tl_u2, tl_u3 = _ld_v4(x_cur + tl_cb, 2)
                            tl_t = _sum_v4_tri(tl_u0, tl_u1, tl_u2, tl_u3, gm_cur, LIN)
                            mp_nxt = _max_bf16x2(mp_nxt, _max_bf16x2(_max_bf16x2(tl_n0, tl_n1), _max_bf16x2(tl_n2, tl_n3)))
                    for mask in (16, 8, 4, 2, 1):
                        tl_t = _add_rn(tl_t, _shfl_xor(tl_t, Int32(mask)))
                    if lane == Int32(0):
                        s_wsum[Int32(30 * 32) + wid] = tl_t

                    fn0, fn1 = _bf16x2_f32(mp_nxt)
                    mtn = _fmax(fn0, fn1)
                    for mask in (16, 8, 4, 2, 1):
                        mtn = _fmax(mtn, _shfl_xor(mtn, Int32(mask)))
                    if lane == Int32(0):
                        s_mw[wid] = mtn
                    cute.arch.barrier()
                    ps_off = ping * Int32(248)
                    if tidx < Int32(243):
                        fst = tidx >> Int32(3)
                        fg = tidx & Int32(7)
                        fb = fst * Int32(32) + fg * Int32(4)
                        s_psum[ps_off + tidx] = _add_rn(
                            _add_rn(s_wsum[fb], s_wsum[fb + Int32(2)]),
                            _add_rn(s_wsum[fb + Int32(1)], s_wsum[fb + Int32(3)]),
                        )
                    if wid == Int32(0):
                        gmn = s_mw[lane]
                        for mask in (16, 8, 4, 2, 1):
                            gmn = _fmax(gmn, _shfl_xor(gmn, Int32(mask)))
                        if lane == Int32(0):
                            s_cm[pong] = gmn
                    cute.arch.barrier()
                    if tidx == Int32(0):
                        se = Float32(0.0)
                        for ft in range(Int32(0), Int32(243)):
                            se = _add_rn(se, s_psum[ps_off + ft])
                        lse = _nv_logf_ptx(se)
                        tok = ld_global_nc_u64(Int64(mTok.iterator.toint()) + Int64(r_cur) * Int64(8))
                        if tok >= Int64(0) and tok < Int64(_VOCAB):
                            sel = _ld_u16_f32(x_cur + tok * Int64(2))
                            _st_f32(Int64(mOut.iterator.toint()) + Int64(r_cur) * Int64(4), (sel - gm_cur) - lse)
                        else:
                            _st_f32(Int64(mOut.iterator.toint()) + Int64(r_cur) * Int64(4), Float32(float("-inf")))
                    gm_cur = s_cm[pong]
                    r_cur = r_nxt
                    it += Int32(1)

                # Epilogue: final row r_cur.
                ep_ping = it & Int32(1)
                ep_x = x_base + Int64(r_cur) * row_stride_b
                for es in range(Int32(0), Int32(_SS)):
                    eu0, eu1, eu2, eu3 = _ld_sv4(sb_b + Uint32(es * Int32(16384) + tidx * Int32(16)))
                    et = _sum_v4_tri(eu0, eu1, eu2, eu3, gm_cur, LIN)
                    for mask in (16, 8, 4, 2, 1):
                        et = _add_rn(et, _shfl_xor(et, Int32(mask)))
                    if lane == Int32(0):
                        s_wsum[es * Int32(32) + wid] = et
                for eq4 in range(Int32(_SS), Int32(27), Int32(4)):
                    eq_cb = Int64((eq4 * Int32(8) + grp) * Int32(1024) + gtid * Int32(8)) * Int64(2)
                    ea0, ea1, ea2, ea3 = _ld_v4(ep_x + eq_cb, 2)
                    eb0, eb1, eb2, eb3 = _ld_v4(ep_x + eq_cb + Int64(16384), 2)
                    ec0, ec1, ec2, ec3 = _ld_v4(ep_x + eq_cb + Int64(32768), 2)
                    ed0, ed1, ed2, ed3 = _ld_v4(ep_x + eq_cb + Int64(49152), 2)
                    et0 = _sum_v4_tri(ea0, ea1, ea2, ea3, gm_cur, LIN)
                    et1 = _sum_v4_tri(eb0, eb1, eb2, eb3, gm_cur, LIN)
                    et2 = _sum_v4_tri(ec0, ec1, ec2, ec3, gm_cur, LIN)
                    et3 = _sum_v4_tri(ed0, ed1, ed2, ed3, gm_cur, LIN)
                    for mask in (16, 8, 4, 2, 1):
                        et0 = _add_rn(et0, _shfl_xor(et0, Int32(mask)))
                    for mask in (16, 8, 4, 2, 1):
                        et1 = _add_rn(et1, _shfl_xor(et1, Int32(mask)))
                    for mask in (16, 8, 4, 2, 1):
                        et2 = _add_rn(et2, _shfl_xor(et2, Int32(mask)))
                    for mask in (16, 8, 4, 2, 1):
                        et3 = _add_rn(et3, _shfl_xor(et3, Int32(mask)))
                    if lane == Int32(0):
                        s_wsum[eq4 * Int32(32) + wid] = et0
                        s_wsum[(eq4 + Int32(1)) * Int32(32) + wid] = et1
                        s_wsum[(eq4 + Int32(2)) * Int32(32) + wid] = et2
                        s_wsum[(eq4 + Int32(3)) * Int32(32) + wid] = et3
                for eq in range(Int32(27), Int32(31)):
                    eq_tile = eq * Int32(8) + grp
                    eq_t = Float32(0.0)
                    if eq_tile < Int32(243):
                        eq_col = eq_tile * Int32(1024) + gtid * Int32(8)
                        if eq_col < Int32(_VOCAB):
                            equ0, equ1, equ2, equ3 = _ld_v4(ep_x + Int64(eq_col) * Int64(2), 2)
                            eq_t = _sum_v4_tri(equ0, equ1, equ2, equ3, gm_cur, LIN)
                    for mask in (16, 8, 4, 2, 1):
                        eq_t = _add_rn(eq_t, _shfl_xor(eq_t, Int32(mask)))
                    if lane == Int32(0):
                        s_wsum[eq * Int32(32) + wid] = eq_t
                cute.arch.barrier()
                ep_off = ep_ping * Int32(248)
                if tidx < Int32(243):
                    efst = tidx >> Int32(3)
                    efg = tidx & Int32(7)
                    efb = efst * Int32(32) + efg * Int32(4)
                    s_psum[ep_off + tidx] = _add_rn(
                        _add_rn(s_wsum[efb], s_wsum[efb + Int32(2)]),
                        _add_rn(s_wsum[efb + Int32(1)], s_wsum[efb + Int32(3)]),
                    )
                cute.arch.barrier()
                if tidx == Int32(0):
                    ese = Float32(0.0)
                    for eft in range(Int32(0), Int32(243)):
                        ese = _add_rn(ese, s_psum[ep_off + eft])
                    else_ = _nv_logf_ptx(ese)
                    etok = ld_global_nc_u64(Int64(mTok.iterator.toint()) + Int64(r_cur) * Int64(8))
                    if etok >= Int64(0) and etok < Int64(_VOCAB):
                        esel = _ld_u16_f32(ep_x + etok * Int64(2))
                        _st_f32(Int64(mOut.iterator.toint()) + Int64(r_cur) * Int64(4), (esel - gm_cur) - else_)
                    else:
                        _st_f32(Int64(mOut.iterator.toint()) + Int64(r_cur) * Int64(4), Float32(float("-inf")))


_COMPILED_CACHE: dict[tuple[int, int, bool], object] = {}


def try_launch_sm100_selected_logprobs_0ulp_cute(
    logits_2d: torch.Tensor,
    token_ids: torch.Tensor,
    output: torch.Tensor,
    *,
    num_token_ids: int,
    max_contiguous_4: bool,
    split_max_rows: int,
    precomputed_row_max: torch.Tensor | None,
    softcap_val: float,
) -> bool:
    """Return True if launched via exact 0-ULP persistent CuTe DSL kernel, else False to use Triton."""
    if not _CUTE_AVAILABLE:
        return False
    if (
        not logits_2d.is_cuda
        or logits_2d.dtype is not torch.bfloat16
        or logits_2d.shape[1] != _VOCAB
        or softcap_val != 0.0
        or precomputed_row_max is not None
        or num_token_ids != 1
        or max_contiguous_4
    ):
        return False
    num_rows = int(logits_2d.shape[0])
    if num_rows < 256 or num_rows > split_max_rows:
        return False
    if (
        logits_2d.stride(1) != 1
        or (logits_2d.data_ptr() & 15) != 0
        or (logits_2d.stride(0) & 7) != 0
        or not token_ids.is_cuda
        or token_ids.dtype is not torch.int64
        or not token_ids.is_contiguous()
        or (token_ids.data_ptr() & 7) != 0
        or token_ids.numel() != num_rows
        or not output.is_cuda
        or output.dtype is not torch.float32
        or not output.is_contiguous()
        or (output.data_ptr() & 15) != 0
        or output.numel() != num_rows
    ):
        return False
    dev = logits_2d.device
    linear = _resolve_triton_linear_reduce()
    if linear is None:
        return False
    cap = torch.cuda.get_device_capability(dev)
    if cap not in ((10, 0), (10, 3)):
        return False
    props = torch.cuda.get_device_properties(dev)
    if props.shared_memory_per_multiprocessor < _SMEM_BYTES:
        return False
    nsm = sm_count(dev)
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    with torch.cuda.device(dev):
        key = (dev_idx, nsm, linear)
        compiled = _COMPILED_CACHE.get(key)
        if compiled is None:
            f_x = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (cute.sym_int64(), _VOCAB), (cute.sym_int64(), 1), assumed_align=16
            )
            f_y = cute.runtime.make_fake_tensor(cutlass.Int64, (cute.sym_int64(),), (1,), assumed_align=8)
            f_o = cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int64(),), (1,), assumed_align=16)
            fs = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            k = _SM100SelectedLogprob0UlpSB7K4(nsm, linear)
            compiled = cute.compile(k, f_x, f_y, f_o, Int32(512), Int64(_VOCAB), fs, options=cute_compile_options(dev))
            _COMPILED_CACHE[key] = compiled
        out_1d = output if output.ndim == 1 else output.reshape(-1)
        tok_1d = token_ids if token_ids.ndim == 1 else token_ids.reshape(-1)
        compiled(logits_2d, tok_1d, out_1d, num_rows, int(logits_2d.stride(0)))
    return True
