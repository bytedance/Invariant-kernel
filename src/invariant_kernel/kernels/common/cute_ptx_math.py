# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared CuTe DSL inline-PTX floating-point, atomic, DSMEM, and warp-MMA primitives for 0-ULP SM100 kernels."""

from __future__ import annotations

import math
import struct

import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir as _mlir_ir
from cutlass._mlir.dialects import arith, llvm, math as mlir_math
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.typing import Float32, Int32, Int64, Uint32

# Exact IEEE-754 float32 UE8M0 amax floors:
# - Forward Pass-1 MUST keep 1e-4 (0f38D1B717) for bit-exact 0-ULP rollout-vs-trainer parity.
# - Backward-only quantizers use 1e-12 (0f2B8CBCCC) so tiny RL gradients (~1e-8..1e-10) stay in
#   normal E4M3 range instead of flushing to subnormal/zero below 3.7e-9 / 2.3e-10.
UE8M0_AMAX_FLOOR_FWD: float = 1e-4
UE8M0_AMAX_FLOOR_FWD_HEX: str = "0f38D1B717"
UE8M0_AMAX_FLOOR_BWD: float = 1e-12
UE8M0_AMAX_FLOOR_BWD_HEX: str = "0f2B8CBCCC"


def _resolve_ue8m0_amax_floor_hex(
    amax_floor: float = UE8M0_AMAX_FLOOR_FWD,
    amax_floor_hex: str | None = None,
) -> str:
    """Resolve a compile-time UE8M0 ``amax_floor`` to its exact PTX ``0fXXXXXXXX`` hex literal."""
    if amax_floor_hex is not None:
        if (
            not isinstance(amax_floor_hex, str)
            or len(amax_floor_hex) != 10
            or not amax_floor_hex.startswith("0f")
        ):
            raise ValueError(f"Invalid PTX float32 hex literal: {amax_floor_hex!r}")
        int(amax_floor_hex[2:], 16)
        return amax_floor_hex
    val = float(amax_floor)
    if val == UE8M0_AMAX_FLOOR_FWD:
        return UE8M0_AMAX_FLOOR_FWD_HEX
    if val == UE8M0_AMAX_FLOOR_BWD:
        return UE8M0_AMAX_FLOOR_BWD_HEX
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"UE8M0 amax_floor must be finite and positive, got {val!r}")
    bits = struct.unpack("<I", struct.pack("<f", val))[0]
    return f"0f{bits:08X}"


@dsl_user_op
def _add_rn(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
        )
    )


@dsl_user_op
def _sub_rn(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "sub.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
        )
    )


@dsl_user_op
def _mul_rn(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
        )
    )


@dsl_user_op
def _fma_rn(a, b, c, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
                cutlass.Float32(c).ir_value(loc=loc, ip=ip),
            ],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            has_side_effects=False,
        )
    )


@dsl_user_op
def _div_full(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "div.full.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
        )
    )


@dsl_user_op
def _div_approx(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "div.approx.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
        )
    )


@dsl_user_op
def _ex2_ftz(a, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
        )
    )


@dsl_user_op
def _ex2_noftz(a, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
            "ex2.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
        )
    )


@dsl_user_op
def _lg2_ftz(a, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
            "lg2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
        )
    )


@dsl_user_op
def _cvt_bf16_rn(a, *, loc=None, ip=None):
    return cutlass.BFloat16(
        llvm.inline_asm(
            cutlass.BFloat16.mlir_type,
            [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16.f32 $0, $1;",
            "=h,f",
            has_side_effects=False,
        )
    )


@dsl_user_op
def _rcp_rn(a, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
            "rcp.rn.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _nv_log2f(a, *, loc=None, ip=None):
    """Bitwise-identical to CUDA __nv_log2f compiled with --fmad=false."""
    res = llvm.inline_asm(
        cutlass.Float32.mlir_type,
        [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
        """{
            .reg .pred p<4>;
            .reg .b32 r<30>;
            mov.b32 r0, $1;
            setp.lt.f32 p0, r0, 0f00800000;
            mul.rn.f32 r1, r0, 0f4B000000;
            selp.f32 r2, r1, r0, p0;
            selp.f32 r3, 0fC1B80000, 0f00000000, p0;
            add.s32 r4, r2, -1060439283;
            and.b32 r5, r4, -8388608;
            sub.s32 r6, r2, r5;
            cvt.rn.f32.s32 r7, r5;
            fma.rn.f32 r8, r7, 0f34000000, r3;
            add.rn.f32 r9, r6, 0fBF800000;
            fma.rn.f32 r10, r9, 0f3DC6B27F, 0fBE2C7F30;
            fma.rn.f32 r11, r10, r9, 0f3E2FCF2A;
            fma.rn.f32 r12, r11, r9, 0fBE374E43;
            fma.rn.f32 r13, r12, r9, 0f3E520BF4;
            fma.rn.f32 r14, r13, r9, 0fBE763C8B;
            fma.rn.f32 r15, r14, r9, 0f3E93BF99;
            fma.rn.f32 r16, r15, r9, 0fBEB8AA49;
            fma.rn.f32 r17, r16, r9, 0f3EF6384A;
            fma.rn.f32 r18, r17, r9, 0fBF38AA3B;
            mul.rn.f32 r19, r9, r18;
            mul.rn.f32 r20, r9, r19;
            fma.rn.f32 r21, r9, 0f3FB8AA3B, r20;
            add.rn.f32 r22, r8, r21;
            setp.gt.u32 p1, r2, 2139095039;
            fma.rn.f32 r23, r2, 0f7F800000, 0f7F800000;
            selp.f32 r24, r23, r22, p1;
            setp.eq.f32 p2, r2, 0f00000000;
            selp.f32 $0, 0fFF800000, r24, p2;
        }""",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _nv_logf(a, *, loc=None, ip=None):
    """Bitwise-identical to Triton gl.log(x) / CUDA __nv_logf on SM100."""
    res = llvm.inline_asm(
        cutlass.Float32.mlir_type,
        [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
        """{
            .reg .pred p<4>;
            .reg .b32 r<26>;
            mov.b32 r0, $1;
            setp.lt.f32 p0, r0, 0f00800000;
            mul.f32 r1, r0, 0f4B000000;
            selp.f32 r2, r1, r0, p0;
            selp.f32 r3, 0fC1B80000, 0f00000000, p0;
            add.s32 r4, r2, -1059760811;
            and.b32 r5, r4, -8388608;
            sub.s32 r6, r2, r5;
            cvt.rn.f32.s32 r7, r5;
            fma.rn.ftz.f32 r8, r7, 0f34000000, r3;
            add.f32 r9, r6, 0fBF800000;
            fma.rn.ftz.f32 r10, 0fBE055027, r9, 0f3E1039F6;
            fma.rn.ftz.f32 r11, r10, r9, 0fBDF8CDCC;
            fma.rn.ftz.f32 r12, r11, r9, 0f3E0F2955;
            fma.rn.ftz.f32 r13, r12, r9, 0fBE2AD8B9;
            fma.rn.ftz.f32 r14, r13, r9, 0f3E4CED0B;
            fma.rn.ftz.f32 r15, r14, r9, 0fBE7FFF22;
            fma.rn.ftz.f32 r16, r15, r9, 0f3EAAAA78;
            fma.rn.ftz.f32 r17, r16, r9, 0fBF000000;
            mul.f32 r18, r9, r17;
            fma.rn.ftz.f32 r19, r18, r9, r9;
            fma.rn.ftz.f32 r20, r8, 0f3F317218, r19;
            setp.gt.u32 p1, r2, 2139095039;
            fma.rn.ftz.f32 r21, r2, 0f7F800000, 0f7F800000;
            selp.f32 r22, r21, r20, p1;
            setp.eq.f32 p2, r2, 0f00000000;
            selp.f32 $0, 0fFF800000, r22, p2;
        }""",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@cute.jit
def _f32_mul(a: Float32, b: Float32) -> Float32:
    return Float32(arith.mulf(a.ir_value(), b.ir_value()))


@cute.jit
def _f32_add(a: Float32, b: Float32) -> Float32:
    return Float32(arith.addf(a.ir_value(), b.ir_value()))


@cute.jit
def _f32_fma_uncontracted(a: Float32, b: Float32, c: Float32) -> Float32:
    return Float32(mlir_math.fma(a.ir_value(), b.ir_value(), c.ir_value()))


@cute.jit
def _atomic_add_i32(ptr, val: Int32) -> Int32:
    return Int32(
        llvm.inline_asm(
            cutlass._mlir.ir.IntegerType.get_signless(32),
            [ptr.llvm_ptr, val.ir_value()],
            "atom.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
        )
    )


@cute.jit
def _atomic_exch_i32(ptr, val: Int32) -> Int32:
    return Int32(
        llvm.inline_asm(
            cutlass._mlir.ir.IntegerType.get_signless(32),
            [ptr.llvm_ptr, val.ir_value()],
            "atom.global.exch.b32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
        )
    )


@dsl_user_op
def _ld_shared_cluster_f32(remote_addr, *, loc=None, ip=None):
    return Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [remote_addr.ir_value(loc=loc, ip=ip)],
            "ld.shared::cluster.f32 $0, [$1];",
            "=f,r",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_shared_cluster_v2_f32(remote_addr, *, loc=None, ip=None):
    f32 = _mlir_ir.F32Type.get()
    ret_ty = llvm.StructType.get_literal([f32, f32])
    addr_ir = remote_addr.ir_value(loc=loc, ip=ip)
    res = llvm.inline_asm(
        ret_ty,
        [addr_ir],
        "ld.shared::cluster.v2.f32 {$0, $1}, [$2];",
        "=f,=f,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    v0 = Float32(llvm.extractvalue(f32, res, [0], loc=loc, ip=ip))
    v1 = Float32(llvm.extractvalue(f32, res, [1], loc=loc, ip=ip))
    return v0, v1


@cute.jit
def _tcgen05_gemm_zero_init(mma_init, mma_acc, acc, tCrA, tCrB):
    cute.gemm(mma_init, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)
    for kb in cutlass.range_constexpr(1, cute.size(tCrA, mode=[2])):
        cute.gemm(mma_acc, acc, tCrA[None, None, kb], tCrB[None, None, kb], acc)


@dsl_user_op
def _ldmatrix_x4(smem_addr: Uint32, *, loc=None, ip=None):
    i32 = _mlir_ir.IntegerType.get_signless(32)
    ret_ty = llvm.StructType.get_literal([i32, i32, i32, i32])
    res = llvm.inline_asm(
        ret_ty,
        [smem_addr.ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(i32, res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(i32, res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(i32, res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(i32, res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ldmatrix_x4_trans(smem_addr: Uint32, *, loc=None, ip=None):
    i32 = _mlir_ir.IntegerType.get_signless(32)
    ret_ty = llvm.StructType.get_literal([i32, i32, i32, i32])
    res = llvm.inline_asm(
        ret_ty,
        [smem_addr.ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(i32, res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(i32, res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(i32, res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(i32, res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ldmatrix_x2(smem_addr: Uint32, *, loc=None, ip=None):
    i32 = _mlir_ir.IntegerType.get_signless(32)
    ret_ty = llvm.StructType.get_literal([i32, i32])
    res = llvm.inline_asm(
        ret_ty,
        [smem_addr.ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {$0, $1}, [$2];",
        "=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(i32, res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(i32, res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ldmatrix_x4_sync(smem_addr: Uint32, *, loc=None, ip=None):
    """Side-effecting ldmatrix.x4 (prevents LLVM reordering across SM100 mbarrier/fence)."""
    i32 = _mlir_ir.IntegerType.get_signless(32)
    ret_ty = llvm.StructType.get_literal([i32, i32, i32, i32])
    res = llvm.inline_asm(
        ret_ty,
        [Uint32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(i32, res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(i32, res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(i32, res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(i32, res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ldmatrix_x4_trans_sync(smem_addr: Uint32, *, loc=None, ip=None):
    """Side-effecting ldmatrix.x4.trans (prevents LLVM reordering across SM100 mbarrier/fence)."""
    i32 = _mlir_ir.IntegerType.get_signless(32)
    ret_ty = llvm.StructType.get_literal([i32, i32, i32, i32])
    res = llvm.inline_asm(
        ret_ty,
        [Uint32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(i32, res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(i32, res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(i32, res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(i32, res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ldmatrix_x2_sync(smem_addr: Uint32, *, loc=None, ip=None):
    """Side-effecting ldmatrix.x2 (prevents LLVM reordering across SM100 mbarrier/fence)."""
    i32 = _mlir_ir.IntegerType.get_signless(32)
    ret_ty = llvm.StructType.get_literal([i32, i32])
    res = llvm.inline_asm(
        ret_ty,
        [Uint32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {$0, $1}, [$2];",
        "=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(i32, res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(i32, res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ldmatrix_x2_trans(smem_addr: Uint32, *, loc=None, ip=None):
    """Side-effecting ldmatrix.x2.trans (prevents LLVM reordering across SM100 mbarrier/fence)."""
    i32 = _mlir_ir.IntegerType.get_signless(32)
    ret_ty = llvm.StructType.get_literal([i32, i32])
    res = llvm.inline_asm(
        ret_ty,
        [Uint32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {$0, $1}, [$2];",
        "=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(i32, res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(i32, res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _stmatrix_x2(smem_addr: Uint32, r0: Uint32, r1: Uint32, *, loc=None, ip=None):
    """Store 16x8 BF16 matrix from 2 packed BF16x2 registers to CTA shared memory."""
    llvm.inline_asm(
        None,
        [
            Uint32(smem_addr).ir_value(loc=loc, ip=ip),
            Uint32(r0).ir_value(loc=loc, ip=ip),
            Uint32(r1).ir_value(loc=loc, ip=ip),
        ],
        "stmatrix.sync.aligned.m8n8.x2.shared::cta.b16 [$0], {$1, $2};",
        "r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stmatrix_x4(
    smem_addr: Uint32,
    r0: Uint32,
    r1: Uint32,
    r2: Uint32,
    r3: Uint32,
    *,
    loc=None,
    ip=None,
):
    """Store 16x16 BF16 matrix from 4 packed BF16x2 registers to CTA shared memory."""
    llvm.inline_asm(
        None,
        [
            Uint32(smem_addr).ir_value(loc=loc, ip=ip),
            Uint32(r0).ir_value(loc=loc, ip=ip),
            Uint32(r1).ir_value(loc=loc, ip=ip),
            Uint32(r2).ir_value(loc=loc, ip=ip),
            Uint32(r3).ir_value(loc=loc, ip=ip),
        ],
        "stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mma_m16n8k16_bf16(
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    c0: Float32,
    c1: Float32,
    c2: Float32,
    c3: Float32,
    *,
    loc=None,
    ip=None,
):
    f32 = _mlir_ir.F32Type.get()
    ret_ty = llvm.StructType.get_literal([f32, f32, f32, f32])
    res = llvm.inline_asm(
        ret_ty,
        [
            Uint32(a0).ir_value(loc=loc, ip=ip),
            Uint32(a1).ir_value(loc=loc, ip=ip),
            Uint32(a2).ir_value(loc=loc, ip=ip),
            Uint32(a3).ir_value(loc=loc, ip=ip),
            Uint32(b0).ir_value(loc=loc, ip=ip),
            Uint32(b1).ir_value(loc=loc, ip=ip),
            Float32(c0).ir_value(loc=loc, ip=ip),
            Float32(c1).ir_value(loc=loc, ip=ip),
            Float32(c2).ir_value(loc=loc, ip=ip),
            Float32(c3).ir_value(loc=loc, ip=ip),
        ],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(f32, res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(f32, res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(f32, res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(f32, res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _pack_bf16x2(lo_f32: Float32, hi_f32: Float32, *, loc=None, ip=None) -> Uint32:
    """Pack (lo_f32, hi_f32) into a BF16x2 Uint32 using exact IEEE round-to-nearest-even."""
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [
                Float32(hi_f32).ir_value(loc=loc, ip=ip),
                Float32(lo_f32).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _unpack_bf16x2(u32_val: Uint32, *, loc=None, ip=None):
    """Unpack a BF16x2 Uint32 into (lo_f32, hi_f32)."""
    f32 = Float32.mlir_type
    struct_ty = llvm.StructType.get_literal([f32, f32])
    res = llvm.inline_asm(
        struct_ty,
        [Uint32(u32_val).ir_value(loc=loc, ip=ip)],
        """{
            .reg .u32 lo, hi;
            shl.b32 lo, $2, 16;
            and.b32 hi, $2, 0xffff0000;
            mov.b32 $0, lo;
            mov.b32 $1, hi;
        }""",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(f32, res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(f32, res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _round_bf16_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    """Round FP32 to BF16 (rn) and widen back to FP32."""
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Float32(val).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b16 h;
                cvt.rn.bf16.f32 h, $1;
                cvt.f32.bf16 $0, h;
            }""",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bar_warp_sync(mask: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(mask).ir_value(loc=loc, ip=ip)],
        "bar.warp.sync $0;",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _syncwarp(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "bar.warp.sync 0xffffffff;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _shfl_bfly_f32(val: Float32, offset: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [
                Float32(val).ir_value(loc=loc, ip=ip),
                Int32(offset).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
            "=f,f,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_bfly_s32(val: Int32, offset: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            Int32.mlir_type,
            [
                Int32(val).ir_value(loc=loc, ip=ip),
                Int32(offset).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_bfly_u32(val: Uint32, offset: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [
                Uint32(val).ir_value(loc=loc, ip=ip),
                Int32(offset).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_idx_f32(val: Float32, src_lane: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [
                Float32(val).ir_value(loc=loc, ip=ip),
                Int32(src_lane).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
            "=f,f,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_bfly_s64(val: Int64, offset: Int32, *, loc=None, ip=None) -> Int64:
    return Int64(
        llvm.inline_asm(
            Int64.mlir_type,
            [
                Int64(val).ir_value(loc=loc, ip=ip),
                Int32(offset).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .b32 lo, hi, olo, ohi; mov.b64 {lo, hi}, $1;"
            " shfl.sync.bfly.b32 olo, lo, $2, 31, 0xffffffff;"
            " shfl.sync.bfly.b32 ohi, hi, $2, 31, 0xffffffff;"
            " mov.b64 $0, {olo, ohi}; }",
            "=l,l,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_idx_s32(val: Int32, src_lane: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            Int32.mlir_type,
            [
                Int32(val).ir_value(loc=loc, ip=ip),
                Int32(src_lane).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_up_s32(val: Int32, offset: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            Int32.mlir_type,
            [
                Int32(val).ir_value(loc=loc, ip=ip),
                Int32(offset).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.up.b32 $0, $1, $2, 0, 0xffffffff;",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _match_any_sync_s32(val: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [Int32(val).ir_value(loc=loc, ip=ip)],
            "match.any.sync.b32 $0, $1, 0xffffffff;",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _popc_u32(val: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            Int32.mlir_type,
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            "popc.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ctz_u32(val: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            Int32.mlir_type,
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            "{ .reg .u32 rev; brev.b32 rev, $1; clz.b32 $0, rev; }",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rcp_approx_noftz_f32(a: Float32, *, loc=None, ip=None) -> Float32:
    """Non-FTZ reciprocal (verified 0-ULP vs div.rn.f32 across all 65,536 BF16 SiLU inputs)."""
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "rcp.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _abs_f32(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "abs.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _max_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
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
def _min_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "min.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bitcast_f32_to_i32(a: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            Int32.mlir_type,
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bitcast_i32_to_f32(a: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Int32(a).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _warp_sum_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    """5-step butterfly warp reduction using exact ``add.rn.f32``."""
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Float32(val).ir_value(loc=loc, ip=ip)],
            """{
                .reg .f32 t, a;
                mov.f32 a, $1;
                shfl.sync.bfly.b32 t, a, 16, 0x1f, 0xffffffff;
                add.rn.f32 a, a, t;
                shfl.sync.bfly.b32 t, a, 8, 0x1f, 0xffffffff;
                add.rn.f32 a, a, t;
                shfl.sync.bfly.b32 t, a, 4, 0x1f, 0xffffffff;
                add.rn.f32 a, a, t;
                shfl.sync.bfly.b32 t, a, 2, 0x1f, 0xffffffff;
                add.rn.f32 a, a, t;
                shfl.sync.bfly.b32 t, a, 1, 0x1f, 0xffffffff;
                add.rn.f32 $0, a, t;
            }""",
            "=f,f",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pack_halfwarp_exps(e_first, e_second, *, loc=None, ip=None):
    """Combine (e0, e2) on lane 0 with (e1, e3) on lane 16 into packed INT32 UE8M0."""
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [
                cutlass.Uint32(e_first).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(e_second).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .u32 half_p, other_p, hi_p;
                shl.b32 hi_p, $2, 16;
                or.b32 half_p, $1, hi_p;
                shfl.sync.bfly.b32 other_p, half_p, 16, 31, 0xffffffff;
                shl.b32 other_p, other_p, 8;
                or.b32 $0, half_p, other_p;
            }""",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _quant8_bf16_halfwarp_ue8m0_fast(
    u0,
    u1,
    u2,
    u3,
    *,
    amax_floor: float = UE8M0_AMAX_FLOOR_FWD,
    amax_floor_hex: str | None = None,
    loc=None,
    ip=None,
):
    """Exact 0-ULP 1x128 BF16->FP8 E4M3 + 3-insn bit-exact UE8M0 exponent."""
    floor_hex = _resolve_ue8m0_amax_floor_hex(amax_floor, amax_floor_hex)
    u32 = cutlass.Uint32.mlir_type
    struct_ty = llvm.StructType.get_literal([u32, u32, u32])
    ptx = """{
            .reg .u32 lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;
            .reg .f32 a0, a1, a2, a3, a4, a5, a6, a7;
            .reg .f32 m0, m1, m2, m3, mx, sh, inv_sc;
            .reg .u32 mx_bits, exp_bits, inv_bits;
            .reg .f32 q0, q1, q2, q3, q4, q5, q6, q7;
            .reg .b16 p0, p1, p2, p3;
            shl.b32 lo0, $3, 16;  and.b32 hi0, $3, 0xffff0000;
            shl.b32 lo1, $4, 16;  and.b32 hi1, $4, 0xffff0000;
            shl.b32 lo2, $5, 16;  and.b32 hi2, $5, 0xffff0000;
            shl.b32 lo3, $6, 16;  and.b32 hi3, $6, 0xffff0000;
            mov.b32 f0, lo0; mov.b32 f1, hi0; mov.b32 f2, lo1; mov.b32 f3, hi1;
            mov.b32 f4, lo2; mov.b32 f5, hi2; mov.b32 f6, lo3; mov.b32 f7, hi3;
            abs.f32 a0, f0; abs.f32 a1, f1; abs.f32 a2, f2; abs.f32 a3, f3;
            abs.f32 a4, f4; abs.f32 a5, f5; abs.f32 a6, f6; abs.f32 a7, f7;
            max.f32 m0, a0, a1; max.f32 m1, a2, a3; max.f32 m2, a4, a5; max.f32 m3, a6, a7;
            max.f32 m0, m0, m1; max.f32 m2, m2, m3; max.f32 mx, m0, m2;
            shfl.sync.bfly.b32 sh, mx, 8, 31, 0xffffffff; max.f32 mx, mx, sh;
            shfl.sync.bfly.b32 sh, mx, 4, 31, 0xffffffff; max.f32 mx, mx, sh;
            shfl.sync.bfly.b32 sh, mx, 2, 31, 0xffffffff; max.f32 mx, mx, sh;
            shfl.sync.bfly.b32 sh, mx, 1, 31, 0xffffffff; max.f32 mx, mx, sh;
            max.f32 mx, mx, 0f38D1B717;
            mov.b32 mx_bits, mx;
            add.u32 mx_bits, mx_bits, 0x001fffff;
            and.b32 exp_bits, mx_bits, 0x7f800000;
            sub.u32 exp_bits, exp_bits, 0x04000000;
            sub.u32 inv_bits, 0x7f000000, exp_bits;
            mov.b32 inv_sc, inv_bits;
            shr.u32 $2, exp_bits, 23;
            mul.rn.f32 q0, f0, inv_sc; mul.rn.f32 q1, f1, inv_sc;
            mul.rn.f32 q2, f2, inv_sc; mul.rn.f32 q3, f3, inv_sc;
            mul.rn.f32 q4, f4, inv_sc; mul.rn.f32 q5, f5, inv_sc;
            mul.rn.f32 q6, f6, inv_sc; mul.rn.f32 q7, f7, inv_sc;
            cvt.rn.satfinite.e4m3x2.f32 p0, q1, q0;
            cvt.rn.satfinite.e4m3x2.f32 p1, q3, q2;
            cvt.rn.satfinite.e4m3x2.f32 p2, q5, q4;
            cvt.rn.satfinite.e4m3x2.f32 p3, q7, q6;
            mov.b32 $0, {p0, p1};
            mov.b32 $1, {p2, p3};
        }""".replace("0f38D1B717", floor_hex)
    res = llvm.inline_asm(
        struct_ty,
        [cutlass.Uint32(v).ir_value(loc=loc, ip=ip) for v in (u0, u1, u2, u3)],
        ptx,
        "=r,=r,=r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Uint32(llvm.extractvalue(u32, res, [i], loc=loc, ip=ip)) for i in range(3)
    )


@dsl_user_op
def _quant8_bf16x2_with_inv_scale(u0, u1, u2, u3, inv_sc, *, loc=None, ip=None):
    """Scale 4 packed BF16x2 u32 words by exact UE8M0 inv_sc and emit 2 FP8x4 u32 words."""
    u32 = cutlass.Uint32.mlir_type
    struct_ty = llvm.StructType.get_literal([u32, u32])
    res = llvm.inline_asm(
        struct_ty,
        [
            cutlass.Uint32(u0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(u1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(u2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(u3).ir_value(loc=loc, ip=ip),
            cutlass.Float32(inv_sc).ir_value(loc=loc, ip=ip),
        ],
        """{
            .reg .u32 lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;
            .reg .f32 q0, q1, q2, q3, q4, q5, q6, q7;
            .reg .b16 p0, p1, p2, p3;

            shl.b32 lo0, $2, 16;  and.b32 hi0, $2, 0xffff0000;
            shl.b32 lo1, $3, 16;  and.b32 hi1, $3, 0xffff0000;
            shl.b32 lo2, $4, 16;  and.b32 hi2, $4, 0xffff0000;
            shl.b32 lo3, $5, 16;  and.b32 hi3, $5, 0xffff0000;

            mov.b32 f0, lo0; mov.b32 f1, hi0;
            mov.b32 f2, lo1; mov.b32 f3, hi1;
            mov.b32 f4, lo2; mov.b32 f5, hi2;
            mov.b32 f6, lo3; mov.b32 f7, hi3;

            mul.rn.f32 q0, f0, $6;
            mul.rn.f32 q1, f1, $6;
            mul.rn.f32 q2, f2, $6;
            mul.rn.f32 q3, f3, $6;
            mul.rn.f32 q4, f4, $6;
            mul.rn.f32 q5, f5, $6;
            mul.rn.f32 q6, f6, $6;
            mul.rn.f32 q7, f7, $6;

            cvt.rn.satfinite.e4m3x2.f32 p0, q1, q0;
            cvt.rn.satfinite.e4m3x2.f32 p1, q3, q2;
            cvt.rn.satfinite.e4m3x2.f32 p2, q5, q4;
            cvt.rn.satfinite.e4m3x2.f32 p3, q7, q6;

            mov.b32 $0, {p0, p1};
            mov.b32 $1, {p2, p3};
        }""",
        "=r,=r,r,r,r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint32(llvm.extractvalue(u32, res, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(u32, res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _warp_redux_max_f32(val, *, loc=None, ip=None):
    """Hardware SM80+ warp reduction max across all 32 lanes (`redux.sync.max.f32`)."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
            "redux.sync.max.f32 $0, $1, 0xffffffff;",
            "=f,f",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _round8_f32_to_bf16x2_and_amax_bf16x2(
    f0, f1, f2, f3, f4, f5, f6, f7, cur_m_bf16x2, *, loc=None, ip=None
):
    """Round 8 FP32 -> 4 BF16x2 u32 (rn) and accumulate abs-max in BF16x2 SIMD."""
    u32 = cutlass.Uint32.mlir_type
    struct_ty = llvm.StructType.get_literal([u32, u32, u32, u32, u32])
    res = llvm.inline_asm(
        struct_ty,
        [
            *(cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (f0, f1, f2, f3, f4, f5, f6, f7)),
            cutlass.Uint32(cur_m_bf16x2).ir_value(loc=loc, ip=ip),
        ],
        """{
            .reg .b32 p0, p1, p2, p3;
            .reg .b32 a0, a1, a2, a3, m0, m1;

            cvt.rn.bf16x2.f32 p0, $6, $5;
            cvt.rn.bf16x2.f32 p1, $8, $7;
            cvt.rn.bf16x2.f32 p2, $10, $9;
            cvt.rn.bf16x2.f32 p3, $12, $11;

            mov.b32 $0, p0;
            mov.b32 $1, p1;
            mov.b32 $2, p2;
            mov.b32 $3, p3;

            abs.bf16x2 a0, p0; abs.bf16x2 a1, p1;
            abs.bf16x2 a2, p2; abs.bf16x2 a3, p3;
            max.bf16x2 m0, a0, a1;
            max.bf16x2 m1, a2, a3;
            max.bf16x2 m0, m0, m1;
            max.bf16x2 $4, $13, m0;
        }""",
        "=r,=r,=r,=r,=r,f,f,f,f,f,f,f,f,r",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint32(llvm.extractvalue(u32, res, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(u32, res, [1], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(u32, res, [2], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(u32, res, [3], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(u32, res, [4], loc=loc, ip=ip)),
    )


@dsl_user_op
def _round8_f32_to_bf16x2_and_amax_f32(
    f0, f1, f2, f3, f4, f5, f6, f7, cur_max, *, loc=None, ip=None
):
    """Round 8 FP32 -> 4 BF16x2 u32 (rn) and update FP32 abs-max of rounded BF16 values."""
    u32 = cutlass.Uint32.mlir_type
    f32 = cutlass.Float32.mlir_type
    struct_ty = llvm.StructType.get_literal([u32, u32, u32, u32, f32])
    res = llvm.inline_asm(
        struct_ty,
        [
            cutlass.Float32(v).ir_value(loc=loc, ip=ip)
            for v in (f0, f1, f2, f3, f4, f5, f6, f7, cur_max)
        ],
        """{
            .reg .b32 p0, p1, p2, p3;
            .reg .b32 lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
            .reg .f32 r0, r1, r2, r3, r4, r5, r6, r7;
            .reg .f32 a0, a1, a2, a3, a4, a5, a6, a7;
            .reg .f32 m0, m1, m2, m3;
            cvt.rn.bf16x2.f32 p0, $6, $5;
            cvt.rn.bf16x2.f32 p1, $8, $7;
            cvt.rn.bf16x2.f32 p2, $10, $9;
            cvt.rn.bf16x2.f32 p3, $12, $11;
            mov.b32 $0, p0; mov.b32 $1, p1; mov.b32 $2, p2; mov.b32 $3, p3;
            shl.b32 lo0, p0, 16; and.b32 hi0, p0, 0xffff0000;
            shl.b32 lo1, p1, 16; and.b32 hi1, p1, 0xffff0000;
            shl.b32 lo2, p2, 16; and.b32 hi2, p2, 0xffff0000;
            shl.b32 lo3, p3, 16; and.b32 hi3, p3, 0xffff0000;
            mov.b32 r0, lo0; mov.b32 r1, hi0; mov.b32 r2, lo1; mov.b32 r3, hi1;
            mov.b32 r4, lo2; mov.b32 r5, hi2; mov.b32 r6, lo3; mov.b32 r7, hi3;
            abs.f32 a0, r0; abs.f32 a1, r1; abs.f32 a2, r2; abs.f32 a3, r3;
            abs.f32 a4, r4; abs.f32 a5, r5; abs.f32 a6, r6; abs.f32 a7, r7;
            max.f32 m0, a0, a1; max.f32 m1, a2, a3; max.f32 m2, a4, a5; max.f32 m3, a6, a7;
            max.f32 m0, m0, m1; max.f32 m2, m2, m3; max.f32 m0, m0, m2;
            max.f32 $4, m0, $13;
        }""",
        "=r,=r,=r,=r,=f,f,f,f,f,f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint32(llvm.extractvalue(u32, res, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(u32, res, [1], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(u32, res, [2], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(u32, res, [3], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(f32, res, [4], loc=loc, ip=ip)),
    )


@dsl_user_op
def _fp8_quant16_bf16_qwarp_ue8m0(
    u0,
    u1,
    u2,
    u3,
    u4,
    u5,
    u6,
    u7,
    *,
    amax_floor: float = UE8M0_AMAX_FLOOR_FWD,
    amax_floor_hex: str | None = None,
    loc=None,
    ip=None,
):
    """Quantize 16 BF16 values/lane across an 8-lane quarter-warp -> (q0..q3, exp_byte)."""
    floor_hex = _resolve_ue8m0_amax_floor_hex(amax_floor, amax_floor_hex)
    u32 = cutlass.Uint32.mlir_type
    struct_ty = llvm.StructType.get_literal([u32, u32, u32, u32, u32])
    ptx = """{
            .reg .b32 ba0, ba1, ba2, ba3, ba4, ba5, ba6, ba7, bm0, bm1, bm2, bm3;
            .reg .u32 lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;
            .reg .f32 mx, sh, inv_sc;
            .reg .u32 mx_bits, exp_bits, inv_bits;
            .reg .f32 q0, q1, q2, q3, q4, q5, q6, q7;
            .reg .b16 p0, p1, p2, p3;

            abs.bf16x2 ba0, $5;  abs.bf16x2 ba1, $6;
            abs.bf16x2 ba2, $7;  abs.bf16x2 ba3, $8;
            abs.bf16x2 ba4, $9;  abs.bf16x2 ba5, $10;
            abs.bf16x2 ba6, $11; abs.bf16x2 ba7, $12;
            max.bf16x2 bm0, ba0, ba1; max.bf16x2 bm1, ba2, ba3;
            max.bf16x2 bm2, ba4, ba5; max.bf16x2 bm3, ba6, ba7;
            max.bf16x2 bm0, bm0, bm1; max.bf16x2 bm2, bm2, bm3;
            max.bf16x2 bm0, bm0, bm2;

            shl.b32 lo0, bm0, 16; and.b32 hi0, bm0, 0xffff0000;
            mov.b32 f0, lo0; mov.b32 f1, hi0;
            max.f32 mx, f0, f1;

            shfl.sync.bfly.b32 sh, mx, 4, 31, 0xffffffff; max.f32 mx, mx, sh;
            shfl.sync.bfly.b32 sh, mx, 2, 31, 0xffffffff; max.f32 mx, mx, sh;
            shfl.sync.bfly.b32 sh, mx, 1, 31, 0xffffffff; max.f32 mx, mx, sh;

            max.f32 mx, mx, 0f38D1B717;
            mov.b32 mx_bits, mx;
            add.u32 mx_bits, mx_bits, 0x001fffff;
            and.b32 exp_bits, mx_bits, 0x7f800000;
            sub.u32 exp_bits, exp_bits, 0x04000000;
            sub.u32 inv_bits, 0x7f000000, exp_bits;
            mov.b32 inv_sc, inv_bits;
            shr.u32 $4, exp_bits, 23;

            shl.b32 lo0, $5, 16; and.b32 hi0, $5, 0xffff0000;
            shl.b32 lo1, $6, 16; and.b32 hi1, $6, 0xffff0000;
            shl.b32 lo2, $7, 16; and.b32 hi2, $7, 0xffff0000;
            shl.b32 lo3, $8, 16; and.b32 hi3, $8, 0xffff0000;
            mov.b32 f0, lo0; mov.b32 f1, hi0; mov.b32 f2, lo1; mov.b32 f3, hi1;
            mov.b32 f4, lo2; mov.b32 f5, hi2; mov.b32 f6, lo3; mov.b32 f7, hi3;
            mul.rn.f32 q0, f0, inv_sc; mul.rn.f32 q1, f1, inv_sc;
            mul.rn.f32 q2, f2, inv_sc; mul.rn.f32 q3, f3, inv_sc;
            mul.rn.f32 q4, f4, inv_sc; mul.rn.f32 q5, f5, inv_sc;
            mul.rn.f32 q6, f6, inv_sc; mul.rn.f32 q7, f7, inv_sc;
            cvt.rn.satfinite.e4m3x2.f32 p0, q1, q0;
            cvt.rn.satfinite.e4m3x2.f32 p1, q3, q2;
            cvt.rn.satfinite.e4m3x2.f32 p2, q5, q4;
            cvt.rn.satfinite.e4m3x2.f32 p3, q7, q6;
            mov.b32 $0, {p0, p1};
            mov.b32 $1, {p2, p3};

            shl.b32 lo0, $9, 16;  and.b32 hi0, $9, 0xffff0000;
            shl.b32 lo1, $10, 16; and.b32 hi1, $10, 0xffff0000;
            shl.b32 lo2, $11, 16; and.b32 hi2, $11, 0xffff0000;
            shl.b32 lo3, $12, 16; and.b32 hi3, $12, 0xffff0000;
            mov.b32 f0, lo0; mov.b32 f1, hi0; mov.b32 f2, lo1; mov.b32 f3, hi1;
            mov.b32 f4, lo2; mov.b32 f5, hi2; mov.b32 f6, lo3; mov.b32 f7, hi3;
            mul.rn.f32 q0, f0, inv_sc; mul.rn.f32 q1, f1, inv_sc;
            mul.rn.f32 q2, f2, inv_sc; mul.rn.f32 q3, f3, inv_sc;
            mul.rn.f32 q4, f4, inv_sc; mul.rn.f32 q5, f5, inv_sc;
            mul.rn.f32 q6, f6, inv_sc; mul.rn.f32 q7, f7, inv_sc;
            cvt.rn.satfinite.e4m3x2.f32 p0, q1, q0;
            cvt.rn.satfinite.e4m3x2.f32 p1, q3, q2;
            cvt.rn.satfinite.e4m3x2.f32 p2, q5, q4;
            cvt.rn.satfinite.e4m3x2.f32 p3, q7, q6;
            mov.b32 $2, {p0, p1};
            mov.b32 $3, {p2, p3};
        }""".replace("0f38D1B717", floor_hex)
    res = llvm.inline_asm(
        struct_ty,
        [
            cutlass.Uint32(v).ir_value(loc=loc, ip=ip)
            for v in (u0, u1, u2, u3, u4, u5, u6, u7)
        ],
        ptx,
        "=r,=r,=r,=r,=r,r,r,r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint32(llvm.extractvalue(u32, res, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(u32, res, [1], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(u32, res, [2], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(u32, res, [3], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(u32, res, [4], loc=loc, ip=ip)),
    )


@dsl_user_op
def _fp8_pack_qwarp_exps(e_local, *, loc=None, ip=None):
    """Pack 4 quarter-warp UE8M0 exponent bytes (lanes 0, 8, 16, 24) into 1 INT32 word."""
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [cutlass.Uint32(e_local).ir_value(loc=loc, ip=ip)],
            """{
                .reg .u32 e0, e1, e2, e3;
                shfl.sync.idx.b32 e0, $1, 0, 31, 0xffffffff;
                shfl.sync.idx.b32 e1, $1, 8, 31, 0xffffffff;
                shfl.sync.idx.b32 e2, $1, 16, 31, 0xffffffff;
                shfl.sync.idx.b32 e3, $1, 24, 31, 0xffffffff;
                shl.b32 e1, e1, 8;
                shl.b32 e2, e2, 16;
                shl.b32 e3, e3, 24;
                or.b32 e0, e0, e1;
                or.b32 e2, e2, e3;
                or.b32 $0, e0, e2;
            }""",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fp8_ue8m0_from_amax_f32(
    mx_f32,
    *,
    amax_floor: float = UE8M0_AMAX_FLOOR_FWD,
    amax_floor_hex: str | None = None,
    loc=None,
    ip=None,
):
    """Exact 3-instruction UE8M0 (inv_scale_f32, exp_byte_u32) from scalar block amax."""
    floor_hex = _resolve_ue8m0_amax_floor_hex(amax_floor, amax_floor_hex)
    f32 = cutlass.Float32.mlir_type
    u32 = cutlass.Uint32.mlir_type
    struct_ty = llvm.StructType.get_literal([f32, u32])
    ptx = """{
            .reg .f32 mx;
            .reg .u32 mx_bits, exp_bits, inv_bits;
            max.f32 mx, $2, 0f38D1B717;
            mov.b32 mx_bits, mx;
            add.u32 mx_bits, mx_bits, 0x001fffff;
            and.b32 exp_bits, mx_bits, 0x7f800000;
            sub.u32 exp_bits, exp_bits, 0x04000000;
            sub.u32 inv_bits, 0x7f000000, exp_bits;
            mov.b32 $0, inv_bits;
            shr.u32 $1, exp_bits, 23;
        }""".replace("0f38D1B717", floor_hex)
    res = llvm.inline_asm(
        struct_ty,
        [cutlass.Float32(mx_f32).ir_value(loc=loc, ip=ip)],
        ptx,
        "=f,=r,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(f32, res, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(u32, res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _bf16x16_max_bf16x2(u0, u1, u2, u3, u4, u5, u6, u7, cur_m_bf16x2, *, loc=None, ip=None):
    """Accumulate abs-max of 16 packed BF16 values (8 u32) in BF16x2 SIMD."""
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [
                cutlass.Uint32(v).ir_value(loc=loc, ip=ip)
                for v in (u0, u1, u2, u3, u4, u5, u6, u7, cur_m_bf16x2)
            ],
            """{
                .reg .b32 a0, a1, a2, a3, a4, a5, a6, a7;
                .reg .b32 m0, m1, m2, m3;
                abs.bf16x2 a0, $1; abs.bf16x2 a1, $2;
                abs.bf16x2 a2, $3; abs.bf16x2 a3, $4;
                abs.bf16x2 a4, $5; abs.bf16x2 a5, $6;
                abs.bf16x2 a6, $7; abs.bf16x2 a7, $8;
                max.bf16x2 m0, a0, a1; max.bf16x2 m1, a2, a3;
                max.bf16x2 m2, a4, a5; max.bf16x2 m3, a6, a7;
                max.bf16x2 m0, m0, m1; max.bf16x2 m2, m2, m3;
                max.bf16x2 m0, m0, m2;
                max.bf16x2 $0, $9, m0;
            }""",
            "=r,r,r,r,r,r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2_to_max_f32(u_bf16x2, *, loc=None, ip=None):
    """Reduce a non-negative BF16x2 pair to scalar FP32 max."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Uint32(u_bf16x2).ir_value(loc=loc, ip=ip)],
            """{
                .reg .u32 lo, hi;
                .reg .f32 f0, f1;
                shl.b32 lo, $1, 16;
                and.b32 hi, $1, 0xffff0000;
                mov.b32 f0, lo;
                mov.b32 f1, hi;
                max.f32 $0, f0, f1;
            }""",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


add_rn = _add_rn
sub_rn = _sub_rn
mul_rn = _mul_rn
fma_rn = _fma_rn
div_full = _div_full
div_approx = _div_approx
ex2_ftz = _ex2_ftz
ex2_noftz = _ex2_noftz
lg2_ftz = _lg2_ftz
cvt_bf16_rn = _cvt_bf16_rn
rcp_rn = _rcp_rn
nv_log2f = _nv_log2f
nv_logf = _nv_logf
f32_mul = _f32_mul
f32_add = _f32_add
f32_fma_uncontracted = _f32_fma_uncontracted
atomic_add_i32 = _atomic_add_i32
atomic_exch_i32 = _atomic_exch_i32
ld_shared_cluster_f32 = _ld_shared_cluster_f32
ld_shared_cluster_v2_f32 = _ld_shared_cluster_v2_f32
tcgen05_gemm_zero_init = _tcgen05_gemm_zero_init
ldmatrix_x4 = _ldmatrix_x4
ldmatrix_x4_trans = _ldmatrix_x4_trans
ldmatrix_x2 = _ldmatrix_x2
ldmatrix_x4_sync = _ldmatrix_x4_sync
ldmatrix_x4_trans_sync = _ldmatrix_x4_trans_sync
ldmatrix_x2_sync = _ldmatrix_x2_sync
_ldmatrix_x2_trans_sync = _ldmatrix_x2_trans
ldmatrix_x2_trans = _ldmatrix_x2_trans
ldmatrix_x2_trans_sync = _ldmatrix_x2_trans
stmatrix_x2 = _stmatrix_x2
stmatrix_x4 = _stmatrix_x4
mma_m16n8k16_bf16 = _mma_m16n8k16_bf16
pack_bf16x2 = _pack_bf16x2
unpack_bf16x2 = _unpack_bf16x2
round_bf16_f32 = _round_bf16_f32
bar_warp_sync = _bar_warp_sync
syncwarp = _syncwarp
shfl_bfly_f32 = _shfl_bfly_f32
shfl_bfly_s32 = _shfl_bfly_s32
shfl_bfly_u32 = _shfl_bfly_u32
shfl_idx_f32 = _shfl_idx_f32
shfl_idx_s32 = _shfl_idx_s32
shfl_up_s32 = _shfl_up_s32
match_any_sync_s32 = _match_any_sync_s32
popc_u32 = _popc_u32
ctz_u32 = _ctz_u32
rcp_approx_noftz_f32 = _rcp_approx_noftz_f32
abs_f32 = _abs_f32
max_f32 = _max_f32
min_f32 = _min_f32
bitcast_f32_to_i32 = _bitcast_f32_to_i32
bitcast_i32_to_f32 = _bitcast_i32_to_f32
shfl_bfly_s64 = _shfl_bfly_s64
warp_sum_f32 = _warp_sum_f32
pack_halfwarp_exps = _pack_halfwarp_exps
quant8_bf16_halfwarp_ue8m0_fast = _quant8_bf16_halfwarp_ue8m0_fast
quant8_bf16x2_with_inv_scale = _quant8_bf16x2_with_inv_scale
warp_redux_max_f32 = _warp_redux_max_f32
round8_f32_to_bf16x2_and_amax_bf16x2 = _round8_f32_to_bf16x2_and_amax_bf16x2
round8_f32_to_bf16x2_and_amax_f32 = _round8_f32_to_bf16x2_and_amax_f32
fp8_quant16_bf16_qwarp_ue8m0 = _fp8_quant16_bf16_qwarp_ue8m0
fp8_pack_qwarp_exps = _fp8_pack_qwarp_exps
fp8_ue8m0_from_amax_f32 = _fp8_ue8m0_from_amax_f32
@dsl_user_op
def _bf16x2_add_rn(a, b, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [
                cutlass.Int32(a).ir_value(loc=loc, ip=ip),
                cutlass.Int32(b).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .b32 al, ah, bl, bh, sl, sh;
                shl.b32 al, $1, 16;
                and.b32 ah, $1, 0xffff0000;
                shl.b32 bl, $2, 16;
                and.b32 bh, $2, 0xffff0000;
                add.rn.f32 sl, al, bl;
                add.rn.f32 sh, ah, bh;
                cvt.rn.bf16x2.f32 $0, sh, sl;
            }""",
            "=r,r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x4_add_rn_i64(a, b, *, loc=None, ip=None):
    return cutlass.Int64(
        llvm.inline_asm(
            cutlass.Int64.mlir_type,
            [
                cutlass.Int64(a).ir_value(loc=loc, ip=ip),
                cutlass.Int64(b).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .b32 a0, a1, b0, b1, r0, r1;
                .reg .b32 al, ah, bl, bh, sl, sh;
                mov.b64 {a0, a1}, $1;
                mov.b64 {b0, b1}, $2;
                shl.b32 al, a0, 16;
                and.b32 ah, a0, 0xffff0000;
                shl.b32 bl, b0, 16;
                and.b32 bh, b0, 0xffff0000;
                add.rn.f32 sl, al, bl;
                add.rn.f32 sh, ah, bh;
                cvt.rn.bf16x2.f32 r0, sh, sl;
                shl.b32 al, a1, 16;
                and.b32 ah, a1, 0xffff0000;
                shl.b32 bl, b1, 16;
                and.b32 bh, b1, 0xffff0000;
                add.rn.f32 sl, al, bl;
                add.rn.f32 sh, ah, bh;
                cvt.rn.bf16x2.f32 r1, sh, sl;
                mov.b64 $0, {r0, r1};
            }""",
            "=l,l,l",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cvt_f32x4_to_e4m3x4(v0, v1, v2, v3, *, loc=None, ip=None):
    """Pack 4 FP32 values into 4 satfinite FP8 E4M3 bytes inside one Uint32."""
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [
                Float32(v0).ir_value(loc=loc, ip=ip),
                Float32(v1).ir_value(loc=loc, ip=ip),
                Float32(v2).ir_value(loc=loc, ip=ip),
                Float32(v3).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .b16 h0, h1;
                cvt.rn.satfinite.e4m3x2.f32 h0, $2, $1;
                cvt.rn.satfinite.e4m3x2.f32 h1, $4, $3;
                mov.b32 $0, {h0, h1};
            }""",
            "=r,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _interleave_bf16x2_u32(g_u32, u_u32, *, loc=None, ip=None):
    """Interleave {g0, g1} and {u0, u1} into ({g0, u0}, {g1, u1}) for QuACK b16x2."""
    u32_ty = Uint32.mlir_type
    struct_ty = llvm.StructType.get_literal([u32_ty, u32_ty])
    res = llvm.inline_asm(
        struct_ty,
        [
            Uint32(g_u32).ir_value(loc=loc, ip=ip),
            Uint32(u_u32).ir_value(loc=loc, ip=ip),
        ],
        """{
            prmt.b32 $0, $2, $3, 0x5410;
            prmt.b32 $1, $2, $3, 0x7632;
        }""",
        "=r,=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(u32_ty, res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(u32_ty, res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _fp8_ue8m0_from_4_warp_max(
    m0,
    m1,
    m2,
    m3,
    *,
    amax_floor: float = UE8M0_AMAX_FLOOR_FWD,
    amax_floor_hex: str | None = None,
    loc=None,
    ip=None,
):
    """Exact 3-instruction UE8M0 (inv_scale_f32, exp_rep_u32) from 4 FP32 warp maxes."""
    floor_hex = _resolve_ue8m0_amax_floor_hex(amax_floor, amax_floor_hex)
    f32 = Float32.mlir_type
    u32 = Uint32.mlir_type
    struct_ty = llvm.StructType.get_literal([f32, u32])
    ptx = """{
            .reg .f32 a0, a1, mx;
            .reg .u32 mx_bits, exp_bits, inv_bits, eb;
            max.f32 a0, $2, $3;
            max.f32 a1, $4, $5;
            max.f32 mx, a0, a1;
            max.f32 mx, mx, 0f38D1B717;
            mov.b32 mx_bits, mx;
            add.u32 mx_bits, mx_bits, 0x001fffff;
            and.b32 exp_bits, mx_bits, 0x7f800000;
            sub.u32 exp_bits, exp_bits, 0x04000000;
            sub.u32 inv_bits, 0x7f000000, exp_bits;
            mov.b32 $0, inv_bits;
            shr.u32 eb, exp_bits, 23;
            mul.lo.u32 $1, eb, 0x01010101;
        }""".replace("0f38D1B717", floor_hex)
    res = llvm.inline_asm(
        struct_ty,
        [
            Float32(m0).ir_value(loc=loc, ip=ip),
            Float32(m1).ir_value(loc=loc, ip=ip),
            Float32(m2).ir_value(loc=loc, ip=ip),
            Float32(m3).ir_value(loc=loc, ip=ip),
        ],
        ptx,
        "=f,=r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(f32, res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(u32, res, [1], loc=loc, ip=ip)),
    )


@cute.jit
def _tcgen05_mma_ws_ts(
    d_addr: Int32, a_addr: Int32, b_lo: Int32, b_hi: Int32, idesc: Int32, acc: Int32
) -> None:
    """Emit SM100 1-CTA weight-stationary tcgen05.mma.ws (TMEM A x SMEM B -> TMEM D)."""
    cute.arch.inline_ptx(
        "{ .reg .pred p; .reg .b64 bd; mov.b64 bd, {{$r2}, {$r3}}; setp.ne.b32 p, {$r5}, 0; "
        "tcgen05.mma.ws.cta_group::1.kind::f16 [{$r0}], [{$r1}], bd, {$r4}, p, 0; }",
        read_only_args=[d_addr, a_addr, b_lo, b_hi, idesc, acc],
    )


@cute.jit
def _tcgen05_mma_ws_ss(
    d_addr: Int32,
    a_lo: Int32,
    a_hi: Int32,
    b_lo: Int32,
    b_hi: Int32,
    idesc: Int32,
    acc: Int32,
) -> None:
    """Emit SM100 1-CTA weight-stationary tcgen05.mma.ws (SMEM A x SMEM B -> TMEM D)."""
    cute.arch.inline_ptx(
        "{ .reg .pred p; .reg .b64 ad, bd; mov.b64 ad, {{$r1}, {$r2}}; mov.b64 bd, {{$r3}, {$r4}}; "
        "setp.ne.b32 p, {$r6}, 0; "
        "tcgen05.mma.ws.cta_group::1.kind::f16 [{$r0}], ad, bd, {$r5}, p, 0; }",
        read_only_args=[d_addr, a_lo, a_hi, b_lo, b_hi, idesc, acc],
    )


@cute.jit
def _f32_to_ordered_u32(val: Float32) -> Uint32:
    """Order-preserving bijection from canonicalized FP32 (-0.0 -> +0.0) to Uint32."""
    bits = _bitcast_f32_to_i32(val)
    mag = bits & Int32(0x7FFFFFFF)
    canon = Int32(0) if mag == Int32(0) else bits
    u = Uint32(canon)
    is_neg = canon < Int32(0)
    return (~u) if is_neg else (u ^ Uint32(0x80000000))


@cute.jit
def _f32_to_desc_i64(val: Float32, eid: Int32) -> Int64:
    """Order-preserving strict total-order int64 key: (val desc, eid asc), -0.0 -> +0.0."""
    bits = _bitcast_f32_to_i32(val)
    mag = bits & Int32(0x7FFFFFFF)
    canon = Int32(0) if mag == Int32(0) else bits
    key_i32 = (canon ^ Int32(-1)) if canon >= Int32(0) else (canon ^ Int32(-2147483648))
    return (Int64(key_i32) << Int64(32)) | Int64(eid)


@dsl_user_op
def _bf16x2_abs_max_acc(val, cur_mx, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [Uint32(val).ir_value(loc=loc, ip=ip), Uint32(cur_mx).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b32 av;
                abs.bf16x2 av, $1;
                max.bf16x2 $0, av, $2;
            }""",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2_abs_max4(u0, u1, u2, u3, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [Uint32(v).ir_value(loc=loc, ip=ip) for v in (u0, u1, u2, u3)],
            """{
                .reg .b32 a0, a1, a2, a3, m0, m1;
                abs.bf16x2 a0, $1; abs.bf16x2 a1, $2;
                abs.bf16x2 a2, $3; abs.bf16x2 a3, $4;
                max.bf16x2 m0, a0, a1;
                max.bf16x2 m1, a2, a3;
                max.bf16x2 $0, m0, m1;
            }""",
            "=r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2_max2(a, b, *, loc=None, ip=None) -> Uint32:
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
def _quant4_bf16x2_col_scales(u01, u23, inv0, inv1, inv2, inv3, *, loc=None, ip=None) -> Uint32:
    """Quantize 4 BF16 values (2 u32) using 4 distinct per-column FP32 inverse scales."""
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [
                Uint32(u01).ir_value(loc=loc, ip=ip),
                Uint32(u23).ir_value(loc=loc, ip=ip),
                Float32(inv0).ir_value(loc=loc, ip=ip),
                Float32(inv1).ir_value(loc=loc, ip=ip),
                Float32(inv2).ir_value(loc=loc, ip=ip),
                Float32(inv3).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .u32 l0, h0, l1, h1;
                .reg .f32 f0, f1, f2, f3;
                .reg .b16 p01, p23;
                shl.b32 l0, $1, 16; and.b32 h0, $1, 0xffff0000;
                shl.b32 l1, $2, 16; and.b32 h1, $2, 0xffff0000;
                mov.b32 f0, l0; mov.b32 f1, h0;
                mov.b32 f2, l1; mov.b32 f3, h1;
                mul.f32 f0, f0, $3; mul.f32 f1, f1, $4;
                mul.f32 f2, f2, $5; mul.f32 f3, f3, $6;
                cvt.rn.satfinite.e4m3x2.f32 p01, f1, f0;
                cvt.rn.satfinite.e4m3x2.f32 p23, f3, f2;
                mov.b32 $0, {p01, p23};
            }""",
            "=r,r,r,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _transpose_4x4_u8(r0, r1, r2, r3, *, loc=None, ip=None):
    """Transpose a 4x4 byte matrix held in 4 Uint32 rows into 4 Uint32 columns via prmt.b32."""
    u32 = Uint32.mlir_type
    struct_ty = llvm.StructType.get_literal([u32, u32, u32, u32])
    res = llvm.inline_asm(
        struct_ty,
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (r0, r1, r2, r3)],
        """{
            .reg .b32 t0, t1, t2, t3;
            prmt.b32 t0, $4, $5, 0x5140;
            prmt.b32 t1, $6, $7, 0x5140;
            prmt.b32 t2, $4, $5, 0x7362;
            prmt.b32 t3, $6, $7, 0x7362;
            prmt.b32 $0, t0, t1, 0x5410;
            prmt.b32 $1, t0, t1, 0x7632;
            prmt.b32 $2, t2, t3, 0x5410;
            prmt.b32 $3, t2, t3, 0x7632;
        }""",
        "=r,=r,=r,=r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(u32, res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _dswiglu_bf16x2_step(g_u32, u_u32, da_u32, *, loc=None, ip=None):
    """Compute (dgate_bf16x2, dup_bf16x2, act_bf16x2) from (gate, up, d_act) BF16x2."""
    u32 = Uint32.mlir_type
    struct_ty = llvm.StructType.get_literal([u32, u32, u32])
    res = llvm.inline_asm(
        struct_ty,
        [
            Uint32(g_u32).ir_value(loc=loc, ip=ip),
            Uint32(u_u32).ir_value(loc=loc, ip=ip),
            Uint32(da_u32).ir_value(loc=loc, ip=ip),
        ],
        """{
            .reg .u32 gl, gh, ul, uh, dl, dh;
            .reg .f32 fg0, fg1, fu0, fu1, fd0, fd1;
            .reg .f32 e0, e1, s0, s1, silu0, silu1, dsilu0, dsilu1;
            .reg .f32 dg0, dg1, du0, du1, act0, act1, t0, t1;
            shl.b32 gl, $3, 16; and.b32 gh, $3, 0xffff0000;
            shl.b32 ul, $4, 16; and.b32 uh, $4, 0xffff0000;
            shl.b32 dl, $5, 16; and.b32 dh, $5, 0xffff0000;
            mov.b32 fg0, gl; mov.b32 fg1, gh;
            mov.b32 fu0, ul; mov.b32 fu1, uh;
            mov.b32 fd0, dl; mov.b32 fd1, dh;
            mul.f32 e0, fg0, 0fBFB8AA3B;
            mul.f32 e1, fg1, 0fBFB8AA3B;
            ex2.approx.ftz.f32 e0, e0;
            ex2.approx.ftz.f32 e1, e1;
            add.f32 e0, e0, 0f3F800000;
            add.f32 e1, e1, 0f3F800000;
            rcp.approx.ftz.f32 s0, e0;
            rcp.approx.ftz.f32 s1, e1;
            mul.f32 silu0, fg0, s0;
            mul.f32 silu1, fg1, s1;
            mul.f32 act0, silu0, fu0;
            mul.f32 act1, silu1, fu1;
            mul.f32 du0, fd0, silu0;
            mul.f32 du1, fd1, silu1;
            sub.f32 t0, 0f3F800000, s0;
            sub.f32 t1, 0f3F800000, s1;
            fma.rn.f32 t0, fg0, t0, 0f3F800000;
            fma.rn.f32 t1, fg1, t1, 0f3F800000;
            mul.f32 dsilu0, s0, t0;
            mul.f32 dsilu1, s1, t1;
            mul.f32 dg0, fd0, fu0;
            mul.f32 dg1, fd1, fu1;
            mul.f32 dg0, dg0, dsilu0;
            mul.f32 dg1, dg1, dsilu1;
            cvt.rn.bf16x2.f32 $0, dg1, dg0;
            cvt.rn.bf16x2.f32 $1, du1, du0;
            cvt.rn.bf16x2.f32 $2, act1, act0;
        }""",
        "=r,=r,=r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(u32, res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(u32, res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(u32, res, [2], loc=loc, ip=ip)),
    )


@dsl_user_op
def _bf16x2_fma_rn(a, b, c, *, loc=None, ip=None) -> Uint32:
    """Packed BF16x2 round-to-nearest-even FMA ``fma.rn.bf16x2``."""
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [
                Uint32(a).ir_value(loc=loc, ip=ip),
                Uint32(b).ir_value(loc=loc, ip=ip),
                Uint32(c).ir_value(loc=loc, ip=ip),
            ],
            "fma.rn.bf16x2 $0, $1, $2, $3;",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2_mul_rn(a, b, *, loc=None, ip=None) -> Uint32:
    """Packed BF16x2 round-to-nearest-even multiply ``mul.rn.bf16x2``."""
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


@dsl_user_op
def _bf16x2_bcast_lo(u, *, loc=None, ip=None) -> Uint32:
    """Broadcast low BF16 lane across both halves of a packed BF16x2 u32 word."""
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [Uint32(u).ir_value(loc=loc, ip=ip)],
            "prmt.b32 $0, $1, $1, 0x1010;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2_bcast_hi(u, *, loc=None, ip=None) -> Uint32:
    """Broadcast high BF16 lane across both halves of a packed BF16x2 u32 word."""
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [Uint32(u).ir_value(loc=loc, ip=ip)],
            "prmt.b32 $0, $1, $1, 0x3232;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rsqrt_approx_noftz(val, *, loc=None, ip=None) -> Float32:
    """Hardware approximate reciprocal square root without FTZ (``rsqrt.approx.f32``)."""
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "rsqrt.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sqrt_rn_f32(a, *, loc=None, ip=None) -> Float32:
    """IEEE-754 round-to-nearest-even FP32 square root (``sqrt.rn.f32``)."""
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "sqrt.rn.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _div_rn_f32(a, b, *, loc=None, ip=None) -> Float32:
    """IEEE-754 round-to-nearest-even FP32 division (``div.rn.f32``)."""
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _nv_expf_triton(a, *, loc=None, ip=None) -> Float32:
    """Bitwise-exact match to Triton ``libdevice.exp`` (CUDA ``__nv_expf``) on SM100."""
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Float32(a).ir_value(loc=loc, ip=ip)],
            """{
                .reg .f32 r0, r1, r2, r3, r4, r5, r6, r7, r8;
                .reg .b32 b0, b1;
                fma.rn.ftz.f32 r0, $1, 0f3BBB989D, 0f3F000000;
                cvt.ftz.sat.f32.f32 r1, r0;
                fma.rm.ftz.f32 r2, r1, 0f437C0000, 0f4B400001;
                add.rn.f32 r3, r2, 0fCB40007F;
                neg.f32 r4, r3;
                fma.rn.ftz.f32 r5, $1, 0f3FB8AA3B, r4;
                fma.rn.ftz.f32 r6, $1, 0f32A57060, r5;
                mov.b32 b0, r2;
                shl.b32 b1, b0, 23;
                ex2.approx.ftz.f32 r7, r6;
                mov.b32 r8, b1;
                mul.rn.f32 $0, r7, r8;
            }""",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


bf16x16_max_bf16x2 = _bf16x16_max_bf16x2
bf16x2_abs_max4 = _bf16x2_abs_max4
bf16x2_abs_max_acc = _bf16x2_abs_max_acc
bf16x2_max2 = _bf16x2_max2
bf16x2_to_max_f32 = _bf16x2_to_max_f32
bf16x2_add_rn = _bf16x2_add_rn
bf16x2_fma_rn = _bf16x2_fma_rn
bf16x2_mul_rn = _bf16x2_mul_rn
bf16x2_bcast_lo = _bf16x2_bcast_lo
bf16x2_bcast_hi = _bf16x2_bcast_hi
bf16x4_add_rn_i64 = _bf16x4_add_rn_i64
div_rn_f32 = _div_rn_f32
sqrt_rn_f32 = _sqrt_rn_f32
nv_expf_triton = _nv_expf_triton
rsqrt_approx_noftz = _rsqrt_approx_noftz
cvt_f32x4_to_e4m3x4 = _cvt_f32x4_to_e4m3x4
dswiglu_bf16x2_step = _dswiglu_bf16x2_step
interleave_bf16x2_u32 = _interleave_bf16x2_u32
fp8_ue8m0_from_4_warp_max = _fp8_ue8m0_from_4_warp_max
quant4_bf16x2_col_scales = _quant4_bf16x2_col_scales
tcgen05_mma_ws_ts = _tcgen05_mma_ws_ts
tcgen05_mma_ws_ss = _tcgen05_mma_ws_ss
transpose_4x4_u8 = _transpose_4x4_u8
f32_to_ordered_u32 = _f32_to_ordered_u32
f32_to_desc_i64 = _f32_to_desc_i64



@dsl_user_op
def _add_rn_f32x2(a0, a1, b0, b1, *, loc=None, ip=None):
    """Exact IEEE-754 RN packed FP32x2 add (0-ULP identical to two ``add.rn.f32``)."""
    f32 = Float32.mlir_type
    struct_ty = llvm.StructType.get_literal([f32, f32])
    res = llvm.inline_asm(
        struct_ty,
        [Float32(v).ir_value(loc=loc, ip=ip) for v in (a0, a1, b0, b1)],
        """{
            .reg .b32 ra0, ra1, rb0, rb1, rd0, rd1;
            .reg .b64 pa, pb, pd;
            mov.b32 ra0, $2; mov.b32 ra1, $3;
            mov.b32 rb0, $4; mov.b32 rb1, $5;
            mov.b64 pa, {ra0, ra1};
            mov.b64 pb, {rb0, rb1};
            add.rn.f32x2 pd, pa, pb;
            mov.b64 {rd0, rd1}, pd;
            mov.b32 $0, rd0; mov.b32 $1, rd1;
        }""",
        "=f,=f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(f32, res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(f32, res, [1], loc=loc, ip=ip)),
    )



@dsl_user_op
def _mul_rn_f32x2(a0, a1, b0, b1, *, loc=None, ip=None):
    """Exact IEEE-754 RN packed FP32x2 mul (0-ULP identical to two ``mul.rn.f32``)."""
    f32 = Float32.mlir_type
    struct_ty = llvm.StructType.get_literal([f32, f32])
    res = llvm.inline_asm(
        struct_ty,
        [Float32(v).ir_value(loc=loc, ip=ip) for v in (a0, a1, b0, b1)],
        """{
            .reg .b32 ra0, ra1, rb0, rb1, rd0, rd1;
            .reg .b64 pa, pb, pd;
            mov.b32 ra0, $2; mov.b32 ra1, $3;
            mov.b32 rb0, $4; mov.b32 rb1, $5;
            mov.b64 pa, {ra0, ra1};
            mov.b64 pb, {rb0, rb1};
            mul.rn.f32x2 pd, pa, pb;
            mov.b64 {rd0, rd1}, pd;
            mov.b32 $0, rd0; mov.b32 $1, rd1;
        }""",
        "=f,=f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(f32, res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(f32, res, [1], loc=loc, ip=ip)),
    )



@dsl_user_op
def _fma_rn_f32x2(a0, a1, b0, b1, c0, c1, *, loc=None, ip=None):
    """Exact IEEE-754 RN packed FP32x2 FMA (0-ULP identical to two ``fma.rn.f32``)."""
    f32 = Float32.mlir_type
    struct_ty = llvm.StructType.get_literal([f32, f32])
    res = llvm.inline_asm(
        struct_ty,
        [Float32(v).ir_value(loc=loc, ip=ip) for v in (a0, a1, b0, b1, c0, c1)],
        """{
            .reg .b32 ra0, ra1, rb0, rb1, rc0, rc1, rd0, rd1;
            .reg .b64 pa, pb, pc, pd;
            mov.b32 ra0, $2; mov.b32 ra1, $3;
            mov.b32 rb0, $4; mov.b32 rb1, $5;
            mov.b32 rc0, $6; mov.b32 rc1, $7;
            mov.b64 pa, {ra0, ra1};
            mov.b64 pb, {rb0, rb1};
            mov.b64 pc, {rc0, rc1};
            fma.rn.f32x2 pd, pa, pb, pc;
            mov.b64 {rd0, rd1}, pd;
            mov.b32 $0, rd0; mov.b32 $1, rd1;
        }""",
        "=f,=f,f,f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(f32, res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(f32, res, [1], loc=loc, ip=ip)),
    )



@dsl_user_op
def _rsqrt_approx_ftz_f32(a, *, loc=None, ip=None) -> Float32:
    """Exact PTX ``rsqrt.approx.ftz.f32`` matching Triton ``tl.rsqrt``."""
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "rsqrt.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )



@dsl_user_op
def _inv_sqrt_rn_f32(a, *, loc=None, ip=None) -> Float32:
    """Exact ``1.0 / sqrt.rn.f32(a)`` via ``div.full.f32`` matching Triton ``1.0 / tl.sqrt``."""
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Float32(a).ir_value(loc=loc, ip=ip)],
            """{
                .reg .f32 s;
                sqrt.rn.f32 s, $1;
                div.full.f32 $0, 0f3F800000, s;
            }""",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )



@dsl_user_op
def _swiglu_quant8_bf16_halfwarp_ue8m0(
    gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3, *, loc=None, ip=None
):
    """Exact 0-ULP fused BF16 SwiGLU + 1x128 half-warp UE8M0 FP8 E4M3 quant (2x u32 + exp).

    Matches ``_swiglu_bf16_x8`` + ``_quant_8_f32_halfwarp`` bit-for-bit across all
    finite BF16 inputs while cutting XU/CVT ops by ~2.5x:
    - ``mul.rn.f32x2`` / ``add.rn.f32x2`` + non-FTZ ``ex2.approx.f32`` / ``rcp.approx.f32``
    - ``cvt.rn.bf16x2.f32`` + ``mul.rn.bf16x2`` (eliminates 32 scalar BF16 CVTs/8 elems)
    - ``abs.bf16x2`` / ``max.bf16x2`` SIMD amax + 4-step half-warp butterfly
    - 3-instruction bit-exact UE8M0 (eliminates ``div.full.f32(amax, 448.0)``)
    """
    u32 = Uint32.mlir_type
    struct_ty = llvm.StructType.get_literal([u32, u32, u32])
    res = llvm.inline_asm(
        struct_ty,
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3)],
        """{
            .reg .u32 lo0, hi0, lo1, hi1;
            .reg .b32 b0, b1, b2, b3;
            .reg .f32 g0, g1, t0, t1, t2, t3;
            .reg .f32 e0, e1, e2, e3, r0, r1, r2, r3;
            .reg .b64 pg0, pg1, pt0, pt1, pe0, pe1, pr0, pr1, k_nlog2e, k_one, k_inv;
            .reg .b32 s0, s1, y0, y1, y2, y3;
            .reg .b32 a0, a1, a2, a3, bm0, bm1;
            .reg .f32 mx, sh;
            .reg .u32 mx_bits, exp_bits, inv_bits;
            .reg .b16 p0, p1, p2, p3;

            mov.b64 k_nlog2e, 0xBFB8AA3BBFB8AA3B;
            mov.b64 k_one,    0x3F8000003F800000;

            // Pairs 0 & 1 (gw0, uw0) and (gw1, uw1) interleaved for SFU/FMA ILP.
            shl.b32 lo0, $3, 16;  and.b32 hi0, $3, 0xffff0000;
            shl.b32 lo1, $4, 16;  and.b32 hi1, $4, 0xffff0000;
            mov.b64 pg0, {lo0, hi0};
            mov.b64 pg1, {lo1, hi1};
            mul.rn.f32x2 pt0, pg0, k_nlog2e;
            mul.rn.f32x2 pt1, pg1, k_nlog2e;
            mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
            mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
            ex2.approx.f32 e0, t0;  ex2.approx.f32 e1, t1;
            ex2.approx.f32 e2, t2;  ex2.approx.f32 e3, t3;
            mov.b32 b0, e0; mov.b32 b1, e1; mov.b32 b2, e2; mov.b32 b3, e3;
            mov.b64 pe0, {b0, b1};  mov.b64 pe1, {b2, b3};
            add.rn.f32x2 pe0, k_one, pe0;
            add.rn.f32x2 pe1, k_one, pe1;
            mov.b64 {b0, b1}, pe0;  mov.b64 {b2, b3}, pe1;
            mov.b32 e0, b0; mov.b32 e1, b1; mov.b32 e2, b2; mov.b32 e3, b3;
            rcp.approx.f32 r0, e0;  rcp.approx.f32 r1, e1;
            rcp.approx.f32 r2, e2;  rcp.approx.f32 r3, e3;
            mov.b32 b0, r0; mov.b32 b1, r1; mov.b32 b2, r2; mov.b32 b3, r3;
            mov.b64 pr0, {b0, b1};  mov.b64 pr1, {b2, b3};
            mul.rn.f32x2 pt0, pg0, pr0;
            mul.rn.f32x2 pt1, pg1, pr1;
            mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
            mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
            cvt.rn.bf16x2.f32 s0, t1, t0;
            cvt.rn.bf16x2.f32 s1, t3, t2;
            mul.rn.bf16x2 y0, s0, $7;
            mul.rn.bf16x2 y1, s1, $8;

            // Pairs 2 & 3 (gw2, uw2) and (gw3, uw3), reusing all FP32 temporaries.
            shl.b32 lo0, $5, 16;  and.b32 hi0, $5, 0xffff0000;
            shl.b32 lo1, $6, 16;  and.b32 hi1, $6, 0xffff0000;
            mov.b64 pg0, {lo0, hi0};
            mov.b64 pg1, {lo1, hi1};
            mul.rn.f32x2 pt0, pg0, k_nlog2e;
            mul.rn.f32x2 pt1, pg1, k_nlog2e;
            mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
            mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
            ex2.approx.f32 e0, t0;  ex2.approx.f32 e1, t1;
            ex2.approx.f32 e2, t2;  ex2.approx.f32 e3, t3;
            mov.b32 b0, e0; mov.b32 b1, e1; mov.b32 b2, e2; mov.b32 b3, e3;
            mov.b64 pe0, {b0, b1};  mov.b64 pe1, {b2, b3};
            add.rn.f32x2 pe0, k_one, pe0;
            add.rn.f32x2 pe1, k_one, pe1;
            mov.b64 {b0, b1}, pe0;  mov.b64 {b2, b3}, pe1;
            mov.b32 e0, b0; mov.b32 e1, b1; mov.b32 e2, b2; mov.b32 e3, b3;
            rcp.approx.f32 r0, e0;  rcp.approx.f32 r1, e1;
            rcp.approx.f32 r2, e2;  rcp.approx.f32 r3, e3;
            mov.b32 b0, r0; mov.b32 b1, r1; mov.b32 b2, r2; mov.b32 b3, r3;
            mov.b64 pr0, {b0, b1};  mov.b64 pr1, {b2, b3};
            mul.rn.f32x2 pt0, pg0, pr0;
            mul.rn.f32x2 pt1, pg1, pr1;
            mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
            mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
            cvt.rn.bf16x2.f32 s0, t1, t0;
            cvt.rn.bf16x2.f32 s1, t3, t2;
            mul.rn.bf16x2 y2, s0, $9;
            mul.rn.bf16x2 y3, s1, $10;

            // SIMD BF16x2 abs-max + 16-lane half-warp butterfly reduction.
            abs.bf16x2 a0, y0;  abs.bf16x2 a1, y1;
            abs.bf16x2 a2, y2;  abs.bf16x2 a3, y3;
            max.bf16x2 bm0, a0, a1;
            max.bf16x2 bm1, a2, a3;
            max.bf16x2 bm0, bm0, bm1;
            shl.b32 lo0, bm0, 16;  and.b32 hi0, bm0, 0xffff0000;
            mov.b32 g0, lo0;  mov.b32 g1, hi0;
            max.f32 mx, g0, g1;
            shfl.sync.bfly.b32 sh, mx, 8, 31, 0xffffffff;  max.f32 mx, mx, sh;
            shfl.sync.bfly.b32 sh, mx, 4, 31, 0xffffffff;  max.f32 mx, mx, sh;
            shfl.sync.bfly.b32 sh, mx, 2, 31, 0xffffffff;  max.f32 mx, mx, sh;
            shfl.sync.bfly.b32 sh, mx, 1, 31, 0xffffffff;  max.f32 mx, mx, sh;

            // Exact 3-instruction UE8M0 scale (0 diffs across all 32,640 finite BF16s).
            max.f32 mx, mx, 0f38D1B717;
            mov.b32 mx_bits, mx;
            add.u32 mx_bits, mx_bits, 0x001fffff;
            and.b32 exp_bits, mx_bits, 0x7f800000;
            sub.u32 exp_bits, exp_bits, 0x04000000;
            sub.u32 inv_bits, 0x7f000000, exp_bits;
            shr.u32 $2, exp_bits, 23;
            mov.b64 k_inv, {inv_bits, inv_bits};

            // Packed f32x2 scaling + satfinite FP8 E4M3x2 conversion.
            shl.b32 lo0, y0, 16;  and.b32 hi0, y0, 0xffff0000;
            shl.b32 lo1, y1, 16;  and.b32 hi1, y1, 0xffff0000;
            mov.b64 pg0, {lo0, hi0};
            mov.b64 pg1, {lo1, hi1};
            mul.rn.f32x2 pt0, pg0, k_inv;
            mul.rn.f32x2 pt1, pg1, k_inv;
            mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
            mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
            cvt.rn.satfinite.e4m3x2.f32 p0, t1, t0;
            cvt.rn.satfinite.e4m3x2.f32 p1, t3, t2;
            mov.b32 $0, {p0, p1};

            shl.b32 lo0, y2, 16;  and.b32 hi0, y2, 0xffff0000;
            shl.b32 lo1, y3, 16;  and.b32 hi1, y3, 0xffff0000;
            mov.b64 pg0, {lo0, hi0};
            mov.b64 pg1, {lo1, hi1};
            mul.rn.f32x2 pt0, pg0, k_inv;
            mul.rn.f32x2 pt1, pg1, k_inv;
            mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
            mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
            cvt.rn.satfinite.e4m3x2.f32 p2, t1, t0;
            cvt.rn.satfinite.e4m3x2.f32 p3, t3, t2;
            mov.b32 $1, {p2, p3};
        }""",
        "=r,=r,=r,r,r,r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(u32, res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(u32, res, [1], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(u32, res, [2], loc=loc, ip=ip)),
    )



@dsl_user_op
def _pair_wsum_bf16x8_f32x2(
    a0, a1, a2, a3, wa, b0, b1, b2, b3, wb, *, loc=None, ip=None
):
    """Exact 0-ULP weighted sum of two BF16x8 vectors (zero FMA contraction on SM100/SM103).

    Uses scalar ``mul.rn.f32`` + ``add.rn.f32`` instead of ``mul.rn.f32x2`` + ``add.rn.f32x2``
    because ``sm_100a`` ptxas contracts ``mul.rn.f32x2 -> add.rn.f32x2`` into ``FFMA2``
    (~30 ppm 1-ULP drift on B200), while keeping single-block BF16x2 bit-unpacking.
    """
    f32 = Float32.mlir_type
    struct_ty = llvm.StructType.get_literal([f32] * 8)
    res = llvm.inline_asm(
        struct_ty,
        [
            Uint32(a0).ir_value(loc=loc, ip=ip),
            Uint32(a1).ir_value(loc=loc, ip=ip),
            Uint32(a2).ir_value(loc=loc, ip=ip),
            Uint32(a3).ir_value(loc=loc, ip=ip),
            Float32(wa).ir_value(loc=loc, ip=ip),
            Uint32(b0).ir_value(loc=loc, ip=ip),
            Uint32(b1).ir_value(loc=loc, ip=ip),
            Uint32(b2).ir_value(loc=loc, ip=ip),
            Uint32(b3).ir_value(loc=loc, ip=ip),
            Float32(wb).ir_value(loc=loc, ip=ip),
        ],
        """{
            .reg .u32 al, ah, bl, bh;
            .reg .f32 fa0, fa1, fb0, fb1, ma0, ma1, mb0, mb1;

            shl.b32 al, $8, 16;   and.b32 ah, $8, 0xffff0000;
            shl.b32 bl, $13, 16;  and.b32 bh, $13, 0xffff0000;
            mov.b32 fa0, al; mov.b32 fa1, ah; mov.b32 fb0, bl; mov.b32 fb1, bh;
            mul.rn.f32 ma0, fa0, $12;  mul.rn.f32 mb0, fb0, $17;  add.rn.f32 $0, ma0, mb0;
            mul.rn.f32 ma1, fa1, $12;  mul.rn.f32 mb1, fb1, $17;  add.rn.f32 $1, ma1, mb1;

            shl.b32 al, $9, 16;   and.b32 ah, $9, 0xffff0000;
            shl.b32 bl, $14, 16;  and.b32 bh, $14, 0xffff0000;
            mov.b32 fa0, al; mov.b32 fa1, ah; mov.b32 fb0, bl; mov.b32 fb1, bh;
            mul.rn.f32 ma0, fa0, $12;  mul.rn.f32 mb0, fb0, $17;  add.rn.f32 $2, ma0, mb0;
            mul.rn.f32 ma1, fa1, $12;  mul.rn.f32 mb1, fb1, $17;  add.rn.f32 $3, ma1, mb1;

            shl.b32 al, $10, 16;  and.b32 ah, $10, 0xffff0000;
            shl.b32 bl, $15, 16;  and.b32 bh, $15, 0xffff0000;
            mov.b32 fa0, al; mov.b32 fa1, ah; mov.b32 fb0, bl; mov.b32 fb1, bh;
            mul.rn.f32 ma0, fa0, $12;  mul.rn.f32 mb0, fb0, $17;  add.rn.f32 $4, ma0, mb0;
            mul.rn.f32 ma1, fa1, $12;  mul.rn.f32 mb1, fb1, $17;  add.rn.f32 $5, ma1, mb1;

            shl.b32 al, $11, 16;  and.b32 ah, $11, 0xffff0000;
            shl.b32 bl, $16, 16;  and.b32 bh, $16, 0xffff0000;
            mov.b32 fa0, al; mov.b32 fa1, ah; mov.b32 fb0, bl; mov.b32 fb1, bh;
            mul.rn.f32 ma0, fa0, $12;  mul.rn.f32 mb0, fb0, $17;  add.rn.f32 $6, ma0, mb0;
            mul.rn.f32 ma1, fa1, $12;  mul.rn.f32 mb1, fb1, $17;  add.rn.f32 $7, ma1, mb1;
        }""",
        "=f,=f,=f,=f,=f,=f,=f,=f,r,r,r,r,f,r,r,r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(f32, res, [i], loc=loc, ip=ip)) for i in range(8))


add_rn_f32x2 = _add_rn_f32x2
mul_rn_f32x2 = _mul_rn_f32x2
fma_rn_f32x2 = _fma_rn_f32x2
rsqrt_approx_ftz_f32 = _rsqrt_approx_ftz_f32
inv_sqrt_rn_f32 = _inv_sqrt_rn_f32
swiglu_quant8_bf16_halfwarp_ue8m0 = _swiglu_quant8_bf16_halfwarp_ue8m0
pair_wsum_bf16x8_f32x2 = _pair_wsum_bf16x8_f32x2



@dsl_user_op
def _neg_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "neg.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


neg_f32 = _neg_f32


@dsl_user_op
def _rsqrt_rn(val, *, loc=None, ip=None):
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Float32(val).ir_value(loc=loc, ip=ip)],
            """{
                .reg .f32 y, y2, neg_v, e, hy;
                rsqrt.approx.f32 y, $1;
                mul.rn.f32 y2, y, y;
                neg.f32 neg_v, $1;
                fma.rn.f32 e, neg_v, y2, 0f3f800000;
                mul.rn.f32 hy, y, 0f3f000000;
                fma.rn.f32 $0, hy, e, y;
            }""",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


rsqrt_rn = _rsqrt_rn


__all__ = [
    "_neg_f32",
    "neg_f32",
    "_rsqrt_rn",
    "rsqrt_rn",
    "UE8M0_AMAX_FLOOR_BWD",
    "UE8M0_AMAX_FLOOR_BWD_HEX",
    "UE8M0_AMAX_FLOOR_FWD",
    "UE8M0_AMAX_FLOOR_FWD_HEX",
    "_abs_f32",
    "_add_rn",
    "_add_rn_f32x2",
    "_atomic_add_i32",
    "_atomic_exch_i32",
    "_bar_warp_sync",
    "_bf16x16_max_bf16x2",
    "_bf16x2_abs_max4",
    "_bf16x2_abs_max_acc",
    "_bf16x2_add_rn",
    "_bf16x2_bcast_hi",
    "_bf16x2_bcast_lo",
    "_bf16x2_fma_rn",
    "_bf16x2_max2",
    "_bf16x2_mul_rn",
    "_bf16x2_to_max_f32",
    "_bf16x4_add_rn_i64",
    "_bitcast_f32_to_i32",
    "_bitcast_i32_to_f32",
    "_ctz_u32",
    "_cvt_bf16_rn",
    "_cvt_f32x4_to_e4m3x4",
    "_div_approx",
    "_div_full",
    "_div_rn_f32",
    "_dswiglu_bf16x2_step",
    "_ex2_ftz",
    "_ex2_noftz",
    "_f32_add",
    "_f32_fma_uncontracted",
    "_f32_mul",
    "_f32_to_desc_i64",
    "_f32_to_ordered_u32",
    "_fma_rn",
    "_fma_rn_f32x2",
    "_fp8_pack_qwarp_exps",
    "_fp8_quant16_bf16_qwarp_ue8m0",
    "_fp8_ue8m0_from_4_warp_max",
    "_fp8_ue8m0_from_amax_f32",
    "_interleave_bf16x2_u32",
    "_inv_sqrt_rn_f32",
    "_ld_shared_cluster_f32",
    "_ld_shared_cluster_v2_f32",
    "_ldmatrix_x2",
    "_ldmatrix_x2_sync",
    "_ldmatrix_x2_trans",
    "_ldmatrix_x2_trans_sync",
    "_ldmatrix_x4",
    "_ldmatrix_x4_sync",
    "_ldmatrix_x4_trans",
    "_ldmatrix_x4_trans_sync",
    "_lg2_ftz",
    "_match_any_sync_s32",
    "_max_f32",
    "_min_f32",
    "_mma_m16n8k16_bf16",
    "_mul_rn",
    "_mul_rn_f32x2",
    "_nv_expf_triton",
    "_nv_log2f",
    "_nv_logf",
    "_pack_bf16x2",
    "_pack_halfwarp_exps",
    "_pair_wsum_bf16x8_f32x2",
    "_popc_u32",
    "_quant4_bf16x2_col_scales",
    "_quant8_bf16_halfwarp_ue8m0_fast",
    "_quant8_bf16x2_with_inv_scale",
    "_rcp_approx_noftz_f32",
    "_rcp_rn",
    "_round8_f32_to_bf16x2_and_amax_bf16x2",
    "_round8_f32_to_bf16x2_and_amax_f32",
    "_round_bf16_f32",
    "_rsqrt_approx_ftz_f32",
    "_rsqrt_approx_noftz",
    "_shfl_bfly_f32",
    "_shfl_bfly_s32",
    "_shfl_bfly_s64",
    "_shfl_bfly_u32",
    "_shfl_idx_f32",
    "_shfl_idx_s32",
    "_shfl_up_s32",
    "_sqrt_rn_f32",
    "_stmatrix_x2",
    "_stmatrix_x4",
    "_sub_rn",
    "_swiglu_quant8_bf16_halfwarp_ue8m0",
    "_syncwarp",
    "_tcgen05_gemm_zero_init",
    "_tcgen05_mma_ws_ss",
    "_tcgen05_mma_ws_ts",
    "_transpose_4x4_u8",
    "_unpack_bf16x2",
    "_warp_redux_max_f32",
    "_warp_sum_f32",
    "abs_f32",
    "add_rn",
    "add_rn_f32x2",
    "atomic_add_i32",
    "atomic_exch_i32",
    "bar_warp_sync",
    "bf16x16_max_bf16x2",
    "bf16x2_abs_max4",
    "bf16x2_abs_max_acc",
    "bf16x2_add_rn",
    "bf16x2_bcast_hi",
    "bf16x2_bcast_lo",
    "bf16x2_fma_rn",
    "bf16x2_max2",
    "bf16x2_mul_rn",
    "bf16x2_to_max_f32",
    "bf16x4_add_rn_i64",
    "bitcast_f32_to_i32",
    "bitcast_i32_to_f32",
    "ctz_u32",
    "cvt_bf16_rn",
    "cvt_f32x4_to_e4m3x4",
    "div_approx",
    "div_full",
    "div_rn_f32",
    "dswiglu_bf16x2_step",
    "ex2_ftz",
    "ex2_noftz",
    "f32_add",
    "f32_fma_uncontracted",
    "f32_mul",
    "f32_to_desc_i64",
    "f32_to_ordered_u32",
    "fma_rn",
    "fma_rn_f32x2",
    "fp8_pack_qwarp_exps",
    "fp8_quant16_bf16_qwarp_ue8m0",
    "fp8_ue8m0_from_4_warp_max",
    "fp8_ue8m0_from_amax_f32",
    "interleave_bf16x2_u32",
    "inv_sqrt_rn_f32",
    "ld_shared_cluster_f32",
    "ld_shared_cluster_v2_f32",
    "ldmatrix_x2",
    "ldmatrix_x2_sync",
    "ldmatrix_x2_trans",
    "ldmatrix_x2_trans_sync",
    "ldmatrix_x4",
    "ldmatrix_x4_sync",
    "ldmatrix_x4_trans",
    "ldmatrix_x4_trans_sync",
    "lg2_ftz",
    "match_any_sync_s32",
    "max_f32",
    "min_f32",
    "mma_m16n8k16_bf16",
    "mul_rn",
    "mul_rn_f32x2",
    "nv_expf_triton",
    "nv_log2f",
    "nv_logf",
    "pack_bf16x2",
    "pack_halfwarp_exps",
    "pair_wsum_bf16x8_f32x2",
    "popc_u32",
    "quant4_bf16x2_col_scales",
    "quant8_bf16_halfwarp_ue8m0_fast",
    "quant8_bf16x2_with_inv_scale",
    "rcp_approx_noftz_f32",
    "rcp_rn",
    "round8_f32_to_bf16x2_and_amax_bf16x2",
    "round8_f32_to_bf16x2_and_amax_f32",
    "round_bf16_f32",
    "rsqrt_approx_ftz_f32",
    "rsqrt_approx_noftz",
    "shfl_bfly_f32",
    "shfl_bfly_s32",
    "shfl_bfly_s64",
    "shfl_bfly_u32",
    "shfl_idx_f32",
    "shfl_idx_s32",
    "shfl_up_s32",
    "sqrt_rn_f32",
    "stmatrix_x2",
    "stmatrix_x4",
    "sub_rn",
    "swiglu_quant8_bf16_halfwarp_ue8m0",
    "syncwarp",
    "tcgen05_gemm_zero_init",
    "tcgen05_mma_ws_ss",
    "tcgen05_mma_ws_ts",
    "transpose_4x4_u8",
    "unpack_bf16x2",
    "warp_redux_max_f32",
    "warp_sum_f32",
]
