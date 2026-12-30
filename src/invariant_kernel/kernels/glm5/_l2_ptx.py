# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Private L2 cache-policy and read-only load inline-PTX helpers for GLM-5 SM100/SM103 kernels.

Kept inside ``kernels/glm5/`` until ``kernels/common/cute_ptx_mem.py`` is assigned to a campaign window.
All helpers set ``has_side_effects=True`` per ``test_sm100_kernel_hygiene_contracts.py``.
"""

from __future__ import annotations

from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.typing import Float32, Int32, Int64, Uint32

_EVICT_FIRST: int = 0x12F0000000000000


@dsl_user_op
def cp_async_cg_ef_16(smem_u32, gmem_i64, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Uint32(smem_u32).ir_value(loc=loc, ip=ip),
            Int64(gmem_i64).ir_value(loc=loc, ip=ip),
            Int64(_EVICT_FIRST).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::cache_hint.L2::128B [$0], [$1], 16, $2;",
        "r,l,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_nc_s32(addr_i64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            Int32.mlir_type,
            [Int64(addr_i64).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def tma_gather4_evict_last(
    tma_desc_ptr, dst_smem_ptr, mbarrier_ptr, col_idx, row_indices, *, loc=None, ip=None
):
    # Constant-immediate cache policy avoids createpolicy live b64 register spill in WG3.
    llvm.inline_asm(
        None,
        [
            Int32(dst_smem_ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            Int64(tma_desc_ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            Int32(col_idx).ir_value(loc=loc, ip=ip),
            Int32(row_indices[0]).ir_value(loc=loc, ip=ip),
            Int32(row_indices[1]).ir_value(loc=loc, ip=ip),
            Int32(row_indices[2]).ir_value(loc=loc, ip=ip),
            Int32(row_indices[3]).ir_value(loc=loc, ip=ip),
            Int32(mbarrier_ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes.L2::cache_hint.cta_group::1 [$0], [$1, {$2, $3, $4, $5, $6}], [$7], 0x14F0000000000000;",
        "r,l,r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_cs_v4_f32(addr_i64, *, loc=None, ip=None):
    ty = Float32.mlir_type
    st_ty = llvm.StructType.get_literal([ty] * 4)
    res = llvm.inline_asm(
        st_ty,
        [Int64(addr_i64).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def f32_to_ordered_u32_canon(val, *, loc=None, ip=None):
    """Order-preserving FP32->Uint32 bijection (-0.0 -> +0.0, preserves NaN payload/sign)."""
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 b, m; .reg .pred pz; "
            "mov.b32 b, $1; "
            "setp.eq.b32 pz, b, 0x80000000; "
            "selp.b32 b, 0, b, pz; "
            "shr.s32 m, b, 31; "
            "or.b32 m, m, 0x80000000; "
            "xor.b32 $0, b, m; }",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f32_to_ordered_u32_poszero(val, *, loc=None, ip=None):
    """Order-preserving FP32->Uint32 bijection for inputs already canonicalized (-0.0 -> +0.0)."""
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 b, m; "
            "mov.b32 b, $1; "
            "shr.s32 m, b, 31; "
            "or.b32 m, m, 0x80000000; "
            "xor.b32 $0, b, m; }",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


__all__ = [
    "cp_async_cg_ef_16",
    "f32_to_ordered_u32_canon",
    "f32_to_ordered_u32_poszero",
    "ld_global_cs_v4_f32",
    "ld_global_nc_s32",
    "tma_gather4_evict_last",
]
