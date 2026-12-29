# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared CuTe DSL inline-PTX memory, cp.async, and system-scope P2P primitives for SM100 kernels."""

from __future__ import annotations

from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.typing import Float32, Int32, Int64, Uint32


def _b32_ir(val, *, loc=None, ip=None):
    if isinstance(val, (Int32, Uint32)):
        return val.ir_value(loc=loc, ip=ip)
    return Uint32(val).ir_value(loc=loc, ip=ip)


def _val_ir(val, elem_cls, *, loc=None, ip=None):
    if elem_cls is Uint32:
        return _b32_ir(val, loc=loc, ip=ip)
    return elem_cls(val).ir_value(loc=loc, ip=ip)


def _constraint(elem_cls) -> str:
    return "f" if elem_cls is Float32 else ("l" if elem_cls is Int64 else "r")


def _ld_s(ptr_ir, asm: str, elem_cls, *, shared: bool = False, loc=None, ip=None):
    c = _constraint(elem_cls)
    return elem_cls(
        llvm.inline_asm(
            elem_cls.mlir_type,
            [ptr_ir],
            asm,
            f"={c},{'r' if shared else 'l'}",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


def _st_s(ptr_ir, val, asm: str, elem_cls, *, shared: bool = False, loc=None, ip=None):
    c = _constraint(elem_cls)
    llvm.inline_asm(
        None,
        [ptr_ir, _val_ir(val, elem_cls, loc=loc, ip=ip)],
        asm,
        f"{'r' if shared else 'l'},{c}",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


def _st_v2(ptr_ir, vals, asm: str, elem_cls, *, shared: bool = False, loc=None, ip=None):
    c = _constraint(elem_cls)
    llvm.inline_asm(
        None,
        [ptr_ir, *(_val_ir(v, elem_cls, loc=loc, ip=ip) for v in vals)],
        asm,
        f"{'r' if shared else 'l'},{c},{c}",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


def _ld_v4(ptr_ir, asm: str, elem_cls, *, shared: bool = False, loc=None, ip=None):
    ty = elem_cls.mlir_type
    struct_ty = llvm.StructType.get_literal([ty] * 4)
    c = "=" + _constraint(elem_cls)
    res = llvm.inline_asm(
        struct_ty,
        [ptr_ir],
        asm,
        f"{c},{c},{c},{c},{'r' if shared else 'l'}",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return tuple(elem_cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(4))


def _st_v4(ptr_ir, vals, asm: str, elem_cls, *, shared: bool = False, loc=None, ip=None):
    c = _constraint(elem_cls)
    llvm.inline_asm(
        None,
        [ptr_ir, *(_val_ir(v, elem_cls, loc=loc, ip=ip) for v in vals)],
        asm,
        f"{'r' if shared else 'l'},{c},{c},{c},{c}",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# cp.async primitives
# ---------------------------------------------------------------------------


@dsl_user_op
def cp_async_ca_16(smem_u32, gmem_i64, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Uint32(smem_u32).ir_value(loc=loc, ip=ip), Int64(gmem_i64).ir_value(loc=loc, ip=ip)],
        "cp.async.ca.shared.global.L2::128B [$0], [$1], 16;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_cg_256(smem_u32, gmem_i64, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Uint32(smem_u32).ir_value(loc=loc, ip=ip), Int64(gmem_i64).ir_value(loc=loc, ip=ip)],
        "cp.async.cg.shared.global.L2::256B [$0], [$1], 16;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_commit(*, loc=None, ip=None):
    llvm.inline_asm(None, [], "cp.async.commit_group;", "", has_side_effects=True, is_align_stack=False, loc=loc, ip=ip)


@dsl_user_op
def cp_async_wait_group(n: int, *, loc=None, ip=None):
    llvm.inline_asm(
        None, [], f"cp.async.wait_group {int(n)};", "", has_side_effects=True, is_align_stack=False, loc=loc, ip=ip
    )


# ---------------------------------------------------------------------------
# Shared-memory load/store primitives
# ---------------------------------------------------------------------------


@dsl_user_op
def ld_shared_u32(smem_u32, *, loc=None, ip=None) -> Uint32:
    return _ld_s(_b32_ir(smem_u32, loc=loc, ip=ip), "ld.shared.u32 $0, [$1];", Uint32, shared=True, loc=loc, ip=ip)


@dsl_user_op
def st_shared_u32(smem_u32, val, *, loc=None, ip=None):
    _st_s(_b32_ir(smem_u32, loc=loc, ip=ip), val, "st.shared.u32 [$0], $1;", Uint32, shared=True, loc=loc, ip=ip)


@dsl_user_op
def ld_shared_s32(smem_u32, *, loc=None, ip=None) -> Int32:
    return _ld_s(_b32_ir(smem_u32, loc=loc, ip=ip), "ld.shared.s32 $0, [$1];", Int32, shared=True, loc=loc, ip=ip)


@dsl_user_op
def st_shared_s32(smem_u32, val, *, loc=None, ip=None):
    _st_s(_b32_ir(smem_u32, loc=loc, ip=ip), val, "st.shared.s32 [$0], $1;", Int32, shared=True, loc=loc, ip=ip)


@dsl_user_op
def ld_shared_f32(smem_u32, *, loc=None, ip=None) -> Float32:
    return _ld_s(_b32_ir(smem_u32, loc=loc, ip=ip), "ld.shared.f32 $0, [$1];", Float32, shared=True, loc=loc, ip=ip)


@dsl_user_op
def st_shared_f32(smem_u32, val_f32, *, loc=None, ip=None):
    _st_s(_b32_ir(smem_u32, loc=loc, ip=ip), val_f32, "st.shared.f32 [$0], $1;", Float32, shared=True, loc=loc, ip=ip)


@dsl_user_op
def ld_shared_v4_u32(smem_u32, *, loc=None, ip=None):
    return _ld_v4(
        Uint32(smem_u32).ir_value(loc=loc, ip=ip), "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];", Uint32, shared=True, loc=loc, ip=ip
    )


@dsl_user_op
def ld_shared_v4_f32(smem_u32, *, loc=None, ip=None):
    return _ld_v4(
        Uint32(smem_u32).ir_value(loc=loc, ip=ip), "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];", Float32, shared=True, loc=loc, ip=ip
    )


@dsl_user_op
def st_shared_v4_f32(smem_u32, v0, v1, v2, v3, *, loc=None, ip=None):
    _st_v4(
        Uint32(smem_u32).ir_value(loc=loc, ip=ip),
        (v0, v1, v2, v3),
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        Float32,
        shared=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_shared_v4_u32(smem_u32, v0, v1, v2, v3, *, loc=None, ip=None):
    _st_v4(
        Uint32(smem_u32).ir_value(loc=loc, ip=ip),
        (v0, v1, v2, v3),
        "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
        Uint32,
        shared=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def smem_atomic_add_s32(smem_base_u32, idx, val, *, loc=None, ip=None) -> Int32:
    res = llvm.inline_asm(
        Int32.mlir_type,
        [
            Uint32(smem_base_u32).ir_value(loc=loc, ip=ip),
            Int32(idx).ir_value(loc=loc, ip=ip),
            Int32(val).ir_value(loc=loc, ip=ip),
        ],
        "{\n  .reg .u32 %addr;\n  mad.lo.u32 %addr, $2, 4, $1;\n  atom.shared.add.u32 $0, [%addr], $3;\n}",
        "=r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


# ---------------------------------------------------------------------------
# Global scalar load/store primitives
# ---------------------------------------------------------------------------


@dsl_user_op
def ld_global_f32(addr_i64, *, loc=None, ip=None) -> Float32:
    return _ld_s(Int64(addr_i64).ir_value(loc=loc, ip=ip), "ld.global.f32 $0, [$1];", Float32, loc=loc, ip=ip)


@dsl_user_op
def ld_global_s32(addr_i64, *, loc=None, ip=None) -> Int32:
    return _ld_s(Int64(addr_i64).ir_value(loc=loc, ip=ip), "ld.global.s32 $0, [$1];", Int32, loc=loc, ip=ip)


@dsl_user_op
def ld_global_u32(addr_i64, *, loc=None, ip=None) -> Int32:
    return _ld_s(Int64(addr_i64).ir_value(loc=loc, ip=ip), "ld.global.u32 $0, [$1];", Int32, loc=loc, ip=ip)


@dsl_user_op
def ld_global_cg_u32(addr_i64, *, loc=None, ip=None) -> Int32:
    return _ld_s(Int64(addr_i64).ir_value(loc=loc, ip=ip), "ld.global.cg.u32 $0, [$1];", Int32, loc=loc, ip=ip)


@dsl_user_op
def st_global_u32(addr_i64, val, *, loc=None, ip=None):
    _st_s(Int64(addr_i64).ir_value(loc=loc, ip=ip), val, "st.global.u32 [$0], $1;", Uint32, loc=loc, ip=ip)


@dsl_user_op
def st_global_cg_u32(addr_i64, val, *, loc=None, ip=None):
    _st_s(Int64(addr_i64).ir_value(loc=loc, ip=ip), val, "st.global.cg.u32 [$0], $1;", Uint32, loc=loc, ip=ip)


@dsl_user_op
def st_global_cs_u32(addr_i64, val, *, loc=None, ip=None):
    _st_s(Int64(addr_i64).ir_value(loc=loc, ip=ip), val, "st.global.cs.u32 [$0], $1;", Uint32, loc=loc, ip=ip)


@dsl_user_op
def ld_global_nc_u64(addr_i64, *, loc=None, ip=None) -> Int64:
    return _ld_s(Int64(addr_i64).ir_value(loc=loc, ip=ip), "ld.global.nc.u64 $0, [$1];", Int64, loc=loc, ip=ip)


@dsl_user_op
def ld_global_cg_u64(addr_i64, *, loc=None, ip=None) -> Int64:
    return _ld_s(Int64(addr_i64).ir_value(loc=loc, ip=ip), "ld.global.cg.u64 $0, [$1];", Int64, loc=loc, ip=ip)


@dsl_user_op
def st_global_cg_u64(addr_i64, val, *, loc=None, ip=None):
    _st_s(Int64(addr_i64).ir_value(loc=loc, ip=ip), val, "st.global.cg.u64 [$0], $1;", Int64, loc=loc, ip=ip)


@dsl_user_op
def ld_global_u16(addr_i64, *, loc=None, ip=None) -> Int32:
    return _ld_s(
        Int64(addr_i64).ir_value(loc=loc, ip=ip),
        "{ .reg .u16 t; ld.global.u16 t, [$1]; cvt.u32.u16 $0, t; }",
        Int32,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_cg_u16(addr_i64, *, loc=None, ip=None) -> Int32:
    return _ld_s(
        Int64(addr_i64).ir_value(loc=loc, ip=ip),
        "{ .reg .u16 t; ld.global.cg.u16 t, [$1]; cvt.u32.u16 $0, t; }",
        Int32,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_u16(addr_i64, val, *, loc=None, ip=None):
    _st_s(
        Int64(addr_i64).ir_value(loc=loc, ip=ip),
        val,
        "{ .reg .u16 t; cvt.u16.u32 t, $1; st.global.u16 [$0], t; }",
        Uint32,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_cg_u16(addr_i64, val, *, loc=None, ip=None):
    _st_s(
        Int64(addr_i64).ir_value(loc=loc, ip=ip),
        val,
        "{ .reg .u16 t; cvt.u16.u32 t, $1; st.global.cg.u16 [$0], t; }",
        Uint32,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_u8(addr_i64, val, *, loc=None, ip=None):
    _st_s(Int64(addr_i64).ir_value(loc=loc, ip=ip), val, "st.global.u8 [$0], $1;", Uint32, loc=loc, ip=ip)


# ---------------------------------------------------------------------------
# Global vectorized (v2 / v4) load/store primitives
# ---------------------------------------------------------------------------


@dsl_user_op
def st_global_v2_u32(addr_i64, v0, v1, *, loc=None, ip=None):
    _st_v2(Int64(addr_i64).ir_value(loc=loc, ip=ip), (v0, v1), "st.global.v2.u32 [$0], {$1, $2};", Uint32, loc=loc, ip=ip)


@dsl_user_op
def st_global_cs_v2_u32(addr_i64, v0, v1, *, loc=None, ip=None):
    _st_v2(Int64(addr_i64).ir_value(loc=loc, ip=ip), (v0, v1), "st.global.cs.v2.u32 [$0], {$1, $2};", Uint32, loc=loc, ip=ip)


@dsl_user_op
def st_global_v2_f32(addr_i64, v0, v1, *, loc=None, ip=None):
    _st_v2(Int64(addr_i64).ir_value(loc=loc, ip=ip), (v0, v1), "st.global.v2.f32 [$0], {$1, $2};", Float32, loc=loc, ip=ip)


@dsl_user_op
def ld_global_v4_u32(addr_i64, *, loc=None, ip=None):
    return _ld_v4(Int64(addr_i64).ir_value(loc=loc, ip=ip), "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];", Uint32, loc=loc, ip=ip)


@dsl_user_op
def ld_global_v4_i32(addr_i64, *, loc=None, ip=None):
    return _ld_v4(Int64(addr_i64).ir_value(loc=loc, ip=ip), "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];", Int32, loc=loc, ip=ip)


@dsl_user_op
def ld_global_cg_v4_i32(addr_i64, *, loc=None, ip=None):
    return _ld_v4(Int64(addr_i64).ir_value(loc=loc, ip=ip), "ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];", Int32, loc=loc, ip=ip)


@dsl_user_op
def ld_global_cs_v4_u32(addr_i64, *, loc=None, ip=None):
    return _ld_v4(Int64(addr_i64).ir_value(loc=loc, ip=ip), "ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];", Uint32, loc=loc, ip=ip)


@dsl_user_op
def st_global_v4_u32(addr_i64, v0, v1, v2, v3, *, loc=None, ip=None):
    _st_v4(Int64(addr_i64).ir_value(loc=loc, ip=ip), (v0, v1, v2, v3), "st.global.v4.u32 [$0], {$1, $2, $3, $4};", Uint32, loc=loc, ip=ip)


@dsl_user_op
def st_global_cg_v4_u32(addr_i64, v0, v1, v2, v3, *, loc=None, ip=None):
    _st_v4(Int64(addr_i64).ir_value(loc=loc, ip=ip), (v0, v1, v2, v3), "st.global.cg.v4.u32 [$0], {$1, $2, $3, $4};", Uint32, loc=loc, ip=ip)


@dsl_user_op
def st_global_cs_v4_u32(addr_i64, v0, v1, v2, v3, *, loc=None, ip=None):
    _st_v4(Int64(addr_i64).ir_value(loc=loc, ip=ip), (v0, v1, v2, v3), "st.global.cs.v4.u32 [$0], {$1, $2, $3, $4};", Uint32, loc=loc, ip=ip)


@dsl_user_op
def ld_global_v4_f32(addr_i64, *, loc=None, ip=None):
    return _ld_v4(Int64(addr_i64).ir_value(loc=loc, ip=ip), "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];", Float32, loc=loc, ip=ip)


@dsl_user_op
def ld_global_cs_v4_f32(addr_i64, *, loc=None, ip=None):
    return _ld_v4(Int64(addr_i64).ir_value(loc=loc, ip=ip), "ld.global.cs.v4.f32 {$0, $1, $2, $3}, [$4];", Float32, loc=loc, ip=ip)


@dsl_user_op
def st_global_v4_f32(addr_i64, v0, v1, v2, v3, *, loc=None, ip=None):
    _st_v4(Int64(addr_i64).ir_value(loc=loc, ip=ip), (v0, v1, v2, v3), "st.global.v4.f32 [$0], {$1, $2, $3, $4};", Float32, loc=loc, ip=ip)


@dsl_user_op
def st_global_cs_v4_f32(addr_i64, v0, v1, v2, v3, *, loc=None, ip=None):
    _st_v4(Int64(addr_i64).ir_value(loc=loc, ip=ip), (v0, v1, v2, v3), "st.global.cs.v4.f32 [$0], {$1, $2, $3, $4};", Float32, loc=loc, ip=ip)


@dsl_user_op
def ld_global_v4_u64(addr_i64, *, loc=None, ip=None):
    return _ld_v4(Int64(addr_i64).ir_value(loc=loc, ip=ip), "ld.global.v4.u64 {$0, $1, $2, $3}, [$4];", Int64, loc=loc, ip=ip)


@dsl_user_op
def ld_global_cg_v4_u64(addr_i64, *, loc=None, ip=None):
    return _ld_v4(Int64(addr_i64).ir_value(loc=loc, ip=ip), "ld.global.cg.v4.u64 {$0, $1, $2, $3}, [$4];", Int64, loc=loc, ip=ip)


@dsl_user_op
def st_global_v4_u64(addr_i64, v0, v1, v2, v3, *, loc=None, ip=None):
    _st_v4(Int64(addr_i64).ir_value(loc=loc, ip=ip), (v0, v1, v2, v3), "st.global.v4.u64 [$0], {$1, $2, $3, $4};", Int64, loc=loc, ip=ip)


@dsl_user_op
def st_global_cg_v4_u64(addr_i64, v0, v1, v2, v3, *, loc=None, ip=None):
    _st_v4(Int64(addr_i64).ir_value(loc=loc, ip=ip), (v0, v1, v2, v3), "st.global.cg.v4.u64 [$0], {$1, $2, $3, $4};", Int64, loc=loc, ip=ip)


@dsl_user_op
def ld_global_v4_u64_u32x8(addr_i64, *, loc=None, ip=None):
    """256-bit coalesced global load unpacked into 8 Uint32 registers."""
    u32 = Uint32.mlir_type
    struct_ty = llvm.StructType.get_literal([u32] * 8)
    res = llvm.inline_asm(
        struct_ty,
        [Int64(addr_i64).ir_value(loc=loc, ip=ip)],
        """{
            .reg .b64 q0, q1, q2, q3;
            ld.global.v4.u64 {q0, q1, q2, q3}, [$8];
            mov.b64 {$0, $1}, q0;
            mov.b64 {$2, $3}, q1;
            mov.b64 {$4, $5}, q2;
            mov.b64 {$6, $7}, q3;
        }""",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(u32, res, [i], loc=loc, ip=ip)) for i in range(8))


# ---------------------------------------------------------------------------
# System-scope P2P release/acquire synchronization
# ---------------------------------------------------------------------------


@dsl_user_op
def st_release_sys_global_u32(addr_i64, val, *, loc=None, ip=None):
    _st_s(Int64(addr_i64).ir_value(loc=loc, ip=ip), val, "st.release.sys.global.u32 [$0], $1;", Int32, loc=loc, ip=ip)


@dsl_user_op
def wait_acquire_sys_global_u32(addr_i64, target, *, loc=None, ip=None):
    # Spin with relaxed system loads to avoid repeated acquire-fence stalls, then
    # issue a single system-scope acquire load once target is observed.
    llvm.inline_asm(
        None,
        [Int64(addr_i64).ir_value(loc=loc, ip=ip), Int32(target).ir_value(loc=loc, ip=ip)],
        """{
            .reg .u32 v;
            .reg .s32 diff;
            .reg .pred p;
        WAIT_LOOP:
            ld.relaxed.sys.global.u32 v, [$0];
            sub.s32 diff, v, $1;
            setp.lt.s32 p, diff, 0;
            @p bra WAIT_LOOP;
            ld.acquire.sys.global.u32 v, [$0];
        }""",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def wait_acquire_sys_global_u32_backoff(addr_i64, target, *, loc=None, ip=None):
    # Hybrid acquire wait: zero-penalty acquire fast path -> 16 tight relaxed polls
    # (zero nanosleep jitter on active chunk-to-chunk NVLink5 streaming) -> progressive
    # nanosleep.u32 backoff (64 -> 128 -> 256 -> 512 ns cap) so multi-ms straggler waits
    # yield SM warp schedulers and cut L2/NVLink coherency polling for concurrent DeepGEMM.
    llvm.inline_asm(
        None,
        [Int64(addr_i64).ir_value(loc=loc, ip=ip), Int32(target).ir_value(loc=loc, ip=ip)],
        """{
            .reg .u32 v, ns, spins;
            .reg .s32 diff;
            .reg .pred p;
            ld.acquire.sys.global.u32 v, [$0];
            sub.s32 diff, v, $1;
            setp.ge.s32 p, diff, 0;
            @p bra WAIT_DONE;
            mov.u32 spins, 16;
        WAIT_FAST:
            ld.relaxed.sys.global.u32 v, [$0];
            sub.s32 diff, v, $1;
            setp.ge.s32 p, diff, 0;
            @p bra WAIT_ACQ;
            sub.u32 spins, spins, 1;
            setp.ne.u32 p, spins, 0;
            @p bra WAIT_FAST;
            mov.u32 ns, 64;
        WAIT_LOOP:
            nanosleep.u32 ns;
            ld.relaxed.sys.global.u32 v, [$0];
            sub.s32 diff, v, $1;
            setp.lt.s32 p, diff, 0;
            @!p bra WAIT_ACQ;
            shl.b32 ns, ns, 1;
            min.u32 ns, ns, 512;
            bra WAIT_LOOP;
        WAIT_ACQ:
            ld.acquire.sys.global.u32 v, [$0];
        WAIT_DONE:
        }""",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mapa_shared_cluster_u32(smem_u32, peer_rank, *, loc=None, ip=None) -> Uint32:
    """Map CTA-local SMEM offset into peer CTA's cluster DSMEM address space."""
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [
                Uint32(smem_u32).ir_value(loc=loc, ip=ip),
                Int32(peer_rank).ir_value(loc=loc, ip=ip),
            ],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def global_atomic_add_u32(addr_i64, val, *, loc=None, ip=None) -> Uint32:
    """Global unsigned 32-bit atomic add returning previous value."""
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [
                Int64(addr_i64).ir_value(loc=loc, ip=ip),
                Uint32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def global_atomic_add_rel_gpu_u32(addr_i64, val, *, loc=None, ip=None) -> Uint32:
    """GPU-scope release global unsigned 32-bit atomic add returning previous value."""
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [
                Int64(addr_i64).ir_value(loc=loc, ip=ip),
                Uint32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.global.release.gpu.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_acq_gpu_u32(addr_i64, *, loc=None, ip=None) -> Uint32:
    """GPU-scope acquire global unsigned 32-bit load."""
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [Int64(addr_i64).ir_value(loc=loc, ip=ip)],
            "ld.global.acquire.gpu.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def cvt_f32_to_e4m3_st_shared(smem_u32, val_f32, *, loc=None, ip=None):
    """Convert one FP32 value to satfinite FP8 E4M3 and store 1 byte to SMEM."""
    llvm.inline_asm(
        None,
        [
            Uint32(smem_u32).ir_value(loc=loc, ip=ip),
            Float32(val_f32).ir_value(loc=loc, ip=ip),
        ],
        """{
            .reg .b16 h0;
            .reg .u32 b0;
            cvt.rn.satfinite.e4m3x2.f32 h0, $1, $1;
            cvt.u32.u16 b0, h0;
            st.shared.u8 [$0], b0;
        }""",
        "r,f",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_shared_bf16_from_f32(smem_u32, val_f32, *, loc=None, ip=None):
    """Round FP32 -> BF16 (rn) and store 2 bytes to SMEM."""
    llvm.inline_asm(
        None,
        [
            Uint32(smem_u32).ir_value(loc=loc, ip=ip),
            Float32(val_f32).ir_value(loc=loc, ip=ip),
        ],
        """{
            .reg .b16 h0;
            cvt.rn.bf16.f32 h0, $1;
            st.shared.b16 [$0], h0;
        }""",
        "r,f",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_nc_v4_u32(addr_i64, *, loc=None, ip=None):
    """Load 4x u32 (16B) from read-only global memory via ``ld.global.nc.v4.u32``."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type] * 4),
        [Int64(addr_i64).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, res, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def ld_global_nc_v4_f32(addr_i64, *, loc=None, ip=None):
    """Load 4x f32 (16B) from read-only global memory via ``ld.global.nc.v4.f32``."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Float32.mlir_type] * 4),
        [Int64(addr_i64).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(Float32.mlir_type, res, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def st_shared_i64(smem_u32, val_i64, *, loc=None, ip=None):
    """Store 8 bytes (i64/u64) to SMEM via ``st.shared.u64``."""
    llvm.inline_asm(
        None,
        [Uint32(smem_u32).ir_value(loc=loc, ip=ip), Int64(val_i64).ir_value(loc=loc, ip=ip)],
        "st.shared.u64 [$0], $1;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_shared_i64(smem_u32, *, loc=None, ip=None) -> Int64:
    """Load 8 bytes (i64/u64) from SMEM via ``ld.shared.u64``."""
    return Int64(
        llvm.inline_asm(
            Int64.mlir_type,
            [Uint32(smem_u32).ir_value(loc=loc, ip=ip)],
            "ld.shared.u64 $0, [$1];",
            "=l,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )



@dsl_user_op
def ld_global_evict_first_v4_u32(addr_i64, *, loc=None, ip=None):
    u32 = Uint32.mlir_type
    struct_ty = llvm.StructType.get_literal([u32] * 4)
    res = llvm.inline_asm(
        struct_ty,
        [Int64(addr_i64).ir_value(loc=loc, ip=ip)],
        "ld.global.L1::evict_first.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(u32, res, [i], loc=loc, ip=ip)) for i in range(4))


__all__ = [
    "ld_global_evict_first_v4_u32",
    "cp_async_ca_16",
    "cp_async_cg_256",
    "cp_async_commit",
    "cp_async_wait_group",
    "cvt_f32_to_e4m3_st_shared",
    "global_atomic_add_rel_gpu_u32",
    "global_atomic_add_u32",
    "ld_global_acq_gpu_u32",
    "ld_global_cg_u16",
    "ld_global_cg_u32",
    "ld_global_cg_u64",
    "ld_global_cg_v4_i32",
    "ld_global_cg_v4_u64",
    "ld_global_cs_v4_f32",
    "ld_global_cs_v4_u32",
    "ld_global_f32",
    "ld_global_nc_u64",
    "ld_global_nc_v4_f32",
    "ld_global_nc_v4_u32",
    "ld_global_s32",
    "ld_global_u16",
    "ld_global_u32",
    "ld_global_v4_f32",
    "ld_global_v4_i32",
    "ld_global_v4_u32",
    "ld_global_v4_u64",
    "ld_global_v4_u64_u32x8",
    "ld_shared_f32",
    "ld_shared_i64",
    "ld_shared_s32",
    "ld_shared_u32",
    "ld_shared_v4_f32",
    "ld_shared_v4_u32",
    "mapa_shared_cluster_u32",
    "smem_atomic_add_s32",
    "st_global_cg_u16",
    "st_global_cg_u32",
    "st_global_cg_u64",
    "st_global_cg_v4_u32",
    "st_global_cg_v4_u64",
    "st_global_cs_u32",
    "st_global_cs_v2_u32",
    "st_global_cs_v4_f32",
    "st_global_cs_v4_u32",
    "st_global_u16",
    "st_global_u32",
    "st_global_u8",
    "st_global_v2_f32",
    "st_global_v2_u32",
    "st_global_v4_f32",
    "st_global_v4_u32",
    "st_global_v4_u64",
    "st_release_sys_global_u32",
    "st_shared_bf16_from_f32",
    "st_shared_f32",
    "st_shared_i64",
    "st_shared_s32",
    "st_shared_u32",
    "st_shared_v4_f32",
    "st_shared_v4_u32",
    "wait_acquire_sys_global_u32",
    "wait_acquire_sys_global_u32_backoff",
]
