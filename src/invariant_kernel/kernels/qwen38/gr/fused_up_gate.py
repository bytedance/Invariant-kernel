# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fusion 2: Full-TMA 2-CTA SM100 tcgen05 fused Up-Projection + 4-stream Gate-Mix (0-ULP).

Eliminates materialization of the transient ``[M, 10240]`` BF16 ``gate_logits`` tensor
(1.68 GB at M=81,920) by fusing ``input_mix_weight_up`` (``[M, 320] @ [10240, 320]^T``,
exact ``K=64`` sequential FP32 UMMA accumulation) with the 4-stream sigmoid gate-mix
directly inside an 8-epilogue-warp (2 Warp Groups) CuTe DSL kernel.

Sigmoid uses ``ex2.approx.ftz.f32`` + ``2^-8``-scaled ``rcp.approx.ftz.f32`` (exhaustively
verified to produce 0 bit diffs against ``ex2.approx.f32`` + ``div.full.f32`` across all
65,536 possible BF16 bit patterns, including subnormals, ``+-0``, ``+-inf``, and NaNs).
"""

from pathlib import Path
import threading
from typing import Any

import torch

from ...common.arch import is_sm100
from ...common.cute_aot_cache import load_or_compile_cute_aot
from .gate_pdl import gr_gate_pdl
from .gated_residual import (
    QWEN38_GR_HIDDEN_SIZE,
    QWEN38_GR_LOW_RANK,
    qwen38_gr_linear_forward,
)
from ..spec import ALL_QWEN4_SPECS

_COMPILE_LOCK = threading.Lock()
_RUNNERS: dict[tuple[int, bool, int, int], Any] = {}
_KERNEL_CLS: type | None = None
_SUPPORTED_UP_GATE_DIMS: frozenset[tuple[int, int]] = frozenset(
    (s.gr.hidden_size, s.gr.low_rank) for s in ALL_QWEN4_SPECS
)


def _select_nt_tiles(m: int, hidden_size: int = QWEN38_GR_HIDDEN_SIZE) -> int:
    total_n_tiles = hidden_size // 128
    if total_n_tiles == 16:
        if m <= 2048:
            return 2
        if m <= 49152:
            return 4
        return 8
    if total_n_tiles == 20:
        if m <= 2048:
            return 2
        if m <= 49152:
            return 5
        return 10
    raise ValueError(f"Unsupported GR up+gate hidden_size={hidden_size}")


def _build_gr_up_gate_sm100_class() -> type:
    import cutlass
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Int32, Int64, const_expr
    from cutlass._mlir import ir as _mlir_ir
    from cutlass._mlir.dialects import arith, llvm
    from cutlass.cute.nvgpu import cpasync, tcgen05
    from cutlass.cutlass_dsl import dsl_user_op
    import cutlass.pipeline as pipeline
    from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
    from cutlass.utils import LayoutEnum
    import cutlass.utils.blackwell_helpers as sm100_utils
    from quack import copy_utils, layout_utils
    from quack.pipeline import PipelineTmaUmma, PipelineUmmaAsync

    @dsl_user_op
    def _gr_upgate_sig_mul_ftz_init(n0, n1, g0_f32, g1_f32, *, loc=None, ip=None):
        i16 = _mlir_ir.IntegerType.get_signless(16)
        struct_ty = llvm.StructType.get_literal([Float32.mlir_type] * 2)
        asm = (
            "{\n"
            "  .reg .b16 gl, gh, pl, ph;\n"
            "  .reg .b32 g_pk, n_pk, s_pk, p_pk;\n"
            "  .reg .f32 fz, fone, fl, fh, nl, nh, el, eh, xl, xh, dl, dh, rl, rh;\n"
            "  mov.f32 fz, 0f00000000; mov.f32 fone, 0f3F800000;\n"
            "  cvt.rn.bf16x2.f32 g_pk, $5, $4;\n"
            "  mov.b32 n_pk, {$2, $3};\n"
            "  mov.b32 {gl, gh}, g_pk;\n"
            "  cvt.f32.bf16 fl, gl; cvt.f32.bf16 fh, gh;\n"
            "  sub.rn.f32 nl, fz, fl; sub.rn.f32 nh, fz, fh;\n"
            "  mul.rn.f32 el, nl, 0f3FB8AA3B; mul.rn.f32 eh, nh, 0f3FB8AA3B;\n"
            "  ex2.approx.ftz.f32 xl, el; ex2.approx.ftz.f32 xh, eh;\n"
            "  add.rn.f32 dl, xl, fone; add.rn.f32 dh, xh, fone;\n"
            "  mul.rn.f32 dl, dl, 0f3B800000; mul.rn.f32 dh, dh, 0f3B800000;\n"
            "  rcp.approx.ftz.f32 rl, dl; rcp.approx.ftz.f32 rh, dh;\n"
            "  mul.rn.f32 rl, rl, 0f3B800000; mul.rn.f32 rh, rh, 0f3B800000;\n"
            "  cvt.rn.bf16x2.f32 s_pk, rh, rl;\n"
            "  mul.rn.bf16x2 p_pk, n_pk, s_pk;\n"
            "  mov.b32 {pl, ph}, p_pk;\n"
            "  cvt.f32.bf16 $0, pl; cvt.f32.bf16 $1, ph;\n"
            "}"
        )
        res = llvm.inline_asm(
            struct_ty,
            [
                arith.bitcast(i16, BFloat16(n0).ir_value(loc=loc, ip=ip), loc=loc, ip=ip),
                arith.bitcast(i16, BFloat16(n1).ir_value(loc=loc, ip=ip), loc=loc, ip=ip),
                Float32(g0_f32).ir_value(loc=loc, ip=ip),
                Float32(g1_f32).ir_value(loc=loc, ip=ip),
            ],
            asm,
            "=f,=f,h,h,f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(Float32.mlir_type, res, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(Float32.mlir_type, res, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _gr_upgate_sig_mul_ftz_acc(acc0, acc1, n0, n1, g0_f32, g1_f32, *, loc=None, ip=None):
        i16 = _mlir_ir.IntegerType.get_signless(16)
        struct_ty = llvm.StructType.get_literal([Float32.mlir_type] * 2)
        asm = (
            "{\n"
            "  .reg .b16 gl, gh, pl, ph;\n"
            "  .reg .b32 g_pk, n_pk, s_pk, p_pk;\n"
            "  .reg .f32 fz, fone, fl, fh, nl, nh, el, eh, xl, xh, dl, dh, rl, rh;\n"
            "  mov.f32 fz, 0f00000000; mov.f32 fone, 0f3F800000;\n"
            "  cvt.rn.bf16x2.f32 g_pk, $7, $6;\n"
            "  mov.b32 n_pk, {$4, $5};\n"
            "  mov.b32 {gl, gh}, g_pk;\n"
            "  cvt.f32.bf16 fl, gl; cvt.f32.bf16 fh, gh;\n"
            "  sub.rn.f32 nl, fz, fl; sub.rn.f32 nh, fz, fh;\n"
            "  mul.rn.f32 el, nl, 0f3FB8AA3B; mul.rn.f32 eh, nh, 0f3FB8AA3B;\n"
            "  ex2.approx.ftz.f32 xl, el; ex2.approx.ftz.f32 xh, eh;\n"
            "  add.rn.f32 dl, xl, fone; add.rn.f32 dh, xh, fone;\n"
            "  mul.rn.f32 dl, dl, 0f3B800000; mul.rn.f32 dh, dh, 0f3B800000;\n"
            "  rcp.approx.ftz.f32 rl, dl; rcp.approx.ftz.f32 rh, dh;\n"
            "  mul.rn.f32 rl, rl, 0f3B800000; mul.rn.f32 rh, rh, 0f3B800000;\n"
            "  cvt.rn.bf16x2.f32 s_pk, rh, rl;\n"
            "  mul.rn.bf16x2 p_pk, n_pk, s_pk;\n"
            "  mov.b32 {pl, ph}, p_pk;\n"
            "  add.rn.f32.bf16 $0, pl, $2; add.rn.f32.bf16 $1, ph, $3;\n"
            "}"
        )
        res = llvm.inline_asm(
            struct_ty,
            [
                Float32(acc0).ir_value(loc=loc, ip=ip),
                Float32(acc1).ir_value(loc=loc, ip=ip),
                arith.bitcast(i16, BFloat16(n0).ir_value(loc=loc, ip=ip), loc=loc, ip=ip),
                arith.bitcast(i16, BFloat16(n1).ir_value(loc=loc, ip=ip), loc=loc, ip=ip),
                Float32(g0_f32).ir_value(loc=loc, ip=ip),
                Float32(g1_f32).ir_value(loc=loc, ip=ip),
            ],
            asm,
            "=f,=f,f,f,h,h,f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(Float32.mlir_type, res, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(Float32.mlir_type, res, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _gr_upgate_sig_mul_ftz_fin(acc0, acc1, n0, n1, g0_f32, g1_f32, *, loc=None, ip=None):
        i16 = _mlir_ir.IntegerType.get_signless(16)
        struct_ty = llvm.StructType.get_literal([i16, i16])
        asm = (
            "{\n"
            "  .reg .b16 gl, gh, pl, ph;\n"
            "  .reg .b32 g_pk, n_pk, s_pk, p_pk, o_pk;\n"
            "  .reg .f32 fz, fone, fq, fl, fh, nl, nh, el, eh, xl, xh, dl, dh, rl, rh, al, ah, ol, oh;\n"
            "  mov.f32 fz, 0f00000000; mov.f32 fone, 0f3F800000; mov.f32 fq, 0f3E800000;\n"
            "  cvt.rn.bf16x2.f32 g_pk, $7, $6;\n"
            "  mov.b32 n_pk, {$4, $5};\n"
            "  mov.b32 {gl, gh}, g_pk;\n"
            "  cvt.f32.bf16 fl, gl; cvt.f32.bf16 fh, gh;\n"
            "  sub.rn.f32 nl, fz, fl; sub.rn.f32 nh, fz, fh;\n"
            "  mul.rn.f32 el, nl, 0f3FB8AA3B; mul.rn.f32 eh, nh, 0f3FB8AA3B;\n"
            "  ex2.approx.ftz.f32 xl, el; ex2.approx.ftz.f32 xh, eh;\n"
            "  add.rn.f32 dl, xl, fone; add.rn.f32 dh, xh, fone;\n"
            "  mul.rn.f32 dl, dl, 0f3B800000; mul.rn.f32 dh, dh, 0f3B800000;\n"
            "  rcp.approx.ftz.f32 rl, dl; rcp.approx.ftz.f32 rh, dh;\n"
            "  mul.rn.f32 rl, rl, 0f3B800000; mul.rn.f32 rh, rh, 0f3B800000;\n"
            "  cvt.rn.bf16x2.f32 s_pk, rh, rl;\n"
            "  mul.rn.bf16x2 p_pk, n_pk, s_pk;\n"
            "  mov.b32 {pl, ph}, p_pk;\n"
            "  add.rn.f32.bf16 al, pl, $2; add.rn.f32.bf16 ah, ph, $3;\n"
            "  mul.rn.f32 ol, al, fq; mul.rn.f32 oh, ah, fq;\n"
            "  cvt.rn.bf16x2.f32 o_pk, oh, ol;\n"
            "  mov.b32 {$0, $1}, o_pk;\n"
            "}"
        )
        res = llvm.inline_asm(
            struct_ty,
            [
                Float32(acc0).ir_value(loc=loc, ip=ip),
                Float32(acc1).ir_value(loc=loc, ip=ip),
                arith.bitcast(i16, BFloat16(n0).ir_value(loc=loc, ip=ip), loc=loc, ip=ip),
                arith.bitcast(i16, BFloat16(n1).ir_value(loc=loc, ip=ip), loc=loc, ip=ip),
                Float32(g0_f32).ir_value(loc=loc, ip=ip),
                Float32(g1_f32).ir_value(loc=loc, ip=ip),
            ],
            asm,
            "=h,=h,f,f,h,h,f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return (
            BFloat16(
                arith.bitcast(
                    BFloat16.mlir_type,
                    llvm.extractvalue(i16, res, [0], loc=loc, ip=ip),
                    loc=loc,
                    ip=ip,
                )
            ),
            BFloat16(
                arith.bitcast(
                    BFloat16.mlir_type,
                    llvm.extractvalue(i16, res, [1], loc=loc, ip=ip),
                    loc=loc,
                    ip=ip,
                )
            ),
        )

    @dsl_user_op
    def _gr_upgate_sig_mul_ftz_init_g(n0, n1, g0_f32, g1_f32, *, loc=None, ip=None):
        i16 = _mlir_ir.IntegerType.get_signless(16)
        struct_ty = llvm.StructType.get_literal([Float32.mlir_type, Float32.mlir_type, i16, i16])
        asm = (
            "{\n"
            "  .reg .b16 gl, gh, pl, ph;\n"
            "  .reg .b32 g_pk, n_pk, s_pk, p_pk;\n"
            "  .reg .f32 fz, fone, fl, fh, nl, nh, el, eh, xl, xh, dl, dh, rl, rh;\n"
            "  mov.f32 fz, 0f00000000; mov.f32 fone, 0f3F800000;\n"
            "  cvt.rn.bf16x2.f32 g_pk, $7, $6;\n"
            "  mov.b32 n_pk, {$4, $5};\n"
            "  mov.b32 {gl, gh}, g_pk;\n"
            "  mov.b16 $2, gl; mov.b16 $3, gh;\n"
            "  cvt.f32.bf16 fl, gl; cvt.f32.bf16 fh, gh;\n"
            "  sub.rn.f32 nl, fz, fl; sub.rn.f32 nh, fz, fh;\n"
            "  mul.rn.f32 el, nl, 0f3FB8AA3B; mul.rn.f32 eh, nh, 0f3FB8AA3B;\n"
            "  ex2.approx.ftz.f32 xl, el; ex2.approx.ftz.f32 xh, eh;\n"
            "  add.rn.f32 dl, xl, fone; add.rn.f32 dh, xh, fone;\n"
            "  mul.rn.f32 dl, dl, 0f3B800000; mul.rn.f32 dh, dh, 0f3B800000;\n"
            "  rcp.approx.ftz.f32 rl, dl; rcp.approx.ftz.f32 rh, dh;\n"
            "  mul.rn.f32 rl, rl, 0f3B800000; mul.rn.f32 rh, rh, 0f3B800000;\n"
            "  cvt.rn.bf16x2.f32 s_pk, rh, rl;\n"
            "  mul.rn.bf16x2 p_pk, n_pk, s_pk;\n"
            "  mov.b32 {pl, ph}, p_pk;\n"
            "  cvt.f32.bf16 $0, pl; cvt.f32.bf16 $1, ph;\n"
            "}"
        )
        res = llvm.inline_asm(
            struct_ty,
            [
                arith.bitcast(i16, BFloat16(n0).ir_value(loc=loc, ip=ip), loc=loc, ip=ip),
                arith.bitcast(i16, BFloat16(n1).ir_value(loc=loc, ip=ip), loc=loc, ip=ip),
                Float32(g0_f32).ir_value(loc=loc, ip=ip),
                Float32(g1_f32).ir_value(loc=loc, ip=ip),
            ],
            asm,
            "=f,=f,=h,=h,h,h,f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(Float32.mlir_type, res, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(Float32.mlir_type, res, [1], loc=loc, ip=ip)),
            BFloat16(arith.bitcast(BFloat16.mlir_type, llvm.extractvalue(i16, res, [2], loc=loc, ip=ip), loc=loc, ip=ip)),
            BFloat16(arith.bitcast(BFloat16.mlir_type, llvm.extractvalue(i16, res, [3], loc=loc, ip=ip), loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _gr_upgate_sig_mul_ftz_acc_g(acc0, acc1, n0, n1, g0_f32, g1_f32, *, loc=None, ip=None):
        i16 = _mlir_ir.IntegerType.get_signless(16)
        struct_ty = llvm.StructType.get_literal([Float32.mlir_type, Float32.mlir_type, i16, i16])
        asm = (
            "{\n"
            "  .reg .b16 gl, gh, pl, ph;\n"
            "  .reg .b32 g_pk, n_pk, s_pk, p_pk;\n"
            "  .reg .f32 fz, fone, fl, fh, nl, nh, el, eh, xl, xh, dl, dh, rl, rh;\n"
            "  mov.f32 fz, 0f00000000; mov.f32 fone, 0f3F800000;\n"
            "  cvt.rn.bf16x2.f32 g_pk, $9, $8;\n"
            "  mov.b32 n_pk, {$6, $7};\n"
            "  mov.b32 {gl, gh}, g_pk;\n"
            "  mov.b16 $2, gl; mov.b16 $3, gh;\n"
            "  cvt.f32.bf16 fl, gl; cvt.f32.bf16 fh, gh;\n"
            "  sub.rn.f32 nl, fz, fl; sub.rn.f32 nh, fz, fh;\n"
            "  mul.rn.f32 el, nl, 0f3FB8AA3B; mul.rn.f32 eh, nh, 0f3FB8AA3B;\n"
            "  ex2.approx.ftz.f32 xl, el; ex2.approx.ftz.f32 xh, eh;\n"
            "  add.rn.f32 dl, xl, fone; add.rn.f32 dh, xh, fone;\n"
            "  mul.rn.f32 dl, dl, 0f3B800000; mul.rn.f32 dh, dh, 0f3B800000;\n"
            "  rcp.approx.ftz.f32 rl, dl; rcp.approx.ftz.f32 rh, dh;\n"
            "  mul.rn.f32 rl, rl, 0f3B800000; mul.rn.f32 rh, rh, 0f3B800000;\n"
            "  cvt.rn.bf16x2.f32 s_pk, rh, rl;\n"
            "  mul.rn.bf16x2 p_pk, n_pk, s_pk;\n"
            "  mov.b32 {pl, ph}, p_pk;\n"
            "  add.rn.f32.bf16 $0, pl, $4; add.rn.f32.bf16 $1, ph, $5;\n"
            "}"
        )
        res = llvm.inline_asm(
            struct_ty,
            [
                Float32(acc0).ir_value(loc=loc, ip=ip),
                Float32(acc1).ir_value(loc=loc, ip=ip),
                arith.bitcast(i16, BFloat16(n0).ir_value(loc=loc, ip=ip), loc=loc, ip=ip),
                arith.bitcast(i16, BFloat16(n1).ir_value(loc=loc, ip=ip), loc=loc, ip=ip),
                Float32(g0_f32).ir_value(loc=loc, ip=ip),
                Float32(g1_f32).ir_value(loc=loc, ip=ip),
            ],
            asm,
            "=f,=f,=h,=h,f,f,h,h,f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(Float32.mlir_type, res, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(Float32.mlir_type, res, [1], loc=loc, ip=ip)),
            BFloat16(arith.bitcast(BFloat16.mlir_type, llvm.extractvalue(i16, res, [2], loc=loc, ip=ip), loc=loc, ip=ip)),
            BFloat16(arith.bitcast(BFloat16.mlir_type, llvm.extractvalue(i16, res, [3], loc=loc, ip=ip), loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _gr_upgate_sig_mul_ftz_fin_g(acc0, acc1, n0, n1, g0_f32, g1_f32, *, loc=None, ip=None):
        i16 = _mlir_ir.IntegerType.get_signless(16)
        struct_ty = llvm.StructType.get_literal([i16, i16, i16, i16])
        asm = (
            "{\n"
            "  .reg .b16 gl, gh, pl, ph;\n"
            "  .reg .b32 g_pk, n_pk, s_pk, p_pk, o_pk;\n"
            "  .reg .f32 fz, fone, fq, fl, fh, nl, nh, el, eh, xl, xh, dl, dh, rl, rh, al, ah, ol, oh;\n"
            "  mov.f32 fz, 0f00000000; mov.f32 fone, 0f3F800000; mov.f32 fq, 0f3E800000;\n"
            "  cvt.rn.bf16x2.f32 g_pk, $9, $8;\n"
            "  mov.b32 n_pk, {$6, $7};\n"
            "  mov.b32 {gl, gh}, g_pk;\n"
            "  mov.b16 $2, gl; mov.b16 $3, gh;\n"
            "  cvt.f32.bf16 fl, gl; cvt.f32.bf16 fh, gh;\n"
            "  sub.rn.f32 nl, fz, fl; sub.rn.f32 nh, fz, fh;\n"
            "  mul.rn.f32 el, nl, 0f3FB8AA3B; mul.rn.f32 eh, nh, 0f3FB8AA3B;\n"
            "  ex2.approx.ftz.f32 xl, el; ex2.approx.ftz.f32 xh, eh;\n"
            "  add.rn.f32 dl, xl, fone; add.rn.f32 dh, xh, fone;\n"
            "  mul.rn.f32 dl, dl, 0f3B800000; mul.rn.f32 dh, dh, 0f3B800000;\n"
            "  rcp.approx.ftz.f32 rl, dl; rcp.approx.ftz.f32 rh, dh;\n"
            "  mul.rn.f32 rl, rl, 0f3B800000; mul.rn.f32 rh, rh, 0f3B800000;\n"
            "  cvt.rn.bf16x2.f32 s_pk, rh, rl;\n"
            "  mul.rn.bf16x2 p_pk, n_pk, s_pk;\n"
            "  mov.b32 {pl, ph}, p_pk;\n"
            "  add.rn.f32.bf16 al, pl, $4; add.rn.f32.bf16 ah, ph, $5;\n"
            "  mul.rn.f32 ol, al, fq; mul.rn.f32 oh, ah, fq;\n"
            "  cvt.rn.bf16x2.f32 o_pk, oh, ol;\n"
            "  mov.b32 {$0, $1}, o_pk;\n"
            "}"
        )
        res = llvm.inline_asm(
            struct_ty,
            [
                Float32(acc0).ir_value(loc=loc, ip=ip),
                Float32(acc1).ir_value(loc=loc, ip=ip),
                arith.bitcast(i16, BFloat16(n0).ir_value(loc=loc, ip=ip), loc=loc, ip=ip),
                arith.bitcast(i16, BFloat16(n1).ir_value(loc=loc, ip=ip), loc=loc, ip=ip),
                Float32(g0_f32).ir_value(loc=loc, ip=ip),
                Float32(g1_f32).ir_value(loc=loc, ip=ip),
            ],
            asm,
            "=h,=h,=h,=h,f,f,h,h,f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return (
            BFloat16(arith.bitcast(BFloat16.mlir_type, llvm.extractvalue(i16, res, [0], loc=loc, ip=ip), loc=loc, ip=ip)),
            BFloat16(arith.bitcast(BFloat16.mlir_type, llvm.extractvalue(i16, res, [1], loc=loc, ip=ip), loc=loc, ip=ip)),
            BFloat16(arith.bitcast(BFloat16.mlir_type, llvm.extractvalue(i16, res, [2], loc=loc, ip=ip), loc=loc, ip=ip)),
            BFloat16(arith.bitcast(BFloat16.mlir_type, llvm.extractvalue(i16, res, [3], loc=loc, ip=ip), loc=loc, ip=ip)),
        )

    class GrUpGateSm100Tma8W:
        """8-Epilogue-Warp (WG0=cols 0..63, WG1=cols 64..127) 2-CTA TMA Fused Up+Gate."""

        def __init__(
            self,
            *,
            n_tiles_per_cta: int = 5,
            store_gate: bool = False,
            hidden_size: int = QWEN38_GR_HIDDEN_SIZE,
            low_rank: int = QWEN38_GR_LOW_RANK,
        ):
            if hidden_size % 128 != 0:
                raise ValueError(f"hidden_size must be divisible by 128, got {hidden_size}")
            if low_rank % 64 != 0:
                raise ValueError(f"low_rank must be divisible by 64, got {low_rank}")
            total_n_tiles = hidden_size // 128
            if total_n_tiles % n_tiles_per_cta != 0:
                raise ValueError(
                    f"n_tiles_per_cta must divide {total_n_tiles}, got {n_tiles_per_cta}"
                )
            self.hidden_size = int(hidden_size)
            self.low_rank = int(low_rank)
            self.total_n_tiles = total_n_tiles
            self.k_tiles = low_rank // 64
            self.n_tiles_per_cta = n_tiles_per_cta
            self.store_gate = store_gate
            self.n_chunks = total_n_tiles // n_tiles_per_cta
            self.mma_tiler = (256, 128, 64)
            self.cluster_shape_mnk = (2, 1, 1)
            self.cta_group = tcgen05.CtaGroup.TWO
            self.mma_warp_id = 8
            self.tma_ab_warp_id = 9
            self.tma_n_warp_id = 10
            self.allocator_warp_id = 8
            self.num_warps = 12
            self.threads_per_cta = 384
            self.a_stage = self.k_tiles
            self.b_stage = 4
            self.acc_stage = 4
            self.n_stage = 4
            self.out_stage = 2
            self.epi_tile = (128, 64)
            self.acc_dtype = cutlass.Float32

        def _setup(self, mA, mB):
            self.a_dtype = mA.element_type
            self.b_dtype = mB.element_type
            self.tiled_mma = sm100_utils.make_trivial_tiled_mma(
                self.a_dtype,
                self.b_dtype,
                LayoutEnum.from_tensor(mA).mma_major_mode(),
                LayoutEnum.from_tensor(mB).mma_major_mode(),
                self.acc_dtype,
                self.cta_group,
                (256, 128),
            )
            self.cta_tile_shape_mnk = (128, 128, 64)
            self.cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout(self.cluster_shape_mnk),
                (self.tiled_mma.thr_id.shape,),
            )
            self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
                self.tiled_mma, self.mma_tiler, self.a_dtype, self.a_stage
            )
            self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
                self.tiled_mma, self.mma_tiler, self.b_dtype, self.b_stage
            )
            self.n_smem_layout_staged = sm100_utils.make_smem_layout_epi(
                BFloat16, LayoutEnum.ROW_MAJOR, self.epi_tile, self.n_stage
            )
            self.o_smem_layout_staged = sm100_utils.make_smem_layout_epi(
                BFloat16, LayoutEnum.ROW_MAJOR, self.epi_tile, self.out_stage
            )
            acc_shape = self.tiled_mma.partition_shape_C((256, 128))
            tCtAcc_fake = self.tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stage))
            self.num_tmem_alloc_cols = cutlass.utils.get_num_tmem_alloc_cols(tCtAcc_fake)

        @cute.jit
        def __call__(self, mA_in, mB_in, mN_3d, mO_2d, mG_3d, stream):
            mA = layout_utils.expand(mA_in, 2, 1)
            mB = mB_in
            mO_3d = layout_utils.expand(mO_2d, 2, 1)
            self._setup(mA, mB)

            a_smem_2d = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
            b_smem_2d = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
            n_smem_2d = cute.select(self.n_smem_layout_staged, mode=[0, 1])
            o_smem_2d = cute.select(self.o_smem_layout_staged, mode=[0, 1])

            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
                mA,
                a_smem_2d,
                self.mma_tiler,
                self.tiled_mma,
                self.cluster_layout_vmnk.shape,
            )
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
                mB,
                b_smem_2d,
                self.mma_tiler,
                self.tiled_mma,
                self.cluster_layout_vmnk.shape,
            )
            tma_atom_n, tma_tensor_n = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
                mN_3d,
                n_smem_2d,
                self.epi_tile,
            )
            tma_atom_o, tma_tensor_o = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                mO_3d,
                o_smem_2d,
                self.epi_tile,
            )
            if const_expr(self.store_gate):
                tma_atom_g, tma_tensor_g = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileS2GOp(),
                    mG_3d,
                    o_smem_2d,
                    self.epi_tile,
                )
            else:
                tma_atom_g, tma_tensor_g = tma_atom_o, tma_tensor_o

            atom_thr_size = cute.size(self.tiled_mma.thr_id.shape)
            self.num_tma_bytes_a = cute.size_in_bytes(self.a_dtype, a_smem_2d) * atom_thr_size
            self.num_tma_bytes_b = cute.size_in_bytes(self.b_dtype, b_smem_2d) * atom_thr_size
            self.num_tma_bytes_n = cute.size_in_bytes(BFloat16, n_smem_2d)

            @cute.struct
            class SharedStorage:
                n_mbar: cute.struct.Align[cute.struct.MemRange[Int64, self.n_stage * 2], 8]
                sA: cute.struct.Align[
                    cute.struct.MemRange[BFloat16, cute.cosize(self.a_smem_layout_staged.outer)],
                    1024,
                ]
                sB: cute.struct.Align[
                    cute.struct.MemRange[BFloat16, cute.cosize(self.b_smem_layout_staged.outer)],
                    1024,
                ]
                sN: cute.struct.Align[
                    cute.struct.MemRange[BFloat16, cute.cosize(self.n_smem_layout_staged.outer)],
                    1024,
                ]
                sO: cute.struct.Align[
                    cute.struct.MemRange[BFloat16, cute.cosize(self.o_smem_layout_staged.outer)],
                    1024,
                ]

            self.shared_storage = SharedStorage
            m_rows = cute.size(mA_in, mode=[0])
            grid_m = cute.ceil_div(m_rows, 256) * 2
            grid_n = self.n_chunks

            self.kernel(
                self.tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                tma_atom_n,
                tma_tensor_n,
                tma_atom_o,
                tma_tensor_o,
                tma_atom_g,
                tma_tensor_g,
                self.cluster_layout_vmnk,
                self.a_smem_layout_staged,
                self.b_smem_layout_staged,
                self.n_smem_layout_staged,
                self.o_smem_layout_staged,
            ).launch(
                grid=(grid_m, grid_n, 1),
                block=(self.threads_per_cta, 1, 1),
                cluster=self.cluster_shape_mnk,
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(
            self,
            tiled_mma,
            tma_atom_a,
            mA_mkl,
            tma_atom_b,
            mB_nkl,
            tma_atom_n,
            mN_tma,
            tma_atom_o,
            mO_tma,
            tma_atom_g,
            mG_tma,
            cluster_layout_vmnk,
            a_smem_layout,
            b_smem_layout,
            n_smem_layout,
            o_smem_layout,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            tidx, _, _ = cute.arch.thread_idx()
            bidx, bidy, _ = cute.arch.block_idx()
            mma_tile_coord_v = bidx % 2
            is_leader_cta = mma_tile_coord_v == 0

            if warp_idx == self.tma_ab_warp_id:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)
            if warp_idx == self.tma_n_warp_id:
                cpasync.prefetch_descriptor(tma_atom_n)
            if warp_idx == 0 or warp_idx == 4:
                cpasync.prefetch_descriptor(tma_atom_o)
                if const_expr(self.store_gate):
                    cpasync.prefetch_descriptor(tma_atom_g)

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)

            tma_prod_grp = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
            tma_cons_grp = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
            a_pipeline = PipelineTmaUmma.create(
                num_stages=self.a_stage,
                producer_group=tma_prod_grp,
                consumer_group=tma_cons_grp,
                tx_count=self.num_tma_bytes_a,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            b_pipeline = PipelineTmaUmma.create(
                num_stages=self.b_stage,
                producer_group=tma_prod_grp,
                consumer_group=tma_cons_grp,
                tx_count=self.num_tma_bytes_b,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            acc_prod_grp = pipeline.CooperativeGroup(pipeline.Agent.Thread)
            acc_cons_grp = pipeline.CooperativeGroup(pipeline.Agent.Thread, 8 * 2)
            acc_pipeline = PipelineUmmaAsync.create(
                num_stages=self.acc_stage,
                producer_group=acc_prod_grp,
                consumer_group=acc_cons_grp,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
                elect_one_release=True,
                syncwarp_before_release=True,
            )

            n_full_ptr = storage.n_mbar.data_ptr()
            n_empty_ptr = n_full_ptr + self.n_stage
            if tidx == 0:
                for st in cutlass.range_constexpr(self.n_stage):
                    cute.arch.mbarrier_init(n_full_ptr + st, 1)
                    cute.arch.mbarrier_init(n_empty_ptr + st, 1)

            tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=9 * 32)
            tmem_free_barrier = pipeline.NamedBarrier(
                barrier_id=2, num_threads=self.threads_per_cta
            )
            wg0_barrier = pipeline.NamedBarrier(barrier_id=3, num_threads=4 * 32)
            wg1_barrier = pipeline.NamedBarrier(barrier_id=4, num_threads=4 * 32)
            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=tmem_alloc_barrier,
                allocator_warp_id=self.allocator_warp_id,
                is_two_cta=True,
            )

            cute.arch.mbarrier_init_fence()
            pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)
            pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)

            tmem.allocate(self.num_tmem_alloc_cols)

            sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
            sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
            sN = storage.sN.get_tensor(n_smem_layout.outer, swizzle=n_smem_layout.inner)
            sO = storage.sO.get_tensor(o_smem_layout.outer, swizzle=o_smem_layout.inner)

            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
            n_start = bidy * self.n_tiles_per_cta
            cute.arch.griddepcontrol_wait()

            # Warp 9: TMA A (loaded once per M-tile) & B producer
            if warp_idx == self.tma_ab_warp_id:
                mA_mk = mA_mkl[None, None, 0]
                gA_mk = cute.local_tile(mA_mk, (256, 64), (bidx // 2, None))
                tCgA = thr_mma.partition_A(gA_mk)
                copy_A = copy_utils.tma_get_block_copy_fn(
                    tma_atom_a,
                    src_tensor=tCgA,
                    dst_tensor=sA,
                    tma_multicast={"cluster_shape": (2, 1), "multicast_dim": "M"},
                )
                a_prod_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.a_stage
                )
                for k_tile in cutlass.range_constexpr(self.k_tiles):
                    a_pipeline.producer_acquire(a_prod_state)
                    copy_A(
                        k_tile,
                        a_prod_state.index,
                        tma_bar_ptr=a_pipeline.producer_get_barrier(a_prod_state),
                    )
                    a_pipeline.producer_commit(a_prod_state)
                    a_prod_state.advance()

                b_prod_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.b_stage
                )
                b_multicast = {"cluster_shape": (2, 1), "multicast_dim": "N"}
                for nt_off in cutlass.range(self.n_tiles_per_cta, unroll=1):
                    nt = n_start + nt_off
                    for s_idx in cutlass.range_constexpr(4):
                        mB_nk = mB_nkl[None, None, s_idx]
                        gB_nk = cute.local_tile(mB_nk, (128, 64), (nt, None))
                        tCgB = thr_mma.partition_B(gB_nk)
                        copy_B = copy_utils.tma_get_block_copy_fn(
                            tma_atom_b,
                            src_tensor=tCgB,
                            dst_tensor=sB,
                            tma_multicast=b_multicast,
                            cache_policy=Int64(0x14F0000000000000),
                        )
                        for k_tile in cutlass.range_constexpr(self.k_tiles):
                            b_pipeline.producer_acquire(b_prod_state)
                            copy_B(
                                k_tile,
                                b_prod_state.index,
                                tma_bar_ptr=b_pipeline.producer_get_barrier(b_prod_state),
                            )
                            b_pipeline.producer_commit(b_prod_state)
                            b_prod_state.advance()

            # Warp 10: TMA Normed producer (128x64 = 16 KB exact SW128 boxes)
            if warp_idx == self.tma_n_warp_id:
                n_phase_base = Int32(1)
                for nt_off in cutlass.range(self.n_tiles_per_cta, unroll=1):
                    nt = n_start + nt_off
                    for s_idx in cutlass.range_constexpr(4):
                        for half in cutlass.range_constexpr(2):
                            step = s_idx * 2 + half
                            st = step % 4
                            lap = step // 4
                            ph = n_phase_base ^ Int32(lap & 1)
                            gN_mn = cute.local_tile(
                                mN_tma[None, None, s_idx], self.epi_tile, (bidx, nt * 2 + half)
                            )
                            tSsN, tSgN = cpasync.tma_partition(
                                tma_atom_n,
                                0,
                                cute.make_layout(1),
                                cute.group_modes(sN, 0, 2),
                                cute.group_modes(gN_mn, 0, 2),
                            )
                            cute.arch.mbarrier_wait(n_empty_ptr + st, ph)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(
                                    n_full_ptr + st, self.num_tma_bytes_n
                                )
                            cute.arch.sync_warp()
                            cute.copy(
                                tma_atom_n,
                                tSgN,
                                tSsN[(None, st)],
                                tma_bar_ptr=n_full_ptr + st,
                                cache_policy=Int64(0x12F0000000000000),
                            )

            if (warp_idx < 8) or (warp_idx == self.mma_warp_id):
                tmem.wait_for_alloc()

            acc_shape = tiled_mma.partition_shape_C((256, 128))
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stage))

            # Warp 8: 2-CTA tcgen05 MMA consumer/producer
            if warp_idx == self.mma_warp_id:
                acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
                tCrA = tiled_mma.make_fragment_A(sA)
                tCrB = tiled_mma.make_fragment_B(sB)
                num_k_blocks = cute.size(tCrA, mode=[2])

                a_cons_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.a_stage
                )
                if is_leader_cta:
                    for k_tile in cutlass.range_constexpr(self.k_tiles):
                        a_pipeline.consumer_wait(a_cons_state)
                        a_cons_state.advance()

                b_cons_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.b_stage
                )
                acc_prod_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.acc_stage
                )

                for nt_off in cutlass.range(self.n_tiles_per_cta, unroll=1):
                    for s_idx in cutlass.range_constexpr(4):
                        if is_leader_cta:
                            acc_pipeline.producer_acquire(acc_prod_state)
                        acc_s = tCtAcc_base[None, None, None, acc_prod_state.index]
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for k_tile in cutlass.range_constexpr(self.k_tiles):
                            if is_leader_cta:
                                b_pipeline.consumer_wait(b_cons_state)
                                for k_blk in cutlass.range_constexpr(num_k_blocks):
                                    cute.gemm(
                                        tiled_mma,
                                        acc_s,
                                        tCrA[(None, None, k_blk, k_tile)],
                                        tCrB[(None, None, k_blk, b_cons_state.index)],
                                        acc_s,
                                    )
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                b_pipeline.consumer_release(b_cons_state)
                            b_cons_state.advance()
                        if is_leader_cta:
                            acc_pipeline.producer_commit(acc_prod_state)
                        acc_prod_state.advance()

            # Warps 0..3 (WG0, half=0) & Warps 4..7 (WG1, half=1)
            if warp_idx < 8:
                acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
                copy_atom_t2r = sm100_utils.get_tmem_load_op(
                    self.cta_tile_shape_mnk,
                    LayoutEnum.ROW_MAJOR,
                    BFloat16,
                    self.acc_dtype,
                    self.epi_tile,
                    True,
                )
                tAcc_epi = cute.flat_divide(
                    tCtAcc_base[((None, None), 0, 0, None)], self.epi_tile
                )
                tiled_copy_t2r = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
                )
                copy_atom_r2s = sm100_utils.get_smem_store_op(
                    LayoutEnum.ROW_MAJOR, BFloat16, self.acc_dtype, tiled_copy_t2r
                )
                tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
                copy_atom_s2r = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16)

                is_wg1 = warp_idx >= 4
                local_tidx = tidx - (Int32(128) if is_wg1 else Int32(0))
                local_warp = warp_idx - (Int32(4) if is_wg1 else Int32(0))
                thr_copy_t2r = tiled_copy_t2r.get_slice(local_tidx)
                thr_copy_r2s = tiled_copy_r2s.get_slice(local_tidx)
                tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
                tRS_sN = thr_copy_r2s.partition_D(sN)
                tRS_sO = thr_copy_r2s.partition_D(sO)

                sub_shape = thr_copy_t2r.partition_D(tAcc_epi[(None, None, 0, 0, 0)]).shape
                tTR_rG = cute.make_rmem_tensor(sub_shape, Float32)
                tTR_rN = cute.make_rmem_tensor(sub_shape, BFloat16)
                t_acc = cute.make_rmem_tensor(sub_shape, Float32)
                tTR_rO = cute.make_rmem_tensor(sub_shape, BFloat16) if const_expr(self.store_gate) else tTR_rN

                acc_cons_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.acc_stage
                )
                wg_id = Int32(1) if is_wg1 else Int32(0)

                for nt_off in cutlass.range(self.n_tiles_per_cta, unroll=1):
                    nt = n_start + nt_off
                    for s_idx in cutlass.range_constexpr(4):
                        acc_pipeline.consumer_wait(acc_cons_state)
                        st = Int32((s_idx % 2) * 2) + wg_id
                        ph = Int32(s_idx // 2)
                        cute.arch.mbarrier_wait(n_full_ptr + st, ph)
                        if is_wg1:
                            cute.copy(
                                tiled_copy_t2r,
                                tTR_tAcc[(None, None, None, 0, 1, acc_cons_state.index)],
                                tTR_rG,
                            )
                        else:
                            cute.copy(
                                tiled_copy_t2r,
                                tTR_tAcc[(None, None, None, 0, 0, acc_cons_state.index)],
                                tTR_rG,
                            )
                        t_r_n = tiled_copy_r2s.retile(tTR_rN)
                        cute.copy(copy_atom_s2r, tRS_sN[(None, None, None, st)], t_r_n)
                        cute.arch.fence_view_async_tmem_load()
                        acc_pipeline.consumer_release(acc_cons_state)
                        acc_cons_state.advance()

                        if const_expr(s_idx == 0):
                            if const_expr(self.store_gate):
                                for k in cutlass.range_constexpr(32):
                                    al, ah, gl, gh = _gr_upgate_sig_mul_ftz_init_g(
                                        tTR_rN[2 * k],
                                        tTR_rN[2 * k + 1],
                                        tTR_rG[2 * k],
                                        tTR_rG[2 * k + 1],
                                    )
                                    t_acc[2 * k] = al
                                    t_acc[2 * k + 1] = ah
                                    tTR_rN[2 * k] = gl
                                    tTR_rN[2 * k + 1] = gh
                            else:
                                for k in cutlass.range_constexpr(32):
                                    al, ah = _gr_upgate_sig_mul_ftz_init(
                                        tTR_rN[2 * k],
                                        tTR_rN[2 * k + 1],
                                        tTR_rG[2 * k],
                                        tTR_rG[2 * k + 1],
                                    )
                                    t_acc[2 * k] = al
                                    t_acc[2 * k + 1] = ah
                            cute.arch.fence_proxy("async.shared", space="cta")
                            if is_wg1:
                                wg1_barrier.arrive_and_wait()
                            else:
                                wg0_barrier.arrive_and_wait()
                            if local_warp == 0 and (tidx & 31) == 0:
                                cute.arch.mbarrier_arrive(n_empty_ptr + st)
                            if const_expr(self.store_gate):
                                if local_warp == 0:
                                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                                if is_wg1:
                                    wg1_barrier.arrive_and_wait()
                                else:
                                    wg0_barrier.arrive_and_wait()
                                t_r_g = tiled_copy_r2s.retile(tTR_rN)
                                cute.copy(tiled_copy_r2s, t_r_g, tRS_sO[(None, None, None, wg_id)])
                                cute.arch.fence_proxy("async.shared", space="cta")
                                if is_wg1:
                                    wg1_barrier.arrive_and_wait()
                                else:
                                    wg0_barrier.arrive_and_wait()
                                if local_warp == 0:
                                    gG_mn = cute.local_tile(
                                        mG_tma[None, None, s_idx], self.epi_tile, (bidx, nt * 2 + wg_id)
                                    )
                                    b_sg_sG, b_sg_gG = cpasync.tma_partition(
                                        tma_atom_g,
                                        0,
                                        cute.make_layout(1),
                                        cute.group_modes(sO, 0, 2),
                                        cute.group_modes(gG_mn, 0, 2),
                                    )
                                    cute.copy(tma_atom_g, b_sg_sG[(None, wg_id)], b_sg_gG)
                                    cute.arch.cp_async_bulk_commit_group()
                        elif const_expr(s_idx < 3):
                            if const_expr(self.store_gate):
                                for k in cutlass.range_constexpr(32):
                                    al, ah, gl, gh = _gr_upgate_sig_mul_ftz_acc_g(
                                        t_acc[2 * k],
                                        t_acc[2 * k + 1],
                                        tTR_rN[2 * k],
                                        tTR_rN[2 * k + 1],
                                        tTR_rG[2 * k],
                                        tTR_rG[2 * k + 1],
                                    )
                                    t_acc[2 * k] = al
                                    t_acc[2 * k + 1] = ah
                                    tTR_rN[2 * k] = gl
                                    tTR_rN[2 * k + 1] = gh
                            else:
                                for k in cutlass.range_constexpr(32):
                                    al, ah = _gr_upgate_sig_mul_ftz_acc(
                                        t_acc[2 * k],
                                        t_acc[2 * k + 1],
                                        tTR_rN[2 * k],
                                        tTR_rN[2 * k + 1],
                                        tTR_rG[2 * k],
                                        tTR_rG[2 * k + 1],
                                    )
                                    t_acc[2 * k] = al
                                    t_acc[2 * k + 1] = ah
                            cute.arch.fence_proxy("async.shared", space="cta")
                            if is_wg1:
                                wg1_barrier.arrive_and_wait()
                            else:
                                wg0_barrier.arrive_and_wait()
                            if local_warp == 0 and (tidx & 31) == 0:
                                cute.arch.mbarrier_arrive(n_empty_ptr + st)
                            if const_expr(self.store_gate):
                                if local_warp == 0:
                                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                                if is_wg1:
                                    wg1_barrier.arrive_and_wait()
                                else:
                                    wg0_barrier.arrive_and_wait()
                                t_r_g = tiled_copy_r2s.retile(tTR_rN)
                                cute.copy(tiled_copy_r2s, t_r_g, tRS_sO[(None, None, None, wg_id)])
                                cute.arch.fence_proxy("async.shared", space="cta")
                                if is_wg1:
                                    wg1_barrier.arrive_and_wait()
                                else:
                                    wg0_barrier.arrive_and_wait()
                                if local_warp == 0:
                                    gG_mn = cute.local_tile(
                                        mG_tma[None, None, s_idx], self.epi_tile, (bidx, nt * 2 + wg_id)
                                    )
                                    b_sg_sG, b_sg_gG = cpasync.tma_partition(
                                        tma_atom_g,
                                        0,
                                        cute.make_layout(1),
                                        cute.group_modes(sO, 0, 2),
                                        cute.group_modes(gG_mn, 0, 2),
                                    )
                                    cute.copy(tma_atom_g, b_sg_sG[(None, wg_id)], b_sg_gG)
                                    cute.arch.cp_async_bulk_commit_group()
                        else:
                            if const_expr(self.store_gate):
                                for k in cutlass.range_constexpr(32):
                                    o0, o1, gl, gh = _gr_upgate_sig_mul_ftz_fin_g(
                                        t_acc[2 * k],
                                        t_acc[2 * k + 1],
                                        tTR_rN[2 * k],
                                        tTR_rN[2 * k + 1],
                                        tTR_rG[2 * k],
                                        tTR_rG[2 * k + 1],
                                    )
                                    tTR_rN[2 * k] = gl
                                    tTR_rN[2 * k + 1] = gh
                                    tTR_rO[2 * k] = o0
                                    tTR_rO[2 * k + 1] = o1
                            else:
                                for k in cutlass.range_constexpr(32):
                                    o0, o1 = _gr_upgate_sig_mul_ftz_fin(
                                        t_acc[2 * k],
                                        t_acc[2 * k + 1],
                                        tTR_rN[2 * k],
                                        tTR_rN[2 * k + 1],
                                        tTR_rG[2 * k],
                                        tTR_rG[2 * k + 1],
                                    )
                                    tTR_rN[2 * k] = o0
                                    tTR_rN[2 * k + 1] = o1
                            cute.arch.fence_proxy("async.shared", space="cta")
                            if is_wg1:
                                wg1_barrier.arrive_and_wait()
                            else:
                                wg0_barrier.arrive_and_wait()
                            if local_warp == 0 and (tidx & 31) == 0:
                                cute.arch.mbarrier_arrive(n_empty_ptr + st)
                            if const_expr(self.store_gate):
                                if local_warp == 0:
                                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                                if is_wg1:
                                    wg1_barrier.arrive_and_wait()
                                else:
                                    wg0_barrier.arrive_and_wait()
                                t_r_g = tiled_copy_r2s.retile(tTR_rN)
                                cute.copy(tiled_copy_r2s, t_r_g, tRS_sO[(None, None, None, wg_id)])
                                cute.arch.fence_proxy("async.shared", space="cta")
                                if is_wg1:
                                    wg1_barrier.arrive_and_wait()
                                else:
                                    wg0_barrier.arrive_and_wait()
                                if local_warp == 0:
                                    gG_mn = cute.local_tile(
                                        mG_tma[None, None, s_idx], self.epi_tile, (bidx, nt * 2 + wg_id)
                                    )
                                    b_sg_sG, b_sg_gG = cpasync.tma_partition(
                                        tma_atom_g,
                                        0,
                                        cute.make_layout(1),
                                        cute.group_modes(sO, 0, 2),
                                        cute.group_modes(gG_mn, 0, 2),
                                    )
                                    cute.copy(tma_atom_g, b_sg_sG[(None, wg_id)], b_sg_gG)
                                    cute.arch.cp_async_bulk_commit_group()
                            if local_warp == 0:
                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                            if is_wg1:
                                wg1_barrier.arrive_and_wait()
                            else:
                                wg0_barrier.arrive_and_wait()
                            t_r_o = tiled_copy_r2s.retile(tTR_rO)
                            cute.copy(tiled_copy_r2s, t_r_o, tRS_sO[(None, None, None, wg_id)])
                            cute.arch.fence_proxy("async.shared", space="cta")
                            if is_wg1:
                                wg1_barrier.arrive_and_wait()
                            else:
                                wg0_barrier.arrive_and_wait()
                            if local_warp == 0:
                                gO_mn = cute.local_tile(
                                    mO_tma[None, None, 0], self.epi_tile, (bidx, nt * 2 + wg_id)
                                )
                                b_sg_sO, b_sg_gO = cpasync.tma_partition(
                                    tma_atom_o,
                                    0,
                                    cute.make_layout(1),
                                    cute.group_modes(sO, 0, 2),
                                    cute.group_modes(gO_mn, 0, 2),
                                )
                                cute.copy(tma_atom_o, b_sg_sO[(None, wg_id)], b_sg_gO)
                                cute.arch.cp_async_bulk_commit_group()

                if local_warp == 0:
                    cute.arch.cp_async_bulk_wait_group(0, read=True)

            tmem.relinquish_alloc_permit()
            tmem_free_barrier.arrive_and_wait()
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
            tmem.free(tmem.retrieve_ptr(self.acc_dtype))
            cute.arch.griddepcontrol_launch_dependents()

    return GrUpGateSm100Tma8W


def _get_up_gate_runner(
    n_tiles_per_cta: int,
    *,
    store_gate: bool = False,
    hidden_size: int = QWEN38_GR_HIDDEN_SIZE,
    low_rank: int = QWEN38_GR_LOW_RANK,
) -> Any:
    key = (n_tiles_per_cta, store_gate, int(hidden_size), int(low_rank))
    runner = _RUNNERS.get(key)
    if runner is not None:
        return runner
    with _COMPILE_LOCK:
        runner = _RUNNERS.get(key)
        if runner is not None:
            return runner

        def _build() -> Any:
            global _KERNEL_CLS
            import cutlass
            import cutlass.cute as cute

            if _KERNEL_CLS is None:
                _KERNEL_CLS = _build_gr_up_gate_sm100_class()
            bf16 = cutlass.BFloat16
            hyper_size = 4 * hidden_size
            m_sym = cute.sym_int()
            mA = cute.runtime.make_fake_compact_tensor(
                bf16, (m_sym, low_rank), stride_order=(1, 0), assumed_align=16
            )
            mB = cute.runtime.make_fake_tensor(
                bf16,
                (hidden_size, low_rank, 4),
                stride=(low_rank, 1, hidden_size * low_rank),
                assumed_align=16,
            )
            mN_3d = cute.runtime.make_fake_tensor(
                bf16,
                (m_sym, hidden_size, 4),
                stride=(hyper_size, 1, hidden_size),
                assumed_align=16,
            )
            mO = cute.runtime.make_fake_compact_tensor(
                bf16, (m_sym, hidden_size), stride_order=(1, 0), assumed_align=16
            )
            mG_3d = cute.runtime.make_fake_tensor(
                bf16,
                (m_sym, hidden_size, 4),
                stride=(hyper_size, 1, hidden_size),
                assumed_align=16,
            )
            return cute.compile(
                _KERNEL_CLS(
                    n_tiles_per_cta=n_tiles_per_cta,
                    store_gate=store_gate,
                    hidden_size=hidden_size,
                    low_rank=low_rank,
                ),
                mA,
                mB,
                mN_3d,
                mO,
                mG_3d,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )

        runner = load_or_compile_cute_aot(
            key_parts=(
                "qwen38_gr_up_gate_tma8w_sm100_v3",
                n_tiles_per_cta,
                int(store_gate),
                int(hidden_size),
                int(low_rank),
            ),
            source_files=(Path(__file__),),
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _RUNNERS[key] = runner
        return runner


def _infer_up_gate_dims(
    lora: torch.Tensor,
    w_up: torch.Tensor,
    normalized: torch.Tensor,
    fn_name: str,
) -> tuple[int, int, int, int]:
    if lora.ndim != 2 or w_up.ndim != 2 or normalized.ndim != 2:
        raise ValueError(f"{fn_name} requires 2D CUDA BF16 tensors")
    m = int(lora.shape[0])
    low_rank = int(lora.shape[1])
    hyper_size = int(normalized.shape[1])
    hidden_size = hyper_size // 4
    if (
        (hidden_size, low_rank) not in _SUPPORTED_UP_GATE_DIMS
        or hyper_size != 4 * hidden_size
        or tuple(w_up.shape) != (hyper_size, low_rank)
        or tuple(normalized.shape) != (m, hyper_size)
        or lora.dtype is not torch.bfloat16
        or w_up.dtype is not torch.bfloat16
        or normalized.dtype is not torch.bfloat16
        or not lora.is_cuda
        or w_up.device != lora.device
        or normalized.device != lora.device
    ):
        raise ValueError(
            f"{fn_name} requires CUDA BF16 [M,256],[8192,256],[M,8192] or [M,320],[10240,320],[M,10240]"
        )
    return m, hidden_size, hyper_size, low_rank


def _run_gr_up_gate(
    lora: torch.Tensor,
    w_up: torch.Tensor,
    normalized: torch.Tensor,
    *,
    store_gate: bool,
    fn_name: str,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    m, hidden_size, hyper_size, low_rank = _infer_up_gate_dims(lora, w_up, normalized, fn_name)
    dev = lora.device
    out = torch.empty((m, hidden_size), device=dev, dtype=torch.bfloat16)
    gate_logits = (
        torch.empty((m, hyper_size), device=dev, dtype=torch.bfloat16) if store_gate else None
    )
    if m == 0:
        return out, gate_logits
    torch.cuda.set_device(dev)
    lora_c = lora if lora.is_contiguous() else lora.contiguous()
    w_up_c = w_up if w_up.is_contiguous() else w_up.contiguous()
    norm_c = normalized if normalized.is_contiguous() else normalized.contiguous()
    if (
        is_sm100(dev)
        and (lora_c.data_ptr() & 15) == 0
        and (w_up_c.data_ptr() & 15) == 0
        and (norm_c.data_ptr() & 15) == 0
    ):
        nt = _select_nt_tiles(m, hidden_size)
        runner = _get_up_gate_runner(
            nt, store_gate=store_gate, hidden_size=hidden_size, low_rank=low_rank
        )
        w_up_3d = w_up_c.view(4, hidden_size, low_rank).permute(1, 2, 0)
        norm_3d = norm_c.view(m, 4, hidden_size).permute(0, 2, 1)
        gate_3d = (
            gate_logits.view(m, 4, hidden_size).permute(0, 2, 1)
            if gate_logits is not None
            else norm_3d
        )
        runner(lora_c, w_up_3d, norm_3d, out, gate_3d)
        return out, gate_logits
    gate_logits_fb = qwen38_gr_linear_forward(lora_c, w_up_c)
    return gr_gate_pdl(norm_c, gate_logits_fb), (gate_logits_fb if store_gate else None)


def gr_up_gate_forward(
    lora: torch.Tensor,
    w_up: torch.Tensor,
    normalized: torch.Tensor,
) -> torch.Tensor:
    """0-ULP fused ``gr_gate_pdl(normalized, qwen38_gr_linear_forward(lora, w_up))`` on SM100.

    Avoids materializing the ``[M, 4*H]`` BF16 ``gate_logits`` intermediate tensor.
    """
    out, _ = _run_gr_up_gate(
        lora, w_up, normalized, store_gate=False, fn_name="gr_up_gate_forward"
    )
    return out


def gr_up_gate_forward_with_logits(
    lora: torch.Tensor,
    w_up: torch.Tensor,
    normalized: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """0-ULP fused ``up + gate_mix`` also emitting ``gate_logits [M, 4*H]`` for training backward.

    Eliminates the HBM read of ``gate_logits`` inside ``gr_gate_pdl`` while writing
    exact bit-identical ``gate_logits`` and ``mixed_out`` via TMA stores.
    """
    out, gate_logits = _run_gr_up_gate(
        lora, w_up, normalized, store_gate=True, fn_name="gr_up_gate_forward_with_logits"
    )
    assert gate_logits is not None
    return out, gate_logits


__all__ = [
    "gr_up_gate_forward",
    "gr_up_gate_forward_with_logits",
]
