# Copyright (c) 2022, the respective contributors, as shown by the flash-attention AUTHORS file
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: BSD-3-Clause
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-09-26.
#
# Original file was released under the BSD 3-Clause License, with the full
# license text available at src/invariant_kernel/kernels/qwen35/fa4/LICENSE.flash-attention.
#
# This modified file is released under the same license.

"""Elementwise BF16 output gate of the virtual route.

out = BF16(x * BF16(sigmoid(gate))) with ordered_merge's exact expressions,
applied to the virtual producer's ungated BF16 output. The gate is not a
reduction: running it GPU-wide is about four times cheaper than evaluating
the per-element sigmoid inside the attention CTA, where it serializes on the
four correction warps. In-place (out is x) is supported.
"""

import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir as _mlir_ir
from cutlass._mlir.dialects import arith, llvm
from cutlass.cutlass_dsl import dsl_user_op

_VECTOR = 8
_UNROLL = 2
_THREADS = 256


@dsl_user_op
def _gate_mul_bf16_ptx(
    x: cutlass.BFloat16, g: cutlass.BFloat16, *, loc=None, ip=None
) -> cutlass.BFloat16:
    """Bitwise-exact BF16(x * BF16(1 / (1 + exp(-g)))) matching decode.cu."""
    i16 = _mlir_ir.IntegerType.get_signless(16)
    x_i16 = arith.bitcast(i16, cutlass.BFloat16(x).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    g_i16 = arith.bitcast(i16, cutlass.BFloat16(g).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    res_i16 = llvm.inline_asm(
        i16,
        [x_i16, g_i16],
        """{
            .reg .f32 f, r16, r17, r20, r21, r22, r23, r24, r26, r27, r28;
            .reg .b32 r25;
            .reg .b16 sig;
            cvt.f32.bf16 f, $2;
            fma.rn.f32 r16, f, 0fBBBB989D, 0f3F000000;
            cvt.sat.f32.f32 r17, r16;
            fma.rm.f32 r20, r17, 0f437C0000, 0f4B400001;
            add.rn.f32 r21, r20, 0fCB40007F;
            neg.f32 r22, r21;
            fma.rn.f32 r23, f, 0fBFB8AA3B, r22;
            fma.rn.f32 r24, f, 0fB2A57060, r23;
            mov.b32 r25, r20;
            shl.b32 r25, r25, 23;
            ex2.approx.ftz.f32 r26, r24;
            fma.rn.f32 r27, r26, r25, 0f3F800000;
            rcp.rn.f32 r28, r27;
            cvt.rn.bf16.f32 sig, r28;
            mul.rn.bf16 $0, $1, sig;
        }""",
        "=h,h,h",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return cutlass.BFloat16(
        arith.bitcast(cutlass.BFloat16.mlir_type, res_i16, loc=loc, ip=ip)
    )


@cute.kernel
def output_gate_kernel(x: cute.Tensor, gate: cute.Tensor, out: cute.Tensor):
    block, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    v0 = (block * _THREADS + thread) * _UNROLL
    v1 = v0 + 1
    n = x.shape[0]
    if v1 * _VECTOR < n:
        x0 = cute.make_rmem_tensor((_VECTOR,), cutlass.BFloat16)
        g0 = cute.make_rmem_tensor((_VECTOR,), cutlass.BFloat16)
        x1 = cute.make_rmem_tensor((_VECTOR,), cutlass.BFloat16)
        g1 = cute.make_rmem_tensor((_VECTOR,), cutlass.BFloat16)
        cute.autovec_copy(cute.local_tile(x, (_VECTOR,), (v0,)), x0)
        cute.autovec_copy(cute.local_tile(gate, (_VECTOR,), (v0,)), g0)
        cute.autovec_copy(cute.local_tile(x, (_VECTOR,), (v1,)), x1)
        cute.autovec_copy(cute.local_tile(gate, (_VECTOR,), (v1,)), g1)
        for j in cutlass.range_constexpr(_VECTOR):
            x0[j] = _gate_mul_bf16_ptx(x0[j], g0[j])
        for j in cutlass.range_constexpr(_VECTOR):
            x1[j] = _gate_mul_bf16_ptx(x1[j], g1[j])
        cute.autovec_copy(x0, cute.local_tile(out, (_VECTOR,), (v0,)))
        cute.autovec_copy(x1, cute.local_tile(out, (_VECTOR,), (v1,)))
    elif v0 * _VECTOR < n:
        x0 = cute.make_rmem_tensor((_VECTOR,), cutlass.BFloat16)
        g0 = cute.make_rmem_tensor((_VECTOR,), cutlass.BFloat16)
        cute.autovec_copy(cute.local_tile(x, (_VECTOR,), (v0,)), x0)
        cute.autovec_copy(cute.local_tile(gate, (_VECTOR,), (v0,)), g0)
        for j in cutlass.range_constexpr(_VECTOR):
            x0[j] = _gate_mul_bf16_ptx(x0[j], g0[j])
        cute.autovec_copy(x0, cute.local_tile(out, (_VECTOR,), (v0,)))


@cute.jit
def output_gate(x: cute.Tensor, gate: cute.Tensor, out: cute.Tensor, stream):
    output_gate_kernel(x, gate, out).launch(
        grid=(cute.ceil_div(x.shape[0], _VECTOR * _UNROLL * _THREADS), 1, 1),
        block=(_THREADS, 1, 1), stream=stream,
    )
