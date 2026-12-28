# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared Triton inline-PTX math primitives (single source of truth).

Centralizes bit-exact ``tl.inline_asm_elementwise`` helpers used across Triton
kernels (attention, prologue, AttnRes, vision, FP8 MoE backward) so every model
family shares the exact same PTX instruction encodings without duplication.
"""

from __future__ import annotations

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def tl_ex2_ftz(x):
        """Approximate base-2 exponential with flush-to-zero (``ex2.approx.ftz.f32``)."""
        return tl.inline_asm_elementwise(
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            [x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def tl_ex2_noftz(x):
        """Approximate base-2 exponential without flush-to-zero (``ex2.approx.f32``)."""
        return tl.inline_asm_elementwise(
            "ex2.approx.f32 $0, $1;",
            "=f,f",
            [x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def tl_lg2_ftz(x):
        """Approximate base-2 logarithm with flush-to-zero (``lg2.approx.ftz.f32``)."""
        return tl.inline_asm_elementwise(
            "lg2.approx.ftz.f32 $0, $1;",
            "=f,f",
            [x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def tl_rcp_approx(x):
        """Approximate FP32 reciprocal (``rcp.approx.f32``)."""
        return tl.inline_asm_elementwise(
            "rcp.approx.f32 $0, $1;",
            "=f,f",
            [x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def tl_rcp_approx_ftz(x):
        """Approximate FP32 reciprocal with flush-to-zero (``rcp.approx.ftz.f32``)."""
        return tl.inline_asm_elementwise(
            "rcp.approx.ftz.f32 $0, $1;",
            "=f,f",
            [x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def tl_mul_rn(a, b):
        """Exact IEEE-754 RN FP32 multiply (``mul.rn.f32``) preventing FMA fusion."""
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [a, b],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def tl_fma_rn(a, b, c):
        """Exact IEEE-754 RN FP32 fused multiply-add (``fma.rn.f32``)."""
        return tl.inline_asm_elementwise(
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            [a, b, c],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def tl_rsqrt_approx(x):
        """Non-FTZ approximate FP32 inverse square root (``rsqrt.approx.f32``)."""
        return tl.inline_asm_elementwise(
            "rsqrt.approx.f32 $0, $1;",
            "=f,f",
            [x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def tl_tanh_approx(x):
        """Approximate FP32 hyperbolic tangent (``tanh.approx.f32``)."""
        return tl.inline_asm_elementwise(
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            [x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def tl_nv_logf(x):
        """Exact PTX ``logf`` bitwise-identical to ``cute_ptx_math.nv_logf`` (zero libdevice)."""
        return tl.inline_asm_elementwise(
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
            [x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def tl_cvt_bf16_round(x):
        """Force IEEE-754 RN BF16 rounding (``cvt.rn.bf16.f32``) returning FP32."""
        rounded = tl.inline_asm_elementwise(
            "cvt.rn.bf16.f32 $0, $1;",
            "=h,f",
            [x],
            dtype=tl.bfloat16,
            is_pure=True,
            pack=1,
        )
        return rounded.to(tl.float32)


__all__ = [
    "tl_cvt_bf16_round",
    "tl_ex2_ftz",
    "tl_ex2_noftz",
    "tl_fma_rn",
    "tl_lg2_ftz",
    "tl_mul_rn",
    "tl_nv_logf",
    "tl_rcp_approx",
    "tl_rcp_approx_ftz",
    "tl_rsqrt_approx",
    "tl_tanh_approx",
]
