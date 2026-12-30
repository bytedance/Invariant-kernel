# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 (B200) CuTe DSL 0-ULP Qwen3.8 QSA fused Q/K RMSNorm + partial RoPE-64 + gate split.

Replaces the 32-bit/16-bit per-(row, head) Triton kernel with 128-bit coalesced
``ld.global.v4.u32`` / ``st.global.v4.u32`` warp kernels that keep zero-centered
RMSNorm weights register-resident, load per-row ``cos``/``sin`` once, fuse
partial RoPE-64 in-register via ``shfl.sync.bfly.b32(..., 4)``, and reproduce the
exact bit-order reduction tree and FMA rounding of the pinned Triton kernel
(0-ULP bit-for-bit across ``M = 1..327,680+``).
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import torch

from ...common.cute_aot_cache import load_or_compile_cute_aot

_SMALL_M_CUTOFF = 384
_COMPILE_LOCK = threading.Lock()
_COMPILED_RUNNERS: dict[tuple[str, int, int, int, bool], Any] = {}
_KERNEL_CLASSES: dict[bool, tuple[type, type]] = {}
_SM103_INV_RMS_MODE_CACHE: dict[tuple[int, str], str] = {}
_SM103_PTX_PROBE_KERNEL: Any = None


def _build_qk_gate_sm100_classes(*, sm103_f32x2: bool = False) -> tuple[type, type]:
    import cutlass
    import cutlass.cute as cute
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op

    from ...common.cute_ptx_math import shfl_bfly_u32 as _shfl_bfly_u32
    from ...common.cute_ptx_mem import (
        ld_global_v4_u32 as _ld_v4_u32,
        st_global_v4_u32 as _st_v4_u32,
    )

    @dsl_user_op
    def _load_weight_plus1_f32x8(w_addr, *, loc=None, ip=None):
        """Load 8 BF16 weights -> 8 FP32 values ``(weight + 1.0)``."""
        struct_ty = llvm.StructType.get_literal([cutlass.Float32.mlir_type] * 8)
        asm = """{
            .reg .b32 u0, u1, u2, u3;
            .reg .b16 b0, b1, b2, b3, b4, b5, b6, b7;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;
            ld.global.ca.v4.u32 {u0, u1, u2, u3}, [$8];
            mov.b32 {b0, b1}, u0; mov.b32 {b2, b3}, u1;
            mov.b32 {b4, b5}, u2; mov.b32 {b6, b7}, u3;
            cvt.f32.bf16 f0, b0; cvt.f32.bf16 f1, b1;
            cvt.f32.bf16 f2, b2; cvt.f32.bf16 f3, b3;
            cvt.f32.bf16 f4, b4; cvt.f32.bf16 f5, b5;
            cvt.f32.bf16 f6, b6; cvt.f32.bf16 f7, b7;
            add.rn.f32 $0, f0, 0f3F800000; add.rn.f32 $1, f1, 0f3F800000;
            add.rn.f32 $2, f2, 0f3F800000; add.rn.f32 $3, f3, 0f3F800000;
            add.rn.f32 $4, f4, 0f3F800000; add.rn.f32 $5, f5, 0f3F800000;
            add.rn.f32 $6, f6, 0f3F800000; add.rn.f32 $7, f7, 0f3F800000;
        }"""
        res = llvm.inline_asm(
            struct_ty,
            [cutlass.Int64(w_addr).ir_value(loc=loc, ip=ip)],
            asm,
            "=f,=f,=f,=f,=f,=f,=f,=f,l",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return tuple(
            cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [i], loc=loc, ip=ip))
            for i in range(8)
        )

    @dsl_user_op
    def _exact_inv_rms_256_warp(u0, u1, u2, u3, eps, *, loc=None, ip=None):
        """Bit-exact match to vLLM 0.35 / Triton 3.8 ``_qsa_prepare_kernel`` (1D(256), ``num_warps=1``) ``inv_rms``.

        Reproduces Triton 3.8's SM100 Blackwell ``f32x2`` pairwise lane reduction over each
        lane's 8 consecutive BF16 elements:
        ``((f0^2 + f2^2) + (f4^2 + f6^2)) + ((f1^2 + f3^2) + (f5^2 + f7^2))``
        (note ``BF16^2`` has <=16 significand bits so ``fma.rn.f32(f_i, f_i, f_j^2)`` and
        ``add.rn.f32(f_i^2, f_j^2)`` are bit-identical for all normal FP32 squares, matching
        both vLLM ``_qsa_prepare_kernel`` and ``_qwen38_qsa_contiguous_qk_gate_kernel``),
        followed by the 5-step warp butterfly reduction ``(16 -> 8 -> 4 -> 2 -> 1)`` and
        ``fma.rn.f32(acc, 1/256, eps)``, zero SMEM, zero ``bar.sync``, explicit
        ``shfl.sync.bfly.b32`` mask ``0xffffffff`` for CUTLASS 4.6.2+.
        """
        asm = """{
            .reg .b16 b0, b1, b2, b3, b4, b5, b6, b7;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;
            .reg .f32 s2, s3, s6, s7, e0, o0, e1, o1, s_even, s_odd;
            .reg .f32 acc, t, veps;
            mov.b32 {b0, b1}, $1; mov.b32 {b2, b3}, $2;
            mov.b32 {b4, b5}, $3; mov.b32 {b6, b7}, $4;
            cvt.f32.bf16 f0, b0; cvt.f32.bf16 f1, b1;
            cvt.f32.bf16 f2, b2; cvt.f32.bf16 f3, b3;
            cvt.f32.bf16 f4, b4; cvt.f32.bf16 f5, b5;
            cvt.f32.bf16 f6, b6; cvt.f32.bf16 f7, b7;
            mul.rn.f32 s2, f2, f2;
            mul.rn.f32 s3, f3, f3;
            mul.rn.f32 s6, f6, f6;
            mul.rn.f32 s7, f7, f7;
            fma.rn.f32 e0, f0, f0, s2;
            fma.rn.f32 o0, f1, f1, s3;
            fma.rn.f32 e1, f4, f4, s6;
            fma.rn.f32 o1, f5, f5, s7;
            add.rn.f32 s_even, e0, e1;
            add.rn.f32 s_odd, o0, o1;
            add.rn.f32 acc, s_even, s_odd;
            shfl.sync.bfly.b32 t, acc, 16, 31, 0xffffffff; add.rn.f32 acc, acc, t;
            shfl.sync.bfly.b32 t, acc,  8, 31, 0xffffffff; add.rn.f32 acc, acc, t;
            shfl.sync.bfly.b32 t, acc,  4, 31, 0xffffffff; add.rn.f32 acc, acc, t;
            shfl.sync.bfly.b32 t, acc,  2, 31, 0xffffffff; add.rn.f32 acc, acc, t;
            shfl.sync.bfly.b32 t, acc,  1, 31, 0xffffffff; add.rn.f32 acc, acc, t;
            fma.rn.f32 veps, acc, 0f3B800000, $5;
            rsqrt.approx.ftz.f32 $0, veps;
        }"""
        return cutlass.Float32(
            llvm.inline_asm(
                cutlass.Float32.mlir_type,
                [
                    cutlass.Uint32(u0).ir_value(loc=loc, ip=ip),
                    cutlass.Uint32(u1).ir_value(loc=loc, ip=ip),
                    cutlass.Uint32(u2).ir_value(loc=loc, ip=ip),
                    cutlass.Uint32(u3).ir_value(loc=loc, ip=ip),
                    cutlass.Float32(eps).ir_value(loc=loc, ip=ip),
                ],
                asm,
                "=f,r,r,r,r,f",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _exact_inv_rms_256_warp_sm103(u0, u1, u2, u3, eps, *, loc=None, ip=None):
        """Bit-exact match to Triton SM103/CUDA-13 packed f32x2 reduction tree for ``inv_rms``."""
        asm = """{
            .reg .b16 b0, b1, b2, b3, b4, b5, b6, b7;
            .reg .b32 r0, r1, r2, r3, r4, r5, r6, r7, s0, s1;
            .reg .b64 p0, p1, p2, p3, q1, q3, m01, m23, sum2;
            .reg .f32 acc, t, mean, veps;
            mov.b32 {b0, b1}, $1; mov.b32 {b2, b3}, $2;
            mov.b32 {b4, b5}, $3; mov.b32 {b6, b7}, $4;
            cvt.f32.bf16 r0, b0; cvt.f32.bf16 r1, b1;
            cvt.f32.bf16 r2, b2; cvt.f32.bf16 r3, b3;
            cvt.f32.bf16 r4, b4; cvt.f32.bf16 r5, b5;
            cvt.f32.bf16 r6, b6; cvt.f32.bf16 r7, b7;
            mov.b64 p0, {r0, r1}; mov.b64 p1, {r2, r3};
            mov.b64 p2, {r4, r5}; mov.b64 p3, {r6, r7};
            mul.f32x2 q1, p1, p1;
            mul.f32x2 q3, p3, p3;
            fma.rn.f32x2 m01, p0, p0, q1;
            fma.rn.f32x2 m23, p2, p2, q3;
            add.f32x2 sum2, m01, m23;
            mov.b64 {s0, s1}, sum2;
            add.rn.f32 acc, s0, s1;
            shfl.sync.bfly.b32 t, acc, 16, 31, 0xffffffff; add.rn.f32 acc, acc, t;
            shfl.sync.bfly.b32 t, acc,  8, 31, 0xffffffff; add.rn.f32 acc, acc, t;
            shfl.sync.bfly.b32 t, acc,  4, 31, 0xffffffff; add.rn.f32 acc, acc, t;
            shfl.sync.bfly.b32 t, acc,  2, 31, 0xffffffff; add.rn.f32 acc, acc, t;
            shfl.sync.bfly.b32 t, acc,  1, 31, 0xffffffff; add.rn.f32 acc, acc, t;
            div.full.f32 mean, acc, 0f43800000;
            add.rn.f32 veps, mean, $5;
            rsqrt.approx.ftz.f32 $0, veps;
        }"""
        return cutlass.Float32(
            llvm.inline_asm(
                cutlass.Float32.mlir_type,
                [
                    cutlass.Uint32(u0).ir_value(loc=loc, ip=ip),
                    cutlass.Uint32(u1).ir_value(loc=loc, ip=ip),
                    cutlass.Uint32(u2).ir_value(loc=loc, ip=ip),
                    cutlass.Uint32(u3).ir_value(loc=loc, ip=ip),
                    cutlass.Float32(eps).ir_value(loc=loc, ip=ip),
                ],
                asm,
                "=f,r,r,r,r,f",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    _inv_rms_fn = _exact_inv_rms_256_warp_sm103 if sm103_f32x2 else _exact_inv_rms_256_warp

    @dsl_user_op
    def _norm_bf16x2(u_in, inv_rms, w0, w1, *, loc=None, ip=None):
        asm = """{
            .reg .b16 b0, b1;
            .reg .f32 f0, f1, t0, t1, y0, y1;
            mov.b32 {b0, b1}, $1;
            cvt.f32.bf16 f0, b0; cvt.f32.bf16 f1, b1;
            mul.rn.f32 t0, $2, f0; mul.rn.f32 t1, $2, f1;
            mul.rn.f32 y0, t0, $3; mul.rn.f32 y1, t1, $4;
            cvt.rn.bf16x2.f32 $0, y1, y0;
        }"""
        return cutlass.Uint32(
            llvm.inline_asm(
                cutlass.Uint32.mlir_type,
                [
                    cutlass.Uint32(u_in).ir_value(loc=loc, ip=ip),
                    cutlass.Float32(inv_rms).ir_value(loc=loc, ip=ip),
                    cutlass.Float32(w0).ir_value(loc=loc, ip=ip),
                    cutlass.Float32(w1).ir_value(loc=loc, ip=ip),
                ],
                asm,
                "=r,r,f,f,f",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _rope_lo_bf16x2(x0_u, x1_u, cos_u, sin_u, *, loc=None, ip=None):
        """Exact match to Triton ``x0 * cos - x1 * sin`` -> ``fma.rn.f32(cos, x0, -(sin * x1))``."""
        asm = """{
            .reg .b16 a0, a1, b0, b1, c0, c1, s0, s1;
            .reg .f32 fa0, fa1, fb0, fb1, fc0, fc1, fs0, fs1, t0, t1, n0, n1, r0, r1;
            mov.b32 {a0, a1}, $1; mov.b32 {b0, b1}, $2;
            mov.b32 {c0, c1}, $3; mov.b32 {s0, s1}, $4;
            cvt.f32.bf16 fa0, a0; cvt.f32.bf16 fa1, a1;
            cvt.f32.bf16 fb0, b0; cvt.f32.bf16 fb1, b1;
            cvt.f32.bf16 fc0, c0; cvt.f32.bf16 fc1, c1;
            cvt.f32.bf16 fs0, s0; cvt.f32.bf16 fs1, s1;
            mul.rn.f32 t0, fs0, fb0; mul.rn.f32 t1, fs1, fb1;
            neg.f32 n0, t0; neg.f32 n1, t1;
            fma.rn.f32 r0, fc0, fa0, n0; fma.rn.f32 r1, fc1, fa1, n1;
            cvt.rn.bf16x2.f32 $0, r1, r0;
        }"""
        return cutlass.Uint32(
            llvm.inline_asm(
                cutlass.Uint32.mlir_type,
                [cutlass.Uint32(v).ir_value(loc=loc, ip=ip) for v in (x0_u, x1_u, cos_u, sin_u)],
                asm,
                "=r,r,r,r,r",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _rope_hi_bf16x2(x1_u, x0_u, cos_u, sin_u, *, loc=None, ip=None):
        """Exact match to Triton ``x1 * cos + x0 * sin`` -> ``fma.rn.f32(sin, x0, x1 * cos)``."""
        asm = """{
            .reg .b16 a0, a1, b0, b1, c0, c1, s0, s1;
            .reg .f32 fa0, fa1, fb0, fb1, fc0, fc1, fs0, fs1, t0, t1, r0, r1;
            mov.b32 {a0, a1}, $1; mov.b32 {b0, b1}, $2;
            mov.b32 {c0, c1}, $3; mov.b32 {s0, s1}, $4;
            cvt.f32.bf16 fa0, a0; cvt.f32.bf16 fa1, a1;
            cvt.f32.bf16 fb0, b0; cvt.f32.bf16 fb1, b1;
            cvt.f32.bf16 fc0, c0; cvt.f32.bf16 fc1, c1;
            cvt.f32.bf16 fs0, s0; cvt.f32.bf16 fs1, s1;
            mul.rn.f32 t0, fa0, fc0; mul.rn.f32 t1, fa1, fc1;
            fma.rn.f32 r0, fs0, fb0, t0; fma.rn.f32 r1, fs1, fb1, t1;
            cvt.rn.bf16x2.f32 $0, r1, r0;
        }"""
        return cutlass.Uint32(
            llvm.inline_asm(
                cutlass.Uint32.mlir_type,
                [cutlass.Uint32(v).ir_value(loc=loc, ip=ip) for v in (x1_u, x0_u, cos_u, sin_u)],
                asm,
                "=r,r,r,r,r",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    @cute.jit
    def _process_head(u0, u1, u2, u3, w, cos_u, sin_u, eps, lane):
        inv_rms = _inv_rms_fn(u0, u1, u2, u3, eps)
        n0 = _norm_bf16x2(u0, inv_rms, w[0], w[1])
        n1 = _norm_bf16x2(u1, inv_rms, w[2], w[3])
        n2 = _norm_bf16x2(u2, inv_rms, w[4], w[5])
        n3 = _norm_bf16x2(u3, inv_rms, w[6], w[7])
        p0 = _shfl_bfly_u32(n0, 4)
        p1 = _shfl_bfly_u32(n1, 4)
        p2 = _shfl_bfly_u32(n2, 4)
        p3 = _shfl_bfly_u32(n3, 4)
        o0, o1, o2, o3 = n0, n1, n2, n3
        if lane < 4:
            o0 = _rope_lo_bf16x2(n0, p0, cos_u[0], sin_u[0])
            o1 = _rope_lo_bf16x2(n1, p1, cos_u[1], sin_u[1])
            o2 = _rope_lo_bf16x2(n2, p2, cos_u[2], sin_u[2])
            o3 = _rope_lo_bf16x2(n3, p3, cos_u[3], sin_u[3])
        elif lane < 8:
            o0 = _rope_hi_bf16x2(n0, p0, cos_u[0], sin_u[0])
            o1 = _rope_hi_bf16x2(n1, p1, cos_u[1], sin_u[1])
            o2 = _rope_hi_bf16x2(n2, p2, cos_u[2], sin_u[2])
            o3 = _rope_hi_bf16x2(n3, p3, cos_u[3], sin_u[3])
        return o0, o1, o2, o3

    class QkGatePerHeadSm100:
        """Small-M schedule: 1 warp per (row, head) for maximal SM parallelism at decode."""

        def __init__(self, warps_per_cta: int = 4, num_q_heads: int = 24, num_kv_heads: int = 2):
            self.warps_per_cta = warps_per_cta
            self.num_q_heads = int(num_q_heads)
            self.num_kv_heads = int(num_kv_heads)
            self.total_heads_per_row = self.num_q_heads + self.num_kv_heads
            self.q_row_bytes = self.num_q_heads * 512
            self.k_row_bytes = self.num_kv_heads * 512
            self.threads_per_cta = warps_per_cta * 32

        @cute.jit
        def __call__(
            self,
            mQG,
            mK,
            mCos,
            mSin,
            mQW,
            mKW,
            mQOut,
            mKOut,
            mGOut,
            eps,
            stream,
        ):
            rows = cute.size(mQG, mode=[0])
            grid_x = cute.ceil_div(rows * self.total_heads_per_row, self.warps_per_cta)
            self.kernel(
                mQG, mK, mCos, mSin, mQW, mKW, mQOut, mKOut, mGOut, rows, eps
            ).launch(
                grid=(grid_x, 1, 1),
                block=(self.threads_per_cta, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(self, mQG, mK, mCos, mSin, mQW, mKW, mQOut, mKOut, mGOut, rows, eps):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            warp_id = cutlass.Int64(bidx) * cutlass.Int64(self.warps_per_cta) + cutlass.Int64(
                tidx >> 5
            )
            lane = tidx & 31
            total_heads = cutlass.Int64(rows) * cutlass.Int64(self.total_heads_per_row)
            if warp_id < total_heads:
                row = warp_id // cutlass.Int64(self.total_heads_per_row)
                head = cutlass.Int32(warp_id - row * cutlass.Int64(self.total_heads_per_row))

                lane_off = cutlass.Int64(lane * 16)
                rot_off = cutlass.Int64((lane & 3) * 16)
                z = cutlass.Uint32(0)
                cos_u = (z, z, z, z)
                sin_u = (z, z, z, z)
                if lane < 8:
                    cos_u = _ld_v4_u32(
                        mCos.iterator.toint()
                        + row * (cutlass.Int64(mCos.stride[0]) * cutlass.Int64(2))
                        + rot_off
                    )
                    sin_u = _ld_v4_u32(
                        mSin.iterator.toint()
                        + row * (cutlass.Int64(mSin.stride[0]) * cutlass.Int64(2))
                        + rot_off
                    )

                if head < self.num_q_heads:
                    qg_addr = (
                        mQG.iterator.toint()
                        + row * (cutlass.Int64(mQG.stride[0]) * cutlass.Int64(2))
                        + cutlass.Int64(head * 1024)
                        + lane_off
                    )
                    u0, u1, u2, u3 = _ld_v4_u32(qg_addr)
                    g0, g1, g2, g3 = _ld_v4_u32(qg_addr + cutlass.Int64(512))
                    w = _load_weight_plus1_f32x8(mQW.iterator.toint() + lane_off)
                    out_off = row * cutlass.Int64(self.q_row_bytes) + cutlass.Int64(head * 512) + lane_off
                    _st_v4_u32(mGOut.iterator.toint() + out_off, g0, g1, g2, g3)
                    o0, o1, o2, o3 = _process_head(u0, u1, u2, u3, w, cos_u, sin_u, eps, lane)
                    _st_v4_u32(mQOut.iterator.toint() + out_off, o0, o1, o2, o3)
                else:
                    kh = head - self.num_q_heads
                    k_addr = (
                        mK.iterator.toint()
                        + row * (cutlass.Int64(mK.stride[0]) * cutlass.Int64(2))
                        + cutlass.Int64(kh * 512)
                        + lane_off
                    )
                    u0, u1, u2, u3 = _ld_v4_u32(k_addr)
                    w = _load_weight_plus1_f32x8(mKW.iterator.toint() + lane_off)
                    o0, o1, o2, o3 = _process_head(u0, u1, u2, u3, w, cos_u, sin_u, eps, lane)
                    kout_addr = (
                        mKOut.iterator.toint()
                        + row * cutlass.Int64(self.k_row_bytes)
                        + cutlass.Int64(kh * 512)
                        + lane_off
                    )
                    _st_v4_u32(kout_addr, o0, o1, o2, o3)

    class QkGateRowTeamSm100:
        """Medium/large-M schedule: 1 CTA = 1 row, software-pipelined Q heads + K overlap."""

        def __init__(self, q_warps: int = 4, num_q_heads: int = 24, num_kv_heads: int = 2):
            assert num_q_heads % q_warps == 0 and q_warps >= num_kv_heads
            self.q_warps = int(q_warps)
            self.num_q_heads = int(num_q_heads)
            self.num_kv_heads = int(num_kv_heads)
            self.heads_per_warp = self.num_q_heads // self.q_warps
            self.q_row_bytes = self.num_q_heads * 512
            self.k_row_bytes = self.num_kv_heads * 512
            self.threads_per_cta = self.q_warps * 32

        @cute.jit
        def __call__(
            self,
            mQG,
            mK,
            mCos,
            mSin,
            mQW,
            mKW,
            mQOut,
            mKOut,
            mGOut,
            eps,
            stream,
        ):
            rows = cute.size(mQG, mode=[0])
            self.kernel(
                mQG, mK, mCos, mSin, mQW, mKW, mQOut, mKOut, mGOut, eps
            ).launch(
                grid=(rows, 1, 1),
                block=(self.threads_per_cta, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(self, mQG, mK, mCos, mSin, mQW, mKW, mQOut, mKOut, mGOut, eps):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            w = tidx >> 5
            lane = tidx & 31
            row = cutlass.Int64(bidx)
            lane_off = cutlass.Int64(lane * 16)
            rot_off = cutlass.Int64((lane & 3) * 16)
            z = cutlass.Uint32(0)
            cos_u = (z, z, z, z)
            sin_u = (z, z, z, z)
            if lane < 8:
                cos_u = _ld_v4_u32(
                    mCos.iterator.toint()
                    + row * (cutlass.Int64(mCos.stride[0]) * cutlass.Int64(2))
                    + rot_off
                )
                sin_u = _ld_v4_u32(
                    mSin.iterator.toint()
                    + row * (cutlass.Int64(mSin.stride[0]) * cutlass.Int64(2))
                    + rot_off
                )

            qw = _load_weight_plus1_f32x8(mQW.iterator.toint() + lane_off)
            qg_row = (
                mQG.iterator.toint()
                + row * (cutlass.Int64(mQG.stride[0]) * cutlass.Int64(2))
                + lane_off
            )
            qo_row = mQOut.iterator.toint() + row * cutlass.Int64(self.q_row_bytes) + lane_off
            go_row = mGOut.iterator.toint() + row * cutlass.Int64(self.q_row_bytes) + lane_off

            # Software-pipelined 2-head prefetch over the Q heads.
            u_cur = _ld_v4_u32(qg_row + cutlass.Int64(w * 1024))
            g_cur = _ld_v4_u32(qg_row + cutlass.Int64(w * 1024 + 512))
            ku = (z, z, z, z)
            for step in cutlass.range_constexpr(self.heads_per_warp):
                h_cur = w + step * self.q_warps
                if cutlass.const_expr(step + 1 < self.heads_per_warp):
                    h_nxt = h_cur + self.q_warps
                    u_nxt = _ld_v4_u32(qg_row + cutlass.Int64(h_nxt * 1024))
                    g_nxt = _ld_v4_u32(qg_row + cutlass.Int64(h_nxt * 1024 + 512))
                else:
                    # Prefetch the K heads in parallel with the last Q head's norm/RoPE.
                    if w < self.num_kv_heads:
                        k_addr = (
                            mK.iterator.toint()
                            + row * (cutlass.Int64(mK.stride[0]) * cutlass.Int64(2))
                            + lane_off
                            + cutlass.Int64(w * 512)
                        )
                        ku = _ld_v4_u32(k_addr)
                h_out = cutlass.Int64(h_cur * 512)
                _st_v4_u32(go_row + h_out, g_cur[0], g_cur[1], g_cur[2], g_cur[3])
                o = _process_head(u_cur[0], u_cur[1], u_cur[2], u_cur[3], qw, cos_u, sin_u, eps, lane)
                _st_v4_u32(qo_row + h_out, o[0], o[1], o[2], o[3])
                if cutlass.const_expr(step + 1 < self.heads_per_warp):
                    u_cur = u_nxt
                    g_cur = g_nxt

            if w < self.num_kv_heads:
                kw = _load_weight_plus1_f32x8(mKW.iterator.toint() + lane_off)
                ko = _process_head(ku[0], ku[1], ku[2], ku[3], kw, cos_u, sin_u, eps, lane)
                ko_addr = (
                    mKOut.iterator.toint()
                    + row * cutlass.Int64(self.k_row_bytes)
                    + lane_off
                    + cutlass.Int64(w * 512)
                )
                _st_v4_u32(ko_addr, ko[0], ko[1], ko[2], ko[3])

    return QkGatePerHeadSm100, QkGateRowTeamSm100


def _get_runner(
    mode: str,
    warps: int,
    num_q_heads: int = 24,
    num_kv_heads: int = 2,
    *,
    sm103_f32x2: bool = False,
) -> Any:
    key = (mode, warps, num_q_heads, num_kv_heads, bool(sm103_f32x2))
    runner = _COMPILED_RUNNERS.get(key)
    if runner is not None:
        return runner
    with _COMPILE_LOCK:
        runner = _COMPILED_RUNNERS.get(key)
        if runner is not None:
            return runner

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            classes = _KERNEL_CLASSES.get(bool(sm103_f32x2))
            if classes is None:
                classes = _build_qk_gate_sm100_classes(sm103_f32x2=bool(sm103_f32x2))
                _KERNEL_CLASSES[bool(sm103_f32x2)] = classes
            per_head_cls, row_team_cls = classes
            bf16 = cutlass.BFloat16
            r_sym = cute.sym_int()
            mQG = cute.runtime.make_fake_tensor(
                bf16,
                (r_sym, num_q_heads * 512),
                stride=(cute.sym_int(divisibility=8), 1),
                assumed_align=16,
            )
            mK = cute.runtime.make_fake_tensor(
                bf16,
                (r_sym, num_kv_heads * 256),
                stride=(cute.sym_int(divisibility=8), 1),
                assumed_align=16,
            )
            mCos = cute.runtime.make_fake_tensor(
                bf16, (r_sym, 64), stride=(cute.sym_int(divisibility=8), 1), assumed_align=16
            )
            mSin = cute.runtime.make_fake_tensor(
                bf16, (r_sym, 64), stride=(cute.sym_int(divisibility=8), 1), assumed_align=16
            )
            mQW = cute.runtime.make_fake_compact_tensor(
                bf16, (256,), stride_order=(0,), assumed_align=16
            )
            mKW = cute.runtime.make_fake_compact_tensor(
                bf16, (256,), stride_order=(0,), assumed_align=16
            )
            mQOut = cute.runtime.make_fake_compact_tensor(
                bf16, (r_sym, num_q_heads, 256), stride_order=(2, 1, 0), assumed_align=16
            )
            mKOut = cute.runtime.make_fake_compact_tensor(
                bf16, (r_sym, num_kv_heads, 256), stride_order=(2, 1, 0), assumed_align=16
            )
            mGOut = cute.runtime.make_fake_compact_tensor(
                bf16, (r_sym, num_q_heads, 256), stride_order=(2, 1, 0), assumed_align=16
            )
            obj = (
                per_head_cls(warps, num_q_heads, num_kv_heads)
                if mode == "per_head"
                else row_team_cls(warps, num_q_heads, num_kv_heads)
            )
            return cute.compile(
                obj,
                mQG,
                mK,
                mCos,
                mSin,
                mQW,
                mKW,
                mQOut,
                mKOut,
                mGOut,
                cutlass.Float32(1e-6),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )

        common_dir = Path(__file__).resolve().parents[2] / "common"
        key_tag = "qwen38_qsa_qk_gate_sm103_f32x2_v1" if sm103_f32x2 else "qwen38_qsa_qk_gate_sm100_v2"
        runner = load_or_compile_cute_aot(
            key_parts=(key_tag, mode, warps, num_q_heads, num_kv_heads),
            source_files=(
                Path(__file__),
                common_dir / "cute_ptx_math.py",
                common_dir / "cute_ptx_mem.py",
            ),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _COMPILED_RUNNERS[key] = runner
        return runner


def _ensure_16b_row_aligned(t: torch.Tensor) -> torch.Tensor:
    if t.stride(1) == 1 and (t.data_ptr() & 15) == 0 and (t.stride(0) & 7) == 0:
        return t
    return t.contiguous()


def _classify_triton_inv_rms_ptx(ptx: str) -> str:
    """Classify Triton-compiled 1-warp 256-elem inv_rms PTX into 'f32x2', 'scalar', or 'triton'."""
    if "rsqrt.approx.ftz.f32" not in ptx or "div.full.f32" not in ptx:
        return "triton"
    if "fma.rn.f32x2" in ptx and "mul.f32x2" in ptx and "add.f32x2" in ptx:
        return "f32x2"
    if "fma.rn.f32" in ptx and "f32x2" not in ptx:
        return "scalar"
    return "triton"


def resolve_sm103_qk_gate_inv_rms_mode(device: torch.device) -> str:
    """Probe the active Triton/PTX lowering on SM103 via host-only `.warmup` (zero GPU sync).

    Returns ``'f32x2'``, ``'scalar'``, or ``'triton'`` (fail-closed fallback if unknown or
    invoked cold inside CUDA Graph capture).
    """
    import triton
    import triton.language as tl

    idx = device.index if device.index is not None else int(torch.cuda.current_device())
    cache_key = (idx, str(getattr(triton, "__version__", "")))
    cached = _SM103_INV_RMS_MODE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    if torch.cuda.is_current_stream_capturing():
        return "triton"

    global _SM103_PTX_PROBE_KERNEL
    with _COMPILE_LOCK:
        cached = _SM103_INV_RMS_MODE_CACHE.get(cache_key)
        if cached is not None:
            return cached
        if _SM103_PTX_PROBE_KERNEL is None:
            @triton.jit
            def _sm103_inv_rms_ptx_probe_kernel(
                x_ptr,
                out_ptr,
                eps: tl.constexpr,
                HEAD_DIM: tl.constexpr,
            ) -> None:
                offs = tl.arange(0, HEAD_DIM)
                x = tl.load(x_ptr + offs).to(tl.float32)
                inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / HEAD_DIM + eps)
                tl.store(out_ptr, inv_rms)

            _SM103_PTX_PROBE_KERNEL = _sm103_inv_rms_ptx_probe_kernel

        with torch.cuda.device(device):
            try:
                x_sig = torch.empty((256,), dtype=torch.bfloat16, device=device)
                o_sig = torch.empty((1,), dtype=torch.float32, device=device)
                compiled = _SM103_PTX_PROBE_KERNEL.warmup(
                    x_sig,
                    o_sig,
                    eps=1e-6,
                    HEAD_DIM=256,
                    grid=(1,),
                    num_warps=1,
                )
                ptx = compiled.asm.get("ptx", "") if hasattr(compiled, "asm") else ""
                mode = _classify_triton_inv_rms_ptx(ptx)
            except Exception:
                mode = "triton"
        _SM103_INV_RMS_MODE_CACHE[cache_key] = mode
        return mode


def run_qwen38_qsa_qk_gate_sm100(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    gate_out: torch.Tensor,
    *,
    eps: float,
    sm103_f32x2: bool | None = None,
) -> None:
    """Execute the SM100/SM103 0-ULP CuTe DSL QK RMSNorm + partial RoPE-64 + gate split."""
    rows = int(q_gate.shape[0])
    if rows == 0:
        return
    num_q_heads = int(q_out.shape[1])
    num_kv_heads = int(k_out.shape[1])
    torch.cuda.set_device(q_gate.device)
    qg_in = _ensure_16b_row_aligned(q_gate)
    k_in = _ensure_16b_row_aligned(k)
    cos_in = _ensure_16b_row_aligned(cos)
    sin_in = _ensure_16b_row_aligned(sin)
    qw_in = (
        q_norm_weight
        if q_norm_weight.is_contiguous() and (q_norm_weight.data_ptr() & 15) == 0
        else q_norm_weight.contiguous()
    )
    kw_in = (
        k_norm_weight
        if k_norm_weight.is_contiguous() and (k_norm_weight.data_ptr() & 15) == 0
        else k_norm_weight.contiguous()
    )
    if sm103_f32x2 is None:
        from ...common.arch import is_sm103

        if is_sm103(q_gate.device):
            inv_rms_mode = resolve_sm103_qk_gate_inv_rms_mode(q_gate.device)
            if inv_rms_mode == "triton":
                raise RuntimeError(
                    "run_qwen38_qsa_qk_gate_sm100 failed closed on SM103: active Triton PTX lowering "
                    "does not match f32x2 or scalar inv_rms (or cold CUDA Graph capture); "
                    "call qwen38_qsa_contiguous_qk_gate for Triton fallback."
                )
            sm103_f32x2 = inv_rms_mode == "f32x2"
        else:
            sm103_f32x2 = False

    row_warps = 4 if num_q_heads % 4 == 0 else (2 if num_q_heads % 2 == 0 else 1)
    mode, warps = ("per_head", 4) if rows <= _SMALL_M_CUTOFF else ("row_team", row_warps)
    runner = _get_runner(
        mode,
        warps,
        num_q_heads,
        num_kv_heads,
        sm103_f32x2=bool(sm103_f32x2),
    )
    runner(qg_in, k_in, cos_in, sin_in, qw_in, kw_in, q_out, k_out, gate_out, float(eps))


__all__ = ["resolve_sm103_qk_gate_inv_rms_mode", "run_qwen38_qsa_qk_gate_sm100"]
