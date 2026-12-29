# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared SM100 FP8 W8A8 shared-expert CuTe/Triton helpers.

Provides model-agnostic, bit-exact BF16 SiLU*Up + 1x128 packed UE8M0 FP8 activation
quantization and 1-launch CuTe shared gate/up weight+scale packing for SM100 MoE
shared experts.
"""

from __future__ import annotations

import contextlib
import math
from pathlib import Path
import threading
from typing import Any

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ..arch import is_sm100
from ..cute_aot_cache import load_or_compile_cute_aot
from ..triton_ptx_math import tl_ex2_noftz, tl_mul_rn, tl_rcp_approx
from .quant import (
    FP8_BLOCK_SIZE,
    _alloc_tma_mn_major_scale,
    _ceil_ue8m0_triton,
)

DEFAULT_SHARED_INTERMEDIATE_SIZE: int = 512
DEFAULT_SHARED_HIDDEN_SIZE: int = 2048

_SHARED_SILU_QUANT_COMPILE_LOCK = threading.Lock()
_SHARED_SILU_QUANT_RUNNERS: dict[tuple[int, int, float], Any] = {}
_SHARED_SILU_QUANT_SM100_CLS: type | None = None

_PACK_SGU_COMPILE_LOCK = threading.Lock()
_PACK_SGU_RUNNER: Any = None
_PACK_SGU_SM100_CLS: type | None = None


# ``stride_sk`` is the outer row-dim MN-major scale stride ``aligned_m = ((M + 3) // 4) * 4``,
# multiplied only by scalar ``pid_k4``; inner ``INTERMEDIATE`` / ``stride_gum`` / ``stride_qm``
# / ``stride_sm`` stay specialized to preserve LDG.128/STG.128 vectorization.
@triton.jit(do_not_specialize=["M", "stride_sk"])
def _fp8_shared_silu_mul_quant_packed_ue8m0_kernel(
    GateUp_ptr,
    Q_ptr,
    S_ptr,
    M,
    INTERMEDIATE,
    stride_gum,
    stride_qm,
    stride_sm,
    stride_sk,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr = 0.0,
):
    """Fused bit-exact ``bf16_silu_mul`` + 1x128 packed INT32 UE8M0 quantization on stacked ``[M, 2*I]``."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k4 = tl.program_id(1).to(tl.int64)
    row_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    row_mask = row_offs < M
    base = row_offs * stride_gum
    inter64 = INTERMEDIATE + tl.zeros((), dtype=tl.int64)
    packed = tl.zeros([BLOCK_M], dtype=tl.int32)

    for sub in tl.static_range(4):
        k_blk = pid_k4 * 4 + sub
        if k_blk * BLOCK_K < INTERMEDIATE:
            k_offs = k_blk * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
            mask = row_mask[:, None] & (k_offs[None, :] < inter64)
            gate = tl.load(
                GateUp_ptr + base[:, None] + k_offs[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            up = tl.load(
                GateUp_ptr + base[:, None] + inter64 + k_offs[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)

            if SWIGLU_LIMIT > 0.0:
                gate = tl.minimum(gate, SWIGLU_LIMIT)
                up = tl.clamp(up, -SWIGLU_LIMIT, SWIGLU_LIMIT)
                # Exact 0-ULP BF16 SwiGLU matching common/fp8/moe.py (libdevice-free).
                e_val = tl_ex2_noftz(tl_mul_rn(gate, -1.4426950408889634))
                rcp_val = tl_rcp_approx(1.0 + e_val)
                silu = tl_mul_rn(gate, rcp_val).to(tl.bfloat16).to(tl.float32)
                swiglu_f32 = tl_mul_rn(silu, up).to(tl.bfloat16).to(tl.float32)
            else:
                denominator = 1.0 + libdevice.exp(-gate)
                silu = tl.inline_asm_elementwise(
                    "div.rn.f32 $0, $1, $2;",
                    "=r,r,r",
                    [gate, denominator],
                    dtype=tl.float32,
                    is_pure=True,
                    pack=1,
                ).to(tl.bfloat16).to(tl.float32)
                swiglu_f32 = tl.inline_asm_elementwise(
                    "mul.rn.f32 $0, $1, $2;",
                    "=r,r,r",
                    [silu, up],
                    dtype=tl.float32,
                    is_pure=True,
                    pack=1,
                ).to(tl.bfloat16).to(tl.float32)

            amax = tl.maximum(tl.max(tl.abs(swiglu_f32), axis=1), 1e-4)
            scale = _ceil_ue8m0_triton(amax / 448.0)
            q_vals = tl.clamp(swiglu_f32 / scale[:, None], -448.0, 448.0).to(
                Q_ptr.dtype.element_ty
            )
            tl.store(
                Q_ptr + row_offs[:, None] * stride_qm + k_offs[None, :],
                q_vals,
                mask=mask,
            )
            exp_byte = (scale.to(tl.int32, bitcast=True) >> 23) & 0xFF
            packed = packed | (exp_byte << (sub * 8))

    tl.store(
        S_ptr + row_offs * stride_sm + pid_k4 * stride_sk,
        packed,
        mask=row_mask,
    )


def _build_shared_silu_mul_quant_sm100_class() -> type:
    """Construct the SM100 0-ULP CuTe DSL fused BF16 SiLU*Up + packed UE8M0 FP8 quantizer."""
    import cutlass
    import cutlass.cute as cute
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op
    from cutlass.cute.typing import Float32, Int32, Int64, Uint32

    from ..cute_ptx_math import (
        _fp8_ue8m0_from_amax_f32,
        _max_f32,
        _shfl_bfly_f32,
        _shfl_bfly_u32,
        _unpack_bf16x2,
    )
    from ..cute_ptx_mem import (
        ld_global_v4_u32,
        st_global_u32,
        st_global_v2_u32 as _st_global_v2_u32,
    )
    from .moe import build_swiglu_limit_bf16_scalar

    _swiglu_limit_bf16_scalar = build_swiglu_limit_bf16_scalar()

    @dsl_user_op
    def _silu_mul_bf16_exact_f32(
        g_f32: Float32, u_f32: Float32, *, loc=None, ip=None
    ) -> Float32:
        """Bit-exact PTX match for Triton ``bf16_silu_mul(gate, up)`` rounded to BF16."""
        return Float32(
            llvm.inline_asm(
                Float32.mlir_type,
                [
                    Float32(g_f32).ir_value(loc=loc, ip=ip),
                    Float32(u_f32).ir_value(loc=loc, ip=ip),
                ],
                """{
                    .reg .b16 h0, h1;
                    .reg .b32 r4, r7, r8, r11, r12, r13, r15, r17, r18, r19;
                    .reg .f32 expv, den, silu0, silu1, prod0;
                    sub.f32             r4, 0f00000000, $1;
                    fma.rn.ftz.f32      r7, r4, 0f3BBB989D, 0f3F000000;
                    cvt.ftz.sat.f32.f32 r8, r7;
                    fma.rm.ftz.f32      r11, r8, 0f437C0000, 0f4B400001;
                    add.f32             r12, r11, 0fCB40007F;
                    neg.f32             r13, r12;
                    fma.rn.ftz.f32      r15, r4, 0f3FB8AA3B, r13;
                    fma.rn.ftz.f32      r17, r4, 0f32A57060, r15;
                    shl.b32             r18, r11, 23;
                    ex2.approx.ftz.f32  r19, r17;
                    mul.f32             expv, r19, r18;
                    add.f32             den, expv, 0f3F800000;
                    div.rn.f32          silu0, $1, den;
                    cvt.rn.bf16.f32     h0, silu0;
                    cvt.f32.bf16        silu1, h0;
                    mul.rn.f32          prod0, silu1, $2;
                    cvt.rn.bf16.f32     h1, prod0;
                    cvt.f32.bf16        $0, h1;
                }""",
                "=f,f,f",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _abs_max4_f32(
        a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None
    ) -> Float32:
        return Float32(
            llvm.inline_asm(
                Float32.mlir_type,
                [
                    Float32(a).ir_value(loc=loc, ip=ip),
                    Float32(b).ir_value(loc=loc, ip=ip),
                    Float32(c).ir_value(loc=loc, ip=ip),
                    Float32(d).ir_value(loc=loc, ip=ip),
                ],
                """{
                    .reg .f32 fa, fb, fc, fd, m0, m1;
                    abs.f32 fa, $1;
                    abs.f32 fb, $2;
                    abs.f32 fc, $3;
                    abs.f32 fd, $4;
                    max.f32 m0, fa, fb;
                    max.f32 m1, fc, fd;
                    max.f32 $0, m0, m1;
                }""",
                "=f,f,f,f,f",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _quant_pack_fp8x4_inv_scale(
        v0: Float32,
        v1: Float32,
        v2: Float32,
        v3: Float32,
        inv_scale: Float32,
        *,
        loc=None,
        ip=None,
    ) -> Uint32:
        """Exact 0-ULP ``mul.rn.f32x2(vals, inv_scale)`` + ``cvt.rn.satfinite.e4m3x2.f32``."""
        return Uint32(
            llvm.inline_asm(
                Uint32.mlir_type,
                [
                    Float32(v0).ir_value(loc=loc, ip=ip),
                    Float32(v1).ir_value(loc=loc, ip=ip),
                    Float32(v2).ir_value(loc=loc, ip=ip),
                    Float32(v3).ir_value(loc=loc, ip=ip),
                    Float32(inv_scale).ir_value(loc=loc, ip=ip),
                ],
                """{
                    .reg .b32 r0, r1, r2, r3, ri, q0, q1, q2, q3;
                    .reg .b64 p01, p23, pinv, m01, m23;
                    .reg .f32 f0, f1, f2, f3;
                    .reg .b16 h01, h23;
                    mov.b32 ri, $5;
                    mov.b64 pinv, {ri, ri};
                    mov.b32 r0, $1; mov.b32 r1, $2;
                    mov.b32 r2, $3; mov.b32 r3, $4;
                    mov.b64 p01, {r0, r1};
                    mov.b64 p23, {r2, r3};
                    mul.rn.f32x2 m01, p01, pinv;
                    mul.rn.f32x2 m23, p23, pinv;
                    mov.b64 {q0, q1}, m01;
                    mov.b64 {q2, q3}, m23;
                    mov.b32 f0, q0; mov.b32 f1, q1;
                    mov.b32 f2, q2; mov.b32 f3, q3;
                    cvt.rn.satfinite.e4m3x2.f32 h01, f1, f0;
                    cvt.rn.satfinite.e4m3x2.f32 h23, f3, f2;
                    mov.b32 $0, {h01, h23};
                }""",
                "=r,f,f,f,f,f",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    class _Fp8SharedSiluMulQuantSm100:
        """One warp per row (4 or 8 rows/CTA): fused BF16 SiLU*Up + packed UE8M0 FP8 quant."""

        def __init__(
            self,
            warps_per_cta: int = 4,
            intermediate: int = DEFAULT_SHARED_INTERMEDIATE_SIZE,
            swiglu_limit: float = 0.0,
        ):
            if intermediate <= 0 or intermediate % FP8_BLOCK_SIZE != 0:
                raise ValueError(
                    f"SM100 shared SiLU*Up quant requires positive 128-aligned intermediate, got {intermediate}"
                )
            self.warps_per_cta = warps_per_cta
            self.threads_per_cta = warps_per_cta * 32
            self.intermediate = intermediate
            self.k_blocks = intermediate // FP8_BLOCK_SIZE
            self.s_cols = (self.k_blocks + 3) // 4
            self.swiglu_limit = float(swiglu_limit)
            self.use_swiglu_limit = self.swiglu_limit > 0.0

        @cute.jit
        def __call__(self, mGateUp, mQ, mS, stream):
            m = cute.size(mGateUp, mode=[0])
            aligned_m = cute.size(mS, mode=[1])
            grid_x = cute.ceil_div(m, self.warps_per_cta)
            self.kernel(mGateUp, mQ, mS, m, aligned_m).launch(
                grid=(grid_x, 1, 1),
                block=(self.threads_per_cta, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(self, mGateUp, mQ, mS, m, aligned_m):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            warp_id = tidx >> 5
            lane_id = tidx & 31
            row = Int64(bidx) * Int64(self.warps_per_cta) + Int64(warp_id)
            m64 = Int64(m)
            aligned_m64 = Int64(aligned_m)

            cute.arch.griddepcontrol_wait()
            if row < m64:
                gu_base = mGateUp.iterator.toint() + row * Int64(self.intermediate * 4)
                q_base = mQ.iterator.toint() + row * Int64(self.intermediate)
                s_base = mS.iterator.toint()
                up_byte_off = Int64(self.intermediate * 2)
                half_id = lane_id >> 4
                sub_lane = lane_id & 15
                zero_f = Float32(0.0)

                # Two half-warps process two 128-element blocks in parallel with
                # 128-bit coalesced BF16 loads, 16-lane butterfly amax reductions,
                # 3-insn bit-exact UE8M0 + mul.rn.f32x2(inv_scale), and 64-bit FP8 stores.
                for k4 in cutlass.range_constexpr(self.s_cols):
                    k_base = k4 * 4
                    packed = Uint32(0)
                    for pair in cutlass.range_constexpr(2):
                        blk_even = k_base + pair * 2
                        blk_odd = blk_even + 1
                        if cutlass.const_expr(blk_even < self.k_blocks):
                            blk = blk_even + half_id
                            if cutlass.const_expr(blk_odd < self.k_blocks):
                                g_off = Int64(blk * 256 + sub_lane * 16)
                                g01, g23, g45, g67 = ld_global_v4_u32(gu_base + g_off)
                                u01, u23, u45, u67 = ld_global_v4_u32(gu_base + up_byte_off + g_off)

                                gf0, gf1 = _unpack_bf16x2(g01)
                                gf2, gf3 = _unpack_bf16x2(g23)
                                gf4, gf5 = _unpack_bf16x2(g45)
                                gf6, gf7 = _unpack_bf16x2(g67)
                                uf0, uf1 = _unpack_bf16x2(u01)
                                uf2, uf3 = _unpack_bf16x2(u23)
                                uf4, uf5 = _unpack_bf16x2(u45)
                                uf6, uf7 = _unpack_bf16x2(u67)

                                if cutlass.const_expr(self.use_swiglu_limit):
                                    v0 = _swiglu_limit_bf16_scalar(gf0, uf0, self.swiglu_limit)
                                    v1 = _swiglu_limit_bf16_scalar(gf1, uf1, self.swiglu_limit)
                                    v2 = _swiglu_limit_bf16_scalar(gf2, uf2, self.swiglu_limit)
                                    v3 = _swiglu_limit_bf16_scalar(gf3, uf3, self.swiglu_limit)
                                    v4 = _swiglu_limit_bf16_scalar(gf4, uf4, self.swiglu_limit)
                                    v5 = _swiglu_limit_bf16_scalar(gf5, uf5, self.swiglu_limit)
                                    v6 = _swiglu_limit_bf16_scalar(gf6, uf6, self.swiglu_limit)
                                    v7 = _swiglu_limit_bf16_scalar(gf7, uf7, self.swiglu_limit)
                                else:
                                    v0 = _silu_mul_bf16_exact_f32(gf0, uf0)
                                    v1 = _silu_mul_bf16_exact_f32(gf1, uf1)
                                    v2 = _silu_mul_bf16_exact_f32(gf2, uf2)
                                    v3 = _silu_mul_bf16_exact_f32(gf3, uf3)
                                    v4 = _silu_mul_bf16_exact_f32(gf4, uf4)
                                    v5 = _silu_mul_bf16_exact_f32(gf5, uf5)
                                    v6 = _silu_mul_bf16_exact_f32(gf6, uf6)
                                    v7 = _silu_mul_bf16_exact_f32(gf7, uf7)

                                am = _max_f32(
                                    _abs_max4_f32(v0, v1, v2, v3),
                                    _abs_max4_f32(v4, v5, v6, v7),
                                )
                                am = _max_f32(am, _shfl_bfly_f32(am, Int32(8)))
                                am = _max_f32(am, _shfl_bfly_f32(am, Int32(4)))
                                am = _max_f32(am, _shfl_bfly_f32(am, Int32(2)))
                                am = _max_f32(am, _shfl_bfly_f32(am, Int32(1)))

                                inv_scale, exp_byte = _fp8_ue8m0_from_amax_f32(am)
                                p_lo = _quant_pack_fp8x4_inv_scale(v0, v1, v2, v3, inv_scale)
                                p_hi = _quant_pack_fp8x4_inv_scale(v4, v5, v6, v7, inv_scale)

                                q_off = Int64(blk * 128 + sub_lane * 8)
                                _st_global_v2_u32(q_base + q_off, p_lo, p_hi)

                                other_exp = _shfl_bfly_u32(exp_byte, Int32(16))
                                if lane_id == 0:
                                    packed = (
                                        packed
                                        | (exp_byte << Uint32(pair * 16))
                                        | (other_exp << Uint32(pair * 16 + 8))
                                    )
                            else:
                                # Odd trailing 128-block: half_id==0 active, upper byte stays 0.
                                v0, v1, v2, v3 = zero_f, zero_f, zero_f, zero_f
                                v4, v5, v6, v7 = zero_f, zero_f, zero_f, zero_f
                                if half_id == 0:
                                    g_off = Int64(blk_even * 256 + sub_lane * 16)
                                    g01, g23, g45, g67 = ld_global_v4_u32(gu_base + g_off)
                                    u01, u23, u45, u67 = ld_global_v4_u32(
                                        gu_base + up_byte_off + g_off
                                    )
                                    gf0, gf1 = _unpack_bf16x2(g01)
                                    gf2, gf3 = _unpack_bf16x2(g23)
                                    gf4, gf5 = _unpack_bf16x2(g45)
                                    gf6, gf7 = _unpack_bf16x2(g67)
                                    uf0, uf1 = _unpack_bf16x2(u01)
                                    uf2, uf3 = _unpack_bf16x2(u23)
                                    uf4, uf5 = _unpack_bf16x2(u45)
                                    uf6, uf7 = _unpack_bf16x2(u67)
                                    if cutlass.const_expr(self.use_swiglu_limit):
                                        v0 = _swiglu_limit_bf16_scalar(gf0, uf0, self.swiglu_limit)
                                        v1 = _swiglu_limit_bf16_scalar(gf1, uf1, self.swiglu_limit)
                                        v2 = _swiglu_limit_bf16_scalar(gf2, uf2, self.swiglu_limit)
                                        v3 = _swiglu_limit_bf16_scalar(gf3, uf3, self.swiglu_limit)
                                        v4 = _swiglu_limit_bf16_scalar(gf4, uf4, self.swiglu_limit)
                                        v5 = _swiglu_limit_bf16_scalar(gf5, uf5, self.swiglu_limit)
                                        v6 = _swiglu_limit_bf16_scalar(gf6, uf6, self.swiglu_limit)
                                        v7 = _swiglu_limit_bf16_scalar(gf7, uf7, self.swiglu_limit)
                                    else:
                                        v0 = _silu_mul_bf16_exact_f32(gf0, uf0)
                                        v1 = _silu_mul_bf16_exact_f32(gf1, uf1)
                                        v2 = _silu_mul_bf16_exact_f32(gf2, uf2)
                                        v3 = _silu_mul_bf16_exact_f32(gf3, uf3)
                                        v4 = _silu_mul_bf16_exact_f32(gf4, uf4)
                                        v5 = _silu_mul_bf16_exact_f32(gf5, uf5)
                                        v6 = _silu_mul_bf16_exact_f32(gf6, uf6)
                                        v7 = _silu_mul_bf16_exact_f32(gf7, uf7)

                                am = _max_f32(
                                    _abs_max4_f32(v0, v1, v2, v3),
                                    _abs_max4_f32(v4, v5, v6, v7),
                                )
                                am = _max_f32(am, _shfl_bfly_f32(am, Int32(8)))
                                am = _max_f32(am, _shfl_bfly_f32(am, Int32(4)))
                                am = _max_f32(am, _shfl_bfly_f32(am, Int32(2)))
                                am = _max_f32(am, _shfl_bfly_f32(am, Int32(1)))

                                inv_scale, exp_byte = _fp8_ue8m0_from_amax_f32(am)
                                if half_id == 0:
                                    p_lo = _quant_pack_fp8x4_inv_scale(v0, v1, v2, v3, inv_scale)
                                    p_hi = _quant_pack_fp8x4_inv_scale(v4, v5, v6, v7, inv_scale)
                                    q_off = Int64(blk_even * 128 + sub_lane * 8)
                                    _st_global_v2_u32(q_base + q_off, p_lo, p_hi)
                                if lane_id == 0:
                                    packed = packed | (exp_byte << Uint32(pair * 16))
                    if lane_id == 0:
                        s_addr = s_base + (Int64(k4) * aligned_m64 + row) * Int64(4)
                        st_global_u32(s_addr, packed)
            cute.arch.griddepcontrol_launch_dependents()

    return _Fp8SharedSiluMulQuantSm100


def _select_shared_silu_warps_per_cta(m: int) -> int:
    """Keep 4 warps/CTA for Decode (M <= 512) SM occupancy; use 8 warps/CTA for Prefill (M > 512)."""
    return 4 if m <= 512 else 8


def _get_shared_silu_mul_quant_sm100_runner(
    warps_per_cta: int = 4,
    intermediate: int = DEFAULT_SHARED_INTERMEDIATE_SIZE,
    swiglu_limit: float = 0.0,
) -> Any:
    lim = float(swiglu_limit)
    key = (warps_per_cta, intermediate, lim)
    runner = _SHARED_SILU_QUANT_RUNNERS.get(key)
    if runner is not None:
        return runner
    with _SHARED_SILU_QUANT_COMPILE_LOCK:
        runner = _SHARED_SILU_QUANT_RUNNERS.get(key)
        if runner is not None:
            return runner

        def _build() -> Any:
            global _SHARED_SILU_QUANT_SM100_CLS
            import cutlass
            import cutlass.cute as cute
            from quack.compile_utils import make_fake_stream, make_fake_tensor

            if _SHARED_SILU_QUANT_SM100_CLS is None:
                _SHARED_SILU_QUANT_SM100_CLS = _build_shared_silu_mul_quant_sm100_class()
            m_sym = cute.sym_int()
            aligned_m_sym = cute.sym_int()
            k_blocks = intermediate // FP8_BLOCK_SIZE
            s_cols = (k_blocks + 3) // 4
            mGU = make_fake_tensor(
                cutlass.BFloat16, (m_sym, 2 * intermediate), divisibility=8, leading_dim=1
            )
            mQ = make_fake_tensor(
                cutlass.Uint8, (m_sym, intermediate), divisibility=16, leading_dim=1
            )
            mS = make_fake_tensor(
                cutlass.Int32, (s_cols, aligned_m_sym), divisibility=1, leading_dim=1
            )
            obj = _SHARED_SILU_QUANT_SM100_CLS(
                warps_per_cta=warps_per_cta, intermediate=intermediate, swiglu_limit=lim
            )
            return cute.compile(
                obj, mGU, mQ, mS, make_fake_stream(), options="--enable-tvm-ffi"
            )

        common_dir = Path(__file__).resolve().parents[1]
        aot_key: tuple[Any, ...] = (
            ("sm100_fp8_shared_silu_mul_quant_limit_v2", warps_per_cta, intermediate, f"{lim:.8g}")
            if lim > 0.0
            else ("sm100_fp8_shared_silu_mul_quant_v2", warps_per_cta, intermediate)
        )
        src_files = (
            (
                Path(__file__),
                common_dir / "cute_ptx_math.py",
                common_dir / "cute_ptx_mem.py",
                Path(__file__).resolve().parent / "moe.py",
            )
            if lim > 0.0
            else (
                Path(__file__),
                common_dir / "cute_ptx_math.py",
                common_dir / "cute_ptx_mem.py",
            )
        )
        runner = load_or_compile_cute_aot(
            key_parts=aot_key,
            source_files=src_files,
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _SHARED_SILU_QUANT_RUNNERS[key] = runner
        return runner


def fp8_shared_silu_mul_quant_packed_ue8m0(
    gate_up_act: torch.Tensor,
    *,
    swiglu_limit: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused bit-exact ``bf16_silu_mul`` + 1x128 packed UE8M0 quantization on ``[M, 2*I]``."""
    lim = float(swiglu_limit)
    if not math.isfinite(lim) or lim < 0.0:
        raise ValueError(
            f"fp8_shared_silu_mul_quant_packed_ue8m0: swiglu_limit must be finite and >= 0.0, got {swiglu_limit!r}"
        )
    m, two_i = gate_up_act.shape
    intermediate = two_i // 2
    device = gate_up_act.device
    if m == 0:
        s_cols = math.ceil(math.ceil(intermediate / FP8_BLOCK_SIZE) / 4)
        return (
            torch.empty((0, intermediate), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((0, s_cols), dtype=torch.int32, device=device),
        )

    dev_idx = device.index
    need_dev_ctx = dev_idx is not None and torch.cuda.current_device() != dev_idx
    with torch.cuda.device(device) if need_dev_ctx else contextlib.nullcontext():
        if (
            intermediate > 0
            and intermediate % FP8_BLOCK_SIZE == 0
            and gate_up_act.dtype is torch.bfloat16
            and gate_up_act.is_contiguous()
            and (gate_up_act.data_ptr() & 15) == 0
            and is_sm100(device)
        ):
            q_u8 = torch.empty((m, intermediate), dtype=torch.uint8, device=device)
            if (q_u8.data_ptr() & 15) == 0:
                k_blocks = intermediate // FP8_BLOCK_SIZE
                s_cols = (k_blocks + 3) // 4
                aligned_m = (m + 3) & ~3
                s_buf = torch.empty((s_cols, aligned_m), dtype=torch.int32, device=device)
                warps_per_cta = _select_shared_silu_warps_per_cta(m)
                runner = _get_shared_silu_mul_quant_sm100_runner(
                    warps_per_cta, intermediate, swiglu_limit=lim
                )
                runner(gate_up_act, q_u8, s_buf)
                return q_u8.view(torch.float8_e4m3fn), s_buf[:, :m].transpose(0, 1)

        k_blocks = math.ceil(intermediate / FP8_BLOCK_SIZE)
        s_cols = math.ceil(k_blocks / 4)
        q = torch.empty((m, intermediate), dtype=torch.float8_e4m3fn, device=device)
        s = _alloc_tma_mn_major_scale(
            m, s_cols, device, dtype=torch.int32, initialize=False
        )
        block_m = 1 if m <= 16 else (4 if m <= 256 else 8)
        triton_kw: dict[str, Any] = dict(
            BLOCK_M=block_m,
            BLOCK_K=FP8_BLOCK_SIZE,
            num_warps=4,
            num_stages=2,
        )
        if lim > 0.0:
            triton_kw["SWIGLU_LIMIT"] = lim
            triton_kw["enable_fp_fusion"] = False
        _fp8_shared_silu_mul_quant_packed_ue8m0_kernel[(triton.cdiv(m, block_m), s_cols)](
            gate_up_act,
            q,
            s,
            m,
            intermediate,
            gate_up_act.stride(0),
            q.stride(0),
            s.stride(0),
            s.stride(1),
            **triton_kw,
        )
        return q, s


def _build_pack_shared_gate_up_sm100_class() -> type:
    """Construct the SM100 1-kernel CuTe packer for split ``shared_gate`` + ``shared_up`` FP8."""
    import cutlass.cute as cute
    from cutlass.cute.typing import Int64

    from ..cute_ptx_mem import (
        ld_global_v4_u32,
        st_global_v4_u32,
    )

    class _Fp8PackSharedGateUpSm100:
        """Pack two ``[512, 2048]`` FP8 weights + MN-major ``[512, 4]`` scales in 1 launch."""

        @cute.jit
        def __call__(self, mSgQ, mSuQ, mSgSt, mSuSt, mOutQ, mOutSt, stream):
            self.kernel(mSgQ, mSuQ, mSgSt, mSuSt, mOutQ, mOutSt).launch(
                grid=(128, 1, 1),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(self, mSgQ, mSuQ, mSgSt, mSuSt, mOutQ, mOutSt):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            gid = bidx * 256 + tidx

            cute.arch.griddepcontrol_wait()
            sg_q_base = mSgQ.iterator.toint()
            su_q_base = mSuQ.iterator.toint()
            out_q_base = mOutQ.iterator.toint()

            off0 = Int64(gid) * Int64(16)
            off1 = off0 + Int64(524288)
            g0, g1, g2, g3 = ld_global_v4_u32(sg_q_base + off0)
            st_global_v4_u32(out_q_base + off0, g0, g1, g2, g3)
            g4, g5, g6, g7 = ld_global_v4_u32(sg_q_base + off1)
            st_global_v4_u32(out_q_base + off1, g4, g5, g6, g7)

            u0, u1, u2, u3 = ld_global_v4_u32(su_q_base + off0)
            st_global_v4_u32(out_q_base + Int64(1048576) + off0, u0, u1, u2, u3)
            u4, u5, u6, u7 = ld_global_v4_u32(su_q_base + off1)
            st_global_v4_u32(out_q_base + Int64(1048576) + off1, u4, u5, u6, u7)

            if gid < 512:
                k = gid >> 7
                c = gid & 127
                src_off = Int64(k * 2048 + c * 16)
                dst_g_off = Int64(k * 4096 + c * 16)
                dst_u_off = dst_g_off + Int64(2048)
                sg_s_base = mSgSt.iterator.toint()
                su_s_base = mSuSt.iterator.toint()
                out_s_base = mOutSt.iterator.toint()
                s0, s1, s2, s3 = ld_global_v4_u32(sg_s_base + src_off)
                st_global_v4_u32(out_s_base + dst_g_off, s0, s1, s2, s3)
                t0, t1, t2, t3 = ld_global_v4_u32(su_s_base + src_off)
                st_global_v4_u32(out_s_base + dst_u_off, t0, t1, t2, t3)
            cute.arch.griddepcontrol_launch_dependents()

    return _Fp8PackSharedGateUpSm100


def _get_pack_shared_gate_up_sm100_runner() -> Any:
    global _PACK_SGU_RUNNER
    runner = _PACK_SGU_RUNNER
    if runner is not None:
        return runner
    with _PACK_SGU_COMPILE_LOCK:
        runner = _PACK_SGU_RUNNER
        if runner is not None:
            return runner

        def _build() -> Any:
            global _PACK_SGU_SM100_CLS
            import cutlass
            import cutlass.cute as cute
            from quack.compile_utils import make_fake_stream, make_fake_tensor

            if _PACK_SGU_SM100_CLS is None:
                _PACK_SGU_SM100_CLS = _build_pack_shared_gate_up_sm100_class()
            mSgQ = make_fake_tensor(
                cutlass.Uint8,
                (DEFAULT_SHARED_INTERMEDIATE_SIZE, DEFAULT_SHARED_HIDDEN_SIZE),
                divisibility=16,
                leading_dim=1,
            )
            mSuQ = make_fake_tensor(
                cutlass.Uint8,
                (DEFAULT_SHARED_INTERMEDIATE_SIZE, DEFAULT_SHARED_HIDDEN_SIZE),
                divisibility=16,
                leading_dim=1,
            )
            mSgSt = make_fake_tensor(
                cutlass.Int32,
                (4, DEFAULT_SHARED_INTERMEDIATE_SIZE),
                divisibility=4,
                leading_dim=1,
            )
            mSuSt = make_fake_tensor(
                cutlass.Int32,
                (4, DEFAULT_SHARED_INTERMEDIATE_SIZE),
                divisibility=4,
                leading_dim=1,
            )
            mOutQ = make_fake_tensor(
                cutlass.Uint8,
                (2 * DEFAULT_SHARED_INTERMEDIATE_SIZE, DEFAULT_SHARED_HIDDEN_SIZE),
                divisibility=16,
                leading_dim=1,
            )
            mOutSt = make_fake_tensor(
                cutlass.Int32,
                (4, 2 * DEFAULT_SHARED_INTERMEDIATE_SIZE),
                divisibility=4,
                leading_dim=1,
            )
            return cute.compile(
                _PACK_SGU_SM100_CLS(),
                mSgQ,
                mSuQ,
                mSgSt,
                mSuSt,
                mOutQ,
                mOutSt,
                make_fake_stream(),
                options="--enable-tvm-ffi",
            )

        common_dir = Path(__file__).resolve().parents[1]
        runner = load_or_compile_cute_aot(
            key_parts=(
                "sm100_fp8_pack_shared_gate_up_v1",
                DEFAULT_SHARED_INTERMEDIATE_SIZE,
                DEFAULT_SHARED_HIDDEN_SIZE,
            ),
            source_files=(
                Path(__file__),
                common_dir / "cute_ptx_mem.py",
                common_dir / "cute_ptx_math.py",
            ),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _PACK_SGU_RUNNER = runner
        return runner


def pack_shared_gate_up_live(
    shared_gate_fp8: torch.Tensor,
    shared_gate_scale: torch.Tensor,
    shared_up_fp8: torch.Tensor,
    shared_up_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenate split 128-aligned ``shared_gate`` and ``shared_up`` FP8 tensors along N."""
    if shared_gate_fp8.shape[0] % FP8_BLOCK_SIZE != 0:
        raise ValueError(
            "FP8 shared gate/up concatenation requires shared_gate.shape[0] "
            f"to be a multiple of {FP8_BLOCK_SIZE}, got {shared_gate_fp8.shape[0]}"
        )
    device = shared_gate_fp8.device
    if (
        shared_gate_fp8.shape == (DEFAULT_SHARED_INTERMEDIATE_SIZE, DEFAULT_SHARED_HIDDEN_SIZE)
        and shared_up_fp8.shape == (DEFAULT_SHARED_INTERMEDIATE_SIZE, DEFAULT_SHARED_HIDDEN_SIZE)
        and shared_gate_scale.shape == (DEFAULT_SHARED_INTERMEDIATE_SIZE, 4)
        and shared_up_scale.shape == (DEFAULT_SHARED_INTERMEDIATE_SIZE, 4)
        and shared_gate_scale.dtype is torch.int32
        and shared_up_scale.dtype is torch.int32
        and shared_gate_scale.stride() == (1, DEFAULT_SHARED_INTERMEDIATE_SIZE)
        and shared_up_scale.stride() == (1, DEFAULT_SHARED_INTERMEDIATE_SIZE)
        and shared_gate_fp8.is_contiguous()
        and shared_up_fp8.is_contiguous()
        and (shared_gate_fp8.data_ptr() & 15) == 0
        and (shared_up_fp8.data_ptr() & 15) == 0
        and (shared_gate_scale.data_ptr() & 15) == 0
        and (shared_up_scale.data_ptr() & 15) == 0
        and is_sm100(device)
    ):
        dev_idx = device.index
        need_dev_ctx = dev_idx is not None and torch.cuda.current_device() != dev_idx
        with torch.cuda.device(device) if need_dev_ctx else contextlib.nullcontext():
            out_q_u8 = torch.empty(
                (2 * DEFAULT_SHARED_INTERMEDIATE_SIZE, DEFAULT_SHARED_HIDDEN_SIZE),
                dtype=torch.uint8,
                device=device,
            )
            out_s_t = torch.empty(
                (4, 2 * DEFAULT_SHARED_INTERMEDIATE_SIZE),
                dtype=torch.int32,
                device=device,
            )
            if (out_q_u8.data_ptr() & 15) == 0 and (out_s_t.data_ptr() & 15) == 0:
                runner = _get_pack_shared_gate_up_sm100_runner()
                runner(
                    shared_gate_fp8.view(torch.uint8),
                    shared_up_fp8.view(torch.uint8),
                    shared_gate_scale.t(),
                    shared_up_scale.t(),
                    out_q_u8,
                    out_s_t,
                )
                return out_q_u8.view(torch.float8_e4m3fn), out_s_t.t()

    sgu_fp8 = torch.cat((shared_gate_fp8, shared_up_fp8), dim=0)
    if (
        shared_gate_scale.ndim == 2
        and shared_up_scale.ndim == 2
        and shared_gate_scale.stride(0) == 1
        and shared_up_scale.stride(0) == 1
    ):
        # Preserve DeepGEMM's MN-major [2*I, K/512] stride (1, 2*I) layout.
        sgu_scale = torch.cat(
            (shared_gate_scale.t(), shared_up_scale.t()), dim=1
        ).t()
    else:
        sgu_scale = torch.cat((shared_gate_scale, shared_up_scale), dim=0)
    return sgu_fp8, sgu_scale


__all__ = [
    "DEFAULT_SHARED_HIDDEN_SIZE",
    "DEFAULT_SHARED_INTERMEDIATE_SIZE",
    "_get_pack_shared_gate_up_sm100_runner",
    "_get_shared_silu_mul_quant_sm100_runner",
    "fp8_shared_silu_mul_quant_packed_ue8m0",
    "pack_shared_gate_up_live",
]
