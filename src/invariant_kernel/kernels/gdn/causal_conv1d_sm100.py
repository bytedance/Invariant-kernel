# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100/B200 CuTe DSL & Triton causal_conv1d forward (0-ULP) and fused backward kernels.

Forward (`sm100_causal_conv1d_fwd`):
- Targets BF16 packed varlen depthwise causal_conv1d (`W=4`, `D % 256 == 0`) on SM100.
- Uses a 1-warp (32-thread), zero-barrier CuTe DSL kernel with per-thread private SMEM,
  128-bit `cp.async.cg.shared.global.L2::256B` streaming prefetch, and `st.global.cs.v4.u32`
  cache-streaming stores.
- Reproduces vLLM's `_causal_conv1d_fwd_kernel` and step-by-step `_causal_conv1d_update_kernel`
  exact floating-point rounding (`mul.rn.bf16x2` -> `add.rn.f32.bf16` -> `ex2.approx.f32` ->
  `div.full.f32` -> `cvt.rn.bf16x2.f32`), verified 0-ULP (`torch.equal`) across all 65,536 BF16
  values, packed varlen boundaries, `bias=None/BF16`, and `activation="silu"/"swish"/None`.
- Strictly gated to `x.dtype == weight.dtype == torch.bfloat16` (and `bias is None` or
  `bias.dtype == torch.bfloat16`) so any other dtype falls back cleanly to vLLM.

Backward (`sm100_causal_conv1d_bwd`):
- Fuses the `z` preactivation recompute, SiLU derivative, `dx`, and partial `dw`/`db` into a
  single sliding-window pass with NO intermediate `[T, D]` activation buffer (saving ~4.8-6.0 GiB
  HBM at 262K), NO per-token atomics, and deterministic two-stage PDL `dw`/`db` reduction.
- Uses CuTe DSL (`Sm100Conv1dBwd2ChBatch`: 4 warps, `BD=256`, `BT=8` batched `cp.async.cg.L2::256B`,
  in-place SMEM 128-bit `st.global.cs.v4.u32`, SM100 packed `f32x2` FMA/SiLU) for aligned
  production shapes (`W=4`, `D % 256 == 0`), and a deterministic 64-bit Triton fallback for
  arbitrary `D` or `W in (2, 3)`.
- Uses device-side binary search on `cu_seqlens` (zero host sync, CUDA Graph replay safe even
  when `cu_seqlens` contents change between replays) and strict `int64` row offsets (> 2^31
  elements safe up to 320K+ tokens).
"""

from __future__ import annotations

import math
from pathlib import Path
import threading
from typing import Any

import torch
import triton
import triton.language as tl

from invariant_kernel.kernels.common.arch import is_sm100, sm_count
from invariant_kernel.kernels.common.cute_aot_cache import load_or_compile_cute_aot

_COMPILE_LOCK = threading.Lock()
_CUTE_CLASSES_HOLDER: list[Any] = [None]
_FWD_RUNNER_CACHE: dict[tuple[bool, bool], Any] = {}
_BWD_RUNNER_CACHE: dict[tuple[bool, bool, bool], Any] = {}


def _build_cute_classes() -> tuple[Any, Any]:
    """Lazily define CuTe DSL PTX helpers and kernel classes (keeps CPU-only import safe)."""
    import cutlass
    import cutlass.cute as cute
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op

    from ..common.cute_ptx_math import (
        pack_bf16x2 as _pack_bf16x2,
        unpack_bf16x2 as _unpack_bf16x2,
    )
    from ..common.cute_ptx_mem import (
        cp_async_cg_256 as _cp_async_cg_256,
        cp_async_commit as _cp_async_commit,
        cp_async_wait_group as _cp_async_wait_group,
        ld_global_s32 as _ld_global_i32,
        ld_global_u32 as _ld_global_u32,
        ld_global_v4_f32 as _ld_global_v4_f32,
        ld_global_v4_u32 as _ld_global_v4_u32,
        ld_shared_u32 as _ld_shared_u32,
        ld_shared_v4_u32 as _ld_shared_v4_u32,
        st_global_cs_u32 as _st_global_cs_u32,
        st_global_cs_v2_u32 as _st_global_cs_v2_u32,
        st_global_cs_v4_f32 as _st_global_cs_v4_f32,
        st_global_cs_v4_u32 as _st_global_cs_v4_u32,
        st_global_v2_f32 as _st_global_v2_f32,
        st_shared_u32 as _st_shared_u32,
    )

    @dsl_user_op
    def _deinterleave_w4_pair(w_d0_lo, w_d0_hi, w_d1_lo, w_d1_hi, *, loc=None, ip=None):
        struct_ty = llvm.StructType.get_literal([cutlass.Uint32.mlir_type] * 4)
        res = llvm.inline_asm(
            struct_ty,
            [
                cutlass.Uint32(x).ir_value(loc=loc, ip=ip)
                for x in (w_d0_lo, w_d0_hi, w_d1_lo, w_d1_hi)
            ],
            """{
                prmt.b32 $0, $4, $6, 0x5410;
                prmt.b32 $1, $4, $6, 0x7632;
                prmt.b32 $2, $5, $7, 0x5410;
                prmt.b32 $3, $5, $7, 0x7632;
            }""",
            "=r,=r,=r,=r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return tuple(
            cutlass.Uint32(llvm.extractvalue(cutlass.Uint32.mlir_type, res, [i], loc=loc, ip=ip))
            for i in range(4)
        )

    @dsl_user_op
    def _conv4_bf16x2_exact(
        c0,
        c1,
        c2,
        xc,
        w0,
        w1,
        w2,
        w3,
        b_u32,
        has_bias: bool,
        silu_act: bool,
        *,
        loc=None,
        ip=None,
    ):
        """Exact 0-ULP match to vLLM `_causal_conv1d_fwd_kernel` & `_causal_conv1d_update_kernel`."""
        asm = "{\n"
        asm += "  .reg .b32 p0, p1, p2, p3;\n"
        asm += "  .reg .b16 p0l, p0h, p1l, p1h, p2l, p2h, p3l, p3h, bl16, bh16;\n"
        asm += "  .reg .f32 al, ah, nl, nh, el, eh, xl, xh, dl, dh;\n"
        if has_bias:
            asm += "  mov.b32 {bl16, bh16}, $9;\n"
            asm += "  cvt.f32.bf16 al, bl16; cvt.f32.bf16 ah, bh16;\n"
        else:
            asm += "  mov.f32 al, 0f00000000; mov.f32 ah, 0f00000000;\n"
        asm += "  mul.rn.bf16x2 p0, $1, $5;\n"
        asm += "  mov.b32 {p0l, p0h}, p0;\n"
        asm += "  add.rn.f32.bf16 al, p0l, al; add.rn.f32.bf16 ah, p0h, ah;\n"
        asm += "  mul.rn.bf16x2 p1, $2, $6;\n"
        asm += "  mov.b32 {p1l, p1h}, p1;\n"
        asm += "  add.rn.f32.bf16 al, p1l, al; add.rn.f32.bf16 ah, p1h, ah;\n"
        asm += "  mul.rn.bf16x2 p2, $3, $7;\n"
        asm += "  mov.b32 {p2l, p2h}, p2;\n"
        asm += "  add.rn.f32.bf16 al, p2l, al; add.rn.f32.bf16 ah, p2h, ah;\n"
        asm += "  mul.rn.bf16x2 p3, $4, $8;\n"
        asm += "  mov.b32 {p3l, p3h}, p3;\n"
        asm += "  add.rn.f32.bf16 al, p3l, al; add.rn.f32.bf16 ah, p3h, ah;\n"
        if silu_act:
            asm += "  sub.rn.f32 nl, 0f00000000, al; sub.rn.f32 nh, 0f00000000, ah;\n"
            asm += "  mul.rn.f32 el, nl, 0f3FB8AA3B; mul.rn.f32 eh, nh, 0f3FB8AA3B;\n"
            asm += "  ex2.approx.f32 xl, el; ex2.approx.f32 xh, eh;\n"
            asm += "  add.rn.f32 dl, xl, 0f3F800000; add.rn.f32 dh, xh, 0f3F800000;\n"
            asm += "  div.full.f32 al, al, dl; div.full.f32 ah, ah, dh;\n"
        asm += "  cvt.rn.bf16x2.f32 $0, ah, al;\n"
        asm += "}"
        return cutlass.Uint32(
            llvm.inline_asm(
                cutlass.Uint32.mlir_type,
                [
                    cutlass.Uint32(x).ir_value(loc=loc, ip=ip)
                    for x in (c0, c1, c2, xc, w0, w1, w2, w3, b_u32)
                ],
                asm,
                "=r,r,r,r,r,r,r,r,r,r",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _fast_silu_bwd_f32x2(zl, zh, dyl, dyh, *, loc=None, ip=None):
        """Packed SM100 f32x2 (FMUL2/FADD2/FFMA2) + MUFU ex2/rcp SiLU backward derivative."""
        struct_ty = llvm.StructType.get_literal([cutlass.Float32.mlir_type] * 2)
        res = llvm.inline_asm(
            struct_ty,
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in (zl, zh, dyl, dyh)],
            """{
                .reg .b64 z2, dy2, c_mlog2e, c_one, c_mone, e2, x2, s2, om2, f2, g2, out2;
                .reg .f32 el, eh, xl, xh, sl, sh;
                mov.b64 z2, {$2, $3};
                mov.b64 dy2, {$4, $5};
                mov.b64 c_mlog2e, {0fBFB8AA3B, 0fBFB8AA3B};
                mov.b64 c_one, {0f3F800000, 0f3F800000};
                mov.b64 c_mone, {0fBF800000, 0fBF800000};
                mul.rn.f32x2 e2, z2, c_mlog2e;
                mov.b64 {el, eh}, e2;
                ex2.approx.ftz.f32 xl, el;
                ex2.approx.ftz.f32 xh, eh;
                mov.b64 x2, {xl, xh};
                add.rn.f32x2 x2, x2, c_one;
                mov.b64 {xl, xh}, x2;
                rcp.approx.ftz.f32 sl, xl;
                rcp.approx.ftz.f32 sh, xh;
                mov.b64 s2, {sl, sh};
                fma.rn.f32x2 om2, s2, c_mone, c_one;
                fma.rn.f32x2 f2, z2, om2, c_one;
                mul.rn.f32x2 g2, s2, f2;
                mul.rn.f32x2 out2, dy2, g2;
                mov.b64 {$0, $1}, out2;
            }""",
            "=f,=f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return (
            cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [0], loc=loc, ip=ip)),
            cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [1], loc=loc, ip=ip)),
        )

    class Sm100Conv1dFwdCute:
        """Zero-barrier 1-warp BD=256 exact 0-ULP BF16 causal_conv1d forward (W=4)."""

        def __init__(self, has_bias: bool, silu_act: bool):
            self.threads = 32
            self.bd = 256
            self.stages = 4
            self.has_bias = has_bias
            self.silu_act = silu_act

        @cute.jit
        def __call__(self, mX, mW, mB, mCu, mO, T64, D64, chunk_t64, num_seqs, num_d, num_t, stream):
            self.kernel(mX, mW, mB, mCu, mO, T64, D64, chunk_t64, num_seqs).launch(
                grid=(num_d, num_t, 1),
                block=(self.threads, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(self, mX, mW, mB, mCu, mO, T64, D64, chunk_t64, num_seqs):
            tidx, _, _ = cute.arch.thread_idx()
            i_d, i_t, _ = cute.arch.block_idx()

            t0 = cutlass.Int64(i_t) * chunk_t64
            if t0 < T64:
                t1 = t0 + chunk_t64
                if t1 > T64:
                    t1 = T64

                row_bytes = D64 * cutlass.Int64(2)
                col_elem = cutlass.Int64(i_d) * cutlass.Int64(self.bd) + cutlass.Int64(tidx * 8)
                col_bytes = col_elem * cutlass.Int64(2)

                x_base = mX.iterator.toint() + col_bytes
                o_base = mO.iterator.toint() + col_bytes
                cu_base = mCu.iterator.toint()

                w_addr = mW.iterator.toint() + col_elem * cutlass.Int64(8)
                wa0, wa1, wa2, wa3 = _ld_global_v4_u32(w_addr)
                wb0, wb1, wb2, wb3 = _ld_global_v4_u32(w_addr + cutlass.Int64(16))
                wc0, wc1, wc2, wc3 = _ld_global_v4_u32(w_addr + cutlass.Int64(32))
                wd0, wd1, wd2, wd3 = _ld_global_v4_u32(w_addr + cutlass.Int64(48))

                w0_0, w1_0, w2_0, w3_0 = _deinterleave_w4_pair(wa0, wa1, wa2, wa3)
                w0_1, w1_1, w2_1, w3_1 = _deinterleave_w4_pair(wb0, wb1, wb2, wb3)
                w0_2, w1_2, w2_2, w3_2 = _deinterleave_w4_pair(wc0, wc1, wc2, wc3)
                w0_3, w1_3, w2_3, w3_3 = _deinterleave_w4_pair(wd0, wd1, wd2, wd3)

                b0 = cutlass.Uint32(0)
                b1 = cutlass.Uint32(0)
                b2 = cutlass.Uint32(0)
                b3 = cutlass.Uint32(0)
                if cutlass.const_expr(self.has_bias):
                    b0, b1, b2, b3 = _ld_global_v4_u32(mB.iterator.toint() + col_bytes)

                slot_bytes = self.threads * 16
                smem_ptr = cute.arch.alloc_smem(cutlass.Uint8, self.stages * slot_bytes, alignment=128)
                smem_base = cutlass.Uint32(smem_ptr.toint()) + cutlass.Uint32(tidx * 16)

                lo = cutlass.Int32(0)
                hi = cutlass.Int32(num_seqs)
                while lo + cutlass.Int32(1) < hi:
                    mid = (lo + hi) >> cutlass.Int32(1)
                    v = cutlass.Int64(_ld_global_i32(cu_base + cutlass.Int64(mid) * cutlass.Int64(4)))
                    if v <= t0:
                        lo = mid
                    else:
                        hi = mid
                seq_idx = lo
                bos = cutlass.Int64(_ld_global_i32(cu_base + cutlass.Int64(seq_idx) * cutlass.Int64(4)))
                eos = cutlass.Int64(
                    _ld_global_i32(cu_base + cutlass.Int64(seq_idx + cutlass.Int32(1)) * cutlass.Int64(4))
                )

                seg_start = t0
                while seg_start < t1:
                    seg_end = eos if eos < t1 else t1
                    if seg_end > seg_start:
                        z = cutlass.Uint32(0)
                        c0_0, c0_1, c0_2, c0_3 = z, z, z, z
                        c1_0, c1_1, c1_2, c1_3 = z, z, z, z
                        c2_0, c2_1, c2_2, c2_3 = z, z, z, z
                        if seg_start - cutlass.Int64(3) >= bos:
                            c0_0, c0_1, c0_2, c0_3 = _ld_global_v4_u32(
                                x_base + (seg_start - cutlass.Int64(3)) * row_bytes
                            )
                        if seg_start - cutlass.Int64(2) >= bos:
                            c1_0, c1_1, c1_2, c1_3 = _ld_global_v4_u32(
                                x_base + (seg_start - cutlass.Int64(2)) * row_bytes
                            )
                        if seg_start - cutlass.Int64(1) >= bos:
                            c2_0, c2_1, c2_2, c2_3 = _ld_global_v4_u32(
                                x_base + (seg_start - cutlass.Int64(1)) * row_bytes
                            )

                        n_tok = seg_end - seg_start
                        for st in cutlass.range_constexpr(self.stages):
                            if cutlass.Int64(st) < n_tok:
                                _cp_async_cg_256(
                                    smem_base + cutlass.Uint32(st * slot_bytes),
                                    x_base + (seg_start + cutlass.Int64(st)) * row_bytes,
                                )
                            _cp_async_commit()

                        t = seg_start
                        st_idx = cutlass.Int32(0)
                        while t < seg_end:
                            _cp_async_wait_group(self.stages - 1)
                            cur_smem = smem_base + cutlass.Uint32(st_idx) * cutlass.Uint32(slot_bytes)
                            x0, x1, x2, x3 = _ld_shared_v4_u32(cur_smem)

                            t_next = t + cutlass.Int64(self.stages)
                            if t_next < seg_end:
                                _cp_async_cg_256(cur_smem, x_base + t_next * row_bytes)
                            _cp_async_commit()

                            o0 = _conv4_bf16x2_exact(
                                c0_0, c1_0, c2_0, x0, w0_0, w1_0, w2_0, w3_0, b0, self.has_bias, self.silu_act
                            )
                            o1 = _conv4_bf16x2_exact(
                                c0_1, c1_1, c2_1, x1, w0_1, w1_1, w2_1, w3_1, b1, self.has_bias, self.silu_act
                            )
                            o2 = _conv4_bf16x2_exact(
                                c0_2, c1_2, c2_2, x2, w0_2, w1_2, w2_2, w3_2, b2, self.has_bias, self.silu_act
                            )
                            o3 = _conv4_bf16x2_exact(
                                c0_3, c1_3, c2_3, x3, w0_3, w1_3, w2_3, w3_3, b3, self.has_bias, self.silu_act
                            )
                            _st_global_cs_v4_u32(o_base + t * row_bytes, o0, o1, o2, o3)

                            c0_0, c0_1, c0_2, c0_3 = c1_0, c1_1, c1_2, c1_3
                            c1_0, c1_1, c1_2, c1_3 = c2_0, c2_1, c2_2, c2_3
                            c2_0, c2_1, c2_2, c2_3 = x0, x1, x2, x3

                            t = t + cutlass.Int64(1)
                            st_idx = st_idx + cutlass.Int32(1)
                            if st_idx == cutlass.Int32(self.stages):
                                st_idx = cutlass.Int32(0)

                        _cp_async_wait_group(0)

                    seg_start = seg_end
                    if seg_start < t1:
                        if seq_idx + cutlass.Int32(1) < num_seqs:
                            seq_idx = seq_idx + cutlass.Int32(1)
                            bos = cutlass.Int64(
                                _ld_global_i32(cu_base + cutlass.Int64(seq_idx) * cutlass.Int64(4))
                            )
                            eos = cutlass.Int64(
                                _ld_global_i32(
                                    cu_base + cutlass.Int64(seq_idx + cutlass.Int32(1)) * cutlass.Int64(4)
                                )
                            )
                        else:
                            seg_start = t1

    class Sm100Conv1dBwd2ChBatch:
        """Fused single-pass sliding-window causal_conv1d backward (BD=256, BT=8, stages=3, PDL Stage 2)."""

        def __init__(self, has_bias: bool, silu_act: bool, out_fp32: bool):
            self.bt = 8
            self.stages = 3
            self.has_bias = has_bias
            self.silu_act = silu_act
            self.out_fp32 = out_fp32
            self.threads = 128
            self.bd = 256

        @cute.jit
        def __call__(
            self,
            mX,
            mDY,
            mW,
            mB,
            mCu,
            mDX,
            mDwPart,
            mDbPart,
            mDW,
            mDB,
            T64,
            D64,
            chunk_t64,
            num_seqs,
            num_d,
            num_t,
            red_ctas,
            stream,
        ):
            self.stage1_kernel(
                mX, mDY, mW, mB, mCu, mDX, mDwPart, mDbPart, T64, D64, chunk_t64, num_seqs
            ).launch(
                grid=(num_d, num_t, 1),
                block=(self.threads, 1, 1),
                stream=stream,
                use_pdl=True,
            )
            self.stage2_kernel(mDwPart, mDbPart, mDW, mDB, D64, num_t).launch(
                grid=(red_ctas, 1, 1),
                block=(64, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def stage1_kernel(
            self, mX, mDY, mW, mB, mCu, mDX, mDwPart, mDbPart, T64, D64, chunk_t64, num_seqs
        ):
            # Wait on any preceding PDL producer before reading global inputs (mW/mB/mX/mDY/mCu).
            cute.arch.griddepcontrol_wait()
            tidx, _, _ = cute.arch.thread_idx()
            i_d, i_t, _ = cute.arch.block_idx()
            warp_id = tidx >> cutlass.Int32(5)
            lane_id = tidx & cutlass.Int32(31)

            t0 = cutlass.Int64(i_t) * chunk_t64
            row_bytes = D64 * cutlass.Int64(2)
            tile_col_elem = cutlass.Int64(i_d) * cutlass.Int64(256)
            tile_col_bytes = tile_col_elem * cutlass.Int64(2)
            my_col_elem = tile_col_elem + cutlass.Int64(tidx * 2)
            my_col_bytes = my_col_elem * cutlass.Int64(2)

            dw0l, dw0h = cutlass.Float32(0.0), cutlass.Float32(0.0)
            dw1l, dw1h = cutlass.Float32(0.0), cutlass.Float32(0.0)
            dw2l, dw2h = cutlass.Float32(0.0), cutlass.Float32(0.0)
            dw3l, dw3h = cutlass.Float32(0.0), cutlass.Float32(0.0)
            dbl, dbh = cutlass.Float32(0.0), cutlass.Float32(0.0)

            if t0 < T64:
                t1 = t0 + chunk_t64
                if t1 > T64:
                    t1 = T64

                wa0, wa1, wa2, wa3 = _ld_global_v4_u32(mW.iterator.toint() + my_col_elem * cutlass.Int64(8))
                w0l, w1l = _unpack_bf16x2(wa0)
                w2l, w3l = _unpack_bf16x2(wa1)
                w0h, w1h = _unpack_bf16x2(wa2)
                w2h, w3h = _unpack_bf16x2(wa3)

                bl, bh = cutlass.Float32(0.0), cutlass.Float32(0.0)
                if cutlass.const_expr(self.has_bias):
                    bl, bh = _unpack_bf16x2(_ld_global_u32(mB.iterator.toint() + my_col_bytes))

                x_half_bytes = self.bt * 512
                slot_bytes = self.bt * 1024
                smem_ptr = cute.arch.alloc_smem(cutlass.Uint8, self.stages * slot_bytes, alignment=128)
                smem_base = cutlass.Uint32(smem_ptr.toint())
                my_rd_off = cutlass.Uint32(tidx * cutlass.Int32(4))

                is_dy_warp = (warp_id & cutlass.Int32(1)) != cutlass.Int32(0)
                row_sub = warp_id >> cutlass.Int32(1)
                cp_smem_off = cutlass.Uint32(
                    (x_half_bytes if is_dy_warp else 0)
                    + row_sub * cutlass.Int32(512)
                    + lane_id * cutlass.Int32(16)
                )
                cp_lane_bytes = tile_col_bytes + cutlass.Int64(lane_id * cutlass.Int32(16))
                cp_gmem_base = (mDY.iterator.toint() if is_dy_warp else mX.iterator.toint()) + cp_lane_bytes

                st_smem_off = cutlass.Uint32(
                    x_half_bytes + warp_id * cutlass.Int32(512) + lane_id * cutlass.Int32(16)
                )
                dx_warp_base = mDX.iterator.toint() + cp_lane_bytes

                x_my_base = mX.iterator.toint() + my_col_bytes
                dy_my_base = mDY.iterator.toint() + my_col_bytes
                dx_my_base = mDX.iterator.toint() + my_col_bytes
                cu_base = mCu.iterator.toint()

                lo = cutlass.Int32(0)
                hi = cutlass.Int32(num_seqs)
                while lo + cutlass.Int32(1) < hi:
                    mid = (lo + hi) >> cutlass.Int32(1)
                    v = cutlass.Int64(_ld_global_i32(cu_base + cutlass.Int64(mid) * cutlass.Int64(4)))
                    if v <= t0:
                        lo = mid
                    else:
                        hi = mid
                seq_idx = lo
                bos = cutlass.Int64(_ld_global_i32(cu_base + cutlass.Int64(seq_idx) * cutlass.Int64(4)))
                eos = cutlass.Int64(
                    _ld_global_i32(cu_base + cutlass.Int64(seq_idx + cutlass.Int32(1)) * cutlass.Int64(4))
                )

                seg_start = t0
                while seg_start < t1:
                    seg_end = eos if eos < t1 else t1
                    if seg_end > seg_start:
                        xm3l, xm3h = cutlass.Float32(0.0), cutlass.Float32(0.0)
                        xm2l, xm2h = cutlass.Float32(0.0), cutlass.Float32(0.0)
                        xm1l, xm1h = cutlass.Float32(0.0), cutlass.Float32(0.0)
                        if seg_start - cutlass.Int64(3) >= bos:
                            xm3l, xm3h = _unpack_bf16x2(
                                _ld_global_u32(x_my_base + (seg_start - cutlass.Int64(3)) * row_bytes)
                            )
                        if seg_start - cutlass.Int64(2) >= bos:
                            xm2l, xm2h = _unpack_bf16x2(
                                _ld_global_u32(x_my_base + (seg_start - cutlass.Int64(2)) * row_bytes)
                            )
                        if seg_start - cutlass.Int64(1) >= bos:
                            xm1l, xm1h = _unpack_bf16x2(
                                _ld_global_u32(x_my_base + (seg_start - cutlass.Int64(1)) * row_bytes)
                            )

                        dxm3l, dxm3h = cutlass.Float32(0.0), cutlass.Float32(0.0)
                        dxm2l, dxm2h = cutlass.Float32(0.0), cutlass.Float32(0.0)
                        dxm1l, dxm1h = cutlass.Float32(0.0), cutlass.Float32(0.0)

                        s = seg_start
                        if seg_end - seg_start >= cutlass.Int64(3 + self.bt):
                            for _ in cutlass.range_constexpr(3):
                                xl, xh = _unpack_bf16x2(_ld_global_u32(x_my_base + s * row_bytes))
                                dyl, dyh = _unpack_bf16x2(_ld_global_u32(dy_my_base + s * row_bytes))
                                if cutlass.const_expr(self.silu_act):
                                    zl, zh = cute.arch.fma_packed_f32x2(
                                        src_a=(xm3l, xm3h), src_b=(w0l, w0h), src_c=(bl, bh)
                                    )
                                    zl, zh = cute.arch.fma_packed_f32x2(
                                        src_a=(xm2l, xm2h), src_b=(w1l, w1h), src_c=(zl, zh)
                                    )
                                    zl, zh = cute.arch.fma_packed_f32x2(
                                        src_a=(xm1l, xm1h), src_b=(w2l, w2h), src_c=(zl, zh)
                                    )
                                    zl, zh = cute.arch.fma_packed_f32x2(
                                        src_a=(xl, xh), src_b=(w3l, w3h), src_c=(zl, zh)
                                    )
                                    dzl, dzh = _fast_silu_bwd_f32x2(zl, zh, dyl, dyh)
                                else:
                                    dzl, dzh = dyl, dyh
                                dw0l, dw0h = cute.arch.fma_packed_f32x2(
                                    src_a=(dzl, dzh), src_b=(xm3l, xm3h), src_c=(dw0l, dw0h)
                                )
                                dw1l, dw1h = cute.arch.fma_packed_f32x2(
                                    src_a=(dzl, dzh), src_b=(xm2l, xm2h), src_c=(dw1l, dw1h)
                                )
                                dw2l, dw2h = cute.arch.fma_packed_f32x2(
                                    src_a=(dzl, dzh), src_b=(xm1l, xm1h), src_c=(dw2l, dw2h)
                                )
                                dw3l, dw3h = cute.arch.fma_packed_f32x2(
                                    src_a=(dzl, dzh), src_b=(xl, xh), src_c=(dw3l, dw3h)
                                )
                                if cutlass.const_expr(self.has_bias):
                                    dbl, dbh = cute.arch.add_packed_f32x2(
                                        src_a=(dbl, dbh), src_b=(dzl, dzh)
                                    )
                                dxm3l, dxm3h = cute.arch.fma_packed_f32x2(
                                    src_a=(w1l, w1h), src_b=(dzl, dzh), src_c=(dxm2l, dxm2h)
                                )
                                dxm2l, dxm2h = cute.arch.fma_packed_f32x2(
                                    src_a=(w2l, w2h), src_b=(dzl, dzh), src_c=(dxm1l, dxm1h)
                                )
                                dxm1l, dxm1h = cute.arch.mul_packed_f32x2(
                                    src_a=(w3l, w3h), src_b=(dzl, dzh)
                                )
                                xm3l, xm3h = xm2l, xm2h
                                xm2l, xm2h = xm1l, xm1h
                                xm1l, xm1h = xl, xh
                                s = s + cutlass.Int64(1)

                            n_tiles = (seg_end - s) // cutlass.Int64(self.bt)
                            for st in cutlass.range_constexpr(self.stages):
                                if cutlass.Int64(st) < n_tiles:
                                    sl = smem_base + cutlass.Uint32(st * slot_bytes) + cp_smem_off
                                    r0 = s + cutlass.Int64(st * self.bt) + cutlass.Int64(row_sub)
                                    for k in cutlass.range_constexpr(self.bt // 2):
                                        _cp_async_cg_256(
                                            sl + cutlass.Uint32(k * 1024),
                                            cp_gmem_base + (r0 + cutlass.Int64(k * 2)) * row_bytes,
                                        )
                                _cp_async_commit()

                            ti = cutlass.Int64(0)
                            st_idx = cutlass.Int32(0)
                            while ti < n_tiles:
                                _cp_async_wait_group(self.stages - 1)
                                cute.arch.sync_threads()
                                cur_slot = smem_base + cutlass.Uint32(st_idx) * cutlass.Uint32(slot_bytes)
                                row_s0 = s + ti * cutlass.Int64(self.bt)

                                for r in cutlass.range_constexpr(self.bt):
                                    xl, xh = _unpack_bf16x2(
                                        _ld_shared_u32(cur_slot + cutlass.Uint32(r * 512) + my_rd_off)
                                    )
                                    dyl, dyh = _unpack_bf16x2(
                                        _ld_shared_u32(
                                            cur_slot + cutlass.Uint32(x_half_bytes + r * 512) + my_rd_off
                                        )
                                    )
                                    if cutlass.const_expr(self.silu_act):
                                        zl, zh = cute.arch.fma_packed_f32x2(
                                            src_a=(xm3l, xm3h), src_b=(w0l, w0h), src_c=(bl, bh)
                                        )
                                        zl, zh = cute.arch.fma_packed_f32x2(
                                            src_a=(xm2l, xm2h), src_b=(w1l, w1h), src_c=(zl, zh)
                                        )
                                        zl, zh = cute.arch.fma_packed_f32x2(
                                            src_a=(xm1l, xm1h), src_b=(w2l, w2h), src_c=(zl, zh)
                                        )
                                        zl, zh = cute.arch.fma_packed_f32x2(
                                            src_a=(xl, xh), src_b=(w3l, w3h), src_c=(zl, zh)
                                        )
                                        dzl, dzh = _fast_silu_bwd_f32x2(zl, zh, dyl, dyh)
                                    else:
                                        dzl, dzh = dyl, dyh
                                    dw0l, dw0h = cute.arch.fma_packed_f32x2(
                                        src_a=(dzl, dzh), src_b=(xm3l, xm3h), src_c=(dw0l, dw0h)
                                    )
                                    dw1l, dw1h = cute.arch.fma_packed_f32x2(
                                        src_a=(dzl, dzh), src_b=(xm2l, xm2h), src_c=(dw1l, dw1h)
                                    )
                                    dw2l, dw2h = cute.arch.fma_packed_f32x2(
                                        src_a=(dzl, dzh), src_b=(xm1l, xm1h), src_c=(dw2l, dw2h)
                                    )
                                    dw3l, dw3h = cute.arch.fma_packed_f32x2(
                                        src_a=(dzl, dzh), src_b=(xl, xh), src_c=(dw3l, dw3h)
                                    )
                                    if cutlass.const_expr(self.has_bias):
                                        dbl, dbh = cute.arch.add_packed_f32x2(
                                            src_a=(dbl, dbh), src_b=(dzl, dzh)
                                        )
                                    outl, outh = cute.arch.fma_packed_f32x2(
                                        src_a=(w0l, w0h), src_b=(dzl, dzh), src_c=(dxm3l, dxm3h)
                                    )
                                    _st_shared_u32(
                                        cur_slot + cutlass.Uint32(x_half_bytes + r * 512) + my_rd_off,
                                        _pack_bf16x2(outl, outh),
                                    )
                                    dxm3l, dxm3h = cute.arch.fma_packed_f32x2(
                                        src_a=(w1l, w1h), src_b=(dzl, dzh), src_c=(dxm2l, dxm2h)
                                    )
                                    dxm2l, dxm2h = cute.arch.fma_packed_f32x2(
                                        src_a=(w2l, w2h), src_b=(dzl, dzh), src_c=(dxm1l, dxm1h)
                                    )
                                    dxm1l, dxm1h = cute.arch.mul_packed_f32x2(
                                        src_a=(w3l, w3h), src_b=(dzl, dzh)
                                    )
                                    xm3l, xm3h = xm2l, xm2h
                                    xm2l, xm2h = xm1l, xm1h
                                    xm1l, xm1h = xl, xh

                                cute.arch.sync_threads()
                                r0_dx = row_s0 - cutlass.Int64(3) + cutlass.Int64(warp_id)
                                for k in cutlass.range_constexpr(self.bt // 4):
                                    v0, v1, v2, v3 = _ld_shared_v4_u32(
                                        cur_slot + st_smem_off + cutlass.Uint32(k * 2048)
                                    )
                                    _st_global_cs_v4_u32(
                                        dx_warp_base + (r0_dx + cutlass.Int64(k * 4)) * row_bytes,
                                        v0,
                                        v1,
                                        v2,
                                        v3,
                                    )
                                cute.arch.sync_threads()

                                ti_next = ti + cutlass.Int64(self.stages)
                                if ti_next < n_tiles:
                                    r0_n = s + ti_next * cutlass.Int64(self.bt) + cutlass.Int64(row_sub)
                                    for k in cutlass.range_constexpr(self.bt // 2):
                                        _cp_async_cg_256(
                                            cur_slot + cp_smem_off + cutlass.Uint32(k * 1024),
                                            cp_gmem_base + (r0_n + cutlass.Int64(k * 2)) * row_bytes,
                                        )
                                _cp_async_commit()

                                ti = ti + cutlass.Int64(1)
                                st_idx = st_idx + cutlass.Int32(1)
                                if st_idx == cutlass.Int32(self.stages):
                                    st_idx = cutlass.Int32(0)

                            _cp_async_wait_group(0)
                            cute.arch.sync_threads()
                            s = s + n_tiles * cutlass.Int64(self.bt)

                        loop_end = seg_end + cutlass.Int64(3)
                        while s < loop_end:
                            xl, xh = cutlass.Float32(0.0), cutlass.Float32(0.0)
                            dzl, dzh = cutlass.Float32(0.0), cutlass.Float32(0.0)
                            if s < eos:
                                xl, xh = _unpack_bf16x2(_ld_global_u32(x_my_base + s * row_bytes))
                                dyl, dyh = _unpack_bf16x2(_ld_global_u32(dy_my_base + s * row_bytes))
                                if cutlass.const_expr(self.silu_act):
                                    zl, zh = cute.arch.fma_packed_f32x2(
                                        src_a=(xm3l, xm3h), src_b=(w0l, w0h), src_c=(bl, bh)
                                    )
                                    zl, zh = cute.arch.fma_packed_f32x2(
                                        src_a=(xm2l, xm2h), src_b=(w1l, w1h), src_c=(zl, zh)
                                    )
                                    zl, zh = cute.arch.fma_packed_f32x2(
                                        src_a=(xm1l, xm1h), src_b=(w2l, w2h), src_c=(zl, zh)
                                    )
                                    zl, zh = cute.arch.fma_packed_f32x2(
                                        src_a=(xl, xh), src_b=(w3l, w3h), src_c=(zl, zh)
                                    )
                                    dzl, dzh = _fast_silu_bwd_f32x2(zl, zh, dyl, dyh)
                                else:
                                    dzl, dzh = dyl, dyh
                            if s < seg_end:
                                dw0l, dw0h = cute.arch.fma_packed_f32x2(
                                    src_a=(dzl, dzh), src_b=(xm3l, xm3h), src_c=(dw0l, dw0h)
                                )
                                dw1l, dw1h = cute.arch.fma_packed_f32x2(
                                    src_a=(dzl, dzh), src_b=(xm2l, xm2h), src_c=(dw1l, dw1h)
                                )
                                dw2l, dw2h = cute.arch.fma_packed_f32x2(
                                    src_a=(dzl, dzh), src_b=(xm1l, xm1h), src_c=(dw2l, dw2h)
                                )
                                dw3l, dw3h = cute.arch.fma_packed_f32x2(
                                    src_a=(dzl, dzh), src_b=(xl, xh), src_c=(dw3l, dw3h)
                                )
                                if cutlass.const_expr(self.has_bias):
                                    dbl, dbh = cute.arch.add_packed_f32x2(
                                        src_a=(dbl, dbh), src_b=(dzl, dzh)
                                    )
                            outl, outh = cute.arch.fma_packed_f32x2(
                                src_a=(w0l, w0h), src_b=(dzl, dzh), src_c=(dxm3l, dxm3h)
                            )
                            if s >= seg_start + cutlass.Int64(3):
                                _st_global_cs_u32(
                                    dx_my_base + (s - cutlass.Int64(3)) * row_bytes,
                                    _pack_bf16x2(outl, outh),
                                )
                            dxm3l, dxm3h = cute.arch.fma_packed_f32x2(
                                src_a=(w1l, w1h), src_b=(dzl, dzh), src_c=(dxm2l, dxm2h)
                            )
                            dxm2l, dxm2h = cute.arch.fma_packed_f32x2(
                                src_a=(w2l, w2h), src_b=(dzl, dzh), src_c=(dxm1l, dxm1h)
                            )
                            dxm1l, dxm1h = cute.arch.mul_packed_f32x2(
                                src_a=(w3l, w3h), src_b=(dzl, dzh)
                            )
                            xm3l, xm3h = xm2l, xm2h
                            xm2l, xm2h = xm1l, xm1h
                            xm1l, xm1h = xl, xh
                            s = s + cutlass.Int64(1)

                    seg_start = seg_end
                    if seg_start < t1:
                        if seq_idx + cutlass.Int32(1) < num_seqs:
                            seq_idx = seq_idx + cutlass.Int32(1)
                            bos = cutlass.Int64(
                                _ld_global_i32(cu_base + cutlass.Int64(seq_idx) * cutlass.Int64(4))
                            )
                            eos = cutlass.Int64(
                                _ld_global_i32(
                                    cu_base + cutlass.Int64(seq_idx + cutlass.Int32(1)) * cutlass.Int64(4)
                                )
                            )
                        else:
                            seg_start = t1

            d_f32_bytes = D64 * cutlass.Int64(4)
            my_f32_off = my_col_elem * cutlass.Int64(4)
            dw_p_base = (
                mDwPart.iterator.toint() + cutlass.Int64(i_t) * cutlass.Int64(4) * d_f32_bytes + my_f32_off
            )
            _st_global_v2_f32(dw_p_base, dw0l, dw0h)
            _st_global_v2_f32(dw_p_base + d_f32_bytes, dw1l, dw1h)
            _st_global_v2_f32(dw_p_base + cutlass.Int64(2) * d_f32_bytes, dw2l, dw2h)
            _st_global_v2_f32(dw_p_base + cutlass.Int64(3) * d_f32_bytes, dw3l, dw3h)
            if cutlass.const_expr(self.has_bias):
                _st_global_v2_f32(
                    mDbPart.iterator.toint() + cutlass.Int64(i_t) * d_f32_bytes + my_f32_off, dbl, dbh
                )
            cute.arch.griddepcontrol_launch_dependents()

        @cute.kernel
        def stage2_kernel(self, mDwPart, mDbPart, mDW, mDB, D64, num_t):
            cute.arch.griddepcontrol_wait()
            tidx, _, _ = cute.arch.thread_idx()
            i_blk, _, _ = cute.arch.block_idx()
            lane = tidx & cutlass.Int32(15)
            grp = tidx >> cutlass.Int32(4)
            my_col = cutlass.Int64(i_blk) * cutlass.Int64(64) + cutlass.Int64(lane * cutlass.Int32(4))
            d_f32_bytes = D64 * cutlass.Int64(4)
            my_f32_off = my_col * cutlass.Int64(4)
            p_base = mDwPart.iterator.toint() + my_f32_off
            pb_base = mDbPart.iterator.toint() + my_f32_off

            a00 = a01 = a02 = a03 = cutlass.Float32(0.0)
            a10 = a11 = a12 = a13 = cutlass.Float32(0.0)
            a20 = a21 = a22 = a23 = cutlass.Float32(0.0)
            a30 = a31 = a32 = a33 = cutlass.Float32(0.0)
            ab0 = ab1 = ab2 = ab3 = cutlass.Float32(0.0)

            k = grp
            while k < num_t:
                row_p = p_base + cutlass.Int64(k) * cutlass.Int64(4) * d_f32_bytes
                v0, v1, v2, v3 = _ld_global_v4_f32(row_p)
                a00, a01 = cute.arch.add_packed_f32x2(src_a=(a00, a01), src_b=(v0, v1))
                a02, a03 = cute.arch.add_packed_f32x2(src_a=(a02, a03), src_b=(v2, v3))
                v0, v1, v2, v3 = _ld_global_v4_f32(row_p + d_f32_bytes)
                a10, a11 = cute.arch.add_packed_f32x2(src_a=(a10, a11), src_b=(v0, v1))
                a12, a13 = cute.arch.add_packed_f32x2(src_a=(a12, a13), src_b=(v2, v3))
                v0, v1, v2, v3 = _ld_global_v4_f32(row_p + cutlass.Int64(2) * d_f32_bytes)
                a20, a21 = cute.arch.add_packed_f32x2(src_a=(a20, a21), src_b=(v0, v1))
                a22, a23 = cute.arch.add_packed_f32x2(src_a=(a22, a23), src_b=(v2, v3))
                v0, v1, v2, v3 = _ld_global_v4_f32(row_p + cutlass.Int64(3) * d_f32_bytes)
                a30, a31 = cute.arch.add_packed_f32x2(src_a=(a30, a31), src_b=(v0, v1))
                a32, a33 = cute.arch.add_packed_f32x2(src_a=(a32, a33), src_b=(v2, v3))
                if cutlass.const_expr(self.has_bias):
                    v0, v1, v2, v3 = _ld_global_v4_f32(pb_base + cutlass.Int64(k) * d_f32_bytes)
                    ab0, ab1 = cute.arch.add_packed_f32x2(src_a=(ab0, ab1), src_b=(v0, v1))
                    ab2, ab3 = cute.arch.add_packed_f32x2(src_a=(ab2, ab3), src_b=(v2, v3))
                k = k + cutlass.Int32(4)

            smem_red = cute.arch.alloc_smem(cutlass.Float32, 4 * 5 * 64, alignment=128)
            base_idx = grp * cutlass.Int32(320) + lane * cutlass.Int32(4)
            for ci, (t0v, t1v, t2v, t3v) in enumerate(
                (
                    (a00, a01, a02, a03),
                    (a10, a11, a12, a13),
                    (a20, a21, a22, a23),
                    (a30, a31, a32, a33),
                    (ab0, ab1, ab2, ab3),
                )
            ):
                smem_red[base_idx + cutlass.Int32(ci * 64 + 0)] = t0v
                smem_red[base_idx + cutlass.Int32(ci * 64 + 1)] = t1v
                smem_red[base_idx + cutlass.Int32(ci * 64 + 2)] = t2v
                smem_red[base_idx + cutlass.Int32(ci * 64 + 3)] = t3v
            cute.arch.sync_threads()

            ch_in_cta = tidx
            out_col = cutlass.Int64(i_blk) * cutlass.Int64(64) + cutlass.Int64(ch_in_cta)
            s0 = (
                smem_red[cutlass.Int32(0 * 320 + 0 * 64) + ch_in_cta]
                + smem_red[cutlass.Int32(1 * 320 + 0 * 64) + ch_in_cta]
            ) + (
                smem_red[cutlass.Int32(2 * 320 + 0 * 64) + ch_in_cta]
                + smem_red[cutlass.Int32(3 * 320 + 0 * 64) + ch_in_cta]
            )
            s1 = (
                smem_red[cutlass.Int32(0 * 320 + 1 * 64) + ch_in_cta]
                + smem_red[cutlass.Int32(1 * 320 + 1 * 64) + ch_in_cta]
            ) + (
                smem_red[cutlass.Int32(2 * 320 + 1 * 64) + ch_in_cta]
                + smem_red[cutlass.Int32(3 * 320 + 1 * 64) + ch_in_cta]
            )
            s2 = (
                smem_red[cutlass.Int32(0 * 320 + 2 * 64) + ch_in_cta]
                + smem_red[cutlass.Int32(1 * 320 + 2 * 64) + ch_in_cta]
            ) + (
                smem_red[cutlass.Int32(2 * 320 + 2 * 64) + ch_in_cta]
                + smem_red[cutlass.Int32(3 * 320 + 2 * 64) + ch_in_cta]
            )
            s3 = (
                smem_red[cutlass.Int32(0 * 320 + 3 * 64) + ch_in_cta]
                + smem_red[cutlass.Int32(1 * 320 + 3 * 64) + ch_in_cta]
            ) + (
                smem_red[cutlass.Int32(2 * 320 + 3 * 64) + ch_in_cta]
                + smem_red[cutlass.Int32(3 * 320 + 3 * 64) + ch_in_cta]
            )
            if cutlass.const_expr(self.out_fp32):
                _st_global_cs_v4_f32(mDW.iterator.toint() + out_col * cutlass.Int64(16), s0, s1, s2, s3)
            else:
                _st_global_cs_v2_u32(
                    mDW.iterator.toint() + out_col * cutlass.Int64(8),
                    _pack_bf16x2(s0, s1),
                    _pack_bf16x2(s2, s3),
                )
            if cutlass.const_expr(self.has_bias):
                sb = (
                    smem_red[cutlass.Int32(0 * 320 + 4 * 64) + ch_in_cta]
                    + smem_red[cutlass.Int32(1 * 320 + 4 * 64) + ch_in_cta]
                ) + (
                    smem_red[cutlass.Int32(2 * 320 + 4 * 64) + ch_in_cta]
                    + smem_red[cutlass.Int32(3 * 320 + 4 * 64) + ch_in_cta]
                )
                if cutlass.const_expr(self.out_fp32):
                    mDB[out_col] = sb
                else:
                    mDB[out_col] = cutlass.BFloat16(sb)

    return Sm100Conv1dFwdCute, Sm100Conv1dBwd2ChBatch


def _get_cute_classes() -> tuple[Any, Any]:
    if _CUTE_CLASSES_HOLDER[0] is None:
        _CUTE_CLASSES_HOLDER[0] = _build_cute_classes()
    return _CUTE_CLASSES_HOLDER[0]


def _get_fwd_runner(has_bias: bool, silu_act: bool) -> Any:
    key = (bool(has_bias), bool(silu_act))
    runner = _FWD_RUNNER_CACHE.get(key)
    if runner is not None:
        return runner
    with _COMPILE_LOCK:
        runner = _FWD_RUNNER_CACHE.get(key)
        if runner is not None:
            return runner

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            fwd_cls, _ = _get_cute_classes()
            bf16 = cutlass.BFloat16
            i32 = cutlass.Int32
            t_sym = cute.sym_int()
            d_sym = cute.sym_int(divisibility=8)
            n_sym = cute.sym_int()
            mX = cute.runtime.make_fake_tensor(bf16, (t_sym, d_sym), stride=(d_sym, 1), assumed_align=16)
            mW = cute.runtime.make_fake_tensor(bf16, (d_sym, 4), stride=(4, 1), assumed_align=16)
            mB = cute.runtime.make_fake_tensor(bf16, (d_sym,), stride=(1,), assumed_align=16)
            mCu = cute.runtime.make_fake_tensor(i32, (n_sym,), stride=(1,), assumed_align=4)
            mO = cute.runtime.make_fake_tensor(bf16, (t_sym, d_sym), stride=(d_sym, 1), assumed_align=16)
            obj = fwd_cls(has_bias=has_bias, silu_act=silu_act)
            return cute.compile(
                obj,
                mX,
                mW,
                mB,
                mCu,
                mO,
                cutlass.Int64(64),
                cutlass.Int64(256),
                cutlass.Int64(64),
                cutlass.Int32(1),
                cutlass.Int32(1),
                cutlass.Int32(1),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )

        common_dir = Path(__file__).resolve().parents[1] / "common"
        runner = load_or_compile_cute_aot(
            key_parts=("sm100_gdn_causal_conv1d_fwd_v1", *key),
            source_files=(Path(__file__), common_dir / "cute_ptx_mem.py"),
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _FWD_RUNNER_CACHE[key] = runner
        return runner


def _get_bwd_runner(has_bias: bool, silu_act: bool, out_fp32: bool) -> Any:
    key = (bool(has_bias), bool(silu_act), bool(out_fp32))
    runner = _BWD_RUNNER_CACHE.get(key)
    if runner is not None:
        return runner
    with _COMPILE_LOCK:
        runner = _BWD_RUNNER_CACHE.get(key)
        if runner is not None:
            return runner

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            _, bwd_cls = _get_cute_classes()
            bf16 = cutlass.BFloat16
            f32 = cutlass.Float32
            i32 = cutlass.Int32
            out_ty = f32 if out_fp32 else bf16
            t_sym = cute.sym_int()
            d_sym = cute.sym_int(divisibility=8)
            n_sym = cute.sym_int()
            nt_sym = cute.sym_int()
            d4_sym = cute.sym_int(divisibility=32)
            obj = bwd_cls(has_bias=has_bias, silu_act=silu_act, out_fp32=out_fp32)
            return cute.compile(
                obj,
                cute.runtime.make_fake_tensor(bf16, (t_sym, d_sym), stride=(d_sym, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(bf16, (t_sym, d_sym), stride=(d_sym, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(bf16, (d_sym, 4), stride=(4, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(bf16, (d_sym,), stride=(1,), assumed_align=16),
                cute.runtime.make_fake_tensor(i32, (n_sym,), stride=(1,), assumed_align=4),
                cute.runtime.make_fake_tensor(bf16, (t_sym, d_sym), stride=(d_sym, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(
                    f32, (nt_sym, 4, d_sym), stride=(d4_sym, d_sym, 1), assumed_align=16
                ),
                cute.runtime.make_fake_tensor(f32, (nt_sym, d_sym), stride=(d_sym, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(out_ty, (d_sym, 4), stride=(4, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(out_ty, (d_sym,), stride=(1,), assumed_align=16),
                cutlass.Int64(64),
                cutlass.Int64(256),
                cutlass.Int64(32),
                cutlass.Int32(1),
                cutlass.Int32(1),
                cutlass.Int32(2),
                cutlass.Int32(4),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )

        common_dir = Path(__file__).resolve().parents[1] / "common"
        runner = load_or_compile_cute_aot(
            key_parts=("sm100_gdn_causal_conv1d_bwd_v1", *key),
            source_files=(
                Path(__file__),
                common_dir / "cute_ptx_math.py",
                common_dir / "cute_ptx_mem.py",
            ),
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _BWD_RUNNER_CACHE[key] = runner
        return runner


def _choose_fwd_chunk_t(T: int, num_d: int, num_sms: int) -> int:
    if T >= 32768:
        return 128
    if T >= 4096:
        return 64
    target_nt = max(1, (num_sms * 4 + num_d - 1) // num_d)
    return max(16, (T + target_nt - 1) // target_nt)


def _choose_bwd_num_t(T: int, num_d: int, num_sms: int) -> int:
    min_tok_per_cta = 64
    max_nt = max(1, (T + min_tok_per_cta - 1) // min_tok_per_cta)
    target_ctas = num_sms * 8
    nt_unit = num_sms // math.gcd(num_d, num_sms)
    if num_d * nt_unit <= target_ctas * 2 and nt_unit <= max_nt:
        k = max(1, (target_ctas + num_d * nt_unit - 1) // (num_d * nt_unit))
        limit = min(max_nt, num_sms)
        while k > 1 and k * nt_unit > limit:
            k -= 1
        return k * nt_unit
    return min(max_nt, max(1, (target_ctas + num_d - 1) // num_d), num_sms)


@triton.jit
def _triton_fast_sigmoid(z):
    return tl.inline_asm_elementwise(
        asm="""{
            .reg .f32 e, x, d;
            mul.rn.f32 e, $1, 0fBFB8AA3B;
            ex2.approx.ftz.f32 x, e;
            add.rn.f32 d, x, 0f3F800000;
            rcp.approx.ftz.f32 $0, d;
        }""",
        constraints="=f,f",
        args=[z],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit(do_not_specialize=("T", "D", "chunk_t", "num_seqs"))
def _sm100_conv1d_bwd_triton_stage1(
    x_ptr,
    dy_ptr,
    w_ptr,
    b_ptr,
    cu_ptr,
    dx_ptr,
    dw_part_ptr,
    db_part_ptr,
    T,
    D,
    chunk_t,
    num_seqs,
    BD: tl.constexpr,
    W: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU_ACT: tl.constexpr,
):
    i_d = tl.program_id(0).to(tl.int64)
    i_t = tl.program_id(1).to(tl.int64)

    z64 = tl.zeros([], dtype=tl.int64)
    T64 = z64 + T
    D64 = z64 + D
    ct64 = z64 + chunk_t
    num_seqs_i32 = tl.zeros([], dtype=tl.int32) + num_seqs
    t0 = i_t * ct64

    offs_d = i_d * BD + tl.arange(0, BD).to(tl.int64)
    mask_d = offs_d < D64

    dw0 = tl.zeros([BD], dtype=tl.float32)
    dw1 = tl.zeros([BD], dtype=tl.float32)
    dw2 = tl.zeros([BD], dtype=tl.float32)
    dw3 = tl.zeros([BD], dtype=tl.float32)
    db = tl.zeros([BD], dtype=tl.float32)

    if t0 < T64:
        t1 = tl.minimum(t0 + ct64, T64)
        W64 = tl.full([], W, tl.int64)
        w0 = tl.load(w_ptr + offs_d * W64 + 0, mask=mask_d, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + offs_d * W64 + 1, mask=mask_d, other=0.0).to(tl.float32)
        w2 = (
            tl.load(w_ptr + offs_d * W64 + 2, mask=mask_d, other=0.0).to(tl.float32)
            if W >= 3
            else tl.zeros([BD], dtype=tl.float32)
        )
        w3 = (
            tl.load(w_ptr + offs_d * W64 + 3, mask=mask_d, other=0.0).to(tl.float32)
            if W >= 4
            else tl.zeros([BD], dtype=tl.float32)
        )
        if HAS_BIAS:
            bv = tl.load(b_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        else:
            bv = tl.zeros([BD], dtype=tl.float32)

        lo = tl.zeros([], dtype=tl.int32)
        hi = num_seqs_i32
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            v = tl.load(cu_ptr + mid.to(tl.int64)).to(tl.int64)
            if v <= t0:
                lo = mid
            else:
                hi = mid
        seq_idx = lo
        bos = tl.load(cu_ptr + seq_idx.to(tl.int64)).to(tl.int64)
        eos = tl.load(cu_ptr + (seq_idx + 1).to(tl.int64)).to(tl.int64)

        seg_start = t0
        while seg_start < t1:
            seg_end = tl.minimum(eos, t1)
            if seg_end > seg_start:
                xm3 = tl.zeros([BD], dtype=tl.float32)
                xm2 = tl.zeros([BD], dtype=tl.float32)
                xm1 = tl.zeros([BD], dtype=tl.float32)
                if W == 4:
                    if seg_start - 3 >= bos:
                        xm3 = tl.load(x_ptr + (seg_start - 3) * D64 + offs_d, mask=mask_d, other=0.0).to(
                            tl.float32
                        )
                    if seg_start - 2 >= bos:
                        xm2 = tl.load(x_ptr + (seg_start - 2) * D64 + offs_d, mask=mask_d, other=0.0).to(
                            tl.float32
                        )
                    if seg_start - 1 >= bos:
                        xm1 = tl.load(x_ptr + (seg_start - 1) * D64 + offs_d, mask=mask_d, other=0.0).to(
                            tl.float32
                        )
                elif W == 3:
                    if seg_start - 2 >= bos:
                        xm2 = tl.load(x_ptr + (seg_start - 2) * D64 + offs_d, mask=mask_d, other=0.0).to(
                            tl.float32
                        )
                    if seg_start - 1 >= bos:
                        xm1 = tl.load(x_ptr + (seg_start - 1) * D64 + offs_d, mask=mask_d, other=0.0).to(
                            tl.float32
                        )
                else:
                    if seg_start - 1 >= bos:
                        xm1 = tl.load(x_ptr + (seg_start - 1) * D64 + offs_d, mask=mask_d, other=0.0).to(
                            tl.float32
                        )

                dxm3 = tl.zeros([BD], dtype=tl.float32)
                dxm2 = tl.zeros([BD], dtype=tl.float32)
                dxm1 = tl.zeros([BD], dtype=tl.float32)

                lag = W - 1
                s = seg_start
                loop_end = seg_end + lag
                while s < loop_end:
                    if s < eos:
                        xv = tl.load(x_ptr + s * D64 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                        dyv = tl.load(dy_ptr + s * D64 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                        if SILU_ACT:
                            if W == 4:
                                z = bv + w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * xv
                            elif W == 3:
                                z = bv + w0 * xm2 + w1 * xm1 + w2 * xv
                            else:
                                z = bv + w0 * xm1 + w1 * xv
                            sig = _triton_fast_sigmoid(z)
                            dz = dyv * sig * (1.0 + z * (1.0 - sig))
                        else:
                            dz = dyv
                    else:
                        xv = tl.zeros([BD], dtype=tl.float32)
                        dz = tl.zeros([BD], dtype=tl.float32)

                    if s < seg_end:
                        if W == 4:
                            dw0 += dz * xm3
                            dw1 += dz * xm2
                            dw2 += dz * xm1
                            dw3 += dz * xv
                        elif W == 3:
                            dw0 += dz * xm2
                            dw1 += dz * xm1
                            dw2 += dz * xv
                        else:
                            dw0 += dz * xm1
                            dw1 += dz * xv
                        if HAS_BIAS:
                            db += dz

                    if W == 4:
                        dx_out = dxm3 + w0 * dz
                        if s >= seg_start + 3:
                            tl.store(
                                dx_ptr + (s - 3) * D64 + offs_d,
                                dx_out.to(dx_ptr.dtype.element_ty),
                                mask=mask_d,
                            )
                        dxm3 = dxm2 + w1 * dz
                        dxm2 = dxm1 + w2 * dz
                        dxm1 = w3 * dz
                        xm3 = xm2
                        xm2 = xm1
                        xm1 = xv
                    elif W == 3:
                        dx_out = dxm2 + w0 * dz
                        if s >= seg_start + 2:
                            tl.store(
                                dx_ptr + (s - 2) * D64 + offs_d,
                                dx_out.to(dx_ptr.dtype.element_ty),
                                mask=mask_d,
                            )
                        dxm2 = dxm1 + w1 * dz
                        dxm1 = w2 * dz
                        xm2 = xm1
                        xm1 = xv
                    else:
                        dx_out = dxm1 + w0 * dz
                        if s >= seg_start + 1:
                            tl.store(
                                dx_ptr + (s - 1) * D64 + offs_d,
                                dx_out.to(dx_ptr.dtype.element_ty),
                                mask=mask_d,
                            )
                        dxm1 = w1 * dz
                        xm1 = xv

                    s += 1

            seg_start = seg_end
            if seg_start < t1:
                if seq_idx + 1 < num_seqs_i32:
                    seq_idx += 1
                    bos = tl.load(cu_ptr + seq_idx.to(tl.int64)).to(tl.int64)
                    eos = tl.load(cu_ptr + (seq_idx + 1).to(tl.int64)).to(tl.int64)
                else:
                    seg_start = t1

    W64 = tl.full([], W, tl.int64)
    p_base = i_t * W64 * D64 + offs_d
    tl.store(dw_part_ptr + p_base + 0 * D64, dw0, mask=mask_d)
    tl.store(dw_part_ptr + p_base + 1 * D64, dw1, mask=mask_d)
    if W >= 3:
        tl.store(dw_part_ptr + p_base + 2 * D64, dw2, mask=mask_d)
    if W >= 4:
        tl.store(dw_part_ptr + p_base + 3 * D64, dw3, mask=mask_d)
    if HAS_BIAS:
        tl.store(db_part_ptr + i_t * D64 + offs_d, db, mask=mask_d)


@triton.jit(do_not_specialize=("D", "num_t"))
def _sm100_conv1d_bwd_triton_stage2(
    dw_part_ptr,
    db_part_ptr,
    dw_ptr,
    db_ptr,
    D,
    num_t,
    BD: tl.constexpr,
    W: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    i_d = tl.program_id(0).to(tl.int64)
    z64 = tl.zeros([], dtype=tl.int64)
    D64 = z64 + D
    W64 = tl.full([], W, tl.int64)
    offs_d = i_d * BD + tl.arange(0, BD).to(tl.int64)
    mask_d = offs_d < D64

    a0 = tl.zeros([BD], dtype=tl.float32)
    a1 = tl.zeros([BD], dtype=tl.float32)
    a2 = tl.zeros([BD], dtype=tl.float32)
    a3 = tl.zeros([BD], dtype=tl.float32)
    ab = tl.zeros([BD], dtype=tl.float32)

    k = tl.zeros([], dtype=tl.int64)
    nt64 = z64 + num_t
    while k < nt64:
        base = k * W64 * D64 + offs_d
        a0 += tl.load(dw_part_ptr + base + 0 * D64, mask=mask_d, other=0.0)
        a1 += tl.load(dw_part_ptr + base + 1 * D64, mask=mask_d, other=0.0)
        if W >= 3:
            a2 += tl.load(dw_part_ptr + base + 2 * D64, mask=mask_d, other=0.0)
        if W >= 4:
            a3 += tl.load(dw_part_ptr + base + 3 * D64, mask=mask_d, other=0.0)
        if HAS_BIAS:
            ab += tl.load(db_part_ptr + k * D64 + offs_d, mask=mask_d, other=0.0)
        k += 1

    tl.store(dw_ptr + offs_d * W64 + 0, a0.to(dw_ptr.dtype.element_ty), mask=mask_d)
    tl.store(dw_ptr + offs_d * W64 + 1, a1.to(dw_ptr.dtype.element_ty), mask=mask_d)
    if W >= 3:
        tl.store(dw_ptr + offs_d * W64 + 2, a2.to(dw_ptr.dtype.element_ty), mask=mask_d)
    if W >= 4:
        tl.store(dw_ptr + offs_d * W64 + 3, a3.to(dw_ptr.dtype.element_ty), mask=mask_d)
    if HAS_BIAS:
        tl.store(db_ptr + offs_d, ab.to(db_ptr.dtype.element_ty), mask=mask_d)


def sm100_causal_conv1d_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    cu_seqlens: torch.Tensor | None,
    activation: str | None = "silu",
) -> torch.Tensor | None:
    """SM100 exact 0-ULP BF16 varlen causal_conv1d forward (`x [T, D] -> y [T, D]`).

    Returns ``None`` if the inputs are ineligible for the SM100 0-ULP CuTe path, so the caller
    falls back transparently to vLLM's ``causal_conv1d_fn``.
    """
    if not (x.is_cuda and is_sm100(x.device)):
        return None
    if x.ndim != 2 or weight.ndim != 2 or cu_seqlens is None or cu_seqlens.ndim != 1:
        return None
    if activation not in (None, "silu", "swish"):
        return None
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    if bias is not None and (bias.ndim != 1 or bias.dtype != torch.bfloat16):
        return None
    T, D = x.shape
    Dw, W = weight.shape
    num_seqs = int(cu_seqlens.numel()) - 1
    if T <= 0 or Dw != D or W != 4 or D < 256 or (D % 256) != 0 or num_seqs <= 0:
        return None
    if bias is not None and bias.shape[0] != D:
        return None

    torch.cuda.set_device(x.device)
    with torch.no_grad():
        x_c = x.contiguous()
        w_c = weight.contiguous()
        has_bias = bias is not None
        b_c = bias.contiguous() if has_bias else x_c[0]
        if (x_c.data_ptr() % 16) != 0 or (w_c.data_ptr() % 16) != 0 or (b_c.data_ptr() % 16) != 0:
            return None
        cu_i32 = (
            cu_seqlens.contiguous()
            if cu_seqlens.dtype == torch.int32
            else cu_seqlens.to(torch.int32).contiguous()
        )
        out = torch.empty_like(x_c)
        num_d = D // 256
        num_sms = sm_count(x_c.device)
        chunk_t = _choose_fwd_chunk_t(T, num_d, num_sms)
        num_t = (T + chunk_t - 1) // chunk_t
        runner = _get_fwd_runner(has_bias=has_bias, silu_act=(activation is not None))
        runner(x_c, w_c, b_c, cu_i32, out, T, D, chunk_t, num_seqs, num_d, num_t)
        return out


def sm100_causal_conv1d_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    cu_seqlens: torch.Tensor | None,
    activation: str | None = "silu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
    """SM100 fused sliding-window causal_conv1d backward (`(dx, dw, db)` or ``None`` fallback)."""
    if activation not in (None, "silu", "swish"):
        raise ValueError(f"unsupported convolution activation {activation!r}")
    if not (x.is_cuda and is_sm100(x.device)):
        return None
    if x.ndim != 2 or dy.ndim != 2 or x.shape != dy.shape or weight.ndim != 2:
        return None
    if cu_seqlens is None or cu_seqlens.ndim != 1 or int(cu_seqlens.numel()) < 2:
        return None
    if x.dtype != torch.bfloat16 or dy.dtype != torch.bfloat16:
        return None
    T, D = x.shape
    Dw, W = weight.shape
    if Dw != D or W not in (2, 3, 4) or D <= 0:
        return None
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != D):
        return None
    if T == 0:
        return (
            x.new_empty((0, D)),
            torch.zeros_like(weight),
            torch.zeros_like(bias) if bias is not None else None,
        )

    torch.cuda.set_device(x.device)
    has_bias = bias is not None
    silu_act = activation is not None
    num_seqs = int(cu_seqlens.numel()) - 1
    x_c = x.contiguous()
    dy_c = dy.contiguous()
    w_c = weight.to(x_c.dtype).contiguous()
    b_c = bias.to(x_c.dtype).contiguous() if has_bias else x_c[0]
    cu_i32 = (
        cu_seqlens.contiguous()
        if cu_seqlens.dtype == torch.int32
        else cu_seqlens.to(torch.int32).contiguous()
    )
    dx = torch.empty_like(x_c)
    num_sms = sm_count(x_c.device)

    use_cute = (
        W == 4
        and D >= 256
        and (D % 256) == 0
        and (x_c.data_ptr() % 16) == 0
        and (dy_c.data_ptr() % 16) == 0
        and (w_c.data_ptr() % 16) == 0
        and (b_c.data_ptr() % 16) == 0
    )
    if use_cute:
        num_d = D // 256
        nt = _choose_bwd_num_t(T, num_d, num_sms)
        chunk_t = (T + nt - 1) // nt
        nt_eff = (T + chunk_t - 1) // chunk_t

        dw_part = torch.empty((nt_eff, 4, D), device=x_c.device, dtype=torch.float32)
        db_part = (
            torch.empty((nt_eff, D), device=x_c.device, dtype=torch.float32)
            if has_bias
            else dw_part.view(-1)[: nt_eff * D].view(nt_eff, D)
        )
        out_fp32 = weight.dtype == torch.float32 or (has_bias and bias.dtype == torch.float32)
        out_dtype = torch.float32 if out_fp32 else torch.bfloat16
        dw_out = torch.empty((D, 4), device=x_c.device, dtype=out_dtype)
        db_out = (
            torch.empty((D,), device=x_c.device, dtype=out_dtype)
            if has_bias
            else dw_out.view(-1)[:D]
        )

        runner = _get_bwd_runner(has_bias=has_bias, silu_act=silu_act, out_fp32=out_fp32)
        runner(
            x_c,
            dy_c,
            w_c,
            b_c,
            cu_i32,
            dx,
            dw_part,
            db_part,
            dw_out,
            db_out,
            T,
            D,
            chunk_t,
            num_seqs,
            num_d,
            nt_eff,
            D // 64,
        )
        dw_final = dw_out if dw_out.dtype == weight.dtype else dw_out.to(weight.dtype)
        if has_bias:
            db_final = db_out if db_out.dtype == bias.dtype else db_out.to(bias.dtype)
        else:
            db_final = None
        return dx, dw_final, db_final

    # Deterministic 64-bit Triton fallback for non-256-divisible D or W in (2, 3).
    bd = 64
    num_d = triton.cdiv(D, bd)
    max_nt = max(1, (T + 63) // 64)
    nt = min(max_nt, max(1, (num_sms * 4 + num_d - 1) // num_d), num_sms)
    chunk_t = (T + nt - 1) // nt
    nt_eff = (T + chunk_t - 1) // chunk_t

    dw_part = torch.empty((nt_eff, W, D), device=x_c.device, dtype=torch.float32)
    db_part = (
        torch.empty((nt_eff, D), device=x_c.device, dtype=torch.float32)
        if has_bias
        else dw_part.view(-1)[: nt_eff * D].view(nt_eff, D)
    )
    dw_out = torch.empty((D, W), device=x_c.device, dtype=weight.dtype)
    db_out = (
        torch.empty((D,), device=x_c.device, dtype=bias.dtype)
        if has_bias
        else x_c[0]
    )

    _sm100_conv1d_bwd_triton_stage1[(num_d, nt_eff)](
        x_c,
        dy_c,
        w_c,
        b_c,
        cu_i32,
        dx,
        dw_part,
        db_part,
        T,
        D,
        chunk_t,
        num_seqs,
        BD=bd,
        W=W,
        HAS_BIAS=has_bias,
        SILU_ACT=silu_act,
        num_warps=4,
    )
    _sm100_conv1d_bwd_triton_stage2[(num_d,)](
        dw_part,
        db_part,
        dw_out,
        db_out,
        D,
        nt_eff,
        BD=bd,
        W=W,
        HAS_BIAS=has_bias,
        num_warps=4,
    )
    return dx, dw_out, (db_out if has_bias else None)


__all__ = [
    "sm100_causal_conv1d_bwd",
    "sm100_causal_conv1d_fwd",
]
