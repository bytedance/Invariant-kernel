# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Canonical CuTe Qwen3.5 MoE forward and its fixed router/scalar gate."""
from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import torch
import triton
import triton.language as tl

from ..common.arch import is_sm100
from ..common.cute_aot_cache import load_or_compile_cute_aot
from ..common.moe.routing import _ordered_topk_kernel as _qwen35_route_kernel
from .linear import qwen35_bf16_linear_forward

QWEN35_MOE_HIDDEN_SIZE = 2048
# Qualified SM100 SwiGLU MoE envelope uses 64-bit row addressing natively across
# dynamic token counts up to 512K-524.8K (524,288 / 524,800) and beyond (no int32 element cap).
QWEN35_MOE_DEFAULT_MAX_TOKENS = 524800
QWEN35_MOE_STRUCTURAL_MAX_TOKENS = 1 << 20

# Calibrated SM100 CuTe schedules:
# (m_max_inclusive, (warps_per_cta, bm, bk, stages, prefetch_shared, epi_batch, streaming_cs))
# Every entry executes sequential K=16 mma.sync.aligned.m16n8k16 BF16->FP32 accumulation,
# exact Triton-matching BF16-rounded sigmoid PTX, and exact ATen non-FTZ BF16 multiply.
_SCALAR_GATE_SM100_SCHEDULE: tuple[
    tuple[int, tuple[int, int, int, int, bool, int, bool]], ...
] = (
    (512, (1, 1, 2048, 1, False, 1, False)),
    (1 << 60, (1, 8, 256, 4, False, 1, False)),
)
_SCALAR_GATE_MUL_SM100_SCHEDULE: tuple[
    tuple[int, tuple[int, int, int, int, bool, int, bool]], ...
] = (
    (512, (5, 1, 2048, 1, True, 1, False)),
    (2048, (5, 2, 2048, 1, True, 1, False)),
    (1 << 60, (8, 8, 512, 2, False, 4, True)),
)

_SCALAR_GATE_COMPILE_LOCK = threading.Lock()
_SCALAR_GATE_COMPILED_RUNNERS: dict[tuple[Any, ...], Any] = {}
_SCALAR_GATE_SM100_CLS: type | None = None


def _select_scalar_gate_sm100_cfg(
    m: int, *, fuse_mul: bool
) -> tuple[int, int, int, int, bool, int, bool]:
    schedule = (
        _SCALAR_GATE_MUL_SM100_SCHEDULE
        if fuse_mul
        else _SCALAR_GATE_SM100_SCHEDULE
    )
    for m_max, cfg in schedule:
        if m <= m_max:
            return cfg
    return schedule[-1][1]


def _build_scalar_gate_sm100_class() -> type:
    """Construct the SM100 0-ULP scalar gate (and fused shared*scalar) CuTe kernel lazily."""
    import cutlass
    import cutlass.cute as cute
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op

    from ..common.cute_ptx_math import (
        ldmatrix_x2_sync as _ldmatrix_x2,
        ldmatrix_x4_sync as _ldmatrix_x4,
        mma_m16n8k16_bf16 as _mma_m16n8k16_bf16_f32,
        syncwarp as _syncwarp,
    )
    from ..common.cute_ptx_mem import (
        cp_async_ca_16 as _cp_async_ca_16,
        cp_async_cg_256 as _cp_async_cg_256,
        cp_async_commit as _cp_async_commit,
        cp_async_wait_group as _cp_async_wait_group,
        ld_global_cs_v4_u32 as _ld_global_cs_v4_u32,
        ld_global_v4_u32 as _ld_global_v4_u32,
        ld_shared_f32 as _ld_shared_f32,
        ld_shared_u32 as _ld_shared_u32,
        st_global_cs_v4_u32 as _st_global_cs_v4_u32,
        st_global_v4_u32 as _st_global_v4_u32,
        st_shared_f32 as _st_shared_f32,
    )

    @dsl_user_op
    def _triton_bf16_sigmoid_from_f32_acc(acc_f32, *, loc=None, ip=None):
        """Bit-exact PTX match for Triton bf16(tl.sigmoid(acc.to(bf16).to(f32)))."""
        struct_ty = llvm.StructType.get_literal(
            [cutlass.BFloat16.mlir_type, cutlass.Float32.mlir_type]
        )
        res = llvm.inline_asm(
            struct_ty,
            [cutlass.Float32(acc_f32).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b16 rs0, rs1;
                .reg .f32 fz, fone, f0, f1, f2, f3, f4, f5;
                mov.f32         fz, 0f00000000;
                mov.f32         fone, 0f3F800000;
                cvt.rn.bf16.f32 rs0, $2;
                cvt.f32.bf16    f0, rs0;
                sub.f32         f1, fz, f0;
                mul.f32         f2, f1, 0f3FB8AA3B;
                ex2.approx.f32  f3, f2;
                add.f32         f4, f3, fone;
                div.full.f32    f5, fone, f4;
                cvt.rn.bf16.f32 rs1, f5;
                mov.b16         $0, rs1;
                cvt.f32.bf16    $1, rs1;
            }""",
            "=h,=f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return (
            cutlass.BFloat16(
                llvm.extractvalue(cutlass.BFloat16.mlir_type, res, [0], loc=loc, ip=ip)
            ),
            cutlass.Float32(
                llvm.extractvalue(cutlass.Float32.mlir_type, res, [1], loc=loc, ip=ip)
            ),
        )

    @dsl_user_op
    def _mul_bf16x2_by_f32_nonftz(packed_u32, sc_f32, *, loc=None, ip=None):
        """Bit-exact ATen non-FTZ BF16 multiply on 2 packed BF16 values."""
        return cutlass.Uint32(
            llvm.inline_asm(
                cutlass.Uint32.mlir_type,
                [
                    cutlass.Uint32(packed_u32).ir_value(loc=loc, ip=ip),
                    cutlass.Float32(sc_f32).ir_value(loc=loc, ip=ip),
                ],
                """{
                    .reg .b16 lo, hi, olo, ohi;
                    .reg .f32 flo, fhi, plo, phi;
                    mov.b32         {lo, hi}, $1;
                    cvt.f32.bf16    flo, lo;
                    cvt.f32.bf16    fhi, hi;
                    mul.rn.f32      plo, flo, $2;
                    mul.rn.f32      phi, fhi, $2;
                    cvt.rn.bf16.f32 olo, plo;
                    cvt.rn.bf16.f32 ohi, phi;
                    mov.b32         $0, {olo, ohi};
                }""",
                "=r,r,f",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    class _Qwen35ScalarGateSm100:
        """SM100 0-ULP scalar gate kernel with optional fused shared*scalar epilogue."""

        def __init__(
            self,
            warps_per_cta: int,
            bm: int,
            bk: int,
            stages: int,
            fuse_mul: bool,
            prefetch_shared: bool = False,
            epi_batch: int = 1,
            streaming_cs: bool = False,
            k_dim: int = QWEN35_MOE_HIDDEN_SIZE,
        ):
            self.warps_per_cta = warps_per_cta
            self.bm = bm
            self.half_m = bm <= 8
            self.compute_warps = 1 if self.half_m else (bm // 16)
            self.threads_per_cta = warps_per_cta * 32
            self.bk = bk
            self.stages = stages
            self.fuse_mul = fuse_mul
            self.prefetch_shared = (
                prefetch_shared
                and fuse_mul
                and (stages == 1)
                and (warps_per_cta > self.compute_warps)
            )
            self.epi_batch = epi_batch
            self.streaming_cs = streaming_cs
            self.k_dim = k_dim
            self.chunks_per_row = bk // 8
            self.full_chunks_per_row = k_dim // 8
            self.x_stage_bytes = self.bm * bk * 2
            self.w_bytes = k_dim * 2
            self.sc_bytes = ((self.bm * 4 + 15) // 16) * 16 if fuse_mul else 0
            self.total_smem_u8 = (
                self.w_bytes + self.stages * self.x_stage_bytes + self.sc_bytes
            )
            self.smem_dtype = cutlass.Uint8

        @cute.jit
        def __call__(self, mX, mW, mSharedOrOut, mOut, stream):
            m = cute.size(mX, mode=[0])
            grid_x = cute.ceil_div(m, self.bm)

            @cute.struct
            class SharedStorage:
                smem_buf: cute.struct.Align[
                    cute.struct.MemRange[self.smem_dtype, self.total_smem_u8], 128
                ]

            self.shared_storage = SharedStorage
            self.kernel(mX, mW, mSharedOrOut, mOut, m).launch(
                grid=(grid_x, 1, 1),
                block=(self.threads_per_cta, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(self, mX, mW, mSharedOrOut, mOut, m):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            warp_id = tidx >> 5
            lane_id = tidx & 31
            group_id = lane_id >> 2
            tid = lane_id & 3

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            smem_base_u32 = cutlass.Uint32(storage.smem_buf.data_ptr().toint())
            w_smem_u32 = smem_base_u32
            x_smem_u32 = smem_base_u32 + cutlass.Uint32(self.w_bytes)
            sc_smem_u32 = x_smem_u32 + cutlass.Uint32(self.stages * self.x_stage_bytes)

            x_gmem_base = mX.iterator.toint()
            w_gmem_base = mW.iterator.toint()
            row_stride_bytes = cutlass.Int64(self.k_dim * 2)
            cta_row_base = cutlass.Int64(bidx) * cutlass.Int64(self.bm)
            m64 = cutlass.Int64(m)
            full_tile = (cta_row_base + cutlass.Int64(self.bm)) <= m64
            x_cta_base = x_gmem_base + cta_row_base * row_stride_bytes

            cute.arch.griddepcontrol_wait()

            # Load full 4 KB scalar-gate weight vector into SMEM.
            w_chunks = self.k_dim // 8
            w_iters = (w_chunks + self.threads_per_cta - 1) // self.threads_per_cta
            w_exact = (w_chunks % self.threads_per_cta) == 0
            for c in cutlass.range_constexpr(w_iters):
                ci = tidx + c * self.threads_per_cta
                if cutlass.const_expr(w_exact) or (ci < w_chunks):
                    _cp_async_ca_16(
                        w_smem_u32 + cutlass.Uint32(ci * 16),
                        w_gmem_base + cutlass.Int64(ci * 16),
                    )

            n_k_tiles = self.k_dim // self.bk
            chunks_per_stage = self.bm * self.chunks_per_row
            iters_per_stage = (
                chunks_per_stage + self.threads_per_cta - 1
            ) // self.threads_per_cta
            stage_exact = (chunks_per_stage % self.threads_per_cta) == 0
            n_preload = min(self.stages - 1, n_k_tiles) if self.stages > 1 else 1

            def _issue_x_stage(stage_smem, k_byte_base):
                if full_tile:
                    for idx_it in cutlass.range_constexpr(iters_per_stage):
                        flat = tidx + idx_it * self.threads_per_cta
                        if cutlass.const_expr(stage_exact) or (flat < chunks_per_stage):
                            row_l = flat // self.chunks_per_row
                            col_c = flat % self.chunks_per_row
                            swiz_c = col_c ^ (row_l & 7)
                            dst = stage_smem + cutlass.Uint32(
                                (row_l * self.chunks_per_row + swiz_c) * 16
                            )
                            src = (
                                x_cta_base
                                + cutlass.Int64(row_l) * row_stride_bytes
                                + k_byte_base
                                + cutlass.Int64(col_c * 16)
                            )
                            _cp_async_cg_256(dst, src)
                else:
                    for idx_it in cutlass.range_constexpr(iters_per_stage):
                        flat = tidx + idx_it * self.threads_per_cta
                        if cutlass.const_expr(stage_exact) or (flat < chunks_per_stage):
                            row_l = flat // self.chunks_per_row
                            col_c = flat % self.chunks_per_row
                            g_row = cta_row_base + cutlass.Int64(row_l)
                            if g_row < m64:
                                swiz_c = col_c ^ (row_l & 7)
                                dst = stage_smem + cutlass.Uint32(
                                    (row_l * self.chunks_per_row + swiz_c) * 16
                                )
                                src = (
                                    x_gmem_base
                                    + g_row * row_stride_bytes
                                    + k_byte_base
                                    + cutlass.Int64(col_c * 16)
                                )
                                _cp_async_cg_256(dst, src)
                _cp_async_commit()

            for st in cutlass.range_constexpr(n_preload):
                _issue_x_stage(
                    x_smem_u32 + cutlass.Uint32(st * self.x_stage_bytes),
                    cutlass.Int64(st * self.bk * 2),
                )

            c0 = cutlass.Float32(0.0)
            c1 = cutlass.Float32(0.0)
            c2 = cutlass.Float32(0.0)
            c3 = cutlass.Float32(0.0)

            if cutlass.const_expr(self.half_m):
                ldm_row = lane_id & (self.bm - 1)
                ldm_col_bit = (lane_id >> 3) & 1
                row_a0 = ldm_row
                warp_row0 = cutlass.Int32(0)
            else:
                ldm_row = lane_id & 15
                ldm_col_bit = (lane_id >> 4) & 1
                warp_row0 = warp_id * 16
                row_a0 = warp_row0 + ldm_row

            zero_u32 = cutlass.Uint32(0)
            k_steps_per_tile = self.bk // 16
            ld_fn = _ld_global_cs_v4_u32 if self.streaming_cs else _ld_global_v4_u32
            st_fn = _st_global_cs_v4_u32 if self.streaming_cs else _st_global_v4_u32

            if cutlass.const_expr(self.prefetch_shared):
                # Decode path: compute warp(s) execute the 128 sequential K=16 MMAs
                # while epilogue warps concurrently prefetch `shared` into registers.
                _cp_async_wait_group(0)
                cute.arch.barrier()

                sh_gmem_base = mSharedOrOut.iterator.toint()
                out_gmem_base = mOut.iterator.toint()
                epi_threads = (self.warps_per_cta - self.compute_warps) * 32
                total_chunks = self.bm * self.full_chunks_per_row
                epi_iters = (total_chunks + epi_threads - 1) // epi_threads
                epi_exact = (total_chunks % epi_threads) == 0

                if warp_id < self.compute_warps:
                    for ks in cutlass.range(k_steps_per_tile, unroll_full=True):
                        w_off0 = cutlass.Uint32(ks * 32 + tid * 4)
                        b0 = _ld_shared_u32(w_smem_u32 + w_off0)
                        b1 = _ld_shared_u32(w_smem_u32 + w_off0 + cutlass.Uint32(16))
                        c_chunk = ks * 2 + ldm_col_bit
                        swiz0 = c_chunk ^ (row_a0 & 7)
                        addr0 = x_smem_u32 + cutlass.Uint32(
                            (row_a0 * self.chunks_per_row + swiz0) * 16
                        )
                        if cutlass.const_expr(self.half_m):
                            a0, a2 = _ldmatrix_x2(addr0)
                            c0, c1, c2, c3 = _mma_m16n8k16_bf16_f32(
                                a0, zero_u32, a2, zero_u32, b0, b1, c0, c1, c2, c3
                            )
                        else:
                            a0, a1, a2, a3 = _ldmatrix_x4(addr0)
                            c0, c1, c2, c3 = _mma_m16n8k16_bf16_f32(
                                a0, a1, a2, a3, b0, b1, c0, c1, c2, c3
                            )
                    if tid == 0:
                        if cutlass.const_expr(self.bm >= 8) or (group_id < self.bm):
                            _, sc0_f32 = _triton_bf16_sigmoid_from_f32_acc(c0)
                            _st_shared_f32(
                                sc_smem_u32
                                + cutlass.Uint32((warp_row0 + group_id) * 4),
                                sc0_f32,
                            )
                        if cutlass.const_expr(not self.half_m):
                            _, sc1_f32 = _triton_bf16_sigmoid_from_f32_acc(c2)
                            _st_shared_f32(
                                sc_smem_u32
                                + cutlass.Uint32((warp_row0 + group_id + 8) * 4),
                                sc1_f32,
                            )
                    cute.arch.barrier()
                else:
                    epi_tid = tidx - self.compute_warps * 32
                    regs = []
                    for it in cutlass.range_constexpr(epi_iters):
                        flat = epi_tid + it * epi_threads
                        row_l = flat // self.full_chunks_per_row
                        col_c = flat % self.full_chunks_per_row
                        g_row = cta_row_base + cutlass.Int64(row_l)
                        v0 = zero_u32
                        v1 = zero_u32
                        v2 = zero_u32
                        v3 = zero_u32
                        if (cutlass.const_expr(epi_exact) or (flat < total_chunks)) and (
                            full_tile or (g_row < m64)
                        ):
                            off = g_row * row_stride_bytes + cutlass.Int64(col_c * 16)
                            v0, v1, v2, v3 = ld_fn(sh_gmem_base + off)
                        regs.append((v0, v1, v2, v3))

                    cute.arch.barrier()

                    for it in cutlass.range_constexpr(epi_iters):
                        flat = epi_tid + it * epi_threads
                        row_l = flat // self.full_chunks_per_row
                        col_c = flat % self.full_chunks_per_row
                        g_row = cta_row_base + cutlass.Int64(row_l)
                        if (cutlass.const_expr(epi_exact) or (flat < total_chunks)) and (
                            full_tile or (g_row < m64)
                        ):
                            sc_f32 = _ld_shared_f32(
                                sc_smem_u32 + cutlass.Uint32(row_l * 4)
                            )
                            v0, v1, v2, v3 = regs[it]
                            o0 = _mul_bf16x2_by_f32_nonftz(v0, sc_f32)
                            o1 = _mul_bf16x2_by_f32_nonftz(v1, sc_f32)
                            o2 = _mul_bf16x2_by_f32_nonftz(v2, sc_f32)
                            o3 = _mul_bf16x2_by_f32_nonftz(v3, sc_f32)
                            off = g_row * row_stride_bytes + cutlass.Int64(col_c * 16)
                            st_fn(out_gmem_base + off, o0, o1, o2, o3)

                cute.arch.griddepcontrol_launch_dependents()
                return

            for kt in cutlass.range_constexpr(n_k_tiles):
                if cutlass.const_expr(self.stages > 1):
                    next_kt = kt + n_preload
                    if cutlass.const_expr(next_kt < n_k_tiles):
                        st_w = next_kt % self.stages
                        _issue_x_stage(
                            x_smem_u32 + cutlass.Uint32(st_w * self.x_stage_bytes),
                            cutlass.Int64(next_kt * self.bk * 2),
                        )
                    rem_inflight = (
                        n_preload if (next_kt < n_k_tiles) else (n_k_tiles - 1 - kt)
                    )
                    _cp_async_wait_group(rem_inflight)
                else:
                    _cp_async_wait_group(0)

                if cutlass.const_expr(self.warps_per_cta == 1):
                    _syncwarp()
                else:
                    cute.arch.barrier()

                st_r = kt % self.stages
                stage_smem_r = x_smem_u32 + cutlass.Uint32(st_r * self.x_stage_bytes)
                w_tile_base = w_smem_u32 + cutlass.Uint32(kt * self.bk * 2)

                if cutlass.const_expr(self.compute_warps == self.warps_per_cta) or (
                    warp_id < self.compute_warps
                ):
                    for ks in cutlass.range(k_steps_per_tile, unroll_full=True):
                        w_off0 = cutlass.Uint32(ks * 32 + tid * 4)
                        b0 = _ld_shared_u32(w_tile_base + w_off0)
                        b1 = _ld_shared_u32(w_tile_base + w_off0 + cutlass.Uint32(16))
                        c_chunk = ks * 2 + ldm_col_bit
                        swiz0 = c_chunk ^ (row_a0 & 7)
                        addr0 = stage_smem_r + cutlass.Uint32(
                            (row_a0 * self.chunks_per_row + swiz0) * 16
                        )
                        if cutlass.const_expr(self.half_m):
                            a0, a2 = _ldmatrix_x2(addr0)
                            c0, c1, c2, c3 = _mma_m16n8k16_bf16_f32(
                                a0, zero_u32, a2, zero_u32, b0, b1, c0, c1, c2, c3
                            )
                        else:
                            a0, a1, a2, a3 = _ldmatrix_x4(addr0)
                            c0, c1, c2, c3 = _mma_m16n8k16_bf16_f32(
                                a0, a1, a2, a3, b0, b1, c0, c1, c2, c3
                            )

                if cutlass.const_expr(self.stages > 1 and kt + 1 < n_k_tiles):
                    if cutlass.const_expr(self.warps_per_cta == 1):
                        _syncwarp()
                    else:
                        cute.arch.barrier()

            if cutlass.const_expr(not self.fuse_mul):
                cute.arch.griddepcontrol_launch_dependents()
                if (
                    cutlass.const_expr(self.compute_warps == self.warps_per_cta)
                    or (warp_id < self.compute_warps)
                ) and (tid == 0):
                    base0 = cta_row_base + cutlass.Int64(warp_row0)
                    if cutlass.const_expr(self.bm >= 8) or (group_id < self.bm):
                        r0 = base0 + cutlass.Int64(group_id)
                        if r0 < m64:
                            sc0_bf16, _ = _triton_bf16_sigmoid_from_f32_acc(c0)
                            mSharedOrOut[r0, 0] = sc0_bf16
                    if cutlass.const_expr(not self.half_m):
                        r1 = base0 + cutlass.Int64(group_id + 8)
                        if r1 < m64:
                            sc1_bf16, _ = _triton_bf16_sigmoid_from_f32_acc(c2)
                            mSharedOrOut[r1, 0] = sc1_bf16
                return

            if (
                cutlass.const_expr(self.compute_warps == self.warps_per_cta)
                or (warp_id < self.compute_warps)
            ) and (tid == 0):
                if cutlass.const_expr(self.bm >= 8) or (group_id < self.bm):
                    _, sc0_f32 = _triton_bf16_sigmoid_from_f32_acc(c0)
                    _st_shared_f32(
                        sc_smem_u32 + cutlass.Uint32((warp_row0 + group_id) * 4),
                        sc0_f32,
                    )
                if cutlass.const_expr(not self.half_m):
                    _, sc1_f32 = _triton_bf16_sigmoid_from_f32_acc(c2)
                    _st_shared_f32(
                        sc_smem_u32 + cutlass.Uint32((warp_row0 + group_id + 8) * 4),
                        sc1_f32,
                    )

            if cutlass.const_expr(self.warps_per_cta == 1):
                _syncwarp()
            else:
                cute.arch.barrier()

            sh_gmem_base = mSharedOrOut.iterator.toint()
            out_gmem_base = mOut.iterator.toint()
            total_chunks = self.bm * self.full_chunks_per_row
            epi_iters = (
                total_chunks + self.threads_per_cta - 1
            ) // self.threads_per_cta
            epi_exact = (total_chunks % self.threads_per_cta) == 0
            batch_sz = self.epi_batch

            if full_tile:
                for base_it in cutlass.range_constexpr(0, epi_iters, batch_sz):
                    buf = []
                    for bi in cutlass.range_constexpr(batch_sz):
                        it = base_it + bi
                        if cutlass.const_expr(it < epi_iters):
                            flat = tidx + it * self.threads_per_cta
                            if cutlass.const_expr(epi_exact) or (flat < total_chunks):
                                row_l = flat // self.full_chunks_per_row
                                col_c = flat % self.full_chunks_per_row
                                g_row = cta_row_base + cutlass.Int64(row_l)
                                off = g_row * row_stride_bytes + cutlass.Int64(
                                    col_c * 16
                                )
                                v0, v1, v2, v3 = ld_fn(sh_gmem_base + off)
                                buf.append((row_l, off, v0, v1, v2, v3))
                    for entry in buf:
                        row_l, off, v0, v1, v2, v3 = entry
                        sc_f32 = _ld_shared_f32(
                            sc_smem_u32 + cutlass.Uint32(row_l * 4)
                        )
                        o0 = _mul_bf16x2_by_f32_nonftz(v0, sc_f32)
                        o1 = _mul_bf16x2_by_f32_nonftz(v1, sc_f32)
                        o2 = _mul_bf16x2_by_f32_nonftz(v2, sc_f32)
                        o3 = _mul_bf16x2_by_f32_nonftz(v3, sc_f32)
                        st_fn(out_gmem_base + off, o0, o1, o2, o3)
            else:
                for it in cutlass.range_constexpr(epi_iters):
                    flat = tidx + it * self.threads_per_cta
                    if cutlass.const_expr(epi_exact) or (flat < total_chunks):
                        row_l = flat // self.full_chunks_per_row
                        col_c = flat % self.full_chunks_per_row
                        g_row = cta_row_base + cutlass.Int64(row_l)
                        if g_row < m64:
                            sc_f32 = _ld_shared_f32(
                                sc_smem_u32 + cutlass.Uint32(row_l * 4)
                            )
                            off = g_row * row_stride_bytes + cutlass.Int64(col_c * 16)
                            v0, v1, v2, v3 = ld_fn(sh_gmem_base + off)
                            o0 = _mul_bf16x2_by_f32_nonftz(v0, sc_f32)
                            o1 = _mul_bf16x2_by_f32_nonftz(v1, sc_f32)
                            o2 = _mul_bf16x2_by_f32_nonftz(v2, sc_f32)
                            o3 = _mul_bf16x2_by_f32_nonftz(v3, sc_f32)
                            st_fn(out_gmem_base + off, o0, o1, o2, o3)

            cute.arch.griddepcontrol_launch_dependents()

    return _Qwen35ScalarGateSm100


def _get_scalar_gate_sm100_runner(
    warps_per_cta: int,
    bm: int,
    bk: int,
    stages: int,
    fuse_mul: bool,
    prefetch_shared: bool,
    epi_batch: int,
    streaming_cs: bool,
    k_dim: int = QWEN35_MOE_HIDDEN_SIZE,
) -> Any:
    key = (
        warps_per_cta,
        bm,
        bk,
        stages,
        fuse_mul,
        prefetch_shared,
        epi_batch,
        streaming_cs,
        k_dim,
    )
    runner = _SCALAR_GATE_COMPILED_RUNNERS.get(key)
    if runner is not None:
        return runner
    with _SCALAR_GATE_COMPILE_LOCK:
        runner = _SCALAR_GATE_COMPILED_RUNNERS.get(key)
        if runner is not None:
            return runner

        def _build() -> Any:
            global _SCALAR_GATE_SM100_CLS
            import cutlass
            import cutlass.cute as cute
            from quack.compile_utils import make_fake_stream, make_fake_tensor

            if _SCALAR_GATE_SM100_CLS is None:
                _SCALAR_GATE_SM100_CLS = _build_scalar_gate_sm100_class()
            bf16 = cutlass.BFloat16
            m_sym = cute.sym_int()
            mX = make_fake_tensor(bf16, (m_sym, k_dim), divisibility=8, leading_dim=1)
            mW = make_fake_tensor(bf16, (1, k_dim), divisibility=8, leading_dim=1)
            if fuse_mul:
                mS = make_fake_tensor(bf16, (m_sym, k_dim), divisibility=8, leading_dim=1)
                mO = make_fake_tensor(bf16, (m_sym, k_dim), divisibility=8, leading_dim=1)
            else:
                mS = make_fake_tensor(bf16, (m_sym, 1), divisibility=1, leading_dim=1)
                mO = make_fake_tensor(bf16, (m_sym, 1), divisibility=1, leading_dim=1)
            obj = _SCALAR_GATE_SM100_CLS(
                warps_per_cta=warps_per_cta,
                bm=bm,
                bk=bk,
                stages=stages,
                fuse_mul=fuse_mul,
                prefetch_shared=prefetch_shared,
                epi_batch=epi_batch,
                streaming_cs=streaming_cs,
                k_dim=k_dim,
            )
            return cute.compile(
                obj, mX, mW, mS, mO, make_fake_stream(), options="--enable-tvm-ffi"
            )

        common_dir = Path(__file__).resolve().parents[1] / "common"
        runner = load_or_compile_cute_aot(
            key_parts=("qwen35_sm100_scalar_gate_v1", *key),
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
        _SCALAR_GATE_COMPILED_RUNNERS[key] = runner
        return runner


def _run_scalar_gate_triton_into(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
) -> None:
    m = int(hidden_states.shape[0])
    if m == 0:
        return
    _qwen35_fused_scalar_gate_kernel[(triton.cdiv(m, 16),)](
        hidden_states,
        weight,
        output,
        m,
        hidden_states.stride(0),
        hidden_states.stride(1),
        weight.stride(1),
        output.stride(0),
        K=QWEN35_MOE_HIDDEN_SIZE,
        BLOCK_M=16,
        BLOCK_N=16,
        BLOCK_K=64,
        num_warps=1,
        num_stages=4,
    )


@triton.jit
def _qwen35_fused_scalar_gate_kernel(
    x_ptr,
    weight_ptr,
    output_ptr,
    M,
    stride_xm,
    stride_xk,
    stride_wk,
    stride_om,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    inner = tl.arange(0, BLOCK_K).to(tl.int64)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)

    for k0 in range(0, K, BLOCK_K):
        k = k0 + inner
        x = tl.load(
            x_ptr + rows[:, None] * stride_xm + k[None, :] * stride_xk,
            mask=(rows[:, None] < M) & (k[None, :] < K),
            other=0.0,
        )
        weight = tl.load(
            weight_ptr + k[:, None] * stride_wk,
            mask=(cols[None, :] == 0) & (k[:, None] < K),
            other=0.0,
        )
        acc += tl.dot(x, weight)

    # Preserve the visible HF Linear -> BF16 -> sigmoid boundary.
    rounded = acc.to(tl.bfloat16).to(tl.float32)
    gate = tl.sigmoid(rounded)
    tl.store(
        output_ptr + rows[:, None] * stride_om + cols[None, :],
        gate,
        mask=(rows[:, None] < M) & (cols[None, :] == 0),
    )


def qwen35_fused_scalar_gate_into(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
) -> None:
    if tuple(hidden_states.shape[1:]) != (QWEN35_MOE_HIDDEN_SIZE,) or hidden_states.ndim != 2:
        raise RuntimeError("expected hidden_states[M, 2048]")
    if tuple(weight.shape) != (1, QWEN35_MOE_HIDDEN_SIZE):
        raise RuntimeError("expected shared gate weight[1, 2048]")
    if tuple(output.shape) != (hidden_states.shape[0], 1):
        raise RuntimeError("expected output[M, 1]")
    tensors = (hidden_states, weight, output)
    if any(tensor.dtype is not torch.bfloat16 for tensor in tensors):
        raise RuntimeError("Qwen3.5 scalar gate requires BF16 tensors")
    if (
        any(not tensor.is_cuda for tensor in tensors)
        or hidden_states.device != weight.device
        or output.device != hidden_states.device
        or any(not tensor.is_contiguous() for tensor in tensors)
    ):
        raise RuntimeError(
            "Qwen3.5 scalar gate requires contiguous tensors on one CUDA device"
        )
    m = int(hidden_states.shape[0])
    if m == 0:
        return
    if (
        is_sm100(hidden_states.device)
        and (hidden_states.data_ptr() & 15) == 0
        and (weight.data_ptr() & 15) == 0
    ):
        with torch.cuda.device(hidden_states.device):
            warps, bm, bk, stages, prefetch, epi_batch, streaming_cs = (
                _select_scalar_gate_sm100_cfg(m, fuse_mul=False)
            )
            runner = _get_scalar_gate_sm100_runner(
                warps,
                bm,
                bk,
                stages,
                False,
                prefetch,
                epi_batch,
                streaming_cs,
                QWEN35_MOE_HIDDEN_SIZE,
            )
            runner(hidden_states, weight, output, output)
        return
    _run_scalar_gate_triton_into(hidden_states, weight, output)


def qwen35_fused_scalar_gate_mul_into(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    shared: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Compute ``output = shared * sigmoid(bf16(hidden_states @ weight.T))`` at 0-ULP.

    ``output`` may alias ``shared`` safely for zero-allocation in-place gating.
    """
    if tuple(hidden_states.shape[1:]) != (QWEN35_MOE_HIDDEN_SIZE,) or hidden_states.ndim != 2:
        raise RuntimeError("expected hidden_states[M, 2048]")
    if tuple(weight.shape) != (1, QWEN35_MOE_HIDDEN_SIZE):
        raise RuntimeError("expected shared gate weight[1, 2048]")
    m = int(hidden_states.shape[0])
    if tuple(shared.shape) != (m, QWEN35_MOE_HIDDEN_SIZE):
        raise RuntimeError("expected shared[M, 2048]")
    if tuple(output.shape) != (m, QWEN35_MOE_HIDDEN_SIZE):
        raise RuntimeError("expected output[M, 2048]")
    tensors = (hidden_states, weight, shared, output)
    if any(tensor.dtype is not torch.bfloat16 for tensor in tensors):
        raise RuntimeError("Qwen3.5 fused scalar gate multiply requires BF16 tensors")
    if (
        any(not tensor.is_cuda for tensor in tensors)
        or any(tensor.device != hidden_states.device for tensor in tensors[1:])
        or any(not tensor.is_contiguous() for tensor in tensors)
    ):
        raise RuntimeError(
            "Qwen3.5 fused scalar gate multiply requires contiguous tensors on one CUDA device"
        )
    if m == 0:
        return
    if is_sm100(hidden_states.device) and all(
        (tensor.data_ptr() & 15) == 0 for tensor in tensors
    ):
        with torch.cuda.device(hidden_states.device):
            warps, bm, bk, stages, prefetch, epi_batch, streaming_cs = (
                _select_scalar_gate_sm100_cfg(m, fuse_mul=True)
            )
            runner = _get_scalar_gate_sm100_runner(
                warps,
                bm,
                bk,
                stages,
                True,
                prefetch,
                epi_batch,
                streaming_cs,
                QWEN35_MOE_HIDDEN_SIZE,
            )
            runner(hidden_states, weight, shared, output)
        return
    scalar = torch.empty((m, 1), dtype=hidden_states.dtype, device=hidden_states.device)
    _run_scalar_gate_triton_into(hidden_states, weight, scalar)
    torch.mul(shared, scalar, out=output)


def qwen35_fused_scalar_gate_mul(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    shared: torch.Tensor,
) -> torch.Tensor:
    """Out-of-place wrapper returning ``shared * sigmoid(bf16(hidden_states @ weight.T))``."""
    output = torch.empty_like(shared)
    qwen35_fused_scalar_gate_mul_into(hidden_states, weight, shared, output)
    return output


def qwen35_route(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return expanded BF16 logits, FP32 normalized top-8 weights, INT32 IDs."""
    # Preserve the official BF16 router projection boundary before ranking.
    # FP32 scores are only an exact expansion for softmax/diagnostic ABI.
    # Ranking unrounded FP32 logits changes cutoff-tie expert membership.
    rounded_logits = qwen35_bf16_linear_forward(
        hidden_states, router_weight.to(torch.bfloat16))
    # Expand exactly inside top-k, preserving the returned FP32 logits ABI.
    logits = torch.empty_like(rounded_logits, dtype=torch.float32)
    weights = torch.empty(
        (hidden_states.shape[0], 8), dtype=torch.float32, device=hidden_states.device
    )
    ids = torch.empty(
        (hidden_states.shape[0], 8), dtype=torch.int32, device=hidden_states.device
    )
    _qwen35_route_kernel[(hidden_states.shape[0],)](
        rounded_logits,
        weights,
        ids,
        rounded_logits.stride(0),
        E=256,
        K=8,
        expanded_logits_ptr=logits,
        num_warps=8,
        num_stages=1,
    )
    return logits, weights, ids


def qwen35_complete_moe_forward(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    expert_gate_up_weight: torch.Tensor,
    expert_down_weight: torch.Tensor,
    shared_gate_weight: torch.Tensor,
    shared_up_weight: torch.Tensor,
    shared_down_weight: torch.Tensor,
    shared_scalar_gate_weight: torch.Tensor,
    *,
    max_tokens: int = QWEN35_MOE_DEFAULT_MAX_TOKENS,
    shared_expert_stream: torch.cuda.Stream | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Current P/D/F forward; canonical weights are borrowed, never repacked."""
    from .moe_cute import qwen35_canonical_moe_forward

    return qwen35_canonical_moe_forward(
        hidden_states,
        router_weight,
        expert_gate_up_weight,
        expert_down_weight,
        shared_gate_weight,
        shared_up_weight,
        shared_down_weight,
        shared_scalar_gate_weight,
        max_tokens=max_tokens,
        shared_expert_stream=shared_expert_stream,
    )
