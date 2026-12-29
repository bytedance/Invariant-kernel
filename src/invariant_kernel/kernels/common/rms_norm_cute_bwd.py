# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 (B200) CuTe DSL RMSNorm backward kernels (H in {256, 512, 2048, 2560, 2816, 6144}).

Provides two specialized SM100 CuTe DSL schedules sharing the same FP32 dot/emit
arithmetic and PDL-overlapped deterministic Stage 2 `dW` reduction:

- **Narrow widths (`H in {256, 512}`):** 1 warp per row (`32` threads/row: 1x 128-bit
  chunk/thread for `H=256`, 2x 128-bit chunks/thread for `H=512`), `8` warps/CTA,
  2-stage per-warp `cp.async.cg.shared.global.L2::256B` ring buffers, contiguous
  per-CTA row chunks, pure warp-shuffle row reductions (zero `bar.sync` in the
  main loop), zero-copy 2D strided and 3D `[T, HEADS, D]` views, streaming
  `st.global.cs.v4.u32` stores, and a single epilogue warp-merge into per-CTA
  FP32 `dW` partials.
- **Wide widths (`H in {2048, 2560, 2816, 6144}`):** Eliminates Triton's power-of-2 column
  padding with a unified 2-chunk-per-thread schedule (`ceil(width / 512)` warps:
  4w for 2048, 5w for 2560, 6w for 2816, 12w for 6144), multi-stage `cp.async` pipelines
  (`stages=3` 2-row-unrolled for `H=2048/2816`, `stages=4` 1-row for `H=2560`,
  `stages=3` 1-row for `H=6144` keeping SMEM <= 96.25 KiB for 2 concurrent CTAs/SM),
  register-packed BF16x2 `W` (or SMEM FP32 `W` when FP32 master weights are
  unrounded), and streaming `st.global.cs.v4.u32` stores.

Both paths launch Stage 1 + Stage 2 via a single TVM-FFI call overlapped with
SM100 Programmatic Dependent Launch (`use_pdl=True` +
`griddepcontrol_launch_dependents` / `griddepcontrol_wait`), use strict 64-bit
(`Int64`) byte addressing up to 524,288+ tokens / 12.6M+ rows, perform zero host
sync, are CUDA Graph safe, and cache binaries on NVMe via `load_or_compile_cute_aot`.
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import torch

from .arch import sm_count as _arch_sm_count
from .cute_aot_cache import load_or_compile_cute_aot

SM100_CUTE_RMS_NORM_BWD_WIDTHS: tuple[int, ...] = (256, 512, 2048, 2560, 2816, 4608, 5120, 6144)

# Calibrated per-width SM100 wide schedules: width -> (num_warps, stages, unroll2, groups_mult)
_WIDTH_SCHEDULES: dict[int, tuple[int, int, bool, int]] = {
    2048: (4, 3, True, 3),
    2560: (5, 4, False, 2),
    2816: (6, 3, True, 2),
    # Inkling-2 H=4608: 9w (288t, all_c1=True), stages=2 keeps SMEM ~56 KiB w/ ga_in_smem -> 3 CTAs/SM.
    4608: (9, 2, False, 2),
    # DeepSeek-V4.1 H=5120: 10w (320t, all_c1=True), stages=2 keeps SMEM ~62 KiB w/ ga_in_smem -> 3 CTAs/SM.
    5120: (10, 2, False, 2),
    # 12w (384t, all_c1=True, 12<=16 red slots): 72.25 KiB (BF16 W) / 96.25 KiB (FP32 W) -> 2 CTAs/SM 1-wave.
    6144: (12, 3, False, 2),
}
# Calibrated per-width SM100 narrow schedules: width -> (num_warps, stages, groups_mult_dw)
_NARROW_SCHEDULES: dict[int, tuple[int, int, int]] = {
    256: (8, 2, 3),
    512: (8, 2, 4),
}
_STAGE2_WARPS = 16

_COMPILE_LOCK = threading.Lock()


def _compiled_cache() -> dict[tuple[Any, ...], Any]:
    cache = getattr(_compiled_cache, "_store", None)
    if cache is None:
        cache = {}
        _compiled_cache._store = cache
    return cache


def _cute_bwd_cls_holder() -> list[tuple[type, type] | None]:
    holder = getattr(_cute_bwd_cls_holder, "_holder", None)
    if holder is None:
        holder = [None]
        _cute_bwd_cls_holder._holder = holder
    return holder


def is_sm100_cute_rms_norm_bwd_eligible(
    width: int,
    x: torch.Tensor,
    g: torch.Tensor,
    w: torch.Tensor | None,
    dx: torch.Tensor | None,
    dw: torch.Tensor | None,
    *,
    x_heads: int,
    g_heads: int,
    x_rs: int,
    g_rs: int,
    x_ts: int = 0,
    g_ts: int = 0,
) -> bool:
    """Return True iff inputs satisfy zero-copy 16B-aligned SM100 CuTe backward."""
    is_narrow = width in _NARROW_SCHEDULES
    if not is_narrow and width not in _WIDTH_SCHEDULES:
        return False
    if is_narrow:
        if x_heads < 0 or g_heads < 0:
            return False
        if (x_heads != 0 and (x_ts & 7) != 0) or (g_heads != 0 and (g_ts & 7) != 0):
            return False
    elif x_heads != 0 or g_heads != 0:
        return False
    if (x_rs & 7) != 0 or (g_rs & 7) != 0:
        return False
    if x.dtype is not torch.bfloat16 or g.dtype is not torch.bfloat16:
        return False
    if (x.data_ptr() & 15) != 0 or (g.data_ptr() & 15) != 0:
        return False
    if dx is not None and (not dx.is_contiguous() or (dx.data_ptr() & 15) != 0):
        return False
    if w is not None:
        if (
            not w.is_contiguous()
            or w.dtype not in (torch.bfloat16, torch.float32)
            or (w.data_ptr() & 15) != 0
        ):
            return False
    if dw is not None and (not dw.is_contiguous() or (dw.data_ptr() & 15) != 0):
        return False
    return True


def _select_groups(rows: int, width: int, sm_count: int, *, need_dw: bool) -> int:
    """Choose wave-balanced persistent CTA count for Stage 1 (wide widths)."""
    _, _, _, mult = _WIDTH_SCHEDULES[width]
    if not need_dw:
        return min(rows, sm_count * mult)
    if rows <= sm_count * 8 and mult > 1:
        return min(rows, sm_count)
    return min(rows, sm_count * mult)


def _select_narrow_groups(rows: int, width: int, sm_count: int, *, need_dw: bool) -> int:
    """Choose wave-balanced persistent CTA count for Stage 1 (narrow widths 256/512)."""
    num_warps, _, mult_dw = _NARROW_SCHEDULES[width]
    max_tiles = (rows + num_warps - 1) // num_warps
    if not need_dw:
        mult = 2 if (width == 512 and rows <= 16384) else 4
        return max(1, min(max_tiles, sm_count * mult))
    if width == 256:
        if rows <= 8192:
            mult = 1
        elif rows <= 32768:
            mult = 2
        else:
            mult = mult_dw
    else:
        if rows <= 16384:
            mult = 1
        elif rows <= 65536:
            mult = 2
        else:
            mult = mult_dw
    return max(1, min(max_tiles, sm_count * mult))


def _build_cute_bwd_class() -> type:
    """Construct the SM100 CuTe DSL wide RMSNorm backward class lazily."""
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op

    SmemAllocator = (
        getattr(getattr(cutlass, "memory", None), "SmemAllocator", None)
        or cutlass.utils.SmemAllocator
    )

    from .cute_ptx_math import (
        pack_bf16x2 as _pack_bf16x2,
        round_bf16_f32 as _round_bf16_f32,
        unpack_bf16x2 as _unpack_bf16x2,
        warp_sum_f32 as _warp_sum_f32,
    )
    from .cute_ptx_mem import (
        cp_async_cg_256 as _cp_async_cg_256,
        cp_async_commit as _cp_async_commit,
        cp_async_wait_group as _cp_async_wait_group,
        ld_global_f32 as _ld_global_f32,
        ld_global_v4_f32 as _ld_global_v4_f32,
        ld_global_v4_u32 as _ld_global_v4_u32,
        ld_shared_f32 as _ld_shared_f32,
        ld_shared_v4_f32 as _ld_shared_v4_f32,
        ld_shared_v4_u32 as _ld_shared_v4_u32,
        st_global_cs_v4_u32 as _st_global_cs_v4_u32,
        st_global_v4_f32 as _st_global_v4_f32,
        st_shared_f32 as _st_shared_f32,
        st_shared_v4_f32 as _st_shared_v4_f32,
    )

    from .cute_ptx_math import _rsqrt_rn

    def _dot_chunk(
        xu0, xu1, xu2, xu3,
        gu0, gu1, gu2, gu3,
        wu0, wu1, wu2, wu3,
        w_f32_smem,
        zero_centered,
        need_dx,
        has_weight,
        w_in_smem_f32,
    ):
        if cutlass.const_expr(need_dx and w_in_smem_f32):
            wf0, wf1, wf2, wf3 = _ld_shared_v4_f32(w_f32_smem)
            wf4, wf5, wf6, wf7 = _ld_shared_v4_f32(w_f32_smem + cutlass.Uint32(16))

        a, b = _unpack_bf16x2(xu0)
        ss_c = a * a + b * b
        pr_c = cutlass.Float32(0.0)
        if cutlass.const_expr(need_dx):
            c, d = _unpack_bf16x2(gu0)
            if cutlass.const_expr(not has_weight):
                pr_c = c * a + d * b
            elif cutlass.const_expr(w_in_smem_f32):
                pr_c = (c * wf0) * a + (d * wf1) * b
            else:
                wa, wb = _unpack_bf16x2(wu0)
                if cutlass.const_expr(zero_centered):
                    wa = wa + cutlass.Float32(1.0)
                    wb = wb + cutlass.Float32(1.0)
                pr_c = (c * wa) * a + (d * wb) * b

        a, b = _unpack_bf16x2(xu1)
        ss_c = ss_c + a * a + b * b
        if cutlass.const_expr(need_dx):
            c, d = _unpack_bf16x2(gu1)
            if cutlass.const_expr(not has_weight):
                pr_c = pr_c + c * a + d * b
            elif cutlass.const_expr(w_in_smem_f32):
                pr_c = pr_c + (c * wf2) * a + (d * wf3) * b
            else:
                wa, wb = _unpack_bf16x2(wu1)
                if cutlass.const_expr(zero_centered):
                    wa = wa + cutlass.Float32(1.0)
                    wb = wb + cutlass.Float32(1.0)
                pr_c = pr_c + (c * wa) * a + (d * wb) * b

        a, b = _unpack_bf16x2(xu2)
        ss_c = ss_c + a * a + b * b
        if cutlass.const_expr(need_dx):
            c, d = _unpack_bf16x2(gu2)
            if cutlass.const_expr(not has_weight):
                pr_c = pr_c + c * a + d * b
            elif cutlass.const_expr(w_in_smem_f32):
                pr_c = pr_c + (c * wf4) * a + (d * wf5) * b
            else:
                wa, wb = _unpack_bf16x2(wu2)
                if cutlass.const_expr(zero_centered):
                    wa = wa + cutlass.Float32(1.0)
                    wb = wb + cutlass.Float32(1.0)
                pr_c = pr_c + (c * wa) * a + (d * wb) * b

        a, b = _unpack_bf16x2(xu3)
        ss_c = ss_c + a * a + b * b
        if cutlass.const_expr(need_dx):
            c, d = _unpack_bf16x2(gu3)
            if cutlass.const_expr(not has_weight):
                pr_c = pr_c + c * a + d * b
            elif cutlass.const_expr(w_in_smem_f32):
                pr_c = pr_c + (c * wf6) * a + (d * wf7) * b
            else:
                wa, wb = _unpack_bf16x2(wu3)
                if cutlass.const_expr(zero_centered):
                    wa = wa + cutlass.Float32(1.0)
                    wb = wb + cutlass.Float32(1.0)
                pr_c = pr_c + (c * wa) * a + (d * wb) * b
        return ss_c, pr_c

    def _emit_chunk(
        xu0, xu1, xu2, xu3,
        gu0, gu1, gu2, gu3,
        wu0, wu1, wu2, wu3,
        w_f32_smem,
        zero_centered,
        ir, k_sc,
        dx_addr,
        da0, da1, da2, da3, da4, da5, da6, da7,
        need_dx,
        need_dw,
        has_weight,
        w_in_smem_f32,
        ga_addr=None,
        has_grad_added=False,
        ga_from_smem=False,
    ):
        o0 = cutlass.Uint32(0)
        o1 = cutlass.Uint32(0)
        o2 = cutlass.Uint32(0)
        o3 = cutlass.Uint32(0)
        if cutlass.const_expr(need_dx and w_in_smem_f32):
            wf0, wf1, wf2, wf3 = _ld_shared_v4_f32(w_f32_smem)
            wf4, wf5, wf6, wf7 = _ld_shared_v4_f32(w_f32_smem + cutlass.Uint32(16))
        if cutlass.const_expr(need_dx and has_grad_added):
            if cutlass.const_expr(ga_from_smem):
                ga0, ga1, ga2, ga3 = _ld_shared_v4_u32(ga_addr)
            else:
                ga0, ga1, ga2, ga3 = _ld_global_v4_u32(ga_addr)

        a, b = _unpack_bf16x2(xu0)
        c, d = _unpack_bf16x2(gu0)
        if cutlass.const_expr(need_dw):
            da0 = da0 + c * (a * ir)
            da1 = da1 + d * (b * ir)
        if cutlass.const_expr(need_dx):
            if cutlass.const_expr(not has_weight):
                ua, ub = c, d
            elif cutlass.const_expr(w_in_smem_f32):
                ua, ub = c * wf0, d * wf1
            else:
                wa, wb = _unpack_bf16x2(wu0)
                if cutlass.const_expr(zero_centered):
                    wa = wa + cutlass.Float32(1.0)
                    wb = wb + cutlass.Float32(1.0)
                ua, ub = c * wa, d * wb
            dx_a, dx_b = ir * (ua - a * k_sc), ir * (ub - b * k_sc)
            if cutlass.const_expr(has_grad_added):
                raa, rab = _unpack_bf16x2(ga0)
                dx_a, dx_b = dx_a + raa, dx_b + rab
            o0 = _pack_bf16x2(dx_a, dx_b)

        a, b = _unpack_bf16x2(xu1)
        c, d = _unpack_bf16x2(gu1)
        if cutlass.const_expr(need_dw):
            da2 = da2 + c * (a * ir)
            da3 = da3 + d * (b * ir)
        if cutlass.const_expr(need_dx):
            if cutlass.const_expr(not has_weight):
                ua, ub = c, d
            elif cutlass.const_expr(w_in_smem_f32):
                ua, ub = c * wf2, d * wf3
            else:
                wa, wb = _unpack_bf16x2(wu1)
                if cutlass.const_expr(zero_centered):
                    wa = wa + cutlass.Float32(1.0)
                    wb = wb + cutlass.Float32(1.0)
                ua, ub = c * wa, d * wb
            dx_a, dx_b = ir * (ua - a * k_sc), ir * (ub - b * k_sc)
            if cutlass.const_expr(has_grad_added):
                raa, rab = _unpack_bf16x2(ga1)
                dx_a, dx_b = dx_a + raa, dx_b + rab
            o1 = _pack_bf16x2(dx_a, dx_b)

        a, b = _unpack_bf16x2(xu2)
        c, d = _unpack_bf16x2(gu2)
        if cutlass.const_expr(need_dw):
            da4 = da4 + c * (a * ir)
            da5 = da5 + d * (b * ir)
        if cutlass.const_expr(need_dx):
            if cutlass.const_expr(not has_weight):
                ua, ub = c, d
            elif cutlass.const_expr(w_in_smem_f32):
                ua, ub = c * wf4, d * wf5
            else:
                wa, wb = _unpack_bf16x2(wu2)
                if cutlass.const_expr(zero_centered):
                    wa = wa + cutlass.Float32(1.0)
                    wb = wb + cutlass.Float32(1.0)
                ua, ub = c * wa, d * wb
            dx_a, dx_b = ir * (ua - a * k_sc), ir * (ub - b * k_sc)
            if cutlass.const_expr(has_grad_added):
                raa, rab = _unpack_bf16x2(ga2)
                dx_a, dx_b = dx_a + raa, dx_b + rab
            o2 = _pack_bf16x2(dx_a, dx_b)

        a, b = _unpack_bf16x2(xu3)
        c, d = _unpack_bf16x2(gu3)
        if cutlass.const_expr(need_dw):
            da6 = da6 + c * (a * ir)
            da7 = da7 + d * (b * ir)
        if cutlass.const_expr(need_dx):
            if cutlass.const_expr(not has_weight):
                ua, ub = c, d
            elif cutlass.const_expr(w_in_smem_f32):
                ua, ub = c * wf6, d * wf7
            else:
                wa, wb = _unpack_bf16x2(wu3)
                if cutlass.const_expr(zero_centered):
                    wa = wa + cutlass.Float32(1.0)
                    wb = wb + cutlass.Float32(1.0)
                ua, ub = c * wa, d * wb
            dx_a, dx_b = ir * (ua - a * k_sc), ir * (ub - b * k_sc)
            if cutlass.const_expr(has_grad_added):
                raa, rab = _unpack_bf16x2(ga3)
                dx_a, dx_b = dx_a + raa, dx_b + rab
            o3 = _pack_bf16x2(dx_a, dx_b)
            _st_global_cs_v4_u32(dx_addr, o0, o1, o2, o3)

        return da0, da1, da2, da3, da4, da5, da6, da7

    class _Sm100RmsNormBwdBase:
        """Shared PDL-overlapped Stage 2 deterministic FP32 partial -> dW reducer."""

        @cute.kernel
        def stage2_kernel(
            self,
            mPartial,
            mDW,
            groups,
            cast_dw_bf16,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            warp_id = tidx >> 5
            lane_id = tidx & 31
            col = bidx * cutlass.Int32(32) + lane_id

            s_red = cute.make_tensor(
                cute.arch.alloc_smem(cutlass.Float32, self.stage2_warps * 32, alignment=16),
                cute.make_layout((self.stage2_warps, 32), stride=(32, 1)),
            )
            cute.arch.griddepcontrol_wait()

            p_base = mPartial.iterator.toint() + cutlass.Int64(col * cutlass.Int32(4))
            row_stride_b = cutlass.Int64(self.width * 4)
            step1 = cutlass.Int64(self.stage2_warps) * row_stride_b
            step2 = step1 + step1
            step3 = step2 + step1
            step4 = step2 + step2

            acc = cutlass.Float32(0.0)
            g = warp_id
            g_ptr = p_base + cutlass.Int64(warp_id) * row_stride_b
            unroll_step = cutlass.Int32(self.stage2_warps * 4)
            limit = groups - cutlass.Int32(self.stage2_warps * 3)
            while g < limit:
                v0 = _ld_global_f32(g_ptr)
                v1 = _ld_global_f32(g_ptr + step1)
                v2 = _ld_global_f32(g_ptr + step2)
                v3 = _ld_global_f32(g_ptr + step3)
                acc = (((acc + v0) + v1) + v2) + v3
                g = g + unroll_step
                g_ptr = g_ptr + step4
            while g < groups:
                acc = acc + _ld_global_f32(g_ptr)
                g = g + cutlass.Int32(self.stage2_warps)
                g_ptr = g_ptr + step1
            s_red[warp_id, lane_id] = acc
            cute.arch.barrier()

            if warp_id == cutlass.Int32(0):
                total = cutlass.Float32(0.0)
                for wi in cutlass.range_constexpr(self.stage2_warps):
                    total = total + s_red[wi, lane_id]
                if cutlass.const_expr(self.w_is_fp32):
                    if cast_dw_bf16 != cutlass.Int32(0):
                        total = _round_bf16_f32(total)
                    mDW[col] = total
                else:
                    mDW[col] = cutlass.BFloat16(total)

    class _Sm100RmsNormBwdWide(_Sm100RmsNormBwdBase):
        def __init__(
            self,
            width: int,
            has_weight: bool,
            zero_centered: bool,
            w_is_fp32: bool,
            w_packed_bf16: bool,
            need_dx: bool,
            need_dw: bool,
            has_grad_added: bool = False,
        ) -> None:
            num_warps, stages, unroll2, _ = _WIDTH_SCHEDULES[width]
            self.width = width
            self.num_warps = num_warps
            self.threads = num_warps * 32
            self.c1_chunks = (width // 8) - self.threads
            self.c1_warps = self.c1_chunks // 32
            self.all_c1 = self.c1_warps == self.num_warps
            self.stages = stages
            self.unroll2 = unroll2
            self.has_weight = has_weight
            self.zero_centered = zero_centered and has_weight
            self.w_is_fp32 = w_is_fp32 and has_weight
            # When W is BF16 or rounded-to-BF16, keep exact BF16x2 in 8 u32 regs (0 SMEM).
            # When W is unrounded FP32 (e.g. Qwen3.5 FP32 master), keep exact FP32 in SMEM.
            self.w_packed_bf16 = w_packed_bf16 or (not self.w_is_fp32)
            self.w_in_smem_f32 = has_weight and need_dx and (not self.w_packed_bf16)
            self.need_dx = need_dx
            self.need_dw = need_dw and has_weight
            self.has_grad_added = bool(has_grad_added and need_dx)
            _w_smem = (width * 4) if self.w_in_smem_f32 else 0
            self.ga_in_smem = bool(
                self.has_grad_added
                and (not self.unroll2)
                and (256 + _w_smem + stages * width * 6 <= 114688)
            )
            self.reduce_ctas = width // 32
            self.stage2_warps = _STAGE2_WARPS

        @cute.jit
        def __call__(
            self,
            mX,
            mG,
            mW,
            mDX,
            mGradAdded,
            mPartial,
            mDW,
            eps,
            cast_dw_bf16,
            groups,
            stream,
        ):
            m = cute.size(mX, mode=[0])
            x_stride_elems = cutlass.Int64(mX.stride[0])
            g_stride_elems = cutlass.Int64(mG.stride[0])

            red_bytes = 512 if self.unroll2 else 256
            w_smem_bytes = (self.width * 4) if self.w_in_smem_f32 else 0
            row_bytes = self.width * (6 if self.ga_in_smem else 4)  # X + G (+ GA)
            slot_bytes = row_bytes * (2 if self.unroll2 else 1)
            total_smem_u8 = red_bytes + w_smem_bytes + self.stages * slot_bytes

            @cute.struct
            class Stage1SharedStorage:
                buf: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, total_smem_u8], 128]

            self._stage1_smem_storage = Stage1SharedStorage

            self.stage1_kernel(
                mX,
                mG,
                mW,
                mDX,
                mGradAdded,
                mPartial,
                cutlass.Int64(m),
                x_stride_elems,
                g_stride_elems,
                eps,
                groups,
            ).launch(
                grid=(groups, 1, 1),
                block=(self.threads, 1, 1),
                smem=Stage1SharedStorage.size_in_bytes(),
                stream=stream,
                use_pdl=self.need_dw,
            )
            if cutlass.const_expr(self.need_dw):
                self.stage2_kernel(
                    mPartial,
                    mDW,
                    groups,
                    cast_dw_bf16,
                ).launch(
                    grid=(self.reduce_ctas, 1, 1),
                    block=(self.stage2_warps * 32, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )

        @cute.kernel
        def stage1_kernel(
            self,
            mX,
            mG,
            mW,
            mDX,
            mGradAdded,
            mPartial,
            m64,
            x_stride_elems,
            g_stride_elems,
            eps,
            groups,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            warp_id = tidx >> 5
            lane_id = tidx & 31
            has_c1 = warp_id < cutlass.Int32(self.c1_warps)

            red_bytes = 512 if self.unroll2 else 256
            w_smem_bytes = (self.width * 4) if self.w_in_smem_f32 else 0
            row_bytes = self.width * (6 if self.ga_in_smem else 4)  # X + G (+ GA)
            slot_bytes = row_bytes * (2 if self.unroll2 else 1)

            smem = SmemAllocator()
            storage = smem.allocate(self._stage1_smem_storage)
            smem_u32 = cutlass.Uint32(storage.buf.data_ptr().toint())
            w_smem_u32 = smem_u32 + cutlass.Uint32(red_bytes)
            pipe_smem_u32 = w_smem_u32 + cutlass.Uint32(w_smem_bytes)

            c0_i64 = cutlass.Int64(tidx * 16)
            c1_i64 = cutlass.Int64((tidx + self.threads) * 16)
            c0_u32 = cutlass.Uint32(tidx * 16)
            c1_u32 = cutlass.Uint32((tidx + self.threads) * 16)
            c0_f32_u32 = cutlass.Uint32(tidx * 32)
            c1_f32_u32 = cutlass.Uint32((tidx + self.threads) * 32)
            xg_off_u32 = cutlass.Uint32(self.width * 2)
            ga_off_u32 = cutlass.Uint32(self.width * 4)
            row_bytes_u32 = cutlass.Uint32(row_bytes)

            # Load W once per CTA when needed for dX.
            w0_0 = cutlass.Uint32(0)
            w0_1 = cutlass.Uint32(0)
            w0_2 = cutlass.Uint32(0)
            w0_3 = cutlass.Uint32(0)
            w1_0 = cutlass.Uint32(0)
            w1_1 = cutlass.Uint32(0)
            w1_2 = cutlass.Uint32(0)
            w1_3 = cutlass.Uint32(0)

            # Wait on any preceding PDL producer before the first global load (mW/mX/mG).
            if cutlass.const_expr(self.need_dw):
                cute.arch.griddepcontrol_wait()

            if cutlass.const_expr(self.need_dx and self.has_weight):
                w_gmem = mW.iterator.toint()
                if cutlass.const_expr(self.w_in_smem_f32):
                    wf0, wf1, wf2, wf3 = _ld_global_v4_f32(w_gmem + cutlass.Int64(tidx * 32))
                    wf4, wf5, wf6, wf7 = _ld_global_v4_f32(w_gmem + cutlass.Int64(tidx * 32 + 16))
                    if cutlass.const_expr(self.zero_centered):
                        wf0 = wf0 + cutlass.Float32(1.0)
                        wf1 = wf1 + cutlass.Float32(1.0)
                        wf2 = wf2 + cutlass.Float32(1.0)
                        wf3 = wf3 + cutlass.Float32(1.0)
                        wf4 = wf4 + cutlass.Float32(1.0)
                        wf5 = wf5 + cutlass.Float32(1.0)
                        wf6 = wf6 + cutlass.Float32(1.0)
                        wf7 = wf7 + cutlass.Float32(1.0)
                    _st_shared_v4_f32(w_smem_u32 + c0_f32_u32, wf0, wf1, wf2, wf3)
                    _st_shared_v4_f32(w_smem_u32 + c0_f32_u32 + cutlass.Uint32(16), wf4, wf5, wf6, wf7)
                    if cutlass.const_expr(self.all_c1) or has_c1:
                        c1 = tidx + self.threads
                        wf0, wf1, wf2, wf3 = _ld_global_v4_f32(w_gmem + cutlass.Int64(c1 * 32))
                        wf4, wf5, wf6, wf7 = _ld_global_v4_f32(w_gmem + cutlass.Int64(c1 * 32 + 16))
                        if cutlass.const_expr(self.zero_centered):
                            wf0 = wf0 + cutlass.Float32(1.0)
                            wf1 = wf1 + cutlass.Float32(1.0)
                            wf2 = wf2 + cutlass.Float32(1.0)
                            wf3 = wf3 + cutlass.Float32(1.0)
                            wf4 = wf4 + cutlass.Float32(1.0)
                            wf5 = wf5 + cutlass.Float32(1.0)
                            wf6 = wf6 + cutlass.Float32(1.0)
                            wf7 = wf7 + cutlass.Float32(1.0)
                        _st_shared_v4_f32(w_smem_u32 + c1_f32_u32, wf0, wf1, wf2, wf3)
                        _st_shared_v4_f32(w_smem_u32 + c1_f32_u32 + cutlass.Uint32(16), wf4, wf5, wf6, wf7)
                elif cutlass.const_expr(self.w_is_fp32):
                    wf0, wf1, wf2, wf3 = _ld_global_v4_f32(w_gmem + cutlass.Int64(tidx * 32))
                    wf4, wf5, wf6, wf7 = _ld_global_v4_f32(w_gmem + cutlass.Int64(tidx * 32 + 16))
                    w0_0 = _pack_bf16x2(wf0, wf1)
                    w0_1 = _pack_bf16x2(wf2, wf3)
                    w0_2 = _pack_bf16x2(wf4, wf5)
                    w0_3 = _pack_bf16x2(wf6, wf7)
                    if cutlass.const_expr(self.all_c1) or has_c1:
                        c1 = tidx + self.threads
                        wf0, wf1, wf2, wf3 = _ld_global_v4_f32(w_gmem + cutlass.Int64(c1 * 32))
                        wf4, wf5, wf6, wf7 = _ld_global_v4_f32(w_gmem + cutlass.Int64(c1 * 32 + 16))
                        w1_0 = _pack_bf16x2(wf0, wf1)
                        w1_1 = _pack_bf16x2(wf2, wf3)
                        w1_2 = _pack_bf16x2(wf4, wf5)
                        w1_3 = _pack_bf16x2(wf6, wf7)
                else:
                    w0_0, w0_1, w0_2, w0_3 = _ld_global_v4_u32(w_gmem + c0_i64)
                    if cutlass.const_expr(self.all_c1) or has_c1:
                        w1_0, w1_1, w1_2, w1_3 = _ld_global_v4_u32(w_gmem + c1_i64)

            d0_0 = cutlass.Float32(0.0)
            d0_1 = cutlass.Float32(0.0)
            d0_2 = cutlass.Float32(0.0)
            d0_3 = cutlass.Float32(0.0)
            d0_4 = cutlass.Float32(0.0)
            d0_5 = cutlass.Float32(0.0)
            d0_6 = cutlass.Float32(0.0)
            d0_7 = cutlass.Float32(0.0)
            d1_0 = cutlass.Float32(0.0)
            d1_1 = cutlass.Float32(0.0)
            d1_2 = cutlass.Float32(0.0)
            d1_3 = cutlass.Float32(0.0)
            d1_4 = cutlass.Float32(0.0)
            d1_5 = cutlass.Float32(0.0)
            d1_6 = cutlass.Float32(0.0)
            d1_7 = cutlass.Float32(0.0)

            inv_d = cutlass.Float32(1.0 / float(self.width))
            x_rs_bytes = x_stride_elems * cutlass.Int64(2)
            g_rs_bytes = g_stride_elems * cutlass.Int64(2)
            dx_rs_bytes = cutlass.Int64(self.width * 2)
            groups64 = cutlass.Int64(groups)
            bidx64 = cutlass.Int64(bidx)

            n_iters = cutlass.Int32(0)
            if bidx64 < m64:
                n_iters = cutlass.Int32((m64 - cutlass.Int64(1) - bidx64) // groups64 + cutlass.Int64(1))

            x_step_bytes = groups64 * x_rs_bytes
            g_step_bytes = groups64 * g_rs_bytes
            dx_step_bytes = groups64 * dx_rs_bytes

            pref_x = mX.iterator.toint() + bidx64 * x_rs_bytes
            pref_g = mG.iterator.toint() + bidx64 * g_rs_bytes
            dx_ptr = cutlass.Int64(0)
            ga_ptr = cutlass.Int64(0)
            if cutlass.const_expr(self.need_dx):
                dx_ptr = mDX.iterator.toint() + bidx64 * dx_rs_bytes
            if cutlass.const_expr(self.has_grad_added):
                ga_ptr = mGradAdded.iterator.toint() + bidx64 * dx_rs_bytes

            buf = cutlass.Int32(0)

            if cutlass.const_expr(not self.unroll2):
                # 1-row-per-stage cp.async pipeline (X, G, and pipelined GA when ga_in_smem)
                pref_ga = ga_ptr
                pre_cnt = cutlass.Int32(0)
                for st in cutlass.range_constexpr(self.stages - 1):
                    if pre_cnt < n_iters:
                        dst = pipe_smem_u32 + cutlass.Uint32(st * row_bytes)
                        _cp_async_cg_256(dst + c0_u32, pref_x + c0_i64)
                        _cp_async_cg_256(dst + xg_off_u32 + c0_u32, pref_g + c0_i64)
                        if cutlass.const_expr(self.ga_in_smem):
                            _cp_async_cg_256(dst + ga_off_u32 + c0_u32, pref_ga + c0_i64)
                        if cutlass.const_expr(self.all_c1) or has_c1:
                            _cp_async_cg_256(dst + c1_u32, pref_x + c1_i64)
                            _cp_async_cg_256(dst + xg_off_u32 + c1_u32, pref_g + c1_i64)
                            if cutlass.const_expr(self.ga_in_smem):
                                _cp_async_cg_256(dst + ga_off_u32 + c1_u32, pref_ga + c1_i64)
                        pref_x = pref_x + x_step_bytes
                        pref_g = pref_g + g_step_bytes
                        if cutlass.const_expr(self.ga_in_smem):
                            pref_ga = pref_ga + dx_step_bytes
                    _cp_async_commit()
                    pre_cnt = pre_cnt + cutlass.Int32(1)

                rd_st = cutlass.Int32(0)
                wr_st = cutlass.Int32(self.stages - 1)
                it = cutlass.Int32(0)
                while it < n_iters:
                    if pre_cnt < n_iters:
                        dst = pipe_smem_u32 + cutlass.Uint32(wr_st) * row_bytes_u32
                        _cp_async_cg_256(dst + c0_u32, pref_x + c0_i64)
                        _cp_async_cg_256(dst + xg_off_u32 + c0_u32, pref_g + c0_i64)
                        if cutlass.const_expr(self.ga_in_smem):
                            _cp_async_cg_256(dst + ga_off_u32 + c0_u32, pref_ga + c0_i64)
                        if cutlass.const_expr(self.all_c1) or has_c1:
                            _cp_async_cg_256(dst + c1_u32, pref_x + c1_i64)
                            _cp_async_cg_256(dst + xg_off_u32 + c1_u32, pref_g + c1_i64)
                            if cutlass.const_expr(self.ga_in_smem):
                                _cp_async_cg_256(dst + ga_off_u32 + c1_u32, pref_ga + c1_i64)
                        pref_x = pref_x + x_step_bytes
                        pref_g = pref_g + g_step_bytes
                        if cutlass.const_expr(self.ga_in_smem):
                            pref_ga = pref_ga + dx_step_bytes
                        pre_cnt = pre_cnt + cutlass.Int32(1)
                    _cp_async_commit()
                    _cp_async_wait_group(self.stages - 1)

                    base_s = pipe_smem_u32 + cutlass.Uint32(rd_st) * row_bytes_u32
                    xu0, xu1, xu2, xu3 = _ld_shared_v4_u32(base_s + c0_u32)
                    gu0, gu1, gu2, gu3 = _ld_shared_v4_u32(base_s + xg_off_u32 + c0_u32)
                    ss, pr = _dot_chunk(
                        xu0, xu1, xu2, xu3,
                        gu0, gu1, gu2, gu3,
                        w0_0, w0_1, w0_2, w0_3,
                        w_smem_u32 + c0_f32_u32,
                        self.zero_centered,
                        self.need_dx,
                        self.has_weight,
                        self.w_in_smem_f32,
                    )

                    if cutlass.const_expr(self.all_c1) or has_c1:
                        xu0, xu1, xu2, xu3 = _ld_shared_v4_u32(base_s + c1_u32)
                        gu0, gu1, gu2, gu3 = _ld_shared_v4_u32(base_s + xg_off_u32 + c1_u32)
                        ss1, pr1 = _dot_chunk(
                            xu0, xu1, xu2, xu3,
                            gu0, gu1, gu2, gu3,
                            w1_0, w1_1, w1_2, w1_3,
                            w_smem_u32 + c1_f32_u32,
                            self.zero_centered,
                            self.need_dx,
                            self.has_weight,
                            self.w_in_smem_f32,
                        )
                        ss = ss + ss1
                        pr = pr + pr1

                    ss_w = _warp_sum_f32(ss)
                    pr_w = _warp_sum_f32(pr) if cutlass.const_expr(self.need_dx) else cutlass.Float32(0.0)
                    buf_off = cutlass.Uint32(buf * 128)
                    if lane_id == cutlass.Int32(0):
                        _st_shared_f32(smem_u32 + buf_off + cutlass.Uint32(warp_id * 4), ss_w)
                        if cutlass.const_expr(self.need_dx):
                            _st_shared_f32(smem_u32 + buf_off + cutlass.Uint32((16 + warp_id) * 4), pr_w)
                    cute.arch.barrier()

                    s_i = cutlass.Float32(0.0)
                    p_i = cutlass.Float32(0.0)
                    if lane_id < cutlass.Int32(self.num_warps):
                        s_i = _ld_shared_f32(smem_u32 + buf_off + cutlass.Uint32(lane_id * 4))
                        if cutlass.const_expr(self.need_dx):
                            p_i = _ld_shared_f32(smem_u32 + buf_off + cutlass.Uint32((16 + lane_id) * 4))
                    ss_t = _warp_sum_f32(s_i)
                    ir = _rsqrt_rn(ss_t * inv_d + eps)
                    k_sc = cutlass.Float32(0.0)
                    if cutlass.const_expr(self.need_dx):
                        pr_t = _warp_sum_f32(p_i)
                        k_sc = (ir * ir) * (pr_t * inv_d)
                    buf = cutlass.Int32(1) - buf

                    # Re-read from thread-private SMEM stage to avoid keeping 16 regs live across barrier.
                    xu0, xu1, xu2, xu3 = _ld_shared_v4_u32(base_s + c0_u32)
                    gu0, gu1, gu2, gu3 = _ld_shared_v4_u32(base_s + xg_off_u32 + c0_u32)
                    d0_0, d0_1, d0_2, d0_3, d0_4, d0_5, d0_6, d0_7 = _emit_chunk(
                        xu0, xu1, xu2, xu3,
                        gu0, gu1, gu2, gu3,
                        w0_0, w0_1, w0_2, w0_3,
                        w_smem_u32 + c0_f32_u32,
                        self.zero_centered,
                        ir, k_sc, dx_ptr + c0_i64,
                        d0_0, d0_1, d0_2, d0_3, d0_4, d0_5, d0_6, d0_7,
                        self.need_dx,
                        self.need_dw,
                        self.has_weight,
                        self.w_in_smem_f32,
                        (base_s + ga_off_u32 + c0_u32) if cutlass.const_expr(self.ga_in_smem) else (ga_ptr + c0_i64),
                        self.has_grad_added,
                        self.ga_in_smem,
                    )
                    if cutlass.const_expr(self.all_c1) or has_c1:
                        xu0, xu1, xu2, xu3 = _ld_shared_v4_u32(base_s + c1_u32)
                        gu0, gu1, gu2, gu3 = _ld_shared_v4_u32(base_s + xg_off_u32 + c1_u32)
                        d1_0, d1_1, d1_2, d1_3, d1_4, d1_5, d1_6, d1_7 = _emit_chunk(
                            xu0, xu1, xu2, xu3,
                            gu0, gu1, gu2, gu3,
                            w1_0, w1_1, w1_2, w1_3,
                            w_smem_u32 + c1_f32_u32,
                            self.zero_centered,
                            ir, k_sc, dx_ptr + c1_i64,
                            d1_0, d1_1, d1_2, d1_3, d1_4, d1_5, d1_6, d1_7,
                            self.need_dx,
                            self.need_dw,
                            self.has_weight,
                            self.w_in_smem_f32,
                            (base_s + ga_off_u32 + c1_u32) if cutlass.const_expr(self.ga_in_smem) else (ga_ptr + c1_i64),
                            self.has_grad_added,
                            self.ga_in_smem,
                        )

                    dx_ptr = dx_ptr + dx_step_bytes
                    if cutlass.const_expr(self.has_grad_added):
                        ga_ptr = ga_ptr + dx_step_bytes
                    rd_st = rd_st + cutlass.Int32(1)
                    if rd_st == cutlass.Int32(self.stages):
                        rd_st = cutlass.Int32(0)
                    wr_st = wr_st + cutlass.Int32(1)
                    if wr_st == cutlass.Int32(self.stages):
                        wr_st = cutlass.Int32(0)
                    it = it + cutlass.Int32(1)
            else:
                # 2-rows-per-stage cp.async pipeline (0.5 barriers/row; H=2816 6w/s3)
                slot_bytes_u32 = cutlass.Uint32(slot_bytes)
                total_slots = (n_iters >> 1) + (n_iters & cutlass.Int32(1))
                x_step2 = x_step_bytes + x_step_bytes
                g_step2 = g_step_bytes + g_step_bytes
                dx_step2 = dx_step_bytes + dx_step_bytes

                pre_sl = cutlass.Int32(0)
                for st in cutlass.range_constexpr(self.stages - 1):
                    if pre_sl < total_slots:
                        d0 = pipe_smem_u32 + cutlass.Uint32(st * slot_bytes)
                        _cp_async_cg_256(d0 + c0_u32, pref_x + c0_i64)
                        _cp_async_cg_256(d0 + xg_off_u32 + c0_u32, pref_g + c0_i64)
                        if cutlass.const_expr(self.all_c1) or has_c1:
                            _cp_async_cg_256(d0 + c1_u32, pref_x + c1_i64)
                            _cp_async_cg_256(d0 + xg_off_u32 + c1_u32, pref_g + c1_i64)
                        if (pre_sl * cutlass.Int32(2) + cutlass.Int32(1)) < n_iters:
                            d1 = d0 + row_bytes_u32
                            _cp_async_cg_256(d1 + c0_u32, pref_x + x_step_bytes + c0_i64)
                            _cp_async_cg_256(d1 + xg_off_u32 + c0_u32, pref_g + g_step_bytes + c0_i64)
                            if cutlass.const_expr(self.all_c1) or has_c1:
                                _cp_async_cg_256(d1 + c1_u32, pref_x + x_step_bytes + c1_i64)
                                _cp_async_cg_256(d1 + xg_off_u32 + c1_u32, pref_g + g_step_bytes + c1_i64)
                        pref_x = pref_x + x_step2
                        pref_g = pref_g + g_step2
                    _cp_async_commit()
                    pre_sl = pre_sl + cutlass.Int32(1)

                rd_st = cutlass.Int32(0)
                wr_st = cutlass.Int32(self.stages - 1)
                sl = cutlass.Int32(0)
                while sl < total_slots:
                    if pre_sl < total_slots:
                        d0 = pipe_smem_u32 + cutlass.Uint32(wr_st) * slot_bytes_u32
                        _cp_async_cg_256(d0 + c0_u32, pref_x + c0_i64)
                        _cp_async_cg_256(d0 + xg_off_u32 + c0_u32, pref_g + c0_i64)
                        if cutlass.const_expr(self.all_c1) or has_c1:
                            _cp_async_cg_256(d0 + c1_u32, pref_x + c1_i64)
                            _cp_async_cg_256(d0 + xg_off_u32 + c1_u32, pref_g + c1_i64)
                        if (pre_sl * cutlass.Int32(2) + cutlass.Int32(1)) < n_iters:
                            d1 = d0 + row_bytes_u32
                            _cp_async_cg_256(d1 + c0_u32, pref_x + x_step_bytes + c0_i64)
                            _cp_async_cg_256(d1 + xg_off_u32 + c0_u32, pref_g + g_step_bytes + c0_i64)
                            if cutlass.const_expr(self.all_c1) or has_c1:
                                _cp_async_cg_256(d1 + c1_u32, pref_x + x_step_bytes + c1_i64)
                                _cp_async_cg_256(d1 + xg_off_u32 + c1_u32, pref_g + g_step_bytes + c1_i64)
                        pref_x = pref_x + x_step2
                        pref_g = pref_g + g_step2
                        pre_sl = pre_sl + cutlass.Int32(1)
                    _cp_async_commit()
                    _cp_async_wait_group(self.stages - 1)

                    s0 = pipe_smem_u32 + cutlass.Uint32(rd_st) * slot_bytes_u32
                    s1 = s0 + row_bytes_u32
                    has_r1 = (sl * cutlass.Int32(2) + cutlass.Int32(1)) < n_iters

                    # Row 0 local dots
                    xu0, xu1, xu2, xu3 = _ld_shared_v4_u32(s0 + c0_u32)
                    gu0, gu1, gu2, gu3 = _ld_shared_v4_u32(s0 + xg_off_u32 + c0_u32)
                    ss0, pr0 = _dot_chunk(
                        xu0, xu1, xu2, xu3, gu0, gu1, gu2, gu3,
                        w0_0, w0_1, w0_2, w0_3, w_smem_u32 + c0_f32_u32,
                        self.zero_centered, self.need_dx, self.has_weight, self.w_in_smem_f32,
                    )
                    ss_b = cutlass.Float32(0.0)
                    pr_b = cutlass.Float32(0.0)
                    if cutlass.const_expr(self.all_c1) or has_c1:
                        xu0, xu1, xu2, xu3 = _ld_shared_v4_u32(s0 + c1_u32)
                        gu0, gu1, gu2, gu3 = _ld_shared_v4_u32(s0 + xg_off_u32 + c1_u32)
                        ss_b, pr_b = _dot_chunk(
                            xu0, xu1, xu2, xu3, gu0, gu1, gu2, gu3,
                            w1_0, w1_1, w1_2, w1_3, w_smem_u32 + c1_f32_u32,
                            self.zero_centered, self.need_dx, self.has_weight, self.w_in_smem_f32,
                        )
                        ss0 = ss0 + ss_b
                        pr0 = pr0 + pr_b

                    # Row 1 local dots
                    ss1 = cutlass.Float32(0.0)
                    pr1 = cutlass.Float32(0.0)
                    if has_r1:
                        xu0, xu1, xu2, xu3 = _ld_shared_v4_u32(s1 + c0_u32)
                        gu0, gu1, gu2, gu3 = _ld_shared_v4_u32(s1 + xg_off_u32 + c0_u32)
                        ss1, pr1 = _dot_chunk(
                            xu0, xu1, xu2, xu3, gu0, gu1, gu2, gu3,
                            w0_0, w0_1, w0_2, w0_3, w_smem_u32 + c0_f32_u32,
                            self.zero_centered, self.need_dx, self.has_weight, self.w_in_smem_f32,
                        )
                        if cutlass.const_expr(self.all_c1) or has_c1:
                            xu0, xu1, xu2, xu3 = _ld_shared_v4_u32(s1 + c1_u32)
                            gu0, gu1, gu2, gu3 = _ld_shared_v4_u32(s1 + xg_off_u32 + c1_u32)
                            ss1_b, pr1_b = _dot_chunk(
                                xu0, xu1, xu2, xu3, gu0, gu1, gu2, gu3,
                                w1_0, w1_1, w1_2, w1_3, w_smem_u32 + c1_f32_u32,
                                self.zero_centered, self.need_dx, self.has_weight, self.w_in_smem_f32,
                            )
                            ss1 = ss1 + ss1_b
                            pr1 = pr1 + pr1_b

                    ss0_w = _warp_sum_f32(ss0)
                    ss1_w = _warp_sum_f32(ss1)
                    pr0_w = _warp_sum_f32(pr0) if cutlass.const_expr(self.need_dx) else cutlass.Float32(0.0)
                    pr1_w = _warp_sum_f32(pr1) if cutlass.const_expr(self.need_dx) else cutlass.Float32(0.0)

                    buf_off = cutlass.Uint32(buf * 256)
                    if lane_id == cutlass.Int32(0):
                        _st_shared_f32(smem_u32 + buf_off + cutlass.Uint32(warp_id * 4), ss0_w)
                        _st_shared_f32(smem_u32 + buf_off + cutlass.Uint32((32 + warp_id) * 4), ss1_w)
                        if cutlass.const_expr(self.need_dx):
                            _st_shared_f32(smem_u32 + buf_off + cutlass.Uint32((16 + warp_id) * 4), pr0_w)
                            _st_shared_f32(smem_u32 + buf_off + cutlass.Uint32((48 + warp_id) * 4), pr1_w)
                    cute.arch.barrier()

                    s0_i = cutlass.Float32(0.0)
                    s1_i = cutlass.Float32(0.0)
                    p0_i = cutlass.Float32(0.0)
                    p1_i = cutlass.Float32(0.0)
                    if lane_id < cutlass.Int32(self.num_warps):
                        s0_i = _ld_shared_f32(smem_u32 + buf_off + cutlass.Uint32(lane_id * 4))
                        s1_i = _ld_shared_f32(smem_u32 + buf_off + cutlass.Uint32((32 + lane_id) * 4))
                        if cutlass.const_expr(self.need_dx):
                            p0_i = _ld_shared_f32(smem_u32 + buf_off + cutlass.Uint32((16 + lane_id) * 4))
                            p1_i = _ld_shared_f32(smem_u32 + buf_off + cutlass.Uint32((48 + lane_id) * 4))
                    ss0_t = _warp_sum_f32(s0_i)
                    ss1_t = _warp_sum_f32(s1_i)
                    pr0_t = _warp_sum_f32(p0_i) if cutlass.const_expr(self.need_dx) else cutlass.Float32(0.0)
                    pr1_t = _warp_sum_f32(p1_i) if cutlass.const_expr(self.need_dx) else cutlass.Float32(0.0)
                    buf = cutlass.Int32(1) - buf

                    ir0 = _rsqrt_rn(ss0_t * inv_d + eps)
                    k0 = (ir0 * ir0) * (pr0_t * inv_d) if cutlass.const_expr(self.need_dx) else cutlass.Float32(0.0)

                    # Emit Row 0
                    xu0, xu1, xu2, xu3 = _ld_shared_v4_u32(s0 + c0_u32)
                    gu0, gu1, gu2, gu3 = _ld_shared_v4_u32(s0 + xg_off_u32 + c0_u32)
                    d0_0, d0_1, d0_2, d0_3, d0_4, d0_5, d0_6, d0_7 = _emit_chunk(
                        xu0, xu1, xu2, xu3, gu0, gu1, gu2, gu3,
                        w0_0, w0_1, w0_2, w0_3, w_smem_u32 + c0_f32_u32,
                        self.zero_centered, ir0, k0, dx_ptr + c0_i64,
                        d0_0, d0_1, d0_2, d0_3, d0_4, d0_5, d0_6, d0_7,
                        self.need_dx, self.need_dw, self.has_weight, self.w_in_smem_f32,
                        ga_ptr + c0_i64, self.has_grad_added,
                    )
                    if cutlass.const_expr(self.all_c1) or has_c1:
                        xu0, xu1, xu2, xu3 = _ld_shared_v4_u32(s0 + c1_u32)
                        gu0, gu1, gu2, gu3 = _ld_shared_v4_u32(s0 + xg_off_u32 + c1_u32)
                        d1_0, d1_1, d1_2, d1_3, d1_4, d1_5, d1_6, d1_7 = _emit_chunk(
                            xu0, xu1, xu2, xu3, gu0, gu1, gu2, gu3,
                            w1_0, w1_1, w1_2, w1_3, w_smem_u32 + c1_f32_u32,
                            self.zero_centered, ir0, k0, dx_ptr + c1_i64,
                            d1_0, d1_1, d1_2, d1_3, d1_4, d1_5, d1_6, d1_7,
                            self.need_dx, self.need_dw, self.has_weight, self.w_in_smem_f32,
                            ga_ptr + c1_i64, self.has_grad_added,
                        )

                    # Emit Row 1
                    if has_r1:
                        ir1 = _rsqrt_rn(ss1_t * inv_d + eps)
                        k1 = (ir1 * ir1) * (pr1_t * inv_d) if cutlass.const_expr(self.need_dx) else cutlass.Float32(0.0)
                        xu0, xu1, xu2, xu3 = _ld_shared_v4_u32(s1 + c0_u32)
                        gu0, gu1, gu2, gu3 = _ld_shared_v4_u32(s1 + xg_off_u32 + c0_u32)
                        d0_0, d0_1, d0_2, d0_3, d0_4, d0_5, d0_6, d0_7 = _emit_chunk(
                            xu0, xu1, xu2, xu3, gu0, gu1, gu2, gu3,
                            w0_0, w0_1, w0_2, w0_3, w_smem_u32 + c0_f32_u32,
                            self.zero_centered, ir1, k1, dx_ptr + dx_step_bytes + c0_i64,
                            d0_0, d0_1, d0_2, d0_3, d0_4, d0_5, d0_6, d0_7,
                            self.need_dx, self.need_dw, self.has_weight, self.w_in_smem_f32,
                            ga_ptr + dx_step_bytes + c0_i64, self.has_grad_added,
                        )
                        if cutlass.const_expr(self.all_c1) or has_c1:
                            xu0, xu1, xu2, xu3 = _ld_shared_v4_u32(s1 + c1_u32)
                            gu0, gu1, gu2, gu3 = _ld_shared_v4_u32(s1 + xg_off_u32 + c1_u32)
                            d1_0, d1_1, d1_2, d1_3, d1_4, d1_5, d1_6, d1_7 = _emit_chunk(
                                xu0, xu1, xu2, xu3, gu0, gu1, gu2, gu3,
                                w1_0, w1_1, w1_2, w1_3, w_smem_u32 + c1_f32_u32,
                                self.zero_centered, ir1, k1, dx_ptr + dx_step_bytes + c1_i64,
                                d1_0, d1_1, d1_2, d1_3, d1_4, d1_5, d1_6, d1_7,
                                self.need_dx, self.need_dw, self.has_weight, self.w_in_smem_f32,
                                ga_ptr + dx_step_bytes + c1_i64, self.has_grad_added,
                            )

                    dx_ptr = dx_ptr + dx_step2
                    if cutlass.const_expr(self.has_grad_added):
                        ga_ptr = ga_ptr + dx_step2
                    rd_st = rd_st + cutlass.Int32(1)
                    if rd_st == cutlass.Int32(self.stages):
                        rd_st = cutlass.Int32(0)
                    wr_st = wr_st + cutlass.Int32(1)
                    if wr_st == cutlass.Int32(self.stages):
                        wr_st = cutlass.Int32(0)
                    sl = sl + cutlass.Int32(1)

            if cutlass.const_expr(self.need_dw):
                part_row = mPartial.iterator.toint() + bidx64 * cutlass.Int64(self.width * 4)
                _st_global_v4_f32(part_row + cutlass.Int64(tidx * 32), d0_0, d0_1, d0_2, d0_3)
                _st_global_v4_f32(part_row + cutlass.Int64(tidx * 32 + 16), d0_4, d0_5, d0_6, d0_7)
                if cutlass.const_expr(self.all_c1) or has_c1:
                    _st_global_v4_f32(part_row + cutlass.Int64((tidx + self.threads) * 32), d1_0, d1_1, d1_2, d1_3)
                    _st_global_v4_f32(part_row + cutlass.Int64((tidx + self.threads) * 32 + 16), d1_4, d1_5, d1_6, d1_7)
                cute.arch.griddepcontrol_launch_dependents()

    class _Sm100RmsNormBwdNarrow(_Sm100RmsNormBwdBase):
        """1-warp-per-row SM100 CuTe DSL narrow RMSNorm backward (H in {256, 512})."""

        def __init__(
            self,
            width: int,
            has_weight: bool,
            zero_centered: bool,
            w_is_fp32: bool,
            w_packed_bf16: bool,
            need_dx: bool,
            need_dw: bool,
            has_3d_stride: bool,
        ) -> None:
            num_warps, stages, _ = _NARROW_SCHEDULES[width]
            self.width = width
            self.two_chunks = width == 512
            self.num_warps = num_warps
            self.threads = num_warps * 32
            self.stages = stages
            self.has_weight = has_weight
            self.zero_centered = zero_centered and has_weight
            self.w_is_fp32 = w_is_fp32 and has_weight
            self.w_packed_bf16 = w_packed_bf16 or (not self.w_is_fp32)
            self.w_in_smem_f32 = has_weight and need_dx and (not self.w_packed_bf16)
            self.need_dx = need_dx
            self.need_dw = need_dw and has_weight
            self.has_3d_stride = has_3d_stride
            self.reduce_ctas = width // 32
            self.stage2_warps = _STAGE2_WARPS

        @cute.jit
        def __call__(
            self,
            mX,
            mG,
            mW,
            mDX,
            mPartial,
            mDW,
            m64,
            x_rs_elems,
            x_ts_elems,
            x_heads,
            g_rs_elems,
            g_ts_elems,
            g_heads,
            eps,
            cast_dw_bf16,
            groups,
            stream,
        ):
            self.stage1_kernel(
                mX,
                mG,
                mW,
                mDX,
                mPartial,
                m64,
                x_rs_elems,
                x_ts_elems,
                x_heads,
                g_rs_elems,
                g_ts_elems,
                g_heads,
                eps,
                groups,
            ).launch(
                grid=(groups, 1, 1),
                block=(self.threads, 1, 1),
                stream=stream,
                use_pdl=self.need_dw,
            )
            if cutlass.const_expr(self.need_dw):
                self.stage2_kernel(
                    mPartial,
                    mDW,
                    groups,
                    cast_dw_bf16,
                ).launch(
                    grid=(self.reduce_ctas, 1, 1),
                    block=(self.stage2_warps * 32, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )

        @cute.kernel
        def stage1_kernel(
            self,
            mX,
            mG,
            mW,
            mDX,
            mPartial,
            m64,
            x_rs_elems,
            x_ts_elems,
            x_heads,
            g_rs_elems,
            g_ts_elems,
            g_heads,
            eps,
            groups,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            warp_id = tidx >> 5
            lane_id = tidx & 31

            w_smem_bytes = (self.width * 4) if self.w_in_smem_f32 else 0
            row_bytes = self.width * 4  # X (width*2) + G (width*2)
            pipe_bytes = self.num_warps * self.stages * row_bytes
            epi_bytes = (self.num_warps * self.width * 4) if self.need_dw else 0
            body_bytes = pipe_bytes if pipe_bytes >= epi_bytes else epi_bytes
            total_smem_u8 = w_smem_bytes + body_bytes

            smem_ptr = cute.arch.alloc_smem(cutlass.Uint8, total_smem_u8, alignment=128)
            w_smem_u32 = cutlass.Uint32(smem_ptr.toint())
            body_smem_u32 = w_smem_u32 + cutlass.Uint32(w_smem_bytes)
            warp_pipe_u32 = body_smem_u32 + cutlass.Uint32(warp_id * (self.stages * row_bytes))

            c0_i64 = cutlass.Int64(lane_id * 16)
            c0_u32 = cutlass.Uint32(lane_id * 16)
            c1_lane = lane_id + cutlass.Int32(32)
            c1_i64 = cutlass.Int64((lane_id + 32) * 16)
            c1_u32 = cutlass.Uint32((lane_id + 32) * 16)
            c0_f32_u32 = cutlass.Uint32(lane_id * 32)
            c1_f32_u32 = cutlass.Uint32((lane_id + 32) * 32)
            xg_off_u32 = cutlass.Uint32(self.width * 2)
            row_bytes_u32 = cutlass.Uint32(row_bytes)

            w0_0 = cutlass.Uint32(0)
            w0_1 = cutlass.Uint32(0)
            w0_2 = cutlass.Uint32(0)
            w0_3 = cutlass.Uint32(0)
            w1_0 = cutlass.Uint32(0)
            w1_1 = cutlass.Uint32(0)
            w1_2 = cutlass.Uint32(0)
            w1_3 = cutlass.Uint32(0)

            # Wait on any preceding PDL producer before the first global load (mW/mX/mG).
            if cutlass.const_expr(self.need_dw):
                cute.arch.griddepcontrol_wait()

            if cutlass.const_expr(self.need_dx and self.has_weight):
                w_gmem = mW.iterator.toint()
                if cutlass.const_expr(self.w_in_smem_f32):
                    if warp_id == cutlass.Int32(0):
                        wf0, wf1, wf2, wf3 = _ld_global_v4_f32(w_gmem + cutlass.Int64(lane_id * 32))
                        wf4, wf5, wf6, wf7 = _ld_global_v4_f32(w_gmem + cutlass.Int64(lane_id * 32 + 16))
                        if cutlass.const_expr(self.zero_centered):
                            one = cutlass.Float32(1.0)
                            wf0 = wf0 + one
                            wf1 = wf1 + one
                            wf2 = wf2 + one
                            wf3 = wf3 + one
                            wf4 = wf4 + one
                            wf5 = wf5 + one
                            wf6 = wf6 + one
                            wf7 = wf7 + one
                        _st_shared_v4_f32(w_smem_u32 + c0_f32_u32, wf0, wf1, wf2, wf3)
                        _st_shared_v4_f32(w_smem_u32 + c0_f32_u32 + cutlass.Uint32(16), wf4, wf5, wf6, wf7)
                        if cutlass.const_expr(self.two_chunks):
                            wf0, wf1, wf2, wf3 = _ld_global_v4_f32(w_gmem + cutlass.Int64(c1_lane * 32))
                            wf4, wf5, wf6, wf7 = _ld_global_v4_f32(w_gmem + cutlass.Int64(c1_lane * 32 + 16))
                            if cutlass.const_expr(self.zero_centered):
                                one = cutlass.Float32(1.0)
                                wf0 = wf0 + one
                                wf1 = wf1 + one
                                wf2 = wf2 + one
                                wf3 = wf3 + one
                                wf4 = wf4 + one
                                wf5 = wf5 + one
                                wf6 = wf6 + one
                                wf7 = wf7 + one
                            _st_shared_v4_f32(w_smem_u32 + c1_f32_u32, wf0, wf1, wf2, wf3)
                            _st_shared_v4_f32(w_smem_u32 + c1_f32_u32 + cutlass.Uint32(16), wf4, wf5, wf6, wf7)
                    cute.arch.barrier()
                elif cutlass.const_expr(self.w_is_fp32):
                    wf0, wf1, wf2, wf3 = _ld_global_v4_f32(w_gmem + cutlass.Int64(lane_id * 32))
                    wf4, wf5, wf6, wf7 = _ld_global_v4_f32(w_gmem + cutlass.Int64(lane_id * 32 + 16))
                    w0_0 = _pack_bf16x2(wf0, wf1)
                    w0_1 = _pack_bf16x2(wf2, wf3)
                    w0_2 = _pack_bf16x2(wf4, wf5)
                    w0_3 = _pack_bf16x2(wf6, wf7)
                    if cutlass.const_expr(self.two_chunks):
                        wf0, wf1, wf2, wf3 = _ld_global_v4_f32(w_gmem + cutlass.Int64(c1_lane * 32))
                        wf4, wf5, wf6, wf7 = _ld_global_v4_f32(w_gmem + cutlass.Int64(c1_lane * 32 + 16))
                        w1_0 = _pack_bf16x2(wf0, wf1)
                        w1_1 = _pack_bf16x2(wf2, wf3)
                        w1_2 = _pack_bf16x2(wf4, wf5)
                        w1_3 = _pack_bf16x2(wf6, wf7)
                else:
                    w0_0, w0_1, w0_2, w0_3 = _ld_global_v4_u32(w_gmem + c0_i64)
                    if cutlass.const_expr(self.two_chunks):
                        w1_0, w1_1, w1_2, w1_3 = _ld_global_v4_u32(w_gmem + c1_i64)

            d0_0 = cutlass.Float32(0.0)
            d0_1 = cutlass.Float32(0.0)
            d0_2 = cutlass.Float32(0.0)
            d0_3 = cutlass.Float32(0.0)
            d0_4 = cutlass.Float32(0.0)
            d0_5 = cutlass.Float32(0.0)
            d0_6 = cutlass.Float32(0.0)
            d0_7 = cutlass.Float32(0.0)
            d1_0 = cutlass.Float32(0.0)
            d1_1 = cutlass.Float32(0.0)
            d1_2 = cutlass.Float32(0.0)
            d1_3 = cutlass.Float32(0.0)
            d1_4 = cutlass.Float32(0.0)
            d1_5 = cutlass.Float32(0.0)
            d1_6 = cutlass.Float32(0.0)
            d1_7 = cutlass.Float32(0.0)

            inv_d = cutlass.Float32(1.0 / float(self.width))
            x_rs_bytes = x_rs_elems * cutlass.Int64(2)
            x_ts_bytes = x_ts_elems * cutlass.Int64(2)
            g_rs_bytes = g_rs_elems * cutlass.Int64(2)
            g_ts_bytes = g_ts_elems * cutlass.Int64(2)
            dx_rs_bytes = cutlass.Int64(self.width * 2)
            groups64 = cutlass.Int64(groups)
            bidx64 = cutlass.Int64(bidx)
            nw64 = cutlass.Int64(self.num_warps)
            wid64 = cutlass.Int64(warp_id)
            x_heads64 = cutlass.Int64(x_heads)
            g_heads64 = cutlass.Int64(g_heads)

            # Contiguous tile chunks per CTA for DRAM/TLB locality; each warp owns
            # rows r_start, r_start + num_warps, ... strictly within its CTA's chunk.
            total_tiles = (m64 + nw64 - cutlass.Int64(1)) // nw64
            base_tiles = total_tiles // groups64
            rem_tiles = total_tiles - base_tiles * groups64
            extra = cutlass.Int64(1) if bidx64 < rem_tiles else cutlass.Int64(0)
            my_tiles = base_tiles + extra
            start_tile = bidx64 * base_tiles + (bidx64 if bidx64 < rem_tiles else rem_tiles)
            r_start = start_tile * nw64 + wid64
            r_end = (start_tile + my_tiles) * nw64
            if r_end > m64:
                r_end = m64
            n_iters = cutlass.Int32(0)
            if r_start < r_end:
                n_iters = cutlass.Int32((r_end - cutlass.Int64(1) - r_start) // nw64 + cutlass.Int64(1))

            x_base = mX.iterator.toint()
            g_base = mG.iterator.toint()
            x_step_bytes = nw64 * x_rs_bytes
            g_step_bytes = nw64 * g_rs_bytes
            dx_step_bytes = nw64 * dx_rs_bytes

            pref_x = x_base + r_start * x_rs_bytes
            pref_g = g_base + r_start * g_rs_bytes
            pref_row = r_start
            dx_ptr = cutlass.Int64(0)
            if cutlass.const_expr(self.need_dx):
                dx_ptr = mDX.iterator.toint() + r_start * dx_rs_bytes

            pre_cnt = cutlass.Int32(0)
            for st in cutlass.range_constexpr(self.stages - 1):
                if pre_cnt < n_iters:
                    dst = warp_pipe_u32 + cutlass.Uint32(st * row_bytes)
                    if cutlass.const_expr(self.has_3d_stride):
                        xa = x_base + pref_row * x_rs_bytes
                        if x_heads > cutlass.Int32(0):
                            x_tok = pref_row // x_heads64
                            x_hd = pref_row - x_tok * x_heads64
                            xa = x_base + x_tok * x_ts_bytes + x_hd * x_rs_bytes
                        ga = g_base + pref_row * g_rs_bytes
                        if g_heads > cutlass.Int32(0):
                            g_tok = pref_row // g_heads64
                            g_hd = pref_row - g_tok * g_heads64
                            ga = g_base + g_tok * g_ts_bytes + g_hd * g_rs_bytes
                        _cp_async_cg_256(dst + c0_u32, xa + c0_i64)
                        _cp_async_cg_256(dst + xg_off_u32 + c0_u32, ga + c0_i64)
                        if cutlass.const_expr(self.two_chunks):
                            _cp_async_cg_256(dst + c1_u32, xa + c1_i64)
                            _cp_async_cg_256(dst + xg_off_u32 + c1_u32, ga + c1_i64)
                        pref_row = pref_row + nw64
                    else:
                        _cp_async_cg_256(dst + c0_u32, pref_x + c0_i64)
                        _cp_async_cg_256(dst + xg_off_u32 + c0_u32, pref_g + c0_i64)
                        if cutlass.const_expr(self.two_chunks):
                            _cp_async_cg_256(dst + c1_u32, pref_x + c1_i64)
                            _cp_async_cg_256(dst + xg_off_u32 + c1_u32, pref_g + c1_i64)
                        pref_x = pref_x + x_step_bytes
                        pref_g = pref_g + g_step_bytes
                _cp_async_commit()
                pre_cnt = pre_cnt + cutlass.Int32(1)

            rd_st = cutlass.Int32(0)
            wr_st = cutlass.Int32(self.stages - 1)
            it = cutlass.Int32(0)
            while it < n_iters:
                if pre_cnt < n_iters:
                    dst = warp_pipe_u32 + cutlass.Uint32(wr_st) * row_bytes_u32
                    if cutlass.const_expr(self.has_3d_stride):
                        xa = x_base + pref_row * x_rs_bytes
                        if x_heads > cutlass.Int32(0):
                            x_tok = pref_row // x_heads64
                            x_hd = pref_row - x_tok * x_heads64
                            xa = x_base + x_tok * x_ts_bytes + x_hd * x_rs_bytes
                        ga = g_base + pref_row * g_rs_bytes
                        if g_heads > cutlass.Int32(0):
                            g_tok = pref_row // g_heads64
                            g_hd = pref_row - g_tok * g_heads64
                            ga = g_base + g_tok * g_ts_bytes + g_hd * g_rs_bytes
                        _cp_async_cg_256(dst + c0_u32, xa + c0_i64)
                        _cp_async_cg_256(dst + xg_off_u32 + c0_u32, ga + c0_i64)
                        if cutlass.const_expr(self.two_chunks):
                            _cp_async_cg_256(dst + c1_u32, xa + c1_i64)
                            _cp_async_cg_256(dst + xg_off_u32 + c1_u32, ga + c1_i64)
                        pref_row = pref_row + nw64
                    else:
                        _cp_async_cg_256(dst + c0_u32, pref_x + c0_i64)
                        _cp_async_cg_256(dst + xg_off_u32 + c0_u32, pref_g + c0_i64)
                        if cutlass.const_expr(self.two_chunks):
                            _cp_async_cg_256(dst + c1_u32, pref_x + c1_i64)
                            _cp_async_cg_256(dst + xg_off_u32 + c1_u32, pref_g + c1_i64)
                        pref_x = pref_x + x_step_bytes
                        pref_g = pref_g + g_step_bytes
                    pre_cnt = pre_cnt + cutlass.Int32(1)
                _cp_async_commit()
                _cp_async_wait_group(self.stages - 1)

                base_s = warp_pipe_u32 + cutlass.Uint32(rd_st) * row_bytes_u32
                x0_0, x0_1, x0_2, x0_3 = _ld_shared_v4_u32(base_s + c0_u32)
                g0_0, g0_1, g0_2, g0_3 = _ld_shared_v4_u32(base_s + xg_off_u32 + c0_u32)
                ss, pr = _dot_chunk(
                    x0_0, x0_1, x0_2, x0_3,
                    g0_0, g0_1, g0_2, g0_3,
                    w0_0, w0_1, w0_2, w0_3,
                    w_smem_u32 + c0_f32_u32,
                    self.zero_centered,
                    self.need_dx,
                    self.has_weight,
                    self.w_in_smem_f32,
                )
                x1_0 = cutlass.Uint32(0)
                x1_1 = cutlass.Uint32(0)
                x1_2 = cutlass.Uint32(0)
                x1_3 = cutlass.Uint32(0)
                g1_0 = cutlass.Uint32(0)
                g1_1 = cutlass.Uint32(0)
                g1_2 = cutlass.Uint32(0)
                g1_3 = cutlass.Uint32(0)
                if cutlass.const_expr(self.two_chunks):
                    x1_0, x1_1, x1_2, x1_3 = _ld_shared_v4_u32(base_s + c1_u32)
                    g1_0, g1_1, g1_2, g1_3 = _ld_shared_v4_u32(base_s + xg_off_u32 + c1_u32)
                    ss1, pr1 = _dot_chunk(
                        x1_0, x1_1, x1_2, x1_3,
                        g1_0, g1_1, g1_2, g1_3,
                        w1_0, w1_1, w1_2, w1_3,
                        w_smem_u32 + c1_f32_u32,
                        self.zero_centered,
                        self.need_dx,
                        self.has_weight,
                        self.w_in_smem_f32,
                    )
                    ss = ss + ss1
                    pr = pr + pr1

                # Pure warp-shuffle reduction: zero bar.sync in the main loop!
                ss_t = _warp_sum_f32(ss)
                ir = _rsqrt_rn(ss_t * inv_d + eps)
                k_sc = cutlass.Float32(0.0)
                if cutlass.const_expr(self.need_dx):
                    pr_t = _warp_sum_f32(pr)
                    k_sc = (ir * ir) * (pr_t * inv_d)

                d0_0, d0_1, d0_2, d0_3, d0_4, d0_5, d0_6, d0_7 = _emit_chunk(
                    x0_0, x0_1, x0_2, x0_3,
                    g0_0, g0_1, g0_2, g0_3,
                    w0_0, w0_1, w0_2, w0_3,
                    w_smem_u32 + c0_f32_u32,
                    self.zero_centered,
                    ir, k_sc, dx_ptr + c0_i64,
                    d0_0, d0_1, d0_2, d0_3, d0_4, d0_5, d0_6, d0_7,
                    self.need_dx,
                    self.need_dw,
                    self.has_weight,
                    self.w_in_smem_f32,
                )
                if cutlass.const_expr(self.two_chunks):
                    d1_0, d1_1, d1_2, d1_3, d1_4, d1_5, d1_6, d1_7 = _emit_chunk(
                        x1_0, x1_1, x1_2, x1_3,
                        g1_0, g1_1, g1_2, g1_3,
                        w1_0, w1_1, w1_2, w1_3,
                        w_smem_u32 + c1_f32_u32,
                        self.zero_centered,
                        ir, k_sc, dx_ptr + c1_i64,
                        d1_0, d1_1, d1_2, d1_3, d1_4, d1_5, d1_6, d1_7,
                        self.need_dx,
                        self.need_dw,
                        self.has_weight,
                        self.w_in_smem_f32,
                    )

                dx_ptr = dx_ptr + dx_step_bytes
                if cutlass.const_expr(self.stages == 2):
                    rd_st = cutlass.Int32(1) - rd_st
                    wr_st = cutlass.Int32(1) - wr_st
                else:
                    rd_st = rd_st + cutlass.Int32(1)
                    if rd_st == cutlass.Int32(self.stages):
                        rd_st = cutlass.Int32(0)
                    wr_st = wr_st + cutlass.Int32(1)
                    if wr_st == cutlass.Int32(self.stages):
                        wr_st = cutlass.Int32(0)
                it = it + cutlass.Int32(1)

            if cutlass.const_expr(self.need_dw):
                _cp_async_wait_group(0)
                cute.arch.barrier()
                dw_row_bytes = self.width * 4
                if warp_id > cutlass.Int32(0):
                    w_off = body_smem_u32 + cutlass.Uint32(warp_id * dw_row_bytes)
                    _st_shared_v4_f32(w_off + c0_f32_u32, d0_0, d0_1, d0_2, d0_3)
                    _st_shared_v4_f32(w_off + c0_f32_u32 + cutlass.Uint32(16), d0_4, d0_5, d0_6, d0_7)
                    if cutlass.const_expr(self.two_chunks):
                        _st_shared_v4_f32(w_off + c1_f32_u32, d1_0, d1_1, d1_2, d1_3)
                        _st_shared_v4_f32(w_off + c1_f32_u32 + cutlass.Uint32(16), d1_4, d1_5, d1_6, d1_7)
                cute.arch.barrier()
                if warp_id == cutlass.Int32(0):
                    for wi in cutlass.range_constexpr(1, self.num_warps):
                        w_off = body_smem_u32 + cutlass.Uint32(wi * dw_row_bytes)
                        t0, t1, t2, t3 = _ld_shared_v4_f32(w_off + c0_f32_u32)
                        t4, t5, t6, t7 = _ld_shared_v4_f32(w_off + c0_f32_u32 + cutlass.Uint32(16))
                        d0_0 = d0_0 + t0
                        d0_1 = d0_1 + t1
                        d0_2 = d0_2 + t2
                        d0_3 = d0_3 + t3
                        d0_4 = d0_4 + t4
                        d0_5 = d0_5 + t5
                        d0_6 = d0_6 + t6
                        d0_7 = d0_7 + t7
                        if cutlass.const_expr(self.two_chunks):
                            t0, t1, t2, t3 = _ld_shared_v4_f32(w_off + c1_f32_u32)
                            t4, t5, t6, t7 = _ld_shared_v4_f32(w_off + c1_f32_u32 + cutlass.Uint32(16))
                            d1_0 = d1_0 + t0
                            d1_1 = d1_1 + t1
                            d1_2 = d1_2 + t2
                            d1_3 = d1_3 + t3
                            d1_4 = d1_4 + t4
                            d1_5 = d1_5 + t5
                            d1_6 = d1_6 + t6
                            d1_7 = d1_7 + t7
                    part_row = mPartial.iterator.toint() + bidx64 * cutlass.Int64(dw_row_bytes)
                    _st_global_v4_f32(part_row + cutlass.Int64(lane_id * 32), d0_0, d0_1, d0_2, d0_3)
                    _st_global_v4_f32(part_row + cutlass.Int64(lane_id * 32 + 16), d0_4, d0_5, d0_6, d0_7)
                    if cutlass.const_expr(self.two_chunks):
                        _st_global_v4_f32(part_row + cutlass.Int64(c1_lane * 32), d1_0, d1_1, d1_2, d1_3)
                        _st_global_v4_f32(part_row + cutlass.Int64(c1_lane * 32 + 16), d1_4, d1_5, d1_6, d1_7)
                cute.arch.griddepcontrol_launch_dependents()

    return _Sm100RmsNormBwdWide, _Sm100RmsNormBwdNarrow


def _get_cute_bwd_runner(
    width: int,
    has_weight: bool,
    zero_centered: bool,
    w_is_fp32: bool,
    w_packed_bf16: bool,
    need_dx: bool,
    need_dw: bool,
    has_grad_added: bool = False,
) -> Any:
    eff_zc = bool(zero_centered and has_weight)
    w_fp32 = bool(w_is_fp32 and has_weight)
    eff_need_dw = bool(need_dw and has_weight)
    eff_w_packed = bool(w_packed_bf16 or (not w_fp32))
    eff_ga = bool(has_grad_added and need_dx)
    key = (
        "wide",
        width,
        bool(has_weight),
        eff_zc,
        w_fp32,
        eff_w_packed,
        bool(need_dx),
        eff_need_dw,
        eff_ga,
        _WIDTH_SCHEDULES[width],
        _STAGE2_WARPS,
    )
    cache = _compiled_cache()
    runner = cache.get(key)
    if runner is not None:
        return runner
    with _COMPILE_LOCK:
        runner = cache.get(key)
        if runner is not None:
            return runner

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            holder = _cute_bwd_cls_holder()
            if holder[0] is None:
                holder[0] = _build_cute_bwd_class()
            cls = holder[0][0]

            bf16 = cutlass.BFloat16
            f32 = cutlass.Float32
            wdtype = f32 if w_fp32 else bf16
            m_sym = cute.sym_int()
            sx_sym = cute.sym_int(divisibility=8)
            sg_sym = cute.sym_int(divisibility=8)
            g_sym = cute.sym_int()

            mX = cute.runtime.make_fake_tensor(bf16, (m_sym, width), stride=(sx_sym, 1), assumed_align=16)
            mG = cute.runtime.make_fake_tensor(bf16, (m_sym, width), stride=(sg_sym, 1), assumed_align=16)
            mW = cute.runtime.make_fake_tensor(wdtype, (width,), stride=(1,), assumed_align=16)
            mDX = (
                cute.runtime.make_fake_tensor(bf16, (m_sym, width), stride=(width, 1), assumed_align=16)
                if need_dx
                else cute.runtime.make_fake_tensor(bf16, (m_sym, width), stride=(sx_sym, 1), assumed_align=16)
            )
            mGA = (
                cute.runtime.make_fake_tensor(bf16, (m_sym, width), stride=(width, 1), assumed_align=16)
                if eff_ga
                else cute.runtime.make_fake_tensor(bf16, (m_sym, width), stride=(sx_sym, 1), assumed_align=16)
            )
            mP = (
                cute.runtime.make_fake_tensor(f32, (g_sym, width), stride=(width, 1), assumed_align=16)
                if eff_need_dw
                else cute.runtime.make_fake_tensor(bf16, (m_sym, width), stride=(sx_sym, 1), assumed_align=16)
            )
            mDW = (
                cute.runtime.make_fake_tensor(wdtype, (width,), stride=(1,), assumed_align=16)
                if eff_need_dw
                else cute.runtime.make_fake_tensor(bf16, (width,), stride=(1,), assumed_align=16)
            )

            obj = cls(
                width=width,
                has_weight=has_weight,
                zero_centered=eff_zc,
                w_is_fp32=w_fp32,
                w_packed_bf16=eff_w_packed,
                need_dx=need_dx,
                need_dw=eff_need_dw,
                has_grad_added=eff_ga,
            )
            return cute.compile(
                obj,
                mX,
                mG,
                mW,
                mDX,
                mGA,
                mP,
                mDW,
                f32(1e-6),
                cutlass.Int32(0),
                cutlass.Int32(1),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )

        runner = load_or_compile_cute_aot(
            key_parts=("sm100_rms_norm_bwd_wide_v3", *key),
            source_files=(
                Path(__file__),
                Path(__file__).with_name("cute_ptx_math.py"),
                Path(__file__).with_name("cute_ptx_mem.py"),
            ),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        cache[key] = runner
        return runner


def _get_cute_bwd_narrow_runner(
    width: int,
    has_weight: bool,
    zero_centered: bool,
    w_is_fp32: bool,
    w_packed_bf16: bool,
    need_dx: bool,
    need_dw: bool,
    has_3d_stride: bool,
) -> Any:
    eff_zc = bool(zero_centered and has_weight)
    w_fp32 = bool(w_is_fp32 and has_weight)
    eff_need_dw = bool(need_dw and has_weight)
    eff_w_packed = bool(w_packed_bf16 or (not w_fp32))
    key = (
        "narrow",
        width,
        bool(has_weight),
        eff_zc,
        w_fp32,
        eff_w_packed,
        bool(need_dx),
        eff_need_dw,
        bool(has_3d_stride),
        _NARROW_SCHEDULES[width],
        _STAGE2_WARPS,
    )
    cache = _compiled_cache()
    runner = cache.get(key)
    if runner is not None:
        return runner
    with _COMPILE_LOCK:
        runner = cache.get(key)
        if runner is not None:
            return runner

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            holder = _cute_bwd_cls_holder()
            if holder[0] is None:
                holder[0] = _build_cute_bwd_class()
            cls = holder[0][1]

            bf16 = cutlass.BFloat16
            f32 = cutlass.Float32
            wdtype = f32 if w_fp32 else bf16
            g_sym = cute.sym_int()

            # Stage 1 addresses mX/mG/mDX via explicit Int64 base + strides so
            # contiguous, uniform-stride, and 3D [T, HEADS, D] views share one ABI.
            mX = cute.runtime.make_fake_tensor(bf16, (1, width), stride=(width, 1), assumed_align=16)
            mG = cute.runtime.make_fake_tensor(bf16, (1, width), stride=(width, 1), assumed_align=16)
            mW = cute.runtime.make_fake_tensor(wdtype, (width,), stride=(1,), assumed_align=16)
            mDX = cute.runtime.make_fake_tensor(bf16, (1, width), stride=(width, 1), assumed_align=16)
            mP = (
                cute.runtime.make_fake_tensor(f32, (g_sym, width), stride=(width, 1), assumed_align=16)
                if eff_need_dw
                else cute.runtime.make_fake_tensor(bf16, (1, width), stride=(width, 1), assumed_align=16)
            )
            mDW = (
                cute.runtime.make_fake_tensor(wdtype, (width,), stride=(1,), assumed_align=16)
                if eff_need_dw
                else cute.runtime.make_fake_tensor(bf16, (width,), stride=(1,), assumed_align=16)
            )

            obj = cls(
                width=width,
                has_weight=has_weight,
                zero_centered=eff_zc,
                w_is_fp32=w_fp32,
                w_packed_bf16=eff_w_packed,
                need_dx=need_dx,
                need_dw=eff_need_dw,
                has_3d_stride=has_3d_stride,
            )
            return cute.compile(
                obj,
                mX,
                mG,
                mW,
                mDX,
                mP,
                mDW,
                cutlass.Int64(1),
                cutlass.Int64(width),
                cutlass.Int64(0),
                cutlass.Int32(0),
                cutlass.Int64(width),
                cutlass.Int64(0),
                cutlass.Int32(0),
                f32(1e-6),
                cutlass.Int32(0),
                cutlass.Int32(1),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )

        runner = load_or_compile_cute_aot(
            key_parts=("sm100_rms_norm_bwd_narrow_v1", *key),
            source_files=(
                Path(__file__),
                Path(__file__).with_name("cute_ptx_math.py"),
                Path(__file__).with_name("cute_ptx_mem.py"),
            ),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        cache[key] = runner
        return runner


def _as_2d_view(tensor: torch.Tensor, rows: int, width: int, is_contig: bool, row_stride: int) -> torch.Tensor:
    if rows == 1:
        return tensor.as_strided((1, width), (width, 1), tensor.storage_offset())
    if is_contig:
        return tensor.reshape(rows, width)
    return tensor.as_strided((rows, width), (row_stride, 1), tensor.storage_offset())


def _as_base_2d_view(tensor: torch.Tensor, width: int) -> torch.Tensor:
    """Zero-copy (1, width) view anchoring the tensor's exact base data_ptr()."""
    return tensor.as_strided((1, width), (width, 1), tensor.storage_offset())


def sm100_cute_rms_norm_backward_wide(
    x: torch.Tensor,
    g: torch.Tensor,
    w: torch.Tensor | None,
    dx: torch.Tensor | None,
    dw: torch.Tensor | None,
    rows: int,
    width: int,
    eps: float,
    *,
    x_contig: bool,
    x_rs: int,
    g_contig: bool,
    g_rs: int,
    has_weight: bool,
    zero_centered: bool,
    round_weight_to_input: bool,
    cast_dw_to_input_dtype: bool,
    need_dx: bool,
    need_dw: bool,
    grad_added: torch.Tensor | None = None,
) -> bool:
    """Launch SM100 CuTe DSL wide RMSNorm backward into preallocated ``dx`` / ``dw``.

    Returns ``True`` when ``grad_added`` was fused into the CuTe kernel epilogue.
    """
    torch.cuda.set_device(x.device)
    x_2d = _as_2d_view(x, rows, width, x_contig, x_rs)
    g_2d = _as_2d_view(g, rows, width, g_contig, g_rs)
    dummy_1d = x_2d[0]
    dx_2d = dx.reshape(rows, width) if (need_dx and dx is not None) else x_2d
    has_ga = bool(
        need_dx
        and grad_added is not None
        and grad_added.dtype is torch.bfloat16
        and grad_added.is_contiguous()
        and (grad_added.data_ptr() & 15) == 0
    )
    ga_2d = grad_added.reshape(rows, width) if has_ga else x_2d
    w_arg = w if (has_weight and w is not None) else dummy_1d
    w_is_fp32 = bool(has_weight and w is not None and w.dtype is torch.float32)
    w_packed_bf16 = bool((not w_is_fp32) or round_weight_to_input)
    sm_count = _arch_sm_count(x.device)
    groups = _select_groups(rows, width, sm_count, need_dw=need_dw)
    partial = (
        torch.empty((groups, width), device=x.device, dtype=torch.float32)
        if need_dw
        else x_2d
    )
    dw_arg = dw if (need_dw and dw is not None) else dummy_1d
    runner = _get_cute_bwd_runner(
        width,
        has_weight,
        zero_centered,
        w_is_fp32,
        w_packed_bf16,
        need_dx,
        need_dw,
        has_grad_added=has_ga,
    )
    runner(
        x_2d,
        g_2d,
        w_arg,
        dx_2d,
        ga_2d,
        partial,
        dw_arg,
        float(eps),
        1 if cast_dw_to_input_dtype else 0,
        groups,
    )
    return has_ga


def sm100_cute_rms_norm_backward_narrow(
    x: torch.Tensor,
    g: torch.Tensor,
    w: torch.Tensor | None,
    dx: torch.Tensor | None,
    dw: torch.Tensor | None,
    rows: int,
    width: int,
    eps: float,
    *,
    x_rs: int,
    x_ts: int,
    x_heads: int,
    g_rs: int,
    g_ts: int,
    g_heads: int,
    has_weight: bool,
    zero_centered: bool,
    round_weight_to_input: bool,
    cast_dw_to_input_dtype: bool,
    need_dx: bool,
    need_dw: bool,
) -> None:
    """Launch SM100 CuTe DSL narrow RMSNorm backward (H in {256, 512}) into ``dx`` / ``dw``."""
    torch.cuda.set_device(x.device)
    x_base = _as_base_2d_view(x, width)
    g_base = _as_base_2d_view(g, width)
    dummy_1d = x_base[0]
    dx_base = _as_base_2d_view(dx, width) if (need_dx and dx is not None) else x_base
    w_arg = w if (has_weight and w is not None) else dummy_1d
    w_is_fp32 = bool(has_weight and w is not None and w.dtype is torch.float32)
    w_packed_bf16 = bool((not w_is_fp32) or round_weight_to_input)
    has_3d_stride = bool(x_heads != 0 or g_heads != 0)
    sm_count = _arch_sm_count(x.device)
    groups = _select_narrow_groups(rows, width, sm_count, need_dw=need_dw)
    partial = (
        torch.empty((groups, width), device=x.device, dtype=torch.float32)
        if need_dw
        else x_base
    )
    dw_arg = dw if (need_dw and dw is not None) else dummy_1d
    runner = _get_cute_bwd_narrow_runner(
        width,
        has_weight,
        zero_centered,
        w_is_fp32,
        w_packed_bf16,
        need_dx,
        need_dw,
        has_3d_stride,
    )
    runner(
        x_base,
        g_base,
        w_arg,
        dx_base,
        partial,
        dw_arg,
        int(rows),
        int(x_rs),
        int(x_ts),
        int(x_heads),
        int(g_rs),
        int(g_ts),
        int(g_heads),
        float(eps),
        1 if cast_dw_to_input_dtype else 0,
        groups,
    )


__all__ = [
    "SM100_CUTE_RMS_NORM_BWD_WIDTHS",
    "is_sm100_cute_rms_norm_bwd_eligible",
    "sm100_cute_rms_norm_backward_narrow",
    "sm100_cute_rms_norm_backward_wide",
]
