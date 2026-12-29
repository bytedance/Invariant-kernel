# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 CuTe tcgen05 + TMEM + TMA forward partition state scan (``recompute_h``)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.cpasync as cpasync
import cutlass.cute.nvgpu.tcgen05 as tcgen05
import cutlass.cute.nvgpu.warp as warp
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cute.typing import BFloat16, Float32, Int32, Int64
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as bh
import torch

from ...common import cute_ptx_math as _cute_ptx_math
from ...common.cute_aot_cache import load_or_compile_cute_aot
from ...common.cute_ptx_math import _ex2_ftz
from . import common
from .common import (
    _DESC_K,
    _gdn_compile_opts,
    _DESC_MN_128_R128,
    _DESC_MN_128_R64,
    _DESC_MN_64,
    _IDESC_KMN_64x128,
    _IDESC_MN_128x128,
    _IDESC_MN_64x128,
    _LOG2E,
    _OFFS_K128_64,
    _OFFS_MN128,
    _OFFS_MN64,
    _as_3d_heads,
    _get_h0_dummy,
    _make_sw128_2d,
    _make_sw128_3d,
    _mark_1d,
    _mark_2d,
    _mark_3d_flat,
    _mark_3d_strided,
    _mark_3d_tma,
    _mark_4d_h0,
    _mark_4d_h_tma,
    _store_s128_from_regs,
    _tcgen05_mma_commit_ptx,
    _tma_g2s_3d_at_row,
    _tma_s2g_h_tile,
)


class CutePrepareHSm100:
    """SM100 warp-specialized tcgen05 + TMEM + TMA forward state scan (recompute_h).

    Grid: ``(n_part * H, 1, 1)``, Block: ``(512, 1, 1)`` (4 warpgroups, 0 stack spills):
    - WG 0 (warps 0..3): ``Consumer_S`` — owns FP32 ``S [128, 128]`` in registers + TMEM[0..127],
      publishes BF16 ``sH [2, 128, 128]``, scales ``S *= g_last`` via in-place packed FMUL2.
    - WG 1 (warps 4..7): ``Consumer_X`` — loads ``tX = A^T @ K`` from TMEM[128..255], computes
      ``X = -b * X_raw``, writes BF16 ``sX [64, 128]`` via ``stmatrix``.
    - WG 2 (warps 8..11): ``Consumer_Y`` — computes ``g_rev``, loads ``tY = K @ S`` from
      TMEM[256..383] and ``sV`` via ``ldmatrix``, computes ``Y = g_last * U - g_rev * V`` via
      in-place packed FFMA2, writes BF16 ``sY [64, 128]`` via ``stmatrix``.
    - WG 3 (warps 12..15): ``Producer`` —
      - Warp 12: issues ``X_raw = A^T @ K``, ``U = K @ S``, ``S += X^T @ Y`` via inline PTX
        ``tcgen05.mma`` (0 UR spills).
      - Warp 13: TMA G2S loads ``K, V, A`` (or SIMT tail load for ``K`` on partial last chunk).
      - Warp 14: loads scalar ``g, b`` (and SIMT tail load for ``V, A`` on partial last chunk).
      - Warp 15: TMA S2G stores ``sH[hst] -> h[ch_base + ci, i_hv]``.
    """

    def __init__(self, *, Hg: int, H: int, has_h0: bool, num_stages: int = 3):
        self.Hg = int(Hg)
        self.H = int(H)
        self.rep = self.H // self.Hg
        self.has_h0 = bool(has_h0)
        self.num_stages = int(num_stages)

    @cute.jit
    def __call__(
        self,
        n_part: Int32,
        mK_tma_in: cute.Tensor,     # [T, 128, Hg] BF16
        mV_tma_in: cute.Tensor,     # [T, 128, H] BF16
        mA_tma_in: cute.Tensor,     # [T, 64, H] BF16
        mH_tma_in: cute.Tensor,     # [128, 128, H, n_chunks] BF16
        mK_flat: cute.Tensor,       # [T, Hg, 128] BF16 (tail fallback)
        mV_flat: cute.Tensor,       # [T, H, 128] BF16 (tail fallback)
        mA_flat: cute.Tensor,       # [T, H, 64] BF16 (tail fallback)
        mG: cute.Tensor,            # [T, H] FP32
        mB: cute.Tensor,            # [T, H] BF16
        mH0: cute.Tensor,           # [n_part_or_1, H, 128, 128] FP32
        mCpCu: cute.Tensor,         # [n_part + 1] Int32
        mCpChOff: cute.Tensor,      # [n_part + 1] Int64
        stream,
    ):
        # tcgen05 TiledMmas (for TMEM accumulator C layouts)
        mma_x = bh.make_trivial_tiled_mma(
            BFloat16, BFloat16, OperandMajorMode.MN, OperandMajorMode.MN,
            Float32, tcgen05.CtaGroup.ONE, (64, 128),
        )
        mma_u = bh.make_trivial_tiled_mma(
            BFloat16, BFloat16, OperandMajorMode.K, OperandMajorMode.MN,
            Float32, tcgen05.CtaGroup.ONE, (64, 128),
        )
        mma_s = bh.make_trivial_tiled_mma(
            BFloat16, BFloat16, OperandMajorMode.MN, OperandMajorMode.MN,
            Float32, tcgen05.CtaGroup.ONE, (128, 128),
        )

        # Canonical SW128 SMEM layouts
        sK_2d = _make_sw128_2d(64, 128)
        sV_2d = _make_sw128_2d(64, 128)
        sA_2d = _make_sw128_2d(64, 64)
        sH_2d = _make_sw128_2d(128, 128)

        sK_layout = _make_sw128_3d(64, 128, self.num_stages)
        sV_layout = _make_sw128_3d(64, 128, self.num_stages)
        sA_layout = _make_sw128_3d(64, 64, self.num_stages)
        sH_layout = _make_sw128_3d(128, 128, 2)
        sX_layout = _make_sw128_2d(64, 128)
        sY_layout = _make_sw128_2d(64, 128)

        # TMA G2S / S2G atoms
        tma_g2s = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_s2g = cpasync.CopyBulkTensorTileS2GOp()
        tma_K, mK_tma = cpasync.make_tiled_tma_atom(tma_g2s, mK_tma_in, sK_2d, (64, 128))
        tma_V, mV_tma = cpasync.make_tiled_tma_atom(tma_g2s, mV_tma_in, sV_2d, (64, 128))
        tma_A, mA_tma = cpasync.make_tiled_tma_atom(tma_g2s, mA_tma_in, sA_2d, (64, 64))
        tma_H, mH_tma = cpasync.make_tiled_tma_atom(tma_s2g, mH_tma_in, sH_2d, (128, 128))

        tx_kva = (
            cute.size_in_bytes(BFloat16, sK_2d)
            + cute.size_in_bytes(BFloat16, sV_2d)
            + cute.size_in_bytes(BFloat16, sA_2d)
        )

        ns = self.num_stages

        @cute.struct
        class SharedStorage:
            mbar_data_ready: cute.struct.Align[cute.struct.MemRange[Int64, ns], 8]
            mbar_data_free: cute.struct.Align[cute.struct.MemRange[Int64, ns], 8]
            mbar_h_ready: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
            mbar_h_free: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
            mbar_xy_ready: cute.struct.Align[cute.struct.MemRange[Int64, 1], 8]
            mbar_tc_x: cute.struct.Align[cute.struct.MemRange[Int64, 1], 8]
            mbar_tc_u: cute.struct.Align[cute.struct.MemRange[Int64, 1], 8]
            mbar_tc_s: cute.struct.Align[cute.struct.MemRange[Int64, 1], 8]
            mbar_tx_free: cute.struct.Align[cute.struct.MemRange[Int64, 1], 8]
            mbar_ty_free: cute.struct.Align[cute.struct.MemRange[Int64, 1], 8]
            tmem_addr: cute.struct.Align[cute.struct.MemRange[Int32, 1], 16]
            sZero: cute.struct.Align[cute.struct.MemRange[Int32, 1], 16]
            sG: cute.struct.Align[cute.struct.MemRange[Float32, ns * 64], 16]
            sB: cute.struct.Align[cute.struct.MemRange[Float32, ns * 64], 16]
            sK: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sK_layout)], 1024]
            sV: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sV_layout)], 1024]
            sA: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sA_layout)], 1024]
            sH: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sH_layout)], 1024]
            sX: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sX_layout)], 1024]
            sY: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sY_layout)], 1024]

        assert SharedStorage.size_in_bytes() <= 227 * 1024, (
            f"SharedStorage {SharedStorage.size_in_bytes()} B exceeds 227 KB SM100 SMEM limit"
        )
        self.shared_storage = SharedStorage

        self.kernel(
            n_part,
            mK_tma, mV_tma, mA_tma, mH_tma,
            mK_flat, mV_flat, mA_flat, mG, mB, mH0, mCpCu, mCpChOff,
            tma_K, tma_V, tma_A, tma_H,
            mma_x, mma_u, mma_s,
            sK_layout, sV_layout, sA_layout, sH_layout, sX_layout, sY_layout,
            tx_kva,
        ).launch(
            grid=(n_part * self.H, 1, 1),
            block=(512, 1, 1),
            cluster=(1, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        n_part: Int32,
        mK_tma: cute.Tensor,
        mV_tma: cute.Tensor,
        mA_tma: cute.Tensor,
        mH_tma: cute.Tensor,
        mK_flat: cute.Tensor,
        mV_flat: cute.Tensor,
        mA_flat: cute.Tensor,
        mG: cute.Tensor,
        mB: cute.Tensor,
        mH0: cute.Tensor,
        mCpCu: cute.Tensor,
        mCpChOff: cute.Tensor,
        tma_K,
        tma_V,
        tma_A,
        tma_H,
        mma_x: cute.TiledMma,
        mma_u: cute.TiledMma,
        mma_s: cute.TiledMma,
        sK_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        sA_layout: cute.ComposedLayout,
        sH_layout: cute.ComposedLayout,
        sX_layout: cute.ComposedLayout,
        sY_layout: cute.ComposedLayout,
        tx_kva: cutlass.Constexpr[int],
    ):
        job, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = tidx & Int32(31)

        p = job // Int32(self.H)
        i_hv = job - p * Int32(self.H)
        i_hg = i_hv // Int32(self.rep)

        bos = mCpCu[p]
        eos = mCpCu[p + Int32(1)]
        ch_base = Int32(mCpChOff[p])
        ni = (eos - bos + Int32(63)) >> Int32(6)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        ns: cutlass.Constexpr[int] = self.num_stages

        if tidx == Int32(0):
            for st in cutlass.range_constexpr(ns):
                cute.arch.mbarrier_init(storage.mbar_data_ready.data_ptr() + st, 2)
                cute.arch.mbarrier_init(storage.mbar_data_free.data_ptr() + st, 384)
            for hst in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(storage.mbar_h_ready.data_ptr() + hst, 128)
                cute.arch.mbarrier_init(storage.mbar_h_free.data_ptr() + hst, 2)
            cute.arch.mbarrier_init(storage.mbar_xy_ready.data_ptr(), 384)
            cute.arch.mbarrier_init(storage.mbar_tc_x.data_ptr(), 1)
            cute.arch.mbarrier_init(storage.mbar_tc_u.data_ptr(), 1)
            cute.arch.mbarrier_init(storage.mbar_tc_s.data_ptr(), 1)
            cute.arch.mbarrier_init(storage.mbar_tx_free.data_ptr(), 128)
            cute.arch.mbarrier_init(storage.mbar_ty_free.data_ptr(), 128)
            storage.sZero.get_tensor(cute.make_layout((1,)))[Int32(0)] = Int32(0)

        tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=512)
        tmem = utils.TmemAllocator(
            storage.tmem_addr.data_ptr(),
            barrier_for_retrieve=tmem_bar,
            allocator_warp_id=0,
        )
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        tmem.allocate(512)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)
        tmem.relinquish_alloc_permit()

        # Shared memory views
        sG = storage.sG.get_tensor(cute.make_layout((ns, 64), stride=(64, 1)))
        sB = storage.sB.get_tensor(cute.make_layout((ns, 64), stride=(64, 1)))

        sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
        sV = storage.sV.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
        sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sH = storage.sH.get_tensor(sH_layout.outer, swizzle=sH_layout.inner)
        sX = storage.sX.get_tensor(sX_layout.outer, swizzle=sX_layout.inner)
        sY = storage.sY.get_tensor(sY_layout.outer, swizzle=sY_layout.inner)

        # TMEM accumulator layouts
        thr_x = mma_x.get_slice(0)
        thr_u = mma_u.get_slice(0)
        thr_s = mma_s.get_slice(0)
        tS_layout = thr_s.make_fragment_C(thr_s.partition_shape_C((128, 128))).layout
        tX_layout = thr_x.make_fragment_C(thr_x.partition_shape_C((64, 128))).layout
        tY_layout = thr_u.make_fragment_C(thr_u.partition_shape_C((64, 128))).layout

        tS_acc = cute.make_tensor(tmem_ptr, tS_layout)
        tX_acc = cute.make_tensor(tmem_ptr + 128, tX_layout)
        tY_acc = cute.make_tensor(tmem_ptr + 256, tY_layout)

        mbar_dr = storage.mbar_data_ready.data_ptr()
        mbar_df = storage.mbar_data_free.data_ptr()
        mbar_hr = storage.mbar_h_ready.data_ptr()
        mbar_hf = storage.mbar_h_free.data_ptr()
        mbar_xy = storage.mbar_xy_ready.data_ptr()
        mbar_tcx = storage.mbar_tc_x.data_ptr()
        mbar_tcu = storage.mbar_tc_u.data_ptr()
        mbar_tcs = storage.mbar_tc_s.data_ptr()
        mbar_txf = storage.mbar_tx_free.data_ptr()
        mbar_tyf = storage.mbar_ty_free.data_ptr()

        # ====================================================================
        # WG 0 (warps 0..3): Consumer_S — owns S [128, 128] FP32 (192 regs)
        # ====================================================================
        if warp_idx < Int32(4):
            cute.arch.setmaxregister_increase(192)
            tS_sub = tS_acc[(None, None), 0, 0]
            ld_s_atom = cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(64)), Float32
            )
            st_s_atom = cute.make_copy_atom(
                tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(64)), Float32
            )
            thr_ld_s = tcgen05.make_tmem_copy(ld_s_atom, tS_sub).get_slice(tidx)
            thr_st_s = tcgen05.make_tmem_copy(st_s_atom, tS_sub).get_slice(tidx)
            tSs_ld = thr_ld_s.partition_S(tS_sub)
            tSs_st = thr_st_s.partition_D(tS_sub)

            c_id_s = thr_s.partition_C(cute.make_identity_tensor((128, 128)))[(None, None), 0, 0]
            rS = cute.make_rmem_tensor(thr_ld_s.partition_D(c_id_s).shape, Float32)
            rS_L = rS[None, 0, 0]
            rS_R = rS[None, 0, 1]
            rS_bf = cute.make_rmem_tensor((8,), BFloat16)

            if cutlass.const_expr(self.has_h0):
                for c in cutlass.range(0, 64, unroll_full=True):
                    rS_L[c] = mH0[p, i_hv, tidx, c]
                for c in cutlass.range(0, 64, unroll_full=True):
                    rS_R[c] = mH0[p, i_hv, tidx, Int32(64) + c]
            else:
                rS.fill(Float32(0.0))

            for ci in cutlass.range(0, ni, unroll=1):
                st = ci % Int32(ns)
                st_ph = (ci // Int32(ns)) & Int32(1)
                hst = ci & Int32(1)
                h_ph = (ci >> Int32(1)) & Int32(1)
                ci_ph = ci & Int32(1)

                # Wait for sH[hst] to be free (initial phase 1 passes for ci=0,1)
                cute.arch.mbarrier_wait(mbar_hf + hst, h_ph ^ Int32(1))
                _store_s128_from_regs(rS_L, rS_R, rS_bf, sH[None, None, hst], tidx)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.mbarrier_arrive(mbar_hr + hst)

                # Wait for stage data (g_end) and scale S *= g_last in-place (0 stack spills!)
                cute.arch.mbarrier_wait(mbar_dr + st, st_ph)
                g_last = _ex2_ftz(sG[st, Int32(63)] * Float32(_LOG2E))
                gl_pair = (g_last, g_last)
                for c in cutlass.range_constexpr(0, 64, 2):
                    p0, p1 = cute.arch.mul_packed_f32x2((rS_L[c], rS_L[c + 1]), gl_pair)
                    rS_L[c] = p0
                    rS_L[c + 1] = p1
                for c in cutlass.range_constexpr(0, 64, 2):
                    p0, p1 = cute.arch.mul_packed_f32x2((rS_R[c], rS_R[c + 1]), gl_pair)
                    rS_R[c] = p0
                    rS_R[c + 1] = p1
                cute.copy(thr_st_s, rS, tSs_st)
                cute.arch.fence_view_async_tmem_store()
                cute.arch.mbarrier_arrive(mbar_xy)

                # Wait for tcgen05 S += X^T @ Y
                cute.arch.mbarrier_wait(mbar_tcs, ci_ph)
                cute.copy(thr_ld_s, tSs_ld, rS)
                cute.arch.fence_view_async_tmem_load()
                cute.arch.mbarrier_arrive(mbar_df + st)

        # ====================================================================
        # WG 1 (warps 4..7): Consumer_X — X = -b * (A^T @ K) (128 regs)
        # ====================================================================
        elif warp_idx < Int32(8):
            cute.arch.setmaxregister_decrease(128)
            tidx_wg = tidx - Int32(128)
            w_local = warp_idx - Int32(4)
            row0 = w_local * Int32(16) + (lane_idx >> Int32(2))
            row1 = row0 + Int32(8)

            tX_sub = tX_acc[(None, None), 0, 0]
            ld_x_atom = cute.make_copy_atom(
                tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(16)), Float32
            )
            tiled_ld_x = tcgen05.make_tmem_copy(ld_x_atom, tX_sub)
            thr_ld_x = tiled_ld_x.get_slice(tidx_wg)
            tXs_ld = thr_ld_x.partition_S(tX_sub)
            c_id_x = thr_x.partition_C(cute.make_identity_tensor((64, 128)))[(None, None), 0, 0]
            rX = cute.make_rmem_tensor(thr_ld_x.partition_D(c_id_x).shape, Float32)
            rX_bf = cute.make_rmem_tensor(rX.shape, BFloat16)

            st_mat_atom = cute.make_copy_atom(warp.StMatrix8x8x16bOp(False, 4), BFloat16)
            tiled_st_x = cute.make_tiled_copy_D(st_mat_atom, tiled_ld_x)
            thr_st_x = tiled_st_x.get_slice(tidx_wg)
            tDsX = thr_st_x.partition_D(sX)
            rX_bf_view = thr_st_x.retile(rX_bf)

            for ci in cutlass.range(0, ni, unroll=1):
                st = ci % Int32(ns)
                st_ph = (ci // Int32(ns)) & Int32(1)
                ci_ph = ci & Int32(1)

                cute.arch.mbarrier_wait(mbar_dr + st, st_ph)
                nb0 = (-sB[st, row0], -sB[st, row0])
                nb1 = (-sB[st, row1], -sB[st, row1])

                cute.arch.mbarrier_wait(mbar_tcx, ci_ph)
                cute.copy(thr_ld_x, tXs_ld, rX)
                cute.arch.fence_view_async_tmem_load()
                cute.arch.mbarrier_arrive(mbar_txf)

                # Wait for previous iter's S += X^T @ Y before overwriting sX
                if ci > Int32(0):
                    cute.arch.mbarrier_wait(mbar_tcs, ci_ph ^ Int32(1))

                for rep in cutlass.range_constexpr(16):
                    x00, x01 = cute.arch.mul_packed_f32x2(
                        (rX[((0, 0, rep), 0), 0, 0], rX[((1, 0, rep), 0), 0, 0]), nb0
                    )
                    x10, x11 = cute.arch.mul_packed_f32x2(
                        (rX[((0, 1, rep), 0), 0, 0], rX[((1, 1, rep), 0), 0, 0]), nb1
                    )
                    rX_bf[((0, 0, rep), 0), 0, 0] = BFloat16(x00)
                    rX_bf[((1, 0, rep), 0), 0, 0] = BFloat16(x01)
                    rX_bf[((0, 1, rep), 0), 0, 0] = BFloat16(x10)
                    rX_bf[((1, 1, rep), 0), 0, 0] = BFloat16(x11)
                cute.copy(tiled_st_x, rX_bf_view, tDsX)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.mbarrier_arrive(mbar_xy)
                cute.arch.mbarrier_arrive(mbar_df + st)

        # ====================================================================
        # WG 2 (warps 8..11): Consumer_Y — Y = g_last * U - g_rev * V (152 regs)
        # ====================================================================
        elif warp_idx < Int32(12):
            cute.arch.setmaxregister_increase(152)
            tidx_wg = tidx - Int32(256)
            w_local = warp_idx - Int32(8)
            row0 = w_local * Int32(16) + (lane_idx >> Int32(2))
            row1 = row0 + Int32(8)

            tY_sub = tY_acc[(None, None), 0, 0]
            ld_y_atom = cute.make_copy_atom(
                tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(16)), Float32
            )
            tiled_ld_y = tcgen05.make_tmem_copy(ld_y_atom, tY_sub)
            thr_ld_y = tiled_ld_y.get_slice(tidx_wg)
            tYs_ld = thr_ld_y.partition_S(tY_sub)
            c_id_y = thr_u.partition_C(cute.make_identity_tensor((64, 128)))[(None, None), 0, 0]
            rY = cute.make_rmem_tensor(thr_ld_y.partition_D(c_id_y).shape, Float32)
            # Single BF16 register tile reused in-place: LdMatrix(sV) -> FMA -> StMatrix(sY) (0 spills!)
            rV_bf = cute.make_rmem_tensor(rY.shape, BFloat16)

            st_mat_atom = cute.make_copy_atom(warp.StMatrix8x8x16bOp(False, 4), BFloat16)
            tiled_st_y = cute.make_tiled_copy_D(st_mat_atom, tiled_ld_y)
            thr_st_y = tiled_st_y.get_slice(tidx_wg)
            tDsY = thr_st_y.partition_D(sY)
            rY_bf_view = thr_st_y.retile(rV_bf)

            ld_mat_atom = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), BFloat16)
            tiled_ld_v = cute.make_tiled_copy_D(ld_mat_atom, tiled_ld_y)
            thr_ld_v = tiled_ld_v.get_slice(tidx_wg)
            rV_bf_view = thr_ld_v.retile(rV_bf)

            for ci in cutlass.range(0, ni, unroll=1):
                st = ci % Int32(ns)
                st_ph = (ci // Int32(ns)) & Int32(1)
                ci_ph = ci & Int32(1)

                cute.arch.mbarrier_wait(mbar_dr + st, st_ph)
                g_end = sG[st, Int32(63)]
                g_last = _ex2_ftz(g_end * Float32(_LOG2E))
                gl_pair = (g_last, g_last)
                ngr0 = -_ex2_ftz((g_end - sG[st, row0]) * Float32(_LOG2E))
                ngr1 = -_ex2_ftz((g_end - sG[st, row1]) * Float32(_LOG2E))
                ngr0_pair = (ngr0, ngr0)
                ngr1_pair = (ngr1, ngr1)

                tSsV = thr_ld_v.partition_S(sV[None, None, st])
                cute.copy(tiled_ld_v, tSsV, rV_bf_view)

                cute.arch.mbarrier_wait(mbar_tcu, ci_ph)
                cute.copy(thr_ld_y, tYs_ld, rY)
                cute.arch.fence_view_async_tmem_load()
                cute.arch.mbarrier_arrive(mbar_tyf)

                if ci > Int32(0):
                    cute.arch.mbarrier_wait(mbar_tcs, ci_ph ^ Int32(1))

                for rep in cutlass.range_constexpr(16):
                    v00 = Float32(rV_bf[((0, 0, rep), 0), 0, 0])
                    v01 = Float32(rV_bf[((1, 0, rep), 0), 0, 0])
                    v10 = Float32(rV_bf[((0, 1, rep), 0), 0, 0])
                    v11 = Float32(rV_bf[((1, 1, rep), 0), 0, 0])
                    v0s = cute.arch.mul_packed_f32x2((v00, v01), ngr0_pair)
                    v1s = cute.arch.mul_packed_f32x2((v10, v11), ngr1_pair)
                    y00, y01 = cute.arch.fma_packed_f32x2(
                        (rY[((0, 0, rep), 0), 0, 0], rY[((1, 0, rep), 0), 0, 0]), gl_pair, v0s
                    )
                    y10, y11 = cute.arch.fma_packed_f32x2(
                        (rY[((0, 1, rep), 0), 0, 0], rY[((1, 1, rep), 0), 0, 0]), gl_pair, v1s
                    )
                    rV_bf[((0, 0, rep), 0), 0, 0] = BFloat16(y00)
                    rV_bf[((1, 0, rep), 0), 0, 0] = BFloat16(y01)
                    rV_bf[((0, 1, rep), 0), 0, 0] = BFloat16(y10)
                    rV_bf[((1, 1, rep), 0), 0, 0] = BFloat16(y11)
                cute.copy(tiled_st_y, rY_bf_view, tDsY)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.mbarrier_arrive(mbar_xy)
                cute.arch.mbarrier_arrive(mbar_df + st)

        # ====================================================================
        # WG 3 (warps 12..15): Producer (MMA / TMA Load / Scalar+Tail / TMA Store) (40 regs)
        # ====================================================================
        else:
            cute.arch.setmaxregister_decrease(40)

            if warp_idx == Int32(12):
                # MMA issuer warp via single-elect.sync inline PTX (0 UR spills!)
                tmem_base = storage.tmem_addr.get_tensor(cute.make_layout((1,)))[Int32(0)]
                tm_s = tmem_base
                tm_x = tmem_base + Int32(128)
                tm_y = tmem_base + Int32(256)

                p_K0 = storage.sK.data_ptr().toint()
                p_A0 = storage.sA.data_ptr().toint()
                p_H0 = storage.sH.data_ptr().toint()
                p_X = storage.sX.data_ptr().toint()
                p_Y = storage.sY.data_ptr().toint()
                p_tcx = mbar_tcx.toint()
                p_tcu = mbar_tcu.toint()
                p_tcs = mbar_tcs.toint()
                p_z = storage.sZero.data_ptr().toint()

                for ci in cutlass.range(0, ni, unroll=1):
                    st = ci % Int32(ns)
                    st_ph = (ci // Int32(ns)) & Int32(1)
                    hst = ci & Int32(1)
                    h_ph = (ci >> Int32(1)) & Int32(1)
                    ci_ph = ci & Int32(1)

                    p_A = p_A0 + st * Int32(8192)
                    p_K = p_K0 + st * Int32(16384)
                    p_H = p_H0 + hst * Int32(32768)

                    # 1. X_raw = A^T @ K -> tX_acc
                    cute.arch.mbarrier_wait(mbar_dr + st, st_ph)
                    cute.arch.mbarrier_wait(mbar_txf, ci_ph ^ Int32(1))
                    _tcgen05_mma_commit_ptx(
                        tm_x, p_A, p_K, p_tcx, p_z,
                        _IDESC_MN_64x128, _DESC_MN_64, _DESC_MN_128_R64, _OFFS_MN64, _OFFS_MN64, True,
                    )

                    # 2. U = K @ S -> tY_acc
                    cute.arch.mbarrier_wait(mbar_hr + hst, h_ph)
                    cute.arch.mbarrier_wait(mbar_tyf, ci_ph ^ Int32(1))
                    _tcgen05_mma_commit_ptx(
                        tm_y, p_K, p_H, p_tcu, p_z,
                        _IDESC_KMN_64x128, _DESC_K, _DESC_MN_128_R128, _OFFS_K128_64, _OFFS_MN128, True,
                    )

                    # 3. S += X^T @ Y -> tS_acc (waking from mbar_xy implies tcbar_u done -> sH[hst] free!)
                    cute.arch.mbarrier_wait(mbar_xy, ci_ph)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(mbar_hf + hst)
                    _tcgen05_mma_commit_ptx(
                        tm_s, p_X, p_Y, p_tcs, p_z,
                        _IDESC_MN_128x128, _DESC_MN_128_R64, _DESC_MN_128_R64, _OFFS_MN64, _OFFS_MN64, False,
                    )

            elif warp_idx == Int32(13):
                # TMA Load warp for K, V, A (all 32 lanes active for cute.copy TMA elect.sync!)
                for ci in cutlass.range(0, ni, unroll=1):
                    st = ci % Int32(ns)
                    st_ph = (ci // Int32(ns)) & Int32(1)
                    c0 = bos + ci * Int32(64)

                    cute.arch.mbarrier_wait(mbar_df + st, st_ph ^ Int32(1))
                    if c0 + Int32(64) <= eos:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(mbar_dr + st, tx_kva)
                        _tma_g2s_3d_at_row(tma_K, mK_tma, sK[None, None, st], c0, i_hg, mbar_dr + st, False)
                        _tma_g2s_3d_at_row(tma_V, mV_tma, sV[None, None, st], c0, i_hv, mbar_dr + st)
                        _tma_g2s_3d_at_row(tma_A, mA_tma, sA[None, None, st], c0, i_hv, mbar_dr + st)
                    else:
                        # Partial tail chunk: SIMT load K (64x128 = 8192 elems / 32 lanes = 256 elems/lane)
                        sK_st = sK[None, None, st]
                        for r in cutlass.range(0, 64, unroll=1):
                            tok = Int64(c0) + Int64(r)
                            if tok < Int64(eos):
                                for step in cutlass.range_constexpr(4):
                                    col = lane_idx + Int32(step * 32)
                                    sK_st[r, col] = mK_flat[tok, Int64(i_hg), col]
                            else:
                                for step in cutlass.range_constexpr(4):
                                    col = lane_idx + Int32(step * 32)
                                    sK_st[r, col] = BFloat16(0.0)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(mbar_dr + st)

            elif warp_idx == Int32(14):
                # Scalar g/b load warp (+ SIMT tail load for V, A on partial last chunk)
                for ci in cutlass.range(0, ni, unroll=1):
                    st = ci % Int32(ns)
                    st_ph = (ci // Int32(ns)) & Int32(1)
                    c0 = bos + ci * Int32(64)

                    cute.arch.mbarrier_wait(mbar_df + st, st_ph ^ Int32(1))
                    if c0 + Int32(64) <= eos:
                        for j2 in cutlass.range_constexpr(2):
                            r = lane_idx + Int32(j2 * 32)
                            tok = Int64(c0) + Int64(r)
                            sG[st, r] = mG[tok, Int64(i_hv)]
                            sB[st, r] = Float32(mB[tok, Int64(i_hv)])
                    else:
                        last_tok = Int64(eos - Int32(1))
                        g_end_val = mG[last_tok, Int64(i_hv)]
                        for j2 in cutlass.range_constexpr(2):
                            r = lane_idx + Int32(j2 * 32)
                            tok = Int64(c0) + Int64(r)
                            if tok < Int64(eos):
                                sG[st, r] = mG[tok, Int64(i_hv)]
                                sB[st, r] = Float32(mB[tok, Int64(i_hv)])
                            else:
                                sG[st, r] = g_end_val
                                sB[st, r] = Float32(0.0)
                        sV_st = sV[None, None, st]
                        sA_st = sA[None, None, st]
                        for r in cutlass.range(0, 64, unroll=1):
                            tok = Int64(c0) + Int64(r)
                            if tok < Int64(eos):
                                for step in cutlass.range_constexpr(4):
                                    col = lane_idx + Int32(step * 32)
                                    sV_st[r, col] = mV_flat[tok, Int64(i_hv), col]
                                for step in cutlass.range_constexpr(2):
                                    col = lane_idx + Int32(step * 32)
                                    sA_st[r, col] = mA_flat[tok, Int64(i_hv), col]
                            else:
                                for step in cutlass.range_constexpr(4):
                                    col = lane_idx + Int32(step * 32)
                                    sV_st[r, col] = BFloat16(0.0)
                                for step in cutlass.range_constexpr(2):
                                    col = lane_idx + Int32(step * 32)
                                    sA_st[r, col] = BFloat16(0.0)
                        cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(mbar_dr + st)

            else:
                # Warp 15: TMA S2G store warp for h[ch_base + ci, i_hv] (all 32 lanes active!)
                for ci in cutlass.range(0, ni, unroll=1):
                    hst = ci & Int32(1)
                    h_ph = (ci >> Int32(1)) & Int32(1)
                    cute.arch.mbarrier_wait(mbar_hr + hst, h_ph)
                    _tma_s2g_h_tile(tma_H, mH_tma, sH[None, None, hst], ch_base + ci, i_hv)
                    with cute.arch.elect_one():
                        cute.arch.cp_async_bulk_commit_group()
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                        cute.arch.mbarrier_arrive(mbar_hf + hst)

        cute.arch.barrier()
        tmem.free(tmem_ptr)


@lru_cache(maxsize=16)
def _compile_cute_prepare_h(Hg: int, H: int, has_h0: bool, num_stages: int = 3):
    compile_opts = _gdn_compile_opts()

    def _build():
        dev = torch.device("cuda", torch.cuda.current_device())
        k = torch.empty((128, Hg, 128), dtype=torch.bfloat16, device=dev)
        v = torch.empty((128, H, 128), dtype=torch.bfloat16, device=dev)
        a = torch.empty((128, H, 64), dtype=torch.bfloat16, device=dev)
        h = torch.empty((2, H, 128, 128), dtype=torch.bfloat16, device=dev)
        g = torch.empty((128, H), dtype=torch.float32, device=dev)
        b = torch.empty((128, H), dtype=torch.bfloat16, device=dev)
        h0 = torch.empty((2, H, 128, 128), dtype=torch.float32, device=dev)
        cu = torch.zeros((3,), dtype=torch.int32, device=dev)
        off = torch.zeros((3,), dtype=torch.int64, device=dev)

        op = CutePrepareHSm100(Hg=Hg, H=H, has_h0=has_h0, num_stages=num_stages)
        return cute.compile(
            op,
            Int32(2),
            _mark_3d_tma(k.transpose(1, 2), 16),
            _mark_3d_tma(v.transpose(1, 2), 16),
            _mark_3d_tma(a.transpose(1, 2), 16),
            _mark_4d_h_tma(h.permute(2, 3, 1, 0), 16),
            _mark_3d_flat(k, 16),
            _mark_3d_strided(v, 16),
            _mark_3d_flat(a, 16),
            _mark_2d(g, 4),
            _mark_2d(b, 2),
            _mark_4d_h0(h0, 16),
            _mark_1d(cu, 4),
            _mark_1d(off, 8),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=compile_opts,
        )

    return load_or_compile_cute_aot(
        key_parts=("gdn_cute_prepare_h_sm100_v3", Hg, H, has_h0, num_stages),
        source_files=(
            Path(__file__).resolve(),
            Path(common.__file__).resolve(),
            Path(_cute_ptx_math.__file__).resolve(),
        ),
        compile_options=compile_opts,
        enable_tvm_ffi=True,
        build_fn=_build,
    )


def cute_recompute_h_sm100(
    kn: torch.Tensor,
    v_bf16: torch.Tensor,
    A_r: torch.Tensor,
    g_cs: torch.Tensor,
    beta_bf16: torch.Tensor,
    cp_cu: torch.Tensor,
    cp_chunk_offsets: torch.Tensor,
    cp_h0: torch.Tensor | None,
    h_out: torch.Tensor,
    *,
    n_part: int,
    Hg: int,
    H: int,
    has_h0: bool,
) -> None:
    """Launch SM100 CuTe tcgen05+TMEM+TMA forward state scan into ``h_out``."""
    torch.cuda.set_device(kn.device)
    k3 = kn.view(-1, Hg, 128)
    v3 = _as_3d_heads(v_bf16, H, 128)
    a3 = A_r.view(-1, H, 64)
    g2 = g_cs.view(-1, H)
    b2 = beta_bf16.view(-1, H)
    h0_arg = (
        cp_h0.view(-1, H, 128, 128).to(torch.float32).contiguous()
        if has_h0 and cp_h0 is not None
        else _get_h0_dummy(kn.device, H)
    )
    fn = _compile_cute_prepare_h(Hg, H, bool(has_h0), 3)
    fn(
        int(n_part),
        k3.transpose(1, 2),
        v3.transpose(1, 2),
        a3.transpose(1, 2),
        h_out.permute(2, 3, 1, 0),
        k3,
        v3,
        a3,
        g2,
        b2,
        h0_arg,
        cp_cu,
        cp_chunk_offsets,
    )
