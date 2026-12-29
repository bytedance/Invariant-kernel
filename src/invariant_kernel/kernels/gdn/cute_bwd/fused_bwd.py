# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 CuTe tcgen05 + TMEM + TMA fused reverse ``dSt`` scan and chunk-local GDN backward."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.cpasync as cpasync
import cutlass.cute.nvgpu.tcgen05 as tcgen05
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
    _IDESC_KK_64x128,
    _IDESC_KK_64x64,
    _IDESC_KMN_64x128,
    _IDESC_MN_128x128,
    _IDESC_MN_64x128,
    _IDESC_MN_64x64,
    _LOG2E,
    _OFFS_K128_128,
    _OFFS_K128_64,
    _OFFS_K64,
    _OFFS_MN128,
    _OFFS_MN64,
    _add_bf16_to_f32_128_inplace,
    _as_3d_heads,
    _col_sum_smem_64,
    _cvt_f32_to_bf16_frag,
    _dot_row_sum_128_fbf,
    _dot_row_sum_128_ff,
    _fence_proxy_async_global,
    _fill_g_mat_64,
    _get_h0_dummy,
    _l2norm_bwd_128_inplace,
    _l2norm_bwd_128_to_bf16,
    _ldsm_64x128_sw128,
    _ldsm_64x64_sw128,
    _ldsm_64x64_sw128_trans,
    _load_s128_dot_acc,
    _make_sw128_2d,
    _make_sw128_3d,
    _mark_1d,
    _mark_2d,
    _mark_3d_flat,
    _mark_3d_strided,
    _mark_3d_tma,
    _mark_4d_h0,
    _mark_4d_h_tma,
    _mul_64_inplace,
    _row_sum_tmem_64,
    _scale_rows_128_inplace,
    _scale_rows_64_inplace,
    _store_s128_from_regs,
    _stsm_64x128_sw128,
    _stsm_64x64_sw128,
    _tcgen05_mma_commit_ptx,
    _tma_g2s_3d_at_row,
    _tma_g2s_h_tile,
    _tma_s2g_3d_at_row,
)

_RSTD_DUMMY_CACHE: dict[tuple[int, int], torch.Tensor] = {}


def _get_rstd_dummy(device: torch.device, Hg: int) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, Hg)
    buf = _RSTD_DUMMY_CACHE.get(key)
    if buf is None:
        with torch.cuda.device(device):
            buf = torch.empty((1, Hg), dtype=torch.float32, device=device)
        if not torch.cuda.is_current_stream_capturing():
            _RSTD_DUMMY_CACHE[key] = buf
    return buf


class CuteFusedGdrBwdSm100:
    """SM100 4-WG warp-specialized tcgen05 + 512-col TMEM + TMA fused GDN backward kernel.

    Replaces the 3-kernel Triton chain (``_pgdo_only`` + ``_reverse_dhu_dv`` +
    ``_chunk_local_dqkwg_bwd``) with a single reverse chunk-scan kernel.
    When ``grouped_qk=True``, launches ``n_part * Hg`` CTAs looping over all ``REP = H // Hg``
    value heads per GQA group, overlapping TMA G2S prefetch of prior ``dQ``/``dK`` into idle
    ``sOut`` windows and fusing FP32 L2-norm backward (when ``has_l2norm=True``) on the final
    rep — eliminating ``dq_hv``/``dk_hv`` HBM allocations (-2 to -4 GiB) and the standalone
    ``_qk_group_reduce_l2norm_bwd_kernel`` pass with zero ``atomicAdd`` (0-ULP CUDA Graph).
    """

    def __init__(
        self,
        *,
        Hg: int,
        H: int,
        has_dht: bool,
        scale: float,
        grouped_qk: bool = False,
        has_l2norm: bool = False,
    ):
        self.Hg = int(Hg)
        self.H = int(H)
        self.rep = self.H // self.Hg
        self.has_dht = bool(has_dht)
        self.scale = float(scale)
        self.grouped_qk = bool(grouped_qk)
        self.has_l2norm = bool(has_l2norm)

    @cute.jit
    def __call__(
        self,
        n_part: Int32,
        mQ_tma_in: cute.Tensor,     # [T, 128, Hg] BF16
        mK_tma_in: cute.Tensor,     # [T, 128, Hg] BF16
        mV_tma_in: cute.Tensor,     # [T, 128, H] BF16
        mDO_tma_in: cute.Tensor,    # [T, 128, H] BF16
        mA_tma_in: cute.Tensor,     # [T, 64, H] BF16
        mH_tma_in: cute.Tensor,     # [128, 128, H, n_chunks] BF16
        mDQ_tma_in: cute.Tensor,    # [T, 128, Hg if grouped_qk else H] BF16
        mDK_tma_in: cute.Tensor,    # [T, 128, Hg if grouped_qk else H] BF16
        mDV_tma_in: cute.Tensor,    # [T, 128, H] BF16
        mQ_flat: cute.Tensor,       # [T, Hg, 128] BF16
        mK_flat: cute.Tensor,       # [T, Hg, 128] BF16
        mV_flat: cute.Tensor,       # [T, H, 128] BF16
        mDO_flat: cute.Tensor,      # [T, H, 128] BF16
        mA_flat: cute.Tensor,       # [T, H, 64] BF16
        mDQ_flat: cute.Tensor,      # [T, Hg if grouped_qk else H, 128] BF16
        mDK_flat: cute.Tensor,      # [T, Hg if grouped_qk else H, 128] BF16
        mDV_flat: cute.Tensor,      # [T, H, 128] BF16
        mG: cute.Tensor,            # [T, H] FP32
        mB: cute.Tensor,            # [T, H] BF16
        mDHT: cute.Tensor,          # [n_part_or_1, H, 128, 128] FP32
        mDG: cute.Tensor,           # [T, H] FP32
        mDB: cute.Tensor,           # [T, H] FP32
        mQRstd: cute.Tensor,        # [T_or_1, Hg] FP32
        mKRstd: cute.Tensor,        # [T_or_1, Hg] FP32
        mCpCu: cute.Tensor,         # [n_part + 1] Int32
        mCpChOff: cute.Tensor,      # [n_part + 1] Int64
        stream,
    ):
        # 3 canonical single-CTA tcgen05 TiledMmas for TMEM accumulator C layouts
        mma_kk_64x64 = bh.make_trivial_tiled_mma(
            BFloat16, BFloat16, OperandMajorMode.K, OperandMajorMode.K,
            Float32, tcgen05.CtaGroup.ONE, (64, 64),
        )
        mma_kmn_64x128 = bh.make_trivial_tiled_mma(
            BFloat16, BFloat16, OperandMajorMode.K, OperandMajorMode.MN,
            Float32, tcgen05.CtaGroup.ONE, (64, 128),
        )
        mma_mnmn_128x128 = bh.make_trivial_tiled_mma(
            BFloat16, BFloat16, OperandMajorMode.MN, OperandMajorMode.MN,
            Float32, tcgen05.CtaGroup.ONE, (128, 128),
        )

        # Canonical SW128 SMEM layouts (unified 3D pools so all 8x 64x128 & 3x 64x64 tiles share
        # 1 swizzled base address register set, folding tile offset into LDSM/STSM immediates!)
        s64x128 = _make_sw128_2d(64, 128)
        s64x64 = _make_sw128_2d(64, 64)
        s128x128 = _make_sw128_2d(128, 128)
        sTile128_lay = _make_sw128_3d(64, 128, 8)
        sTile64_lay = _make_sw128_3d(64, 64, 3)

        # TMA G2S / S2G atoms
        tma_g2s = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_s2g = cpasync.CopyBulkTensorTileS2GOp()
        tma_Q, mQ_tma = cpasync.make_tiled_tma_atom(tma_g2s, mQ_tma_in, s64x128, (64, 128))
        tma_K, mK_tma = cpasync.make_tiled_tma_atom(tma_g2s, mK_tma_in, s64x128, (64, 128))
        tma_V, mV_tma = cpasync.make_tiled_tma_atom(tma_g2s, mV_tma_in, s64x128, (64, 128))
        tma_DO, mDO_tma = cpasync.make_tiled_tma_atom(tma_g2s, mDO_tma_in, s64x128, (64, 128))
        tma_A, mA_tma = cpasync.make_tiled_tma_atom(tma_g2s, mA_tma_in, s64x64, (64, 64))
        tma_H, mH_tma = cpasync.make_tiled_tma_atom(tma_g2s, mH_tma_in, s128x128, (128, 128))

        tma_DQ, mDQ_tma = cpasync.make_tiled_tma_atom(tma_s2g, mDQ_tma_in, s64x128, (64, 128))
        tma_DK, mDK_tma = cpasync.make_tiled_tma_atom(tma_s2g, mDK_tma_in, s64x128, (64, 128))
        tma_DV, mDV_tma = cpasync.make_tiled_tma_atom(tma_s2g, mDV_tma_in, s64x128, (64, 128))

        tma_DQ_in, mDQ_tma_in_g = cpasync.make_tiled_tma_atom(
            tma_g2s, mDQ_tma_in, s64x128, (64, 128)
        )
        tma_DK_in, mDK_tma_in_g = cpasync.make_tiled_tma_atom(
            tma_g2s, mDK_tma_in, s64x128, (64, 128)
        )

        tx_1tile = cute.size_in_bytes(BFloat16, s64x128)
        tx_vkq = 3 * tx_1tile
        tx_h = cute.size_in_bytes(BFloat16, s128x128)
        tx_hado = tx_h + cute.size_in_bytes(BFloat16, s64x64) + tx_1tile

        @cute.struct
        class SharedStorage:
            # 17 stage barriers + 19 tcgen05 barriers + 2 prev-grad TMA barriers = 38 mbarriers
            mbar_stage: cute.struct.Align[cute.struct.MemRange[Int64, 17], 8]
            mbar_tc: cute.struct.Align[cute.struct.MemRange[Int64, 19], 8]
            mbar_prev: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
            tmem_addr: cute.struct.Align[cute.struct.MemRange[Int32, 1], 16]
            sGfast: cute.struct.Align[cute.struct.MemRange[Int32, 1], 16]
            sZero: cute.struct.Align[cute.struct.MemRange[Int32, 1], 16]
            # Scalar arrays (~4.4 KB)
            sG: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
            sGcur: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
            sGexp: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
            sGrev: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
            sEpos: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
            sEneg: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
            sB: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
            sBcur: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
            sDg: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
            sDb: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
            sQRstd: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
            sQRstd_cur: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
            sKRstd: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
            sKRstd_cur: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
            sColPart: cute.struct.Align[cute.struct.MemRange[Float32, 256], 16]
            sS0Dot: cute.struct.Align[cute.struct.MemRange[Float32, 4], 16]
            sDkDot: cute.struct.Align[cute.struct.MemRange[Float32, 4], 16]
            # Matrix tiles (216 KB: 8x 16KB + 3x 8KB + 2x 32KB)
            sTile128: cute.struct.Align[
                cute.struct.MemRange[BFloat16, cute.cosize(sTile128_lay)], 1024
            ]
            sTile64: cute.struct.Align[
                cute.struct.MemRange[BFloat16, cute.cosize(sTile64_lay)], 1024
            ]
            sH: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(s128x128)], 1024]
            sDSt: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(s128x128)], 1024]

        assert SharedStorage.size_in_bytes() <= 227 * 1024, (
            f"SharedStorage {SharedStorage.size_in_bytes()} B exceeds 227 KB SM100 SMEM limit"
        )
        self.shared_storage = SharedStorage

        grid_heads: cutlass.Constexpr[int] = self.Hg if self.grouped_qk else self.H
        self.kernel(
            n_part,
            mQ_tma, mK_tma, mV_tma, mDO_tma, mA_tma, mH_tma,
            mDQ_tma, mDK_tma, mDV_tma,
            mDQ_tma_in_g, mDK_tma_in_g,
            mQ_flat, mK_flat, mV_flat, mDO_flat, mA_flat,
            mDQ_flat, mDK_flat, mDV_flat,
            mG, mB, mDHT, mDG, mDB, mQRstd, mKRstd, mCpCu, mCpChOff,
            tma_Q, tma_K, tma_V, tma_DO, tma_A, tma_H,
            tma_DQ, tma_DK, tma_DV,
            tma_DQ_in, tma_DK_in,
            mma_kk_64x64, mma_kmn_64x128, mma_mnmn_128x128,
            sTile128_lay, sTile64_lay, s128x128,
            tx_1tile, tx_vkq, tx_h, tx_hado,
        ).launch(
            grid=(n_part * grid_heads, 1, 1),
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
        mQ_tma: cute.Tensor,
        mK_tma: cute.Tensor,
        mV_tma: cute.Tensor,
        mDO_tma: cute.Tensor,
        mA_tma: cute.Tensor,
        mH_tma: cute.Tensor,
        mDQ_tma: cute.Tensor,
        mDK_tma: cute.Tensor,
        mDV_tma: cute.Tensor,
        mDQ_tma_g2s: cute.Tensor,
        mDK_tma_g2s: cute.Tensor,
        mQ_flat: cute.Tensor,
        mK_flat: cute.Tensor,
        mV_flat: cute.Tensor,
        mDO_flat: cute.Tensor,
        mA_flat: cute.Tensor,
        mDQ_flat: cute.Tensor,
        mDK_flat: cute.Tensor,
        mDV_flat: cute.Tensor,
        mG: cute.Tensor,
        mB: cute.Tensor,
        mDHT: cute.Tensor,
        mDG: cute.Tensor,
        mDB: cute.Tensor,
        mQRstd: cute.Tensor,
        mKRstd: cute.Tensor,
        mCpCu: cute.Tensor,
        mCpChOff: cute.Tensor,
        tma_Q, tma_K, tma_V, tma_DO, tma_A, tma_H,
        tma_DQ, tma_DK, tma_DV,
        tma_DQ_g2s, tma_DK_g2s,
        mma_kk_64x64: cute.TiledMma,
        mma_kmn_64x128: cute.TiledMma,
        mma_mnmn_128x128: cute.TiledMma,
        sTile128_lay: cute.ComposedLayout,
        sTile64_lay: cute.ComposedLayout,
        s128x128: cute.ComposedLayout,
        tx_1tile: cutlass.Constexpr[int],
        tx_vkq: cutlass.Constexpr[int],
        tx_h: cutlass.Constexpr[int],
        tx_hado: cutlass.Constexpr[int],
    ):
        job, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = tidx & Int32(31)

        if cutlass.const_expr(self.grouped_qk):
            p = job // Int32(self.Hg)
            i_hg = job - p * Int32(self.Hg)
            i_hv_base = i_hg * Int32(self.rep)
            n_reps: cutlass.Constexpr[int] = self.rep
        else:
            p = job // Int32(self.H)
            i_hv_base = job - p * Int32(self.H)
            i_hg = i_hv_base // Int32(self.rep)
            n_reps: cutlass.Constexpr[int] = 1

        bos = mCpCu[p]
        eos = mCpCu[p + Int32(1)]
        ch_base = Int32(mCpChOff[p])
        ni = (eos - bos + Int32(63)) >> Int32(6)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        mb_s = storage.mbar_stage.data_ptr()
        mb_tc = storage.mbar_tc.data_ptr()
        mb_prev = storage.mbar_prev.data_ptr()

        if tidx == Int32(0):
            cute.arch.mbarrier_init(mb_s + 0, 387)   # bar_00: WG0+WG1+WG2+W12+W13+W15
            cute.arch.mbarrier_init(mb_s + 1, 257)   # bar_01: WG0+WG1+W15
            cute.arch.mbarrier_init(mb_s + 2, 257)   # bar_02: WG1+WG2+W14
            cute.arch.mbarrier_init(mb_s + 3, 256)   # bar_03: WG1+WG2
            cute.arch.mbarrier_init(mb_s + 4, 384)   # bar_04: WG0+WG1+WG2
            cute.arch.mbarrier_init(mb_s + 5, 257)   # bar_05: WG1+WG2+W15
            cute.arch.mbarrier_init(mb_s + 6, 256)   # bar_06: WG1+WG2
            cute.arch.mbarrier_init(mb_s + 7, 256)   # bar_07: WG1+WG2
            cute.arch.mbarrier_init(mb_s + 8, 384)   # bar_08: WG0+WG1+WG2
            cute.arch.mbarrier_init(mb_s + 9, 256)   # bar_09: WG1+WG2
            cute.arch.mbarrier_init(mb_s + 10, 257)  # bar_10: WG1+WG2+W15
            cute.arch.mbarrier_init(mb_s + 11, 256)  # bar_11: WG0+WG2
            cute.arch.mbarrier_init(mb_s + 12, 128)  # bar_12: WG0
            cute.arch.mbarrier_init(mb_s + 13, 256)  # bar_13: WG1+WG2
            cute.arch.mbarrier_init(mb_s + 14, 256)  # bar_14: WG0+WG2
            cute.arch.mbarrier_init(mb_s + 15, 256)  # bar_15: WG0+WG2
            cute.arch.mbarrier_init(mb_s + 16, 128)  # bar_13a: WG2
            for tc_i in cutlass.range_constexpr(19):
                cute.arch.mbarrier_init(mb_tc + tc_i, 1)
            cute.arch.mbarrier_init(mb_prev + 0, 1)
            cute.arch.mbarrier_init(mb_prev + 1, 1)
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
        sGfast = storage.sGfast.get_tensor(cute.make_layout((1,)))
        sG = storage.sG.get_tensor(cute.make_layout((64,)))
        sGcur = storage.sGcur.get_tensor(cute.make_layout((64,)))
        sGexp = storage.sGexp.get_tensor(cute.make_layout((64,)))
        sGrev = storage.sGrev.get_tensor(cute.make_layout((64,)))
        sEpos = storage.sEpos.get_tensor(cute.make_layout((64,)))
        sEneg = storage.sEneg.get_tensor(cute.make_layout((64,)))
        sB = storage.sB.get_tensor(cute.make_layout((64,)))
        sBcur = storage.sBcur.get_tensor(cute.make_layout((64,)))
        sDg = storage.sDg.get_tensor(cute.make_layout((64,)))
        sDb = storage.sDb.get_tensor(cute.make_layout((64,)))
        sQRstd = storage.sQRstd.get_tensor(cute.make_layout((64,)))
        sQRstd_cur = storage.sQRstd_cur.get_tensor(cute.make_layout((64,)))
        sKRstd = storage.sKRstd.get_tensor(cute.make_layout((64,)))
        sKRstd_cur = storage.sKRstd_cur.get_tensor(cute.make_layout((64,)))
        sColPart = storage.sColPart.get_tensor(cute.make_layout((4, 64), stride=(64, 1)))
        sS0Dot = storage.sS0Dot.get_tensor(cute.make_layout((4,)))
        sDkDot = storage.sDkDot.get_tensor(cute.make_layout((4,)))

        sTile128 = storage.sTile128.get_tensor(sTile128_lay.outer, swizzle=sTile128_lay.inner)
        sTile64 = storage.sTile64.get_tensor(sTile64_lay.outer, swizzle=sTile64_lay.inner)
        sQ = sTile128[None, None, 0]
        sK = sTile128[None, None, 1]
        sV = sTile128[None, None, 2]
        sDO = sTile128[None, None, 3]
        sOut = sTile128[None, None, 4]
        sTmp2_1 = sTile128[None, None, 5]
        sTmp2_2 = sTile128[None, None, 6]
        sTmp2_3 = sTile128[None, None, 7]
        sA = sTile64[None, None, 0]
        sTmp1_1 = sTile64[None, None, 1]
        sTmp1_2 = sTile64[None, None, 2]
        sH = storage.sH.get_tensor(s128x128.outer, swizzle=s128x128.inner)
        sDSt = storage.sDSt.get_tensor(s128x128.outer, swizzle=s128x128.inner)

        # TMEM accumulator views (exact 512-col non-overlapping standard layout map)
        thr_64x64 = mma_kk_64x64.get_slice(0)
        thr_64x128 = mma_kmn_64x128.get_slice(0)
        thr_128x128 = mma_mnmn_128x128.get_slice(0)

        t128x128_lay = thr_128x128.make_fragment_C(thr_128x128.partition_shape_C((128, 128))).layout
        t64x128_lay = thr_64x128.make_fragment_C(thr_64x128.partition_shape_C((64, 128))).layout
        t64x64_lay = thr_64x64.make_fragment_C(thr_64x64.partition_shape_C((64, 64))).layout

        tDH_acc = cute.make_tensor(tmem_ptr, t128x128_lay)
        tDV_acc = cute.make_tensor(tmem_ptr + 128, t64x128_lay)
        tDK_acc = cute.make_tensor(tmem_ptr + 128, t64x128_lay)
        tU_acc = cute.make_tensor(tmem_ptr + 256, t64x128_lay)
        tDQ_acc = cute.make_tensor(tmem_ptr + 256, t64x128_lay)
        tDP_acc = cute.make_tensor(tmem_ptr + 256, t64x64_lay)
        tP_acc = cute.make_tensor(tmem_ptr + 384, t64x64_lay)
        tDA_acc = cute.make_tensor(tmem_ptr + 384, t64x64_lay)
        tDAg_acc = cute.make_tensor(tmem_ptr + 448, t64x64_lay)
        tAt_acc = cute.make_tensor(tmem_ptr + 448, t64x64_lay)

        scale_f = Float32(self.scale)

        # ====================================================================
        # WG 0 (warps 0..3): Consumer_S — dSt/dS0 [128, 128], g tables, dOg (160 regs)
        # ====================================================================
        if warp_idx < Int32(4):
            cute.arch.setmaxregister_increase(160)
            if ni > Int32(0):
                tDH_sub = tDH_acc[(None, None), 0, 0]
                ld_s_atom = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(64)), Float32
                )
                st_s_atom = cute.make_copy_atom(
                    tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(64)), Float32
                )
                thr_ld_s = tcgen05.make_tmem_copy(ld_s_atom, tDH_sub).get_slice(tidx)
                thr_st_s = tcgen05.make_tmem_copy(st_s_atom, tDH_sub).get_slice(tidx)
                tDHs_ld = thr_ld_s.partition_S(tDH_sub)
                tDHs_st = thr_st_s.partition_D(tDH_sub)

                c_id_s = thr_128x128.partition_C(cute.make_identity_tensor((128, 128)))[
                    (None, None), 0, 0
                ]
                rDH = cute.make_rmem_tensor(thr_ld_s.partition_D(c_id_s).shape, Float32)
                rDH_L = rDH[None, 0, 0]
                rDH_R = rDH[None, 0, 1]
                rS_bf = cute.make_rmem_tensor((8,), BFloat16)

                dog_row = tidx >> Int32(1)
                dog_half = (tidx & Int32(1)) * Int32(8)

                for r_rep in cutlass.range(0, n_reps, unroll=1):
                    i_hv = i_hv_base + r_rep
                    if cutlass.const_expr(self.grouped_qk):
                        if r_rep > Int32(0):
                            cute.arch.barrier()
                            if tidx == Int32(0):
                                cute.arch.mbarrier_init(mb_s + 0, 387)
                                cute.arch.mbarrier_init(mb_s + 1, 257)
                                cute.arch.mbarrier_init(mb_s + 2, 257)
                                cute.arch.mbarrier_init(mb_s + 3, 256)
                                cute.arch.mbarrier_init(mb_s + 4, 384)
                                cute.arch.mbarrier_init(mb_s + 5, 257)
                                cute.arch.mbarrier_init(mb_s + 6, 256)
                                cute.arch.mbarrier_init(mb_s + 7, 256)
                                cute.arch.mbarrier_init(mb_s + 8, 384)
                                cute.arch.mbarrier_init(mb_s + 9, 256)
                                cute.arch.mbarrier_init(mb_s + 10, 257)
                                cute.arch.mbarrier_init(mb_s + 11, 256)
                                cute.arch.mbarrier_init(mb_s + 12, 128)
                                cute.arch.mbarrier_init(mb_s + 13, 256)
                                cute.arch.mbarrier_init(mb_s + 14, 256)
                                cute.arch.mbarrier_init(mb_s + 15, 256)
                                cute.arch.mbarrier_init(mb_s + 16, 128)
                                for tc_i in cutlass.range_constexpr(19):
                                    cute.arch.mbarrier_init(mb_tc + tc_i, 1)
                                cute.arch.mbarrier_init(mb_prev + 0, 1)
                                cute.arch.mbarrier_init(mb_prev + 1, 1)
                                cute.arch.mbarrier_init_fence()
                            cute.arch.barrier()

                    if cutlass.const_expr(self.has_dht):
                        for c in cutlass.range(0, 64, unroll_full=True):
                            rDH_L[c] = mDHT[p, i_hv, tidx, c]
                        for c in cutlass.range(0, 64, unroll_full=True):
                            rDH_R[c] = mDHT[p, i_hv, tidx, Int32(64) + c]
                    else:
                        rDH.fill(Float32(0.0))

                    _store_s128_from_regs(rDH_L, rDH_R, rS_bf, sDSt, tidx)
                    cute.arch.fence_proxy("async.shared", space="cta")

                    for i_s in cutlass.range(0, ni, unroll=1):
                        ph = i_s & Int32(1)
                        cute.arch.mbarrier_arrive(mb_s + 0)

                        # Stage 00: compute g_exp, g_rev (+ snapshot sKRstd if last rep & has_l2norm)
                        cute.arch.mbarrier_wait(mb_s + 0, ph)
                        if tidx < Int32(64):
                            gv = sG[tidx]
                            g_end = sG[Int32(63)]
                            sGexp[tidx] = _ex2_ftz(gv * Float32(_LOG2E))
                            sGrev[tidx] = _ex2_ftz((g_end - gv) * Float32(_LOG2E))
                            if cutlass.const_expr(self.has_l2norm):
                                if r_rep == Int32(n_reps - 1):
                                    sKRstd_cur[tidx] = sKRstd[tidx]
                        cute.arch.mbarrier_arrive(mb_s + 1)

                        # Stage 01..03: dS0 = g_last * dSt -> tDH (in-place packed FMUL2)
                        cute.arch.mbarrier_wait(mb_s + 1, ph)
                        g_last = sGexp[Int32(63)]
                        gl_pair = (g_last, g_last)
                        for c in cutlass.range_constexpr(0, 64, 2):
                            p0, p1 = cute.arch.mul_packed_f32x2((rDH_L[c], rDH_L[c + 1]), gl_pair)
                            rDH_L[c] = p0
                            rDH_L[c + 1] = p1
                        for c in cutlass.range_constexpr(0, 64, 2):
                            p0, p1 = cute.arch.mul_packed_f32x2((rDH_R[c], rDH_R[c + 1]), gl_pair)
                            rDH_R[c] = p0
                            rDH_R[c + 1] = p1
                        cute.copy(thr_st_s, rDH, tDHs_st)
                        cute.arch.fence_view_async_tmem_store()
                        cute.arch.mbarrier_arrive(mb_s + 4)

                        # Stage 04..07: dg_last_3 = sum(dS0 * sH)
                        cute.arch.mbarrier_wait(mb_s + 4, ph)
                        dot_acc = _load_s128_dot_acc(rDH_L, rDH_R, rS_bf, sH, tidx)
                        dot_acc = dot_acc + cute.arch.shuffle_sync_bfly(dot_acc, offset=16)
                        dot_acc = dot_acc + cute.arch.shuffle_sync_bfly(dot_acc, offset=8)
                        dot_acc = dot_acc + cute.arch.shuffle_sync_bfly(dot_acc, offset=4)
                        dot_acc = dot_acc + cute.arch.shuffle_sync_bfly(dot_acc, offset=2)
                        dot_acc = dot_acc + cute.arch.shuffle_sync_bfly(dot_acc, offset=1)
                        if lane_idx == Int32(0):
                            sS0Dot[warp_idx] = dot_acc
                        cute.arch.mbarrier_arrive(mb_s + 8)
                        cute.arch.mbarrier_wait(mb_s + 8, ph)
                        cute.arch.mbarrier_wait(mb_s + 9, ph)

                        # Stage 10: add dg_last_3 to sDg[63]
                        cute.arch.mbarrier_wait(mb_s + 10, ph)
                        if tidx == Int32(0):
                            dg_l3 = (
                                sS0Dot[Int32(0)]
                                + sS0Dot[Int32(1)]
                                + sS0Dot[Int32(2)]
                                + sS0Dot[Int32(3)]
                            )
                            sDg[Int32(63)] = sDg[Int32(63)] + dg_l3
                        cute.arch.mbarrier_arrive(mb_s + 11)

                        # Stage 11: wait for MMA 11 (dS0 += K^T @ dVg)
                        cute.arch.mbarrier_wait(mb_s + 11, ph)
                        cute.arch.mbarrier_wait(mb_tc + 12, ph)  # tcbar_11
                        cute.arch.mbarrier_arrive(mb_s + 12)
                        cute.arch.mbarrier_wait(mb_s + 12, ph)

                        # Stage 13: dOg = scale * g_exp * sDO -> sTmp2_3
                        cute.arch.mbarrier_wait(mb_s + 13, ph)
                        sc_dog = scale_f * sGexp[dog_row]
                        sDO_tiled = cute.flat_divide(sDO[dog_row, None], (8,))
                        sDog_tiled = cute.flat_divide(sTmp2_3[dog_row, None], (8,))
                        for k8 in cutlass.range_constexpr(8):
                            cute.autovec_copy(sDO_tiled[None, dog_half + Int32(k8)], rS_bf)
                            rS_bf.store((rS_bf.load().to(Float32) * sc_dog).to(BFloat16))
                            cute.autovec_copy(rS_bf, sDog_tiled[None, dog_half + Int32(k8)])
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.mbarrier_arrive(mb_s + 14)

                        # Stage 14: wait for MMA 14 (dS0 += Q^T @ dOg)
                        cute.arch.mbarrier_wait(mb_s + 14, ph)
                        cute.arch.mbarrier_wait(mb_tc + 17, ph)  # tcbar_14
                        cute.arch.mbarrier_arrive(mb_s + 15)

                        # Stage 15: load updated dS0 from tDH and publish sDSt for next chunk
                        cute.arch.mbarrier_wait(mb_s + 15, ph)
                        if i_s + Int32(1) < ni:
                            cute.copy(thr_ld_s, tDHs_ld, rDH)
                            cute.arch.fence_view_async_tmem_load()
                            _store_s128_from_regs(rDH_L, rDH_R, rS_bf, sDSt, tidx)
                            cute.arch.fence_proxy("async.shared", space="cta")

        # ====================================================================
        # WG 1 (warps 4..7): Consumer_K — dVp, dV, dVg, dg_1, K copy, dK, dg_k (144 regs)
        # ====================================================================
        elif warp_idx < Int32(8):
            cute.arch.setmaxregister_increase(144)
            if ni > Int32(0):
                tidx_wg = tidx - Int32(128)
                w_local = warp_idx - Int32(4)
                row0 = w_local * Int32(16) + (lane_idx >> Int32(2))
                row1 = row0 + Int32(8)
                c_base = (lane_idx & Int32(3)) * Int32(2)

                tDV_sub = tDV_acc[(None, None), 0, 0]
                tU_sub = tU_acc[(None, None), 0, 0]
                tDK_sub = tDK_acc[(None, None), 0, 0]

                ld_128_atom = cute.make_copy_atom(
                    tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(16)), Float32
                )
                st_128_atom = cute.make_copy_atom(
                    tcgen05.copy.St16x256bOp(tcgen05.copy.Repetition(16)), Float32
                )
                tiled_ld_128 = tcgen05.make_tmem_copy(ld_128_atom, tDV_sub)
                tiled_st_128 = tcgen05.make_tmem_copy(st_128_atom, tDV_sub)
                thr_ld_128 = tiled_ld_128.get_slice(tidx_wg)
                thr_st_128 = tiled_st_128.get_slice(tidx_wg)

                tDVs_ld = thr_ld_128.partition_S(tDV_sub)
                tDVs_st = thr_st_128.partition_D(tDV_sub)
                tUs_ld = thr_ld_128.partition_S(tU_sub)
                tDKs_ld = thr_ld_128.partition_S(tDK_sub)
                tDKs_st = thr_st_128.partition_D(tDK_sub)

                c_id_128 = thr_64x128.partition_C(cute.make_identity_tensor((64, 128)))[
                    (None, None), 0, 0
                ]
                rA = cute.make_rmem_tensor(thr_ld_128.partition_D(c_id_128).shape, Float32)
                rB = cute.make_rmem_tensor(rA.shape, Float32)
                rBf = cute.make_rmem_tensor(rA.shape, BFloat16)

                # Single SW128 base register shared across all 8 (64, 128) SMEM tiles (0 addr spills!)
                a0_128 = (
                    storage.sTile128.data_ptr().toint()
                    + (w_local * Int32(16) + (lane_idx & Int32(15))) * Int32(128)
                    + (((lane_idx >> Int32(4)) ^ (lane_idx & Int32(7))) * Int32(16))
                )

                for r_rep in cutlass.range(0, n_reps, unroll=1):
                    i_hv = i_hv_base + r_rep
                    dk_head = i_hg if cutlass.const_expr(self.grouped_qk) else i_hv
                    if cutlass.const_expr(self.grouped_qk):
                        if r_rep > Int32(0):
                            cute.arch.barrier()
                            cute.arch.barrier()

                    for i_s in cutlass.range(0, ni, unroll=1):
                        ph = i_s & Int32(1)
                        cute.arch.mbarrier_arrive(mb_s + 0)

                        # Stage 00: write previous chunk's dK (held in rA) to sOut (tile 4)
                        cute.arch.mbarrier_wait(mb_s + 0, ph)
                        if i_s > Int32(0):
                            _cvt_f32_to_bf16_frag(rA, rBf, 16)
                            _stsm_64x128_sw128(a0_128, 4 * 16384, rBf)
                            cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.mbarrier_arrive(mb_s + 1)

                        # Stage 01: wait MMA 1 (dVp = K @ dSt), scale by g_rev
                        cute.arch.mbarrier_wait(mb_s + 1, ph)
                        cute.arch.mbarrier_wait(mb_tc + 1, ph)  # tcbar_01
                        cute.copy(thr_ld_128, tDVs_ld, rB)
                        cute.arch.fence_view_async_tmem_load()
                        gr0 = sGrev[row0]
                        gr1 = sGrev[row1]
                        _scale_rows_128_inplace(rB, gr0, gr1)
                        cute.copy(thr_st_128, rB, tDVs_st)
                        cute.arch.fence_view_async_tmem_store()
                        cute.arch.mbarrier_arrive(mb_s + 2)

                        # Stage 02: wait MMA 2 (dVp += Pg^T @ dO), read dVp
                        cute.arch.mbarrier_wait(mb_s + 2, ph)
                        cute.arch.mbarrier_wait(mb_tc + 2, ph)  # tcbar_02
                        cute.copy(thr_ld_128, tDVs_ld, rB)
                        cute.arch.fence_view_async_tmem_load()
                        cute.arch.mbarrier_arrive(mb_s + 3)

                        # Stage 03: store dVp -> sTmp2_1 (tile 5)
                        cute.arch.mbarrier_wait(mb_s + 3, ph)
                        _cvt_f32_to_bf16_frag(rB, rBf, 16)
                        _stsm_64x128_sw128(a0_128, 5 * 16384, rBf)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.mbarrier_arrive(mb_s + 4)

                        # Stage 04: read U from tU -> rA, wait MMA 4 (dV = Ag^T @ dVp)
                        cute.arch.mbarrier_wait(mb_s + 4, ph)
                        cute.copy(thr_ld_128, tUs_ld, rA)
                        cute.arch.fence_view_async_tmem_load()
                        cute.arch.mbarrier_wait(mb_tc + 4, ph)  # tcbar_04
                        cute.arch.mbarrier_arrive(mb_s + 5)

                        # Stage 05: read dV -> rB; compute dg_1 = -g_exp * sum(U * dV)
                        #           write dV -> sOut (tile 4) and dVg = -g_exp * dV -> sTmp2_3 (tile 7)
                        cute.arch.mbarrier_wait(mb_s + 5, ph)
                        cute.copy(thr_ld_128, tDVs_ld, rB)
                        cute.arch.fence_view_async_tmem_load()
                        ng0 = -sGexp[row0]
                        ng1 = -sGexp[row1]
                        dg1_r0, dg1_r1 = _dot_row_sum_128_ff(rA, rB)
                        if (lane_idx & Int32(3)) == Int32(0):
                            sDg[row0] = dg1_r0 * ng0
                            sDg[row1] = dg1_r1 * ng1

                        _cvt_f32_to_bf16_frag(rB, rBf, 16)
                        _stsm_64x128_sw128(a0_128, 4 * 16384, rBf)
                        _scale_rows_128_inplace(rB, ng0, ng1)
                        _cvt_f32_to_bf16_frag(rB, rBf, 16)
                        _stsm_64x128_sw128(a0_128, 7 * 16384, rBf)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.mbarrier_arrive(mb_s + 6)

                        # Stage 06: snapshot sK (tile 1) -> sTmp2_2 (tile 6)
                        cute.arch.mbarrier_wait(mb_s + 6, ph)
                        _ldsm_64x128_sw128(a0_128, 1 * 16384, rBf)
                        _stsm_64x128_sw128(a0_128, 6 * 16384, rBf)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.mbarrier_arrive(mb_s + 7)

                        # Stage 07: wait MMA 7 (dK = Vp @ dSt^T)
                        cute.arch.mbarrier_wait(mb_s + 7, ph)
                        cute.arch.mbarrier_wait(mb_tc + 8, ph)  # tcbar_07
                        cute.arch.mbarrier_arrive(mb_s + 8)

                        # Stage 08: dK *= g_rev -> tDK; dg_k = -sum(K * dK); dg_k_total
                        cute.arch.mbarrier_wait(mb_s + 8, ph)
                        cute.copy(thr_ld_128, tDKs_ld, rA)
                        cute.arch.fence_view_async_tmem_load()
                        _scale_rows_128_inplace(rA, gr0, gr1)
                        cute.copy(thr_st_128, rA, tDKs_st)
                        cute.arch.fence_view_async_tmem_store()

                        _ldsm_64x128_sw128(a0_128, 6 * 16384, rBf)
                        dgk_r0_p, dgk_r1_p = _dot_row_sum_128_fbf(rA, rBf)
                        dgk_r0 = -dgk_r0_p
                        dgk_r1 = -dgk_r1_p
                        val_tot = (
                            (dgk_r0 + dgk_r1)
                            if ((lane_idx & Int32(3)) == Int32(0))
                            else Float32(0.0)
                        )
                        val_tot = val_tot + cute.arch.shuffle_sync_bfly(val_tot, offset=4)
                        val_tot = val_tot + cute.arch.shuffle_sync_bfly(val_tot, offset=8)
                        val_tot = val_tot + cute.arch.shuffle_sync_bfly(val_tot, offset=16)
                        if lane_idx == Int32(0):
                            sDkDot[w_local] = val_tot
                        cute.arch.mbarrier_arrive(mb_s + 9)

                        # Stage 09: add dg_k to sDg and subtract dg_k_total from sDg[63]; wait MMA 9
                        cute.arch.mbarrier_wait(mb_s + 9, ph)
                        if (lane_idx & Int32(3)) == Int32(0):
                            sDg[row0] = sDg[row0] + dgk_r0
                            sDg[row1] = sDg[row1] + dgk_r1
                        cute.arch.barrier(barrier_id=3, number_of_threads=128)
                        if tidx_wg == Int32(0):
                            dk_tot = (
                                sDkDot[Int32(0)]
                                + sDkDot[Int32(1)]
                                + sDkDot[Int32(2)]
                                + sDkDot[Int32(3)]
                            )
                            sDg[Int32(63)] = sDg[Int32(63)] - dk_tot
                        cute.arch.mbarrier_wait(mb_tc + 10, ph)  # tcbar_09
                        cute.arch.mbarrier_arrive(mb_s + 10)
                        cute.arch.mbarrier_wait(mb_s + 10, ph)

                        # Stage 12: wait MMA 12 (dK += dP^T @ Q)
                        cute.arch.mbarrier_wait(mb_s + 12, ph)
                        cute.arch.mbarrier_wait(mb_tc + 13, ph)  # tcbar_12
                        cute.arch.mbarrier_arrive(mb_s + 13)
                        cute.arch.mbarrier_wait(mb_s + 13, ph)

                        # Stage 15: wait MMA 15 (dK += dAs @ K), load final dK -> rA
                        #           (+ accumulate dk_prev from sOut & fuse l2norm_bwd when grouped!)
                        cute.arch.mbarrier_wait(mb_s + 15, ph)
                        cute.arch.mbarrier_wait(mb_tc + 18, ph)  # tcbar_15
                        cute.copy(thr_ld_128, tDKs_ld, rA)
                        cute.arch.fence_view_async_tmem_load()
                        if cutlass.const_expr(self.grouped_qk):
                            if r_rep > Int32(0):
                                cute.arch.mbarrier_wait(mb_prev + 1, ph)
                                _ldsm_64x128_sw128(a0_128, 4 * 16384, rBf)
                                _add_bf16_to_f32_128_inplace(rA, rBf)
                            if cutlass.const_expr(self.has_l2norm):
                                if r_rep == Int32(n_reps - 1):
                                    _ldsm_64x128_sw128(a0_128, 6 * 16384, rBf)
                                    dot_k0, dot_k1 = _dot_row_sum_128_fbf(rA, rBf)
                                    _l2norm_bwd_128_inplace(
                                        rA,
                                        rBf,
                                        sKRstd_cur[row0],
                                        sKRstd_cur[row1],
                                        dot_k0,
                                        dot_k1,
                                    )

                    # Epilogue: store final chunk (ci = 0, c0 = bos) dK directly from rA
                    tok0 = Int64(bos) + Int64(row0)
                    if tok0 < Int64(eos):
                        for rep in cutlass.range_constexpr(16):
                            for c2 in cutlass.range_constexpr(2):
                                col = c_base + Int32(c2 + rep * 8)
                                mDK_flat[tok0, Int64(dk_head), col] = BFloat16(
                                    rA[((c2, 0, rep), 0), 0, 0]
                                )
                    tok1 = Int64(bos) + Int64(row1)
                    if tok1 < Int64(eos):
                        for rep in cutlass.range_constexpr(16):
                            for c2 in cutlass.range_constexpr(2):
                                col = c_base + Int32(c2 + rep * 8)
                                mDK_flat[tok1, Int64(dk_head), col] = BFloat16(
                                    rA[((c2, 1, rep), 0), 0, 0]
                                )
                    if cutlass.const_expr(self.grouped_qk):
                        if r_rep + Int32(1) < Int32(n_reps):
                            _fence_proxy_async_global()

        # ====================================================================
        # WG 2 (warps 8..11): Consumer_A — Pg, Ag, W, Vp, dAb, dP, dQ, dg_2, db, dAs (168 regs)
        # ====================================================================
        elif warp_idx < Int32(12):
            cute.arch.setmaxregister_increase(168)
            if ni > Int32(0):
                tidx_wg = tidx - Int32(256)
                w_local = warp_idx - Int32(8)
                row0 = w_local * Int32(16) + (lane_idx >> Int32(2))
                row1 = row0 + Int32(8)
                c_base = (lane_idx & Int32(3)) * Int32(2)

                # (64, 64) TMEM copy atoms & partitions
                tP_sub = tP_acc[(None, None), 0, 0]
                tDA_sub = tDA_acc[(None, None), 0, 0]
                tDAg_sub = tDAg_acc[(None, None), 0, 0]
                tAt_sub = tAt_acc[(None, None), 0, 0]
                tDP_sub = tDP_acc[(None, None), 0, 0]

                ld_64_atom = cute.make_copy_atom(
                    tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(8)), Float32
                )
                st_64_atom = cute.make_copy_atom(
                    tcgen05.copy.St16x256bOp(tcgen05.copy.Repetition(8)), Float32
                )
                tiled_ld_64 = tcgen05.make_tmem_copy(ld_64_atom, tP_sub)
                tiled_st_64 = tcgen05.make_tmem_copy(st_64_atom, tP_sub)
                thr_ld_64 = tiled_ld_64.get_slice(tidx_wg)
                thr_st_64 = tiled_st_64.get_slice(tidx_wg)

                tPs_ld = thr_ld_64.partition_S(tP_sub)
                tPs_st = thr_st_64.partition_D(tP_sub)
                tDAs_ld = thr_ld_64.partition_S(tDA_sub)
                tDAgs_ld = thr_ld_64.partition_S(tDAg_sub)
                tDAgs_st = thr_st_64.partition_D(tDAg_sub)
                tAts_ld = thr_ld_64.partition_S(tAt_sub)
                tDPs_ld = thr_ld_64.partition_S(tDP_sub)

                c_id_64 = thr_64x64.partition_C(cute.make_identity_tensor((64, 64)))[
                    (None, None), 0, 0
                ]
                rP64 = cute.make_rmem_tensor(thr_ld_64.partition_D(c_id_64).shape, Float32)
                rA64 = cute.make_rmem_tensor(rP64.shape, Float32)
                rD64 = cute.make_rmem_tensor(rP64.shape, Float32)
                rBf64 = cute.make_rmem_tensor(rP64.shape, BFloat16)

                sCol32 = cute.make_tensor(
                    cute.recast_ptr(storage.sTile64.data_ptr(), dtype=Float32) + Int32(4096),
                    cute.make_layout((32, 64), stride=(64, 1)),
                )

                # (64, 128) TMEM copy atoms & partitions (tU / tDQ)
                tU_sub = tU_acc[(None, None), 0, 0]
                tDQ_sub = tDQ_acc[(None, None), 0, 0]
                ld_128_atom = cute.make_copy_atom(
                    tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(16)), Float32
                )
                st_128_atom = cute.make_copy_atom(
                    tcgen05.copy.St16x256bOp(tcgen05.copy.Repetition(16)), Float32
                )
                tiled_ld_128 = tcgen05.make_tmem_copy(ld_128_atom, tU_sub)
                tiled_st_128 = tcgen05.make_tmem_copy(st_128_atom, tDQ_sub)
                thr_ld_128 = tiled_ld_128.get_slice(tidx_wg)
                thr_st_128 = tiled_st_128.get_slice(tidx_wg)

                tUs_ld = thr_ld_128.partition_S(tU_sub)
                tDQs_ld = thr_ld_128.partition_S(tDQ_sub)
                tDQs_st = thr_st_128.partition_D(tDQ_sub)

                c_id_128 = thr_64x128.partition_C(cute.make_identity_tensor((64, 128)))[
                    (None, None), 0, 0
                ]
                rU128 = cute.make_rmem_tensor(thr_ld_128.partition_D(c_id_128).shape, Float32)
                rBf128 = cute.make_rmem_tensor(rU128.shape, BFloat16)

                # 3 single SW128 base registers shared across all 11 SMEM tile views (0 addr spills!)
                sw128_off = (w_local * Int32(16) + (lane_idx & Int32(15))) * Int32(128) + (
                    ((lane_idx >> Int32(4)) ^ (lane_idx & Int32(7))) * Int32(16)
                )
                a0_128 = storage.sTile128.data_ptr().toint() + sw128_off
                b0_64 = storage.sTile64.data_ptr().toint() + sw128_off
                sub_r_tr = (lane_idx >> Int32(4)) * Int32(8) + (lane_idx & Int32(7))
                c16_tr = w_local * Int32(2) + ((lane_idx >> Int32(3)) & Int32(1))
                b0_64_tr = (
                    storage.sTile64.data_ptr().toint()
                    + sub_r_tr * Int32(128)
                    + ((c16_tr ^ (lane_idx & Int32(7))) * Int32(16))
                )

                for r_rep in cutlass.range(0, n_reps, unroll=1):
                    if cutlass.const_expr(self.grouped_qk):
                        if r_rep > Int32(0):
                            cute.arch.barrier()
                            cute.arch.barrier()

                    for i_s in cutlass.range(0, ni, unroll=1):
                        ph = i_s & Int32(1)
                        cute.arch.mbarrier_arrive(mb_s + 0)

                        # Stage 00..01: build sGcur/sEpos/sEneg (+ snapshot sQRstd if last rep)
                        cute.arch.mbarrier_wait(mb_s + 0, ph)
                        if tidx_wg < Int32(64):
                            gv = sG[tidx_wg]
                            g_end = sG[Int32(63)]
                            g_first = sG[Int32(0)]
                            sGcur[tidx_wg] = gv
                            if cutlass.const_expr(self.has_l2norm):
                                if r_rep == Int32(n_reps - 1):
                                    sQRstd_cur[tidx_wg] = sQRstd[tidx_wg]
                            if (g_end > Float32(-120.0)) & (g_first <= Float32(0.0)):
                                g_mid = Float32(0.5) * g_end
                                sEpos[tidx_wg] = _ex2_ftz((gv - g_mid) * Float32(_LOG2E))
                                sEneg[tidx_wg] = _ex2_ftz((g_mid - gv) * Float32(_LOG2E))
                                if tidx_wg == Int32(0):
                                    sGfast[Int32(0)] = Int32(1)
                            else:
                                if tidx_wg == Int32(0):
                                    sGfast[Int32(0)] = Int32(0)
                        cute.arch.barrier(barrier_id=4, number_of_threads=128)
                        is_fast = sGfast[Int32(0)]
                        _fill_g_mat_64(rA64, sEpos, sEneg, sGcur, is_fast, row0, row1, c_base)

                        cute.arch.mbarrier_wait(mb_tc + 0, ph)  # tcbar_00 (P)
                        cute.copy(thr_ld_64, tPs_ld, rP64)
                        cute.arch.fence_view_async_tmem_load()
                        sc_pair = (scale_f, scale_f)
                        for rep in cutlass.range_constexpr(8):
                            p00, p01 = cute.arch.mul_packed_f32x2(
                                (rP64[((0, 0, rep), 0), 0, 0], rP64[((1, 0, rep), 0), 0, 0]),
                                (rA64[((0, 0, rep), 0), 0, 0], rA64[((1, 0, rep), 0), 0, 0]),
                            )
                            p10, p11 = cute.arch.mul_packed_f32x2(
                                (rP64[((0, 1, rep), 0), 0, 0], rP64[((1, 1, rep), 0), 0, 0]),
                                (rA64[((0, 1, rep), 0), 0, 0], rA64[((1, 1, rep), 0), 0, 0]),
                            )
                            q00, q01 = cute.arch.mul_packed_f32x2((p00, p01), sc_pair)
                            q10, q11 = cute.arch.mul_packed_f32x2((p10, p11), sc_pair)
                            rBf64[((0, 0, rep), 0), 0, 0] = BFloat16(q00)
                            rBf64[((1, 0, rep), 0), 0, 0] = BFloat16(q01)
                            rBf64[((0, 1, rep), 0), 0, 0] = BFloat16(q10)
                            rBf64[((1, 1, rep), 0), 0, 0] = BFloat16(q11)
                        _stsm_64x64_sw128(b0_64, 1 * 8192, rBf64)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.mbarrier_arrive(mb_s + 2)

                        # Stage 02: snapshot sB -> sBcur; Ag = A_r * b[col] * G (FMUL2!)
                        cute.arch.mbarrier_wait(mb_s + 2, ph)
                        if tidx_wg < Int32(64):
                            sBcur[tidx_wg] = sB[tidx_wg]
                        _ldsm_64x64_sw128(b0_64, 0, rBf64)
                        for rep in cutlass.range_constexpr(8):
                            col0 = c_base + Int32(rep * 8)
                            bc_pair = (sB[col0], sB[col0 + Int32(1)])
                            a00, a01 = cute.arch.mul_packed_f32x2(
                                (Float32(rBf64[((0, 0, rep), 0), 0, 0]), Float32(rBf64[((1, 0, rep), 0), 0, 0])),
                                (rA64[((0, 0, rep), 0), 0, 0], rA64[((1, 0, rep), 0), 0, 0]),
                            )
                            a10, a11 = cute.arch.mul_packed_f32x2(
                                (Float32(rBf64[((0, 1, rep), 0), 0, 0]), Float32(rBf64[((1, 1, rep), 0), 0, 0])),
                                (rA64[((0, 1, rep), 0), 0, 0], rA64[((1, 1, rep), 0), 0, 0]),
                            )
                            p00, p01 = cute.arch.mul_packed_f32x2((a00, a01), bc_pair)
                            p10, p11 = cute.arch.mul_packed_f32x2((a10, a11), bc_pair)
                            rBf64[((0, 0, rep), 0), 0, 0] = BFloat16(p00)
                            rBf64[((1, 0, rep), 0), 0, 0] = BFloat16(p01)
                            rBf64[((0, 1, rep), 0), 0, 0] = BFloat16(p10)
                            rBf64[((1, 1, rep), 0), 0, 0] = BFloat16(p11)
                        cute.arch.mbarrier_arrive(mb_s + 3)

                        # Stage 03: store Ag -> sTmp1_2 (tile 2); wait MMA 3 (U = K @ S0)
                        cute.arch.mbarrier_wait(mb_s + 3, ph)
                        _stsm_64x64_sw128(b0_64, 2 * 8192, rBf64)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.mbarrier_wait(mb_tc + 3, ph)  # tcbar_03 (U)
                        cute.arch.mbarrier_arrive(mb_s + 4)

                        # Stage 04: W = sV (tile 2) - g_exp * U -> sTmp2_2 (tile 6)
                        cute.arch.mbarrier_wait(mb_s + 4, ph)
                        _ldsm_64x128_sw128(a0_128, 2 * 16384, rBf128)
                        cute.copy(thr_ld_128, tUs_ld, rU128)
                        cute.arch.fence_view_async_tmem_load()
                        ng0 = (Float32(-sGexp[row0]), Float32(-sGexp[row0]))
                        ng1 = (Float32(-sGexp[row1]), Float32(-sGexp[row1]))
                        for rep in cutlass.range_constexpr(16):
                            w00, w01 = cute.arch.fma_packed_f32x2(
                                (rU128[((0, 0, rep), 0), 0, 0], rU128[((1, 0, rep), 0), 0, 0]),
                                ng0,
                                (Float32(rBf128[((0, 0, rep), 0), 0, 0]), Float32(rBf128[((1, 0, rep), 0), 0, 0])),
                            )
                            w10, w11 = cute.arch.fma_packed_f32x2(
                                (rU128[((0, 1, rep), 0), 0, 0], rU128[((1, 1, rep), 0), 0, 0]),
                                ng1,
                                (Float32(rBf128[((0, 1, rep), 0), 0, 0]), Float32(rBf128[((1, 1, rep), 0), 0, 0])),
                            )
                            rBf128[((0, 0, rep), 0), 0, 0] = BFloat16(w00)
                            rBf128[((1, 0, rep), 0), 0, 0] = BFloat16(w01)
                            rBf128[((0, 1, rep), 0), 0, 0] = BFloat16(w10)
                            rBf128[((1, 1, rep), 0), 0, 0] = BFloat16(w11)
                        _stsm_64x128_sw128(a0_128, 6 * 16384, rBf128)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.mbarrier_arrive(mb_s + 5)

                        # Stage 05: wait MMA 5a (Vp) & MMA 5b (dAg); store Vp -> sTmp2_1 (tile 5)
                        cute.arch.mbarrier_wait(mb_s + 5, ph)
                        cute.arch.mbarrier_wait(mb_tc + 5, ph)  # tcbar_05a
                        cute.arch.mbarrier_wait(mb_tc + 6, ph)  # tcbar_05b
                        cute.copy(thr_ld_128, tUs_ld, rU128)
                        cute.arch.fence_view_async_tmem_load()
                        _cvt_f32_to_bf16_frag(rU128, rBf128, 16)
                        _stsm_64x128_sw128(a0_128, 5 * 16384, rBf128)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.mbarrier_arrive(mb_s + 6)

                        # Stage 06: dAb = G * dAg -> in-place Slot E (tDAg); wait MMA 6 (dPg)
                        cute.arch.mbarrier_wait(mb_s + 6, ph)
                        _fill_g_mat_64(rA64, sEpos, sEneg, sGcur, is_fast, row0, row1, c_base)
                        cute.copy(thr_ld_64, tDAgs_ld, rD64)
                        cute.arch.fence_view_async_tmem_load()
                        _mul_64_inplace(rD64, rA64)
                        cute.copy(thr_st_64, rD64, tDAgs_st)
                        cute.arch.fence_view_async_tmem_store()
                        cute.arch.mbarrier_wait(mb_tc + 7, ph)  # tcbar_06 (dPg)
                        cute.arch.mbarrier_arrive(mb_s + 7)

                        # Stage 07: dP_s = scale * G * dPg; M_pg = P * dP_s -> Slot D; dP -> sTmp1_1
                        cute.arch.mbarrier_wait(mb_s + 7, ph)
                        cute.copy(thr_ld_64, tDPs_ld, rD64)
                        cute.copy(thr_ld_64, tPs_ld, rP64)
                        cute.arch.fence_view_async_tmem_load()
                        for rep in cutlass.range_constexpr(8):
                            g00, g01 = cute.arch.mul_packed_f32x2(
                                (rD64[((0, 0, rep), 0), 0, 0], rD64[((1, 0, rep), 0), 0, 0]),
                                (rA64[((0, 0, rep), 0), 0, 0], rA64[((1, 0, rep), 0), 0, 0]),
                            )
                            g10, g11 = cute.arch.mul_packed_f32x2(
                                (rD64[((0, 1, rep), 0), 0, 0], rD64[((1, 1, rep), 0), 0, 0]),
                                (rA64[((0, 1, rep), 0), 0, 0], rA64[((1, 1, rep), 0), 0, 0]),
                            )
                            d00, d01 = cute.arch.mul_packed_f32x2((g00, g01), sc_pair)
                            d10, d11 = cute.arch.mul_packed_f32x2((g10, g11), sc_pair)
                            m00, m01 = cute.arch.mul_packed_f32x2(
                                (rP64[((0, 0, rep), 0), 0, 0], rP64[((1, 0, rep), 0), 0, 0]), (d00, d01)
                            )
                            m10, m11 = cute.arch.mul_packed_f32x2(
                                (rP64[((0, 1, rep), 0), 0, 0], rP64[((1, 1, rep), 0), 0, 0]), (d10, d11)
                            )
                            rP64[((0, 0, rep), 0), 0, 0] = m00
                            rP64[((1, 0, rep), 0), 0, 0] = m01
                            rP64[((0, 1, rep), 0), 0, 0] = m10
                            rP64[((1, 1, rep), 0), 0, 0] = m11
                            rBf64[((0, 0, rep), 0), 0, 0] = BFloat16(d00)
                            rBf64[((1, 0, rep), 0), 0, 0] = BFloat16(d01)
                            rBf64[((0, 1, rep), 0), 0, 0] = BFloat16(d10)
                            rBf64[((1, 1, rep), 0), 0, 0] = BFloat16(d11)
                        cute.copy(thr_st_64, rP64, tPs_st)
                        cute.arch.fence_view_async_tmem_store()
                        _stsm_64x64_sw128(b0_64, 1 * 8192, rBf64)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.mbarrier_arrive(mb_s + 8)

                        # Stage 08: snapshot sQ (tile 0) -> sTmp2_1 (tile 5); wait MMA 8 (dQ = dO @ S0^T)
                        cute.arch.mbarrier_wait(mb_s + 8, ph)
                        _ldsm_64x128_sw128(a0_128, 0, rBf128)
                        _stsm_64x128_sw128(a0_128, 5 * 16384, rBf128)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.mbarrier_wait(mb_tc + 9, ph)  # tcbar_08 (dQ)
                        cute.arch.mbarrier_arrive(mb_s + 9)

                        # Stage 09: dQ *= scale * g_exp -> tDQ; dg_2 = sum(Q * dQ, axis=1)
                        cute.arch.mbarrier_wait(mb_s + 9, ph)
                        cute.copy(thr_ld_128, tDQs_ld, rU128)
                        cute.arch.fence_view_async_tmem_load()
                        sg0 = scale_f * sGexp[row0]
                        sg1 = scale_f * sGexp[row1]
                        _scale_rows_128_inplace(rU128, sg0, sg1)
                        cute.copy(thr_st_128, rU128, tDQs_st)
                        cute.arch.fence_view_async_tmem_store()
                        dg2_r0, dg2_r1 = _dot_row_sum_128_fbf(rU128, rBf128)
                        cute.arch.mbarrier_arrive(mb_s + 10)

                        # Stage 10: wait MMA 10 (dQ += dP @ K);
                        #           (+ accumulate dq_prev from sOut & fuse l2norm_bwd when grouped!)
                        cute.arch.mbarrier_wait(mb_s + 10, ph)
                        cute.arch.mbarrier_wait(mb_tc + 11, ph)  # tcbar_10 (dQ)
                        cute.copy(thr_ld_128, tDQs_ld, rU128)
                        cute.arch.fence_view_async_tmem_load()
                        if cutlass.const_expr(self.grouped_qk):
                            if r_rep > Int32(0):
                                cute.arch.mbarrier_wait(mb_prev + 0, ph)
                                _ldsm_64x128_sw128(a0_128, 4 * 16384, rBf128)
                                cute.arch.barrier(barrier_id=4, number_of_threads=128)
                                _add_bf16_to_f32_128_inplace(rU128, rBf128)
                            if cutlass.const_expr(self.has_l2norm):
                                if r_rep == Int32(n_reps - 1):
                                    _ldsm_64x128_sw128(a0_128, 5 * 16384, rBf128)
                                    dot_q0, dot_q1 = _dot_row_sum_128_fbf(rU128, rBf128)
                                    _l2norm_bwd_128_to_bf16(
                                        rU128,
                                        rBf128,
                                        sQRstd_cur[row0],
                                        sQRstd_cur[row1],
                                        dot_q0,
                                        dot_q1,
                                    )
                                else:
                                    _cvt_f32_to_bf16_frag(rU128, rBf128, 16)
                            else:
                                _cvt_f32_to_bf16_frag(rU128, rBf128, 16)
                        else:
                            _cvt_f32_to_bf16_frag(rU128, rBf128, 16)
                        _stsm_64x128_sw128(a0_128, 4 * 16384, rBf128)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.mbarrier_arrive(mb_s + 11)

                        # Stage 11..12: db_1 = col_sum(dAb*Ar), dg_2 += row_sum(M_all) - col_sum(M_all),
                        #               dAr = dAb * b[col] -> sTmp1_2
                        cute.arch.mbarrier_wait(mb_s + 11, ph)
                        _ldsm_64x64_sw128(b0_64, 0, rBf64)
                        cute.copy(thr_ld_64, tDAgs_ld, rD64)  # dAb
                        cute.copy(thr_ld_64, tPs_ld, rP64)    # M_pg
                        cute.arch.fence_view_async_tmem_load()

                        for rep in cutlass.range_constexpr(8):
                            a00, a01 = cute.arch.mul_packed_f32x2(
                                (Float32(rBf64[((0, 0, rep), 0), 0, 0]), Float32(rBf64[((1, 0, rep), 0), 0, 0])),
                                (rD64[((0, 0, rep), 0), 0, 0], rD64[((1, 0, rep), 0), 0, 0]),
                            )
                            a10, a11 = cute.arch.mul_packed_f32x2(
                                (Float32(rBf64[((0, 1, rep), 0), 0, 0]), Float32(rBf64[((1, 1, rep), 0), 0, 0])),
                                (rD64[((0, 1, rep), 0), 0, 0], rD64[((1, 1, rep), 0), 0, 0]),
                            )
                            rA64[((0, 0, rep), 0), 0, 0] = a00
                            rA64[((1, 0, rep), 0), 0, 0] = a01
                            rA64[((0, 1, rep), 0), 0, 0] = a10
                            rA64[((1, 1, rep), 0), 0, 0] = a11
                        db1_r0, db1_r1 = _col_sum_smem_64(
                            rA64, sCol32, sColPart, tidx_wg, w_local, lane_idx, row0, row1
                        )

                        for rep in cutlass.range_constexpr(8):
                            col0 = c_base + Int32(rep * 8)
                            bc_pair = (sBcur[col0], sBcur[col0 + Int32(1)])
                            m00, m01 = cute.arch.fma_packed_f32x2(
                                (rA64[((0, 0, rep), 0), 0, 0], rA64[((1, 0, rep), 0), 0, 0]),
                                bc_pair,
                                (rP64[((0, 0, rep), 0), 0, 0], rP64[((1, 0, rep), 0), 0, 0]),
                            )
                            m10, m11 = cute.arch.fma_packed_f32x2(
                                (rA64[((0, 1, rep), 0), 0, 0], rA64[((1, 1, rep), 0), 0, 0]),
                                bc_pair,
                                (rP64[((0, 1, rep), 0), 0, 0], rP64[((1, 1, rep), 0), 0, 0]),
                            )
                            rA64[((0, 0, rep), 0), 0, 0] = m00
                            rA64[((1, 0, rep), 0), 0, 0] = m01
                            rA64[((0, 1, rep), 0), 0, 0] = m10
                            rA64[((1, 1, rep), 0), 0, 0] = m11
                            d00, d01 = cute.arch.mul_packed_f32x2(
                                (rD64[((0, 0, rep), 0), 0, 0], rD64[((1, 0, rep), 0), 0, 0]),
                                bc_pair,
                            )
                            d10, d11 = cute.arch.mul_packed_f32x2(
                                (rD64[((0, 1, rep), 0), 0, 0], rD64[((1, 1, rep), 0), 0, 0]),
                                bc_pair,
                            )
                            rBf64[((0, 0, rep), 0), 0, 0] = BFloat16(d00)
                            rBf64[((1, 0, rep), 0), 0, 0] = BFloat16(d01)
                            rBf64[((0, 1, rep), 0), 0, 0] = BFloat16(d10)
                            rBf64[((1, 1, rep), 0), 0, 0] = BFloat16(d11)

                        rm_r0, rm_r1 = _row_sum_tmem_64(rA64, 8)
                        cm_r0, cm_r1 = _col_sum_smem_64(
                            rA64, sCol32, sColPart, tidx_wg, w_local, lane_idx, row0, row1
                        )
                        if (lane_idx & Int32(3)) == Int32(0):
                            sDg[row0] = sDg[row0] + dg2_r0 + rm_r0 - cm_r0
                            sDg[row1] = sDg[row1] + dg2_r1 + rm_r1 - cm_r1

                        _stsm_64x64_sw128(b0_64, 2 * 8192, rBf64)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.mbarrier_arrive(mb_s + 13)

                        # Stage 13: wait MMA 13a/13b/13c -> dA = StrictLower(-dA_raw)
                        cute.arch.mbarrier_wait(mb_s + 13, ph)
                        cute.arch.mbarrier_wait(mb_tc + 14, ph)  # tcbar_13a
                        cute.copy(thr_ld_64, tDAs_ld, rD64)
                        cute.arch.fence_view_async_tmem_load()
                        _cvt_f32_to_bf16_frag(rD64, rBf64, 8)
                        _stsm_64x64_sw128(b0_64, 2 * 8192, rBf64)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.mbarrier_arrive(mb_s + 16)  # bar_13a

                        cute.arch.mbarrier_wait(mb_tc + 15, ph)  # tcbar_13b
                        cute.copy(thr_ld_64, tDAs_ld, rD64)
                        cute.arch.fence_view_async_tmem_load()
                        for rep in cutlass.range_constexpr(8):
                            for c2 in cutlass.range_constexpr(2):
                                col = c_base + Int32(c2 + rep * 8)
                                rD64[((c2, 0, rep), 0), 0, 0] = (
                                    -rD64[((c2, 0, rep), 0), 0, 0] if (row0 > col) else Float32(0.0)
                                )
                                rD64[((c2, 1, rep), 0), 0, 0] = (
                                    -rD64[((c2, 1, rep), 0), 0, 0] if (row1 > col) else Float32(0.0)
                                )
                        cute.arch.mbarrier_wait(mb_tc + 16, ph)  # tcbar_13c (At)
                        cute.arch.mbarrier_arrive(mb_s + 14)

                        # Stage 14: db = db_1 + row_sum(dA * At); dAs = dAt + dAt^T -> sTmp1_2
                        cute.arch.mbarrier_wait(mb_s + 14, ph)
                        cute.copy(thr_ld_64, tAts_ld, rA64)
                        cute.arch.fence_view_async_tmem_load()
                        _mul_64_inplace(rA64, rD64)
                        db2_r0, db2_r1 = _row_sum_tmem_64(rA64, 8)
                        if (lane_idx & Int32(3)) == Int32(0):
                            sDb[row0] = db1_r0 + db2_r0
                            sDb[row1] = db1_r1 + db2_r1

                        br0 = sBcur[row0]
                        br1 = sBcur[row1]
                        _scale_rows_64_inplace(rD64, br0, br1)
                        _cvt_f32_to_bf16_frag(rD64, rBf64, 8)
                        _stsm_64x64_sw128(b0_64, 2 * 8192, rBf64)
                        cute.arch.barrier(barrier_id=4, number_of_threads=128)
                        _ldsm_64x64_sw128_trans(b0_64_tr, 2 * 8192, rBf64)
                        cute.arch.barrier(barrier_id=4, number_of_threads=128)
                        for rep in cutlass.range_constexpr(8):
                            s00, s01 = cute.arch.add_packed_f32x2(
                                (rD64[((0, 0, rep), 0), 0, 0], rD64[((1, 0, rep), 0), 0, 0]),
                                (Float32(rBf64[((0, 0, rep), 0), 0, 0]), Float32(rBf64[((1, 0, rep), 0), 0, 0])),
                            )
                            s10, s11 = cute.arch.add_packed_f32x2(
                                (rD64[((0, 1, rep), 0), 0, 0], rD64[((1, 1, rep), 0), 0, 0]),
                                (Float32(rBf64[((0, 1, rep), 0), 0, 0]), Float32(rBf64[((1, 1, rep), 0), 0, 0])),
                            )
                            rBf64[((0, 0, rep), 0), 0, 0] = BFloat16(s00)
                            rBf64[((1, 0, rep), 0), 0, 0] = BFloat16(s01)
                            rBf64[((0, 1, rep), 0), 0, 0] = BFloat16(s10)
                            rBf64[((1, 1, rep), 0), 0, 0] = BFloat16(s11)
                        _stsm_64x64_sw128(b0_64, 2 * 8192, rBf64)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.mbarrier_arrive(mb_s + 15)
                        cute.arch.mbarrier_wait(mb_s + 15, ph)

        # ====================================================================
        # WG 3 (warps 12..15): Producer (MMA / TMA VKQ+g / TMA HADO+b / Stores+PrevLoad) (40 regs)
        # ====================================================================
        else:
            cute.arch.setmaxregister_decrease(40)
            if ni > Int32(0):
                if warp_idx == Int32(12):
                    # Warp 12: all 19 tcgen05 UMMAs via single-elect.sync inline PTX (0 UR spills!)
                    tmem_base = storage.tmem_addr.get_tensor(cute.make_layout((1,)))[Int32(0)]
                    tm_dh = tmem_base
                    tm_dv = tmem_base + Int32(128)
                    tm_dk = tmem_base + Int32(128)
                    tm_u = tmem_base + Int32(256)
                    tm_dq = tmem_base + Int32(256)
                    tm_dp = tmem_base + Int32(256)
                    tm_p = tmem_base + Int32(384)
                    tm_da = tmem_base + Int32(384)
                    tm_dag = tmem_base + Int32(448)
                    tm_at = tmem_base + Int32(448)

                    p_T128 = storage.sTile128.data_ptr().toint()
                    p_Q = p_T128
                    p_K = p_T128 + Int32(16384)
                    p_DO = p_T128 + Int32(3 * 16384)
                    p_T21 = p_T128 + Int32(5 * 16384)
                    p_T22 = p_T128 + Int32(6 * 16384)
                    p_T23 = p_T128 + Int32(7 * 16384)
                    p_T64 = storage.sTile64.data_ptr().toint()
                    p_A = p_T64
                    p_T11 = p_T64 + Int32(8192)
                    p_T12 = p_T64 + Int32(2 * 8192)
                    p_H = storage.sH.data_ptr().toint()
                    p_DSt = storage.sDSt.data_ptr().toint()
                    p_tc0 = mb_tc.toint()
                    p_z = storage.sZero.data_ptr().toint()

                    for r_rep in cutlass.range(0, n_reps, unroll=1):
                        if cutlass.const_expr(self.grouped_qk):
                            if r_rep > Int32(0):
                                cute.arch.barrier()
                                cute.arch.barrier()

                        for i_s in cutlass.range(0, ni, unroll=1):
                            ph = i_s & Int32(1)
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive(mb_s + 0)

                            # 00: P = Q @ K^T -> tP (tcbar 0)
                            cute.arch.mbarrier_wait(mb_s + 0, ph)
                            _tcgen05_mma_commit_ptx(
                                tm_p, p_Q, p_K, p_tc0 + Int32(0 * 8), p_z,
                                _IDESC_KK_64x64, _DESC_K, _DESC_K, _OFFS_K128_64, _OFFS_K128_64, True,
                            )

                            # 01: dVp = K @ dSt -> tDV (tcbar 1)
                            cute.arch.mbarrier_wait(mb_s + 1, ph)
                            _tcgen05_mma_commit_ptx(
                                tm_dv, p_K, p_DSt, p_tc0 + Int32(1 * 8), p_z,
                                _IDESC_KMN_64x128, _DESC_K, _DESC_MN_128_R128, _OFFS_K128_64, _OFFS_MN128, True,
                            )

                            # 02: dVp += Pg^T @ dO -> tDV (tcbar 2)
                            cute.arch.mbarrier_wait(mb_s + 2, ph)
                            _tcgen05_mma_commit_ptx(
                                tm_dv, p_T11, p_DO, p_tc0 + Int32(2 * 8), p_z,
                                _IDESC_MN_64x128, _DESC_MN_64, _DESC_MN_128_R64, _OFFS_MN64, _OFFS_MN64, False,
                            )

                            # 03: U = K @ S0 -> tU (tcbar 3)
                            cute.arch.mbarrier_wait(mb_s + 3, ph)
                            _tcgen05_mma_commit_ptx(
                                tm_u, p_K, p_H, p_tc0 + Int32(3 * 8), p_z,
                                _IDESC_KMN_64x128, _DESC_K, _DESC_MN_128_R128, _OFFS_K128_64, _OFFS_MN128, True,
                            )

                            # 04: dV = Ag^T @ dVp -> tDV (tcbar 4)
                            cute.arch.mbarrier_wait(mb_s + 4, ph)
                            _tcgen05_mma_commit_ptx(
                                tm_dv, p_T12, p_T21, p_tc0 + Int32(4 * 8), p_z,
                                _IDESC_MN_64x128, _DESC_MN_64, _DESC_MN_128_R64, _OFFS_MN64, _OFFS_MN64, True,
                            )

                            # 05: Vp = Ag @ W -> tU (tcbar 5); dAg = dVp @ W^T -> tDAg (tcbar 6)
                            cute.arch.mbarrier_wait(mb_s + 5, ph)
                            _tcgen05_mma_commit_ptx(
                                tm_u, p_T12, p_T22, p_tc0 + Int32(5 * 8), p_z,
                                _IDESC_KMN_64x128, _DESC_K, _DESC_MN_128_R64, _OFFS_K64, _OFFS_MN64, True,
                            )
                            _tcgen05_mma_commit_ptx(
                                tm_dag, p_T21, p_T22, p_tc0 + Int32(6 * 8), p_z,
                                _IDESC_KK_64x64, _DESC_K, _DESC_K, _OFFS_K128_64, _OFFS_K128_64, True,
                            )

                            # 06: dPg = dO @ Vp^T -> tDP (tcbar 7)
                            cute.arch.mbarrier_wait(mb_s + 6, ph)
                            _tcgen05_mma_commit_ptx(
                                tm_dp, p_DO, p_T21, p_tc0 + Int32(7 * 8), p_z,
                                _IDESC_KK_64x64, _DESC_K, _DESC_K, _OFFS_K128_64, _OFFS_K128_64, True,
                            )

                            # 07: dK = Vp @ dSt^T -> tDK (tcbar 8)
                            cute.arch.mbarrier_wait(mb_s + 7, ph)
                            _tcgen05_mma_commit_ptx(
                                tm_dk, p_T21, p_DSt, p_tc0 + Int32(8 * 8), p_z,
                                _IDESC_KK_64x128, _DESC_K, _DESC_K, _OFFS_K128_64, _OFFS_K128_128, True,
                            )

                            # 08: dQ = dO @ S0^T -> tDQ (tcbar 9)
                            cute.arch.mbarrier_wait(mb_s + 8, ph)
                            _tcgen05_mma_commit_ptx(
                                tm_dq, p_DO, p_H, p_tc0 + Int32(9 * 8), p_z,
                                _IDESC_KK_64x128, _DESC_K, _DESC_K, _OFFS_K128_64, _OFFS_K128_128, True,
                            )

                            # 09: dK += dVg @ S0^T -> tDK (tcbar 10)
                            cute.arch.mbarrier_wait(mb_s + 9, ph)
                            _tcgen05_mma_commit_ptx(
                                tm_dk, p_T23, p_H, p_tc0 + Int32(10 * 8), p_z,
                                _IDESC_KK_64x128, _DESC_K, _DESC_K, _OFFS_K128_64, _OFFS_K128_128, False,
                            )

                            # 10: dQ += dP @ K -> tDQ (tcbar 11)
                            cute.arch.mbarrier_wait(mb_s + 10, ph)
                            _tcgen05_mma_commit_ptx(
                                tm_dq, p_T11, p_T22, p_tc0 + Int32(11 * 8), p_z,
                                _IDESC_KMN_64x128, _DESC_K, _DESC_MN_128_R64, _OFFS_K64, _OFFS_MN64, False,
                            )

                            # 11: dS0 += K^T @ dVg -> tDH (tcbar 12)
                            cute.arch.mbarrier_wait(mb_s + 11, ph)
                            _tcgen05_mma_commit_ptx(
                                tm_dh, p_T22, p_T23, p_tc0 + Int32(12 * 8), p_z,
                                _IDESC_MN_128x128, _DESC_MN_128_R64, _DESC_MN_128_R64, _OFFS_MN64, _OFFS_MN64, False,
                            )

                            # 12: dK += dP^T @ Q -> tDK (tcbar 13)
                            cute.arch.mbarrier_wait(mb_s + 12, ph)
                            _tcgen05_mma_commit_ptx(
                                tm_dk, p_T11, p_T21, p_tc0 + Int32(13 * 8), p_z,
                                _IDESC_MN_64x128, _DESC_MN_64, _DESC_MN_128_R64, _OFFS_MN64, _OFFS_MN64, False,
                            )

                            # 13: tmp = Ar^T @ dAr (14); At = K @ K^T (16); bar_13a; dA_raw = tmp @ Ar^T (15)
                            cute.arch.mbarrier_wait(mb_s + 13, ph)
                            _tcgen05_mma_commit_ptx(
                                tm_da, p_A, p_T12, p_tc0 + Int32(14 * 8), p_z,
                                _IDESC_MN_64x64, _DESC_MN_64, _DESC_MN_64, _OFFS_MN64, _OFFS_MN64, True,
                            )
                            _tcgen05_mma_commit_ptx(
                                tm_at, p_T22, p_T22, p_tc0 + Int32(16 * 8), p_z,
                                _IDESC_KK_64x64, _DESC_K, _DESC_K, _OFFS_K128_64, _OFFS_K128_64, True,
                            )
                            cute.arch.mbarrier_wait(mb_s + 16, ph)  # bar_13a
                            _tcgen05_mma_commit_ptx(
                                tm_da, p_T12, p_A, p_tc0 + Int32(15 * 8), p_z,
                                _IDESC_KK_64x64, _DESC_K, _DESC_K, _OFFS_K64, _OFFS_K64, True,
                            )

                            # 14: dS0 += Q^T @ dOg -> tDH (tcbar 17)
                            cute.arch.mbarrier_wait(mb_s + 14, ph)
                            _tcgen05_mma_commit_ptx(
                                tm_dh, p_T21, p_T23, p_tc0 + Int32(17 * 8), p_z,
                                _IDESC_MN_128x128, _DESC_MN_128_R64, _DESC_MN_128_R64, _OFFS_MN64, _OFFS_MN64, False,
                            )

                            # 15: dK += dAs @ K -> tDK (tcbar 18)
                            cute.arch.mbarrier_wait(mb_s + 15, ph)
                            _tcgen05_mma_commit_ptx(
                                tm_dk, p_T12, p_T22, p_tc0 + Int32(18 * 8), p_z,
                                _IDESC_KMN_64x128, _DESC_K, _DESC_MN_128_R64, _OFFS_K64, _OFFS_MN64, False,
                            )

                elif warp_idx == Int32(13):
                    # Warp 13: load initial chunk + prefetch next chunk's g, rstd, V, K, Q (bar_00)
                    ci_last = ni - Int32(1)
                    c0_last = bos + ci_last * Int32(64)
                    for r_rep in cutlass.range(0, n_reps, unroll=1):
                        i_hv = i_hv_base + r_rep
                        if cutlass.const_expr(self.grouped_qk):
                            if r_rep > Int32(0):
                                cute.arch.barrier()
                                cute.arch.barrier()

                        # Initial chunk ci_last (TMA if full, SIMT if partial tail)
                        if c0_last + Int32(64) <= eos:
                            for j2 in cutlass.range_constexpr(2):
                                r = lane_idx + Int32(j2 * 32)
                                tok = Int64(c0_last) + Int64(r)
                                sG[r] = mG[tok, Int64(i_hv)]
                                if cutlass.const_expr(self.has_l2norm):
                                    if r_rep == Int32(n_reps - 1):
                                        sQRstd[r] = mQRstd[tok, Int64(i_hg)]
                                        sKRstd[r] = mKRstd[tok, Int64(i_hg)]
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(mb_s + 0, tx_vkq)
                            _tma_g2s_3d_at_row(tma_V, mV_tma, sV, c0_last, i_hv, mb_s + 0)
                            _tma_g2s_3d_at_row(tma_K, mK_tma, sK, c0_last, i_hg, mb_s + 0, False)
                            _tma_g2s_3d_at_row(tma_Q, mQ_tma, sQ, c0_last, i_hg, mb_s + 0, False)
                        else:
                            last_tok = Int64(eos - Int32(1))
                            g_end_v = mG[last_tok, Int64(i_hv)]
                            for j2 in cutlass.range_constexpr(2):
                                r = lane_idx + Int32(j2 * 32)
                                tok = Int64(c0_last) + Int64(r)
                                if tok < Int64(eos):
                                    sG[r] = mG[tok, Int64(i_hv)]
                                    if cutlass.const_expr(self.has_l2norm):
                                        if r_rep == Int32(n_reps - 1):
                                            sQRstd[r] = mQRstd[tok, Int64(i_hg)]
                                            sKRstd[r] = mKRstd[tok, Int64(i_hg)]
                                else:
                                    sG[r] = g_end_v
                                    if cutlass.const_expr(self.has_l2norm):
                                        if r_rep == Int32(n_reps - 1):
                                            sQRstd[r] = Float32(0.0)
                                            sKRstd[r] = Float32(0.0)
                            for r in cutlass.range(0, 64, unroll=1):
                                tok = Int64(c0_last) + Int64(r)
                                if tok < Int64(eos):
                                    for step in cutlass.range_constexpr(4):
                                        col = lane_idx + Int32(step * 32)
                                        sQ[r, col] = mQ_flat[tok, Int64(i_hg), col]
                                        sK[r, col] = mK_flat[tok, Int64(i_hg), col]
                                        sV[r, col] = mV_flat[tok, Int64(i_hv), col]
                                else:
                                    for step in cutlass.range_constexpr(4):
                                        col = lane_idx + Int32(step * 32)
                                        sQ[r, col] = BFloat16(0.0)
                                        sK[r, col] = BFloat16(0.0)
                                        sV[r, col] = BFloat16(0.0)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive(mb_s + 0)

                        # Prefetch remaining full chunks (ci_next = ni - 2 .. 0)
                        for i_s in cutlass.range(0, ni - Int32(1), unroll=1):
                            ph = i_s & Int32(1)
                            ci_next = ni - Int32(2) - i_s
                            c0_next = bos + ci_next * Int32(64)

                            cute.arch.mbarrier_wait(mb_s + 0, ph)

                            # sG, sQRstd, sKRstd free after bar_03
                            cute.arch.mbarrier_wait(mb_s + 3, ph)
                            for j2 in cutlass.range_constexpr(2):
                                r = lane_idx + Int32(j2 * 32)
                                tok = Int64(c0_next) + Int64(r)
                                sG[r] = mG[tok, Int64(i_hv)]
                                if cutlass.const_expr(self.has_l2norm):
                                    if r_rep == Int32(n_reps - 1):
                                        sQRstd[r] = mQRstd[tok, Int64(i_hg)]
                                        sKRstd[r] = mKRstd[tok, Int64(i_hg)]
                            cute.arch.sync_warp()

                            # sV free after bar_05 -> register arrival + tx_vkq for next phase
                            cute.arch.mbarrier_wait(mb_s + 5, ph)
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(mb_s + 0, tx_vkq)
                            _tma_g2s_3d_at_row(tma_V, mV_tma, sV, c0_next, i_hv, mb_s + 0)

                            # sK free after bar_07
                            cute.arch.mbarrier_wait(mb_s + 7, ph)
                            _tma_g2s_3d_at_row(tma_K, mK_tma, sK, c0_next, i_hg, mb_s + 0, False)

                            # sQ free after bar_09
                            cute.arch.mbarrier_wait(mb_s + 9, ph)
                            _tma_g2s_3d_at_row(tma_Q, mQ_tma, sQ, c0_next, i_hg, mb_s + 0, False)

                elif warp_idx == Int32(14):
                    # Warp 14: load initial chunk + prefetch next chunk's b, H, A, dO (bar_02)
                    ci_last = ni - Int32(1)
                    c0_last = bos + ci_last * Int32(64)
                    for r_rep in cutlass.range(0, n_reps, unroll=1):
                        i_hv = i_hv_base + r_rep
                        if cutlass.const_expr(self.grouped_qk):
                            if r_rep > Int32(0):
                                cute.arch.barrier()
                                cute.arch.barrier()

                        # Initial chunk ci_last (sH is always a full 128x128 tile!)
                        if c0_last + Int32(64) <= eos:
                            for j2 in cutlass.range_constexpr(2):
                                r = lane_idx + Int32(j2 * 32)
                                sB[r] = Float32(mB[Int64(c0_last) + Int64(r), Int64(i_hv)])
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(mb_s + 2, tx_hado)
                            _tma_g2s_h_tile(tma_H, mH_tma, sH, ch_base + ci_last, i_hv, mb_s + 2)
                            _tma_g2s_3d_at_row(tma_A, mA_tma, sA, c0_last, i_hv, mb_s + 2)
                            _tma_g2s_3d_at_row(tma_DO, mDO_tma, sDO, c0_last, i_hv, mb_s + 2)
                        else:
                            for j2 in cutlass.range_constexpr(2):
                                r = lane_idx + Int32(j2 * 32)
                                tok = Int64(c0_last) + Int64(r)
                                if tok < Int64(eos):
                                    sB[r] = Float32(mB[tok, Int64(i_hv)])
                                else:
                                    sB[r] = Float32(0.0)
                            for r in cutlass.range(0, 64, unroll=1):
                                tok = Int64(c0_last) + Int64(r)
                                if tok < Int64(eos):
                                    for step in cutlass.range_constexpr(4):
                                        col = lane_idx + Int32(step * 32)
                                        sDO[r, col] = mDO_flat[tok, Int64(i_hv), col]
                                    for step in cutlass.range_constexpr(2):
                                        col = lane_idx + Int32(step * 32)
                                        sA[r, col] = mA_flat[tok, Int64(i_hv), col]
                                else:
                                    for step in cutlass.range_constexpr(4):
                                        col = lane_idx + Int32(step * 32)
                                        sDO[r, col] = BFloat16(0.0)
                                    for step in cutlass.range_constexpr(2):
                                        col = lane_idx + Int32(step * 32)
                                        sA[r, col] = BFloat16(0.0)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(mb_s + 2, tx_h)
                            _tma_g2s_h_tile(tma_H, mH_tma, sH, ch_base + ci_last, i_hv, mb_s + 2)

                        # Prefetch remaining full chunks
                        for i_s in cutlass.range(0, ni - Int32(1), unroll=1):
                            ph = i_s & Int32(1)
                            ci_next = ni - Int32(2) - i_s
                            c0_next = bos + ci_next * Int32(64)

                            cute.arch.mbarrier_wait(mb_s + 2, ph)

                            cute.arch.mbarrier_wait(mb_s + 10, ph)
                            for j2 in cutlass.range_constexpr(2):
                                r = lane_idx + Int32(j2 * 32)
                                sB[r] = Float32(mB[Int64(c0_next) + Int64(r), Int64(i_hv)])
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(mb_s + 2, tx_hado)
                            _tma_g2s_h_tile(tma_H, mH_tma, sH, ch_base + ci_next, i_hv, mb_s + 2)

                            cute.arch.mbarrier_wait(mb_s + 14, ph)
                            _tma_g2s_3d_at_row(tma_A, mA_tma, sA, c0_next, i_hv, mb_s + 2)
                            _tma_g2s_3d_at_row(tma_DO, mDO_tma, sDO, c0_next, i_hv, mb_s + 2)

                else:
                    # Warp 15: store dK (prev), dV, dQ, dg, db (+ prefetch dq_prev & dk_prev!)
                    for r_rep in cutlass.range(0, n_reps, unroll=1):
                        i_hv = i_hv_base + r_rep
                        qk_head = i_hg if cutlass.const_expr(self.grouped_qk) else i_hv
                        if cutlass.const_expr(self.grouped_qk):
                            if r_rep > Int32(0):
                                cute.arch.barrier()
                                cute.arch.barrier()

                        for i_s in cutlass.range(0, ni, unroll=1):
                            ph = i_s & Int32(1)
                            ci = ni - Int32(1) - i_s
                            c0 = bos + ci * Int32(64)

                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive(mb_s + 0)
                            cute.arch.mbarrier_wait(mb_s + 0, ph)

                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive(mb_s + 1)
                            cute.arch.mbarrier_wait(mb_s + 1, ph)
                            if i_s > Int32(0):
                                c0_prev = c0 + Int32(64)
                                if c0_prev + Int32(64) <= eos:
                                    _tma_s2g_3d_at_row(tma_DK, mDK_tma, sOut, c0_prev, qk_head)
                                    with cute.arch.elect_one():
                                        cute.arch.cp_async_bulk_commit_group()
                                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                                else:
                                    for r in cutlass.range(0, 64, unroll=1):
                                        tok = Int64(c0_prev) + Int64(r)
                                        if tok < Int64(eos):
                                            for step in cutlass.range_constexpr(4):
                                                col = lane_idx + Int32(step * 32)
                                                mDK_flat[tok, Int64(qk_head), col] = sOut[r, col]
                                    cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive(mb_s + 5)
                            cute.arch.mbarrier_wait(mb_s + 5, ph)

                            # Store dV from sOut
                            cute.arch.mbarrier_wait(mb_s + 6, ph)
                            if c0 + Int32(64) <= eos:
                                _tma_s2g_3d_at_row(tma_DV, mDV_tma, sOut, c0, i_hv)
                                with cute.arch.elect_one():
                                    cute.arch.cp_async_bulk_commit_group()
                                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                            else:
                                for r in cutlass.range(0, 64, unroll=1):
                                    tok = Int64(c0) + Int64(r)
                                    if tok < Int64(eos):
                                        for step in cutlass.range_constexpr(4):
                                            col = lane_idx + Int32(step * 32)
                                            mDV_flat[tok, Int64(i_hv), col] = sOut[r, col]
                                cute.arch.sync_warp()

                            # Idle window 1 (Stage 07..09): prefetch dq_prev -> sOut if r_rep > 0
                            if cutlass.const_expr(self.grouped_qk):
                                if r_rep > Int32(0):
                                    if c0 + Int32(64) <= eos:
                                        with cute.arch.elect_one():
                                            cute.arch.mbarrier_arrive_and_expect_tx(
                                                mb_prev + 0, tx_1tile
                                            )
                                        _tma_g2s_3d_at_row(
                                            tma_DQ_g2s,
                                            mDQ_tma_g2s,
                                            sOut,
                                            c0,
                                            i_hg,
                                            mb_prev + 0,
                                            False,
                                        )
                                    else:
                                        for r in cutlass.range(0, 64, unroll=1):
                                            tok = Int64(c0) + Int64(r)
                                            if tok < Int64(eos):
                                                for step in cutlass.range_constexpr(4):
                                                    col = lane_idx + Int32(step * 32)
                                                    sOut[r, col] = mDQ_flat[tok, Int64(i_hg), col]
                                            else:
                                                for step in cutlass.range_constexpr(4):
                                                    col = lane_idx + Int32(step * 32)
                                                    sOut[r, col] = BFloat16(0.0)
                                        cute.arch.fence_proxy("async.shared", space="cta")
                                        cute.arch.sync_warp()
                                        with cute.arch.elect_one():
                                            cute.arch.mbarrier_arrive(mb_prev + 0)

                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive(mb_s + 10)
                            cute.arch.mbarrier_wait(mb_s + 10, ph)

                            # Store dQ from sOut
                            cute.arch.mbarrier_wait(mb_s + 11, ph)
                            if c0 + Int32(64) <= eos:
                                _tma_s2g_3d_at_row(tma_DQ, mDQ_tma, sOut, c0, qk_head)
                                with cute.arch.elect_one():
                                    cute.arch.cp_async_bulk_commit_group()
                                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                            else:
                                for r in cutlass.range(0, 64, unroll=1):
                                    tok = Int64(c0) + Int64(r)
                                    if tok < Int64(eos):
                                        for step in cutlass.range_constexpr(4):
                                            col = lane_idx + Int32(step * 32)
                                            mDQ_flat[tok, Int64(qk_head), col] = sOut[r, col]
                                cute.arch.sync_warp()

                            # Idle window 2 (Stage 12..14): prefetch dk_prev -> sOut if r_rep > 0
                            if cutlass.const_expr(self.grouped_qk):
                                if r_rep > Int32(0):
                                    if c0 + Int32(64) <= eos:
                                        with cute.arch.elect_one():
                                            cute.arch.mbarrier_arrive_and_expect_tx(
                                                mb_prev + 1, tx_1tile
                                            )
                                        _tma_g2s_3d_at_row(
                                            tma_DK_g2s,
                                            mDK_tma_g2s,
                                            sOut,
                                            c0,
                                            i_hg,
                                            mb_prev + 1,
                                            False,
                                        )
                                    else:
                                        for r in cutlass.range(0, 64, unroll=1):
                                            tok = Int64(c0) + Int64(r)
                                            if tok < Int64(eos):
                                                for step in cutlass.range_constexpr(4):
                                                    col = lane_idx + Int32(step * 32)
                                                    sOut[r, col] = mDK_flat[tok, Int64(i_hg), col]
                                            else:
                                                for step in cutlass.range_constexpr(4):
                                                    col = lane_idx + Int32(step * 32)
                                                    sOut[r, col] = BFloat16(0.0)
                                        cute.arch.fence_proxy("async.shared", space="cta")
                                        cute.arch.sync_warp()
                                        with cute.arch.elect_one():
                                            cute.arch.mbarrier_arrive(mb_prev + 1)

                            # Store dg & db
                            cute.arch.mbarrier_wait(mb_s + 15, ph)
                            if c0 + Int32(64) <= eos:
                                for j2 in cutlass.range_constexpr(2):
                                    r = lane_idx + Int32(j2 * 32)
                                    tok = Int64(c0) + Int64(r)
                                    mDG[tok, Int64(i_hv)] = sDg[r]
                                    mDB[tok, Int64(i_hv)] = sDb[r]
                            else:
                                for j2 in cutlass.range_constexpr(2):
                                    r = lane_idx + Int32(j2 * 32)
                                    tok = Int64(c0) + Int64(r)
                                    if tok < Int64(eos):
                                        mDG[tok, Int64(i_hv)] = sDg[r]
                                        mDB[tok, Int64(i_hv)] = sDb[r]
                                cute.arch.sync_warp()
                                if lane_idx == Int32(0):
                                    last_t = Int64(eos - Int32(1))
                                    mDG[last_t, Int64(i_hv)] = (
                                        mDG[last_t, Int64(i_hv)] + sDg[Int32(63)]
                                    )
                            cute.arch.sync_warp()

                        with cute.arch.elect_one():
                            cute.arch.cp_async_bulk_wait_group(0)

        cute.arch.barrier()
        tmem.free(tmem_ptr)


@lru_cache(maxsize=32)
def _compile_cute_fused_bwd(
    Hg: int,
    H: int,
    has_dht: bool,
    scale: float,
    grouped_qk: bool = False,
    has_l2norm: bool = False,
):
    compile_opts = _gdn_compile_opts()

    def _build():
        dev = torch.device("cuda", torch.cuda.current_device())
        qk_h = Hg if grouped_qk else H
        q = torch.empty((128, Hg, 128), dtype=torch.bfloat16, device=dev)
        k = torch.empty((128, Hg, 128), dtype=torch.bfloat16, device=dev)
        v = torch.empty((128, H, 128), dtype=torch.bfloat16, device=dev)
        do = torch.empty((128, H, 128), dtype=torch.bfloat16, device=dev)
        a = torch.empty((128, H, 64), dtype=torch.bfloat16, device=dev)
        h = torch.empty((2, H, 128, 128), dtype=torch.bfloat16, device=dev)
        dq = torch.empty((128, qk_h, 128), dtype=torch.bfloat16, device=dev)
        dk = torch.empty((128, qk_h, 128), dtype=torch.bfloat16, device=dev)
        dv = torch.empty((128, H, 128), dtype=torch.bfloat16, device=dev)
        g = torch.empty((128, H), dtype=torch.float32, device=dev)
        b = torch.empty((128, H), dtype=torch.bfloat16, device=dev)
        dht = torch.empty((2, H, 128, 128), dtype=torch.float32, device=dev)
        dg = torch.empty((128, H), dtype=torch.float32, device=dev)
        db = torch.empty((128, H), dtype=torch.float32, device=dev)
        qr = torch.empty((128, Hg), dtype=torch.float32, device=dev)
        kr = torch.empty((128, Hg), dtype=torch.float32, device=dev)
        cu = torch.zeros((3,), dtype=torch.int32, device=dev)
        off = torch.zeros((3,), dtype=torch.int64, device=dev)

        op = CuteFusedGdrBwdSm100(
            Hg=Hg,
            H=H,
            has_dht=has_dht,
            scale=scale,
            grouped_qk=grouped_qk,
            has_l2norm=has_l2norm,
        )
        return cute.compile(
            op,
            Int32(2),
            _mark_3d_tma(q.transpose(1, 2), 16),
            _mark_3d_tma(k.transpose(1, 2), 16),
            _mark_3d_tma(v.transpose(1, 2), 16),
            _mark_3d_tma(do.transpose(1, 2), 16),
            _mark_3d_tma(a.transpose(1, 2), 16),
            _mark_4d_h_tma(h.permute(2, 3, 1, 0), 16),
            _mark_3d_tma(dq.transpose(1, 2), 16),
            _mark_3d_tma(dk.transpose(1, 2), 16),
            _mark_3d_tma(dv.transpose(1, 2), 16),
            _mark_3d_flat(q, 16),
            _mark_3d_flat(k, 16),
            _mark_3d_strided(v, 16),
            _mark_3d_flat(do, 16),
            _mark_3d_flat(a, 16),
            _mark_3d_strided(dq, 16),
            _mark_3d_strided(dk, 16),
            _mark_3d_strided(dv, 16),
            _mark_2d(g, 4),
            _mark_2d(b, 2),
            _mark_4d_h0(dht, 16),
            _mark_2d(dg, 4),
            _mark_2d(db, 4),
            _mark_2d(qr, 4),
            _mark_2d(kr, 4),
            _mark_1d(cu, 4),
            _mark_1d(off, 8),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=compile_opts,
        )

    return load_or_compile_cute_aot(
        key_parts=(
            "gdn_cute_fused_bwd_sm100_v5",
            Hg,
            H,
            has_dht,
            repr(float(scale)),
            grouped_qk,
            has_l2norm,
        ),
        source_files=(
            Path(__file__).resolve(),
            Path(common.__file__).resolve(),
            Path(_cute_ptx_math.__file__).resolve(),
        ),
        compile_options=compile_opts,
        enable_tvm_ffi=True,
        build_fn=_build,
    )


def cute_fused_gdr_bwd_sm100(
    qn: torch.Tensor,
    kn: torch.Tensor,
    v_bf16: torch.Tensor,
    do_bf16: torch.Tensor,
    A_r: torch.Tensor,
    g_cs: torch.Tensor,
    beta_bf16: torch.Tensor,
    h: torch.Tensor,
    cp_cu: torch.Tensor,
    cp_chunk_offsets: torch.Tensor,
    cp_dht: torch.Tensor | None,
    dq_out: torch.Tensor,
    dk_out: torch.Tensor,
    dv_out: torch.Tensor,
    dg_pre: torch.Tensor,
    db_f: torch.Tensor,
    *,
    n_part: int,
    Hg: int,
    H: int,
    has_dht: bool,
    scale: float,
    grouped_qk: bool = False,
    q_rstd: torch.Tensor | None = None,
    k_rstd: torch.Tensor | None = None,
) -> None:
    """Launch SM100 CuTe tcgen05+TMEM+TMA fused reverse GDN backward kernel."""
    torch.cuda.set_device(qn.device)
    qk_h = Hg if grouped_qk else H
    has_l2norm = bool(grouped_qk and q_rstd is not None and k_rstd is not None)
    q3 = qn.reshape(-1, Hg, 128).contiguous()
    k3 = kn.reshape(-1, Hg, 128).contiguous()
    v3 = (
        _as_3d_heads(v_bf16, H, 128)
        if v_bf16.ndim in (3, 4)
        and (v_bf16.ndim == 3 or v_bf16.shape[0] == 1)
        and v_bf16.shape[-2:] == (H, 128)
        and v_bf16.stride(-2) == 128
        and v_bf16.stride(-1) == 1
        else v_bf16.reshape(-1, H, 128).contiguous()
    )
    do3 = do_bf16.reshape(-1, H, 128).contiguous()
    a3 = A_r.reshape(-1, H, 64).contiguous()
    dq3 = _as_3d_heads(dq_out, qk_h, 128)
    dk3 = _as_3d_heads(dk_out, qk_h, 128)
    dv3 = _as_3d_heads(dv_out, H, 128)
    g2 = g_cs.reshape(-1, H).contiguous()
    b2 = beta_bf16.reshape(-1, H).contiguous()
    if not dg_pre.is_contiguous():
        raise ValueError("cute_fused_gdr_bwd_sm100 requires contiguous output buffer dg_pre")
    if not db_f.is_contiguous():
        raise ValueError("cute_fused_gdr_bwd_sm100 requires contiguous output buffer db_f")
    dg2 = dg_pre.reshape(-1, H)
    db2 = db_f.reshape(-1, H)
    dht_arg = (
        cp_dht.reshape(-1, H, 128, 128).to(torch.float32).contiguous()
        if has_dht and cp_dht is not None
        else _get_h0_dummy(qn.device, H)
    )
    qr2 = (
        q_rstd.reshape(-1, Hg).contiguous()
        if has_l2norm and q_rstd is not None
        else _get_rstd_dummy(qn.device, Hg)
    )
    kr2 = (
        k_rstd.reshape(-1, Hg).contiguous()
        if has_l2norm and k_rstd is not None
        else _get_rstd_dummy(qn.device, Hg)
    )
    fn = _compile_cute_fused_bwd(Hg, H, bool(has_dht), float(scale), bool(grouped_qk), has_l2norm)
    fn(
        int(n_part),
        q3.transpose(1, 2),
        k3.transpose(1, 2),
        v3.transpose(1, 2),
        do3.transpose(1, 2),
        a3.transpose(1, 2),
        h.permute(2, 3, 1, 0),
        dq3.transpose(1, 2),
        dk3.transpose(1, 2),
        dv3.transpose(1, 2),
        q3,
        k3,
        v3,
        do3,
        a3,
        dq3,
        dk3,
        dv3,
        g2,
        b2,
        dht_arg,
        dg2,
        db2,
        qr2,
        kr2,
        cp_cu,
        cp_chunk_offsets,
    )
