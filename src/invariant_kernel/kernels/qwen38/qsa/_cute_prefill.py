# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 (B200) CuTe 4-warpgroup tcgen05 QSA sparse attention prefill/training forward kernel."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.typing import Float32, Int32, Int64, Uint32
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch

from ...common.arch import sm_count
from ...common.cute_aot_cache import load_or_compile_cute_aot
from ...common.cute_ptx_math import (
    _atomic_add_i32,
    _atomic_exch_i32,
    _f32_add,
    _f32_fma_uncontracted,
    _f32_mul,
    _ldmatrix_x2_sync as _ldm_x2_sync,
    _ldmatrix_x4_sync as _ldm_x4_sync,
    _ldmatrix_x4_trans_sync as _ldm_x4_trans_sync,
    _mma_m16n8k16_bf16,
    _pack_bf16x2 as _pack_bf16x2_rn,
    _tcgen05_gemm_zero_init,
)
from ._cute_common import (
    QWEN38_QSA_FWD_NUM_SPLITS,
    QWEN38_QSA_FWD_NUM_TILES,
    QWEN38_QSA_FWD_TOPK,
    make_qsa_fake_kv_3d,
    resolve_qsa_num_kv_heads,
)


class QsaForwardSm100D256:
    """Zero-spill 4-warpgroup (512-thr) SM100 tcgen05 + hybrid TMA sparse attention forward.

    Warpgroup specialization (exact 61,440-reg CTA pool = 128*(160+160+96+64)):
    - WG0 (warps 0..3, 160 regs): Softmax (TMEM S load -> max/exp2 -> sP -> alpha/split pipes).
    - WG1 (warps 4..7, 160 regs): Correction & Epilogue (exclusively owns TMEM SplitAcc,
      skips zero-init & idle-warp-3 & empty-split mTotalScratch R/W).
    - WG2 (warps 8..11, 96 regs): Route resolution (1-barrier same-req fast path) +
      hybrid 32 KiB TMA contiguous-64-page K/V loader + cp.async scattered/partial fallback.
    - WG3 (warp 12 MMA + warps 13..15 idle, 64 regs): 1-step-ahead QK prefetch overlapped
      with Softmax(t) + PV(t) + Correction(t) + TMA(t+1).
    """

    arch = 100
    M_MMA = 128
    N_MMA = 64
    PHYS_COLS = 68  # padded +4 to eliminate 64-way SMEM bank conflicts
    HEAD_DIM = 256
    PAGE_SIZE = 64
    TOPK = QWEN38_QSA_FWD_TOPK
    NUM_SPLITS = QWEN38_QSA_FWD_NUM_SPLITS
    NUM_TILES = QWEN38_QSA_FWD_NUM_TILES

    def __init__(
        self,
        *,
        group_size: int,
        r_q: int,
        paged_kv: bool,
        split_mode: bool,
        num_kv_heads: Optional[int] = None,
        write_lse: bool = False,
        dynamic_lpt: bool = True,
        persistent_sm_ctas: Optional[int] = None,
    ):
        assert group_size in (6, 8, 12)
        assert r_q >= 1 and r_q * group_size <= 128
        assert r_q == 1 or (r_q % 2 == 0)
        self.element_dtype = cutlass.BFloat16
        self.acc_dtype = Float32
        self.group_size = int(group_size)
        self.r_q = int(r_q)
        self.rq_slots = 16 if self.r_q <= 16 else 24
        self.active_rows = self.r_q * self.group_size
        self.paged_kv = bool(paged_kv)
        self.split_mode = bool(split_mode)
        if self.split_mode:
            epi_part_rows = 16 if self.r_q == 1 else (96 if self.active_rows <= 96 else self.active_rows)
            assert epi_part_rows * 260 * 4 <= 128 * 1024, (
                f"split_mode sEpiPart ({epi_part_rows * 260 * 4} B) exceeds 128 KiB sK+sV alias "
                f"(group_size={self.group_size}, r_q={self.r_q})"
            )
        self.split_dynamic_lpt = self.split_mode and (self.r_q > 1)
        self.write_lse = bool(write_lse)
        self.dynamic_lpt = bool(dynamic_lpt) and (not self.split_mode)
        self.use_hom_list = self.dynamic_lpt and (self.r_q > 1)

        self.num_kv_heads = resolve_qsa_num_kv_heads(self.group_size, num_kv_heads)
        assert self.num_kv_heads in (1, 2)
        self.num_head_groups = self.num_kv_heads
        self.num_query_heads = self.num_kv_heads * self.group_size
        ctas = int(persistent_sm_ctas) if persistent_sm_ctas is not None else sm_count()
        self.max_grid_x = max(1, ctas // self.num_head_groups)

        self.PV_qtr_n = 64
        self.QK_mma_tiler = (self.M_MMA, self.N_MMA, self.HEAD_DIM)
        self.PV_mma_tiler = (self.M_MMA, self.PV_qtr_n, self.N_MMA)
        self.Split_mma_tiler = (self.M_MMA, self.HEAD_DIM, self.N_MMA)

        # 4 warpgroups (16 warps = 512 threads):
        # WG0 Softmax (warps 0..3), WG1 Correction/Epilogue (warps 4..7),
        # WG2 Load/Route/TMA (warps 8..11), WG3 MMA (warp 12 + warps 13..15 idle).
        self.use_small_9w = False
        self.num_softmax_warps = 4
        self.num_corr_warps = 4
        self.num_load_warps = 4
        self.num_compute_warps = 8  # WG0 Softmax + WG1 Correction
        self.mma_wg_warps = 4
        self.softmax_warp_ids = (0, 1, 2, 3)
        self.corr_warp_begin = 4
        self.corr_warp_ids = (4, 5, 6, 7)
        self.load_warp_begin = 8
        self.load_warp_ids = (8, 9, 10, 11)
        self.mma_warp_id = 12
        self.threads_per_warp = 32
        self.threads_per_cta = 512

        # CTA register pool: 128*(160+160+96+88) = 64,512 <= 65,536 (1,024 headroom; decrease frees 9,216 >= increase 8,192).
        self.num_regs_softmax = 160
        self.num_regs_corr = 160
        self.num_regs_compute = 160
        self.num_regs_load = 96
        self.num_regs_mma_wg = 88

        self.k_stage = 2
        self.v_stage = 2
        self.kv_stage = 2
        self.meta_stage = 4
        # > max tiles per Q-block (6 in split_mode, 34 in persistent) so Load never blocks on ctrl_pipeline.
        self.ctrl_stage = 6 if self.split_mode else 34
        self.s_stage = 1
        self.p_stage = 2
        self.o_stage = 2
        self.alpha_stage = 2
        self.split_stage = 2

        # Disjoint 512-col TMEM map: P0=[0..31], P1=[32..63], S=[64..127], O0=[128..191], O1=[192..255], SplitAcc=[256..511]
        self.num_tmem_alloc_cols = 512
        self.tmem_P0_offset = 0
        self.tmem_P1_offset = 32
        self.tmem_S_offset = 64
        self.tmem_O0_offset = 128
        self.tmem_O1_offset = 192
        self.tmem_SplitAcc_offset = 256

        self.tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=288)  # WG0 + WG1 + MMA
        self.corr_sync_barrier = pipeline.NamedBarrier(barrier_id=3, num_threads=128)   # WG1 epilogue
        self.q_ready_barrier = pipeline.NamedBarrier(barrier_id=5, num_threads=160)     # WG2 + MMA
        self.load_sync_barrier = pipeline.NamedBarrier(barrier_id=6, num_threads=128)   # WG2 route sync
        self.blk_done_barrier = pipeline.NamedBarrier(barrier_id=7, num_threads=416)    # WG0 + WG1 + WG2 + MMA

        self.buffer_align_bytes = 1024
        self.non_tma_align_bytes = 128

    @cute.jit
    def __call__(
        self,
        num_rows: Int32,
        num_kv_rows: Int64,
        page_size: Int32,
        block_stride_tokens: Int32,
        kv_row_stride: Int32,
        has_valid_count: Int32,
        num_requests: Int32,
        max_blocks_per_req: Int32,
        mQ: cute.Tensor,
        mK_tma_src: cute.Tensor,
        mV_tma_src: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mRoutes: cute.Tensor,
        mBlockTable: cute.Tensor,
        mSeqStarts: cute.Tensor,
        mSeqLengths: cute.Tensor,
        mTokenToReq: cute.Tensor,
        mOut: cute.Tensor,
        mLSE: cute.Tensor,
        mPartOut: cute.Tensor,
        mPartLSE: cute.Tensor,
        mTotalScratch: cute.Tensor,
        mWorkCounters: cute.Tensor,
        mActiveList: cute.Tensor,
        softmax_scale: Float32,
        stream,
    ):
        cta_group = tcgen05.CtaGroup.ONE
        QK_mma = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype, OperandMajorMode.K, OperandMajorMode.K,
            self.acc_dtype, cta_group, self.QK_mma_tiler[:2],
        )
        QK_mma_acc = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype, OperandMajorMode.K, OperandMajorMode.K,
            self.acc_dtype, cta_group, self.QK_mma_tiler[:2],
        )
        PV_mma = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype, OperandMajorMode.K, OperandMajorMode.MN,
            self.acc_dtype, cta_group, self.PV_mma_tiler[:2], tcgen05.OperandSource.TMEM,
        )
        PV_mma_acc = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype, OperandMajorMode.K, OperandMajorMode.MN,
            self.acc_dtype, cta_group, self.PV_mma_tiler[:2], tcgen05.OperandSource.TMEM,
        )
        Split_mma = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype, OperandMajorMode.K, OperandMajorMode.MN,
            self.acc_dtype, cta_group, self.Split_mma_tiler[:2],
        )

        Q_smem_layout = sm100_utils.make_smem_layout_a(QK_mma, self.QK_mma_tiler, self.element_dtype, 1)
        K_smem_layout = sm100_utils.make_smem_layout_b(QK_mma, self.QK_mma_tiler, self.element_dtype, self.k_stage)
        V_load_smem_layout = sm100_utils.make_smem_layout_b(QK_mma, self.QK_mma_tiler, self.element_dtype, self.v_stage)
        Vt_mma_smem_layout = sm100_utils.make_smem_layout_b(PV_mma, self.PV_mma_tiler, self.element_dtype, self.v_stage * 4)
        tP_layout_2 = sm100_utils.make_smem_layout_a(PV_mma, self.PV_mma_tiler, self.element_dtype, self.p_stage)

        tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_K, mK_tma = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op, mK_tma_src, cute.select(K_smem_layout, mode=[0, 1, 2]),
            self.QK_mma_tiler, QK_mma, (1, 1, 1, 1),
        )
        tma_V, mV_tma = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op, mV_tma_src, cute.select(V_load_smem_layout, mode=[0, 1, 2]),
            self.QK_mma_tiler, QK_mma, (1, 1, 1, 1),
        )
        tx_kv = cute.size_in_bytes(self.element_dtype, cute.select(K_smem_layout, mode=[0, 1, 2]))

        phys_qr_elems = 1 if self.r_q == 1 else (self.r_q * self.PHYS_COLS)

        @cute.struct
        class SharedStorage:
            # Place large 1024-aligned MMA buffers first to eliminate alignment padding overhead.
            # P lives in TMEM [0..63] (2 stages, TS MMA), saving 16 KiB SMEM.
            # sK (64 KiB) is immediately followed by sV (64 KiB) so split_mode sEpiPart (99.84 KiB) aliases safely.
            sQ: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(Q_smem_layout)], self.buffer_align_bytes]
            sK: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(K_smem_layout)], self.buffer_align_bytes]
            sV: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(V_load_smem_layout)], self.buffer_align_bytes]
            ctrl_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.ctrl_stage * 2], 8]
            k_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.k_stage * 2], 8]
            v_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.v_stage * 2], 8]
            tma_k_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.k_stage], 8]
            tma_v_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.v_stage], 8]
            s_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.s_stage * 2], 8]
            p_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.p_stage * 2], 8]
            o_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.o_stage * 2], 8]
            alpha_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.alpha_stage * 2], 8]
            split_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.split_stage * 2], 8]
            tmem_holding_buf: cute.struct.Align[cute.struct.MemRange[Int32, 1], 16]
            sNextBlk: cute.struct.Align[cute.struct.MemRange[Int32, 2], 16]
            sSameReq: cute.struct.Align[cute.struct.MemRange[Int32, 2], 16]
            sPhysQR: cute.struct.Align[cute.struct.MemRange[Int64, phys_qr_elems], 16]
            sRepPhys: cute.struct.Align[cute.struct.MemRange[Int64, self.N_MMA], 16]
            sRepHalf: cute.struct.Align[cute.struct.MemRange[Int32, 2 * 2 * self.N_MMA], 16]
            sQReq: cute.struct.Align[cute.struct.MemRange[Int32, self.rq_slots], 16]
            sQStart: cute.struct.Align[cute.struct.MemRange[Int64, self.rq_slots], 16]
            sQLen: cute.struct.Align[cute.struct.MemRange[Int32, self.rq_slots], 16]
            sValidLo: cute.struct.Align[cute.struct.MemRange[Uint32, 2 * self.rq_slots], 16]
            sValidHi: cute.struct.Align[cute.struct.MemRange[Uint32, 2 * self.rq_slots], 16]
            sMetaValidLo: cute.struct.Align[cute.struct.MemRange[Uint32, self.meta_stage * self.rq_slots], 16]
            sMetaValidHi: cute.struct.Align[cute.struct.MemRange[Uint32, self.meta_stage * self.rq_slots], 16]
            sMetaSubQ: cute.struct.Align[cute.struct.MemRange[Int32, self.meta_stage], 16]
            sStageModeK: cute.struct.Align[cute.struct.MemRange[Int32, self.k_stage], 16]
            sStageModeV: cute.struct.Align[cute.struct.MemRange[Int32, self.v_stage], 16]
            sCtrlSteps: cute.struct.Align[cute.struct.MemRange[Int32, self.ctrl_stage], 16]
            sWarpFlags: cute.struct.Align[cute.struct.MemRange[Uint32, 4], 16]
            sAlpha: cute.struct.Align[cute.struct.MemRange[Float32, self.alpha_stage * 128], 16]
            sStepSubQ: cute.struct.Align[cute.struct.MemRange[Int32, self.alpha_stage], 16]
            sSplitInv: cute.struct.Align[cute.struct.MemRange[Float32, self.split_stage * 128], 16]
            sSplitLse: cute.struct.Align[cute.struct.MemRange[Float32, self.split_stage * 128], 16]
            sEpiValid: cute.struct.Align[cute.struct.MemRange[Int32, 128], 16]

        assert SharedStorage.size_in_bytes() <= 227 * 1024, (
            f"SharedStorage {SharedStorage.size_in_bytes()} exceeds 227 KiB"
        )
        self.shared_storage = SharedStorage

        q_blocks = cute.ceil_div(num_rows, self.r_q)
        if cutlass.const_expr(self.split_dynamic_lpt):
            grid_x = q_blocks * Int32(self.NUM_SPLITS)
            if grid_x > Int32(self.max_grid_x):
                grid_x = Int32(self.max_grid_x)
            grid_z = 1
        elif cutlass.const_expr(self.split_mode):
            grid_x = q_blocks
            grid_z = self.NUM_SPLITS
        else:
            grid_x = q_blocks
            if grid_x > Int32(self.max_grid_x):
                grid_x = Int32(self.max_grid_x)
            grid_z = 1

        self.kernel(
            num_rows,
            q_blocks,
            grid_x,
            num_kv_rows,
            page_size,
            block_stride_tokens,
            kv_row_stride,
            has_valid_count,
            num_requests,
            max_blocks_per_req,
            tma_K,
            tma_V,
            QK_mma,
            QK_mma_acc,
            PV_mma,
            PV_mma_acc,
            Split_mma,
            mQ,
            mK_tma,
            mV_tma,
            mK,
            mV,
            mRoutes,
            mBlockTable,
            mSeqStarts,
            mSeqLengths,
            mTokenToReq,
            mOut,
            mLSE,
            mPartOut,
            mPartLSE,
            mTotalScratch,
            mWorkCounters,
            mActiveList,
            softmax_scale,
            Q_smem_layout,
            K_smem_layout,
            V_load_smem_layout,
            Vt_mma_smem_layout,
            tP_layout_2,
            tx_kv,
        ).launch(
            grid=(grid_x, self.num_head_groups, grid_z),
            block=(self.threads_per_cta, 1, 1),
            cluster=(1, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.split_mode,
        )

    @cute.kernel
    def kernel(
        self,
        num_rows: Int32,
        total_q_blocks: Int32,
        grid_stride_x: Int32,
        num_kv_rows: Int64,
        page_size: Int32,
        block_stride_tokens: Int32,
        kv_row_stride: Int32,
        has_valid_count: Int32,
        num_requests: Int32,
        max_blocks_per_req: Int32,
        tma_K,
        tma_V,
        QK_mma: cute.TiledMma,
        QK_mma_acc: cute.TiledMma,
        PV_mma: cute.TiledMma,
        PV_mma_acc: cute.TiledMma,
        Split_mma: cute.TiledMma,
        mQ: cute.Tensor,
        mK_tma: cute.Tensor,
        mV_tma: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mRoutes: cute.Tensor,
        mBlockTable: cute.Tensor,
        mSeqStarts: cute.Tensor,
        mSeqLengths: cute.Tensor,
        mTokenToReq: cute.Tensor,
        mOut: cute.Tensor,
        mLSE: cute.Tensor,
        mPartOut: cute.Tensor,
        mPartLSE: cute.Tensor,
        mTotalScratch: cute.Tensor,
        mWorkCounters: cute.Tensor,
        mActiveList: cute.Tensor,
        softmax_scale: Float32,
        Q_smem_layout: cute.ComposedLayout,
        K_smem_layout: cute.ComposedLayout,
        V_load_smem_layout: cute.ComposedLayout,
        Vt_mma_smem_layout: cute.ComposedLayout,
        tP_layout_2: cute.ComposedLayout,
        tx_kv: cutlass.Constexpr[int],
    ):
        q_block_init, head_group, split_block_idx = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        active_total = total_q_blocks
        if cutlass.const_expr(self.split_dynamic_lpt or self.use_hom_list):
            if cutlass.const_expr(self.split_dynamic_lpt):
                cute.arch.griddepcontrol_wait()
            active_total = mWorkCounters[head_group * Int32(4) + Int32(2)]
            if active_total == Int32(0):
                if cutlass.const_expr(self.split_dynamic_lpt):
                    cute.arch.griddepcontrol_launch_dependents()
                cute.arch.nvvm.exit()
            if q_block_init >= active_total:
                if tidx == Int32(0):
                    done_prev = _atomic_add_i32(mWorkCounters.iterator + head_group * Int32(4) + Int32(1), Int32(1))
                    if done_prev == grid_stride_x - Int32(1):
                        _atomic_exch_i32(mWorkCounters.iterator + head_group * Int32(4) + Int32(0), Int32(0))
                        _atomic_exch_i32(mWorkCounters.iterator + head_group * Int32(4) + Int32(1), Int32(0))
                        _atomic_exch_i32(mWorkCounters.iterator + head_group * Int32(4) + Int32(2), Int32(0))
                if cutlass.const_expr(self.split_dynamic_lpt):
                    cute.arch.griddepcontrol_launch_dependents()
                cute.arch.nvvm.exit()
        else:
            if q_block_init >= total_q_blocks:
                cute.arch.nvvm.exit()

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sWarpFlags = storage.sWarpFlags.get_tensor(cute.make_layout((4,)))
        first_head = head_group * Int32(self.group_size)

        tw128 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
        tw256 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 256)
        t1 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)

        ctrl_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.ctrl_mbar.data_ptr(),
            num_stages=self.ctrl_stage,
            producer_group=tw128,
            consumer_group=tw256,
            defer_sync=True,
        )
        k_pipeline = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.k_mbar.data_ptr(),
            num_stages=self.k_stage,
            producer_group=tw128,
            consumer_group=t1,
            defer_sync=True,
        )
        v_pipeline = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.v_mbar.data_ptr(),
            num_stages=self.v_stage,
            producer_group=tw128,
            consumer_group=t1,
            defer_sync=True,
        )
        s_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.s_mbar.data_ptr(),
            num_stages=self.s_stage,
            producer_group=t1,
            consumer_group=tw128,
            defer_sync=True,
        )
        p_pipeline = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.p_mbar.data_ptr(),
            num_stages=self.p_stage,
            producer_group=tw128,
            consumer_group=t1,
            defer_sync=True,
        )
        o_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.o_mbar.data_ptr(),
            num_stages=self.o_stage,
            producer_group=t1,
            consumer_group=tw128,
            defer_sync=True,
        )
        alpha_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.alpha_mbar.data_ptr(),
            num_stages=self.alpha_stage,
            producer_group=tw128,
            consumer_group=tw128,
            defer_sync=True,
        )
        split_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.split_mbar.data_ptr(),
            num_stages=self.split_stage,
            producer_group=tw128,
            consumer_group=tw128,
            defer_sync=True,
        )
        if tidx == Int32(0):
            for st in cutlass.range_constexpr(self.k_stage):
                cute.arch.mbarrier_init(storage.tma_k_mbar.data_ptr() + st, 1)
            for st in cutlass.range_constexpr(self.v_stage):
                cute.arch.mbarrier_init(storage.tma_v_mbar.data_ptr() + st, 1)

        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.data_ptr(),
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=0,
        )
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        sQ = storage.sQ.get_tensor(Q_smem_layout.outer, swizzle=Q_smem_layout.inner)
        sK = storage.sK.get_tensor(K_smem_layout.outer, swizzle=K_smem_layout.inner)
        sV_load = storage.sV.get_tensor(V_load_smem_layout.outer, swizzle=V_load_smem_layout.inner)
        sVt_mma = storage.sV.get_tensor(Vt_mma_smem_layout.outer, swizzle=Vt_mma_smem_layout.inner)

        phys_rows = 1 if self.r_q == 1 else self.r_q
        phys_cols = 1 if self.r_q == 1 else self.PHYS_COLS
        sPhysQR = storage.sPhysQR.get_tensor(cute.make_layout((phys_rows, phys_cols), stride=(phys_cols, 1)))
        sRepPhys = storage.sRepPhys.get_tensor(cute.make_layout((self.N_MMA,)))
        sRepHalf = storage.sRepHalf.get_tensor(cute.make_layout((2, 2, self.N_MMA), stride=(2 * self.N_MMA, self.N_MMA, 1)))
        sQReq = storage.sQReq.get_tensor(cute.make_layout((self.rq_slots,)))
        sQStart = storage.sQStart.get_tensor(cute.make_layout((self.rq_slots,)))
        sQLen = storage.sQLen.get_tensor(cute.make_layout((self.rq_slots,)))
        sValidLo = storage.sValidLo.get_tensor(cute.make_layout((2, self.rq_slots), stride=(self.rq_slots, 1)))
        sValidHi = storage.sValidHi.get_tensor(cute.make_layout((2, self.rq_slots), stride=(self.rq_slots, 1)))
        sMetaValidLo = storage.sMetaValidLo.get_tensor(cute.make_layout((self.meta_stage, self.rq_slots), stride=(self.rq_slots, 1)))
        sMetaValidHi = storage.sMetaValidHi.get_tensor(cute.make_layout((self.meta_stage, self.rq_slots), stride=(self.rq_slots, 1)))
        sMetaSubQ = storage.sMetaSubQ.get_tensor(cute.make_layout((self.meta_stage,)))
        sStageModeK = storage.sStageModeK.get_tensor(cute.make_layout((self.k_stage,)))
        sStageModeV = storage.sStageModeV.get_tensor(cute.make_layout((self.v_stage,)))
        sCtrlSteps = storage.sCtrlSteps.get_tensor(cute.make_layout((self.ctrl_stage,)))
        sAlpha = storage.sAlpha.get_tensor(cute.make_layout((self.alpha_stage, 128), stride=(128, 1)))
        sStepSubQ = storage.sStepSubQ.get_tensor(cute.make_layout((self.alpha_stage,)))
        sSplitInv = storage.sSplitInv.get_tensor(cute.make_layout((self.split_stage, 128), stride=(128, 1)))
        sSplitLse = storage.sSplitLse.get_tensor(cute.make_layout((self.split_stage, 128), stride=(128, 1)))
        sEpiValid = storage.sEpiValid.get_tensor(cute.make_layout((128,)))
        epi_out_rows = 96 if self.active_rows <= 96 else self.active_rows
        sEpiOut = cute.make_tensor(storage.sK.data_ptr(), cute.make_layout((epi_out_rows, 264), stride=(264, 1)))
        epi_part_rows = 16 if (self.r_q == 1 or not self.split_mode) else epi_out_rows
        sEpiPart = cute.make_tensor(
            cute.recast_ptr(storage.sK.data_ptr(), dtype=Float32),
            cute.make_layout((epi_part_rows, 260), stride=(260, 1)),
        )
        sNextBlk = storage.sNextBlk.get_tensor(cute.make_layout((2,)))
        sSameReq = storage.sSameReq.get_tensor(cute.make_layout((2,)))

        split_begin = split_block_idx if (self.split_mode and not self.split_dynamic_lpt) else Int32(0)
        split_end = (split_block_idx + Int32(1)) if (self.split_mode and not self.split_dynamic_lpt) else Int32(self.NUM_SPLITS)
        kv_head = head_group // (self.num_head_groups // self.num_kv_heads)
        cta_slot = head_group * grid_stride_x + q_block_init

        if warp_idx < 4:
            cute.arch.setmaxregister_increase(self.num_regs_softmax)
            if warp_idx == 0:
                tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            self._run_softmax_warps(
                tidx,
                q_block_init,
                head_group,
                active_total,
                total_q_blocks,
                grid_stride_x,
                num_rows,
                split_begin,
                split_end,
                QK_mma,
                mActiveList,
                sMetaValidLo,
                sMetaValidHi,
                sMetaSubQ,
                sCtrlSteps,
                sAlpha,
                sStepSubQ,
                sSplitInv,
                sSplitLse,
                sNextBlk,
                tmem_ptr,
                softmax_scale,
                ctrl_pipeline,
                s_pipeline,
                p_pipeline,
                alpha_pipeline,
                split_pipeline,
            )
            self.tmem_alloc_barrier.arrive_and_wait()
            if warp_idx == 0:
                cute.arch.dealloc_tmem(tmem_ptr, self.num_tmem_alloc_cols)
        elif warp_idx < 8:
            cute.arch.setmaxregister_increase(self.num_regs_corr)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            self._run_correction_warps(
                tidx - Int32(128),
                cta_slot,
                q_block_init,
                head_group,
                active_total,
                total_q_blocks,
                grid_stride_x,
                num_rows,
                first_head,
                split_begin,
                split_end,
                PV_mma,
                Split_mma,
                mOut,
                mLSE,
                mPartOut,
                mPartLSE,
                mTotalScratch,
                mActiveList,
                sEpiOut,
                sEpiPart,
                sEpiValid,
                sCtrlSteps,
                sAlpha,
                sStepSubQ,
                sSplitInv,
                sSplitLse,
                sNextBlk,
                tmem_ptr,
                ctrl_pipeline,
                o_pipeline,
                alpha_pipeline,
                split_pipeline,
            )
            self.tmem_alloc_barrier.arrive_and_wait()
        elif warp_idx < 12:
            cute.arch.setmaxregister_decrease(self.num_regs_load)
            self._run_load_warps(
                tidx - Int32(256),
                q_block_init,
                head_group,
                active_total,
                total_q_blocks,
                grid_stride_x,
                num_rows,
                first_head,
                kv_head,
                split_begin,
                split_end,
                num_kv_rows,
                page_size,
                block_stride_tokens,
                kv_row_stride,
                has_valid_count,
                num_requests,
                max_blocks_per_req,
                tma_K,
                tma_V,
                QK_mma,
                mQ,
                mK_tma,
                mV_tma,
                mK,
                mV,
                mRoutes,
                mBlockTable,
                mSeqStarts,
                mSeqLengths,
                mTokenToReq,
                mWorkCounters,
                mActiveList,
                sQ,
                sK,
                sV_load,
                sPhysQR,
                sRepPhys,
                sRepHalf,
                sQReq,
                sQStart,
                sQLen,
                sValidLo,
                sValidHi,
                sMetaValidLo,
                sMetaValidHi,
                sMetaSubQ,
                sStageModeK,
                sStageModeV,
                sCtrlSteps,
                sWarpFlags,
                sNextBlk,
                sSameReq,
                storage.tma_k_mbar.data_ptr(),
                storage.tma_v_mbar.data_ptr(),
                tx_kv,
                ctrl_pipeline,
                k_pipeline,
                v_pipeline,
            )
        elif warp_idx == self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_mma_wg)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            self._run_mma_warp(
                q_block_init,
                active_total,
                grid_stride_x,
                QK_mma,
                QK_mma_acc,
                PV_mma,
                PV_mma_acc,
                sQ,
                sK,
                sVt_mma,
                tP_layout_2,
                sStageModeK,
                sStageModeV,
                sNextBlk,
                tmem_ptr,
                storage.tma_k_mbar.data_ptr(),
                storage.tma_v_mbar.data_ptr(),
                k_pipeline,
                v_pipeline,
                s_pipeline,
                p_pipeline,
                o_pipeline,
            )
            self.tmem_alloc_barrier.arrive_and_wait()
        else:
            cute.arch.setmaxregister_decrease(self.num_regs_mma_wg)

        if cutlass.const_expr(self.split_dynamic_lpt):
            cute.arch.barrier()
            if tidx == Int32(0):
                done_prev = _atomic_add_i32(mWorkCounters.iterator + head_group * Int32(4) + Int32(1), Int32(1))
                if done_prev == grid_stride_x - Int32(1):
                    _atomic_exch_i32(mWorkCounters.iterator + head_group * Int32(4) + Int32(0), Int32(0))
                    _atomic_exch_i32(mWorkCounters.iterator + head_group * Int32(4) + Int32(1), Int32(0))
                    _atomic_exch_i32(mWorkCounters.iterator + head_group * Int32(4) + Int32(2), Int32(0))
            cute.arch.griddepcontrol_launch_dependents()
        elif cutlass.const_expr(self.use_hom_list):
            cute.arch.barrier()
            if tidx == Int32(0):
                done_prev = _atomic_add_i32(mWorkCounters.iterator + head_group * Int32(4) + Int32(1), Int32(1))
                if done_prev == grid_stride_x - Int32(1):
                    _atomic_exch_i32(mWorkCounters.iterator + head_group * Int32(4) + Int32(0), Int32(0))
                    _atomic_exch_i32(mWorkCounters.iterator + head_group * Int32(4) + Int32(1), Int32(0))
                    _atomic_exch_i32(mWorkCounters.iterator + head_group * Int32(4) + Int32(2), Int32(0))
        elif cutlass.const_expr(self.dynamic_lpt):
            if active_total > grid_stride_x:
                cute.arch.barrier()
                if tidx == Int32(0):
                    done_prev = _atomic_add_i32(mWorkCounters.iterator + head_group * Int32(4) + Int32(1), Int32(1))
                    if done_prev == grid_stride_x - Int32(1):
                        _atomic_exch_i32(mWorkCounters.iterator + head_group * Int32(4) + Int32(0), Int32(0))
                        _atomic_exch_i32(mWorkCounters.iterator + head_group * Int32(4) + Int32(1), Int32(0))

    @cute.jit
    def _wait_tma_mbar2(self, base_ptr, st: Int32, ph0: Int32, ph1: Int32):
        if st == Int32(0):
            cute.arch.mbarrier_wait(base_ptr, ph0)
            ph0 = ph0 ^ Int32(1)
        else:
            cute.arch.mbarrier_wait(base_ptr + 1, ph1)
            ph1 = ph1 ^ Int32(1)
        return ph0, ph1

    @cute.jit
    def _resolve_phys_from_lt(
        self,
        req: Int32,
        seq_start: Int64,
        seq_len: Int32,
        log_tok: Int32,
        num_kv_rows: Int64,
        max_blocks_per_req: Int32,
        page_size: Int32,
        block_stride_tokens: Int32,
        mBlockTable: cute.Tensor,
    ) -> Int64:
        res = Int64(-1)
        if req >= Int32(0) and log_tok >= Int32(0):
            if cutlass.const_expr(self.paged_kv):
                page_idx = log_tok // page_size
                page_off = log_tok - page_idx * page_size
                if page_idx < max_blocks_per_req:
                    phys_block = mBlockTable[req, page_idx]
                    if phys_block >= Int32(0):
                        cand = Int64(phys_block) * Int64(block_stride_tokens) + Int64(page_off)
                        if cand >= Int64(0) and cand < num_kv_rows:
                            res = cand
            else:
                if log_tok < seq_len:
                    cand = seq_start + Int64(log_tok)
                    if cand >= Int64(0) and cand < num_kv_rows:
                        res = cand
        return res

    @cute.jit
    def _resolve_cached_phys_kv(
        self,
        req: Int32,
        seq_start: Int64,
        seq_len: Int32,
        q_row: Int32,
        col: Int32,
        num_kv_rows: Int64,
        max_blocks_per_req: Int32,
        page_size: Int32,
        block_stride_tokens: Int32,
        mRoutes: cute.Tensor,
        mBlockTable: cute.Tensor,
    ) -> Int64:
        res = Int64(-1)
        if req >= Int32(0) and col < Int32(self.TOPK):
            log_tok = mRoutes[Int64(q_row), col]
            res = self._resolve_phys_from_lt(
                req, seq_start, seq_len, log_tok, num_kv_rows, max_blocks_per_req,
                page_size, block_stride_tokens, mBlockTable,
            )
        return res

    @cute.jit
    def _copy_single_kv_row_g2s(
        self,
        phys_idx: Int64,
        row_slot: Int32,
        lane_in_subwarp: Int32,
        kv_head: Int32,
        kv_row_stride: Int32,
        mSrc: cute.Tensor,
        sDst_stage: cute.Tensor,
        async_atom: cute.CopyAtom,
        async_thr_copy: cute.TiledCopy,
    ):
        tile_s = sDst_stage[row_slot, (None, None)]
        if phys_idx >= Int64(0):
            g_row = mSrc[phys_idx * Int64(kv_row_stride), kv_head, None]
            tile_g = cute.composition(g_row, cute.make_layout(tile_s.shape))
            for g in cutlass.range_constexpr(self.HEAD_DIM // 64):
                cute.copy(async_atom, async_thr_copy.partition_S(tile_g[None, g]), async_thr_copy.partition_D(tile_s[None, g]))
        else:
            for g in cutlass.range_constexpr(self.HEAD_DIM // 64):
                cute.flat_divide(tile_s[None, g], (8,))[None, lane_in_subwarp].fill(0.0)

    @cute.jit
    def _run_load_warps(
        self,
        ltidx: Int32,
        q_block_init: Int32,
        head_group: Int32,
        total_work: Int32,
        total_q_blocks: Int32,
        grid_stride_x: Int32,
        num_rows: Int32,
        first_head: Int32,
        kv_head: Int32,
        split_begin: Int32,
        split_end: Int32,
        num_kv_rows: Int64,
        page_size: Int32,
        block_stride_tokens: Int32,
        kv_row_stride: Int32,
        has_valid_count: Int32,
        num_requests: Int32,
        max_blocks_per_req: Int32,
        tma_K,
        tma_V,
        QK_mma: cute.TiledMma,
        mQ: cute.Tensor,
        mK_tma: cute.Tensor,
        mV_tma: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mRoutes: cute.Tensor,
        mBlockTable: cute.Tensor,
        mSeqStarts: cute.Tensor,
        mSeqLengths: cute.Tensor,
        mTokenToReq: cute.Tensor,
        mWorkCounters: cute.Tensor,
        mActiveList: cute.Tensor,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sV_load: cute.Tensor,
        sPhysQR: cute.Tensor,
        sRepPhys: cute.Tensor,
        sRepHalf: cute.Tensor,
        sQReq: cute.Tensor,
        sQStart: cute.Tensor,
        sQLen: cute.Tensor,
        sValidLo: cute.Tensor,
        sValidHi: cute.Tensor,
        sMetaValidLo: cute.Tensor,
        sMetaValidHi: cute.Tensor,
        sMetaSubQ: cute.Tensor,
        sStageModeK: cute.Tensor,
        sStageModeV: cute.Tensor,
        sCtrlSteps: cute.Tensor,
        sWarpFlags: cute.Tensor,
        sNextBlk: cute.Tensor,
        sSameReq: cute.Tensor,
        tma_k_mbar_ptr,
        tma_v_mbar_ptr,
        tx_kv: cutlass.Constexpr[int],
        ctrl_pipeline,
        k_pipeline,
        v_pipeline,
    ):
        lane_in_subwarp = ltidx & Int32(7)
        subwarp_id = ltidx >> Int32(3)
        lane_in_warp = ltidx & Int32(31)
        warp_in_wg = ltidx >> Int32(5)
        c_col = ltidx & Int32(63)
        q_half = ltidx >> Int32(6)
        num_subwarps: cutlass.Constexpr[int] = 16
        max_log_tok = Int64(max_blocks_per_req) * Int64(page_size)

        async_atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            self.element_dtype,
            num_bits_per_copy=128,
        )
        async_tiled_copy = cute.make_tiled_copy_tv(async_atom, cute.make_layout((8,)), cute.make_layout((8,)))
        async_thr_copy = async_tiled_copy.get_slice(lane_in_subwarp)

        thr_qk = QK_mma.get_slice(0)

        sQ_2d = cute.composition(sQ[(None, None), 0, (None, None), 0], cute.make_layout((self.M_MMA, self.HEAD_DIM)))
        for zp in cutlass.range_constexpr(self.M_MMA // num_subwarps):
            zr = zp * Int32(num_subwarps) + subwarp_id
            if zr >= Int32(self.active_rows):
                tile_sQ_z = sQ_2d[zr, (None, None)]
                for g in cutlass.range_constexpr(self.HEAD_DIM // 64):
                    cute.flat_divide(tile_sQ_z[None, g], (8,))[None, lane_in_subwarp].fill(0.0)
        q_passes: cutlass.Constexpr[int] = (self.active_rows + num_subwarps - 1) // num_subwarps

        ctrl_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ctrl_stage)
        k_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.k_stage)
        v_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.v_stage)
        meta_idx = Int32(0)
        blk_par = Int32(0)

        cur_work = q_block_init

        while cur_work < total_work:
            eff_q_blk = Int32(0)
            s_beg = split_begin
            s_end = split_end
            if cutlass.const_expr(self.split_dynamic_lpt):
                packed = mActiveList[head_group * Int32(4096) + cur_work]
                sp_cur = packed >> Int32(16)
                eff_q_blk = packed & Int32(0xFFFF)
                s_beg = sp_cur
                s_end = sp_cur + Int32(1)
            elif cutlass.const_expr(self.use_hom_list):
                eff_q_blk = (total_work - Int32(1) - cur_work) if (total_work == total_q_blocks) else mActiveList[cur_work]
            else:
                eff_q_blk = (total_work - Int32(1) - cur_work) if cutlass.const_expr(self.r_q > 1) else cur_work
            q_base = eff_q_blk * Int32(self.r_q)
            active_q = num_rows - q_base
            if active_q > Int32(self.r_q):
                active_q = Int32(self.r_q)
            active_m = active_q * Int32(self.group_size)

            if warp_in_wg == Int32(0):
                rq_meta = Int32(-1)
                st_meta = Int64(0)
                ln_meta = Int32(0)
                if lane_in_warp < active_q:
                    r_cand = mTokenToReq[Int64(q_base + lane_in_warp)]
                    if r_cand >= Int32(0) and r_cand < num_requests:
                        rq_meta = r_cand
                        if cutlass.const_expr(not self.paged_kv):
                            st_meta = mSeqStarts[r_cand]
                            ln_meta = mSeqLengths[r_cand]
                if lane_in_warp < Int32(self.rq_slots):
                    sQReq[lane_in_warp] = rq_meta
                    sQStart[lane_in_warp] = st_meta
                    sQLen[lane_in_warp] = ln_meta
                r0_u = cute.arch.shuffle_sync(rq_meta, 0)
                same_ok = (r0_u >= Int32(0)) and ((lane_in_warp >= active_q) or (rq_meta == r0_u))
                all_same = cute.arch.vote_all_sync(same_ok)
                max_vt = Int32(self.NUM_TILES)
                if has_valid_count != Int32(0):
                    vc_q = Int32(0)
                    if lane_in_warp < active_q:
                        vc_raw = mRoutes[Int64(q_base + lane_in_warp), Int32(self.TOPK)]
                        if vc_raw > Int32(self.TOPK):
                            vc_raw = Int32(self.TOPK)
                        if vc_raw > Int32(0):
                            vc_q = vc_raw
                    v1 = cute.arch.shuffle_sync_bfly(vc_q, offset=1, mask=-1, mask_and_clamp=31)
                    if v1 > vc_q:
                        vc_q = v1
                    v2 = cute.arch.shuffle_sync_bfly(vc_q, offset=2, mask=-1, mask_and_clamp=31)
                    if v2 > vc_q:
                        vc_q = v2
                    v4 = cute.arch.shuffle_sync_bfly(vc_q, offset=4, mask=-1, mask_and_clamp=31)
                    if v4 > vc_q:
                        vc_q = v4
                    v8 = cute.arch.shuffle_sync_bfly(vc_q, offset=8, mask=-1, mask_and_clamp=31)
                    if v8 > vc_q:
                        vc_q = v8
                    if cutlass.const_expr(self.r_q > 16):
                        v16 = cute.arch.shuffle_sync_bfly(vc_q, offset=16, mask=-1, mask_and_clamp=31)
                        if v16 > vc_q:
                            vc_q = v16
                    max_vt = (vc_q + Int32(63)) >> Int32(6)
                if lane_in_warp == Int32(0):
                    sSameReq[0] = Int32(1) if all_same else Int32(0)
                    sSameReq[1] = max_vt

            for qp in cutlass.range_constexpr(q_passes):
                m_row = qp * Int32(num_subwarps) + subwarp_id
                tile_sQ = sQ_2d[m_row, (None, None)]
                if m_row < active_m:
                    rq = m_row // Int32(self.group_size)
                    hq = first_head + (m_row - rq * Int32(self.group_size))
                    gQ_row = mQ[Int64(q_base + rq), hq, None]
                    tile_gQ = cute.composition(gQ_row, cute.make_layout(tile_sQ.shape))
                    for g in cutlass.range_constexpr(self.HEAD_DIM // 64):
                        cute.copy(async_atom, async_thr_copy.partition_S(tile_gQ[None, g]), async_thr_copy.partition_D(tile_sQ[None, g]))
                elif m_row < Int32(self.active_rows):
                    for g in cutlass.range_constexpr(self.HEAD_DIM // 64):
                        cute.flat_divide(tile_sQ[None, g], (8,))[None, lane_in_subwarp].fill(0.0)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.fence_view_async_shared()
            self.q_ready_barrier.arrive_and_wait()

            req0 = sQReq[0]
            st0 = sQStart[0]
            ln0 = sQLen[0]
            same_req = sSameReq[0] != Int32(0)
            max_valid_tiles = sSameReq[1]
            tile_par = Int32(0)

            split_id = s_beg
            while split_id < s_end:
                tile_start = (split_id * Int32(self.NUM_TILES)) // Int32(self.NUM_SPLITS)
                tile_end = ((split_id + Int32(1)) * Int32(self.NUM_TILES)) // Int32(self.NUM_SPLITS)
                tile = tile_start
                while tile < tile_end:
                    if tile >= max_valid_tiles:
                        ctrl_pipeline.producer_acquire(ctrl_state)
                        if ltidx == Int32(0):
                            sCtrlSteps[ctrl_state.index] = Int32(0)
                        ctrl_pipeline.producer_commit(ctrl_state)
                        ctrl_state.advance()
                    elif cutlass.const_expr(self.r_q == 1):
                        col0 = tile * Int32(self.N_MMA) + lane_in_warp
                        col1 = col0 + Int32(32)
                        lt0 = mRoutes[Int64(q_base), col0] if (req0 >= Int32(0) and col0 < Int32(self.TOPK)) else Int32(-1)
                        lt1 = mRoutes[Int64(q_base), col1] if (req0 >= Int32(0) and col1 < Int32(self.TOPK)) else Int32(-1)
                        base0 = cute.arch.shuffle_sync(lt0, 0)
                        page_idx0 = (base0 // page_size) if (cutlass.const_expr(self.paged_kv) and base0 >= Int32(0)) else Int32(-1)
                        page_off0 = (base0 - page_idx0 * page_size) if (cutlass.const_expr(self.paged_kv) and base0 >= Int32(0)) else Int32(0)
                        page_fit = ((page_off0 + Int32(64)) <= page_size) if cutlass.const_expr(self.paged_kv) else True
                        ok_c = (
                            (req0 >= Int32(0))
                            and (base0 >= Int32(0))
                            and (num_kv_rows < Int64(0x7FFFFFFF))
                            and page_fit
                            and (lt0 == base0 + lane_in_warp)
                            and (lt1 == base0 + lane_in_warp + Int32(32))
                        )
                        all_c = cute.arch.vote_all_sync(ok_c)
                        tma_pid = Int32(-1)
                        if all_c:
                            if cutlass.const_expr(self.paged_kv):
                                if page_idx0 < max_blocks_per_req:
                                    pb = mBlockTable[req0, page_idx0]
                                    if pb >= Int32(0):
                                        phys0 = Int64(pb) * Int64(block_stride_tokens) + Int64(page_off0)
                                        if phys0 >= Int64(0) and (phys0 + Int64(63)) < num_kv_rows:
                                            tma_pid = Int32(phys0)
                            else:
                                phys0 = st0 + Int64(base0)
                                if (base0 + Int32(63)) < ln0 and phys0 >= Int64(0) and (phys0 + Int64(63)) < num_kv_rows:
                                    tma_pid = Int32(phys0)

                        if tma_pid >= Int32(0):
                            ctrl_pipeline.producer_acquire(ctrl_state)
                            if ltidx == Int32(0):
                                sCtrlSteps[ctrl_state.index] = Int32(1)
                            ctrl_pipeline.producer_commit(ctrl_state)
                            ctrl_state.advance()

                            k_pipeline.producer_acquire(k_state)
                            k_idx = k_state.index
                            if warp_in_wg == Int32(0):
                                bk = tma_k_mbar_ptr + k_idx
                                if lane_in_warp == Int32(0):
                                    sMetaValidLo[meta_idx, 0] = Uint32(0xFFFFFFFF)
                                    sMetaValidHi[meta_idx, 0] = Uint32(0xFFFFFFFF)
                                    sMetaSubQ[meta_idx] = Int32(-1)
                                    sStageModeK[k_idx] = Int32(1)
                                    cute.arch.mbarrier_arrive_and_expect_tx(bk, tx_kv)
                                cute.arch.sync_warp()
                                mK_off = cute.domain_offset((tma_pid, 0, 0, 0), mK_tma)
                                gK_i = cute.local_tile(mK_off[None, None, kv_head, 0], (64, 256), (0, 0))
                                tKs_i, tKg_i = cpasync.tma_partition(
                                    tma_K, 0, cute.make_layout(1),
                                    cute.group_modes(sK, 0, 3), cute.group_modes(thr_qk.partition_B(gK_i), 0, 3),
                                )
                                cute.copy(tma_K, tKg_i, tKs_i[None, k_idx], tma_bar_ptr=bk)
                            k_pipeline.producer_commit(k_state)
                            k_state.advance()
                            meta_idx = (meta_idx + Int32(1)) & Int32(3)

                            v_pipeline.producer_acquire(v_state)
                            v_idx = v_state.index
                            if warp_in_wg == Int32(0):
                                bv = tma_v_mbar_ptr + v_idx
                                if lane_in_warp == Int32(0):
                                    sStageModeV[v_idx] = Int32(1)
                                    cute.arch.mbarrier_arrive_and_expect_tx(bv, tx_kv)
                                cute.arch.sync_warp()
                                mV_off = cute.domain_offset((tma_pid, 0, 0, 0), mV_tma)
                                gV_i = cute.local_tile(mV_off[None, None, kv_head, 0], (64, 256), (0, 0))
                                tVs_i, tVg_i = cpasync.tma_partition(
                                    tma_V, 0, cute.make_layout(1),
                                    cute.group_modes(sV_load, 0, 3), cute.group_modes(thr_qk.partition_B(gV_i), 0, 3),
                                )
                                cute.copy(tma_V, tVg_i, tVs_i[None, v_idx], tma_bar_ptr=bv)
                            v_pipeline.producer_commit(v_state)
                            v_state.advance()
                        else:
                            p0 = self._resolve_phys_from_lt(req0, st0, ln0, lt0, num_kv_rows, max_blocks_per_req, page_size, block_stride_tokens, mBlockTable)
                            p1 = self._resolve_phys_from_lt(req0, st0, ln0, lt1, num_kv_rows, max_blocks_per_req, page_size, block_stride_tokens, mBlockTable)
                            v_lo0 = Uint32(cute.arch.vote_ballot_sync(p0 >= Int64(0)))
                            v_hi0 = Uint32(cute.arch.vote_ballot_sync(p1 >= Int64(0)))
                            any_tile = (v_lo0 | v_hi0) != Uint32(0)
                            ctrl_pipeline.producer_acquire(ctrl_state)
                            if ltidx == Int32(0):
                                sCtrlSteps[ctrl_state.index] = Int32(1) if any_tile else Int32(0)
                            ctrl_pipeline.producer_commit(ctrl_state)
                            ctrl_state.advance()

                            if any_tile:
                                k_pipeline.producer_acquire(k_state)
                                k_idx = k_state.index
                                if ltidx == Int32(0):
                                    sMetaValidLo[meta_idx, 0] = v_lo0
                                    sMetaValidHi[meta_idx, 0] = v_hi0
                                    sMetaSubQ[meta_idx] = Int32(-1)
                                    sStageModeK[k_idx] = Int32(0)
                                sK_2d = cute.composition(sK[(None, None), 0, (None, None), k_idx], cute.make_layout((self.N_MMA, self.HEAD_DIM)))
                                for rp in cutlass.range_constexpr(4):
                                    rslot = rp * Int32(16) + subwarp_id
                                    r_phys = self._resolve_cached_phys_kv(
                                        req0, st0, ln0, q_base, tile * Int32(self.N_MMA) + rslot,
                                        num_kv_rows, max_blocks_per_req, page_size, block_stride_tokens, mRoutes, mBlockTable,
                                    )
                                    self._copy_single_kv_row_g2s(r_phys, rslot, lane_in_subwarp, kv_head, kv_row_stride, mK, sK_2d, async_atom, async_thr_copy)
                                cute.arch.cp_async_commit_group()
                                cute.arch.cp_async_wait_group(0)
                                cute.arch.fence_view_async_shared()
                                k_pipeline.producer_commit(k_state)
                                k_state.advance()
                                meta_idx = (meta_idx + Int32(1)) & Int32(3)

                                v_pipeline.producer_acquire(v_state)
                                v_idx = v_state.index
                                if ltidx == Int32(0):
                                    sStageModeV[v_idx] = Int32(0)
                                sV_2d = cute.composition(sV_load[(None, None), 0, (None, None), v_idx], cute.make_layout((self.N_MMA, self.HEAD_DIM)))
                                for rp in cutlass.range_constexpr(4):
                                    rslot = rp * Int32(16) + subwarp_id
                                    r_phys = self._resolve_cached_phys_kv(
                                        req0, st0, ln0, q_base, tile * Int32(self.N_MMA) + rslot,
                                        num_kv_rows, max_blocks_per_req, page_size, block_stride_tokens, mRoutes, mBlockTable,
                                    )
                                    self._copy_single_kv_row_g2s(r_phys, rslot, lane_in_subwarp, kv_head, kv_row_stride, mV, sV_2d, async_atom, async_thr_copy)
                                cute.arch.cp_async_commit_group()
                                cute.arch.cp_async_wait_group(0)
                                cute.arch.fence_view_async_shared()
                                v_pipeline.producer_commit(v_state)
                                v_state.advance()
                    else:
                        use_general = not same_req
                        if same_req:
                            # 1-barrier parallel-MLP register route check: issue all half_rq mRoutes LDG.E
                            # back-to-back into rLt before any shift/vote so all loads overlap in L2/DRAM!
                            my_rep = Int32(-1)
                            half_rq: cutlass.Constexpr[int] = self.r_q // 2
                            col_c = tile * Int32(self.N_MMA) + c_col
                            col_ok = col_c < Int32(self.TOPK)
                            rLt = cute.make_rmem_tensor((half_rq,), Int32)
                            for k in cutlass.range_constexpr(half_rq):
                                rq = q_half * Int32(half_rq) + Int32(k)
                                rLt[k] = mRoutes[Int64(q_base + rq), col_c] if (rq < active_q and col_ok) else Int32(-1)
                            for k in cutlass.range_constexpr(half_rq):
                                rq = q_half * Int32(half_rq) + Int32(k)
                                cand_lt = rLt[k]
                                lt = Int32(-1)
                                if cand_lt >= Int32(0):
                                    if cutlass.const_expr(self.paged_kv):
                                        if Int64(cand_lt) < max_log_tok:
                                            lt = cand_lt
                                    else:
                                        if cand_lt < ln0 and (st0 + Int64(cand_lt)) < num_kv_rows:
                                            lt = cand_lt
                                is_v = lt >= Int32(0)
                                if is_v:
                                    if my_rep == Int32(-1):
                                        my_rep = lt
                                    elif my_rep >= Int32(0) and lt != my_rep:
                                        my_rep = Int32(-2)
                                b_mask = Uint32(cute.arch.vote_ballot_sync(is_v))
                                if lane_in_warp == Int32(0):
                                    if (warp_in_wg & Int32(1)) == Int32(0):
                                        sValidLo[tile_par, rq] = b_mask
                                    else:
                                        sValidHi[tile_par, rq] = b_mask
                            sRepHalf[tile_par, q_half, c_col] = my_rep

                            ctrl_pipeline.producer_acquire(ctrl_state)
                            self.load_sync_barrier.arrive_and_wait()

                            # Every warp independently decides (any_tile, has_conflict, tma_pid) from sRepHalf (0 extra barriers!).
                            r0a = sRepHalf[tile_par, 0, lane_in_warp]
                            r1a = sRepHalf[tile_par, 1, lane_in_warp]
                            r0b = sRepHalf[tile_par, 0, lane_in_warp + Int32(32)]
                            r1b = sRepHalf[tile_par, 1, lane_in_warp + Int32(32)]
                            lta = r0a if r0a >= Int32(0) else r1a
                            ltb = r0b if r0b >= Int32(0) else r1b
                            cconf = (
                                (r0a == Int32(-2)) or (r1a == Int32(-2))
                                or (r0b == Int32(-2)) or (r1b == Int32(-2))
                                or ((r0a >= Int32(0)) and (r1a >= Int32(0)) and (r0a != r1a))
                                or ((r0b >= Int32(0)) and (r1b >= Int32(0)) and (r0b != r1b))
                            )
                            has_conflict = cute.arch.vote_any_sync(cconf)
                            any_tile = has_conflict or cute.arch.vote_any_sync((lta >= Int32(0)) or (ltb >= Int32(0)))

                            if not any_tile:
                                if ltidx == Int32(0):
                                    sCtrlSteps[ctrl_state.index] = Int32(0)
                                ctrl_pipeline.producer_commit(ctrl_state)
                                ctrl_state.advance()
                            elif has_conflict:
                                use_general = True
                            else:
                                base0 = cute.arch.shuffle_sync(lta, 0)
                                page_idx0 = (base0 // page_size) if (cutlass.const_expr(self.paged_kv) and base0 >= Int32(0)) else Int32(-1)
                                page_off0 = (base0 - page_idx0 * page_size) if (cutlass.const_expr(self.paged_kv) and base0 >= Int32(0)) else Int32(0)
                                page_fit = ((page_off0 + Int32(64)) <= page_size) if cutlass.const_expr(self.paged_kv) else True
                                ok_c = (
                                    (base0 >= Int32(0))
                                    and (num_kv_rows < Int64(0x7FFFFFFF))
                                    and page_fit
                                    and (lta == base0 + lane_in_warp)
                                    and (ltb == base0 + lane_in_warp + Int32(32))
                                )
                                ok_p = (
                                    (base0 >= Int32(0))
                                    and (num_kv_rows < Int64(0x7FFFFFFF))
                                    and page_fit
                                    and ((lta < Int32(0)) or (lta == base0 + lane_in_warp))
                                    and ((ltb < Int32(0)) or (ltb == base0 + lane_in_warp + Int32(32)))
                                )
                                all_c = cute.arch.vote_all_sync(ok_c)
                                all_p = all_c or cute.arch.vote_all_sync(ok_p)
                                tma_pid = Int32(-1)
                                if all_p:
                                    if cutlass.const_expr(self.paged_kv):
                                        if page_idx0 < max_blocks_per_req:
                                            pb = mBlockTable[req0, page_idx0]
                                            if pb >= Int32(0):
                                                phys0 = Int64(pb) * Int64(block_stride_tokens) + Int64(page_off0)
                                                if phys0 >= Int64(0) and (phys0 + Int64(63)) < num_kv_rows:
                                                    tma_pid = Int32(phys0)
                                    else:
                                        phys0 = st0 + Int64(base0)
                                        if (base0 + Int32(63)) < ln0 and phys0 >= Int64(0) and (phys0 + Int64(63)) < num_kv_rows:
                                            tma_pid = Int32(phys0)

                                if tma_pid >= Int32(0):
                                    if ltidx == Int32(0):
                                        sCtrlSteps[ctrl_state.index] = Int32(1)
                                    ctrl_pipeline.producer_commit(ctrl_state)
                                    ctrl_state.advance()

                                    # Decoupled K then V: K uses TMA for both full and partial contiguous tiles (Softmax masks invalid cols via selp).
                                    k_pipeline.producer_acquire(k_state)
                                    k_idx = k_state.index
                                    if ltidx < Int32(self.r_q):
                                        sMetaValidLo[meta_idx, ltidx] = sValidLo[tile_par, ltidx]
                                        sMetaValidHi[meta_idx, ltidx] = sValidHi[tile_par, ltidx]
                                    if warp_in_wg == Int32(0):
                                        bk = tma_k_mbar_ptr + k_idx
                                        if lane_in_warp == Int32(0):
                                            sMetaSubQ[meta_idx] = Int32(-1)
                                            sStageModeK[k_idx] = Int32(1)
                                            cute.arch.mbarrier_arrive_and_expect_tx(bk, tx_kv)
                                        cute.arch.sync_warp()
                                        mK_off = cute.domain_offset((tma_pid, 0, 0, 0), mK_tma)
                                        gK_i = cute.local_tile(mK_off[None, None, kv_head, 0], (64, 256), (0, 0))
                                        tKs_i, tKg_i = cpasync.tma_partition(
                                            tma_K, 0, cute.make_layout(1),
                                            cute.group_modes(sK, 0, 3), cute.group_modes(thr_qk.partition_B(gK_i), 0, 3),
                                        )
                                        cute.copy(tma_K, tKg_i, tKs_i[None, k_idx], tma_bar_ptr=bk)
                                    k_pipeline.producer_commit(k_state)
                                    k_state.advance()
                                    meta_idx = (meta_idx + Int32(1)) & Int32(3)

                                    v_pipeline.producer_acquire(v_state)
                                    v_idx = v_state.index
                                    if all_c:
                                        if warp_in_wg == Int32(0):
                                            bv = tma_v_mbar_ptr + v_idx
                                            if lane_in_warp == Int32(0):
                                                sStageModeV[v_idx] = Int32(1)
                                                cute.arch.mbarrier_arrive_and_expect_tx(bv, tx_kv)
                                            cute.arch.sync_warp()
                                            mV_off = cute.domain_offset((tma_pid, 0, 0, 0), mV_tma)
                                            gV_i = cute.local_tile(mV_off[None, None, kv_head, 0], (64, 256), (0, 0))
                                            tVs_i, tVg_i = cpasync.tma_partition(
                                                tma_V, 0, cute.make_layout(1),
                                                cute.group_modes(sV_load, 0, 3), cute.group_modes(thr_qk.partition_B(gV_i), 0, 3),
                                            )
                                            cute.copy(tma_V, tVg_i, tVs_i[None, v_idx], tma_bar_ptr=bv)
                                    else:
                                        # Partial contiguous tile (e.g. causal diagonal): zero-div cp.async for V so invalid slots are zeroed (NaN-safe).
                                        if ltidx == Int32(0):
                                            sStageModeV[v_idx] = Int32(0)
                                        sV_2d = cute.composition(sV_load[(None, None), 0, (None, None), v_idx], cute.make_layout((self.N_MMA, self.HEAD_DIM)))
                                        for rp in cutlass.range(4, unroll=1):
                                            rslot = rp * Int32(16) + subwarp_id
                                            rr0 = sRepHalf[tile_par, 0, rslot]
                                            rr1 = sRepHalf[tile_par, 1, rslot]
                                            r_ok = (rr0 >= Int32(0)) or (rr1 >= Int32(0))
                                            r_phys = (Int64(tma_pid) + Int64(rslot)) if r_ok else Int64(-1)
                                            self._copy_single_kv_row_g2s(r_phys, rslot, lane_in_subwarp, kv_head, kv_row_stride, mV, sV_2d, async_atom, async_thr_copy)
                                        cute.arch.cp_async_commit_group()
                                        cute.arch.cp_async_wait_group(0)
                                        cute.arch.fence_view_async_shared()
                                    v_pipeline.producer_commit(v_state)
                                    v_state.advance()
                                else:
                                    bad_bt = False
                                    if cutlass.const_expr(self.paged_kv):
                                        pa = self._resolve_phys_from_lt(req0, st0, ln0, lta, num_kv_rows, max_blocks_per_req, page_size, block_stride_tokens, mBlockTable)
                                        pb_r = self._resolve_phys_from_lt(req0, st0, ln0, ltb, num_kv_rows, max_blocks_per_req, page_size, block_stride_tokens, mBlockTable)
                                        bad_bt = cute.arch.vote_any_sync(
                                            ((lta >= Int32(0)) and (pa < Int64(0)))
                                            or ((ltb >= Int32(0)) and (pb_r < Int64(0)))
                                        )
                                    if bad_bt:
                                        use_general = True
                                    else:
                                        if ltidx == Int32(0):
                                            sCtrlSteps[ctrl_state.index] = Int32(1)
                                        ctrl_pipeline.producer_commit(ctrl_state)
                                        ctrl_state.advance()

                                        k_pipeline.producer_acquire(k_state)
                                        k_idx = k_state.index
                                        if ltidx < Int32(self.r_q):
                                            sMetaValidLo[meta_idx, ltidx] = sValidLo[tile_par, ltidx]
                                            sMetaValidHi[meta_idx, ltidx] = sValidHi[tile_par, ltidx]
                                        if ltidx == Int32(0):
                                            sMetaSubQ[meta_idx] = Int32(-1)
                                            sStageModeK[k_idx] = Int32(0)
                                        sK_2d = cute.composition(sK[(None, None), 0, (None, None), k_idx], cute.make_layout((self.N_MMA, self.HEAD_DIM)))
                                        for rp in cutlass.range(4, unroll=1):
                                            rslot = rp * Int32(16) + subwarp_id
                                            rr0 = sRepHalf[tile_par, 0, rslot]
                                            rr1 = sRepHalf[tile_par, 1, rslot]
                                            rlt = rr0 if rr0 >= Int32(0) else rr1
                                            r_phys = self._resolve_phys_from_lt(
                                                req0, st0, ln0, rlt, num_kv_rows, max_blocks_per_req, page_size, block_stride_tokens, mBlockTable,
                                            )
                                            self._copy_single_kv_row_g2s(r_phys, rslot, lane_in_subwarp, kv_head, kv_row_stride, mK, sK_2d, async_atom, async_thr_copy)
                                        cute.arch.cp_async_commit_group()
                                        cute.arch.cp_async_wait_group(0)
                                        cute.arch.fence_view_async_shared()
                                        k_pipeline.producer_commit(k_state)
                                        k_state.advance()
                                        meta_idx = (meta_idx + Int32(1)) & Int32(3)

                                        v_pipeline.producer_acquire(v_state)
                                        v_idx = v_state.index
                                        if ltidx == Int32(0):
                                            sStageModeV[v_idx] = Int32(0)
                                        sV_2d = cute.composition(sV_load[(None, None), 0, (None, None), v_idx], cute.make_layout((self.N_MMA, self.HEAD_DIM)))
                                        for rp in cutlass.range(4, unroll=1):
                                            rslot = rp * Int32(16) + subwarp_id
                                            rr0 = sRepHalf[tile_par, 0, rslot]
                                            rr1 = sRepHalf[tile_par, 1, rslot]
                                            rlt = rr0 if rr0 >= Int32(0) else rr1
                                            r_phys = self._resolve_phys_from_lt(
                                                req0, st0, ln0, rlt, num_kv_rows, max_blocks_per_req, page_size, block_stride_tokens, mBlockTable,
                                            )
                                            self._copy_single_kv_row_g2s(r_phys, rslot, lane_in_subwarp, kv_head, kv_row_stride, mV, sV_2d, async_atom, async_thr_copy)
                                        cute.arch.cp_async_commit_group()
                                        cute.arch.cp_async_wait_group(0)
                                        cute.arch.fence_view_async_shared()
                                        v_pipeline.producer_commit(v_state)
                                        v_state.advance()

                        if use_general:
                            # General multi-request / conflict / negative-block-table fallback (exact 0-ULP).
                            if not same_req:
                                ctrl_pipeline.producer_acquire(ctrl_state)
                            if ltidx < Int32(64):
                                sRepPhys[ltidx] = Int64(-1)
                            if ltidx < Int32(4):
                                sWarpFlags[ltidx] = Uint32(0)
                            self.load_sync_barrier.arrive_and_wait()

                            half_rq_g: cutlass.Constexpr[int] = self.r_q // 2
                            for k in cutlass.range_constexpr(half_rq_g):
                                rq = q_half * Int32(half_rq_g) + Int32(k)
                                phys = Int64(-1)
                                if rq < active_q:
                                    phys = self._resolve_cached_phys_kv(
                                        sQReq[rq], sQStart[rq], sQLen[rq],
                                        q_base + rq, tile * Int32(self.N_MMA) + c_col,
                                        num_kv_rows, max_blocks_per_req, page_size, block_stride_tokens, mRoutes, mBlockTable,
                                    )
                                sPhysQR[rq, c_col] = phys
                                is_v = phys >= Int64(0)
                                if is_v:
                                    sRepPhys[c_col] = phys
                                b_mask = Uint32(cute.arch.vote_ballot_sync(is_v))
                                if lane_in_warp == Int32(0):
                                    if (warp_in_wg & Int32(1)) == Int32(0):
                                        sValidLo[tile_par, rq] = b_mask
                                    else:
                                        sValidHi[tile_par, rq] = b_mask
                            self.load_sync_barrier.arrive_and_wait()

                            my_any = False
                            my_conf = False
                            rep_c = sRepPhys[c_col]
                            for k in cutlass.range_constexpr(half_rq_g):
                                rq = q_half * Int32(half_rq_g) + Int32(k)
                                if rq < active_q:
                                    p = sPhysQR[rq, c_col]
                                    if p >= Int64(0):
                                        my_any = True
                                        if p != rep_c:
                                            my_conf = True
                            if cute.arch.vote_any_sync(my_any) and lane_in_warp == Int32(0):
                                sWarpFlags[0] = Uint32(1)
                            if cute.arch.vote_any_sync(my_conf) and lane_in_warp == Int32(0):
                                sWarpFlags[2] = Uint32(1)
                            self.load_sync_barrier.arrive_and_wait()

                            g_any = sWarpFlags[0] != Uint32(0)
                            g_conf = sWarpFlags[2] != Uint32(0)
                            if not g_any:
                                if ltidx == Int32(0):
                                    sCtrlSteps[ctrl_state.index] = Int32(0)
                                ctrl_pipeline.producer_commit(ctrl_state)
                                ctrl_state.advance()
                            elif not g_conf:
                                if ltidx == Int32(0):
                                    sCtrlSteps[ctrl_state.index] = Int32(1)
                                ctrl_pipeline.producer_commit(ctrl_state)
                                ctrl_state.advance()

                                k_pipeline.producer_acquire(k_state)
                                k_idx = k_state.index
                                if ltidx < Int32(self.r_q):
                                    sMetaValidLo[meta_idx, ltidx] = sValidLo[tile_par, ltidx]
                                    sMetaValidHi[meta_idx, ltidx] = sValidHi[tile_par, ltidx]
                                if ltidx == Int32(0):
                                    sMetaSubQ[meta_idx] = Int32(-1)
                                    sStageModeK[k_idx] = Int32(0)
                                sK_2d = cute.composition(sK[(None, None), 0, (None, None), k_idx], cute.make_layout((self.N_MMA, self.HEAD_DIM)))
                                for rp in cutlass.range(4, unroll=1):
                                    rslot = rp * Int32(16) + subwarp_id
                                    self._copy_single_kv_row_g2s(sRepPhys[rslot], rslot, lane_in_subwarp, kv_head, kv_row_stride, mK, sK_2d, async_atom, async_thr_copy)
                                cute.arch.cp_async_commit_group()
                                cute.arch.cp_async_wait_group(0)
                                cute.arch.fence_view_async_shared()
                                k_pipeline.producer_commit(k_state)
                                k_state.advance()
                                meta_idx = (meta_idx + Int32(1)) & Int32(3)

                                v_pipeline.producer_acquire(v_state)
                                v_idx = v_state.index
                                if ltidx == Int32(0):
                                    sStageModeV[v_idx] = Int32(0)
                                sV_2d = cute.composition(sV_load[(None, None), 0, (None, None), v_idx], cute.make_layout((self.N_MMA, self.HEAD_DIM)))
                                for rp in cutlass.range(4, unroll=1):
                                    rslot = rp * Int32(16) + subwarp_id
                                    self._copy_single_kv_row_g2s(sRepPhys[rslot], rslot, lane_in_subwarp, kv_head, kv_row_stride, mV, sV_2d, async_atom, async_thr_copy)
                                cute.arch.cp_async_commit_group()
                                cute.arch.cp_async_wait_group(0)
                                cute.arch.fence_view_async_shared()
                                v_pipeline.producer_commit(v_state)
                                v_state.advance()
                            else:
                                if ltidx == Int32(0):
                                    cnt = Int32(0)
                                    for rq in cutlass.range_constexpr(self.r_q):
                                        if rq < active_q:
                                            if (sValidLo[tile_par, rq] | sValidHi[tile_par, rq]) != Uint32(0):
                                                cnt = cnt + Int32(1)
                                    sCtrlSteps[ctrl_state.index] = cnt
                                ctrl_pipeline.producer_commit(ctrl_state)
                                ctrl_state.advance()

                                rq = Int32(0)
                                while rq < active_q:
                                    if (sValidLo[tile_par, rq] | sValidHi[tile_par, rq]) != Uint32(0):
                                        k_pipeline.producer_acquire(k_state)
                                        k_idx = k_state.index
                                        if ltidx < Int32(self.r_q):
                                            sMetaValidLo[meta_idx, ltidx] = sValidLo[tile_par, ltidx]
                                            sMetaValidHi[meta_idx, ltidx] = sValidHi[tile_par, ltidx]
                                        if ltidx == Int32(0):
                                            sMetaSubQ[meta_idx] = rq
                                            sStageModeK[k_idx] = Int32(0)
                                        sK_2d = cute.composition(sK[(None, None), 0, (None, None), k_idx], cute.make_layout((self.N_MMA, self.HEAD_DIM)))
                                        for rp in cutlass.range(4, unroll=1):
                                            rslot = rp * Int32(16) + subwarp_id
                                            self._copy_single_kv_row_g2s(sPhysQR[rq, rslot], rslot, lane_in_subwarp, kv_head, kv_row_stride, mK, sK_2d, async_atom, async_thr_copy)
                                        cute.arch.cp_async_commit_group()
                                        cute.arch.cp_async_wait_group(0)
                                        cute.arch.fence_view_async_shared()
                                        k_pipeline.producer_commit(k_state)
                                        k_state.advance()
                                        meta_idx = (meta_idx + Int32(1)) & Int32(3)

                                        v_pipeline.producer_acquire(v_state)
                                        v_idx = v_state.index
                                        if ltidx == Int32(0):
                                            sStageModeV[v_idx] = Int32(0)
                                        sV_2d = cute.composition(sV_load[(None, None), 0, (None, None), v_idx], cute.make_layout((self.N_MMA, self.HEAD_DIM)))
                                        for rp in cutlass.range(4, unroll=1):
                                            rslot = rp * Int32(16) + subwarp_id
                                            self._copy_single_kv_row_g2s(sPhysQR[rq, rslot], rslot, lane_in_subwarp, kv_head, kv_row_stride, mV, sV_2d, async_atom, async_thr_copy)
                                        cute.arch.cp_async_commit_group()
                                        cute.arch.cp_async_wait_group(0)
                                        cute.arch.fence_view_async_shared()
                                        v_pipeline.producer_commit(v_state)
                                        v_state.advance()
                                    rq += Int32(1)
                            self.load_sync_barrier.arrive_and_wait()

                        tile_par = tile_par ^ Int32(1)

                    tile += Int32(1)
                split_id += Int32(1)

            # End-of-work-item sentinel on k_pipeline only (does not advance meta_idx or v_pipeline).
            k_pipeline.producer_acquire(k_state)
            if ltidx == Int32(0):
                sStageModeK[k_state.index] = Int32(-1)
            k_pipeline.producer_commit(k_state)
            k_state.advance()

            if cutlass.const_expr(self.split_dynamic_lpt or self.dynamic_lpt):
                if total_work <= grid_stride_x:
                    cur_work = total_work
                else:
                    if ltidx == Int32(0):
                        sNextBlk[blk_par] = grid_stride_x + _atomic_add_i32(mWorkCounters.iterator + head_group * Int32(4), Int32(1))
                    self.blk_done_barrier.arrive_and_wait()
                    cur_work = sNextBlk[blk_par]
                    blk_par = blk_par ^ Int32(1)
            elif cutlass.const_expr(self.split_mode):
                cur_work = total_work
            else:
                if cur_work + grid_stride_x < total_work:
                    self.blk_done_barrier.arrive_and_wait()
                cur_work += grid_stride_x

    @cute.jit
    def _issue_qk_single(self, QK_mma, QK_mma_acc, tStS, tSrQ, tSrK, k_idx: Int32):
        cute.gemm(QK_mma, tStS, tSrQ[None, None, 0, 0], tSrK[None, None, 0, k_idx], tStS)
        for kb in cutlass.range(1, cute.size(tSrQ, mode=[2]), unroll=4):
            cute.gemm(QK_mma_acc, tStS, tSrQ[None, None, kb, 0], tSrK[None, None, kb, k_idx], tStS)

    @cute.jit
    def _run_mma_warp(
        self,
        q_block_init: Int32,
        total_work: Int32,
        grid_stride_x: Int32,
        QK_mma: cute.TiledMma,
        QK_mma_acc: cute.TiledMma,
        PV_mma: cute.TiledMma,
        PV_mma_acc: cute.TiledMma,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sVt_mma: cute.Tensor,
        tP_layout_2: cute.ComposedLayout,
        sStageModeK: cute.Tensor,
        sStageModeV: cute.Tensor,
        sNextBlk: cute.Tensor,
        tmem_ptr: cute.Pointer,
        tma_k_mbar_ptr,
        tma_v_mbar_ptr,
        k_pipeline,
        v_pipeline,
        s_pipeline,
        p_pipeline,
        o_pipeline,
    ):
        QK_mma.set(tcgen05.Field.ACCUMULATE, False)
        QK_mma_acc.set(tcgen05.Field.ACCUMULATE, True)
        PV_mma.set(tcgen05.Field.ACCUMULATE, False)
        PV_mma_acc.set(tcgen05.Field.ACCUMULATE, True)
        tStS_base = QK_mma.make_fragment_C(QK_mma.partition_shape_C(self.QK_mma_tiler[:2]))
        tStS = cute.make_tensor(tmem_ptr + self.tmem_S_offset, tStS_base.layout)
        tOtO_base = PV_mma.make_fragment_C(PV_mma.partition_shape_C(self.PV_mma_tiler[:2]))
        tOtO0 = cute.make_tensor(tmem_ptr + self.tmem_O0_offset, tOtO_base.layout)
        tOtO1 = cute.make_tensor(tmem_ptr + self.tmem_O1_offset, tOtO_base.layout)

        tP_all = cute.make_tensor(cute.recast_ptr(tmem_ptr + self.tmem_P0_offset, dtype=self.element_dtype), tP_layout_2.outer)
        tOrP_all = PV_mma.make_fragment_A(tP_all)
        tOrP0 = tOrP_all[None, None, None, 0]
        tOrP1 = tOrP_all[None, None, None, 1]

        tSrQ = QK_mma.make_fragment_A(sQ)
        tSrK = QK_mma.make_fragment_B(sK)
        tOrVt = PV_mma.make_fragment_B(sVt_mma)

        k_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.k_stage)
        v_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.v_stage)
        s_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.s_stage)
        p_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.p_stage)
        o_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.o_stage)
        k_ph0, k_ph1 = Int32(0), Int32(0)
        v_ph0, v_ph1 = Int32(0), Int32(0)
        blk_par = Int32(0)

        cur_work = q_block_init

        while cur_work < total_work:
            self.q_ready_barrier.arrive_and_wait()

            # Decoupled K/V + TS P-in-TMEM (2 stages): K is released immediately after QK so Load
            # prefetches K(t+2) during PV(t), while WG0 writes P(t+1) into TMEM[32..63] concurrently!
            k_pipeline.consumer_wait(k_state)
            k0 = k_state.index
            mode0 = sStageModeK[k0]
            if mode0 < Int32(0):
                k_pipeline.consumer_release(k_state)
                k_state.advance()
            else:
                if mode0 > Int32(0):
                    k_ph0, k_ph1 = self._wait_tma_mbar2(tma_k_mbar_ptr, k0, k_ph0, k_ph1)
                s_pipeline.producer_acquire(s_state)
                self._issue_qk_single(QK_mma, QK_mma_acc, tStS, tSrQ, tSrK, k0)
                s_pipeline.producer_commit(s_state)
                s_state.advance()
                k_pipeline.consumer_release(k_state)
                k_state.advance()

                k_pipeline.consumer_wait(k_state)
                k1 = k_state.index
                mode_next = sStageModeK[k1]
                if mode_next >= Int32(0):
                    if mode_next > Int32(0):
                        k_ph0, k_ph1 = self._wait_tma_mbar2(tma_k_mbar_ptr, k1, k_ph0, k_ph1)
                    s_pipeline.producer_acquire(s_state)
                    self._issue_qk_single(QK_mma, QK_mma_acc, tStS, tSrQ, tSrK, k1)
                    s_pipeline.producer_commit(s_state)
                    s_state.advance()
                    k_pipeline.consumer_release(k_state)
                    k_state.advance()

                running = True
                while running:
                    p_pipeline.consumer_wait(p_state)
                    v_pipeline.consumer_wait(v_state)
                    v_idx = v_state.index
                    if sStageModeV[v_idx] > Int32(0):
                        v_ph0, v_ph1 = self._wait_tma_mbar2(tma_v_mbar_ptr, v_idx, v_ph0, v_ph1)
                    kv_base4 = v_idx * Int32(4)
                    if p_state.index == Int32(0):
                        for qtr in cutlass.range_constexpr(4):
                            o_pipeline.producer_acquire(o_state)
                            tOtO_cur = tOtO0 if (qtr % 2 == 0) else tOtO1
                            _tcgen05_gemm_zero_init(
                                PV_mma, PV_mma_acc, tOtO_cur,
                                tOrP0, tOrVt[None, None, None, kv_base4 + Int32(qtr)],
                            )
                            o_pipeline.producer_commit(o_state)
                            o_state.advance()
                    else:
                        for qtr in cutlass.range_constexpr(4):
                            o_pipeline.producer_acquire(o_state)
                            tOtO_cur = tOtO0 if (qtr % 2 == 0) else tOtO1
                            _tcgen05_gemm_zero_init(
                                PV_mma, PV_mma_acc, tOtO_cur,
                                tOrP1, tOrVt[None, None, None, kv_base4 + Int32(qtr)],
                            )
                            o_pipeline.producer_commit(o_state)
                            o_state.advance()
                    p_pipeline.consumer_release(p_state)
                    p_state.advance()
                    v_pipeline.consumer_release(v_state)
                    v_state.advance()

                    if mode_next < Int32(0):
                        k_pipeline.consumer_release(k_state)
                        k_state.advance()
                        running = False
                    else:
                        k_pipeline.consumer_wait(k_state)
                        kn = k_state.index
                        mode_next = sStageModeK[kn]
                        if mode_next >= Int32(0):
                            if mode_next > Int32(0):
                                k_ph0, k_ph1 = self._wait_tma_mbar2(tma_k_mbar_ptr, kn, k_ph0, k_ph1)
                            s_pipeline.producer_acquire(s_state)
                            self._issue_qk_single(QK_mma, QK_mma_acc, tStS, tSrQ, tSrK, kn)
                            s_pipeline.producer_commit(s_state)
                            s_state.advance()
                            k_pipeline.consumer_release(k_state)
                            k_state.advance()

            if cutlass.const_expr(self.split_dynamic_lpt or self.dynamic_lpt):
                if total_work <= grid_stride_x:
                    cur_work = total_work
                else:
                    self.blk_done_barrier.arrive_and_wait()
                    cur_work = sNextBlk[blk_par]
                    blk_par = blk_par ^ Int32(1)
            elif cutlass.const_expr(self.split_mode):
                cur_work = total_work
            else:
                if cur_work + grid_stride_x < total_work:
                    self.blk_done_barrier.arrive_and_wait()
                cur_work += grid_stride_x

    @cute.jit
    def _run_softmax_warps(
        self,
        dp_idx: Int32,
        q_block_init: Int32,
        head_group: Int32,
        total_work: Int32,
        total_q_blocks: Int32,
        grid_stride_x: Int32,
        num_rows: Int32,
        split_begin: Int32,
        split_end: Int32,
        QK_mma: cute.TiledMma,
        mActiveList: cute.Tensor,
        sMetaValidLo: cute.Tensor,
        sMetaValidHi: cute.Tensor,
        sMetaSubQ: cute.Tensor,
        sCtrlSteps: cute.Tensor,
        sAlpha: cute.Tensor,
        sStepSubQ: cute.Tensor,
        sSplitInv: cute.Tensor,
        sSplitLse: cute.Tensor,
        sNextBlk: cute.Tensor,
        tmem_ptr: cute.Pointer,
        softmax_scale: Float32,
        ctrl_pipeline,
        s_pipeline,
        p_pipeline,
        alpha_pipeline,
        split_pipeline,
    ):
        my_q = dp_idx // Int32(self.group_size)

        tStS_full = QK_mma.make_fragment_C(QK_mma.partition_shape_C(self.QK_mma_tiler[:2]))
        tStS_base = tStS_full[(None, None), 0, 0]
        tStS = cute.make_tensor(tmem_ptr + self.tmem_S_offset, tStS_base.layout)

        atom32_ld = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype)
        tiled_t2r_S = tcgen05.make_tmem_copy(atom32_ld, tStS)
        thr_t2r_S = tiled_t2r_S.get_slice(dp_idx)
        tTR_tS = thr_t2r_S.partition_S(tStS)
        cS = cute.make_identity_tensor((self.M_MMA, self.N_MMA))
        tTR_cS = thr_t2r_S.partition_D(cS)

        # 2-stage BF16 P in TMEM: P0=[0..31] and P1=[32..63], each stored as 2x16 F32-packed columns.
        tStP0 = cute.make_tensor(tmem_ptr + self.tmem_P0_offset, cute.composition(tStS_base.layout, cute.make_layout((128, 32))))
        tStP1 = cute.make_tensor(tmem_ptr + self.tmem_P1_offset, cute.composition(tStS_base.layout, cute.make_layout((128, 32))))
        tP16_l = cute.composition(tStP0.layout, cute.make_layout((128, 16)))
        tP0_0 = cute.make_tensor(tStP0.iterator, tP16_l)
        tP0_1 = cute.make_tensor(tStP0.iterator + 16, tP16_l)
        tP1_0 = cute.make_tensor(tStP1.iterator, tP16_l)
        tP1_1 = cute.make_tensor(tStP1.iterator + 16, tP16_l)
        atom16_st_p = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(16)), Float32)
        thr_store_p = tcgen05.make_tmem_copy(atom16_st_p, tP0_0).get_slice(dp_idx)
        tStP_r2t_0_0 = thr_store_p.partition_D(tP0_0)
        tStP_r2t_0_1 = thr_store_p.partition_D(tP0_1)
        tStP_r2t_1_0 = thr_store_p.partition_D(tP1_0)
        tStP_r2t_1_1 = thr_store_p.partition_D(tP1_1)
        p16_shape = thr_store_p.partition_S(cute.make_identity_tensor((128, 16))).shape

        rS_lo = cute.make_rmem_tensor(tTR_cS[None, None, 0].shape, Float32)
        rS_hi = cute.make_rmem_tensor(tTR_cS[None, None, 0].shape, Float32)
        rP16_f32 = cute.make_rmem_tensor(p16_shape, Float32)
        rP32_bf = cute.make_tensor(cute.recast_ptr(rP16_f32.iterator, dtype=self.element_dtype), (32,))

        ctrl_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ctrl_stage)
        s_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.s_stage)
        p_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.p_stage)
        alpha_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.alpha_stage)
        split_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.split_stage)
        meta_idx = Int32(0)
        blk_par = Int32(0)

        neg_inf = Float32(-float("inf"))
        log2_e = Float32(1.4426950408889634)
        scale_log2 = _f32_mul(softmax_scale, log2_e)
        scale_pair = (scale_log2, scale_log2)

        # Permanently zero both P0 and P1 TMEM buffers for any warp containing inactive rows (e.g., warp 3 rows 96..127).
        warp_ever_active = cute.arch.vote_any_sync(dp_idx < Int32(self.active_rows))
        warp_all_ever_active = cute.arch.vote_all_sync(dp_idx < Int32(self.active_rows))
        if not warp_all_ever_active:
            for c in cutlass.range_constexpr(16):
                rP16_f32[c] = Float32(0.0)
            cute.copy(thr_store_p, rP16_f32, tStP_r2t_0_0)
            cute.copy(thr_store_p, rP16_f32, tStP_r2t_0_1)
            cute.copy(thr_store_p, rP16_f32, tStP_r2t_1_0)
            cute.copy(thr_store_p, rP16_f32, tStP_r2t_1_1)
            cute.arch.fence_view_async_tmem_store()

        cur_work = q_block_init

        while cur_work < total_work:
            eff_q_blk = Int32(0)
            s_beg = split_begin
            s_end = split_end
            if cutlass.const_expr(self.split_dynamic_lpt):
                packed = mActiveList[head_group * Int32(4096) + cur_work]
                sp_cur = packed >> Int32(16)
                eff_q_blk = packed & Int32(0xFFFF)
                s_beg = sp_cur
                s_end = sp_cur + Int32(1)
            elif cutlass.const_expr(self.use_hom_list):
                eff_q_blk = (total_work - Int32(1) - cur_work) if (total_work == total_q_blocks) else mActiveList[cur_work]
            else:
                eff_q_blk = (total_work - Int32(1) - cur_work) if cutlass.const_expr(self.r_q > 1) else cur_work
            q_base = eff_q_blk * Int32(self.r_q)
            active_q = num_rows - q_base
            if active_q > Int32(self.r_q):
                active_q = Int32(self.r_q)
            active_m = active_q * Int32(self.group_size)
            row_active = dp_idx < active_m

            split_id = s_beg
            while split_id < s_end:
                max_val = Float32(-1.0e20)
                norm_val = Float32(0.0)

                tile_start = (split_id * Int32(self.NUM_TILES)) // Int32(self.NUM_SPLITS)
                tile_end = ((split_id + Int32(1)) * Int32(self.NUM_TILES)) // Int32(self.NUM_SPLITS)
                tile = tile_start
                while tile < tile_end:
                    ctrl_pipeline.consumer_wait(ctrl_state)
                    steps = sCtrlSteps[ctrl_state.index]
                    ctrl_pipeline.consumer_release(ctrl_state)
                    ctrl_state.advance()

                    step = Int32(0)
                    while step < steps:
                        s_pipeline.consumer_wait(s_state)
                        sub_q = sMetaSubQ[meta_idx]
                        row_updates = row_active and (sub_q < Int32(0) or my_q == sub_q)
                        warp_updates = cute.arch.vote_any_sync(row_updates)
                        v_lo = sMetaValidLo[meta_idx, my_q] if row_updates else Uint32(0)
                        v_hi = sMetaValidHi[meta_idx, my_q] if row_updates else Uint32(0)

                        if warp_updates:
                            cute.copy(tiled_t2r_S, tTR_tS[None, None, 0], rS_lo)
                            cute.copy(tiled_t2r_S, tTR_tS[None, None, 1], rS_hi)
                            cute.arch.fence_view_async_tmem_load()
                        s_pipeline.consumer_release(s_state)
                        s_state.advance()

                        # Compute max + exp2 with packed f32x2 (exact IEEE-754 rn = 0-ULP!).
                        alpha_cur = Float32(1.0)
                        next_max = max_val
                        warp_all_updates = cute.arch.vote_all_sync(row_updates)
                        warp_all_valid = warp_updates and cute.arch.vote_all_sync(
                            (not row_updates) or ((v_lo & v_hi) == Uint32(0xFFFFFFFF))
                        )
                        if warp_all_valid:
                            # Adjacent even-odd register pairs -> native FMUL2/FADD2 with ZERO register-shuffle MOVs!
                            for c in cutlass.range_constexpr(0, 32, 2):
                                rS_lo[c], rS_lo[c + 1] = cute.arch.mul_packed_f32x2((rS_lo[c], rS_lo[c + 1]), scale_pair)
                                rS_hi[c], rS_hi[c + 1] = cute.arch.mul_packed_f32x2((rS_hi[c], rS_hi[c + 1]), scale_pair)

                            m0 = cute.arch.fmax(cute.arch.fmax(cute.arch.fmax(rS_lo[0], rS_lo[1]), cute.arch.fmax(rS_lo[2], rS_lo[3])), cute.arch.fmax(cute.arch.fmax(rS_lo[4], rS_lo[5]), cute.arch.fmax(rS_lo[6], rS_lo[7])))
                            m1 = cute.arch.fmax(cute.arch.fmax(cute.arch.fmax(rS_lo[8], rS_lo[9]), cute.arch.fmax(rS_lo[10], rS_lo[11])), cute.arch.fmax(cute.arch.fmax(rS_lo[12], rS_lo[13]), cute.arch.fmax(rS_lo[14], rS_lo[15])))
                            m2 = cute.arch.fmax(cute.arch.fmax(cute.arch.fmax(rS_lo[16], rS_lo[17]), cute.arch.fmax(rS_lo[18], rS_lo[19])), cute.arch.fmax(cute.arch.fmax(rS_lo[20], rS_lo[21]), cute.arch.fmax(rS_lo[22], rS_lo[23])))
                            m3 = cute.arch.fmax(cute.arch.fmax(cute.arch.fmax(rS_lo[24], rS_lo[25]), cute.arch.fmax(rS_lo[26], rS_lo[27])), cute.arch.fmax(cute.arch.fmax(rS_lo[28], rS_lo[29]), cute.arch.fmax(rS_lo[30], rS_lo[31])))
                            max_lo = cute.arch.fmax(cute.arch.fmax(m0, m1), cute.arch.fmax(m2, m3))

                            h0 = cute.arch.fmax(cute.arch.fmax(cute.arch.fmax(rS_hi[0], rS_hi[1]), cute.arch.fmax(rS_hi[2], rS_hi[3])), cute.arch.fmax(cute.arch.fmax(rS_hi[4], rS_hi[5]), cute.arch.fmax(rS_hi[6], rS_hi[7])))
                            h1 = cute.arch.fmax(cute.arch.fmax(cute.arch.fmax(rS_hi[8], rS_hi[9]), cute.arch.fmax(rS_hi[10], rS_hi[11])), cute.arch.fmax(cute.arch.fmax(rS_hi[12], rS_hi[13]), cute.arch.fmax(rS_hi[14], rS_hi[15])))
                            h2 = cute.arch.fmax(cute.arch.fmax(cute.arch.fmax(rS_hi[16], rS_hi[17]), cute.arch.fmax(rS_hi[18], rS_hi[19])), cute.arch.fmax(cute.arch.fmax(rS_hi[20], rS_hi[21]), cute.arch.fmax(rS_hi[22], rS_hi[23])))
                            h3 = cute.arch.fmax(cute.arch.fmax(cute.arch.fmax(rS_hi[24], rS_hi[25]), cute.arch.fmax(rS_hi[26], rS_hi[27])), cute.arch.fmax(cute.arch.fmax(rS_hi[28], rS_hi[29]), cute.arch.fmax(rS_hi[30], rS_hi[31])))
                            max_hi = cute.arch.fmax(cute.arch.fmax(h0, h1), cute.arch.fmax(h2, h3))

                            tile_max = cute.arch.fmax(max_lo, max_hi)
                            next_max = cute.arch.fmax(max_val, tile_max)
                            neg_nm = -next_max
                            alpha_cur = cute.math.exp2(_f32_add(max_val, neg_nm), fastmath=True)
                            neg_nm_pair = (neg_nm, neg_nm)

                            for c in cutlass.range_constexpr(0, 32, 2):
                                x0, x1 = cute.arch.add_packed_f32x2((rS_lo[c], rS_lo[c + 1]), neg_nm_pair)
                                rS_lo[c] = cute.math.exp2(x0, fastmath=True)
                                rS_lo[c + 1] = cute.math.exp2(x1, fastmath=True)
                                y0, y1 = cute.arch.add_packed_f32x2((rS_hi[c], rS_hi[c + 1]), neg_nm_pair)
                                rS_hi[c] = cute.math.exp2(y0, fastmath=True)
                                rS_hi[c + 1] = cute.math.exp2(y1, fastmath=True)
                        elif warp_updates:
                            if row_updates:
                                for c in cutlass.range_constexpr(0, 32, 2):
                                    s0, s1 = cute.arch.mul_packed_f32x2((rS_lo[c], rS_lo[c + 1]), scale_pair)
                                    ok0 = ((v_lo >> Uint32(c)) & Uint32(1)) != Uint32(0)
                                    ok1 = ((v_lo >> Uint32(c + 1)) & Uint32(1)) != Uint32(0)
                                    rS_lo[c] = s0 if ok0 else Float32(-1.0e20)
                                    rS_lo[c + 1] = s1 if ok1 else Float32(-1.0e20)
                                    t0, t1 = cute.arch.mul_packed_f32x2((rS_hi[c], rS_hi[c + 1]), scale_pair)
                                    ok2 = ((v_hi >> Uint32(c)) & Uint32(1)) != Uint32(0)
                                    ok3 = ((v_hi >> Uint32(c + 1)) & Uint32(1)) != Uint32(0)
                                    rS_hi[c] = t0 if ok2 else Float32(-1.0e20)
                                    rS_hi[c + 1] = t1 if ok3 else Float32(-1.0e20)

                                m0 = cute.arch.fmax(cute.arch.fmax(cute.arch.fmax(rS_lo[0], rS_lo[1]), cute.arch.fmax(rS_lo[2], rS_lo[3])), cute.arch.fmax(cute.arch.fmax(rS_lo[4], rS_lo[5]), cute.arch.fmax(rS_lo[6], rS_lo[7])))
                                m1 = cute.arch.fmax(cute.arch.fmax(cute.arch.fmax(rS_lo[8], rS_lo[9]), cute.arch.fmax(rS_lo[10], rS_lo[11])), cute.arch.fmax(cute.arch.fmax(rS_lo[12], rS_lo[13]), cute.arch.fmax(rS_lo[14], rS_lo[15])))
                                m2 = cute.arch.fmax(cute.arch.fmax(cute.arch.fmax(rS_lo[16], rS_lo[17]), cute.arch.fmax(rS_lo[18], rS_lo[19])), cute.arch.fmax(cute.arch.fmax(rS_lo[20], rS_lo[21]), cute.arch.fmax(rS_lo[22], rS_lo[23])))
                                m3 = cute.arch.fmax(cute.arch.fmax(cute.arch.fmax(rS_lo[24], rS_lo[25]), cute.arch.fmax(rS_lo[26], rS_lo[27])), cute.arch.fmax(cute.arch.fmax(rS_lo[28], rS_lo[29]), cute.arch.fmax(rS_lo[30], rS_lo[31])))
                                max_lo = cute.arch.fmax(cute.arch.fmax(m0, m1), cute.arch.fmax(m2, m3))

                                h0 = cute.arch.fmax(cute.arch.fmax(cute.arch.fmax(rS_hi[0], rS_hi[1]), cute.arch.fmax(rS_hi[2], rS_hi[3])), cute.arch.fmax(cute.arch.fmax(rS_hi[4], rS_hi[5]), cute.arch.fmax(rS_hi[6], rS_hi[7])))
                                h1 = cute.arch.fmax(cute.arch.fmax(cute.arch.fmax(rS_hi[8], rS_hi[9]), cute.arch.fmax(rS_hi[10], rS_hi[11])), cute.arch.fmax(cute.arch.fmax(rS_hi[12], rS_hi[13]), cute.arch.fmax(rS_hi[14], rS_hi[15])))
                                h2 = cute.arch.fmax(cute.arch.fmax(cute.arch.fmax(rS_hi[16], rS_hi[17]), cute.arch.fmax(rS_hi[18], rS_hi[19])), cute.arch.fmax(cute.arch.fmax(rS_hi[20], rS_hi[21]), cute.arch.fmax(rS_hi[22], rS_hi[23])))
                                h3 = cute.arch.fmax(cute.arch.fmax(cute.arch.fmax(rS_hi[24], rS_hi[25]), cute.arch.fmax(rS_hi[26], rS_hi[27])), cute.arch.fmax(cute.arch.fmax(rS_hi[28], rS_hi[29]), cute.arch.fmax(rS_hi[30], rS_hi[31])))
                                max_hi = cute.arch.fmax(cute.arch.fmax(h0, h1), cute.arch.fmax(h2, h3))

                                tile_max = cute.arch.fmax(max_lo, max_hi)
                                next_max = cute.arch.fmax(max_val, tile_max)
                                neg_nm = -next_max
                                alpha_cur = cute.math.exp2(_f32_add(max_val, neg_nm), fastmath=True)
                                neg_nm_pair = (neg_nm, neg_nm)

                                for c in cutlass.range_constexpr(0, 32, 2):
                                    x0, x1 = cute.arch.add_packed_f32x2((rS_lo[c], rS_lo[c + 1]), neg_nm_pair)
                                    ok0 = ((v_lo >> Uint32(c)) & Uint32(1)) != Uint32(0)
                                    ok1 = ((v_lo >> Uint32(c + 1)) & Uint32(1)) != Uint32(0)
                                    rS_lo[c] = cute.math.exp2(x0, fastmath=True) if ok0 else Float32(0.0)
                                    rS_lo[c + 1] = cute.math.exp2(x1, fastmath=True) if ok1 else Float32(0.0)
                                    y0, y1 = cute.arch.add_packed_f32x2((rS_hi[c], rS_hi[c + 1]), neg_nm_pair)
                                    ok2 = ((v_hi >> Uint32(c)) & Uint32(1)) != Uint32(0)
                                    ok3 = ((v_hi >> Uint32(c + 1)) & Uint32(1)) != Uint32(0)
                                    rS_hi[c] = cute.math.exp2(y0, fastmath=True) if ok2 else Float32(0.0)
                                    rS_hi[c + 1] = cute.math.exp2(y1, fastmath=True) if ok3 else Float32(0.0)

                        alpha_pipeline.producer_acquire(alpha_state)
                        a_idx = alpha_state.index
                        if warp_ever_active:
                            sAlpha[a_idx, dp_idx] = alpha_cur
                        if dp_idx == Int32(0):
                            sStepSubQ[a_idx] = sub_q
                        alpha_pipeline.producer_commit(alpha_state)
                        alpha_state.advance()

                        # Store BF16 P directly into TMEM P0[0..31] or P1[32..63] (single pack path -> compact I-cache).
                        p_pipeline.producer_acquire(p_state)
                        if warp_ever_active:
                            if warp_all_updates:
                                for c in cutlass.range_constexpr(32):
                                    rP32_bf[c] = self.element_dtype(rS_lo[c])
                            elif row_updates:
                                for c in cutlass.range_constexpr(32):
                                    rP32_bf[c] = self.element_dtype(rS_lo[c])
                            else:
                                for c in cutlass.range_constexpr(16):
                                    rP16_f32[c] = Float32(0.0)
                            if p_state.index == Int32(0):
                                cute.copy(thr_store_p, rP16_f32, tStP_r2t_0_0)
                            else:
                                cute.copy(thr_store_p, rP16_f32, tStP_r2t_1_0)

                            if warp_all_updates:
                                for c in cutlass.range_constexpr(32):
                                    rP32_bf[c] = self.element_dtype(rS_hi[c])
                            elif row_updates:
                                for c in cutlass.range_constexpr(32):
                                    rP32_bf[c] = self.element_dtype(rS_hi[c])
                            else:
                                for c in cutlass.range_constexpr(16):
                                    rP16_f32[c] = Float32(0.0)
                            if p_state.index == Int32(0):
                                cute.copy(thr_store_p, rP16_f32, tStP_r2t_0_1)
                            else:
                                cute.copy(thr_store_p, rP16_f32, tStP_r2t_1_1)
                            cute.arch.fence_view_async_tmem_store()
                        p_pipeline.producer_commit(p_state)
                        p_state.advance()

                        # Reduce prob_sum after committing p_pipeline (scalar binary tree: zero MOV shuffles, exact 0-ULP).
                        if warp_updates:
                            if row_updates:
                                for i in cutlass.range_constexpr(16):
                                    rS_lo[i] = _f32_add(rS_lo[2 * i], rS_lo[2 * i + 1])
                                    rS_hi[i] = _f32_add(rS_hi[2 * i], rS_hi[2 * i + 1])
                                for i in cutlass.range_constexpr(8):
                                    rS_lo[i] = _f32_add(rS_lo[2 * i], rS_lo[2 * i + 1])
                                    rS_hi[i] = _f32_add(rS_hi[2 * i], rS_hi[2 * i + 1])
                                for i in cutlass.range_constexpr(4):
                                    rS_lo[i] = _f32_add(rS_lo[2 * i], rS_lo[2 * i + 1])
                                    rS_hi[i] = _f32_add(rS_hi[2 * i], rS_hi[2 * i + 1])
                                sum_lo = _f32_add(_f32_add(rS_lo[0], rS_lo[1]), _f32_add(rS_lo[2], rS_lo[3]))
                                sum_hi = _f32_add(_f32_add(rS_hi[0], rS_hi[1]), _f32_add(rS_hi[2], rS_hi[3]))
                                prob_sum = _f32_add(sum_lo, sum_hi)
                                norm_val = _f32_fma_uncontracted(norm_val, alpha_cur, prob_sum)
                                max_val = next_max

                        meta_idx = (meta_idx + Int32(1)) & Int32(3)
                        step += Int32(1)
                    tile += Int32(1)

                has_vals = norm_val > Float32(0.0)
                safe_norm = cute.arch.fmax(norm_val, Float32(1.0e-20))
                inv_n = Float32(1.0) / safe_norm if has_vals else Float32(0.0)
                part_lse = _f32_add(max_val, cute.math.log2(safe_norm, fastmath=True)) if has_vals else neg_inf

                split_pipeline.producer_acquire(split_state)
                sp_idx = split_state.index
                sSplitInv[sp_idx, dp_idx] = inv_n
                sSplitLse[sp_idx, dp_idx] = part_lse
                split_pipeline.producer_commit(split_state)
                split_state.advance()

                split_id += Int32(1)

            if cutlass.const_expr(self.split_dynamic_lpt or self.dynamic_lpt):
                if total_work <= grid_stride_x:
                    cur_work = total_work
                else:
                    self.blk_done_barrier.arrive_and_wait()
                    cur_work = sNextBlk[blk_par]
                    blk_par = blk_par ^ Int32(1)
            elif cutlass.const_expr(self.split_mode):
                cur_work = total_work
            else:
                if cur_work + grid_stride_x < total_work:
                    self.blk_done_barrier.arrive_and_wait()
                cur_work += grid_stride_x

    @cute.jit
    def _run_correction_warps(
        self,
        dp_idx: Int32,
        cta_slot: Int32,
        q_block_init: Int32,
        head_group: Int32,
        total_work: Int32,
        total_q_blocks: Int32,
        grid_stride_x: Int32,
        num_rows: Int32,
        first_head: Int32,
        split_begin: Int32,
        split_end: Int32,
        PV_mma: cute.TiledMma,
        Split_mma: cute.TiledMma,
        mOut: cute.Tensor,
        mLSE: cute.Tensor,
        mPartOut: cute.Tensor,
        mPartLSE: cute.Tensor,
        mTotalScratch: cute.Tensor,
        mActiveList: cute.Tensor,
        sEpiOut: cute.Tensor,
        sEpiPart: cute.Tensor,
        sEpiValid: cute.Tensor,
        sCtrlSteps: cute.Tensor,
        sAlpha: cute.Tensor,
        sStepSubQ: cute.Tensor,
        sSplitInv: cute.Tensor,
        sSplitLse: cute.Tensor,
        sNextBlk: cute.Tensor,
        tmem_ptr: cute.Pointer,
        ctrl_pipeline,
        o_pipeline,
        alpha_pipeline,
        split_pipeline,
    ):
        my_q = dp_idx // Int32(self.group_size)
        my_h = first_head + (dp_idx - my_q * Int32(self.group_size))
        epi_subw = dp_idx >> Int32(3)
        epi_lane8 = dp_idx & Int32(7)

        tOtO_full = PV_mma.make_fragment_C(PV_mma.partition_shape_C(self.PV_mma_tiler[:2]))
        tOtO0 = cute.make_tensor(tmem_ptr + self.tmem_O0_offset, tOtO_full.layout)[(None, None), 0, 0]
        tOtO1 = cute.make_tensor(tmem_ptr + self.tmem_O1_offset, tOtO_full.layout)[(None, None), 0, 0]
        tSplit_full = Split_mma.make_fragment_C(Split_mma.partition_shape_C(self.Split_mma_tiler[:2]))
        tSplit = cute.make_tensor(tmem_ptr + self.tmem_SplitAcc_offset, tSplit_full.layout)[(None, None), 0, 0]

        atom32_ld = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype)
        atom32_st = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype)

        tiled_t2r_O = tcgen05.make_tmem_copy(atom32_ld, tOtO0)
        thr_t2r_O = tiled_t2r_O.get_slice(dp_idx)
        cO = cute.make_identity_tensor((self.M_MMA, self.PV_qtr_n))
        tTR_cO = thr_t2r_O.partition_D(cO)
        tTR_tO0 = thr_t2r_O.partition_S(tOtO0)
        tTR_tO1 = thr_t2r_O.partition_S(tOtO1)

        tiled_t2r_Sp = tcgen05.make_tmem_copy(atom32_ld, tSplit)
        thr_t2r_Sp = tiled_t2r_Sp.get_slice(dp_idx)
        tTR_tSp = thr_t2r_Sp.partition_S(tSplit)

        tiled_r2t_Sp = tcgen05.make_tmem_copy(atom32_st, tSplit)
        thr_r2t_Sp = tiled_r2t_Sp.get_slice(dp_idx)
        tRT_tSp = thr_r2t_Sp.partition_D(tSplit)

        rO32 = cute.make_rmem_tensor(tTR_cO[None, None, 0].shape, Float32)
        rAcc32 = cute.make_rmem_tensor(tTR_cO[None, None, 0].shape, Float32)
        rPrev4 = cute.make_rmem_tensor((4,), Float32)
        rOut4 = cute.make_rmem_tensor((4,), Float32)
        rVec8_bf16 = cute.make_rmem_tensor((8,), self.element_dtype)

        ctrl_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ctrl_stage)
        o_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.o_stage)
        alpha_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.alpha_stage)
        split_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.split_stage)
        blk_par = Int32(0)

        neg_inf = Float32(-float("inf"))
        ln2 = Float32(0.6931471805599453)

        cur_work = q_block_init

        while cur_work < total_work:
            eff_q_blk = Int32(0)
            s_beg = split_begin
            s_end = split_end
            if cutlass.const_expr(self.split_dynamic_lpt):
                packed = mActiveList[head_group * Int32(4096) + cur_work]
                sp_cur = packed >> Int32(16)
                eff_q_blk = packed & Int32(0xFFFF)
                s_beg = sp_cur
                s_end = sp_cur + Int32(1)
            elif cutlass.const_expr(self.use_hom_list):
                eff_q_blk = (total_work - Int32(1) - cur_work) if (total_work == total_q_blocks) else mActiveList[cur_work]
            else:
                eff_q_blk = (total_work - Int32(1) - cur_work) if cutlass.const_expr(self.r_q > 1) else cur_work
            q_base = eff_q_blk * Int32(self.r_q)
            active_q = num_rows - q_base
            if active_q > Int32(self.r_q):
                active_q = Int32(self.r_q)
            active_m = active_q * Int32(self.group_size)
            row_active = dp_idx < active_m
            g_row = q_base + my_q

            total_max = neg_inf
            total_norm = Float32(0.0)
            total_has_acc = False

            split_id = s_beg
            while split_id < s_end:
                row_has_acc = False
                tile_start = (split_id * Int32(self.NUM_TILES)) // Int32(self.NUM_SPLITS)
                tile_end = ((split_id + Int32(1)) * Int32(self.NUM_TILES)) // Int32(self.NUM_SPLITS)
                tile = tile_start
                while tile < tile_end:
                    ctrl_pipeline.consumer_wait(ctrl_state)
                    steps = sCtrlSteps[ctrl_state.index]
                    ctrl_pipeline.consumer_release(ctrl_state)
                    ctrl_state.advance()

                    step = Int32(0)
                    while step < steps:
                        alpha_pipeline.consumer_wait(alpha_state)
                        a_idx = alpha_state.index
                        alpha_cur = sAlpha[a_idx, dp_idx]
                        sub_q = sStepSubQ[a_idx]
                        alpha_pipeline.consumer_release(alpha_state)
                        alpha_state.advance()

                        row_updates = row_active and (sub_q < Int32(0) or my_q == sub_q)
                        warp_updates = cute.arch.vote_any_sync(row_updates)
                        warp_all_updates = warp_updates and cute.arch.vote_all_sync(
                            (not row_active) or row_updates
                        )
                        warp_all_first = cute.arch.vote_all_sync((not row_active) or (not row_has_acc))
                        warp_all_have_acc = cute.arch.vote_all_sync((not row_active) or row_has_acc)
                        fast_fma = warp_all_updates and warp_all_have_acc
                        fast_first = warp_all_updates and warp_all_first

                        for qtr in cutlass.range_constexpr(4):
                            o_pipeline.consumer_wait(o_state)
                            if fast_fma:
                                tTR_cur = tTR_tO0 if (qtr % 2 == 0) else tTR_tO1
                                alpha_pair = (alpha_cur, alpha_cur)
                                for sub in cutlass.range_constexpr(2):
                                    ch = qtr * 2 + sub
                                    cute.copy(tiled_t2r_O, tTR_cur[None, None, sub], rO32)
                                    cute.copy(tiled_t2r_Sp, tTR_tSp[None, None, ch], rAcc32)
                                    cute.arch.fence_view_async_tmem_load()
                                    for d in cutlass.range_constexpr(0, 32, 2):
                                        rAcc32[d], rAcc32[d + 1] = cute.arch.fma_packed_f32x2(
                                            (rAcc32[d], rAcc32[d + 1]), alpha_pair, (rO32[d], rO32[d + 1]),
                                        )
                                    cute.copy(tiled_r2t_Sp, rAcc32, tRT_tSp[None, None, ch])
                                cute.arch.fence_view_async_tmem_store()
                            elif fast_first:
                                tTR_cur = tTR_tO0 if (qtr % 2 == 0) else tTR_tO1
                                for sub in cutlass.range_constexpr(2):
                                    ch = qtr * 2 + sub
                                    cute.copy(tiled_t2r_O, tTR_cur[None, None, sub], rO32)
                                    cute.arch.fence_view_async_tmem_load()
                                    cute.copy(tiled_r2t_Sp, rO32, tRT_tSp[None, None, ch])
                                cute.arch.fence_view_async_tmem_store()
                            elif warp_updates:
                                tTR_cur = tTR_tO0 if (qtr % 2 == 0) else tTR_tO1
                                for sub in cutlass.range_constexpr(2):
                                    ch = qtr * 2 + sub
                                    cute.copy(tiled_t2r_O, tTR_cur[None, None, sub], rO32)
                                    if warp_all_first:
                                        cute.arch.fence_view_async_tmem_load()
                                        if row_updates:
                                            for d in cutlass.range_constexpr(32):
                                                rAcc32[d] = rO32[d]
                                        else:
                                            for d in cutlass.range_constexpr(32):
                                                rAcc32[d] = Float32(0.0)
                                    else:
                                        cute.copy(tiled_t2r_Sp, tTR_tSp[None, None, ch], rAcc32)
                                        cute.arch.fence_view_async_tmem_load()
                                        if row_updates:
                                            if row_has_acc:
                                                alpha_pair = (alpha_cur, alpha_cur)
                                                for d in cutlass.range_constexpr(0, 32, 2):
                                                    rAcc32[d], rAcc32[d + 1] = cute.arch.fma_packed_f32x2(
                                                        (rAcc32[d], rAcc32[d + 1]), alpha_pair, (rO32[d], rO32[d + 1]),
                                                    )
                                            else:
                                                for d in cutlass.range_constexpr(32):
                                                    rAcc32[d] = rO32[d]
                                    cute.copy(tiled_r2t_Sp, rAcc32, tRT_tSp[None, None, ch])
                                cute.arch.fence_view_async_tmem_store()
                            o_pipeline.consumer_release(o_state)
                            o_state.advance()

                        if row_updates:
                            row_has_acc = True
                        step += Int32(1)
                    tile += Int32(1)

                split_pipeline.consumer_wait(split_state)
                sp_idx = split_state.index
                inv_n = sSplitInv[sp_idx, dp_idx]
                part_lse = sSplitLse[sp_idx, dp_idx]
                split_pipeline.consumer_release(split_state)
                split_state.advance()

                has_part = row_active and (part_lse > neg_inf)
                warp_any_part = cute.arch.vote_any_sync(has_part)

                if cutlass.const_expr(self.split_mode):
                    sEpiValid[dp_idx] = Int32(1) if has_part else Int32(0)
                    if row_active:
                        mPartLSE[split_id, Int64(g_row), my_h] = part_lse
                    if warp_any_part:
                        inv_n_pair = (inv_n, inv_n)
                        s_epi_row_f32 = cute.flat_divide(
                            cute.make_tensor(
                                (sEpiPart.iterator + dp_idx * Int32(260)).align(16),
                                cute.make_layout((256,)),
                            ),
                            (4,),
                        )
                        for ch in cutlass.range_constexpr(8):
                            cute.copy(tiled_t2r_Sp, tTR_tSp[None, None, ch], rAcc32)
                            cute.arch.fence_view_async_tmem_load()
                            if has_part:
                                for g in cutlass.range_constexpr(8):
                                    rOut4[0], rOut4[1] = cute.arch.mul_packed_f32x2(
                                        (rAcc32[g * 4 + 0], rAcc32[g * 4 + 1]), inv_n_pair,
                                    )
                                    rOut4[2], rOut4[3] = cute.arch.mul_packed_f32x2(
                                        (rAcc32[g * 4 + 2], rAcc32[g * 4 + 3]), inv_n_pair,
                                    )
                                    cute.autovec_copy(rOut4, s_epi_row_f32[None, ch * 8 + g])
                    self.corr_sync_barrier.arrive_and_wait()
                    p_row = dp_idx >> Int32(4)
                    p_lane = dp_idx & Int32(15)
                    rw_iters: cutlass.Constexpr[int] = (self.active_rows + 7) // 8
                    for rw in cutlass.range_constexpr(rw_iters):
                        mr = rw * Int32(8) + p_row
                        if mr < active_m and sEpiValid[mr] != Int32(0):
                            rq_p = mr // Int32(self.group_size)
                            hq_p = first_head + (mr - rq_p * Int32(self.group_size))
                            s_row_f32 = cute.flat_divide(
                                cute.make_tensor((sEpiPart.iterator + mr * Int32(260)).align(16), cute.make_layout((256,))),
                                (4,),
                            )
                            g_row_f32 = cute.flat_divide(mPartOut[split_id, Int64(q_base + rq_p), hq_p, None], (4,))
                            for gp in cutlass.range_constexpr(4):
                                cute.autovec_copy(s_row_f32[None, gp * 16 + p_lane], g_row_f32[None, gp * 16 + p_lane])
                    if cutlass.const_expr(not self.split_dynamic_lpt):
                        cute.arch.griddepcontrol_launch_dependents()
                else:
                    next_tot_max = cute.arch.fmax(total_max, part_lse)
                    fin_tot = next_tot_max > neg_inf
                    safe_tot_max = next_tot_max if fin_tot else Float32(0.0)
                    tot_a = cute.math.exp2(_f32_add(total_max, -safe_tot_max), fastmath=True) if (total_max > neg_inf) else Float32(0.0)
                    part_b = cute.math.exp2(_f32_add(part_lse, -safe_tot_max), fastmath=True) if (part_lse > neg_inf) else Float32(0.0)
                    total_norm = _f32_fma_uncontracted(total_norm, tot_a, part_b)
                    total_max = next_tot_max if fin_tot else neg_inf

                    is_last_split = split_id == Int32(self.NUM_SPLITS - 1)
                    has_tot = total_norm > Float32(0.0)
                    inv_tot = (Float32(1.0) / total_norm) if has_tot else Float32(0.0)

                    if is_last_split and row_active:
                        if cutlass.const_expr(self.write_lse):
                            lse_out = _f32_mul(
                                _f32_add(total_max, cute.math.log2(cute.arch.fmax(total_norm, Float32(1.0e-20)), fastmath=True)),
                                ln2,
                            ) if has_tot else neg_inf
                            mLSE[Int64(g_row), my_h] = lse_out

                    if not is_last_split:
                        if warp_any_part:
                            inv_n_pair = (inv_n, inv_n)
                            part_b_pair = (part_b, part_b)
                            tot_a_pair = (tot_a, tot_a)
                            for ch in cutlass.range_constexpr(8):
                                cute.copy(tiled_t2r_Sp, tTR_tSp[None, None, ch], rAcc32)
                                cute.arch.fence_view_async_tmem_load()
                                if has_part:
                                    if not total_has_acc:
                                        for g in cutlass.range_constexpr(8):
                                            g64 = ch * 8 + g
                                            n0, n1 = cute.arch.mul_packed_f32x2((rAcc32[g * 4 + 0], rAcc32[g * 4 + 1]), inv_n_pair)
                                            n2, n3 = cute.arch.mul_packed_f32x2((rAcc32[g * 4 + 2], rAcc32[g * 4 + 3]), inv_n_pair)
                                            p0, p1 = cute.arch.mul_packed_f32x2((n0, n1), part_b_pair)
                                            p2, p3 = cute.arch.mul_packed_f32x2((n2, n3), part_b_pair)
                                            rOut4[0], rOut4[1] = cute.arch.fma_packed_f32x2((Float32(0.0), Float32(0.0)), tot_a_pair, (p0, p1))
                                            rOut4[2], rOut4[3] = cute.arch.fma_packed_f32x2((Float32(0.0), Float32(0.0)), tot_a_pair, (p2, p3))
                                            cute.autovec_copy(rOut4, mTotalScratch[cta_slot, g64, dp_idx, None])
                                    else:
                                        for g in cutlass.range_constexpr(8):
                                            g64 = ch * 8 + g
                                            cute.autovec_copy(mTotalScratch[cta_slot, g64, dp_idx, None], rPrev4)
                                            n0, n1 = cute.arch.mul_packed_f32x2((rAcc32[g * 4 + 0], rAcc32[g * 4 + 1]), inv_n_pair)
                                            n2, n3 = cute.arch.mul_packed_f32x2((rAcc32[g * 4 + 2], rAcc32[g * 4 + 3]), inv_n_pair)
                                            p0, p1 = cute.arch.mul_packed_f32x2((n0, n1), part_b_pair)
                                            p2, p3 = cute.arch.mul_packed_f32x2((n2, n3), part_b_pair)
                                            rOut4[0], rOut4[1] = cute.arch.fma_packed_f32x2((rPrev4[0], rPrev4[1]), tot_a_pair, (p0, p1))
                                            rOut4[2], rOut4[3] = cute.arch.fma_packed_f32x2((rPrev4[2], rPrev4[3]), tot_a_pair, (p2, p3))
                                            cute.autovec_copy(rOut4, mTotalScratch[cta_slot, g64, dp_idx, None])
                            if has_part:
                                total_has_acc = True
                    else:
                        # Compact single-pass epilogue (cuts ~56 KiB of cold unrolled SASS to improve L1 I-cache).
                        inv_n_pair = (inv_n, inv_n)
                        part_b_pair = (part_b, part_b)
                        tot_a_pair = (tot_a, tot_a)
                        inv_t_pair = (inv_tot, inv_tot)
                        for ch in cutlass.range_constexpr(8):
                            if warp_any_part:
                                cute.copy(tiled_t2r_Sp, tTR_tSp[None, None, ch], rAcc32)
                                cute.arch.fence_view_async_tmem_load()
                            if row_active:
                                for g in cutlass.range_constexpr(8):
                                    g64 = ch * 8 + g
                                    if total_has_acc:
                                        cute.autovec_copy(mTotalScratch[cta_slot, g64, dp_idx, None], rPrev4)
                                    else:
                                        rPrev4[0], rPrev4[1], rPrev4[2], rPrev4[3] = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                                    p0, p1, p2, p3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                                    if has_part:
                                        n0, n1 = cute.arch.mul_packed_f32x2((rAcc32[g * 4 + 0], rAcc32[g * 4 + 1]), inv_n_pair)
                                        n2, n3 = cute.arch.mul_packed_f32x2((rAcc32[g * 4 + 2], rAcc32[g * 4 + 3]), inv_n_pair)
                                        p0, p1 = cute.arch.mul_packed_f32x2((n0, n1), part_b_pair)
                                        p2, p3 = cute.arch.mul_packed_f32x2((n2, n3), part_b_pair)
                                    a0, a1 = cute.arch.fma_packed_f32x2((rPrev4[0], rPrev4[1]), tot_a_pair, (p0, p1))
                                    a2, a3 = cute.arch.fma_packed_f32x2((rPrev4[2], rPrev4[3]), tot_a_pair, (p2, p3))
                                    y0, y1 = cute.arch.mul_packed_f32x2((a0, a1), inv_t_pair)
                                    y2, y3 = cute.arch.mul_packed_f32x2((a2, a3), inv_t_pair)
                                    base_c = ch * 32 + g * 4
                                    sEpiOut[dp_idx, base_c + 0] = self.element_dtype(y0)
                                    sEpiOut[dp_idx, base_c + 1] = self.element_dtype(y1)
                                    sEpiOut[dp_idx, base_c + 2] = self.element_dtype(y2)
                                    sEpiOut[dp_idx, base_c + 3] = self.element_dtype(y3)

                        self.corr_sync_barrier.arrive_and_wait()
                        ep_iters: cutlass.Constexpr[int] = (self.active_rows + 15) // 16
                        for ep in cutlass.range_constexpr(ep_iters):
                            mr = ep * Int32(16) + epi_subw
                            if mr < active_m:
                                rq_e = mr // Int32(self.group_size)
                                hq_e = first_head + (mr - rq_e * Int32(self.group_size))
                                s_out_p = (sEpiOut.iterator + mr * Int32(264)).align(16)
                                s_out_row = cute.flat_divide(cute.make_tensor(s_out_p, cute.make_layout((256,))), (8,))
                                g_out_row = cute.flat_divide(mOut[Int64(q_base + rq_e), hq_e, None], (8,))
                                for g in cutlass.range_constexpr(4):
                                    cute.autovec_copy(s_out_row[None, g * 8 + epi_lane8], rVec8_bf16)
                                    cute.autovec_copy(rVec8_bf16, g_out_row[None, g * 8 + epi_lane8])

                split_id += Int32(1)

            if cutlass.const_expr(self.split_dynamic_lpt or self.dynamic_lpt):
                if total_work <= grid_stride_x:
                    cur_work = total_work
                else:
                    self.blk_done_barrier.arrive_and_wait()
                    cur_work = sNextBlk[blk_par]
                    blk_par = blk_par ^ Int32(1)
            elif cutlass.const_expr(self.split_mode):
                cur_work = total_work
            else:
                if cur_work + grid_stride_x < total_work:
                    self.blk_done_barrier.arrive_and_wait()
                cur_work += grid_stride_x

class QsaClassifyBlocksSm100:
    """Zero-host-sync SM100 warp-per-Q-block route classifier for hybrid QSA prefill/training dispatch.

    Partitions Q-blocks (r_q=8 contiguous / r_q=16 paged) into:
    - Homogeneous blocks (same valid request & zero inter-query route conflicts across all 32 tiles) ->
      appended to mActiveList (and mWorkCounters[hg*4+2]) for QsaForwardSm100D256's shared-KV tcgen05 path.
      In split_mode=True, also performs exact 8-split compaction (empty splits write -inf to mPartLSE).
    - Heterogeneous blocks (cross-request or per-query sparse top-k conflicts, e.g. Qwen3.8 pos >= 2048) ->
      individual row indices appended to mHetList (and mHetCounters[0]) for QsaSparseWarpMmaSm100D256.
    """

    arch = 100
    NUM_SPLITS = QWEN38_QSA_FWD_NUM_SPLITS
    NUM_TILES = QWEN38_QSA_FWD_NUM_TILES
    TOPK = QWEN38_QSA_FWD_TOPK

    def __init__(
        self,
        *,
        group_size: int,
        r_q: int,
        split_mode: bool = False,
        num_kv_heads: Optional[int] = None,
    ):
        assert group_size in (6, 8, 12)
        assert r_q in (8, 12, 14, 16, 20)
        self.group_size = int(group_size)
        self.r_q = int(r_q)
        self.split_mode = bool(split_mode)
        self.num_kv_heads = resolve_qsa_num_kv_heads(self.group_size, num_kv_heads)
        assert self.num_kv_heads in (1, 2)
        self.num_head_groups = self.num_kv_heads
        self.num_query_heads = self.num_kv_heads * self.group_size

    @cute.jit
    def __call__(
        self,
        num_rows: Int32,
        num_requests: Int32,
        has_valid_count: Int32,
        mRoutes: cute.Tensor,
        mTokenToReq: cute.Tensor,
        mPartLSE: cute.Tensor,
        mWorkCounters: cute.Tensor,
        mActiveList: cute.Tensor,
        mHetCounters: cute.Tensor,
        mHetList: cute.Tensor,
        stream,
    ):
        q_blocks = cute.ceil_div(num_rows, self.r_q)
        if cutlass.const_expr(self.split_mode):
            grid_x = q_blocks
            grid_y = self.NUM_SPLITS
        else:
            grid_x = cute.ceil_div(q_blocks, 8)
            grid_y = 1

        @cute.struct
        class SharedStorage:
            sWarpHom: cute.struct.Align[cute.struct.MemRange[Int32, 8], 16]
            sWarpActiveQ: cute.struct.Align[cute.struct.MemRange[Int32, 8], 16]
            sHomOff: cute.struct.Align[cute.struct.MemRange[Int32, 8], 16]
            sHetOff: cute.struct.Align[cute.struct.MemRange[Int32, 8], 16]
            sBases: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]

        self.shared_storage = SharedStorage
        self.kernel(
            num_rows,
            q_blocks,
            num_requests,
            has_valid_count,
            mRoutes,
            mTokenToReq,
            mPartLSE,
            mWorkCounters,
            mActiveList,
            mHetCounters,
            mHetList,
        ).launch(
            grid=(grid_x, grid_y, 1),
            block=(256, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            use_pdl=self.split_mode,
        )

    @cute.kernel
    def kernel(
        self,
        num_rows: Int32,
        total_q_blocks: Int32,
        num_requests: Int32,
        has_valid_count: Int32,
        mRoutes: cute.Tensor,
        mTokenToReq: cute.Tensor,
        mPartLSE: cute.Tensor,
        mWorkCounters: cute.Tensor,
        mActiveList: cute.Tensor,
        mHetCounters: cute.Tensor,
        mHetList: cute.Tensor,
    ):
        bid, sp, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp_id = tidx >> Int32(5)
        lane = tidx & Int32(31)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        if cutlass.const_expr(self.split_mode):
            # Parallel (q_blocks x 8 splits) CTA grid saturates all 148 SMs on short prefill (L<=2048).
            sFlags = storage.sBases.get_tensor(cute.make_layout((4,)))
            if tidx < Int32(4):
                sFlags[tidx] = Int32(0)
            cute.arch.barrier()
            cute.arch.griddepcontrol_wait()

            eff_qb = total_q_blocks - Int32(1) - bid
            q_base = eff_qb * Int32(self.r_q)
            active_q = num_rows - q_base
            if active_q > Int32(self.r_q):
                active_q = Int32(self.r_q)
            t_start = (sp * Int32(self.NUM_TILES)) // Int32(self.NUM_SPLITS)
            col_lo = t_start * Int32(64)
            cc = col_lo + warp_id * Int32(32) + lane

            # RTT #1 (overlapped): Warp 0 checks same_req + vc_max while all 8 warps probe last row of split sp!
            if warp_id == Int32(0):
                r_cand = mTokenToReq[Int64(q_base + lane)] if lane < active_q else Int32(-1)
                r0 = cute.arch.shuffle_sync(r_cand, 0)
                same_req_w = cute.arch.vote_all_sync(
                    (r0 >= Int32(0)) and (r0 < num_requests) and ((lane >= active_q) or (r_cand == r0))
                )
                vc_max_w = Int32(self.TOPK)
                if has_valid_count != Int32(0):
                    vc_q = Int32(0)
                    if lane < active_q:
                        vc_raw = mRoutes[Int64(q_base + lane), Int32(self.TOPK)]
                        if vc_raw > Int32(self.TOPK):
                            vc_raw = Int32(self.TOPK)
                        if vc_raw > Int32(0):
                            vc_q = vc_raw
                    for off in cutlass.range_constexpr(5):
                        sh = 1 << off
                        v_peer = cute.arch.shuffle_sync_bfly(vc_q, offset=sh, mask=-1, mask_and_clamp=31)
                        if v_peer > vc_q:
                            vc_q = v_peer
                    vc_max_w = vc_q
                if lane == Int32(0):
                    sFlags[0] = Int32(1) if same_req_w else Int32(0)
                    sFlags[1] = vc_max_w
                    if has_valid_count != Int32(0) and vc_max_w > col_lo:
                        sFlags[3] = Int32(1)
            if has_valid_count == Int32(0):
                last_r64 = Int64(q_base + active_q - Int32(1))
                v_last = mRoutes[last_r64, cc]
                if sp == Int32(self.NUM_SPLITS - 1) and warp_id == Int32(0) and lane < Int32(3):
                    v_last = v_last & mRoutes[last_r64, Int32(2048) + lane]
                if cute.arch.vote_any_sync(v_last >= Int32(0)) and lane == Int32(0):
                    sFlags[3] = Int32(1)
            cute.arch.barrier()

            same_req = sFlags[0] != Int32(0)
            vc_max = sFlags[1]
            if same_req:
                # RTT #2a (empty-last-row fallback): full-MLP single-burst scan of remaining rows 0..active_q-2.
                if has_valid_count == Int32(0) and sFlags[3] == Int32(0) and active_q > Int32(1):
                    rem_q = active_q - Int32(1)
                    rV = cute.make_rmem_tensor((self.r_q - 1,), Int32)
                    for k in cutlass.range_constexpr(self.r_q - 1):
                        rV[k] = mRoutes[Int64(q_base + Int32(k)), cc] if Int32(k) < rem_q else Int32(-1)
                    all_neg = rV[0]
                    for k in cutlass.range_constexpr(1, self.r_q - 1):
                        all_neg = all_neg & rV[k]
                    if sp == Int32(self.NUM_SPLITS - 1) and warp_id == Int32(0) and lane < Int32(3):
                        cc_tail = Int32(2048) + lane
                        for k in cutlass.range_constexpr(self.r_q - 1):
                            if Int32(k) < rem_q:
                                all_neg = all_neg & mRoutes[Int64(q_base + Int32(k)), cc_tail]
                    if cute.arch.vote_any_sync(all_neg >= Int32(0)) and lane == Int32(0):
                        sFlags[3] = Int32(1)
                    cute.arch.barrier()

                # RTT #2b (active splits + sp==0 only): full-MLP single-burst 3-warp span conflict probe.
                if sp == Int32(0) or sFlags[3] != Int32(0):
                    if warp_id < Int32(3):
                        span_base = Int32(64) if warp_id == Int32(0) else (Int32(1024) if warp_id == Int32(1) else Int32(1984))
                        c_p = span_base + lane
                        conf = False
                        if c_p < vc_max:
                            rSp = cute.make_rmem_tensor((self.r_q,), Int32)
                            for k in cutlass.range_constexpr(self.r_q):
                                rSp[k] = mRoutes[Int64(q_base + Int32(k)), c_p] if Int32(k) < active_q else Int32(-1)
                            rep = Int32(-1)
                            for k in cutlass.range_constexpr(self.r_q):
                                lt = rSp[k]
                                if lt >= Int32(0):
                                    if rep == Int32(-1):
                                        rep = lt
                                    elif lt != rep:
                                        conf = True
                        if cute.arch.vote_any_sync(conf) and lane == Int32(0):
                            sFlags[2] = Int32(1)
                    cute.arch.barrier()

            is_hom = same_req and (sFlags[2] == Int32(0))
            sp_hit = sFlags[3] != Int32(0)
            neg_inf = Float32(-float("inf"))
            total_rh = active_q * Int32(self.num_query_heads)
            if not is_hom:
                if sp == Int32(0):
                    if tidx == Int32(0):
                        sFlags[0] = _atomic_add_i32(mHetCounters.iterator, active_q)
                    cute.arch.barrier()
                    if tidx < active_q:
                        mHetList[sFlags[0] + tidx] = q_base + tidx
                idx_z = tidx
                while idx_z < total_rh:
                    rq_z = idx_z // Int32(self.num_query_heads)
                    hq_z = idx_z - rq_z * Int32(self.num_query_heads)
                    mPartLSE[sp, Int64(q_base + rq_z), hq_z] = neg_inf
                    idx_z += Int32(256)
            else:
                if sp_hit:
                    if tidx == Int32(0):
                        for hg in cutlass.range_constexpr(self.num_head_groups):
                            slot = _atomic_add_i32(
                                mWorkCounters.iterator + Int32(hg * 4 + 2), Int32(1)
                            )
                            mActiveList[Int32(hg * 4096) + slot] = (sp << Int32(16)) | eff_qb
                else:
                    idx_z = tidx
                    while idx_z < total_rh:
                        rq_z = idx_z // Int32(self.num_query_heads)
                        hq_z = idx_z - rq_z * Int32(self.num_query_heads)
                        mPartLSE[sp, Int64(q_base + rq_z), hq_z] = neg_inf
                        idx_z += Int32(256)

            cute.arch.griddepcontrol_launch_dependents()
        else:
            sWarpHom = storage.sWarpHom.get_tensor(cute.make_layout((8,)))
            sWarpActiveQ = storage.sWarpActiveQ.get_tensor(cute.make_layout((8,)))
            sHomOff = storage.sHomOff.get_tensor(cute.make_layout((8,)))
            sHetOff = storage.sHetOff.get_tensor(cute.make_layout((8,)))
            sBases = storage.sBases.get_tensor(cute.make_layout((4,)))

            qb = bid * Int32(8) + warp_id
            in_range = qb < total_q_blocks
            eff_qb = Int32(0)
            q_base = Int32(0)
            active_q = Int32(0)
            vc_max = Int32(self.TOPK)
            is_hom = False

            if in_range:
                eff_qb = total_q_blocks - Int32(1) - qb
                q_base = eff_qb * Int32(self.r_q)
                active_q = num_rows - q_base
                if active_q > Int32(self.r_q):
                    active_q = Int32(self.r_q)

                # 1. Check same valid request across all active_q rows in the Q-block.
                r_cand = mTokenToReq[Int64(q_base + lane)] if lane < active_q else Int32(-1)
                r0 = cute.arch.shuffle_sync(r_cand, 0)
                same_req_ns = cute.arch.vote_all_sync(
                    (r0 >= Int32(0)) and (r0 < num_requests) and ((lane >= active_q) or (r_cand == r0))
                )

                # 2. Compute max valid_count across active_q rows if packed 2052-col routes are supplied.
                if has_valid_count != Int32(0):
                    vc_q = Int32(0)
                    if lane < active_q:
                        vc_raw = mRoutes[Int64(q_base + lane), Int32(self.TOPK)]
                        if vc_raw > Int32(self.TOPK):
                            vc_raw = Int32(self.TOPK)
                        if vc_raw > Int32(0):
                            vc_q = vc_raw
                    for off in cutlass.range_constexpr(5):
                        sh = 1 << off
                        v_peer = cute.arch.shuffle_sync_bfly(vc_q, offset=sh, mask=-1, mask_and_clamp=31)
                        if v_peer > vc_q:
                            vc_q = v_peer
                    vc_max = vc_q

                # 3. Coalesced 3-span route probe (cols 64..95, 1024..1055, 1984..2015 -> only 3 cache lines/row!).
                if same_req_ns:
                    rep0 = Int32(-1)
                    rep1 = Int32(-1)
                    rep2 = Int32(-1)
                    conf = False
                    c0 = Int32(64) + lane
                    c1 = Int32(1024) + lane
                    c2 = Int32(1984) + lane
                    p0_ok = c0 < vc_max
                    p1_ok = c1 < vc_max
                    p2_ok = c2 < vc_max
                    if p0_ok or p1_ok or p2_ok:
                        rq = Int32(0)
                        while rq < active_q:
                            r64 = Int64(q_base + rq)
                            if p0_ok:
                                lt0 = mRoutes[r64, c0]
                                if lt0 >= Int32(0):
                                    if rep0 == Int32(-1):
                                        rep0 = lt0
                                    elif lt0 != rep0:
                                        conf = True
                            if p1_ok:
                                lt1 = mRoutes[r64, c1]
                                if lt1 >= Int32(0):
                                    if rep1 == Int32(-1):
                                        rep1 = lt1
                                    elif lt1 != rep1:
                                        conf = True
                            if p2_ok:
                                lt2 = mRoutes[r64, c2]
                                if lt2 >= Int32(0):
                                    if rep2 == Int32(-1):
                                        rep2 = lt2
                                    elif lt2 != rep2:
                                        conf = True
                            rq += Int32(1)
                    is_hom = not cute.arch.vote_any_sync(conf)

            if lane == Int32(0):
                sWarpHom[warp_id] = Int32(1) if (in_range and is_hom) else (Int32(0) if in_range else Int32(-1))
                sWarpActiveQ[warp_id] = active_q if in_range else Int32(0)
            cute.arch.barrier()

            if tidx == Int32(0):
                cta_hom = Int32(0)
                cta_het = Int32(0)
                for w in cutlass.range_constexpr(8):
                    wh = sWarpHom[w]
                    if wh == Int32(1):
                        sHomOff[w] = cta_hom
                        cta_hom += Int32(1)
                    elif wh == Int32(0):
                        sHetOff[w] = cta_het
                        cta_het += sWarpActiveQ[w]
                base_hom = Int32(0)
                if cta_hom > Int32(0):
                    base_hom = _atomic_add_i32(mWorkCounters.iterator + Int32(2), cta_hom)
                    if cutlass.const_expr(self.num_head_groups == 2):
                        _atomic_add_i32(mWorkCounters.iterator + Int32(6), cta_hom)
                sBases[0] = base_hom
                base_het = Int32(0)
                if cta_het > Int32(0):
                    base_het = _atomic_add_i32(mHetCounters.iterator, cta_het)
                sBases[1] = base_het
            cute.arch.barrier()

            if in_range:
                if not is_hom:
                    base_row = sBases[1] + sHetOff[warp_id]
                    if lane < active_q:
                        mHetList[base_row + lane] = q_base + lane
                else:
                    if lane == Int32(0):
                        mActiveList[sBases[0] + sHomOff[warp_id]] = eff_qb


class QsaSparseWarpMmaSm100D256:
    """Zero-TMEM 4-warp (128-thr) 3-CTA/SM pipelined Warp-MMA sparse QSA forward (G=12 & G=6, 0-ULP).

    Executes per-query heterogeneous sparse rows collected in mHetList (count in mHetCounters[0])
    with self-resetting counters (0 host sync, CUDA Graph safe):
    - 3 CTAs/SM occupancy (<=74 KiB SMEM, <=168 regs/thr, 0 stack/local spills) unlocks ~17+ TB/s L2 cp.async.
    - Unified 2-slot sK/sV mbarrier handles both 32 KiB TMA-64 contiguous tiles & non-blocking cp.async gathers.
    - Continuous cross-split K/V lookahead hides inter-split L2 latency & all 8 split-folds.
    - Zero-conflict 32-bit BF16x2 sP stores (32 distinct SMEM banks/warp) + vectorized STG.128 epilogue.
    - Supports contiguous 24Q/2KV (write_lse, optional fused_gate/write_ungated) and paged 6Q/1KV
      (LBNHC & vLLM 0.32 BLNHC block_size=1600 stride=512, 2051/2052-col valid_count, Int64 up to 512K).
    """

    arch = 100
    HEAD_DIM = 256
    TOPK = QWEN38_QSA_FWD_TOPK
    NUM_SPLITS = QWEN38_QSA_FWD_NUM_SPLITS
    NUM_TILES = QWEN38_QSA_FWD_NUM_TILES

    def __init__(
        self,
        *,
        group_size: int,
        paged_kv: bool,
        num_kv_heads: Optional[int] = None,
        write_lse: bool = False,
        fused_gate: bool = False,
        write_ungated: bool = True,
        ctas_per_sm: int = 3,
    ):
        assert group_size in (6, 8, 12)
        assert ctas_per_sm in (2, 3)
        self.group_size = int(group_size)
        self.has_hi = self.group_size > 8
        self.q_smem_rows = 12 if self.has_hi else 8
        self.p_smem_rows = 12 if self.has_hi else 8
        self.num_kv_heads = resolve_qsa_num_kv_heads(self.group_size, num_kv_heads)
        assert self.num_kv_heads in (1, 2)
        self.num_head_groups = self.num_kv_heads
        self.num_query_heads = self.num_kv_heads * self.group_size
        self.paged_kv = bool(paged_kv)
        self.write_lse = bool(write_lse)
        self.fused_gate = bool(fused_gate)
        self.write_ungated = bool(write_ungated)
        self.ctas_per_sm = int(ctas_per_sm)
        self.element_dtype = cutlass.BFloat16
        self.acc_dtype = Float32

    @cute.jit
    def __call__(
        self,
        num_rows: Int32,
        num_kv_rows: Int64,
        num_requests: Int32,
        max_blocks_per_req: Int32,
        page_size: Int32,
        block_stride_tokens: Int32,
        kv_row_stride: Int32,
        has_valid_count: Int32,
        mQ: cute.Tensor,
        mK_tma_src: cute.Tensor,
        mV_tma_src: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mRoutes: cute.Tensor,
        mBlockTable: cute.Tensor,
        mSeqStarts: cute.Tensor,
        mSeqLengths: cute.Tensor,
        mTokenToReq: cute.Tensor,
        mOut: cute.Tensor,
        mGate: cute.Tensor,
        mGatedOut: cute.Tensor,
        mLSE: cute.Tensor,
        mHetCounters: cute.Tensor,
        mHetList: cute.Tensor,
        softmax_scale: Float32,
        stream,
    ):
        mma_qk = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype,
            self.element_dtype,
            OperandMajorMode.K,
            OperandMajorMode.K,
            self.acc_dtype,
            tcgen05.CtaGroup.ONE,
            (64, 8),
        )
        tiler_qk = (64, 8, 256)
        sKV_layout = sm100_utils.make_smem_layout_a(mma_qk, tiler_qk, self.element_dtype, 1)
        tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_K, mK_tma = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op, mK_tma_src, cute.select(sKV_layout, mode=[0, 1, 2]), tiler_qk, mma_qk, (1, 1, 1, 1),
        )
        tma_V, mV_tma = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op, mV_tma_src, cute.select(sKV_layout, mode=[0, 1, 2]), tiler_qk, mma_qk, (1, 1, 1, 1),
        )
        tx_kv = cute.size_in_bytes(self.element_dtype, cute.select(sKV_layout, mode=[0, 1, 2]))

        @cute.struct
        class SharedStorage:
            sK: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(sKV_layout)], 1024]
            sV: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(sKV_layout)], 1024]
            sQ: cute.struct.Align[cute.struct.MemRange[self.element_dtype, self.q_smem_rows * 256], 128]
            sP: cute.struct.Align[cute.struct.MemRange[Uint32, self.p_smem_rows * 36], 128]
            sSplitPhys: cute.struct.Align[cute.struct.MemRange[Int32, 5 * 64], 16]
            kv_bar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]
            sSplitVLo: cute.struct.Align[cute.struct.MemRange[Uint32, 5], 16]
            sSplitVHi: cute.struct.Align[cute.struct.MemRange[Uint32, 5], 16]
            sSplitPageId: cute.struct.Align[cute.struct.MemRange[Int32, 5], 16]
            sRedMax: cute.struct.Align[cute.struct.MemRange[Float32, 4 * 12], 16]
            sRedSum: cute.struct.Align[cute.struct.MemRange[Float32, 4 * 12], 16]
            sNorm: cute.struct.Align[cute.struct.MemRange[Float32, 12], 16]
            sSplitLse: cute.struct.Align[cute.struct.MemRange[Float32, 12], 16]
            sSplitInv: cute.struct.Align[cute.struct.MemRange[Float32, 12], 16]

        smem_bytes = SharedStorage.size_in_bytes()
        limit = 75776 if self.ctas_per_sm == 3 else 114688
        assert smem_bytes <= limit, f"SharedStorage {smem_bytes} exceeds {limit}"
        self.shared_storage = SharedStorage

        max_ctas = Int32(sm_count() * self.ctas_per_sm)
        total_cap = num_rows * Int32(self.num_head_groups)
        grid_x = total_cap if total_cap < max_ctas else max_ctas

        self.kernel(
            num_rows,
            grid_x,
            num_kv_rows,
            num_requests,
            max_blocks_per_req,
            page_size,
            block_stride_tokens,
            kv_row_stride,
            has_valid_count,
            mQ,
            mK_tma,
            mV_tma,
            mK,
            mV,
            mRoutes,
            mBlockTable,
            mSeqStarts,
            mSeqLengths,
            mTokenToReq,
            mOut,
            mGate,
            mGatedOut,
            mLSE,
            mHetCounters,
            mHetList,
            softmax_scale,
            tma_K,
            tma_V,
            mma_qk,
            sKV_layout,
            tx_kv,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(128, 1, 1),
            smem=smem_bytes,
            stream=stream,
            min_blocks_per_mp=self.ctas_per_sm,
        )

    @cute.jit
    def _resolve_tile_1warp(
        self,
        t_local: Int32,
        tile_abs: Int32,
        max_vt: Int32,
        req: Int32,
        seq_start: Int64,
        seq_len: Int32,
        row64: Int64,
        lane: Int32,
        num_kv_rows: Int64,
        max_blocks_per_req: Int32,
        page_size: Int32,
        block_stride_tokens: Int32,
        mRoutes: cute.Tensor,
        mBlockTable: cute.Tensor,
        sSplitPhys: cute.Tensor,
        sSplitVLo: cute.Tensor,
        sSplitVHi: cute.Tensor,
        sSplitPageId: cute.Tensor,
    ):
        if tile_abs >= max_vt or req < Int32(0):
            if lane == Int32(0):
                sSplitVLo[t_local] = Uint32(0)
                sSplitVHi[t_local] = Uint32(0)
                sSplitPageId[t_local] = Int32(-2)
        else:
            col0 = tile_abs * Int32(64) + lane
            col1 = col0 + Int32(32)
            lt0 = mRoutes[row64, col0] if col0 < Int32(self.TOPK) else Int32(-1)
            lt1 = mRoutes[row64, col1] if col1 < Int32(self.TOPK) else Int32(-1)
            base0 = cute.arch.shuffle_sync(lt0, 0)
            page_idx0 = (base0 // page_size) if (cutlass.const_expr(self.paged_kv) and base0 >= Int32(0)) else Int32(-1)
            page_off0 = (base0 - page_idx0 * page_size) if (cutlass.const_expr(self.paged_kv) and base0 >= Int32(0)) else Int32(0)
            page_fit = ((page_off0 + Int32(64)) <= page_size) if cutlass.const_expr(self.paged_kv) else True
            ok_c = (
                (base0 >= Int32(0))
                and (num_kv_rows < Int64(0x7FFFFFFF))
                and page_fit
                and (lt0 == base0 + lane)
                and (lt1 == base0 + lane + Int32(32))
            )
            tma_row = Int32(-1)
            if cute.arch.vote_all_sync(ok_c):
                if lane == Int32(0):
                    if cutlass.const_expr(self.paged_kv):
                        if page_idx0 < max_blocks_per_req:
                            cb = mBlockTable[req, page_idx0]
                            if cb >= Int32(0):
                                phys0 = Int64(cb) * Int64(block_stride_tokens) + Int64(page_off0)
                                if phys0 >= Int64(0) and (phys0 + Int64(63)) < num_kv_rows:
                                    tma_row = Int32(phys0)
                    else:
                        phys0 = seq_start + Int64(base0)
                        if (base0 + Int32(63)) < seq_len and phys0 >= Int64(0) and (phys0 + Int64(63)) < num_kv_rows:
                            tma_row = Int32(phys0)
                tma_row = cute.arch.shuffle_sync(tma_row, 0)
            if tma_row >= Int32(0):
                if lane == Int32(0):
                    sSplitVLo[t_local] = Uint32(0xFFFFFFFF)
                    sSplitVHi[t_local] = Uint32(0xFFFFFFFF)
                    sSplitPageId[t_local] = tma_row
            else:
                p0 = Int32(-1)
                p1 = Int32(-1)
                if cutlass.const_expr(self.paged_kv):
                    if lt0 >= Int32(0):
                        pi0 = lt0 // page_size
                        po0 = lt0 - pi0 * page_size
                        if pi0 < max_blocks_per_req:
                            pb0 = mBlockTable[req, pi0]
                            if pb0 >= Int32(0):
                                c0 = Int64(pb0) * Int64(block_stride_tokens) + Int64(po0)
                                if c0 >= Int64(0) and c0 < num_kv_rows:
                                    p0 = Int32(c0)
                    if lt1 >= Int32(0):
                        pi1 = lt1 // page_size
                        po1 = lt1 - pi1 * page_size
                        if pi1 < max_blocks_per_req:
                            pb1 = mBlockTable[req, pi1]
                            if pb1 >= Int32(0):
                                c1 = Int64(pb1) * Int64(block_stride_tokens) + Int64(po1)
                                if c1 >= Int64(0) and c1 < num_kv_rows:
                                    p1 = Int32(c1)
                else:
                    if lt0 >= Int32(0) and lt0 < seq_len:
                        c0 = seq_start + Int64(lt0)
                        if c0 >= Int64(0) and c0 < num_kv_rows:
                            p0 = Int32(c0)
                    if lt1 >= Int32(0) and lt1 < seq_len:
                        c1 = seq_start + Int64(lt1)
                        if c1 >= Int64(0) and c1 < num_kv_rows:
                            p1 = Int32(c1)
                b0 = Uint32(cute.arch.vote_ballot_sync(p0 >= Int32(0)))
                b1 = Uint32(cute.arch.vote_ballot_sync(p1 >= Int32(0)))
                if (b0 | b1) != Uint32(0):
                    sSplitPhys[t_local, lane] = p0
                    sSplitPhys[t_local, lane + Int32(32)] = p1
                if lane == Int32(0):
                    sSplitVLo[t_local] = b0
                    sSplitVHi[t_local] = b1
                    sSplitPageId[t_local] = Int32(-1) if ((b0 | b1) != Uint32(0)) else Int32(-2)

    @cute.jit
    def _find_next_nonempty_split(
        self,
        start_sp: Int32,
        max_vt: Int32,
        req: Int32,
        seq_start: Int64,
        seq_len: Int32,
        row64: Int64,
        warp_id: Int32,
        lane: Int32,
        num_kv_rows: Int64,
        max_blocks_per_req: Int32,
        page_size: Int32,
        block_stride_tokens: Int32,
        mRoutes: cute.Tensor,
        mBlockTable: cute.Tensor,
        sSplitPhys: cute.Tensor,
        sSplitVLo: cute.Tensor,
        sSplitVHi: cute.Tensor,
        sSplitPageId: cute.Tensor,
    ):
        sp = start_sp
        found_cnt = Int32(0)
        found_pack = Int32(0)
        while sp < Int32(self.NUM_SPLITS) and found_cnt == Int32(0):
            tile_start = (sp * Int32(self.NUM_TILES)) // Int32(self.NUM_SPLITS)
            if tile_start >= max_vt:
                sp = Int32(self.NUM_SPLITS)
            else:
                tile_end = ((sp + Int32(1)) * Int32(self.NUM_TILES)) // Int32(self.NUM_SPLITS)
                n_tiles = tile_end - tile_start
                if warp_id < n_tiles:
                    self._resolve_tile_1warp(
                        warp_id, tile_start + warp_id, max_vt, req, seq_start, seq_len, row64, lane,
                        num_kv_rows, max_blocks_per_req, page_size, block_stride_tokens,
                        mRoutes, mBlockTable, sSplitPhys, sSplitVLo, sSplitVHi, sSplitPageId,
                    )
                if n_tiles == Int32(5) and warp_id == Int32(0):
                    self._resolve_tile_1warp(
                        Int32(4), tile_start + Int32(4), max_vt, req, seq_start, seq_len, row64, lane,
                        num_kv_rows, max_blocks_per_req, page_size, block_stride_tokens,
                        mRoutes, mBlockTable, sSplitPhys, sSplitVLo, sSplitVHi, sSplitPageId,
                    )
                cute.arch.barrier()
                cnt = Int32(0)
                pack = Int32(0)
                t_c = Int32(0)
                while t_c < n_tiles:
                    if sSplitPageId[t_c] != Int32(-2):
                        pack = pack | (t_c << (cnt * Int32(3)))
                        cnt += Int32(1)
                    t_c += Int32(1)
                if cnt > Int32(0):
                    found_cnt = cnt
                    found_pack = pack
                else:
                    sp += Int32(1)
        return sp, found_cnt, found_pack

    @cute.jit
    def _issue_kv_load(
        self,
        t_local: Int32,
        pid: Int32,
        v_lo: Uint32,
        v_hi: Uint32,
        tidx: Int32,
        warp_id: Int32,
        subwarp: Int32,
        lane8: Int32,
        kv_head: Int32,
        kv_row_stride: Int32,
        bar_ptr,
        tx_kv: cutlass.Constexpr[int],
        tma_atom,
        mKV_tma: cute.Tensor,
        mKV: cute.Tensor,
        sKV: cute.Tensor,
        sKV_2d: cute.Tensor,
        sSplitPhys: cute.Tensor,
        thr_qk,
        async_atom,
        async_thr_copy,
    ):
        if pid >= Int32(0):
            if tidx == Int32(0):
                cute.arch.mbarrier_arrive_and_expect_tx(bar_ptr, tx_kv)
            else:
                cute.arch.mbarrier_arrive(bar_ptr)
            if warp_id == Int32(0):
                cute.arch.sync_warp()
                m_off = cute.domain_offset((pid, 0, 0, 0), mKV_tma)
                g_i = cute.local_tile(m_off[None, None, kv_head, 0], (64, 256), (0, 0))
                tS_i, tG_i = cpasync.tma_partition(
                    tma_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sKV, 0, 3),
                    cute.group_modes(thr_qk.partition_A(g_i), 0, 3),
                )
                cute.copy(tma_atom, tG_i, tS_i[None, 0], tma_bar_ptr=bar_ptr)
        else:
            for rp in cutlass.range_constexpr(4):
                k_slot = Int32(rp * 16) + subwarp
                phys = sSplitPhys[t_local, k_slot]
                tile_s = cute.flat_divide(sKV_2d[k_slot, None], (64,))
                if phys >= Int32(0):
                    tile_g = cute.flat_divide(mKV[Int64(phys) * Int64(kv_row_stride), kv_head, None], (64,))
                    for g in cutlass.range_constexpr(4):
                        cute.copy(
                            async_atom,
                            async_thr_copy.partition_S(tile_g[None, g]),
                            async_thr_copy.partition_D(tile_s[None, g]),
                        )
                else:
                    for g in cutlass.range_constexpr(4):
                        cute.flat_divide(tile_s[None, g], (8,))[None, lane8].fill(0.0)
            if (v_lo & v_hi) != Uint32(0xFFFFFFFF):
                cute.arch.fence_view_async_shared()
            cute.arch.cp_async_mbarrier_arrive_noinc(bar_ptr)

    @cute.kernel
    def kernel(
        self,
        num_rows: Int32,
        grid_x: Int32,
        num_kv_rows: Int64,
        num_requests: Int32,
        max_blocks_per_req: Int32,
        page_size: Int32,
        block_stride_tokens: Int32,
        kv_row_stride: Int32,
        has_valid_count: Int32,
        mQ: cute.Tensor,
        mK_tma: cute.Tensor,
        mV_tma: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mRoutes: cute.Tensor,
        mBlockTable: cute.Tensor,
        mSeqStarts: cute.Tensor,
        mSeqLengths: cute.Tensor,
        mTokenToReq: cute.Tensor,
        mOut: cute.Tensor,
        mGate: cute.Tensor,
        mGatedOut: cute.Tensor,
        mLSE: cute.Tensor,
        mHetCounters: cute.Tensor,
        mHetList: cute.Tensor,
        softmax_scale: Float32,
        tma_K,
        tma_V,
        mma_qk: cute.TiledMma,
        sKV_layout: cute.ComposedLayout,
        tx_kv: cutlass.Constexpr[int],
    ):
        bid, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()

        het_total = mHetCounters[0]
        if het_total == Int32(0):
            cute.arch.nvvm.exit()
        total_items = het_total * Int32(self.num_head_groups)
        if bid >= total_items:
            if tidx == Int32(0):
                done_prev = _atomic_add_i32(mHetCounters.iterator + Int32(1), Int32(1))
                if done_prev == grid_x - Int32(1):
                    _atomic_exch_i32(mHetCounters.iterator, Int32(0))
                    _atomic_exch_i32(mHetCounters.iterator + Int32(1), Int32(0))
            cute.arch.nvvm.exit()

        warp_id = tidx >> Int32(5)
        lane = tidx & Int32(31)
        subwarp = tidx >> Int32(3)
        lane8 = tidx & Int32(7)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        if tidx == Int32(0):
            cute.arch.mbarrier_init(storage.kv_bar.data_ptr(), 128)
            cute.arch.mbarrier_init(storage.kv_bar.data_ptr() + 1, 128)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        sK = storage.sK.get_tensor(sKV_layout.outer, swizzle=sKV_layout.inner)
        sV = storage.sV.get_tensor(sKV_layout.outer, swizzle=sKV_layout.inner)
        sK_2d = cute.composition(sK[None, 0, None, 0], cute.make_layout((64, 256)))
        sV_2d = cute.composition(sV[None, 0, None, 0], cute.make_layout((64, 256)))
        sQ_swz = storage.sQ.get_tensor(
            cute.make_layout((4, self.q_smem_rows, 8, 8), stride=(self.q_smem_rows * 64, 64, 8, 1))
        )
        sP_u32 = storage.sP.get_tensor(cute.make_layout((self.p_smem_rows, 36), stride=(36, 1)))
        sSplitPhys = storage.sSplitPhys.get_tensor(cute.make_layout((5, 64), stride=(64, 1)))
        sSplitVLo = storage.sSplitVLo.get_tensor(cute.make_layout((5,)))
        sSplitVHi = storage.sSplitVHi.get_tensor(cute.make_layout((5,)))
        sSplitPageId = storage.sSplitPageId.get_tensor(cute.make_layout((5,)))
        sRedMax = storage.sRedMax.get_tensor(cute.make_layout((4, 12), stride=(12, 1)))
        sRedSum = storage.sRedSum.get_tensor(cute.make_layout((4, 12), stride=(12, 1)))
        sNorm = storage.sNorm.get_tensor(cute.make_layout((12,)))
        sSplitLse = storage.sSplitLse.get_tensor(cute.make_layout((12,)))
        sSplitInv = storage.sSplitInv.get_tensor(cute.make_layout((12,)))

        sK_base = Uint32(storage.sK.data_ptr().toint())
        sV_base = Uint32(storage.sV.data_ptr().toint())
        sQ_base = Uint32(storage.sQ.data_ptr().toint())
        sP_base = Uint32(storage.sP.data_ptr().toint())
        kb_ptr = storage.kv_bar.data_ptr()
        vb_ptr = storage.kv_bar.data_ptr() + 1

        thr_qk = mma_qk.get_slice(0)
        async_atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            self.element_dtype,
            num_bits_per_copy=128,
        )
        async_thr_copy = cute.make_tiled_copy_tv(
            async_atom, cute.make_layout((8,)), cute.make_layout((8,)),
        ).get_slice(lane8)

        g_id = lane >> Int32(2)
        t_id = lane & Int32(3)
        l8 = lane & Int32(7)
        hi8 = (lane >> Int32(3)) & Int32(1)
        is_odd_g = (g_id & Int32(1)) != Int32(0)

        k_row = warp_id * Int32(16) + ((lane & Int32(8)) | (lane & Int32(7)))
        k_col_hi = (lane >> Int32(4)) & Int32(1)
        k_r7 = k_row & Int32(7)
        k_base_row = sK_base + Uint32(k_row * Int32(128))

        v_row = ((lane >> Int32(1)) & Int32(8)) | (lane & Int32(7))
        v_col_hi = (lane >> Int32(3)) & Int32(1)
        v_r7 = v_row & Int32(7)
        v_base_row = sV_base + Uint32(warp_id * Int32(8192)) + Uint32(v_row * Int32(128))
        swz0 = Uint32((v_col_hi ^ v_r7) * 16)
        swz1 = Uint32(((2 + v_col_hi) ^ v_r7) * 16)
        swz2 = Uint32(((4 + v_col_hi) ^ v_r7) * 16)
        swz3 = Uint32(((6 + v_col_hi) ^ v_r7) * 16)

        l8_hi_clamped = (
            (Int32(8) + l8) if (Int32(8) + l8) < Int32(self.q_smem_rows) else Int32(self.q_smem_rows - 1)
        )
        q_ldm_row_lo = sQ_base + Uint32(l8 * Int32(128))
        q_ldm_row_hi = sQ_base + Uint32(l8_hi_clamped * Int32(128))
        p_ldm_lo = sP_base + Uint32((l8 * Int32(72) + hi8 * Int32(8)) * Int32(2))
        p_ldm_hi = sP_base + Uint32((l8_hi_clamped * Int32(72) + hi8 * Int32(8)) * Int32(2))

        h0 = t_id * Int32(2)
        h1 = h0 + Int32(1)
        h0_ok = h0 < Int32(self.group_size)
        h1_ok = h1 < Int32(self.group_size)
        h2 = h0 + Int32(8)
        h3 = h1 + Int32(8)
        h2_ok = h2 < Int32(self.group_size)
        h3_ok = h3 < Int32(self.group_size)

        sp_h_lo = h1 if is_odd_g else h0
        sp_h_lo_ok = h1_ok if is_odd_g else h0_ok
        sp_h_hi = h3 if is_odd_g else h2
        sp_h_hi_ok = h3_ok if is_odd_g else h2_ok
        sp_c_lo = (warp_id * Int32(8)) + (g_id >> Int32(1))
        sp_c_hi = sp_c_lo + Int32(4)

        bit_lo = ((warp_id & Int32(1)) << Int32(4)) + g_id
        bit_hi = bit_lo + Int32(8)

        neg_inf = Float32(-float("inf"))
        log2_e = Float32(1.4426950408889634)
        ln2 = Float32(0.6931471805599453)
        scale_log2 = _f32_mul(softmax_scale, log2_e)

        if cutlass.const_expr(self.group_size < 8):
            if tidx < Int32(32):
                sP_u32[6, tidx] = Uint32(0)
                sP_u32[7, tidx] = Uint32(0)

        rVec8 = cute.make_rmem_tensor((8,), self.element_dtype)
        if cutlass.const_expr(self.fused_gate):
            rGate8 = cute.make_rmem_tensor((8,), self.element_dtype)
        rSplitAcc0 = cute.make_rmem_tensor((16,), Float32)
        rTotalAcc0 = cute.make_rmem_tensor((16,), Float32)
        o0 = cute.make_rmem_tensor((16,), Float32)
        rP0_lo = cute.make_rmem_tensor((4,), Uint32)
        rP1_lo = cute.make_rmem_tensor((4,), Uint32)

        if cutlass.const_expr(self.has_hi):
            rSplitAcc1 = cute.make_rmem_tensor((16,), Float32)
            rTotalAcc1 = cute.make_rmem_tensor((16,), Float32)
            o1 = cute.make_rmem_tensor((16,), Float32)
            rP0_hi = cute.make_rmem_tensor((4,), Uint32)
            rP1_hi = cute.make_rmem_tensor((4,), Uint32)

        k_ph = Int32(0)
        v_ph = Int32(0)

        item = bid
        while item < total_items:
            if cutlass.const_expr(self.num_head_groups == 1):
                hg = Int32(0)
                idx = item
            else:
                hg = Int32(0) if item < het_total else Int32(1)
                idx = item if item < het_total else (item - het_total)
            first_head = hg * Int32(self.group_size)
            kv_head = hg // Int32(self.num_head_groups // self.num_kv_heads)
            row = mHetList[idx]
            row64 = Int64(row)

            req = mTokenToReq[row64]
            if req >= num_requests:
                req = Int32(-1)
            seq_start = mSeqStarts[req] if (cutlass.const_expr(not self.paged_kv) and req >= Int32(0)) else Int64(0)
            seq_len = mSeqLengths[req] if (cutlass.const_expr(not self.paged_kv) and req >= Int32(0)) else Int32(0)
            max_vt = Int32(self.NUM_TILES)
            if has_valid_count != Int32(0):
                vc = mRoutes[row64, Int32(self.TOPK)]
                if vc > Int32(self.TOPK):
                    vc = Int32(self.TOPK)
                if vc < Int32(0):
                    vc = Int32(0)
                max_vt = (vc + Int32(63)) >> Int32(6)

            if subwarp < Int32(self.group_size):
                gQ_row = cute.make_tensor(
                    mQ[row64, first_head + subwarp, None].iterator,
                    cute.make_layout((4, 8, 8), stride=(64, 8, 1)),
                )
                swz_c = lane8 ^ (subwarp & Int32(7))
                for ks in cutlass.range_constexpr(4):
                    cute.autovec_copy(gQ_row[ks, lane8, None], rVec8)
                    cute.autovec_copy(rVec8, sQ_swz[ks, subwarp, swz_c, None])
            elif subwarp < Int32(self.q_smem_rows):
                rVec8.fill(0.0)
                swz_c = lane8 ^ (subwarp & Int32(7))
                for ks in cutlass.range_constexpr(4):
                    cute.autovec_copy(rVec8, sQ_swz[ks, subwarp, swz_c, None])

            rTotalMax0, rTotalMax1 = neg_inf, neg_inf
            rTotalNorm0, rTotalNorm1 = Float32(0.0), Float32(0.0)
            for i in cutlass.range_constexpr(16):
                rTotalAcc0[i] = Float32(0.0)
            if cutlass.const_expr(self.has_hi):
                rTotalMax2, rTotalMax3 = neg_inf, neg_inf
                rTotalNorm2, rTotalNorm3 = Float32(0.0), Float32(0.0)
                for i in cutlass.range_constexpr(16):
                    rTotalAcc1[i] = Float32(0.0)

            cur_sp, cur_cnt, cur_pack = self._find_next_nonempty_split(
                Int32(0), max_vt, req, seq_start, seq_len, row64, warp_id, lane,
                num_kv_rows, max_blocks_per_req, page_size, block_stride_tokens,
                mRoutes, mBlockTable, sSplitPhys, sSplitVLo, sSplitVHi, sSplitPageId,
            )
            if cur_cnt > Int32(0):
                t0 = cur_pack & Int32(7)
                pid0 = sSplitPageId[t0]
                vlo0 = sSplitVLo[t0]
                vhi0 = sSplitVHi[t0]
                self._issue_kv_load(
                    t0, pid0, vlo0, vhi0, tidx, warp_id, subwarp, lane8, kv_head, kv_row_stride,
                    kb_ptr, tx_kv, tma_K, mK_tma, mK, sK, sK_2d, sSplitPhys, thr_qk, async_atom, async_thr_copy,
                )
                self._issue_kv_load(
                    t0, pid0, vlo0, vhi0, tidx, warp_id, subwarp, lane8, kv_head, kv_row_stride,
                    vb_ptr, tx_kv, tma_V, mV_tma, mV, sV, sV_2d, sSplitPhys, thr_qk, async_atom, async_thr_copy,
                )

            while cur_cnt > Int32(0):
                rSplitMax0, rSplitMax1 = Float32(-1.0e20), Float32(-1.0e20)
                if cutlass.const_expr(self.has_hi):
                    rSplitMax2, rSplitMax3 = Float32(-1.0e20), Float32(-1.0e20)
                if tidx < Int32(self.group_size):
                    sNorm[tidx] = Float32(0.0)

                next_sp = Int32(self.NUM_SPLITS)
                next_cnt = Int32(0)
                next_pack = Int32(0)

                ti = Int32(0)
                while ti < cur_cnt:
                    cur_t = (cur_pack >> (ti * Int32(3))) & Int32(7)
                    v_lo = sSplitVLo[cur_t]
                    v_hi = sSplitVHi[cur_t]

                    cute.arch.mbarrier_wait(kb_ptr, k_ph)
                    k_ph = k_ph ^ Int32(1)

                    c0, c1, c2, c3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    if cutlass.const_expr(self.has_hi):
                        d0, d1, d2, d3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    pa0, pa1, pa2, pa3 = _ldm_x4_sync(k_base_row + Uint32((k_col_hi ^ k_r7) * 16))
                    q_swz0 = (hi8 ^ l8) * 16
                    qb0, qb1 = _ldm_x2_sync(q_ldm_row_lo + Uint32(q_swz0))
                    if cutlass.const_expr(self.has_hi):
                        qb2, qb3 = _ldm_x2_sync(q_ldm_row_hi + Uint32(q_swz0))
                    for kb in cutlass.range_constexpr(16):
                        if cutlass.const_expr(kb + 1 < 16):
                            kn = kb + 1
                            kslab = kn >> 2
                            kchunk = ((kn & 3) * 2) + k_col_hi
                            na0, na1, na2, na3 = _ldm_x4_sync(
                                k_base_row + Uint32(kslab * 8192) + Uint32((kchunk ^ k_r7) * 16)
                            )
                            q_chunk_n = ((kn & 3) * 2) + hi8
                            q_off_n = kslab * self.q_smem_rows * 128 + (q_chunk_n ^ l8) * 16
                            nqb0, nqb1 = _ldm_x2_sync(q_ldm_row_lo + Uint32(q_off_n))
                            if cutlass.const_expr(self.has_hi):
                                nqb2, nqb3 = _ldm_x2_sync(q_ldm_row_hi + Uint32(q_off_n))
                        c0, c1, c2, c3 = _mma_m16n8k16_bf16(pa0, pa1, pa2, pa3, qb0, qb1, c0, c1, c2, c3)
                        if cutlass.const_expr(self.has_hi):
                            d0, d1, d2, d3 = _mma_m16n8k16_bf16(pa0, pa1, pa2, pa3, qb2, qb3, d0, d1, d2, d3)
                        if cutlass.const_expr(kb + 1 < 16):
                            pa0, pa1, pa2, pa3 = na0, na1, na2, na3
                            qb0, qb1 = nqb0, nqb1
                            if cutlass.const_expr(self.has_hi):
                                qb2, qb3 = nqb2, nqb3

                    vmask = v_lo if warp_id < Int32(2) else v_hi
                    ok_lo = ((vmask >> Uint32(bit_lo)) & Uint32(1)) != Uint32(0)
                    ok_hi = ((vmask >> Uint32(bit_hi)) & Uint32(1)) != Uint32(0)
                    s0 = _f32_mul(c0, scale_log2) if (ok_lo and h0_ok) else Float32(-1.0e20)
                    s1 = _f32_mul(c1, scale_log2) if (ok_lo and h1_ok) else Float32(-1.0e20)
                    s2 = _f32_mul(c2, scale_log2) if (ok_hi and h0_ok) else Float32(-1.0e20)
                    s3 = _f32_mul(c3, scale_log2) if (ok_hi and h1_ok) else Float32(-1.0e20)
                    m0 = cute.arch.fmax(s0, s2)
                    m1 = cute.arch.fmax(s1, s3)
                    if cutlass.const_expr(self.has_hi):
                        s4 = _f32_mul(d0, scale_log2) if (ok_lo and h2_ok) else Float32(-1.0e20)
                        s5 = _f32_mul(d1, scale_log2) if (ok_lo and h3_ok) else Float32(-1.0e20)
                        s6 = _f32_mul(d2, scale_log2) if (ok_hi and h2_ok) else Float32(-1.0e20)
                        s7 = _f32_mul(d3, scale_log2) if (ok_hi and h3_ok) else Float32(-1.0e20)
                        m2 = cute.arch.fmax(s4, s6)
                        m3 = cute.arch.fmax(s5, s7)
                    for off in cutlass.range_constexpr(3):
                        sh = 4 << off
                        m0 = cute.arch.fmax(m0, cute.arch.shuffle_sync_bfly(m0, offset=sh, mask=-1, mask_and_clamp=31))
                        m1 = cute.arch.fmax(m1, cute.arch.shuffle_sync_bfly(m1, offset=sh, mask=-1, mask_and_clamp=31))
                        if cutlass.const_expr(self.has_hi):
                            m2 = cute.arch.fmax(m2, cute.arch.shuffle_sync_bfly(m2, offset=sh, mask=-1, mask_and_clamp=31))
                            m3 = cute.arch.fmax(m3, cute.arch.shuffle_sync_bfly(m3, offset=sh, mask=-1, mask_and_clamp=31))
                    if g_id == Int32(0):
                        if h0_ok:
                            sRedMax[warp_id, h0] = m0
                        if h1_ok:
                            sRedMax[warp_id, h1] = m1
                        if cutlass.const_expr(self.has_hi):
                            if h2_ok:
                                sRedMax[warp_id, h2] = m2
                            if h3_ok:
                                sRedMax[warp_id, h3] = m3
                    cute.arch.barrier()

                    if ti + Int32(1) < cur_cnt:
                        cute.arch.fence_view_async_shared()
                        nt = (cur_pack >> ((ti + Int32(1)) * Int32(3))) & Int32(7)
                        self._issue_kv_load(
                            nt, sSplitPageId[nt], sSplitVLo[nt], sSplitVHi[nt],
                            tidx, warp_id, subwarp, lane8, kv_head, kv_row_stride,
                            kb_ptr, tx_kv, tma_K, mK_tma, mK, sK, sK_2d, sSplitPhys, thr_qk, async_atom, async_thr_copy,
                        )
                    else:
                        next_sp, next_cnt, next_pack = self._find_next_nonempty_split(
                            cur_sp + Int32(1), max_vt, req, seq_start, seq_len, row64, warp_id, lane,
                            num_kv_rows, max_blocks_per_req, page_size, block_stride_tokens,
                            mRoutes, mBlockTable, sSplitPhys, sSplitVLo, sSplitVHi, sSplitPageId,
                        )
                        if next_cnt > Int32(0):
                            cute.arch.fence_view_async_shared()
                            nt0 = next_pack & Int32(7)
                            self._issue_kv_load(
                                nt0, sSplitPageId[nt0], sSplitVLo[nt0], sSplitVHi[nt0],
                                tidx, warp_id, subwarp, lane8, kv_head, kv_row_stride,
                                kb_ptr, tx_kv, tma_K, mK_tma, mK, sK, sK_2d, sSplitPhys, thr_qk, async_atom, async_thr_copy,
                            )

                    mt0 = (
                        cute.arch.fmax(cute.arch.fmax(sRedMax[0, h0], sRedMax[1, h0]), cute.arch.fmax(sRedMax[2, h0], sRedMax[3, h0]))
                        if h0_ok
                        else Float32(-1.0e20)
                    )
                    mt1 = (
                        cute.arch.fmax(cute.arch.fmax(sRedMax[0, h1], sRedMax[1, h1]), cute.arch.fmax(sRedMax[2, h1], sRedMax[3, h1]))
                        if h1_ok
                        else Float32(-1.0e20)
                    )
                    nm0 = cute.arch.fmax(rSplitMax0, mt0)
                    nm1 = cute.arch.fmax(rSplitMax1, mt1)
                    al0 = cute.math.exp2(_f32_add(rSplitMax0, -nm0), fastmath=True)
                    al1 = cute.math.exp2(_f32_add(rSplitMax1, -nm1), fastmath=True)
                    rSplitMax0, rSplitMax1 = nm0, nm1

                    p0 = cute.math.exp2(_f32_add(s0, -nm0), fastmath=True) if (ok_lo and h0_ok) else Float32(0.0)
                    p1 = cute.math.exp2(_f32_add(s1, -nm1), fastmath=True) if (ok_lo and h1_ok) else Float32(0.0)
                    p2 = cute.math.exp2(_f32_add(s2, -nm0), fastmath=True) if (ok_hi and h0_ok) else Float32(0.0)
                    p3 = cute.math.exp2(_f32_add(s3, -nm1), fastmath=True) if (ok_hi and h1_ok) else Float32(0.0)

                    p0_peer = cute.arch.shuffle_sync_bfly(p0, offset=4, mask=-1, mask_and_clamp=31)
                    p1_peer = cute.arch.shuffle_sync_bfly(p1, offset=4, mask=-1, mask_and_clamp=31)
                    p2_peer = cute.arch.shuffle_sync_bfly(p2, offset=4, mask=-1, mask_and_clamp=31)
                    p3_peer = cute.arch.shuffle_sync_bfly(p3, offset=4, mask=-1, mask_and_clamp=31)
                    if sp_h_lo_ok:
                        sP_u32[sp_h_lo, sp_c_lo] = _pack_bf16x2_rn(
                            p1_peer if is_odd_g else p0, p1 if is_odd_g else p0_peer
                        )
                        sP_u32[sp_h_lo, sp_c_hi] = _pack_bf16x2_rn(
                            p3_peer if is_odd_g else p2, p3 if is_odd_g else p2_peer
                        )
                    p0 = _f32_add(p0, p0_peer)
                    p1 = _f32_add(p1, p1_peer)
                    p2 = _f32_add(p2, p2_peer)
                    p3 = _f32_add(p3, p3_peer)

                    if cutlass.const_expr(self.has_hi):
                        mt2 = (
                            cute.arch.fmax(cute.arch.fmax(sRedMax[0, h2], sRedMax[1, h2]), cute.arch.fmax(sRedMax[2, h2], sRedMax[3, h2]))
                            if h2_ok
                            else Float32(-1.0e20)
                        )
                        mt3 = (
                            cute.arch.fmax(cute.arch.fmax(sRedMax[0, h3], sRedMax[1, h3]), cute.arch.fmax(sRedMax[2, h3], sRedMax[3, h3]))
                            if h3_ok
                            else Float32(-1.0e20)
                        )
                        nm2 = cute.arch.fmax(rSplitMax2, mt2)
                        nm3 = cute.arch.fmax(rSplitMax3, mt3)
                        al2 = cute.math.exp2(_f32_add(rSplitMax2, -nm2), fastmath=True)
                        al3 = cute.math.exp2(_f32_add(rSplitMax3, -nm3), fastmath=True)
                        rSplitMax2, rSplitMax3 = nm2, nm3
                        p4 = cute.math.exp2(_f32_add(s4, -nm2), fastmath=True) if (ok_lo and h2_ok) else Float32(0.0)
                        p5 = cute.math.exp2(_f32_add(s5, -nm3), fastmath=True) if (ok_lo and h3_ok) else Float32(0.0)
                        p6 = cute.math.exp2(_f32_add(s6, -nm2), fastmath=True) if (ok_hi and h2_ok) else Float32(0.0)
                        p7 = cute.math.exp2(_f32_add(s7, -nm3), fastmath=True) if (ok_hi and h3_ok) else Float32(0.0)
                        p4_peer = cute.arch.shuffle_sync_bfly(p4, offset=4, mask=-1, mask_and_clamp=31)
                        p5_peer = cute.arch.shuffle_sync_bfly(p5, offset=4, mask=-1, mask_and_clamp=31)
                        p6_peer = cute.arch.shuffle_sync_bfly(p6, offset=4, mask=-1, mask_and_clamp=31)
                        p7_peer = cute.arch.shuffle_sync_bfly(p7, offset=4, mask=-1, mask_and_clamp=31)
                        if sp_h_hi_ok:
                            sP_u32[sp_h_hi, sp_c_lo] = _pack_bf16x2_rn(
                                p5_peer if is_odd_g else p4, p5 if is_odd_g else p4_peer
                            )
                            sP_u32[sp_h_hi, sp_c_hi] = _pack_bf16x2_rn(
                                p7_peer if is_odd_g else p6, p7 if is_odd_g else p6_peer
                            )
                        p4 = _f32_add(p4, p4_peer)
                        p5 = _f32_add(p5, p5_peer)
                        p6 = _f32_add(p6, p6_peer)
                        p7 = _f32_add(p7, p7_peer)

                    for off in cutlass.range_constexpr(2):
                        sh = 8 << off
                        p0 = _f32_add(p0, cute.arch.shuffle_sync_bfly(p0, offset=sh, mask=-1, mask_and_clamp=31))
                        p2 = _f32_add(p2, cute.arch.shuffle_sync_bfly(p2, offset=sh, mask=-1, mask_and_clamp=31))
                        p1 = _f32_add(p1, cute.arch.shuffle_sync_bfly(p1, offset=sh, mask=-1, mask_and_clamp=31))
                        p3 = _f32_add(p3, cute.arch.shuffle_sync_bfly(p3, offset=sh, mask=-1, mask_and_clamp=31))
                        if cutlass.const_expr(self.has_hi):
                            p4 = _f32_add(p4, cute.arch.shuffle_sync_bfly(p4, offset=sh, mask=-1, mask_and_clamp=31))
                            p6 = _f32_add(p6, cute.arch.shuffle_sync_bfly(p6, offset=sh, mask=-1, mask_and_clamp=31))
                            p5 = _f32_add(p5, cute.arch.shuffle_sync_bfly(p5, offset=sh, mask=-1, mask_and_clamp=31))
                            p7 = _f32_add(p7, cute.arch.shuffle_sync_bfly(p7, offset=sh, mask=-1, mask_and_clamp=31))

                    if g_id == Int32(0):
                        if h0_ok:
                            sRedSum[warp_id, h0] = _f32_add(p0, p2)
                        if h1_ok:
                            sRedSum[warp_id, h1] = _f32_add(p1, p3)
                        if cutlass.const_expr(self.has_hi):
                            if h2_ok:
                                sRedSum[warp_id, h2] = _f32_add(p4, p6)
                            if h3_ok:
                                sRedSum[warp_id, h3] = _f32_add(p5, p7)
                    cute.arch.barrier()

                    if warp_id == Int32(0) and g_id == Int32(0):
                        if h0_ok:
                            st0 = _f32_add(_f32_add(sRedSum[0, h0], sRedSum[1, h0]), _f32_add(sRedSum[2, h0], sRedSum[3, h0]))
                            sNorm[h0] = _f32_fma_uncontracted(sNorm[h0], al0, st0)
                        if h1_ok:
                            st1 = _f32_add(_f32_add(sRedSum[0, h1], sRedSum[1, h1]), _f32_add(sRedSum[2, h1], sRedSum[3, h1]))
                            sNorm[h1] = _f32_fma_uncontracted(sNorm[h1], al1, st1)
                        if cutlass.const_expr(self.has_hi):
                            if h2_ok:
                                st2 = _f32_add(_f32_add(sRedSum[0, h2], sRedSum[1, h2]), _f32_add(sRedSum[2, h2], sRedSum[3, h2]))
                                sNorm[h2] = _f32_fma_uncontracted(sNorm[h2], al2, st2)
                            if h3_ok:
                                st3 = _f32_add(_f32_add(sRedSum[0, h3], sRedSum[1, h3]), _f32_add(sRedSum[2, h3], sRedSum[3, h3]))
                                sNorm[h3] = _f32_fma_uncontracted(sNorm[h3], al3, st3)

                    for kb in cutlass.range_constexpr(4):
                        rP0_lo[kb], rP1_lo[kb] = _ldm_x2_sync(p_ldm_lo + Uint32(kb * 32))
                        if cutlass.const_expr(self.has_hi):
                            rP0_hi[kb], rP1_hi[kb] = _ldm_x2_sync(p_ldm_hi + Uint32(kb * 32))

                    cute.arch.mbarrier_wait(vb_ptr, v_ph)
                    v_ph = v_ph ^ Int32(1)

                    for i in cutlass.range_constexpr(16):
                        o0[i] = Float32(0.0)
                        if cutlass.const_expr(self.has_hi):
                            o1[i] = Float32(0.0)
                    for kb in cutlass.range_constexpr(4):
                        row_off = v_base_row + Uint32(kb * 2048)
                        a00, a01, a02, a03 = _ldm_x4_trans_sync(row_off + swz0)
                        a10, a11, a12, a13 = _ldm_x4_trans_sync(row_off + swz1)
                        a20, a21, a22, a23 = _ldm_x4_trans_sync(row_off + swz2)
                        a30, a31, a32, a33 = _ldm_x4_trans_sync(row_off + swz3)
                        rpl0, rpl1 = rP0_lo[kb], rP1_lo[kb]
                        o0[0], o0[1], o0[2], o0[3] = _mma_m16n8k16_bf16(a00, a01, a02, a03, rpl0, rpl1, o0[0], o0[1], o0[2], o0[3])
                        o0[4], o0[5], o0[6], o0[7] = _mma_m16n8k16_bf16(a10, a11, a12, a13, rpl0, rpl1, o0[4], o0[5], o0[6], o0[7])
                        o0[8], o0[9], o0[10], o0[11] = _mma_m16n8k16_bf16(a20, a21, a22, a23, rpl0, rpl1, o0[8], o0[9], o0[10], o0[11])
                        o0[12], o0[13], o0[14], o0[15] = _mma_m16n8k16_bf16(a30, a31, a32, a33, rpl0, rpl1, o0[12], o0[13], o0[14], o0[15])
                        if cutlass.const_expr(self.has_hi):
                            rph0, rph1 = rP0_hi[kb], rP1_hi[kb]
                            o1[0], o1[1], o1[2], o1[3] = _mma_m16n8k16_bf16(a00, a01, a02, a03, rph0, rph1, o1[0], o1[1], o1[2], o1[3])
                            o1[4], o1[5], o1[6], o1[7] = _mma_m16n8k16_bf16(a10, a11, a12, a13, rph0, rph1, o1[4], o1[5], o1[6], o1[7])
                            o1[8], o1[9], o1[10], o1[11] = _mma_m16n8k16_bf16(a20, a21, a22, a23, rph0, rph1, o1[8], o1[9], o1[10], o1[11])
                            o1[12], o1[13], o1[14], o1[15] = _mma_m16n8k16_bf16(a30, a31, a32, a33, rph0, rph1, o1[12], o1[13], o1[14], o1[15])

                    if ti + Int32(1) < cur_cnt:
                        cute.arch.fence_view_async_shared()
                        cute.arch.barrier()
                        nt = (cur_pack >> ((ti + Int32(1)) * Int32(3))) & Int32(7)
                        self._issue_kv_load(
                            nt, sSplitPageId[nt], sSplitVLo[nt], sSplitVHi[nt],
                            tidx, warp_id, subwarp, lane8, kv_head, kv_row_stride,
                            vb_ptr, tx_kv, tma_V, mV_tma, mV, sV, sV_2d, sSplitPhys, thr_qk, async_atom, async_thr_copy,
                        )

                    if ti == Int32(0):
                        for i in cutlass.range_constexpr(16):
                            rSplitAcc0[i] = o0[i]
                            if cutlass.const_expr(self.has_hi):
                                rSplitAcc1[i] = o1[i]
                    else:
                        for dm in cutlass.range_constexpr(4):
                            rSplitAcc0[dm * 4 + 0] = _f32_fma_uncontracted(rSplitAcc0[dm * 4 + 0], al0, o0[dm * 4 + 0])
                            rSplitAcc0[dm * 4 + 1] = _f32_fma_uncontracted(rSplitAcc0[dm * 4 + 1], al1, o0[dm * 4 + 1])
                            rSplitAcc0[dm * 4 + 2] = _f32_fma_uncontracted(rSplitAcc0[dm * 4 + 2], al0, o0[dm * 4 + 2])
                            rSplitAcc0[dm * 4 + 3] = _f32_fma_uncontracted(rSplitAcc0[dm * 4 + 3], al1, o0[dm * 4 + 3])
                            if cutlass.const_expr(self.has_hi):
                                rSplitAcc1[dm * 4 + 0] = _f32_fma_uncontracted(rSplitAcc1[dm * 4 + 0], al2, o1[dm * 4 + 0])
                                rSplitAcc1[dm * 4 + 1] = _f32_fma_uncontracted(rSplitAcc1[dm * 4 + 1], al3, o1[dm * 4 + 1])
                                rSplitAcc1[dm * 4 + 2] = _f32_fma_uncontracted(rSplitAcc1[dm * 4 + 2], al2, o1[dm * 4 + 2])
                                rSplitAcc1[dm * 4 + 3] = _f32_fma_uncontracted(rSplitAcc1[dm * 4 + 3], al3, o1[dm * 4 + 3])

                    ti += Int32(1)

                if warp_id == Int32(0) and g_id == Int32(0):
                    if h0_ok:
                        sRedMax[0, h0] = rSplitMax0
                    if h1_ok:
                        sRedMax[0, h1] = rSplitMax1
                    if cutlass.const_expr(self.has_hi):
                        if h2_ok:
                            sRedMax[0, h2] = rSplitMax2
                        if h3_ok:
                            sRedMax[0, h3] = rSplitMax3
                cute.arch.fence_view_async_shared()
                cute.arch.barrier()
                if next_cnt > Int32(0):
                    nt0 = next_pack & Int32(7)
                    self._issue_kv_load(
                        nt0, sSplitPageId[nt0], sSplitVLo[nt0], sSplitVHi[nt0],
                        tidx, warp_id, subwarp, lane8, kv_head, kv_row_stride,
                        vb_ptr, tx_kv, tma_V, mV_tma, mV, sV, sV_2d, sSplitPhys, thr_qk, async_atom, async_thr_copy,
                    )
                if tidx < Int32(self.group_size):
                    nv = sNorm[tidx]
                    hv = nv > Float32(0.0)
                    sn = cute.arch.fmax(nv, Float32(1.0e-20))
                    sSplitInv[tidx] = (Float32(1.0) / sn) if hv else Float32(0.0)
                    sSplitLse[tidx] = _f32_add(sRedMax[0, tidx], cute.math.log2(sn, fastmath=True)) if hv else neg_inf
                cute.arch.barrier()

                if h0_ok:
                    pl0 = sSplitLse[h0]
                    if pl0 > neg_inf:
                        inv0 = sSplitInv[h0]
                        ntm0 = cute.arch.fmax(rTotalMax0, pl0)
                        ta0 = cute.math.exp2(_f32_add(rTotalMax0, -ntm0), fastmath=True) if (rTotalMax0 > neg_inf) else Float32(0.0)
                        pb0 = cute.math.exp2(_f32_add(pl0, -ntm0), fastmath=True)
                        rTotalNorm0 = _f32_fma_uncontracted(rTotalNorm0, ta0, pb0)
                        rTotalMax0 = ntm0
                        for dm in cutlass.range_constexpr(4):
                            rTotalAcc0[dm * 4 + 0] = _f32_fma_uncontracted(rTotalAcc0[dm * 4 + 0], ta0, _f32_mul(_f32_mul(rSplitAcc0[dm * 4 + 0], inv0), pb0))
                            rTotalAcc0[dm * 4 + 2] = _f32_fma_uncontracted(rTotalAcc0[dm * 4 + 2], ta0, _f32_mul(_f32_mul(rSplitAcc0[dm * 4 + 2], inv0), pb0))
                if h1_ok:
                    pl1 = sSplitLse[h1]
                    if pl1 > neg_inf:
                        inv1 = sSplitInv[h1]
                        ntm1 = cute.arch.fmax(rTotalMax1, pl1)
                        ta1 = cute.math.exp2(_f32_add(rTotalMax1, -ntm1), fastmath=True) if (rTotalMax1 > neg_inf) else Float32(0.0)
                        pb1 = cute.math.exp2(_f32_add(pl1, -ntm1), fastmath=True)
                        rTotalNorm1 = _f32_fma_uncontracted(rTotalNorm1, ta1, pb1)
                        rTotalMax1 = ntm1
                        for dm in cutlass.range_constexpr(4):
                            rTotalAcc0[dm * 4 + 1] = _f32_fma_uncontracted(rTotalAcc0[dm * 4 + 1], ta1, _f32_mul(_f32_mul(rSplitAcc0[dm * 4 + 1], inv1), pb1))
                            rTotalAcc0[dm * 4 + 3] = _f32_fma_uncontracted(rTotalAcc0[dm * 4 + 3], ta1, _f32_mul(_f32_mul(rSplitAcc0[dm * 4 + 3], inv1), pb1))
                if cutlass.const_expr(self.has_hi):
                    if h2_ok:
                        pl2 = sSplitLse[h2]
                        if pl2 > neg_inf:
                            inv2 = sSplitInv[h2]
                            ntm2 = cute.arch.fmax(rTotalMax2, pl2)
                            ta2 = cute.math.exp2(_f32_add(rTotalMax2, -ntm2), fastmath=True) if (rTotalMax2 > neg_inf) else Float32(0.0)
                            pb2 = cute.math.exp2(_f32_add(pl2, -ntm2), fastmath=True)
                            rTotalNorm2 = _f32_fma_uncontracted(rTotalNorm2, ta2, pb2)
                            rTotalMax2 = ntm2
                            for dm in cutlass.range_constexpr(4):
                                rTotalAcc1[dm * 4 + 0] = _f32_fma_uncontracted(rTotalAcc1[dm * 4 + 0], ta2, _f32_mul(_f32_mul(rSplitAcc1[dm * 4 + 0], inv2), pb2))
                                rTotalAcc1[dm * 4 + 2] = _f32_fma_uncontracted(rTotalAcc1[dm * 4 + 2], ta2, _f32_mul(_f32_mul(rSplitAcc1[dm * 4 + 2], inv2), pb2))
                    if h3_ok:
                        pl3 = sSplitLse[h3]
                        if pl3 > neg_inf:
                            inv3 = sSplitInv[h3]
                            ntm3 = cute.arch.fmax(rTotalMax3, pl3)
                            ta3 = cute.math.exp2(_f32_add(rTotalMax3, -ntm3), fastmath=True) if (rTotalMax3 > neg_inf) else Float32(0.0)
                            pb3 = cute.math.exp2(_f32_add(pl3, -ntm3), fastmath=True)
                            rTotalNorm3 = _f32_fma_uncontracted(rTotalNorm3, ta3, pb3)
                            rTotalMax3 = ntm3
                            for dm in cutlass.range_constexpr(4):
                                rTotalAcc1[dm * 4 + 1] = _f32_fma_uncontracted(rTotalAcc1[dm * 4 + 1], ta3, _f32_mul(_f32_mul(rSplitAcc1[dm * 4 + 1], inv3), pb3))
                                rTotalAcc1[dm * 4 + 3] = _f32_fma_uncontracted(rTotalAcc1[dm * 4 + 3], ta3, _f32_mul(_f32_mul(rSplitAcc1[dm * 4 + 3], inv3), pb3))

                cur_sp = next_sp
                cur_cnt = next_cnt
                cur_pack = next_pack

            sOut = cute.make_tensor(storage.sK.data_ptr(), cute.make_layout((self.group_size, 256), stride=(256, 1)))
            inv_t0 = (Float32(1.0) / rTotalNorm0) if (rTotalNorm0 > Float32(0.0)) else Float32(0.0)
            inv_t1 = (Float32(1.0) / rTotalNorm1) if (rTotalNorm1 > Float32(0.0)) else Float32(0.0)
            if cutlass.const_expr(self.has_hi):
                inv_t2 = (Float32(1.0) / rTotalNorm2) if (rTotalNorm2 > Float32(0.0)) else Float32(0.0)
                inv_t3 = (Float32(1.0) / rTotalNorm3) if (rTotalNorm3 > Float32(0.0)) else Float32(0.0)
            for dm in cutlass.range_constexpr(4):
                d_a = warp_id * Int32(64) + Int32(dm * 16) + g_id
                d_b = d_a + Int32(8)
                if h0_ok:
                    sOut[h0, d_a] = self.element_dtype(_f32_mul(rTotalAcc0[dm * 4 + 0], inv_t0))
                    sOut[h0, d_b] = self.element_dtype(_f32_mul(rTotalAcc0[dm * 4 + 2], inv_t0))
                if h1_ok:
                    sOut[h1, d_a] = self.element_dtype(_f32_mul(rTotalAcc0[dm * 4 + 1], inv_t1))
                    sOut[h1, d_b] = self.element_dtype(_f32_mul(rTotalAcc0[dm * 4 + 3], inv_t1))
                if cutlass.const_expr(self.has_hi):
                    if h2_ok:
                        sOut[h2, d_a] = self.element_dtype(_f32_mul(rTotalAcc1[dm * 4 + 0], inv_t2))
                        sOut[h2, d_b] = self.element_dtype(_f32_mul(rTotalAcc1[dm * 4 + 2], inv_t2))
                    if h3_ok:
                        sOut[h3, d_a] = self.element_dtype(_f32_mul(rTotalAcc1[dm * 4 + 1], inv_t3))
                        sOut[h3, d_b] = self.element_dtype(_f32_mul(rTotalAcc1[dm * 4 + 3], inv_t3))
            cute.arch.barrier()
            if subwarp < Int32(self.group_size):
                s_out_8 = cute.flat_divide(sOut[subwarp, None], (8,))
                if cutlass.const_expr(self.write_ungated):
                    g_out_8 = cute.flat_divide(mOut[row64, first_head + subwarp, None], (8,))
                if cutlass.const_expr(self.fused_gate):
                    g_gate_8 = cute.flat_divide(mGate[row64, first_head + subwarp, None], (8,))
                    g_go_8 = cute.flat_divide(mGatedOut[row64, first_head + subwarp, None], (8,))
                for ks in cutlass.range_constexpr(4):
                    cute.autovec_copy(s_out_8[None, ks * 8 + lane8], rVec8)
                    if cutlass.const_expr(self.write_ungated):
                        cute.autovec_copy(rVec8, g_out_8[None, ks * 8 + lane8])
                    if cutlass.const_expr(self.fused_gate):
                        cute.autovec_copy(g_gate_8[None, ks * 8 + lane8], rGate8)
                        for ke in cutlass.range_constexpr(8):
                            gv = Float32(rGate8[ke])
                            sv = self.element_dtype(
                                Float32(1.0) / (Float32(1.0) + cute.math.exp2(_f32_mul(-gv, log2_e), fastmath=True))
                            )
                            rVec8[ke] = self.element_dtype(_f32_mul(Float32(rVec8[ke]), Float32(sv)))
                        cute.autovec_copy(rVec8, g_go_8[None, ks * 8 + lane8])
            if cutlass.const_expr(self.write_lse):
                if warp_id == Int32(0) and g_id == Int32(0):
                    if h0_ok:
                        mLSE[row64, first_head + h0] = (
                            _f32_mul(_f32_add(rTotalMax0, cute.math.log2(cute.arch.fmax(rTotalNorm0, Float32(1.0e-20)), fastmath=True)), ln2)
                            if (rTotalNorm0 > Float32(0.0))
                            else neg_inf
                        )
                    if h1_ok:
                        mLSE[row64, first_head + h1] = (
                            _f32_mul(_f32_add(rTotalMax1, cute.math.log2(cute.arch.fmax(rTotalNorm1, Float32(1.0e-20)), fastmath=True)), ln2)
                            if (rTotalNorm1 > Float32(0.0))
                            else neg_inf
                        )
                    if cutlass.const_expr(self.has_hi):
                        if h2_ok:
                            mLSE[row64, first_head + h2] = (
                                _f32_mul(_f32_add(rTotalMax2, cute.math.log2(cute.arch.fmax(rTotalNorm2, Float32(1.0e-20)), fastmath=True)), ln2)
                                if (rTotalNorm2 > Float32(0.0))
                                else neg_inf
                            )
                        if h3_ok:
                            mLSE[row64, first_head + h3] = (
                                _f32_mul(_f32_add(rTotalMax3, cute.math.log2(cute.arch.fmax(rTotalNorm3, Float32(1.0e-20)), fastmath=True)), ln2)
                                if (rTotalNorm3 > Float32(0.0))
                                else neg_inf
                            )
            cute.arch.fence_view_async_shared()
            cute.arch.barrier()

            item += grid_x

        cute.arch.barrier()
        if tidx == Int32(0):
            done_prev = _atomic_add_i32(mHetCounters.iterator + Int32(1), Int32(1))
            if done_prev == grid_x - Int32(1):
                _atomic_exch_i32(mHetCounters.iterator, Int32(0))
                _atomic_exch_i32(mHetCounters.iterator + Int32(1), Int32(0))


def compile_qsa_cute_classify(
    group_size: int,
    r_q: int,
    split_mode: bool,
    source_files: tuple[Path, ...],
    num_kv_heads: Optional[int] = None,
):
    device = torch.device("cuda", torch.cuda.current_device())
    hkv = resolve_qsa_num_kv_heads(group_size, num_kv_heads)
    hq = int(group_size) * hkv
    routes = torch.zeros((2, 2052), device=device, dtype=torch.int32)
    t2r = torch.zeros((2,), device=device, dtype=torch.int32)
    plse = torch.empty((8, 2, hq), device=device, dtype=torch.float32)
    wc = torch.zeros((8,), device=device, dtype=torch.int32)
    active_list = torch.zeros((8192,), device=device, dtype=torch.int32)
    het_cnt = torch.zeros((2,), device=device, dtype=torch.int32)
    het_list = torch.zeros((8192,), device=device, dtype=torch.int32)

    op = QsaClassifyBlocksSm100(
        group_size=group_size, r_q=r_q, split_mode=split_mode, num_kv_heads=hkv
    )
    compile_opts = "--opt-level 3 --gpu-arch sm_100a --enable-tvm-ffi"

    def _build():
        return cute.compile(
            op,
            Int32(2),
            Int32(2),
            Int32(0),
            cute.runtime.from_dlpack(routes, assumed_align=4).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(t2r, assumed_align=4).mark_compact_shape_dynamic(mode=0, stride_order=(0,)),
            cute.runtime.from_dlpack(plse, assumed_align=4).mark_compact_shape_dynamic(
                mode=1, stride_order=(0, 1, 2)
            ),
            cute.runtime.from_dlpack(wc, assumed_align=4).mark_compact_shape_dynamic(mode=0, stride_order=(0,)),
            cute.runtime.from_dlpack(active_list, assumed_align=4).mark_compact_shape_dynamic(
                mode=0, stride_order=(0,)
            ),
            cute.runtime.from_dlpack(het_cnt, assumed_align=4).mark_compact_shape_dynamic(mode=0, stride_order=(0,)),
            cute.runtime.from_dlpack(het_list, assumed_align=4).mark_compact_shape_dynamic(mode=0, stride_order=(0,)),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=compile_opts,
        )

    return load_or_compile_cute_aot(
        key_parts=("qwen38_qsa_cute_classify_sm100_v6", hq, hkv, group_size, r_q, split_mode),
        source_files=source_files,
        compile_options=compile_opts,
        cuda_arch="sm_100a",
        enable_tvm_ffi=True,
        build_fn=_build,
    )


def compile_qsa_cute_sparse(
    group_size: int,
    paged_kv: bool,
    write_lse: bool,
    fused_gate: bool,
    write_ungated: bool,
    source_files: tuple[Path, ...],
    num_kv_heads: Optional[int] = None,
):
    device = torch.device("cuda", torch.cuda.current_device())
    hkv = resolve_qsa_num_kv_heads(group_size, num_kv_heads)
    hq = int(group_size) * hkv
    q = torch.empty((2, hq, 256), device=device, dtype=torch.bfloat16)
    kc = torch.empty((2, 64, hkv, 256), device=device, dtype=torch.bfloat16)
    vc = torch.empty((2, 64, hkv, 256), device=device, dtype=torch.bfloat16)
    k, v = kc.view(128, hkv, 256), vc.view(128, hkv, 256)
    k_tma = k.permute(0, 2, 1).unsqueeze(-1)
    v_tma = v.permute(0, 2, 1).unsqueeze(-1)
    routes = torch.zeros((2, 2052), device=device, dtype=torch.int32)
    bt = torch.zeros((2, 4), device=device, dtype=torch.int32)
    starts = torch.zeros((2,), device=device, dtype=torch.int64)
    lens = torch.ones((2,), device=device, dtype=torch.int32)
    t2r = torch.zeros((2,), device=device, dtype=torch.int32)
    out = torch.empty((2, hq, 256), device=device, dtype=torch.bfloat16)
    lse = torch.empty((2, hq), device=device, dtype=torch.float32)
    het_cnt = torch.zeros((2,), device=device, dtype=torch.int32)
    het_list = torch.zeros((8192,), device=device, dtype=torch.int32)

    op = QsaSparseWarpMmaSm100D256(
        group_size=group_size,
        paged_kv=paged_kv,
        num_kv_heads=hkv,
        write_lse=write_lse,
        fused_gate=fused_gate,
        write_ungated=write_ungated,
    )
    compile_opts = "--opt-level 3 --gpu-arch sm_100a --enable-tvm-ffi"

    def _build():
        if paged_kv:
            k_arg = make_qsa_fake_kv_3d(hkv)
            v_arg = make_qsa_fake_kv_3d(hkv)
        else:
            k_arg = cute.runtime.from_dlpack(k, assumed_align=16).mark_compact_shape_dynamic(
                mode=0, stride_order=(0, 1, 2)
            )
            v_arg = cute.runtime.from_dlpack(v, assumed_align=16).mark_compact_shape_dynamic(
                mode=0, stride_order=(0, 1, 2)
            )
        return cute.compile(
            op,
            Int32(2),
            Int64(128),
            Int32(2),
            Int32(4),
            Int32(64),
            Int32(64),
            Int32(1),
            Int32(0),
            cute.runtime.from_dlpack(q, assumed_align=16).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1, 2)),
            cute.runtime.from_dlpack(k_tma, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(v_tma, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            k_arg,
            v_arg,
            cute.runtime.from_dlpack(routes, assumed_align=4).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(bt, assumed_align=4).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(starts, assumed_align=8).mark_compact_shape_dynamic(mode=0, stride_order=(0,)),
            cute.runtime.from_dlpack(lens, assumed_align=4).mark_compact_shape_dynamic(mode=0, stride_order=(0,)),
            cute.runtime.from_dlpack(t2r, assumed_align=4).mark_compact_shape_dynamic(mode=0, stride_order=(0,)),
            cute.runtime.from_dlpack(out, assumed_align=16).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1, 2)),
            cute.runtime.from_dlpack(out, assumed_align=16).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1, 2)),
            cute.runtime.from_dlpack(out, assumed_align=16).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1, 2)),
            cute.runtime.from_dlpack(lse, assumed_align=4).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1)),
            cute.runtime.from_dlpack(het_cnt, assumed_align=4).mark_compact_shape_dynamic(mode=0, stride_order=(0,)),
            cute.runtime.from_dlpack(het_list, assumed_align=4).mark_compact_shape_dynamic(mode=0, stride_order=(0,)),
            Float32(0.0625),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=compile_opts,
        )

    return load_or_compile_cute_aot(
        key_parts=(
            "qwen38_qsa_cute_sparse_wmma_sm100_v3",
            hq,
            hkv,
            group_size,
            paged_kv,
            write_lse,
            fused_gate,
            write_ungated,
            op.ctas_per_sm,
        ),
        source_files=source_files,
        compile_options=compile_opts,
        cuda_arch="sm_100a",
        enable_tvm_ffi=True,
        build_fn=_build,
    )


__all__ = [
    "QsaClassifyBlocksSm100",
    "QsaForwardSm100D256",
    "QsaSparseWarpMmaSm100D256",
    "compile_qsa_cute_classify",
    "compile_qsa_cute_sparse",
]
