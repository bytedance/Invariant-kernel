# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 (B200) CuTe QSA paged-decode kernels (transposed tcgen05 and zero-TMEM warp-MMA)."""

from __future__ import annotations

from typing import Optional

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.typing import Float32, Int32, Int64, Uint32
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils

from ...common.cute_ptx_math import (
    _f32_add,
    _f32_fma_uncontracted,
    _f32_mul,
    _ld_shared_cluster_f32,
    _ld_shared_cluster_v2_f32,
    _ldmatrix_x2,
    _ldmatrix_x4,
    _ldmatrix_x4_trans,
    _mma_m16n8k16_bf16,
    _tcgen05_gemm_zero_init,
)
from ._cute_common import (
    QWEN38_QSA_FWD_NUM_SPLITS,
    QWEN38_QSA_FWD_NUM_TILES,
    QWEN38_QSA_FWD_TOPK,
    _EVICT_FIRST,
)


class QsaDecodeSm100D256:
    """Zero-spill SM100 transposed tcgen05 QSA paged decode (Hq=6, Hkv=1, D=256, page_size=64).

    Computes ``S^T = K[64,256] @ Q[8,256]^T`` and ``O^T = V[256,64] @ P[8,64]^T`` using
    64 TMEM columns (double-buffered ``S`` and ``O`` for overlapped Softmax/PV), decoupled
    K/V TMA pipelines, double-buffered split route metadata, pure-register split
    accumulators, WG0 direct ``sQ`` load, and 1-warp-per-tile contiguous-page TMA fast
    path with exact 0-ULP left-to-right 8-split fold for ``rows <= sm_count``:
    - ``cluster_size=8, use_pdl_split=False`` (``rows <= 8``): parallel-head Cluster-8 DSMEM
      (ranks 0..5 each reduce 1 head across 8 splits in parallel; 0 HBM workspace, 1 launch).
    - ``cluster_size=8, use_pdl_split=True`` (``9 <= rows <= 18``): split-8 + PDL
      ``QsaMergeSplitsSm100`` (avoids 2-wave GPC cluster packing spill at ``B=16``).
    - ``cluster_size=4, use_pdl_split=False`` (``19 <= rows <= 36``): parallel-head Cluster-4
      DSMEM (2 splits/CTA, <=2 heads/rank; 0 HBM workspace, 1 wave).
    - ``cluster_size=2, use_pdl_split=False`` (``37 <= rows <= 72``): parallel-head Cluster-2
      DSMEM (4 splits/CTA, 3 heads/rank; 0 HBM workspace, 1 wave).
    - ``cluster_size=1, use_pdl_split=False`` (``73 <= rows <= sm_count``): single-CTA online
      8-split fold with ``_EVICT_FIRST`` TMA.
    """

    arch = 100
    HEAD_DIM = 256
    PAGE_SIZE = 64
    GROUP_SIZE = 6
    TOPK = QWEN38_QSA_FWD_TOPK
    NUM_SPLITS = QWEN38_QSA_FWD_NUM_SPLITS
    NUM_TILES = QWEN38_QSA_FWD_NUM_TILES

    def __init__(
        self,
        *,
        cluster_size: int = 8,
        use_pdl_split: bool = False,
        evict_kv: bool = False,
        fused_gate: bool = False,
        k_stages: Optional[int] = None,
        v_stages: Optional[int] = None,
        split_mode: Optional[bool] = None,
        group_size: int = 6,
        num_kv_heads: int = 1,
    ):
        if split_mode is not None:
            cluster_size = 8 if split_mode else 1
            evict_kv = not split_mode
        assert cluster_size in (1, 2, 4, 8)
        assert (not use_pdl_split) or cluster_size in (2, 4, 8)
        assert group_size in (6, 8)
        assert num_kv_heads in (1, 2)
        self.group_size = int(group_size)
        self.num_kv_heads = int(num_kv_heads)
        self.num_query_heads = self.group_size * self.num_kv_heads
        self.cluster_size = int(cluster_size)
        self.use_pdl_split = bool(use_pdl_split)
        self.use_cluster = (self.cluster_size > 1) and (not self.use_pdl_split)
        self.splits_per_cta = self.NUM_SPLITS // self.cluster_size
        self.single_split = self.splits_per_cta == 1
        self.split_mode = self.cluster_size > 1
        self.evict_kv = bool(evict_kv)
        self.fused_gate = bool(fused_gate)
        self.element_dtype = cutlass.BFloat16
        self.acc_dtype = Float32
        default_k_stages = 3 if self.cluster_size in (1, 2, 8) else 2
        default_v_stages = 3 if self.cluster_size in (1, 8) else 2
        self.k_stages = int(default_k_stages if k_stages is None else k_stages)
        self.v_stages = int(default_v_stages if v_stages is None else v_stages)
        assert self.k_stages in (1, 2, 3) and self.v_stages in (1, 2, 3)
        self.kv_stages = self.v_stages
        self.split_bufs = 1 if self.single_split else 2
        self.meta_stages = 8
        self.p_stages = 2
        self.s_stages = 2
        self.o_stages = 2
        self.ctrl_stages = self.splits_per_cta
        self.heads_per_rank = (self.group_size + self.cluster_size - 1) // self.cluster_size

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
        mK_flat: cute.Tensor,
        mV_flat: cute.Tensor,
        mRoutes: cute.Tensor,
        mBlockTable: cute.Tensor,
        mTokenToReq: cute.Tensor,
        mGate: cute.Tensor,
        mOut: cute.Tensor,
        mPartOut: cute.Tensor,
        mPartLSE: cute.Tensor,
        softmax_scale: Float32,
        stream,
    ):
        mma_qk = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype,
            OperandMajorMode.K, OperandMajorMode.K,
            self.acc_dtype, tcgen05.CtaGroup.ONE, (64, 8),
        )
        mma_qk_acc = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype,
            OperandMajorMode.K, OperandMajorMode.K,
            self.acc_dtype, tcgen05.CtaGroup.ONE, (64, 8),
        )
        mma_pv = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype,
            OperandMajorMode.MN, OperandMajorMode.K,
            self.acc_dtype, tcgen05.CtaGroup.ONE, (128, 8),
        )
        mma_pv_acc = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype,
            OperandMajorMode.MN, OperandMajorMode.K,
            self.acc_dtype, tcgen05.CtaGroup.ONE, (128, 8),
        )
        mma_pv16 = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype,
            OperandMajorMode.MN, OperandMajorMode.K,
            self.acc_dtype, tcgen05.CtaGroup.ONE, (128, 16),
        )
        tiler_qk = (64, 8, 256)
        tiler_pv = (128, 8, 64)
        sK_layout = sm100_utils.make_smem_layout_a(mma_qk, tiler_qk, self.element_dtype, self.k_stages)
        sQ_layout = sm100_utils.make_smem_layout_b(mma_qk, tiler_qk, self.element_dtype, 1)
        sV_layout = sm100_utils.make_smem_layout_a(mma_pv, tiler_pv, self.element_dtype, self.v_stages * 2)
        sP_layout = sm100_utils.make_smem_layout_b(mma_pv, tiler_pv, self.element_dtype, self.p_stages)

        tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_K, mK_tma = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op, mK_tma_src, cute.select(sK_layout, mode=[0, 1, 2]), tiler_qk, mma_qk, (1, 1, 1, 1),
        )
        tma_V, mV_tma = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op, mV_tma_src, cute.select(sV_layout, mode=[0, 1, 2]), tiler_pv, mma_pv, (1, 1, 1, 1),
        )
        tx_k = cute.size_in_bytes(self.element_dtype, cute.select(sK_layout, mode=[0, 1, 2]))
        tx_v = cute.size_in_bytes(self.element_dtype, cute.select(sV_layout, mode=[0, 1, 2])) * 2
        peer_o_elems = (self.splits_per_cta * self.group_size * 128 * 2) if self.use_cluster else 4
        peer_lse_elems = (self.splits_per_cta * 8) if self.use_cluster else 4

        @cute.struct
        class SharedStorage:
            # Place 1024-byte-aligned MMA buffers first to avoid alignment padding.
            sK: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(sK_layout)], 1024]
            sV: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(sV_layout)], 1024]
            sQ: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(sQ_layout)], 1024]
            sP: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(sP_layout)], 1024]
            ctrl_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.ctrl_stages * 2], 8]
            k_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.k_stages * 2], 8]
            v_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.v_stages * 2], 8]
            tma_k_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.k_stages], 8]
            tma_v_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.v_stages], 8]
            cp_k_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.k_stages], 8]
            cp_v_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.v_stages], 8]
            s_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.s_stages * 2], 8]
            p_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.p_stages * 2], 8]
            o_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.o_stages * 2], 8]
            ta: cute.struct.Align[cute.struct.MemRange[Int32, 1], 16]
            sCtrlCnt: cute.struct.Align[cute.struct.MemRange[Int32, self.ctrl_stages], 16]
            sStageModeK: cute.struct.Align[cute.struct.MemRange[Int32, self.k_stages], 16]
            sStageModeV: cute.struct.Align[cute.struct.MemRange[Int32, self.v_stages], 16]
            sStageValidLo: cute.struct.Align[cute.struct.MemRange[Uint32, self.meta_stages], 16]
            sStageValidHi: cute.struct.Align[cute.struct.MemRange[Uint32, self.meta_stages], 16]
            sSplitPhys: cute.struct.Align[cute.struct.MemRange[Int64, self.split_bufs * 5 * 64], 16]
            sSplitVLo: cute.struct.Align[cute.struct.MemRange[Uint32, self.split_bufs * 5], 16]
            sSplitVHi: cute.struct.Align[cute.struct.MemRange[Uint32, self.split_bufs * 5], 16]
            sSplitPageId: cute.struct.Align[cute.struct.MemRange[Int32, self.split_bufs * 5], 16]
            sS: cute.struct.Align[cute.struct.MemRange[Float32, self.s_stages * 64 * 10], 16]
            sAlpha: cute.struct.Align[cute.struct.MemRange[Float32, self.p_stages * 8], 16]
            sInv: cute.struct.Align[cute.struct.MemRange[Float32, 8], 16]
            sPartLse: cute.struct.Align[cute.struct.MemRange[Float32, 8], 16]
            sPeerLSE: cute.struct.Align[cute.struct.MemRange[Float32, peer_lse_elems], 16]
            sPeerO: cute.struct.Align[cute.struct.MemRange[Float32, peer_o_elems], 16]

        assert SharedStorage.size_in_bytes() <= 227 * 1024
        self.shared_storage = SharedStorage
        self.kernel(
            num_rows, num_kv_rows, num_requests, max_blocks_per_req,
            page_size, block_stride_tokens, kv_row_stride, has_valid_count,
            mQ, mK_tma, mV_tma, mK_flat, mV_flat, mRoutes, mBlockTable, mTokenToReq,
            mGate, mOut, mPartOut, mPartLSE, softmax_scale,
            tma_K, tma_V, mma_qk, mma_qk_acc, mma_pv, mma_pv_acc, mma_pv16,
            sK_layout, sQ_layout, sV_layout, sP_layout,
            tx_k, tx_v,
        ).launch(
            grid=(num_rows * Int32(self.cluster_size), self.num_kv_heads, 1),
            block=(288, 1, 1),
            cluster=(self.cluster_size, 1, 1) if self.use_cluster else (1, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            use_pdl=self.use_pdl_split,
        )

    @cute.jit
    def _resolve_phys_from_tok(
        self,
        req: Int32,
        log_tok: Int32,
        num_kv_rows: Int64,
        max_blocks_per_req: Int32,
        page_size: Int32,
        block_stride_tokens: Int32,
        mBlockTable: cute.Tensor,
    ) -> Int64:
        res = Int64(-1)
        if req >= Int32(0) and log_tok >= Int32(0):
            page_idx = log_tok // page_size
            page_off = log_tok - page_idx * page_size
            if page_idx < max_blocks_per_req:
                phys_block = mBlockTable[req, page_idx]
                if phys_block >= Int32(0):
                    cand = Int64(phys_block) * Int64(block_stride_tokens) + Int64(page_off)
                    if cand >= Int64(0) and cand < num_kv_rows:
                        res = cand
        return res

    @cute.jit
    def _wait_tma_mbar(
        self,
        base_ptr,
        st: Int32,
        ph0: Int32,
        ph1: Int32,
        ph2: Int32,
        n_stages: cutlass.Constexpr[int],
    ):
        if st == Int32(0):
            cute.arch.mbarrier_wait(base_ptr, ph0)
            ph0 = ph0 ^ Int32(1)
        elif st == Int32(1):
            if cutlass.const_expr(n_stages >= 2):
                cute.arch.mbarrier_wait(base_ptr + 1, ph1)
                ph1 = ph1 ^ Int32(1)
        else:
            if cutlass.const_expr(n_stages >= 3):
                cute.arch.mbarrier_wait(base_ptr + 2, ph2)
                ph2 = ph2 ^ Int32(1)
        return ph0, ph1, ph2

    @cute.jit
    def _resolve_tile_1warp(
        self,
        sp_par: Int32,
        t_local: Int32,
        tile_abs: Int32,
        req: Int32,
        row64: Int64,
        llane: Int32,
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
        col0 = tile_abs * Int32(64) + llane
        col1 = col0 + Int32(32)
        lt0 = mRoutes[row64, col0] if (req >= Int32(0) and col0 < Int32(self.TOPK)) else Int32(-1)
        lt1 = mRoutes[row64, col1] if (req >= Int32(0) and col1 < Int32(self.TOPK)) else Int32(-1)
        base0 = cute.arch.shuffle_sync(lt0, 0)
        page_idx0 = (base0 // page_size) if base0 >= Int32(0) else Int32(-1)
        page_off0 = (base0 - page_idx0 * page_size) if base0 >= Int32(0) else Int32(0)
        ok_c = (
            (req >= Int32(0))
            and (base0 >= Int32(0))
            and (num_kv_rows < Int64(0x7FFFFFFF))
            and ((page_off0 + Int32(64)) <= page_size)
            and (lt0 == base0 + llane)
            and (lt1 == base0 + llane + Int32(32))
        )
        all_c = cute.arch.vote_all_sync(ok_c)
        if all_c:
            if llane == Int32(0):
                tma_row = Int32(-1)
                if page_idx0 < max_blocks_per_req:
                    cand_b = mBlockTable[req, page_idx0]
                    if cand_b >= Int32(0):
                        phys0 = Int64(cand_b) * Int64(block_stride_tokens) + Int64(page_off0)
                        if phys0 >= Int64(0) and (phys0 + Int64(63)) < num_kv_rows:
                            tma_row = Int32(phys0)
                if tma_row >= Int32(0):
                    sSplitVLo[sp_par, t_local] = Uint32(0xFFFFFFFF)
                    sSplitVHi[sp_par, t_local] = Uint32(0xFFFFFFFF)
                    sSplitPageId[sp_par, t_local] = tma_row
                else:
                    sSplitVLo[sp_par, t_local] = Uint32(0)
                    sSplitVHi[sp_par, t_local] = Uint32(0)
                    sSplitPageId[sp_par, t_local] = Int32(-2)
        else:
            p0 = self._resolve_phys_from_tok(
                req, lt0, num_kv_rows, max_blocks_per_req, page_size, block_stride_tokens, mBlockTable,
            )
            p1 = self._resolve_phys_from_tok(
                req, lt1, num_kv_rows, max_blocks_per_req, page_size, block_stride_tokens, mBlockTable,
            )
            b0 = Uint32(cute.arch.vote_ballot_sync(p0 >= Int64(0)))
            b1 = Uint32(cute.arch.vote_ballot_sync(p1 >= Int64(0)))
            if (b0 | b1) != Uint32(0):
                sSplitPhys[sp_par, t_local, llane] = p0
                sSplitPhys[sp_par, t_local, llane + Int32(32)] = p1
            if llane == Int32(0):
                sSplitVLo[sp_par, t_local] = b0
                sSplitVHi[sp_par, t_local] = b1
                sSplitPageId[sp_par, t_local] = Int32(-1) if ((b0 | b1) != Uint32(0)) else Int32(-2)

    @cute.jit
    def _store_head_out(
        self,
        row64: Int64,
        head: Int32,
        tidx: Int32,
        acc0: Float32,
        acc1: Float32,
        tnorm: Float32,
        mGate: cute.Tensor,
        mOut: cute.Tensor,
    ):
        inv_t = (Float32(1.0) / tnorm) if (tnorm > Float32(0.0)) else Float32(0.0)
        u0 = self.element_dtype(_f32_mul(acc0, inv_t))
        u1 = self.element_dtype(_f32_mul(acc1, inv_t))
        if cutlass.const_expr(self.fused_gate):
            log2_e = Float32(1.4426950408889634)
            g0 = Float32(mGate[row64, head, tidx])
            g1 = Float32(mGate[row64, head, tidx + Int32(128)])
            s0 = self.element_dtype(Float32(1.0) / (Float32(1.0) + cute.math.exp2(_f32_mul(-g0, log2_e), fastmath=True)))
            s1 = self.element_dtype(Float32(1.0) / (Float32(1.0) + cute.math.exp2(_f32_mul(-g1, log2_e), fastmath=True)))
            mOut[row64, head, tidx] = self.element_dtype(_f32_mul(Float32(u0), Float32(s0)))
            mOut[row64, head, tidx + Int32(128)] = self.element_dtype(_f32_mul(Float32(u1), Float32(s1)))
        else:
            mOut[row64, head, tidx] = u0
            mOut[row64, head, tidx + Int32(128)] = u1

    @cute.kernel
    def kernel(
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
        mK_tma: cute.Tensor,
        mV_tma: cute.Tensor,
        mK_flat: cute.Tensor,
        mV_flat: cute.Tensor,
        mRoutes: cute.Tensor,
        mBlockTable: cute.Tensor,
        mTokenToReq: cute.Tensor,
        mGate: cute.Tensor,
        mOut: cute.Tensor,
        mPartOut: cute.Tensor,
        mPartLSE: cute.Tensor,
        softmax_scale: Float32,
        tma_K,
        tma_V,
        mma_qk: cute.TiledMma,
        mma_qk_acc: cute.TiledMma,
        mma_pv: cute.TiledMma,
        mma_pv_acc: cute.TiledMma,
        mma_pv16: cute.TiledMma,
        sK_layout: cute.ComposedLayout,
        sQ_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        sP_layout: cute.ComposedLayout,
        tx_k: cutlass.Constexpr[int],
        tx_v: cutlass.Constexpr[int],
    ):
        bx, kv_head, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.cluster_size == 1):
            row = bx
            rank = Int32(0)
        else:
            row = bx // Int32(self.cluster_size)
            rank = (
                cute.arch.block_idx_in_cluster()
                if cutlass.const_expr(self.use_cluster)
                else (bx % Int32(self.cluster_size))
            )
        row64 = Int64(row)
        head_base = kv_head * Int32(self.group_size)
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        cv = cute.make_layout((1, 1, 1, 1))
        t1 = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        tw64 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 64)
        tw128 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
        tw160 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 160)

        ctrl_pipe = pipeline.PipelineAsync.create(
            barrier_storage=storage.ctrl_mbar.data_ptr(),
            num_stages=self.ctrl_stages,
            producer_group=tw128,
            consumer_group=tw160 if self.single_split else tw128,
            defer_sync=True,
        )
        k_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.k_mbar.data_ptr(),
            num_stages=self.k_stages,
            producer_group=tw128,
            consumer_group=t1,
            cta_layout_vmnk=cv,
            defer_sync=True,
        )
        v_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.v_mbar.data_ptr(),
            num_stages=self.v_stages,
            producer_group=tw128,
            consumer_group=t1,
            cta_layout_vmnk=cv,
            defer_sync=True,
        )
        s_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.s_mbar.data_ptr(),
            num_stages=self.s_stages,
            producer_group=t1,
            consumer_group=tw128,
            cta_layout_vmnk=cv,
            defer_sync=True,
        )
        p_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.p_mbar.data_ptr(),
            num_stages=self.p_stages,
            producer_group=tw64,
            consumer_group=t1,
            cta_layout_vmnk=cv,
            defer_sync=True,
        )
        o_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.o_mbar.data_ptr(),
            num_stages=self.o_stages,
            producer_group=t1,
            consumer_group=tw128,
            cta_layout_vmnk=cv,
            defer_sync=True,
        )
        if tidx == 0:
            for st in cutlass.range_constexpr(self.k_stages):
                cute.arch.mbarrier_init(storage.tma_k_mbar.data_ptr() + st, 1)
                cute.arch.mbarrier_init(storage.cp_k_mbar.data_ptr() + st, 128)
            for st in cutlass.range_constexpr(self.v_stages):
                cute.arch.mbarrier_init(storage.tma_v_mbar.data_ptr() + st, 1)
                cute.arch.mbarrier_init(storage.cp_v_mbar.data_ptr() + st, 128)

        tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=160)
        wg0_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=128)
        load_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=128)
        q_ready_bar = pipeline.NamedBarrier(barrier_id=4, num_threads=160)

        tmem = utils.TmemAllocator(storage.ta.data_ptr(), barrier_for_retrieve=tmem_bar, allocator_warp_id=0)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if cutlass.const_expr(self.use_pdl_split):
            if tidx == Int32(0):
                cute.arch.griddepcontrol_launch_dependents()

        sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
        sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
        sV = storage.sV.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
        sP = storage.sP.get_tensor(sP_layout.outer, swizzle=sP_layout.inner)
        sS = storage.sS.get_tensor(cute.make_layout((self.s_stages, 64, 10), stride=(640, 10, 1)))
        sAlpha = storage.sAlpha.get_tensor(cute.make_layout((self.p_stages, 8), stride=(8, 1)))
        sInv = storage.sInv.get_tensor(cute.make_layout((8,)))
        sPartLse = storage.sPartLse.get_tensor(cute.make_layout((8,)))
        sCtrlCnt = storage.sCtrlCnt.get_tensor(cute.make_layout((self.ctrl_stages,)))
        sStageModeK = storage.sStageModeK.get_tensor(cute.make_layout((self.k_stages,)))
        sStageModeV = storage.sStageModeV.get_tensor(cute.make_layout((self.v_stages,)))
        sStageValidLo = storage.sStageValidLo.get_tensor(cute.make_layout((self.meta_stages,)))
        sStageValidHi = storage.sStageValidHi.get_tensor(cute.make_layout((self.meta_stages,)))
        sSplitPhys = storage.sSplitPhys.get_tensor(cute.make_layout((self.split_bufs, 5, 64), stride=(320, 64, 1)))
        sSplitVLo = storage.sSplitVLo.get_tensor(cute.make_layout((self.split_bufs, 5), stride=(5, 1)))
        sSplitVHi = storage.sSplitVHi.get_tensor(cute.make_layout((self.split_bufs, 5), stride=(5, 1)))
        sSplitPageId = storage.sSplitPageId.get_tensor(cute.make_layout((self.split_bufs, 5), stride=(5, 1)))
        if cutlass.const_expr(self.use_cluster):
            sPeerLSE = storage.sPeerLSE.get_tensor(cute.make_layout((self.splits_per_cta, 8), stride=(8, 1)))
            sPeerO = storage.sPeerO.get_tensor(
                cute.make_layout(
                    (self.splits_per_cta, self.group_size, 128, 2),
                    stride=(self.group_size * 256, 256, 2, 1),
                )
            )

        # Cyclic split assignment across cluster ranks balances short-context (valid_count < 2051)
        # work across all ranks while DSMEM reduction still folds splits 0..7 in exact 0-ULP order.
        split_stride = Int32(self.cluster_size) if cutlass.const_expr(self.use_cluster) else Int32(1)
        split_begin = rank if cutlass.const_expr(self.use_cluster) else (rank * Int32(self.splits_per_cta))
        split_end = split_begin + Int32(self.splits_per_cta) * split_stride

        thr_qk = mma_qk.get_slice(0)
        thr_pv = mma_pv.get_slice(0)

        if warp_idx >= 4 and warp_idx < 8:
            ltidx = tidx - Int32(128)
            subwarp_id = ltidx >> Int32(3)
            lane8 = ltidx & Int32(7)
            lwarp = ltidx >> Int32(5)
            llane = ltidx & Int32(31)

            async_atom = cute.make_copy_atom(
                cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
                self.element_dtype,
                num_bits_per_copy=128,
            )
            async_thr_copy = cute.make_tiled_copy_tv(
                async_atom, cute.make_layout((8,)), cute.make_layout((8,)),
            ).get_slice(lane8)

            ctrl_st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ctrl_stages)
            k_st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.k_stages)
            v_st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.v_stages)
            meta_idx = Int32(0)
            sp_par = Int32(0)

            req = mTokenToReq[row64]
            if req >= num_requests:
                req = Int32(-1)
            valid_tiles = Int32(self.NUM_TILES)
            if has_valid_count != Int32(0):
                vc = mRoutes[row64, Int32(self.TOPK)]
                if vc < Int32(0):
                    vc = Int32(0)
                if vc > Int32(self.TOPK):
                    vc = Int32(self.TOPK)
                valid_tiles = (vc + Int32(63)) >> Int32(6)
            split_id = split_begin
            while split_id < split_end:
                tile_start = (split_id * Int32(self.NUM_TILES)) // Int32(self.NUM_SPLITS)
                tile_end = ((split_id + Int32(1)) * Int32(self.NUM_TILES)) // Int32(self.NUM_SPLITS)
                if tile_end > valid_tiles:
                    tile_end = valid_tiles
                n_tiles = tile_end - tile_start

                if n_tiles <= Int32(0):
                    if cutlass.const_expr(self.single_split):
                        ctrl_pipe.producer_acquire(ctrl_st)
                        if ltidx == Int32(0):
                            sCtrlCnt[ctrl_st.index] = Int32(0)
                        ctrl_pipe.producer_commit(ctrl_st)
                        ctrl_st.advance()
                    split_id = split_end
                else:
                    if lwarp < n_tiles:
                        self._resolve_tile_1warp(
                            sp_par, lwarp, tile_start + lwarp, req, row64, llane,
                            num_kv_rows, max_blocks_per_req, page_size, block_stride_tokens,
                            mRoutes, mBlockTable, sSplitPhys, sSplitVLo, sSplitVHi, sSplitPageId,
                        )
                    if n_tiles == Int32(5) and lwarp == Int32(0):
                        self._resolve_tile_1warp(
                            sp_par, Int32(4), tile_start + Int32(4), req, row64, llane,
                            num_kv_rows, max_blocks_per_req, page_size, block_stride_tokens,
                            mRoutes, mBlockTable, sSplitPhys, sSplitVLo, sSplitVHi, sSplitPageId,
                        )

                    load_bar.arrive_and_wait()

                    c_tot = Int32(0)
                    t_c = Int32(0)
                    while t_c < n_tiles:
                        if sSplitPageId[sp_par, t_c] != Int32(-2):
                            c_tot = c_tot + Int32(1)
                        t_c += Int32(1)

                    ctrl_pipe.producer_acquire(ctrl_st)
                    if ltidx == Int32(0):
                        sCtrlCnt[ctrl_st.index] = c_tot
                    ctrl_pipe.producer_commit(ctrl_st)
                    ctrl_st.advance()

                    if c_tot > Int32(0):
                        t_i = Int32(0)
                        while t_i < n_tiles:
                            pid = sSplitPageId[sp_par, t_i]
                            if pid != Int32(-2):
                                k_pipe.producer_acquire(k_st)
                                st_k = k_st.index
                                if pid >= Int32(0):
                                    if lwarp == Int32(0):
                                        bk = storage.tma_k_mbar.data_ptr() + st_k
                                        if llane == Int32(0):
                                            sStageModeK[st_k] = Int32(1)
                                            sStageValidLo[meta_idx] = sSplitVLo[sp_par, t_i]
                                            sStageValidHi[meta_idx] = sSplitVHi[sp_par, t_i]
                                            cute.arch.mbarrier_arrive_and_expect_tx(bk, tx_k)
                                        cute.arch.sync_warp()
                                        mK_off = cute.domain_offset((pid, 0, 0, 0), mK_tma)
                                        gK_i = cute.local_tile(mK_off[None, None, kv_head, 0], (64, 256), (0, 0))
                                        tKs_i, tKg_i = cpasync.tma_partition(
                                            tma_K, 0, cute.make_layout(1),
                                            cute.group_modes(sK, 0, 3), cute.group_modes(thr_qk.partition_A(gK_i), 0, 3),
                                        )
                                        if cutlass.const_expr(self.evict_kv):
                                            cute.copy(
                                                tma_K, tKg_i, tKs_i[None, st_k],
                                                tma_bar_ptr=bk, cache_policy=Int64(_EVICT_FIRST),
                                            )
                                        else:
                                            cute.copy(
                                                tma_K, tKg_i, tKs_i[None, st_k],
                                                tma_bar_ptr=bk,
                                            )
                                else:
                                    if ltidx == Int32(0):
                                        sStageModeK[st_k] = Int32(0)
                                        sStageValidLo[meta_idx] = sSplitVLo[sp_par, t_i]
                                        sStageValidHi[meta_idx] = sSplitVHi[sp_par, t_i]
                                    sK_2d = cute.composition(sK[None, 0, None, st_k], cute.make_layout((64, 256)))
                                    for rp in cutlass.range_constexpr(4):
                                        k_slot = rp * Int32(16) + subwarp_id
                                        phys = sSplitPhys[sp_par, t_i, k_slot]
                                        tile_sK = cute.flat_divide(sK_2d[k_slot, None], (64,))
                                        if phys >= Int64(0):
                                            tile_gK = cute.flat_divide(mK_flat[phys * Int64(kv_row_stride), kv_head, None], (64,))
                                            for g in cutlass.range_constexpr(4):
                                                cute.copy(async_atom, async_thr_copy.partition_S(tile_gK[None, g]), async_thr_copy.partition_D(tile_sK[None, g]))
                                        else:
                                            for g in cutlass.range_constexpr(4):
                                                cute.flat_divide(tile_sK[None, g], (8,))[None, lane8].fill(0.0)
                                    cute.arch.fence_view_async_shared()
                                    cute.arch.cp_async_mbarrier_arrive_noinc(storage.cp_k_mbar.data_ptr() + st_k)
                                k_pipe.producer_commit(k_st)
                                k_st.advance()
                                meta_idx = (meta_idx + Int32(1)) & Int32(7)

                                v_pipe.producer_acquire(v_st)
                                st_v = v_st.index
                                if pid >= Int32(0):
                                    if lwarp == Int32(0):
                                        bv = storage.tma_v_mbar.data_ptr() + st_v
                                        if llane == Int32(0):
                                            sStageModeV[st_v] = Int32(1)
                                            cute.arch.mbarrier_arrive_and_expect_tx(bv, tx_v)
                                        cute.arch.sync_warp()
                                        mV_off = cute.domain_offset((0, pid, 0, 0), mV_tma)
                                        gV_i = cute.local_tile(mV_off[None, None, kv_head, 0], (128, 64), (None, 0))
                                        tVs_i, tVg_i = cpasync.tma_partition(
                                            tma_V, 0, cute.make_layout(1),
                                            cute.group_modes(sV, 0, 3), cute.group_modes(thr_pv.partition_A(gV_i), 0, 3),
                                        )
                                        if cutlass.const_expr(self.evict_kv):
                                            cute.copy(
                                                tma_V, tVg_i[None, 0], tVs_i[None, st_v * Int32(2)],
                                                tma_bar_ptr=bv, cache_policy=Int64(_EVICT_FIRST),
                                            )
                                            cute.copy(
                                                tma_V, tVg_i[None, 1], tVs_i[None, st_v * Int32(2) + Int32(1)],
                                                tma_bar_ptr=bv, cache_policy=Int64(_EVICT_FIRST),
                                            )
                                        else:
                                            cute.copy(
                                                tma_V, tVg_i[None, 0], tVs_i[None, st_v * Int32(2)],
                                                tma_bar_ptr=bv,
                                            )
                                            cute.copy(
                                                tma_V, tVg_i[None, 1], tVs_i[None, st_v * Int32(2) + Int32(1)],
                                                tma_bar_ptr=bv,
                                            )
                                else:
                                    if ltidx == Int32(0):
                                        sStageModeV[st_v] = Int32(0)
                                    sV0_2d = cute.composition(sV[None, 0, None, st_v * Int32(2)], cute.make_layout((128, 64)))
                                    sV1_2d = cute.composition(sV[None, 0, None, st_v * Int32(2) + Int32(1)], cute.make_layout((128, 64)))
                                    for rp in cutlass.range_constexpr(4):
                                        k_slot = rp * Int32(16) + subwarp_id
                                        phys = sSplitPhys[sp_par, t_i, k_slot]
                                        tile_sV0 = cute.flat_divide(sV0_2d[None, k_slot], (64,))
                                        tile_sV1 = cute.flat_divide(sV1_2d[None, k_slot], (64,))
                                        if phys >= Int64(0):
                                            tile_gV = cute.flat_divide(mV_flat[phys * Int64(kv_row_stride), kv_head, None], (64,))
                                            cute.copy(async_atom, async_thr_copy.partition_S(tile_gV[None, 0]), async_thr_copy.partition_D(tile_sV0[None, 0]))
                                            cute.copy(async_atom, async_thr_copy.partition_S(tile_gV[None, 1]), async_thr_copy.partition_D(tile_sV0[None, 1]))
                                            cute.copy(async_atom, async_thr_copy.partition_S(tile_gV[None, 2]), async_thr_copy.partition_D(tile_sV1[None, 0]))
                                            cute.copy(async_atom, async_thr_copy.partition_S(tile_gV[None, 3]), async_thr_copy.partition_D(tile_sV1[None, 1]))
                                        else:
                                            cute.flat_divide(tile_sV0[None, 0], (8,))[None, lane8].fill(0.0)
                                            cute.flat_divide(tile_sV0[None, 1], (8,))[None, lane8].fill(0.0)
                                            cute.flat_divide(tile_sV1[None, 0], (8,))[None, lane8].fill(0.0)
                                            cute.flat_divide(tile_sV1[None, 1], (8,))[None, lane8].fill(0.0)
                                    cute.arch.fence_view_async_shared()
                                    cute.arch.cp_async_mbarrier_arrive_noinc(storage.cp_v_mbar.data_ptr() + st_v)
                                v_pipe.producer_commit(v_st)
                                v_st.advance()
                            t_i += Int32(1)
                    if cutlass.const_expr(self.split_bufs == 2):
                        sp_par = sp_par ^ Int32(1)
                    split_id += split_stride

            if cutlass.const_expr(not self.single_split):
                k_pipe.producer_acquire(k_st)
                if ltidx == Int32(0):
                    sStageModeK[k_st.index] = Int32(-1)
                k_pipe.producer_commit(k_st)
                k_st.advance()

            if cutlass.const_expr(self.use_cluster):
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
                cute.arch.cluster_arrive_relaxed()
                cute.arch.cluster_wait()

        elif warp_idx == 8:
            mma_qk.set(tcgen05.Field.ACCUMULATE, False)
            mma_qk_acc.set(tcgen05.Field.ACCUMULATE, True)
            mma_pv.set(tcgen05.Field.ACCUMULATE, False)
            mma_pv_acc.set(tcgen05.Field.ACCUMULATE, True)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tStS_l = thr_qk.make_fragment_C(thr_qk.partition_shape_C((64, 8))).layout
            tOtO_l = thr_pv.make_fragment_C(thr_pv.partition_shape_C((128, 8))).layout
            tStS0 = cute.make_tensor(tmem_ptr, tStS_l)
            tStS1 = cute.make_tensor(tmem_ptr + 8, tStS_l)
            tOm0_0 = cute.make_tensor(tmem_ptr + 16, tOtO_l)
            tOm1_0 = cute.make_tensor(tmem_ptr + 24, tOtO_l)
            tOm0_1 = cute.make_tensor(tmem_ptr + 32, tOtO_l)
            tOm1_1 = cute.make_tensor(tmem_ptr + 40, tOtO_l)
            tSrK = thr_qk.make_fragment_A(sK)
            tSrQ = thr_qk.make_fragment_B(sQ)[None, None, None, 0]
            tOrV = thr_pv.make_fragment_A(sV)
            tOrP = thr_pv.make_fragment_B(sP)

            q_ready_bar.arrive_and_wait()

            ctrl_st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ctrl_stages)
            kv_k_st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.k_stages)
            kv_v_st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.v_stages)
            s_st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.s_stages)
            p_st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.p_stages)
            o_st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.o_stages)
            k_ph0, k_ph1, k_ph2 = Int32(0), Int32(0), Int32(0)
            v_ph0, v_ph1, v_ph2 = Int32(0), Int32(0), Int32(0)
            ck_ph0, ck_ph1, ck_ph2 = Int32(0), Int32(0), Int32(0)
            cv_ph0, cv_ph1, cv_ph2 = Int32(0), Int32(0), Int32(0)

            if cutlass.const_expr(self.single_split):
                ctrl_pipe.consumer_wait(ctrl_st)
                cnt = sCtrlCnt[ctrl_st.index]
                ctrl_pipe.consumer_release(ctrl_st)
                ctrl_st.advance()

                if cnt > Int32(0):
                    k_pipe.consumer_wait(kv_k_st)
                    st0 = kv_k_st.index
                    if sStageModeK[st0] > Int32(0):
                        k_ph0, k_ph1, k_ph2 = self._wait_tma_mbar(storage.tma_k_mbar.data_ptr(), st0, k_ph0, k_ph1, k_ph2, self.k_stages)
                    else:
                        ck_ph0, ck_ph1, ck_ph2 = self._wait_tma_mbar(storage.cp_k_mbar.data_ptr(), st0, ck_ph0, ck_ph1, ck_ph2, self.k_stages)
                    s_pipe.producer_acquire(s_st)
                    if s_st.index == Int32(0):
                        _tcgen05_gemm_zero_init(mma_qk, mma_qk_acc, tStS0, tSrK[None, None, None, st0], tSrQ)
                    else:
                        _tcgen05_gemm_zero_init(mma_qk, mma_qk_acc, tStS1, tSrK[None, None, None, st0], tSrQ)
                    s_pipe.producer_commit(s_st)
                    s_st.advance()
                    k_pipe.consumer_release(kv_k_st)
                    kv_k_st.advance()

                    if cnt > Int32(1):
                        k_pipe.consumer_wait(kv_k_st)
                        st1 = kv_k_st.index
                        if sStageModeK[st1] > Int32(0):
                            k_ph0, k_ph1, k_ph2 = self._wait_tma_mbar(storage.tma_k_mbar.data_ptr(), st1, k_ph0, k_ph1, k_ph2, self.k_stages)
                        else:
                            ck_ph0, ck_ph1, ck_ph2 = self._wait_tma_mbar(storage.cp_k_mbar.data_ptr(), st1, ck_ph0, ck_ph1, ck_ph2, self.k_stages)
                        s_pipe.producer_acquire(s_st)
                        if s_st.index == Int32(0):
                            _tcgen05_gemm_zero_init(mma_qk, mma_qk_acc, tStS0, tSrK[None, None, None, st1], tSrQ)
                        else:
                            _tcgen05_gemm_zero_init(mma_qk, mma_qk_acc, tStS1, tSrK[None, None, None, st1], tSrQ)
                        s_pipe.producer_commit(s_st)
                        s_st.advance()
                        k_pipe.consumer_release(kv_k_st)
                        kv_k_st.advance()

                    t = Int32(0)
                    while t < cnt:
                        p_pipe.consumer_wait(p_st)
                        v_pipe.consumer_wait(kv_v_st)
                        stv = kv_v_st.index
                        if sStageModeV[stv] > Int32(0):
                            v_ph0, v_ph1, v_ph2 = self._wait_tma_mbar(storage.tma_v_mbar.data_ptr(), stv, v_ph0, v_ph1, v_ph2, self.v_stages)
                        else:
                            cv_ph0, cv_ph1, cv_ph2 = self._wait_tma_mbar(storage.cp_v_mbar.data_ptr(), stv, cv_ph0, cv_ph1, cv_ph2, self.v_stages)
                        o_pipe.producer_acquire(o_st)
                        if o_st.index == Int32(0):
                            _tcgen05_gemm_zero_init(mma_pv, mma_pv_acc, tOm0_0, tOrV[None, None, None, stv * Int32(2)], tOrP[None, None, None, p_st.index])
                            _tcgen05_gemm_zero_init(mma_pv, mma_pv_acc, tOm1_0, tOrV[None, None, None, stv * Int32(2) + Int32(1)], tOrP[None, None, None, p_st.index])
                        else:
                            _tcgen05_gemm_zero_init(mma_pv, mma_pv_acc, tOm0_1, tOrV[None, None, None, stv * Int32(2)], tOrP[None, None, None, p_st.index])
                            _tcgen05_gemm_zero_init(mma_pv, mma_pv_acc, tOm1_1, tOrV[None, None, None, stv * Int32(2) + Int32(1)], tOrP[None, None, None, p_st.index])
                        o_pipe.producer_commit(o_st)
                        o_st.advance()
                        p_pipe.consumer_release(p_st)
                        p_st.advance()
                        v_pipe.consumer_release(kv_v_st)
                        kv_v_st.advance()

                        if t + Int32(2) < cnt:
                            k_pipe.consumer_wait(kv_k_st)
                            stn = kv_k_st.index
                            if sStageModeK[stn] > Int32(0):
                                k_ph0, k_ph1, k_ph2 = self._wait_tma_mbar(storage.tma_k_mbar.data_ptr(), stn, k_ph0, k_ph1, k_ph2, self.k_stages)
                            else:
                                ck_ph0, ck_ph1, ck_ph2 = self._wait_tma_mbar(storage.cp_k_mbar.data_ptr(), stn, ck_ph0, ck_ph1, ck_ph2, self.k_stages)
                            s_pipe.producer_acquire(s_st)
                            if s_st.index == Int32(0):
                                _tcgen05_gemm_zero_init(mma_qk, mma_qk_acc, tStS0, tSrK[None, None, None, stn], tSrQ)
                            else:
                                _tcgen05_gemm_zero_init(mma_qk, mma_qk_acc, tStS1, tSrK[None, None, None, stn], tSrQ)
                            s_pipe.producer_commit(s_st)
                            s_st.advance()
                            k_pipe.consumer_release(kv_k_st)
                            kv_k_st.advance()
                        t += Int32(1)
            else:
                k_pipe.consumer_wait(kv_k_st)
                st0 = kv_k_st.index
                mode0 = sStageModeK[st0]
                if mode0 < Int32(0):
                    k_pipe.consumer_release(kv_k_st)
                else:
                    if mode0 > Int32(0):
                        k_ph0, k_ph1, k_ph2 = self._wait_tma_mbar(storage.tma_k_mbar.data_ptr(), st0, k_ph0, k_ph1, k_ph2, self.k_stages)
                    else:
                        ck_ph0, ck_ph1, ck_ph2 = self._wait_tma_mbar(storage.cp_k_mbar.data_ptr(), st0, ck_ph0, ck_ph1, ck_ph2, self.k_stages)
                    s_pipe.producer_acquire(s_st)
                    if s_st.index == Int32(0):
                        _tcgen05_gemm_zero_init(mma_qk, mma_qk_acc, tStS0, tSrK[None, None, None, st0], tSrQ)
                    else:
                        _tcgen05_gemm_zero_init(mma_qk, mma_qk_acc, tStS1, tSrK[None, None, None, st0], tSrQ)
                    s_pipe.producer_commit(s_st)
                    s_st.advance()
                    k_pipe.consumer_release(kv_k_st)
                    kv_k_st.advance()

                    k_pipe.consumer_wait(kv_k_st)
                    st1 = kv_k_st.index
                    mode_next = sStageModeK[st1]
                    if mode_next >= Int32(0):
                        if mode_next > Int32(0):
                            k_ph0, k_ph1, k_ph2 = self._wait_tma_mbar(storage.tma_k_mbar.data_ptr(), st1, k_ph0, k_ph1, k_ph2, self.k_stages)
                        else:
                            ck_ph0, ck_ph1, ck_ph2 = self._wait_tma_mbar(storage.cp_k_mbar.data_ptr(), st1, ck_ph0, ck_ph1, ck_ph2, self.k_stages)
                        s_pipe.producer_acquire(s_st)
                        if s_st.index == Int32(0):
                            _tcgen05_gemm_zero_init(mma_qk, mma_qk_acc, tStS0, tSrK[None, None, None, st1], tSrQ)
                        else:
                            _tcgen05_gemm_zero_init(mma_qk, mma_qk_acc, tStS1, tSrK[None, None, None, st1], tSrQ)
                        s_pipe.producer_commit(s_st)
                        s_st.advance()
                        k_pipe.consumer_release(kv_k_st)
                        kv_k_st.advance()

                    running = True
                    while running:
                        p_pipe.consumer_wait(p_st)
                        v_pipe.consumer_wait(kv_v_st)
                        stv = kv_v_st.index
                        if sStageModeV[stv] > Int32(0):
                            v_ph0, v_ph1, v_ph2 = self._wait_tma_mbar(storage.tma_v_mbar.data_ptr(), stv, v_ph0, v_ph1, v_ph2, self.v_stages)
                        else:
                            cv_ph0, cv_ph1, cv_ph2 = self._wait_tma_mbar(storage.cp_v_mbar.data_ptr(), stv, cv_ph0, cv_ph1, cv_ph2, self.v_stages)
                        o_pipe.producer_acquire(o_st)
                        if o_st.index == Int32(0):
                            _tcgen05_gemm_zero_init(mma_pv, mma_pv_acc, tOm0_0, tOrV[None, None, None, stv * Int32(2)], tOrP[None, None, None, p_st.index])
                            _tcgen05_gemm_zero_init(mma_pv, mma_pv_acc, tOm1_0, tOrV[None, None, None, stv * Int32(2) + Int32(1)], tOrP[None, None, None, p_st.index])
                        else:
                            _tcgen05_gemm_zero_init(mma_pv, mma_pv_acc, tOm0_1, tOrV[None, None, None, stv * Int32(2)], tOrP[None, None, None, p_st.index])
                            _tcgen05_gemm_zero_init(mma_pv, mma_pv_acc, tOm1_1, tOrV[None, None, None, stv * Int32(2) + Int32(1)], tOrP[None, None, None, p_st.index])
                        o_pipe.producer_commit(o_st)
                        o_st.advance()
                        p_pipe.consumer_release(p_st)
                        p_st.advance()
                        v_pipe.consumer_release(kv_v_st)
                        kv_v_st.advance()

                        if mode_next < Int32(0):
                            k_pipe.consumer_release(kv_k_st)
                            running = False
                        else:
                            k_pipe.consumer_wait(kv_k_st)
                            stn = kv_k_st.index
                            mode_next = sStageModeK[stn]
                            if mode_next >= Int32(0):
                                if mode_next > Int32(0):
                                    k_ph0, k_ph1, k_ph2 = self._wait_tma_mbar(storage.tma_k_mbar.data_ptr(), stn, k_ph0, k_ph1, k_ph2, self.k_stages)
                                else:
                                    ck_ph0, ck_ph1, ck_ph2 = self._wait_tma_mbar(storage.cp_k_mbar.data_ptr(), stn, ck_ph0, ck_ph1, ck_ph2, self.k_stages)
                                s_pipe.producer_acquire(s_st)
                                if s_st.index == Int32(0):
                                    _tcgen05_gemm_zero_init(mma_qk, mma_qk_acc, tStS0, tSrK[None, None, None, stn], tSrQ)
                                else:
                                    _tcgen05_gemm_zero_init(mma_qk, mma_qk_acc, tStS1, tSrK[None, None, None, stn], tSrQ)
                                s_pipe.producer_commit(s_st)
                                s_st.advance()
                                k_pipe.consumer_release(kv_k_st)
                                kv_k_st.advance()

            if cutlass.const_expr(self.use_cluster):
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
                cute.arch.cluster_arrive_relaxed()
                cute.arch.cluster_wait()

        else:
            if warp_idx == 0:
                tmem.allocate(64)

            subwarp_q = tidx >> Int32(3)
            lane8_q = tidx & Int32(7)
            async_q_atom = cute.make_copy_atom(
                cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
                self.element_dtype,
                num_bits_per_copy=128,
            )
            async_q_copy = cute.make_tiled_copy_tv(
                async_q_atom, cute.make_layout((8,)), cute.make_layout((8,)),
            ).get_slice(lane8_q)
            sQ_2d = cute.composition(sQ[None, 0, None, 0], cute.make_layout((8, 256)))
            if subwarp_q < Int32(self.group_size):
                tile_sQ = cute.flat_divide(sQ_2d[subwarp_q, None], (64,))
                tile_gQ = cute.flat_divide(mQ[row64, head_base + subwarp_q, None], (64,))
                for g in cutlass.range_constexpr(4):
                    cute.copy(async_q_atom, async_q_copy.partition_S(tile_gQ[None, g]), async_q_copy.partition_D(tile_sQ[None, g]))
            elif subwarp_q < Int32(8):
                tile_sQ = cute.flat_divide(sQ_2d[subwarp_q, None], (64,))
                for g in cutlass.range_constexpr(4):
                    cute.flat_divide(tile_sQ[None, g], (8,))[None, lane8_q].fill(0.0)
            cute.arch.cp_async_commit_group()

            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            cute.arch.cp_async_wait_group(0)
            cute.arch.fence_view_async_shared()
            q_ready_bar.arrive_and_wait()

            tStS_l = thr_qk.make_fragment_C(thr_qk.partition_shape_C((64, 8))).layout
            tS_sub0 = cute.make_tensor(tmem_ptr, tStS_l)[(None, None), 0, 0]
            tS_sub1 = cute.make_tensor(tmem_ptr + 8, tStS_l)[(None, None), 0, 0]
            ld_atom_s = cute.make_copy_atom(tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(1)), Float32)
            thr_ld_s0 = tcgen05.make_tmem_copy(ld_atom_s, tS_sub0).get_slice(tidx)
            thr_ld_s1 = tcgen05.make_tmem_copy(ld_atom_s, tS_sub1).get_slice(tidx)
            tScS_r = thr_ld_s0.partition_D(thr_qk.partition_C(cute.make_identity_tensor((64, 8)))[(None, None), 0, 0])
            rS = cute.make_rmem_tensor(tScS_r.shape, Float32)

            thr_pv16 = mma_pv16.get_slice(0)
            tO16_layout = thr_pv16.make_fragment_C(thr_pv16.partition_shape_C((128, 16))).layout
            tO_all0 = cute.make_tensor(tmem_ptr + 16, tO16_layout)[(None, None), 0, 0]
            tO_all1 = cute.make_tensor(tmem_ptr + 32, tO16_layout)[(None, None), 0, 0]
            ld_atom_o16 = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(16)), Float32)
            thr_ld_o = tcgen05.make_tmem_copy(ld_atom_o16, tO_all0).get_slice(tidx)
            tOgO0 = thr_ld_o.partition_S(tO_all0)
            tOgO1 = thr_ld_o.partition_S(tO_all1)
            rO = cute.make_rmem_tensor(
                thr_ld_o.partition_D(thr_pv16.partition_C(cute.make_identity_tensor((128, 16)))[(None, None), 0, 0]).shape,
                Float32,
            )

            rSplitAcc = cute.make_rmem_tensor((2 * self.group_size,), Float32)
            neg_inf = Float32(-float("inf"))
            log2_e = Float32(1.4426950408889634)
            scale_log2 = _f32_mul(softmax_scale, log2_e)

            if cutlass.const_expr(self.cluster_size == 1):
                rTotalAcc = cute.make_rmem_tensor((2 * self.group_size,), Float32)
                rTotalMax = cute.make_rmem_tensor((self.group_size,), Float32)
                rTotalNorm = cute.make_rmem_tensor((self.group_size,), Float32)
                for h in cutlass.range_constexpr(self.group_size):
                    rTotalMax[h] = neg_inf
                    rTotalNorm[h] = Float32(0.0)
                for i in cutlass.range_constexpr(2 * self.group_size):
                    rTotalAcc[i] = Float32(0.0)

            ctrl_st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ctrl_stages)
            s_st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.s_stages)
            p_st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.p_stages)
            o_st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.o_stages)
            kv_meta_idx = Int32(0)

            sm_h = tidx >> Int32(3)
            sm_c = tidx & Int32(7)

            valid_tiles_wg0 = Int32(self.NUM_TILES)
            if cutlass.const_expr(not self.single_split):
                if has_valid_count != Int32(0):
                    vc_w = mRoutes[row64, Int32(self.TOPK)]
                    if vc_w < Int32(0):
                        vc_w = Int32(0)
                    if vc_w > Int32(self.TOPK):
                        vc_w = Int32(self.TOPK)
                    valid_tiles_wg0 = (vc_w + Int32(63)) >> Int32(6)
                if cutlass.const_expr(self.use_cluster):
                    if tidx < Int32(self.group_size):
                        for sp_z in cutlass.range_constexpr(self.splits_per_cta):
                            sPeerLSE[sp_z, tidx] = neg_inf

            w_iter = Int32(0)
            while w_iter < Int32(self.splits_per_cta):
                cur_split = split_begin + w_iter * split_stride
                cur_tile_start = (cur_split * Int32(self.NUM_TILES)) // Int32(self.NUM_SPLITS)
                skip_rest = (not self.single_split) and (cur_tile_start >= valid_tiles_wg0)
                if skip_rest:
                    if cutlass.const_expr(self.use_pdl_split):
                        while w_iter < Int32(self.splits_per_cta):
                            if tidx < Int32(self.group_size):
                                mPartLSE[split_begin + w_iter * split_stride, row64, head_base + tidx] = neg_inf
                            w_iter += Int32(1)
                    else:
                        w_iter = Int32(self.splits_per_cta)
                else:
                    ctrl_pipe.consumer_wait(ctrl_st)
                    cnt = sCtrlCnt[ctrl_st.index]
                    ctrl_pipe.consumer_release(ctrl_st)
                    ctrl_st.advance()

                    if cnt == Int32(0):
                        if cutlass.const_expr(self.use_pdl_split):
                            if tidx < Int32(self.group_size):
                                mPartLSE[cur_split, row64, head_base + tidx] = neg_inf
                        elif cutlass.const_expr(self.use_cluster):
                            if tidx < Int32(self.group_size):
                                sPeerLSE[w_iter, tidx] = neg_inf
                    else:
                        max_val = Float32(-1.0e20)
                        norm_val = Float32(0.0)
                        prev_p_slot = Int32(0)
                        t = Int32(0)
                        while t < cnt:
                            s_pipe.consumer_wait(s_st)
                            cur_s_slot = s_st.index
                            v_lo = sStageValidLo[kv_meta_idx]
                            v_hi = sStageValidHi[kv_meta_idx]
                            if cur_s_slot == Int32(0):
                                cute.copy(thr_ld_s0, thr_ld_s0.partition_S(tS_sub0), rS)
                            else:
                                cute.copy(thr_ld_s1, thr_ld_s1.partition_S(tS_sub1), rS)
                            cute.arch.fence_view_async_tmem_load()
                            s_pipe.consumer_release(s_st)
                            s_st.advance()
                            for i in cutlass.range_constexpr(cute.size(rS)):
                                coord = tScS_r[i]
                                sS[cur_s_slot, coord[0], coord[1]] = rS[i]
                            wg0_bar.arrive_and_wait()

                            cur_p_slot = p_st.index
                            if tidx < Int32(64):
                                p_pipe.producer_acquire(p_st)
                                p_slot = p_st.index
                                vals = cute.make_rmem_tensor((8,), Float32)
                                vmask = v_lo if sm_c < Int32(4) else v_hi
                                bit_base = (sm_c & Int32(3)) << Int32(3)
                                head_active = sm_h < Int32(self.group_size)
                                m_tile = Float32(-1.0e20)
                                for j in cutlass.range_constexpr(8):
                                    col = (sm_c << Int32(3)) + j
                                    ok = head_active and (((vmask >> Uint32(bit_base + j)) & Uint32(1)) != Uint32(0))
                                    v = _f32_mul(sS[cur_s_slot, col, sm_h], scale_log2) if ok else Float32(-1.0e20)
                                    vals[j] = v
                                    m_tile = cute.arch.fmax(m_tile, v)
                                m_tile = cute.arch.fmax(m_tile, cute.arch.shuffle_sync_bfly(m_tile, offset=1, mask=-1, mask_and_clamp=31))
                                m_tile = cute.arch.fmax(m_tile, cute.arch.shuffle_sync_bfly(m_tile, offset=2, mask=-1, mask_and_clamp=31))
                                m_tile = cute.arch.fmax(m_tile, cute.arch.shuffle_sync_bfly(m_tile, offset=4, mask=-1, mask_and_clamp=31))
                                next_max = cute.arch.fmax(max_val, m_tile)
                                alpha_cur = cute.math.exp2(_f32_add(max_val, -next_max), fastmath=True)
                                for j in cutlass.range_constexpr(8):
                                    col = (sm_c << Int32(3)) + j
                                    ok = head_active and (((vmask >> Uint32(bit_base + j)) & Uint32(1)) != Uint32(0))
                                    p_val = cute.math.exp2(_f32_add(vals[j], -next_max), fastmath=True) if ok else Float32(0.0)
                                    vals[j] = p_val
                                    sP[((sm_h, col & Int32(15)), 0, col >> Int32(4), p_slot)] = self.element_dtype(p_val)
                                s01 = _f32_add(vals[0], vals[1])
                                s23 = _f32_add(vals[2], vals[3])
                                s45 = _f32_add(vals[4], vals[5])
                                s67 = _f32_add(vals[6], vals[7])
                                s_loc = _f32_add(_f32_add(s01, s23), _f32_add(s45, s67))
                                s_loc = _f32_add(s_loc, cute.arch.shuffle_sync_bfly(s_loc, offset=1, mask=-1, mask_and_clamp=31))
                                s_loc = _f32_add(s_loc, cute.arch.shuffle_sync_bfly(s_loc, offset=2, mask=-1, mask_and_clamp=31))
                                s_loc = _f32_add(s_loc, cute.arch.shuffle_sync_bfly(s_loc, offset=4, mask=-1, mask_and_clamp=31))
                                norm_val = _f32_fma_uncontracted(norm_val, alpha_cur, s_loc)
                                max_val = next_max
                                if sm_c == Int32(0) and head_active:
                                    sAlpha[p_slot, sm_h] = alpha_cur
                                cute.arch.fence_proxy("async.shared", space="cta")
                                p_pipe.producer_commit(p_st)
                            p_st.advance()

                            if t > Int32(0):
                                o_pipe.consumer_wait(o_st)
                                if o_st.index == Int32(0):
                                    cute.copy(thr_ld_o, tOgO0, rO)
                                else:
                                    cute.copy(thr_ld_o, tOgO1, rO)
                                cute.arch.fence_view_async_tmem_load()
                                o_pipe.consumer_release(o_st)
                                o_st.advance()

                                if t == Int32(1):
                                    for md in cutlass.range_constexpr(2):
                                        for h in cutlass.range_constexpr(self.group_size):
                                            rSplitAcc[md * self.group_size + h] = rO[md * 8 + h]
                                else:
                                    for h in cutlass.range_constexpr(self.group_size):
                                        ah = sAlpha[prev_p_slot, h]
                                        rSplitAcc[h] = _f32_fma_uncontracted(rSplitAcc[h], ah, rO[h])
                                        rSplitAcc[self.group_size + h] = _f32_fma_uncontracted(rSplitAcc[self.group_size + h], ah, rO[8 + h])

                            prev_p_slot = cur_p_slot
                            kv_meta_idx = (kv_meta_idx + Int32(1)) & Int32(7)
                            t += Int32(1)

                        if tidx < Int32(64) and sm_c == Int32(0) and sm_h < Int32(self.group_size):
                            has_v = norm_val > Float32(0.0)
                            safe_n = cute.arch.fmax(norm_val, Float32(1.0e-20))
                            sInv[sm_h] = (Float32(1.0) / safe_n) if has_v else Float32(0.0)
                            sPartLse[sm_h] = _f32_add(max_val, cute.math.log2(safe_n, fastmath=True)) if has_v else neg_inf
                        wg0_bar.arrive_and_wait()

                        o_pipe.consumer_wait(o_st)
                        if o_st.index == Int32(0):
                            cute.copy(thr_ld_o, tOgO0, rO)
                        else:
                            cute.copy(thr_ld_o, tOgO1, rO)
                        cute.arch.fence_view_async_tmem_load()
                        o_pipe.consumer_release(o_st)
                        o_st.advance()

                        if cnt == Int32(1):
                            for md in cutlass.range_constexpr(2):
                                for h in cutlass.range_constexpr(self.group_size):
                                    rSplitAcc[md * self.group_size + h] = rO[md * 8 + h]
                        else:
                            for h in cutlass.range_constexpr(self.group_size):
                                ah = sAlpha[prev_p_slot, h]
                                rSplitAcc[h] = _f32_fma_uncontracted(rSplitAcc[h], ah, rO[h])
                                rSplitAcc[self.group_size + h] = _f32_fma_uncontracted(rSplitAcc[self.group_size + h], ah, rO[8 + h])

                        if cutlass.const_expr(self.use_pdl_split):
                            if tidx < Int32(self.group_size):
                                mPartLSE[cur_split, row64, head_base + tidx] = sPartLse[tidx]
                            for h in cutlass.range_constexpr(self.group_size):
                                inv_h = sInv[h]
                                mPartOut[cur_split, row64, head_base + h, tidx] = _f32_mul(rSplitAcc[h], inv_h)
                                mPartOut[cur_split, row64, head_base + h, tidx + Int32(128)] = _f32_mul(rSplitAcc[self.group_size + h], inv_h)
                        elif cutlass.const_expr(self.use_cluster):
                            if tidx < Int32(self.group_size):
                                sPeerLSE[w_iter, tidx] = sPartLse[tidx]
                            for h in cutlass.range_constexpr(self.group_size):
                                inv_h = sInv[h]
                                sPeerO[w_iter, h, tidx, 0] = _f32_mul(rSplitAcc[h], inv_h)
                                sPeerO[w_iter, h, tidx, 1] = _f32_mul(rSplitAcc[self.group_size + h], inv_h)
                        else:
                            for h in cutlass.range_constexpr(self.group_size):
                                plse = sPartLse[h]
                                if plse > neg_inf:
                                    inv_h = sInv[h]
                                    tmax = rTotalMax[h]
                                    next_tmax = cute.arch.fmax(tmax, plse)
                                    tot_a = cute.math.exp2(_f32_add(tmax, -next_tmax), fastmath=True) if (tmax > neg_inf) else Float32(0.0)
                                    part_b = cute.math.exp2(_f32_add(plse, -next_tmax), fastmath=True)
                                    rTotalNorm[h] = _f32_fma_uncontracted(rTotalNorm[h], tot_a, part_b)
                                    rTotalMax[h] = next_tmax
                                    o0 = _f32_mul(rSplitAcc[h], inv_h)
                                    o1 = _f32_mul(rSplitAcc[self.group_size + h], inv_h)
                                    rTotalAcc[h] = _f32_fma_uncontracted(rTotalAcc[h], tot_a, _f32_mul(o0, part_b))
                                    rTotalAcc[self.group_size + h] = _f32_fma_uncontracted(rTotalAcc[self.group_size + h], tot_a, _f32_mul(o1, part_b))

                    w_iter += Int32(1)

            if cutlass.const_expr(self.use_cluster):
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()

                rHeadNorm = cute.make_rmem_tensor((self.heads_per_rank,), Float32)
                rHeadAcc0 = cute.make_rmem_tensor((self.heads_per_rank,), Float32)
                rHeadAcc1 = cute.make_rmem_tensor((self.heads_per_rank,), Float32)
                for h_pass in cutlass.range_constexpr(self.heads_per_rank):
                    h_id = rank + Int32(h_pass * self.cluster_size)
                    tmax = neg_inf
                    tnorm = Float32(0.0)
                    acc0 = Float32(0.0)
                    acc1 = Float32(0.0)
                    if h_id < Int32(self.group_size):
                        for sp_i in cutlass.range_constexpr(self.splits_per_cta):
                            for peer in cutlass.range_constexpr(self.cluster_size):
                                plse_base = Int32(cute.arch.map_dsmem_ptr(storage.sPeerLSE.data_ptr(), peer).toint())
                                po_base = Int32(cute.arch.map_dsmem_ptr(storage.sPeerO.data_ptr(), peer).toint())
                                plse = _ld_shared_cluster_f32(plse_base + (Int32(sp_i * 8) + h_id) * Int32(4))
                                if plse > neg_inf:
                                    o_off = ((Int32(sp_i * self.group_size) + h_id) * Int32(128) + tidx) * Int32(8)
                                    o0, o1 = _ld_shared_cluster_v2_f32(po_base + o_off)
                                    ntm = cute.arch.fmax(tmax, plse)
                                    ta = cute.math.exp2(_f32_add(tmax, -ntm), fastmath=True) if (tmax > neg_inf) else Float32(0.0)
                                    pb = cute.math.exp2(_f32_add(plse, -ntm), fastmath=True)
                                    tnorm = _f32_fma_uncontracted(tnorm, ta, pb)
                                    acc0 = _f32_fma_uncontracted(acc0, ta, _f32_mul(o0, pb))
                                    acc1 = _f32_fma_uncontracted(acc1, ta, _f32_mul(o1, pb))
                                    tmax = ntm
                    rHeadNorm[h_pass] = tnorm
                    rHeadAcc0[h_pass] = acc0
                    rHeadAcc1[h_pass] = acc1

                cute.arch.cluster_arrive_relaxed()
                cute.arch.cluster_wait()

                for h_pass in cutlass.range_constexpr(self.heads_per_rank):
                    h_id = rank + Int32(h_pass * self.cluster_size)
                    if h_id < Int32(self.group_size):
                        self._store_head_out(
                            row64, head_base + h_id, tidx, rHeadAcc0[h_pass], rHeadAcc1[h_pass], rHeadNorm[h_pass], mGate, mOut,
                        )
            elif cutlass.const_expr(self.cluster_size == 1):
                for h in cutlass.range_constexpr(self.group_size):
                    self._store_head_out(
                        row64, head_base + Int32(h), tidx, rTotalAcc[h], rTotalAcc[self.group_size + h], rTotalNorm[h], mGate, mOut,
                    )

            wg0_bar.arrive_and_wait()
            if warp_idx == 0:
                cute.arch.dealloc_tmem(tmem_ptr, 64)


class QsaDecodeWarpMmaSm100D256:
    """Zero-TMEM 4-warp (128-thr, 3-CTA/SM) SM100 warp-MMA + TMA QSA paged decode (exact 0-ULP).

    Eliminates SM100 ``tcgen05.alloc`` 1-CTA/SM hardware serialization for large decode
    batches (``rows > sm_count``, e.g. ``B=192/256+``) using ``mma.sync.aligned.m16n8k16``
    (exact 0-ULP vs ``tcgen05.mma``), 2-stage 69.6 KiB SMEM (3 CTAs/SM = 444 CTAs on B200),
    2-deep ``ldmatrix`` pipelined ``QK``, ``kb``-outer 4-way independent ``PV``, 3 CTA
    barriers per tile, in-CTA left-to-right 8-split fold, PDL wait/launch hints, and
    coalesced fused BF16 sigmoid gate epilogue.
    """

    arch = 100
    HEAD_DIM = 256
    PAGE_SIZE = 64
    GROUP_SIZE = 6
    TOPK = QWEN38_QSA_FWD_TOPK
    NUM_SPLITS = QWEN38_QSA_FWD_NUM_SPLITS
    NUM_TILES = QWEN38_QSA_FWD_NUM_TILES

    def __init__(
        self,
        *,
        evict_kv: bool = True,
        fused_gate: bool = False,
        group_size: int = 6,
        num_kv_heads: int = 1,
    ):
        assert group_size in (6, 8)
        assert num_kv_heads in (1, 2)
        self.group_size = int(group_size)
        self.num_kv_heads = int(num_kv_heads)
        self.num_query_heads = self.group_size * self.num_kv_heads
        self.evict_kv = bool(evict_kv)
        self.fused_gate = bool(fused_gate)
        self.element_dtype = cutlass.BFloat16
        self.acc_dtype = Float32
        self.kv_stages = 2  # slot 0 = sK (32 KiB), slot 1 = sV (32 KiB) -> 69.6 KiB -> 3 CTAs/SM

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
        mK_flat: cute.Tensor,
        mV_flat: cute.Tensor,
        mRoutes: cute.Tensor,
        mBlockTable: cute.Tensor,
        mTokenToReq: cute.Tensor,
        mGate: cute.Tensor,
        mOut: cute.Tensor,
        softmax_scale: Float32,
        stream,
    ):
        mma_qk = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype,
            OperandMajorMode.K, OperandMajorMode.K,
            self.acc_dtype, tcgen05.CtaGroup.ONE, (64, 8),
        )
        tiler_qk = (64, 8, 256)
        sKV_layout = sm100_utils.make_smem_layout_a(mma_qk, tiler_qk, self.element_dtype, self.kv_stages)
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
            sKV: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(sKV_layout)], 1024]
            sP: cute.struct.Align[cute.struct.MemRange[self.element_dtype, 8 * 64], 128]
            tma_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.kv_stages], 8]
            cp_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.kv_stages], 8]
            sTilePageId: cute.struct.Align[cute.struct.MemRange[Int32, 33], 16]
            sTileVLo: cute.struct.Align[cute.struct.MemRange[Uint32, 33], 16]
            sTileVHi: cute.struct.Align[cute.struct.MemRange[Uint32, 33], 16]
            sActPageId: cute.struct.Align[cute.struct.MemRange[Int32, 33], 16]
            sActTileAbs: cute.struct.Align[cute.struct.MemRange[Int32, 33], 16]
            sActVLo: cute.struct.Align[cute.struct.MemRange[Uint32, 33], 16]
            sActVHi: cute.struct.Align[cute.struct.MemRange[Uint32, 33], 16]
            sActFlags: cute.struct.Align[cute.struct.MemRange[Int32, 33], 16]
            sActCount: cute.struct.Align[cute.struct.MemRange[Int32, 1], 16]
            sRedMax: cute.struct.Align[cute.struct.MemRange[Float32, 4 * 8], 16]
            sRedSum: cute.struct.Align[cute.struct.MemRange[Float32, 4 * 8], 16]
            sNorm: cute.struct.Align[cute.struct.MemRange[Float32, 8], 16]
            sSplitLse: cute.struct.Align[cute.struct.MemRange[Float32, 8], 16]
            sSplitInv: cute.struct.Align[cute.struct.MemRange[Float32, 8], 16]

        assert SharedStorage.size_in_bytes() <= 76 * 1024
        self.shared_storage = SharedStorage
        self.kernel(
            num_rows, num_kv_rows, num_requests, max_blocks_per_req,
            page_size, block_stride_tokens, kv_row_stride, has_valid_count,
            mQ, mK_tma, mV_tma, mK_flat, mV_flat, mRoutes, mBlockTable, mTokenToReq,
            mGate, mOut, softmax_scale, tma_K, tma_V, mma_qk, sKV_layout, tx_kv,
        ).launch(
            grid=(num_rows, self.num_kv_heads, 1),
            block=(128, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
        )

    @cute.jit
    def _resolve_phys(
        self,
        req: Int32,
        log_tok: Int32,
        num_kv_rows: Int64,
        max_blocks_per_req: Int32,
        page_size: Int32,
        block_stride_tokens: Int32,
        mBlockTable: cute.Tensor,
    ) -> Int64:
        res = Int64(-1)
        if req >= Int32(0) and log_tok >= Int32(0):
            page_idx = log_tok // page_size
            page_off = log_tok - page_idx * page_size
            if page_idx < max_blocks_per_req:
                pb = mBlockTable[req, page_idx]
                if pb >= Int32(0):
                    cand = Int64(pb) * Int64(block_stride_tokens) + Int64(page_off)
                    if cand >= Int64(0) and cand < num_kv_rows:
                        res = cand
        return res

    @cute.jit
    def _load_tile_async(
        self,
        slot: Int32,
        pid: Int32,
        tile_abs: Int32,
        kv_head: Int32,
        tidx: Int32,
        subwarp: Int32,
        lane8: Int32,
        req: Int32,
        row64: Int64,
        num_kv_rows: Int64,
        max_blocks_per_req: Int32,
        page_size: Int32,
        block_stride_tokens: Int32,
        kv_row_stride: Int32,
        mbar_base,
        cp_mbar_base,
        tx_kv: cutlass.Constexpr[int],
        tma_atom,
        thr_qk,
        mTma: cute.Tensor,
        sKV: cute.Tensor,
        mFlat: cute.Tensor,
        mRoutes: cute.Tensor,
        mBlockTable: cute.Tensor,
        async_atom,
        async_thr_copy,
    ):
        if pid >= Int32(0):
            if (tidx >> Int32(5)) == Int32(0):
                mb = mbar_base + slot
                if tidx == Int32(0):
                    cute.arch.mbarrier_arrive_and_expect_tx(mb, tx_kv)
                cute.arch.sync_warp()
                m_off = cute.domain_offset((pid, 0, 0, 0), mTma)
                g_i = cute.local_tile(m_off[None, None, kv_head, 0], (64, 256), (0, 0))
                tS_i, tG_i = cpasync.tma_partition(
                    tma_atom, 0, cute.make_layout(1),
                    cute.group_modes(sKV, 0, 3), cute.group_modes(thr_qk.partition_A(g_i), 0, 3),
                )
                if cutlass.const_expr(self.evict_kv):
                    cute.copy(
                        tma_atom, tG_i, tS_i[None, slot],
                        tma_bar_ptr=mb, cache_policy=Int64(_EVICT_FIRST),
                    )
                else:
                    cute.copy(tma_atom, tG_i, tS_i[None, slot], tma_bar_ptr=mb)
        else:
            s2d = cute.composition(sKV[None, 0, None, slot], cute.make_layout((64, 256)))
            for rp in cutlass.range_constexpr(4):
                k_slot = rp * Int32(16) + subwarp
                col = tile_abs * Int32(64) + k_slot
                lt = mRoutes[row64, col] if (req >= Int32(0) and col < Int32(self.TOPK)) else Int32(-1)
                phys = self._resolve_phys(
                    req, lt, num_kv_rows, max_blocks_per_req, page_size, block_stride_tokens, mBlockTable,
                )
                tile_s = cute.flat_divide(s2d[k_slot, None], (64,))
                if phys >= Int64(0):
                    tile_g = cute.flat_divide(mFlat[phys * Int64(kv_row_stride), kv_head, None], (64,))
                    for g in cutlass.range_constexpr(4):
                        cute.copy(async_atom, async_thr_copy.partition_S(tile_g[None, g]), async_thr_copy.partition_D(tile_s[None, g]))
                else:
                    for g in cutlass.range_constexpr(4):
                        cute.flat_divide(tile_s[None, g], (8,))[None, lane8].fill(0.0)
            cute.arch.fence_view_async_shared()
            cute.arch.cp_async_mbarrier_arrive_noinc(cp_mbar_base + slot)

    @cute.kernel
    def kernel(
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
        mK_tma: cute.Tensor,
        mV_tma: cute.Tensor,
        mK_flat: cute.Tensor,
        mV_flat: cute.Tensor,
        mRoutes: cute.Tensor,
        mBlockTable: cute.Tensor,
        mTokenToReq: cute.Tensor,
        mGate: cute.Tensor,
        mOut: cute.Tensor,
        softmax_scale: Float32,
        tma_K,
        tma_V,
        mma_qk: cute.TiledMma,
        sKV_layout: cute.ComposedLayout,
        tx_kv: cutlass.Constexpr[int],
    ):
        cute.arch.griddepcontrol_wait()
        row, kv_head, _ = cute.arch.block_idx()
        row64 = Int64(row)
        head_base = kv_head * Int32(self.group_size)
        tidx, _, _ = cute.arch.thread_idx()
        warp_id = tidx >> Int32(5)
        lane = tidx & Int32(31)
        g_id = lane >> Int32(2)
        t_id = lane & Int32(3)
        subwarp = tidx >> Int32(3)
        lane8 = tidx & Int32(7)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        if tidx == Int32(0):
            for s in cutlass.range_constexpr(self.kv_stages):
                cute.arch.mbarrier_init(storage.tma_mbar.data_ptr() + s, 1)
                cute.arch.mbarrier_init(storage.cp_mbar.data_ptr() + s, 128)
        cute.arch.mbarrier_init_fence()

        sKV = storage.sKV.get_tensor(sKV_layout.outer, swizzle=sKV_layout.inner)
        sKV_base = Uint32(storage.sKV.data_ptr().toint())
        sP = storage.sP.get_tensor(cute.make_layout((8, 64), stride=(64, 1)))
        sP_base = Uint32(storage.sP.data_ptr().toint())
        sTilePageId = storage.sTilePageId.get_tensor(cute.make_layout((33,)))
        sTileVLo = storage.sTileVLo.get_tensor(cute.make_layout((33,)))
        sTileVHi = storage.sTileVHi.get_tensor(cute.make_layout((33,)))
        sActPageId = storage.sActPageId.get_tensor(cute.make_layout((33,)))
        sActTileAbs = storage.sActTileAbs.get_tensor(cute.make_layout((33,)))
        sActVLo = storage.sActVLo.get_tensor(cute.make_layout((33,)))
        sActVHi = storage.sActVHi.get_tensor(cute.make_layout((33,)))
        sActFlags = storage.sActFlags.get_tensor(cute.make_layout((33,)))
        sActCount = storage.sActCount.get_tensor(cute.make_layout((1,)))
        sRedMax = storage.sRedMax.get_tensor(cute.make_layout((4, 8), stride=(8, 1)))
        sRedSum = storage.sRedSum.get_tensor(cute.make_layout((4, 8), stride=(8, 1)))
        sNorm = storage.sNorm.get_tensor(cute.make_layout((8,)))
        sSplitLse = storage.sSplitLse.get_tensor(cute.make_layout((8,)))
        sSplitInv = storage.sSplitInv.get_tensor(cute.make_layout((8,)))

        async_atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            self.element_dtype,
            num_bits_per_copy=128,
        )
        async_thr_copy = cute.make_tiled_copy_tv(
            async_atom, cute.make_layout((8,)), cute.make_layout((8,)),
        ).get_slice(lane8)

        # Stage Q[8, 256] (heads 0..group_size-1 + zero-padded tail) into sKV[0] via 128-bit cp.async.
        sQ_stage = cute.make_tensor(storage.sKV.data_ptr(), cute.make_layout((8, 256), stride=(256, 1)))
        if subwarp < Int32(self.group_size):
            q_s_tile = cute.flat_divide(sQ_stage[subwarp, None], (64,))
            q_g_tile = cute.flat_divide(mQ[row64, head_base + subwarp, None], (64,))
            for g in cutlass.range_constexpr(4):
                cute.copy(async_atom, async_thr_copy.partition_S(q_g_tile[None, g]), async_thr_copy.partition_D(q_s_tile[None, g]))
        elif subwarp < Int32(8):
            q_s_tile = cute.flat_divide(sQ_stage[subwarp, None], (64,))
            for g in cutlass.range_constexpr(4):
                cute.flat_divide(q_s_tile[None, g], (8,))[None, lane8].fill(0.0)
        cute.arch.cp_async_commit_group()

        # Resolve active tiles in parallel across 4 warps (overlapped with Q cp.async).
        req = mTokenToReq[row64]
        if req >= num_requests:
            req = Int32(-1)
        valid_tiles = Int32(self.NUM_TILES)
        if has_valid_count != Int32(0):
            vc = mRoutes[row64, Int32(self.TOPK)]
            if vc < Int32(0):
                vc = Int32(0)
            if vc > Int32(self.TOPK):
                vc = Int32(self.TOPK)
            valid_tiles = (vc + Int32(63)) >> Int32(6)
        ta = warp_id
        while ta < valid_tiles:
            col0 = ta * Int32(64) + lane
            col1 = col0 + Int32(32)
            lt0 = mRoutes[row64, col0] if (req >= Int32(0) and col0 < Int32(self.TOPK)) else Int32(-1)
            lt1 = mRoutes[row64, col1] if (req >= Int32(0) and col1 < Int32(self.TOPK)) else Int32(-1)
            base0 = cute.arch.shuffle_sync(lt0, 0)
            page_idx0 = (base0 // page_size) if base0 >= Int32(0) else Int32(-1)
            page_off0 = (base0 - page_idx0 * page_size) if base0 >= Int32(0) else Int32(0)
            ok_c = (
                (req >= Int32(0))
                and (base0 >= Int32(0))
                and (num_kv_rows < Int64(0x7FFFFFFF))
                and ((page_off0 + Int32(64)) <= page_size)
                and (lt0 == base0 + lane)
                and (lt1 == base0 + lane + Int32(32))
            )
            if cute.arch.vote_all_sync(ok_c):
                if lane == Int32(0):
                    tma_row = Int32(-1)
                    if page_idx0 < max_blocks_per_req:
                        cb = mBlockTable[req, page_idx0]
                        if cb >= Int32(0):
                            phys0 = Int64(cb) * Int64(block_stride_tokens) + Int64(page_off0)
                            if phys0 >= Int64(0) and (phys0 + Int64(63)) < num_kv_rows:
                                tma_row = Int32(phys0)
                    if tma_row >= Int32(0):
                        sTileVLo[ta] = Uint32(0xFFFFFFFF)
                        sTileVHi[ta] = Uint32(0xFFFFFFFF)
                        sTilePageId[ta] = tma_row
                    else:
                        sTileVLo[ta] = Uint32(0)
                        sTileVHi[ta] = Uint32(0)
                        sTilePageId[ta] = Int32(-2)
            else:
                p0 = self._resolve_phys(
                    req, lt0, num_kv_rows, max_blocks_per_req, page_size, block_stride_tokens, mBlockTable,
                )
                p1 = self._resolve_phys(
                    req, lt1, num_kv_rows, max_blocks_per_req, page_size, block_stride_tokens, mBlockTable,
                )
                b0 = Uint32(cute.arch.vote_ballot_sync(p0 >= Int64(0)))
                b1 = Uint32(cute.arch.vote_ballot_sync(p1 >= Int64(0)))
                if lane == Int32(0):
                    sTileVLo[ta] = b0
                    sTileVHi[ta] = b1
                    sTilePageId[ta] = Int32(-1) if ((b0 | b1) != Uint32(0)) else Int32(-2)
            ta += Int32(4)

        cute.arch.cp_async_wait_group(0)
        cute.arch.fence_view_async_shared()
        cute.arch.barrier()

        # Load Q[8, 256] fragments into registers via 16 x ldmatrix.x2.
        rQ0 = cute.make_rmem_tensor((16,), Uint32)
        rQ1 = cute.make_rmem_tensor((16,), Uint32)
        l8 = lane & Int32(7)
        hi8 = (lane >> Int32(3)) & Int32(1)
        q_ldm_base = sKV_base + Uint32((l8 * Int32(256) + hi8 * Int32(8)) * Int32(2))
        for kb in cutlass.range_constexpr(16):
            rQ0[kb], rQ1[kb] = _ldmatrix_x2(q_ldm_base + Uint32(kb * 32))

        # Compact active tiles and tag split boundaries (bit 0 = first, bit 1 = last).
        if tidx == Int32(0):
            n_act = Int32(0)
            sp = Int32(0)
            while sp < Int32(self.NUM_SPLITS):
                ts = (sp * Int32(self.NUM_TILES)) // Int32(self.NUM_SPLITS)
                if ts < valid_tiles:
                    te = ((sp + Int32(1)) * Int32(self.NUM_TILES)) // Int32(self.NUM_SPLITS)
                    if te > valid_tiles:
                        te = valid_tiles
                    sp_first = n_act
                    ti = ts
                    while ti < te:
                        pid_t = sTilePageId[ti]
                        if pid_t != Int32(-2):
                            sActPageId[n_act] = pid_t
                            sActTileAbs[n_act] = ti
                            sActVLo[n_act] = sTileVLo[ti]
                            sActVHi[n_act] = sTileVHi[ti]
                            sActFlags[n_act] = Int32(1) if (n_act == sp_first) else Int32(0)
                            n_act += Int32(1)
                        ti += Int32(1)
                    if n_act > sp_first:
                        sActFlags[n_act - Int32(1)] = sActFlags[n_act - Int32(1)] | Int32(2)
                    sp += Int32(1)
                else:
                    sp = Int32(self.NUM_SPLITS)
            sActCount[0] = n_act

        if cutlass.const_expr(self.group_size < 8):
            sP[Int32(6) + (tidx >> Int32(6)), tidx & Int32(63)] = self.element_dtype(Float32(0.0))
        cute.arch.barrier()

        n_act = sActCount[0]

        thr_qk = mma_qk.get_slice(0)

        neg_inf = Float32(-float("inf"))
        log2_e = Float32(1.4426950408889634)
        scale_log2 = _f32_mul(softmax_scale, log2_e)

        rSplitAcc = cute.make_rmem_tensor((16,), Float32)
        rTotalAcc = cute.make_rmem_tensor((16,), Float32)
        rTotalMax0, rTotalMax1 = neg_inf, neg_inf
        rTotalNorm0, rTotalNorm1 = Float32(0.0), Float32(0.0)
        rSplitMax0, rSplitMax1 = Float32(-1.0e20), Float32(-1.0e20)
        for i in cutlass.range_constexpr(16):
            rTotalAcc[i] = Float32(0.0)
            rSplitAcc[i] = Float32(0.0)

        k_row_l = warp_id * Int32(16) + ((lane & Int32(8)) | (lane & Int32(7)))
        k_col_hi = (lane >> Int32(4)) & Int32(1)
        k_r7 = k_row_l & Int32(7)

        v_tok_off = ((lane >> Int32(1)) & Int32(8)) | (lane & Int32(7))
        v_col_hi = (lane >> Int32(3)) & Int32(1)
        v_r7 = v_tok_off & Int32(7)
        p_ldm_base = sP_base + Uint32((l8 * Int32(64) + hi8 * Int32(8)) * Int32(2))
        slot_k_base = sKV_base + Uint32(k_row_l * Int32(128))
        slot_v_base = sKV_base + Uint32(32768) + Uint32(warp_id * Int32(8192)) + Uint32(v_tok_off * Int32(128))
        swz0 = Uint32(((0 + v_col_hi) ^ v_r7) * 16)
        swz1 = Uint32(((2 + v_col_hi) ^ v_r7) * 16)
        swz2 = Uint32(((4 + v_col_hi) ^ v_r7) * 16)
        swz3 = Uint32(((6 + v_col_hi) ^ v_r7) * 16)

        h0 = t_id * Int32(2)
        h1 = h0 + Int32(1)
        h0_ok = h0 < Int32(self.group_size)
        h1_ok = h1 < Int32(self.group_size)
        bit_lo = ((warp_id & Int32(1)) << Int32(4)) + g_id
        bit_hi = bit_lo + Int32(8)
        col_lo = warp_id * Int32(16) + g_id
        col_hi = col_lo + Int32(8)

        ph0, ph1 = Int32(0), Int32(0)
        cph0, cph1 = Int32(0), Int32(0)

        if n_act > Int32(0):
            # Prologue: launch K(0) -> slot 0, V(0) -> slot 1.
            self._load_tile_async(
                Int32(0), sActPageId[0], sActTileAbs[0], kv_head,
                tidx, subwarp, lane8, req, row64, num_kv_rows, max_blocks_per_req,
                page_size, block_stride_tokens, kv_row_stride,
                storage.tma_mbar.data_ptr(), storage.cp_mbar.data_ptr(), tx_kv, tma_K, thr_qk, mK_tma, sKV, mK_flat, mRoutes, mBlockTable, async_atom, async_thr_copy,
            )
            self._load_tile_async(
                Int32(1), sActPageId[0], sActTileAbs[0], kv_head,
                tidx, subwarp, lane8, req, row64, num_kv_rows, max_blocks_per_req,
                page_size, block_stride_tokens, kv_row_stride,
                storage.tma_mbar.data_ptr(), storage.cp_mbar.data_ptr(), tx_kv, tma_V, thr_qk, mV_tma, sKV, mV_flat, mRoutes, mBlockTable, async_atom, async_thr_copy,
            )

            t = Int32(0)
            while t < n_act:
                pid_cur = sActPageId[t]
                flags = sActFlags[t]
                v_lo = sActVLo[t]
                v_hi = sActVHi[t]
                if pid_cur >= Int32(0):
                    cute.arch.mbarrier_wait(storage.tma_mbar.data_ptr(), ph0)
                    ph0 = ph0 ^ Int32(1)
                else:
                    cute.arch.mbarrier_wait(storage.cp_mbar.data_ptr(), cph0)
                    cph0 = cph0 ^ Int32(1)

                # 1. QK(t): 2-deep software-pipelined ldmatrix -> mma.sync.m16n8k16 (exact kb=0..15 order).
                c0, c1, c2, c3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                pa0, pa1, pa2, pa3 = _ldmatrix_x4(slot_k_base + Uint32((k_col_hi ^ k_r7) * 16))
                na0, na1, na2, na3 = _ldmatrix_x4(slot_k_base + Uint32(((2 + k_col_hi) ^ k_r7) * 16))
                for kb in cutlass.range_constexpr(16):
                    c0, c1, c2, c3 = _mma_m16n8k16_bf16(pa0, pa1, pa2, pa3, rQ0[kb], rQ1[kb], c0, c1, c2, c3)
                    pa0, pa1, pa2, pa3 = na0, na1, na2, na3
                    if cutlass.const_expr(kb + 2 < 16):
                        kn = kb + 2
                        slab = kn >> 2
                        chunk = ((kn & 3) * 2) + k_col_hi
                        swz = chunk ^ k_r7
                        na0, na1, na2, na3 = _ldmatrix_x4(slot_k_base + Uint32(slab * 8192) + Uint32(swz * 16))

                vmask = v_lo if warp_id < Int32(2) else v_hi
                ok_lo = ((vmask >> Uint32(bit_lo)) & Uint32(1)) != Uint32(0)
                ok_hi = ((vmask >> Uint32(bit_hi)) & Uint32(1)) != Uint32(0)
                s0 = _f32_mul(c0, scale_log2) if (ok_lo and h0_ok) else Float32(-1.0e20)
                s1 = _f32_mul(c1, scale_log2) if (ok_lo and h1_ok) else Float32(-1.0e20)
                s2 = _f32_mul(c2, scale_log2) if (ok_hi and h0_ok) else Float32(-1.0e20)
                s3 = _f32_mul(c3, scale_log2) if (ok_hi and h1_ok) else Float32(-1.0e20)

                m0 = cute.arch.fmax(s0, s2)
                m1 = cute.arch.fmax(s1, s3)
                m0 = cute.arch.fmax(m0, cute.arch.shuffle_sync_bfly(m0, offset=4, mask=-1, mask_and_clamp=31))
                m0 = cute.arch.fmax(m0, cute.arch.shuffle_sync_bfly(m0, offset=8, mask=-1, mask_and_clamp=31))
                m0 = cute.arch.fmax(m0, cute.arch.shuffle_sync_bfly(m0, offset=16, mask=-1, mask_and_clamp=31))
                m1 = cute.arch.fmax(m1, cute.arch.shuffle_sync_bfly(m1, offset=4, mask=-1, mask_and_clamp=31))
                m1 = cute.arch.fmax(m1, cute.arch.shuffle_sync_bfly(m1, offset=8, mask=-1, mask_and_clamp=31))
                m1 = cute.arch.fmax(m1, cute.arch.shuffle_sync_bfly(m1, offset=16, mask=-1, mask_and_clamp=31))
                if g_id == Int32(0):
                    sRedMax[warp_id, h0] = m0
                    sRedMax[warp_id, h1] = m1

                is_first_sp = (flags & Int32(1)) != Int32(0)
                is_last_sp = (flags & Int32(2)) != Int32(0)
                if is_first_sp:
                    rSplitMax0 = Float32(-1.0e20)
                    rSplitMax1 = Float32(-1.0e20)
                    if tidx < Int32(self.group_size):
                        sNorm[tidx] = Float32(0.0)

                # Barrier #1: frees sK (slot 0) and syncs sRedMax + sNorm reset.
                cute.arch.barrier()

                if t + Int32(1) < n_act:
                    self._load_tile_async(
                        Int32(0), sActPageId[t + Int32(1)], sActTileAbs[t + Int32(1)], kv_head,
                        tidx, subwarp, lane8, req, row64, num_kv_rows, max_blocks_per_req,
                        page_size, block_stride_tokens, kv_row_stride,
                        storage.tma_mbar.data_ptr(), storage.cp_mbar.data_ptr(), tx_kv, tma_K, thr_qk, mK_tma, sKV, mK_flat, mRoutes, mBlockTable, async_atom, async_thr_copy,
                    )

                # 2. Exact 0-ULP Softmax(t) matching QsaDecodeSm100D256 binary reduction tree.
                mt0 = cute.arch.fmax(cute.arch.fmax(sRedMax[0, h0], sRedMax[1, h0]), cute.arch.fmax(sRedMax[2, h0], sRedMax[3, h0]))
                mt1 = cute.arch.fmax(cute.arch.fmax(sRedMax[0, h1], sRedMax[1, h1]), cute.arch.fmax(sRedMax[2, h1], sRedMax[3, h1]))
                nm0 = cute.arch.fmax(rSplitMax0, mt0)
                nm1 = cute.arch.fmax(rSplitMax1, mt1)
                al0 = cute.math.exp2(_f32_add(rSplitMax0, -nm0), fastmath=True)
                al1 = cute.math.exp2(_f32_add(rSplitMax1, -nm1), fastmath=True)
                rSplitMax0 = nm0
                rSplitMax1 = nm1

                p0 = cute.math.exp2(_f32_add(s0, -nm0), fastmath=True) if (ok_lo and h0_ok) else Float32(0.0)
                p1 = cute.math.exp2(_f32_add(s1, -nm1), fastmath=True) if (ok_lo and h1_ok) else Float32(0.0)
                p2 = cute.math.exp2(_f32_add(s2, -nm0), fastmath=True) if (ok_hi and h0_ok) else Float32(0.0)
                p3 = cute.math.exp2(_f32_add(s3, -nm1), fastmath=True) if (ok_hi and h1_ok) else Float32(0.0)

                if h0_ok:
                    sP[h0, col_lo] = self.element_dtype(p0)
                    sP[h0, col_hi] = self.element_dtype(p2)
                if h1_ok:
                    sP[h1, col_lo] = self.element_dtype(p1)
                    sP[h1, col_hi] = self.element_dtype(p3)

                sum0_lo = _f32_add(p0, cute.arch.shuffle_sync_bfly(p0, offset=4, mask=-1, mask_and_clamp=31))
                sum0_lo = _f32_add(sum0_lo, cute.arch.shuffle_sync_bfly(sum0_lo, offset=8, mask=-1, mask_and_clamp=31))
                sum0_lo = _f32_add(sum0_lo, cute.arch.shuffle_sync_bfly(sum0_lo, offset=16, mask=-1, mask_and_clamp=31))
                sum0_hi = _f32_add(p2, cute.arch.shuffle_sync_bfly(p2, offset=4, mask=-1, mask_and_clamp=31))
                sum0_hi = _f32_add(sum0_hi, cute.arch.shuffle_sync_bfly(sum0_hi, offset=8, mask=-1, mask_and_clamp=31))
                sum0_hi = _f32_add(sum0_hi, cute.arch.shuffle_sync_bfly(sum0_hi, offset=16, mask=-1, mask_and_clamp=31))

                sum1_lo = _f32_add(p1, cute.arch.shuffle_sync_bfly(p1, offset=4, mask=-1, mask_and_clamp=31))
                sum1_lo = _f32_add(sum1_lo, cute.arch.shuffle_sync_bfly(sum1_lo, offset=8, mask=-1, mask_and_clamp=31))
                sum1_lo = _f32_add(sum1_lo, cute.arch.shuffle_sync_bfly(sum1_lo, offset=16, mask=-1, mask_and_clamp=31))
                sum1_hi = _f32_add(p3, cute.arch.shuffle_sync_bfly(p3, offset=4, mask=-1, mask_and_clamp=31))
                sum1_hi = _f32_add(sum1_hi, cute.arch.shuffle_sync_bfly(sum1_hi, offset=8, mask=-1, mask_and_clamp=31))
                sum1_hi = _f32_add(sum1_hi, cute.arch.shuffle_sync_bfly(sum1_hi, offset=16, mask=-1, mask_and_clamp=31))

                if g_id == Int32(0):
                    sRedSum[warp_id, h0] = _f32_add(sum0_lo, sum0_hi)
                    sRedSum[warp_id, h1] = _f32_add(sum1_lo, sum1_hi)

                # Barrier #2: syncs sP and sRedSum.
                cute.arch.barrier()

                if warp_id == Int32(0) and g_id == Int32(0):
                    s_tot0 = _f32_add(_f32_add(sRedSum[0, h0], sRedSum[1, h0]), _f32_add(sRedSum[2, h0], sRedSum[3, h0]))
                    s_tot1 = _f32_add(_f32_add(sRedSum[0, h1], sRedSum[1, h1]), _f32_add(sRedSum[2, h1], sRedSum[3, h1]))
                    if h0_ok:
                        nv0 = _f32_fma_uncontracted(sNorm[h0], al0, s_tot0)
                        sNorm[h0] = nv0
                        if is_last_sp:
                            hv0 = nv0 > Float32(0.0)
                            sn0 = cute.arch.fmax(nv0, Float32(1.0e-20))
                            sSplitInv[h0] = (Float32(1.0) / sn0) if hv0 else Float32(0.0)
                            sSplitLse[h0] = _f32_add(nm0, cute.math.log2(sn0, fastmath=True)) if hv0 else neg_inf
                    if h1_ok:
                        nv1 = _f32_fma_uncontracted(sNorm[h1], al1, s_tot1)
                        sNorm[h1] = nv1
                        if is_last_sp:
                            hv1 = nv1 > Float32(0.0)
                            sn1 = cute.arch.fmax(nv1, Float32(1.0e-20))
                            sSplitInv[h1] = (Float32(1.0) / sn1) if hv1 else Float32(0.0)
                            sSplitLse[h1] = _f32_add(nm1, cute.math.log2(sn1, fastmath=True)) if hv1 else neg_inf

                rP0 = cute.make_rmem_tensor((4,), Uint32)
                rP1 = cute.make_rmem_tensor((4,), Uint32)
                for kb in cutlass.range_constexpr(4):
                    rP0[kb], rP1[kb] = _ldmatrix_x2(p_ldm_base + Uint32(kb * 32))

                # 3. Wait V(t) and compute PV(t): kb-outer, dm-inner 4-way independent MMAs.
                if pid_cur >= Int32(0):
                    cute.arch.mbarrier_wait(storage.tma_mbar.data_ptr() + 1, ph1)
                    ph1 = ph1 ^ Int32(1)
                else:
                    cute.arch.mbarrier_wait(storage.cp_mbar.data_ptr() + 1, cph1)
                    cph1 = cph1 ^ Int32(1)

                o = cute.make_rmem_tensor((16,), Float32)
                for i in cutlass.range_constexpr(16):
                    o[i] = Float32(0.0)
                for kb in cutlass.range_constexpr(4):
                    row_off = slot_v_base + Uint32(kb * 2048)
                    a00, a01, a02, a03 = _ldmatrix_x4_trans(row_off + swz0)
                    a10, a11, a12, a13 = _ldmatrix_x4_trans(row_off + swz1)
                    a20, a21, a22, a23 = _ldmatrix_x4_trans(row_off + swz2)
                    a30, a31, a32, a33 = _ldmatrix_x4_trans(row_off + swz3)
                    rp0, rp1 = rP0[kb], rP1[kb]
                    o[0], o[1], o[2], o[3] = _mma_m16n8k16_bf16(a00, a01, a02, a03, rp0, rp1, o[0], o[1], o[2], o[3])
                    o[4], o[5], o[6], o[7] = _mma_m16n8k16_bf16(a10, a11, a12, a13, rp0, rp1, o[4], o[5], o[6], o[7])
                    o[8], o[9], o[10], o[11] = _mma_m16n8k16_bf16(a20, a21, a22, a23, rp0, rp1, o[8], o[9], o[10], o[11])
                    o[12], o[13], o[14], o[15] = _mma_m16n8k16_bf16(a30, a31, a32, a33, rp0, rp1, o[12], o[13], o[14], o[15])

                # Barrier #3: frees sV (slot 1) and syncs sSplitLse/sSplitInv.
                cute.arch.barrier()

                if t + Int32(1) < n_act:
                    self._load_tile_async(
                        Int32(1), sActPageId[t + Int32(1)], sActTileAbs[t + Int32(1)], kv_head,
                        tidx, subwarp, lane8, req, row64, num_kv_rows, max_blocks_per_req,
                        page_size, block_stride_tokens, kv_row_stride,
                        storage.tma_mbar.data_ptr(), storage.cp_mbar.data_ptr(), tx_kv, tma_V, thr_qk, mV_tma, sKV, mV_flat, mRoutes, mBlockTable, async_atom, async_thr_copy,
                    )

                if is_first_sp:
                    for i in cutlass.range_constexpr(16):
                        rSplitAcc[i] = o[i]
                else:
                    for dm in cutlass.range_constexpr(4):
                        rSplitAcc[dm * 4 + 0] = _f32_fma_uncontracted(rSplitAcc[dm * 4 + 0], al0, o[dm * 4 + 0])
                        rSplitAcc[dm * 4 + 1] = _f32_fma_uncontracted(rSplitAcc[dm * 4 + 1], al1, o[dm * 4 + 1])
                        rSplitAcc[dm * 4 + 2] = _f32_fma_uncontracted(rSplitAcc[dm * 4 + 2], al0, o[dm * 4 + 2])
                        rSplitAcc[dm * 4 + 3] = _f32_fma_uncontracted(rSplitAcc[dm * 4 + 3], al1, o[dm * 4 + 3])

                if is_last_sp:
                    if h0_ok:
                        plse0 = sSplitLse[h0]
                        if plse0 > neg_inf:
                            inv0 = sSplitInv[h0]
                            ntm0 = cute.arch.fmax(rTotalMax0, plse0)
                            ta0 = cute.math.exp2(_f32_add(rTotalMax0, -ntm0), fastmath=True) if (rTotalMax0 > neg_inf) else Float32(0.0)
                            pb0 = cute.math.exp2(_f32_add(plse0, -ntm0), fastmath=True)
                            rTotalNorm0 = _f32_fma_uncontracted(rTotalNorm0, ta0, pb0)
                            rTotalMax0 = ntm0
                            for dm in cutlass.range_constexpr(4):
                                rTotalAcc[dm * 4 + 0] = _f32_fma_uncontracted(rTotalAcc[dm * 4 + 0], ta0, _f32_mul(_f32_mul(rSplitAcc[dm * 4 + 0], inv0), pb0))
                                rTotalAcc[dm * 4 + 2] = _f32_fma_uncontracted(rTotalAcc[dm * 4 + 2], ta0, _f32_mul(_f32_mul(rSplitAcc[dm * 4 + 2], inv0), pb0))
                    if h1_ok:
                        plse1 = sSplitLse[h1]
                        if plse1 > neg_inf:
                            inv1 = sSplitInv[h1]
                            ntm1 = cute.arch.fmax(rTotalMax1, plse1)
                            ta1 = cute.math.exp2(_f32_add(rTotalMax1, -ntm1), fastmath=True) if (rTotalMax1 > neg_inf) else Float32(0.0)
                            pb1 = cute.math.exp2(_f32_add(plse1, -ntm1), fastmath=True)
                            rTotalNorm1 = _f32_fma_uncontracted(rTotalNorm1, ta1, pb1)
                            rTotalMax1 = ntm1
                            for dm in cutlass.range_constexpr(4):
                                rTotalAcc[dm * 4 + 1] = _f32_fma_uncontracted(rTotalAcc[dm * 4 + 1], ta1, _f32_mul(_f32_mul(rSplitAcc[dm * 4 + 1], inv1), pb1))
                                rTotalAcc[dm * 4 + 3] = _f32_fma_uncontracted(rTotalAcc[dm * 4 + 3], ta1, _f32_mul(_f32_mul(rSplitAcc[dm * 4 + 3], inv1), pb1))

                t += Int32(1)

        # 4. Coalesced epilogue staged through sKV[0] (free after loop).
        sOut = cute.make_tensor(storage.sKV.data_ptr(), cute.make_layout((self.group_size, 256), stride=(256, 1)))
        inv_t0 = (Float32(1.0) / rTotalNorm0) if (rTotalNorm0 > Float32(0.0)) else Float32(0.0)
        inv_t1 = (Float32(1.0) / rTotalNorm1) if (rTotalNorm1 > Float32(0.0)) else Float32(0.0)
        for dm in cutlass.range_constexpr(4):
            d0 = warp_id * Int32(64) + Int32(dm * 16) + g_id
            d1 = d0 + Int32(8)
            if h0_ok:
                sOut[h0, d0] = self.element_dtype(_f32_mul(rTotalAcc[dm * 4 + 0], inv_t0))
                sOut[h0, d1] = self.element_dtype(_f32_mul(rTotalAcc[dm * 4 + 2], inv_t0))
            if h1_ok:
                sOut[h1, d0] = self.element_dtype(_f32_mul(rTotalAcc[dm * 4 + 1], inv_t1))
                sOut[h1, d1] = self.element_dtype(_f32_mul(rTotalAcc[dm * 4 + 3], inv_t1))
        cute.arch.barrier()

        for hi in cutlass.range_constexpr(self.group_size):
            d_a = tidx
            d_b = tidx + Int32(128)
            ua = sOut[hi, d_a]
            ub = sOut[hi, d_b]
            if cutlass.const_expr(self.fused_gate):
                ga = Float32(mGate[row64, head_base + hi, d_a])
                gb = Float32(mGate[row64, head_base + hi, d_b])
                sga = self.element_dtype(Float32(1.0) / (Float32(1.0) + cute.math.exp2(_f32_mul(-ga, log2_e), fastmath=True)))
                sgb = self.element_dtype(Float32(1.0) / (Float32(1.0) + cute.math.exp2(_f32_mul(-gb, log2_e), fastmath=True)))
                ua = self.element_dtype(_f32_mul(Float32(ua), Float32(sga)))
                ub = self.element_dtype(_f32_mul(Float32(ub), Float32(sgb)))
            mOut[row64, head_base + hi, d_a] = ua
            mOut[row64, head_base + hi, d_b] = ub

        cute.arch.griddepcontrol_launch_dependents()

__all__ = [
    "QsaDecodeSm100D256",
    "QsaDecodeWarpMmaSm100D256",
]
