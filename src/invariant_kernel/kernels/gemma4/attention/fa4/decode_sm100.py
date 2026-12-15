# Copyright (c) 2022, the respective contributors, as shown by the flash-attention AUTHORS file
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: BSD-3-Clause
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-11-22.
#
# Original file was released under the BSD 3-Clause License, with the full
# license text available at src/invariant_kernel/kernels/gemma4/attention/fa4/LICENSE.flash-attention.
#
# This modified file is released under the same license.

"""SM100 tcgen05 warp-specialized paged decode attention kernel (D=512, GQA=8)."""
from __future__ import annotations

import functools
from pathlib import Path
import torch
from cuda.bindings import driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync, tcgen05
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as bh
from flash_attn.cute import blackwell_helpers as fbh

from ....common.arch import sm_capability, sm_count as _arch_sm_count
from ....common.cute_ptx_math import _cvt_bf16_rn, _fma_rn, _lg2_ftz, _mul_rn
from ....common.fa4.decode_sm100_base import (
    DecodeSm100Base, DecodeSm100WarpBase, _EVICT_FIRST, _EVICT_LAST, _LOG2_E,
    compile_sm100_decode_kernel,
)
from ....common.fa4.phase_host import (
    Sm100DecodeBase, get_decode_dummies, is_sm100_decode_eligible_common,
    prepare_sm100_decode_views, select_decode_nc,
)


_DUMMIES: dict[torch.device, dict[str, torch.Tensor]] = {}


class DecodeSm100(DecodeSm100Base):
    """SM100 warp-specialized tcgen05 decode kernel for D=512, GQA=8, PAGE_SIZE=32, REGION_SIZE=512."""

    def __init__(
        self, *, variant: int = 0, k_stages: int = 2, p_stages: int = 3, sV_slots: int = 8,
        v_gran: int = 2, maxreg_w45: int = 0, evict_kv: bool = True, pdl_signal: bool = False,
        has_uk: bool = True, has_uq: bool = False, wg0_pre: bool = False,
        fold_prefix: bool = False, maxreg_wg0: int = 0,
    ):
        super().__init__(
            head_dim=512, kv_tile=32, scale_qk_log2=_LOG2_E, variant=variant,
            region_size=512, page_size=32, k_stages=k_stages, p_stages=p_stages,
            sV_slots=sV_slots, v_gran=v_gran, maxreg_w45=maxreg_w45, evict_kv=evict_kv,
            pdl_signal=pdl_signal, has_uk=has_uk, has_uq=has_uq, has_gate=False,
            wg0_pre=wg0_pre, fold_prefix=fold_prefix, maxreg_wg0=maxreg_wg0,
        )

    @cute.jit
    def __call__(
        self, mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mOut: cute.Tensor,
        mLse: cute.Tensor, mP0: cute.Tensor, mL0: cute.Tensor, mTable: cute.Tensor,
        mUsedK: cute.Tensor, mUsedQ: cute.Tensor, B: cutlass.Int32, nc: cutlass.Int32,
        splits: cutlass.Int32, fold_k0: cutlass.Int32, capacity: cutlass.Int32, stream: cuda.CUstream,
    ):
        self._launch_decode(
            mQ, mK, mV, mOut, mOut, mLse, mP0, mL0, mTable, mUsedK, mUsedQ,
            B, nc, splits, fold_k0, capacity, stream,
        )


class DecodeSm100Q128(DecodeSm100WarpBase):
    """SM100 full-height M=128 QK (4 KV32 tiles/MMA) + D-split decode kernel for low-CTA cells.

    Splits D=512 across ``d_splits`` CTAs (each owning ``4 // d_splits`` PV128 slices) and batches
    4 KV32 pages per ``tcgen05`` QK MMA ``(128, 8, 256)`` in 2 D-chunks while preserving exact
    descending KV32 softmax order, ``ex2.approx.ftz``, and ordered-merge 0-ULP invariance.
    """

    def __init__(
        self,
        *,
        variant: int = 0,
        d_splits: int = 4,
        d_chunk: int = 256,
        k_stages: int = 2,
        p_stages: int = 4,
        sV_slots: int = 4,
        v_gran: int = 1,
        evict_kv: bool = False,
        pdl_signal: bool = False,
        has_uk: bool = True,
        has_uq: bool = False,
        wg0_pre: bool = True,
    ):
        assert variant in (0, 3)
        assert d_splits in (1, 2, 4)
        assert d_chunk in (128, 256)
        assert 512 % d_chunk == 0
        md_per_cta = 4 // d_splits
        assert sV_slots % v_gran == 0 and md_per_cta % v_gran == 0
        self.variant = variant
        self.d_splits = d_splits
        self.d_chunk = d_chunk
        self.n_d_chunks = 512 // d_chunk
        self.md_per_cta = md_per_cta
        self._o_md_count = md_per_cta
        self._softmax_vals_per_thread = 4
        self._softmax_sync_on_first = False
        self.has_gate = False
        self.o_cols = md_per_cta * 8
        self.k_stages = k_stages
        self.p_stages = p_stages
        self.sV_slots = sV_slots
        self.v_stages = sV_slots // v_gran
        self.v_gran = v_gran
        self.evict_kv = evict_kv
        self.pdl_signal = pdl_signal
        self.has_uk = has_uk
        self.has_uq = has_uq
        self.wg0_pre = wg0_pre

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mOut: cute.Tensor,
        mLse: cute.Tensor,
        mP0: cute.Tensor,
        mL0: cute.Tensor,
        mTable: cute.Tensor,
        mUsedK: cute.Tensor,
        mUsedQ: cute.Tensor,
        B: cutlass.Int32,
        nc: cutlass.Int32,
        splits: cutlass.Int32,
        fold_k0: cutlass.Int32,
        capacity: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        dc = self.d_chunk
        ndc = self.n_d_chunks
        mma_qk = bh.make_trivial_tiled_mma(
            cutlass.BFloat16, cutlass.BFloat16,
            cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,
            cutlass.Float32, tcgen05.CtaGroup.ONE, (128, 8),
        )
        mma_pv = bh.make_trivial_tiled_mma(
            cutlass.BFloat16, cutlass.BFloat16,
            cute.nvgpu.OperandMajorMode.MN, cute.nvgpu.OperandMajorMode.K,
            cutlass.Float32, tcgen05.CtaGroup.ONE, (128, 8),
        )
        mma_pv_o = bh.make_trivial_tiled_mma(
            cutlass.BFloat16, cutlass.BFloat16,
            cute.nvgpu.OperandMajorMode.MN, cute.nvgpu.OperandMajorMode.K,
            cutlass.Float32, tcgen05.CtaGroup.ONE, (128, self.o_cols),
        )
        mma_qk32 = bh.make_trivial_tiled_mma(
            cutlass.BFloat16, cutlass.BFloat16,
            cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,
            cutlass.Float32, tcgen05.CtaGroup.ONE, (64, 32),
        )
        tiler_qk = (128, 8, dc)
        tiler_pv = (128, 8, 32)
        atom_k = bh.make_smem_layout_atom(
            bh.get_smem_layout_atom_ab(cute.nvgpu.OperandMajorMode.K, cutlass.BFloat16, (128, dc)),
            cutlass.BFloat16,
        )
        sK_layout = bh.tile_to_mma_shape(
            atom_k,
            cute.append(mma_qk.partition_shape_A(cute.dice(tiler_qk, (1, None, 1))), self.k_stages),
            order=(2, 1, 3),
        )
        sQ_layout = bh.make_smem_layout_b(mma_qk, tiler_qk, cutlass.BFloat16, ndc)
        sK32_layout = bh.tile_to_mma_shape(
            atom_k,
            cute.append(mma_qk32.partition_shape_B(cute.dice((64, 32, dc), (None, 1, 1))), 1),
            order=(2, 1, 3),
        )
        sV_layout = bh.make_smem_layout_a(mma_pv, tiler_pv, cutlass.BFloat16, self.sV_slots)
        sP_layout = bh.make_smem_layout_b(mma_pv, tiler_pv, cutlass.BFloat16, self.p_stages)

        tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_K, mK_tma = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op, mK, cute.select(sK32_layout, mode=[0, 1, 2]), (64, 32, dc), mma_qk32, (1, 1, 1, 1)
        )
        tma_Q, mQ_tma = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op, mQ, cute.select(sQ_layout, mode=[0, 1, 2]), tiler_qk, mma_qk, (1, 1, 1, 1)
        )
        tma_V, mV_tma = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op, mV, cute.select(sV_layout, mode=[0, 1, 2]), tiler_pv, mma_pv, (1, 1, 1, 1)
        )

        tx_k = cute.size_in_bytes(cutlass.BFloat16, cute.select(sK32_layout, mode=[0, 1, 2])) * 4
        tx_q = cute.size_in_bytes(cutlass.BFloat16, cute.select(sQ_layout, mode=[0, 1, 2])) * ndc
        tx_v = cute.size_in_bytes(cutlass.BFloat16, cute.select(sV_layout, mode=[0, 1, 2])) * self.v_gran

        @cute.struct
        class SS:
            mk: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.k_stages * 2], 8]
            mq: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]
            mv: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.v_stages * 2], 8]
            mqk: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 4], 8]
            mp: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.p_stages * 2], 8]
            mpv: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]
            mres: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]
            ta: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 1], 16]
            sDoRescale: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, self.p_stages * 2], 16]
            sAlpha: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, self.p_stages * 8], 16]
            sInv: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 8], 16]
            sS: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 128 * 9], 16]
            sK: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sK_layout)], 1024]
            sQ: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sQ_layout)], 1024]
            sV: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sV_layout)], 1024]
            sP: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sP_layout)], 1024]

        self.ss = SS
        grid_z = 1 if self.variant == 0 else nc
        self.kernel(
            mK_tma, mQ_tma, mV_tma, mOut, mLse, mP0, mL0, mTable, mUsedK, mUsedQ,
            tma_K, tma_Q, tma_V, mma_qk, mma_qk32, mma_pv, mma_pv_o,
            sK_layout, sK32_layout, sQ_layout, sV_layout, sP_layout,
            tx_k, tx_q, tx_v, B, nc, splits, capacity,
        ).launch(grid=(2 * self.d_splits, B, grid_z), block=(224, 1, 1), smem=SS.size_in_bytes(), stream=stream)

    @cute.jit
    def _qk_quad_step(self, mma_qk, tStS_0, tStS_1, tSrK, tSrQ, pk, skc, pqk, sqkp):
        pqk.producer_acquire(sqkp)
        for dc in cutlass.range_constexpr(self.n_d_chunks):
            pk.consumer_wait(skc)
            if sqkp.index == 0:
                fbh.gemm(mma_qk, tStS_0, tSrK[None, None, None, skc.index], tSrQ[None, None, None, dc], zero_init=(dc == 0))
            else:
                fbh.gemm(mma_qk, tStS_1, tSrK[None, None, None, skc.index], tSrQ[None, None, None, dc], zero_init=(dc == 0))
            pk.consumer_release(skc)
            skc.advance()
        pqk.producer_commit(sqkp)
        sqkp.advance()
        return skc, sqkp

    @cute.kernel
    def kernel(
        self, mK, mQ, mV, mOut, mLse, mP0, mL0, mTable, mUsedK, mUsedQ,
        tma_K, tma_Q, tma_V, mma_qk, mma_qk32, mma_pv, mma_pv_o,
        sK_layout, sK32_layout, sQ_layout, sV_layout, sP_layout,
        tx_k: cutlass.Constexpr[int], tx_q: cutlass.Constexpr[int], tx_v: cutlass.Constexpr[int],
        B: cutlass.Int32, nc: cutlass.Int32, splits: cutlass.Int32, capacity: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bx, b, c = cute.arch.block_idx()
        if cutlass.const_expr(self.d_splits == 1):
            kh = bx
            d_rank = cutlass.Int32(0)
            md_base = cutlass.Int32(0)
        else:
            kh = bx // self.d_splits
            d_rank = bx % self.d_splits
            md_base = d_rank * self.md_per_cta
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.ss)
        sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
        sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
        sV = storage.sV.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
        sP = storage.sP.get_tensor(sP_layout.outer, swizzle=sP_layout.inner)
        sS = storage.sS.get_tensor(cute.make_layout((128, 9), stride=(9, 1)))
        sAlpha = storage.sAlpha.get_tensor(cute.make_layout((self.p_stages, 8), stride=(8, 1)))
        sDoRescale = storage.sDoRescale.get_tensor(cute.make_layout((self.p_stages, 2), stride=(2, 1)))
        sInv = storage.sInv.get_tensor(cute.make_layout(8))

        nk = mUsedK[b] if cutlass.const_expr(self.has_uk) else capacity
        if cutlass.const_expr(self.has_uq):
            if mUsedQ[b] <= cutlass.Int32(0):
                nk = cutlass.Int32(0)

        cv = cute.make_layout((1, 1, 1, 1))
        t1 = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        tw5 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 32)
        tw64 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 64)
        twg0 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
        pk = pipeline.PipelineTmaUmma.create(
            num_stages=self.k_stages, producer_group=t1, consumer_group=t1,
            tx_count=tx_k, barrier_storage=storage.mk.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
        )
        pq = pipeline.PipelineTmaUmma.create(
            num_stages=1, producer_group=t1, consumer_group=t1,
            tx_count=tx_q, barrier_storage=storage.mq.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
        )
        pv = pipeline.PipelineTmaUmma.create(
            num_stages=self.v_stages, producer_group=t1, consumer_group=t1,
            tx_count=tx_v, barrier_storage=storage.mv.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
        )
        pqk = pipeline.PipelineUmmaAsync.create(
            num_stages=2, producer_group=t1, consumer_group=twg0,
            barrier_storage=storage.mqk.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
        )
        pp = pipeline.PipelineAsync.create(
            num_stages=self.p_stages, producer_group=tw64, consumer_group=tw5,
            barrier_storage=storage.mp.data_ptr(), defer_sync=True,
        )
        ppv = pipeline.PipelineUmmaAsync.create(
            num_stages=1, producer_group=t1, consumer_group=twg0,
            barrier_storage=storage.mpv.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
        )
        pres = pipeline.PipelineAsync.create(
            num_stages=1, producer_group=twg0, consumer_group=tw5,
            barrier_storage=storage.mres.data_ptr(), defer_sync=True,
        )
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        thr_qk = mma_qk.get_slice(0)
        thr_pv = mma_pv.get_slice(0)
        tm = utils.TmemAllocator(storage.ta.data_ptr(), barrier_for_retrieve=pipeline.NamedBarrier(1, 160))
        tm.allocate(32 if cutlass.const_expr(self.d_splits >= 2) else 64)
        if warp_idx < 4 or warp_idx == 5:
            tm.wait_for_alloc()
        tmem_ptr = tm.retrieve_ptr(cutlass.Float32)
        tStS_l = thr_qk.make_fragment_C(thr_qk.partition_shape_C((128, 8))).layout
        tOtO_l = thr_pv.make_fragment_C(thr_pv.partition_shape_C((128, 8))).layout
        tSrK = thr_qk.make_fragment_A(sK)
        tSrQ = thr_qk.make_fragment_B(sQ)
        tOrV = thr_pv.make_fragment_A(sV)
        tOrP = thr_pv.make_fragment_B(sP)
        sp_start = cutlass.Int32(0) if cutlass.const_expr(self.variant == 0) else c
        sp_end = cutlass.Int32(1) if cutlass.const_expr(self.variant == 0) else splits
        sp_step = cutlass.Int32(1) if cutlass.const_expr(self.variant == 0) else nc
        cp_kw = dict(cache_policy=cutlass.Int64(_EVICT_FIRST)) if self.evict_kv else {}
        num_grp: cutlass.Constexpr[int] = self.md_per_cta // self.v_gran
        stage_elems = 128 * self.d_chunk
        sub_elems = 32 * self.d_chunk

        if warp_idx == 4:
            gQ = cute.local_tile(mQ[None, None, kh, b], (8, self.d_chunk), (0, None))
            tQsQ, tQgQ = cpasync.tma_partition(
                tma_Q, 0, cute.make_layout(1),
                cute.group_modes(sQ, 0, 3), cute.group_modes(thr_qk.partition_B(gQ), 0, 3),
            )
            sqp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            skp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.k_stages)
            pq.producer_acquire(sqp)
            bq = pq.producer_get_barrier(sqp)
            for dc_i in cutlass.range_constexpr(self.n_d_chunks):
                cute.copy(
                    tma_Q, tQgQ[None, dc_i], tQsQ[None, dc_i],
                    tma_bar_ptr=bq, cache_policy=cutlass.Int64(_EVICT_LAST),
                )

            thr_qk32 = mma_qk32.get_slice(0)
            gK = cute.local_tile(mK[None, None, kh, None], (32, self.d_chunk, 1), (0, None, None))
            tKs_all = []
            for st in cutlass.range_constexpr(self.k_stages):
                row_tks = []
                for sub in cutlass.range_constexpr(4):
                    sK_sub = cute.make_tensor(
                        cute.recast_ptr(
                            storage.sK.data_ptr() + st * stage_elems + sub * sub_elems,
                            sK32_layout.inner,
                            dtype=cutlass.BFloat16,
                        ),
                        sK32_layout.outer,
                    )
                    tks_i, tKg = cpasync.tma_partition(
                        tma_K, 0, cute.make_layout(1),
                        cute.group_modes(sK_sub, 0, 3), cute.group_modes(thr_qk32.partition_B(gK), 0, 3),
                    )
                    row_tks.append(tks_i)
                tKs_all.append(row_tks)

            for sp in cutlass.range(sp_start, sp_end, sp_step, unroll=1):
                begin = sp * cutlass.Int32(512)
                if begin < nk:
                    end = nk if nk < begin + cutlass.Int32(512) else begin + cutlass.Int32(512)
                    first_quad = begin >> cutlass.Int32(7)
                    last_tile = (end - cutlass.Int32(1)) >> cutlass.Int32(5)
                    start_quad = last_tile >> cutlass.Int32(2)
                    n_quads = start_quad - first_quad + cutlass.Int32(1)
                    fsub = last_tile & cutlass.Int32(3)
                    for q_rev in cutlass.range(n_quads, unroll=1):
                        quad = start_quad - q_rev
                        is_first_q = q_rev == cutlass.Int32(0)
                        p0 = mTable[b, quad * 4]
                        p1 = mTable[b, quad * 4 + 1] if (not is_first_q or fsub >= cutlass.Int32(1)) else p0
                        p2 = mTable[b, quad * 4 + 2] if (not is_first_q or fsub >= cutlass.Int32(2)) else p0
                        p3 = mTable[b, quad * 4 + 3] if (not is_first_q or fsub >= cutlass.Int32(3)) else p0
                        for dc_i in cutlass.range_constexpr(self.n_d_chunks):
                            pk.producer_acquire(skp)
                            bk = pk.producer_get_barrier(skp)
                            for st in cutlass.range_constexpr(self.k_stages):
                                if skp.index == st:
                                    cute.copy(tma_K, tKg[None, 0, dc_i, p0], tKs_all[st][0][None, 0], tma_bar_ptr=bk, **cp_kw)
                                    cute.copy(tma_K, tKg[None, 0, dc_i, p1], tKs_all[st][1][None, 0], tma_bar_ptr=bk, **cp_kw)
                                    cute.copy(tma_K, tKg[None, 0, dc_i, p2], tKs_all[st][2][None, 0], tma_bar_ptr=bk, **cp_kw)
                                    cute.copy(tma_K, tKg[None, 0, dc_i, p3], tKs_all[st][3][None, 0], tma_bar_ptr=bk, **cp_kw)
                            skp.advance()

        elif warp_idx == 6:
            svp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.v_stages)
            gV = cute.local_tile(mV[None, None, kh, None], (128, 32, 1), (None, 0, None))
            tVs, tVg = cpasync.tma_partition(
                tma_V, 0, cute.make_layout(1),
                cute.group_modes(sV, 0, 3), cute.group_modes(thr_pv.partition_A(gV), 0, 3),
            )
            for sp in cutlass.range(sp_start, sp_end, sp_step, unroll=1):
                begin = sp * cutlass.Int32(512)
                if begin < nk:
                    end = nk if nk < begin + cutlass.Int32(512) else begin + cutlass.Int32(512)
                    first_tile = begin >> cutlass.Int32(5)
                    last_tile = (end - cutlass.Int32(1)) >> cutlass.Int32(5)
                    n_tiles = last_tile - first_tile + cutlass.Int32(1)
                    for t_rev in cutlass.range(n_tiles, unroll=1):
                        pt_v = mTable[b, last_tile - t_rev]
                        for g in cutlass.range_constexpr(num_grp):
                            pv.producer_acquire(svp)
                            bv = pv.producer_get_barrier(svp)
                            base_s = svp.index * self.v_gran
                            for sub in cutlass.range_constexpr(self.v_gran):
                                cute.copy(
                                    tma_V,
                                    tVg[None, 0, md_base + g * self.v_gran + sub, pt_v],
                                    tVs[None, base_s + sub],
                                    tma_bar_ptr=bv,
                                    **cp_kw,
                                )
                            svp.advance()

        elif warp_idx == 5:
            sqc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            skc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.k_stages)
            svc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.v_stages)
            sqkp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
            spc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.p_stages)
            spvp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            sresc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            tStS_0 = cute.make_tensor(tmem_ptr, tStS_l)
            tStS_1 = cute.make_tensor(tmem_ptr + 8, tStS_l)
            pq.consumer_wait(sqc)
            for sp in cutlass.range(sp_start, sp_end, sp_step, unroll=1):
                begin = sp * cutlass.Int32(512)
                if begin < nk:
                    end = nk if nk < begin + cutlass.Int32(512) else begin + cutlass.Int32(512)
                    first_quad = begin >> cutlass.Int32(7)
                    last_tile = (end - cutlass.Int32(1)) >> cutlass.Int32(5)
                    start_quad = last_tile >> cutlass.Int32(2)
                    n_quads = start_quad - first_quad + cutlass.Int32(1)
                    fsub = last_tile & cutlass.Int32(3)
                    skc, sqkp = self._qk_quad_step(mma_qk, tStS_0, tStS_1, tSrK, tSrQ, pk, skc, pqk, sqkp)
                    if cutlass.Int32(1) < n_quads:
                        skc, sqkp = self._qk_quad_step(mma_qk, tStS_0, tStS_1, tSrK, tSrQ, pk, skc, pqk, sqkp)
                    svc, spc, spvp, sresc = self._pv_step(
                        True, mma_pv, tmem_ptr, tOtO_l, tOrV, tOrP, sDoRescale,
                        pv, svc, pp, spc, ppv, spvp, pres, sresc,
                    )
                    for _rem in cutlass.range(fsub, unroll=1):
                        svc, spc, spvp, sresc = self._pv_step(
                            False, mma_pv, tmem_ptr, tOtO_l, tOrV, tOrP, sDoRescale,
                            pv, svc, pp, spc, ppv, spvp, pres, sresc,
                        )
                    for q_rev in cutlass.range(1, n_quads, unroll=1):
                        if q_rev + 1 < n_quads:
                            skc, sqkp = self._qk_quad_step(mma_qk, tStS_0, tStS_1, tSrK, tSrQ, pk, skc, pqk, sqkp)
                        for _sub in cutlass.range_constexpr(4):
                            svc, spc, spvp, sresc = self._pv_step(
                                False, mma_pv, tmem_ptr, tOtO_l, tOrV, tOrP, sDoRescale,
                                pv, svc, pp, spc, ppv, spvp, pres, sresc,
                            )
                    ppv.producer_acquire(spvp)
                    ppv.producer_commit(spvp)
                    spvp.advance()

        elif warp_idx < 4:
            wg0_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=128)
            sqkc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
            spp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.p_stages)
            spvc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            sresp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            tS_sub_0 = cute.make_tensor(tmem_ptr, tStS_l)[(None, None), 0, 0]
            tS_sub_1 = cute.make_tensor(tmem_ptr + 8, tStS_l)[(None, None), 0, 0]
            ld_atom_s = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(8)), cutlass.Float32)
            thr_ld_0 = tcgen05.make_tmem_copy(ld_atom_s, tS_sub_0).get_slice(tidx)
            thr_ld_1 = tcgen05.make_tmem_copy(ld_atom_s, tS_sub_1).get_slice(tidx)
            tScS_r = thr_ld_0.partition_D(thr_qk.partition_C(cute.make_identity_tensor((128, 8)))[(None, None), 0, 0])
            rS = cute.make_rmem_tensor(tScS_r.shape, cutlass.Float32)
            thr_pv_o = mma_pv_o.get_slice(0)
            tO_layout = thr_pv_o.make_fragment_C(thr_pv_o.partition_shape_C((128, self.o_cols))).layout
            tO_all = cute.make_tensor(tmem_ptr + 16, tO_layout)[(None, None), 0, 0]
            ld_atom_o = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(self.o_cols)), cutlass.Float32)
            st_atom_o = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(self.o_cols)), cutlass.Float32)
            thr_ld_o = tcgen05.make_tmem_copy(ld_atom_o, tO_all).get_slice(tidx)
            thr_st_o = tcgen05.make_tmem_copy(st_atom_o, tO_all).get_slice(tidx)
            rO = cute.make_rmem_tensor(
                thr_ld_o.partition_D(thr_pv_o.partition_C(cute.make_identity_tensor((128, self.o_cols)))[(None, None), 0, 0]).shape,
                cutlass.Float32,
            )
            tOgO_s = thr_ld_o.partition_S(tO_all)
            tOdO_d = thr_st_o.partition_D(tO_all)
            rState = cute.make_rmem_tensor((2,), cutlass.Float32)
            scale = cutlass.Float32(1.4426950408889634)
            ln2 = cutlass.Float32(0.6931471805599453)
            sm_h = tidx >> 3
            sm_c = tidx & 7
            row_base = cutlass.Int64(b) * cutlass.Int64(16) + cutlass.Int64(kh) * cutlass.Int64(8)

            for sp in cutlass.range(sp_start, sp_end, sp_step, unroll=1):
                begin = sp * cutlass.Int32(512)
                if begin < nk:
                    end = nk if nk < begin + cutlass.Int32(512) else begin + cutlass.Int32(512)
                    first_quad = begin >> cutlass.Int32(7)
                    last_tile = (end - cutlass.Int32(1)) >> cutlass.Int32(5)
                    start_quad = last_tile >> cutlass.Int32(2)
                    n_quads = start_quad - first_quad + cutlass.Int32(1)
                    fsub = last_tile & cutlass.Int32(3)
                    rState[0] = cutlass.Float32(-float("inf"))
                    rState[1] = cutlass.Float32(0.0)
                    kv_quad_base = start_quad * cutlass.Int32(128)
                    pqk.consumer_wait(sqkc)
                    cute.arch.fence_view_async_tmem_load()
                    if sqkc.index == 0:
                        cute.copy(thr_ld_0, thr_ld_0.partition_S(tS_sub_0), rS)
                    else:
                        cute.copy(thr_ld_1, thr_ld_1.partition_S(tS_sub_1), rS)
                    pqk.consumer_release(sqkc)
                    sqkc.advance()
                    for i in cutlass.range_constexpr(cute.size(rS)):
                        coord = tScS_r[i]
                        k_global = kv_quad_base + coord[0]
                        sS[coord[0], coord[1]] = rS[i] if k_global < end else cutlass.Float32(-float("inf"))
                    wg0_bar.arrive_and_wait()
                    if fsub == cutlass.Int32(3):
                        spp, spvc, sresp = self._softmax_step(True, 96, tidx, warp_idx, sm_h, sm_c, scale, rState, sS, sP, sAlpha, sDoRescale, rO, tOgO_s, tOdO_d, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp)
                        spp, spvc, sresp = self._softmax_step(False, 64, tidx, warp_idx, sm_h, sm_c, scale, rState, sS, sP, sAlpha, sDoRescale, rO, tOgO_s, tOdO_d, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp)
                        spp, spvc, sresp = self._softmax_step(False, 32, tidx, warp_idx, sm_h, sm_c, scale, rState, sS, sP, sAlpha, sDoRescale, rO, tOgO_s, tOdO_d, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp)
                        spp, spvc, sresp = self._softmax_step(False, 0, tidx, warp_idx, sm_h, sm_c, scale, rState, sS, sP, sAlpha, sDoRescale, rO, tOgO_s, tOdO_d, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp)
                    elif fsub == cutlass.Int32(2):
                        spp, spvc, sresp = self._softmax_step(True, 64, tidx, warp_idx, sm_h, sm_c, scale, rState, sS, sP, sAlpha, sDoRescale, rO, tOgO_s, tOdO_d, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp)
                        spp, spvc, sresp = self._softmax_step(False, 32, tidx, warp_idx, sm_h, sm_c, scale, rState, sS, sP, sAlpha, sDoRescale, rO, tOgO_s, tOdO_d, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp)
                        spp, spvc, sresp = self._softmax_step(False, 0, tidx, warp_idx, sm_h, sm_c, scale, rState, sS, sP, sAlpha, sDoRescale, rO, tOgO_s, tOdO_d, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp)
                    elif fsub == cutlass.Int32(1):
                        spp, spvc, sresp = self._softmax_step(True, 32, tidx, warp_idx, sm_h, sm_c, scale, rState, sS, sP, sAlpha, sDoRescale, rO, tOgO_s, tOdO_d, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp)
                        spp, spvc, sresp = self._softmax_step(False, 0, tidx, warp_idx, sm_h, sm_c, scale, rState, sS, sP, sAlpha, sDoRescale, rO, tOgO_s, tOdO_d, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp)
                    else:
                        spp, spvc, sresp = self._softmax_step(True, 0, tidx, warp_idx, sm_h, sm_c, scale, rState, sS, sP, sAlpha, sDoRescale, rO, tOgO_s, tOdO_d, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp)
                    for _q_rev in cutlass.range(1, n_quads, unroll=1):
                        pqk.consumer_wait(sqkc)
                        cute.arch.fence_view_async_tmem_load()
                        if sqkc.index == 0:
                            cute.copy(thr_ld_0, thr_ld_0.partition_S(tS_sub_0), rS)
                        else:
                            cute.copy(thr_ld_1, thr_ld_1.partition_S(tS_sub_1), rS)
                        pqk.consumer_release(sqkc)
                        sqkc.advance()
                        for i in cutlass.range_constexpr(cute.size(rS)):
                            coord = tScS_r[i]
                            sS[coord[0], coord[1]] = rS[i]
                        wg0_bar.arrive_and_wait()
                        spp, spvc, sresp = self._softmax_step(False, 96, tidx, warp_idx, sm_h, sm_c, scale, rState, sS, sP, sAlpha, sDoRescale, rO, tOgO_s, tOdO_d, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp)
                        spp, spvc, sresp = self._softmax_step(False, 64, tidx, warp_idx, sm_h, sm_c, scale, rState, sS, sP, sAlpha, sDoRescale, rO, tOgO_s, tOdO_d, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp)
                        spp, spvc, sresp = self._softmax_step(False, 32, tidx, warp_idx, sm_h, sm_c, scale, rState, sS, sP, sAlpha, sDoRescale, rO, tOgO_s, tOdO_d, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp)
                        spp, spvc, sresp = self._softmax_step(False, 0, tidx, warp_idx, sm_h, sm_c, scale, rState, sS, sP, sAlpha, sDoRescale, rO, tOgO_s, tOdO_d, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp)

                    if tidx < 64 and sm_c == 0:
                        sInv[sm_h] = cute.arch.rcp_approx(rState[1])
                        if cutlass.const_expr(self.d_splits == 1) or d_rank == cutlass.Int32(0):
                            lse_val = _mul_rn(_fma_rn(rState[0], scale, _lg2_ftz(rState[1])), ln2)
                            if cutlass.const_expr(self.variant == 0):
                                mLse[b, kh * 8 + sm_h] = lse_val
                            else:
                                mL0[row_base + cutlass.Int64(sm_h), cutlass.Int64(sp)] = lse_val
                    if cutlass.const_expr(self.wg0_pre):
                        wg0_bar.arrive_and_wait()
                    ppv.consumer_wait(spvc)
                    cute.arch.fence_view_async_tmem_load()
                    ppv.consumer_release(spvc)
                    spvc.advance()
                    cute.copy(thr_ld_o, tOgO_s, rO)
                    if cutlass.const_expr(not self.wg0_pre):
                        wg0_bar.arrive_and_wait()
                    for md in cutlass.range_constexpr(self.md_per_cta):
                        d_coord = (md_base + md) * 128 + tidx
                        for h in cutlass.range_constexpr(8):
                            val = _mul_rn(rO[md * 8 + h], sInv[h])
                            if cutlass.const_expr(self.variant == 0):
                                mOut[b, kh * 8 + h, d_coord] = _cvt_bf16_rn(val)
                            else:
                                mP0[row_base + cutlass.Int64(h), cutlass.Int64(sp), cutlass.Int64(d_coord)] = val
                elif cutlass.const_expr(self.variant == 0):
                    for md in cutlass.range_constexpr(self.md_per_cta):
                        d_coord = (md_base + md) * 128 + tidx
                        for h in cutlass.range_constexpr(8):
                            mOut[b, kh * 8 + h, d_coord] = cutlass.BFloat16(0.0)
                    if tidx < 8 and (cutlass.const_expr(self.d_splits == 1) or d_rank == cutlass.Int32(0)):
                        mLse[b, kh * 8 + tidx] = cutlass.Float32(-float("inf"))
                else:
                    if tidx < 8 and (cutlass.const_expr(self.d_splits == 1) or d_rank == cutlass.Int32(0)):
                        mL0[row_base + cutlass.Int64(tidx), cutlass.Int64(sp)] = cutlass.Float32(-float("inf"))

        cute.arch.barrier()
        if cutlass.const_expr(self.pdl_signal):
            cute.arch.griddepcontrol_launch_dependents()
        tm.relinquish_alloc_permit()
        tm.free(tmem_ptr)


def _get_dummies(device: torch.device) -> dict[str, torch.Tensor]:
    return get_decode_dummies(
        _DUMMIES, device, head_dim=512, with_gate=False, skip_store_on_capture=True,
    )


@functools.lru_cache(maxsize=64)
def _compile_kernel(
    variant: int, k_stages: int, p_stages: int, sV_slots: int, v_gran: int, maxreg_w45: int,
    evict_kv: bool, pdl_signal: bool, has_uk: bool, has_uq: bool, wg0_pre: bool,
    fold_prefix: bool, device_index: int, maxreg_wg0: int = 0,
):
    mod = DecodeSm100(
        variant=variant, k_stages=k_stages, p_stages=p_stages, sV_slots=sV_slots, v_gran=v_gran,
        maxreg_w45=maxreg_w45, evict_kv=evict_kv, pdl_signal=pdl_signal, has_uk=has_uk,
        has_uq=has_uq, wg0_pre=wg0_pre, fold_prefix=fold_prefix, maxreg_wg0=maxreg_wg0,
    )
    return compile_sm100_decode_kernel(
        mod=mod, head_dim=512, page_size=32, with_gate=False, capacity_sample=512,
        key_parts=("gemma4_decode_sm100", variant, k_stages, p_stages, sV_slots, v_gran, maxreg_w45,
                   evict_kv, pdl_signal, has_uk, has_uq, wg0_pre, fold_prefix, maxreg_wg0),
        source_files=(Path(__file__),), device_index=device_index,
    )


@functools.lru_cache(maxsize=64)
def _compile_q128_kernel(
    variant: int, d_splits: int, p_stages: int, sV_slots: int, v_gran: int, evict_kv: bool,
    pdl_signal: bool, has_uk: bool, has_uq: bool, wg0_pre: bool, device_index: int,
):
    mod = DecodeSm100Q128(
        variant=variant, d_splits=d_splits, d_chunk=256, k_stages=2, p_stages=p_stages,
        sV_slots=sV_slots, v_gran=v_gran, evict_kv=evict_kv, pdl_signal=pdl_signal,
        has_uk=has_uk, has_uq=has_uq, wg0_pre=wg0_pre,
    )
    return compile_sm100_decode_kernel(
        mod=mod, head_dim=512, page_size=32, with_gate=False, capacity_sample=512,
        key_parts=("gemma4_decode_sm100_q128", variant, d_splits, p_stages, sV_slots, v_gran,
                   evict_kv, pdl_signal, has_uk, has_uq, wg0_pre),
        source_files=(Path(__file__),), device_index=device_index,
    )


def select_sm100_decode_q128_d_splits(
    batch: int,
    splits: int,
    nc: int,
    variant: int,
    fold_prefix: bool,
    sm_count: int | None = None,
) -> int:
    """Return D-split count (2 or 4) when full-height M=128 QK fits in <= 1 SM wave, else 0."""
    if sm_count is None:
        sm_count = _arch_sm_count()
    if variant == 0 and batch <= 16 and 8 * batch <= sm_count:
        return 4
    if variant == 3 and not fold_prefix and batch == 1:
        if splits <= 8 and 8 * batch * nc <= sm_count:
            return 4
        if splits <= 16 and 4 * batch * nc <= sm_count:
            return 2
    return 0


def select_sm100_decode_plan(
    batch: int,
    capacity: int,
    splits: int,
    sm_count: int | None = None,
) -> tuple[int, int, int, int, int, bool, int, bool, bool, bool]:
    """Return (variant, p_stages, sV_slots, maxreg_w45, nc, pdl, merge_mode, use_merge6, wg0_pre, evict_kv)."""
    if sm_count is None:
        sm_count = _arch_sm_count()
    if splits == 1:
        if batch in (1, 2, 4) or 12 <= batch <= 32:
            return (0, 2, 10, 0, 1, False, 0, False, False, True)
        return (0, 3, 10, 0, 1, False, 0, False, False, True)

    if batch >= 48 and splits <= 16:
        if splits == 4 and batch == 48:
            return (4, 2, 8, 32, 1, False, 0, False, True, True)
        if splits == 4 and batch == 64:
            return (4, 3, 8, 32, 1, False, 0, False, False, True)
        if splits == 4 and batch == 128:
            return (4, 2, 10, 40, 1, False, 0, False, False, True)
        p_st = 3
        s_slots = 10 if (splits == 4 and batch == 96) else 8
        return (4, p_st, s_slots, 0, 1, False, 0, False, False, True)

    nc = select_decode_nc(batch, splits, sm_count)

    evict_kv = True
    wg0_pre = False
    if splits <= 4:
        if batch == 1:
            if splits == 4:
                p_st, s_slots, mreg, merge_mode, wg0_pre, evict_kv = (3, 10, 0, 10, False, True)
            else:
                p_st, s_slots, mreg, merge_mode, wg0_pre, evict_kv = (2, 10, 0, 10, True, False)
        elif batch == 2:
            p_st, s_slots, mreg, merge_mode, wg0_pre, evict_kv = (
                (3, 10, 0, 10, False, True) if splits == 4 else (3, 10, 0, 10, True, True)
            )
        elif batch == 4 and splits == 4:
            p_st, s_slots, mreg, merge_mode = (3, 10, 0, 10)
        elif batch <= 4:
            p_st, s_slots, mreg, merge_mode = (2, 10, 0, 18)
        elif batch == 8:
            p_st, s_slots, mreg, merge_mode = (3, 10, 64, 10)
        else:
            p_st, s_slots, mreg, merge_mode = (3, 10, 48, 10)
        use_m6 = False
    elif splits <= 16:
        if batch <= 2:
            p_st, s_slots, mreg, merge_mode = (3, 10, 0, 11)
        elif batch == 16:
            p_st, s_slots, mreg, merge_mode = (2, 8, 24, 34 if splits == 16 else 11)
        elif batch == 24:
            p_st, s_slots, mreg, merge_mode = (2, 8, 24, 12 if splits == 16 else 11)
            wg0_pre = (splits != 16)
        elif batch == 32:
            p_st, s_slots, mreg, merge_mode = (3, 8, 32, 11 if splits == 16 else 12)
        elif batch < 16:
            p_st, s_slots, mreg, merge_mode = (3, 8, 0, 12)
        else:
            p_st, s_slots, mreg, merge_mode = (3, 10, 48, 12)
        use_m6 = False
    elif splits <= 32:
        if batch == 8:
            p_st, s_slots, mreg, merge_mode, wg0_pre = (2, 8, 24, 13, True)
        elif batch == 16:
            p_st, s_slots, mreg, merge_mode = (2, 8, 24, 13)
        elif batch == 24:
            p_st, s_slots, mreg, merge_mode, wg0_pre = (3, 8, 32, 14, True)
        elif batch < 16:
            p_st, s_slots, mreg, merge_mode = (3, 8, 0, 13)
        else:
            p_st, s_slots, mreg, merge_mode = (3, 10, 48, 14)
        use_m6 = False
    elif splits <= 64:
        if batch == 4:
            p_st, s_slots, mreg, merge_mode = (2, 8, 24, 15)
        elif batch == 8:
            if splits == 64:
                p_st, s_slots, mreg, merge_mode, wg0_pre = (3, 8, 32, 15, False)
            else:
                p_st, s_slots, mreg, merge_mode, wg0_pre = (2, 8, 24, 15, True)
        else:
            p_st, s_slots, mreg, merge_mode = (3, 10, 48, 15)
        use_m6 = False
    else:
        if batch == 4 and splits >= 128:
            p_st, s_slots, mreg, merge_mode, wg0_pre = (2, 8, 24, 38, True)
        elif batch == 2 and splits >= 256:
            p_st, s_slots, mreg, merge_mode, wg0_pre = (2, 8, 24, 38, True)
        elif batch in (1, 2, 4):
            if splits >= 256:
                p_st, s_slots, mreg, merge_mode, wg0_pre = (2, 8, 24, 38, False)
            else:
                p_st, s_slots, mreg, merge_mode, wg0_pre = (2, 8, 24, 37, True)
        else:
            p_st, s_slots, mreg, merge_mode = (3, 10, 48, 16)
        use_m6 = False

    return (3, p_st, s_slots, mreg, nc, True, merge_mode, use_m6, wg0_pre, evict_kv)


def is_sm100_decode_eligible(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, output: torch.Tensor,
    page_table: torch.Tensor | None, region_size: int, tile_n: int, debug: bool, warp_merge: bool,
) -> bool:
    if not warp_merge or region_size != 512 or tile_n != 32:
        return False
    if q.ndim != 4 or q.stride(2) != 512 or q.stride(3) != 1 or (q.shape[0] > 1 and q.stride(0) % 8 != 0):
        return False
    for tensor in (k, v):
        if tensor.stride(-1) != 1 or any(s <= 0 or s % 8 for s in tensor.stride()[:-1]):
            return False
    return is_sm100_decode_eligible_common(
        q, k, v, output, page_table, head_dim=512, allowed_page_sizes=(32,), debug=debug,
        require_q_contiguous=False, is_sm100_fn=lambda dev: sm_capability(dev)[0] == 10,
    )


def select_sm100_decode_fold_k0(
    batch: int,
    capacity: int,
    splits: int,
    nc: int,
    variant: int,
) -> int:
    """Return CTA-0 contiguous prefix split count (0 or 2 <= k0 < splits) when beneficial."""
    if variant == 3:
        if batch == 32 and splits == 16 and nc == 2:
            return 8
        if batch == 24 and splits == 32 and nc == 2:
            return 16
        if batch == 16 and splits == 32 and nc == 4:
            return 8
        if batch == 8 and splits == 64 and nc == 8:
            return 8
    return 0


def select_sm100_decode_maxreg_wg0(
    batch: int,
    splits: int,
    variant: int,
) -> int:
    """Return WG0 register cap increase (0 uses compiler default) for tuned decode cells."""
    if variant == 4 and splits <= 4:
        if batch in (48, 64):
            return 184
        if batch >= 128:
            return 176
    if variant == 3:
        if splits <= 4:
            if batch == 1:
                return 176
            if batch == 2:
                return 192
            if batch == 4:
                return 208
        elif splits <= 16:
            if batch == 16:
                return 160
            if batch == 24:
                return 200
        elif splits <= 32:
            if batch == 16:
                return 160
            if batch == 24:
                return 184
        elif splits >= 128 and batch == 4:
            return 200
        elif splits >= 256 and batch == 2:
            return 184
    return 0


class Sm100Decode(Sm100DecodeBase):
    """Host launcher for SM100 tcgen05 decode + PDL `--fmad=false` merge."""

    _merge_error_prefix = "CUDA Gemma fast phase merge launch failed"

    def __init__(
        self,
        batch: int,
        capacity: int,
        region: int,
        has_uk: bool,
        has_uq: bool,
        device: torch.device,
        *,
        fold_k0: int | None = None,
    ):
        from .decode import library

        torch.cuda.set_device(self._device_index(device))
        splits = (capacity + region - 1) // region
        sm_count = _arch_sm_count(device)
        (
            variant,
            p_stages,
            sV_slots,
            maxreg_w45,
            nc,
            pdl,
            merge_mode,
            self.use_m6,
            wg0_pre,
            evict_kv,
        ) = select_sm100_decode_plan(batch, capacity, splits, sm_count=sm_count)
        resolved_fold_k0 = (
            select_sm100_decode_fold_k0(batch, capacity, splits, nc, variant)
            if fold_k0 is None
            else fold_k0
        )
        self._init_host_state(
            lib=library(),
            batch=batch,
            capacity=capacity,
            splits=splits,
            variant=variant,
            nc=nc,
            pdl=pdl,
            merge_mode=merge_mode,
            fold_k0=resolved_fold_k0,
            has_uk=has_uk,
            has_uq=has_uq,
            dummies=_get_dummies(device),
        )
        q128_d_splits = select_sm100_decode_q128_d_splits(
            batch, self.splits, self.nc, self.variant, self.fold_prefix, sm_count=sm_count,
        )
        if q128_d_splits > 0:
            q128_sv = 4 if q128_d_splits == 4 else 6
            q128_vg = 1 if q128_d_splits == 4 else 2
            self._fn = _compile_q128_kernel(
                self.variant, q128_d_splits, 4, q128_sv, q128_vg,
                False, self.pdl, has_uk, has_uq, True,
                self._device_index(device),
            )
        else:
            maxreg_wg0 = select_sm100_decode_maxreg_wg0(batch, self.splits, self.variant)
            self._fn = _compile_kernel(
                self.variant, 2, p_stages, sV_slots, 2, maxreg_w45, evict_kv,
                self.pdl, has_uk, has_uq, wg0_pre, self.fold_prefix,
                self._device_index(device), maxreg_wg0=maxreg_wg0,
            )

    def bind(
        self, inputs, output: torch.Tensor, lse: torch.Tensor,
        p0: torch.Tensor | None = None, l0: torch.Tensor | None = None,
    ) -> None:
        q, k, v, page_table, seqused_q, seqused_k = inputs
        b = self.batch
        tensor_args, p0_t, l0_t, ov, lv, _ = prepare_sm100_decode_views(
            q, k, v, output, lse, page_table, seqused_q, seqused_k,
            batch=b, head_dim=512, needs_workspace=self.needs_workspace,
            has_uk=self._has_uk, has_uq=self._has_uq, dummies=self._dummies, p0=p0, l0=l0,
        )
        self._bound_args = (*tensor_args, b, self.nc, self.splits, self.fold_k0, self.capacity)
        self._device = q.device
        self._merge_args = (
            self.merge_mode, int(self.use_m6), int(self.pdl),
            p0_t.data_ptr(), l0_t.data_ptr(), ov.data_ptr(), lv.data_ptr(),
            self.splits, b * 16, self.fold_k0,
        )

    def __call__(self, inputs, slices, output: torch.Tensor, lse: torch.Tensor):
        if self.needs_workspace:
            s0 = slices[0][1]
            p0, l0 = s0[3], s0[4]
        else:
            p0, l0 = None, None
        self.bind(inputs, output, lse, p0=p0, l0=l0)
        self.run()
