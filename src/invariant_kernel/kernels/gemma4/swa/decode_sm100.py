# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 Blackwell warp-specialized TMA+UMMA SWA1024/R128/KV32 0-ULP decode kernels."""

from __future__ import annotations

from pathlib import Path

import torch

from ...common.arch import sm_count
from ...common.cute_aot_cache import load_or_compile_cute_aot

try:
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import cpasync, tcgen05
    import cutlass.pipeline as pipeline
    import cutlass.utils as utils
    import cutlass.utils.blackwell_helpers as _cute_bh
    from cutlass._mlir import ir as _ir
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass.cutlass_dsl import dsl_user_op
    from flash_attn.cute import blackwell_helpers as _fa_bh
    from flash_attn.cute.cute_dsl_utils import to_cute_tensor
    from ...common import cute_ptx_math as _cute_ptx_math
    from ...common.cute_ptx_math import (
        _add_rn as _cute_add_rn,
        _cvt_bf16_rn as _cute_cvt_bf16_rn,
        _div_full as _cute_div_full,
        _ex2_ftz as _cute_ex2_ftz,
        _fma_rn as _cute_fma_rn,
        _mul_rn as _cute_mul_rn,
        _nv_logf as _cute_nv_logf,
        _sub_rn as _cute_sub_rn,
    )

    _HAS_CUTE_SM100 = True
except Exception:
    _HAS_CUTE_SM100 = False

_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453
_N_Q_HEADS = 16
_N_KV_HEADS = 8
_HEAD_DIM = 256
_VLLM_BLOCK_SIZE = 16

_CUTE_DECODE_EVICT_FIRST = 0x12F0000000000000


def _compiled_cache() -> dict[tuple, object]:
    cache = getattr(_compiled_cache, "_store", None)
    if cache is None:
        cache = {}
        _compiled_cache._store = cache
    return cache


def _can_use_cute_swa_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    output: torch.Tensor,
    lse: torch.Tensor,
) -> bool:
    if not _HAS_CUTE_SM100:
        return False
    return (
        q.dtype == torch.bfloat16
        and k.dtype == torch.bfloat16
        and v.dtype == torch.bfloat16
        and output.dtype == torch.bfloat16
        and lse.dtype == torch.float32
        and q.ndim == 3
        and output.ndim == 3
        and lse.ndim == 2
        and k.ndim == 4
        and v.ndim == 4
        and q.shape[1] == _N_Q_HEADS
        and q.shape[2] == _HEAD_DIM
        and q.stride(1) == _HEAD_DIM
        and q.stride(2) == 1
        and output.stride(1) == _HEAD_DIM
        and output.stride(2) == 1
        and lse.stride(1) == 1
        and q.stride(0) % 8 == 0
        and output.stride(0) % 8 == 0
        and q.data_ptr() % 16 == 0
        and output.data_ptr() % 16 == 0
        and lse.data_ptr() % 4 == 0
        and k.stride(3) == 1
        and v.stride(3) == 1
    )


if _HAS_CUTE_SM100:

    @dsl_user_op
    def _ld_shared_cluster_v4_f32(remote_addr, *, loc=None, ip=None):
        f32 = _ir.F32Type.get()
        ret_ty = _llvm.StructType.get_literal([f32, f32, f32, f32])
        addr_ir = remote_addr.ir_value(loc=loc, ip=ip)
        res = _llvm.inline_asm(
            ret_ty,
            [addr_ir],
            "ld.shared::cluster.v4.f32 {$0, $1, $2, $3}, [$4];",
            "=f,=f,=f,=f,r",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )
        v0 = cutlass.Float32(_llvm.extractvalue(f32, res, [0], loc=loc, ip=ip))
        v1 = cutlass.Float32(_llvm.extractvalue(f32, res, [1], loc=loc, ip=ip))
        v2 = cutlass.Float32(_llvm.extractvalue(f32, res, [2], loc=loc, ip=ip))
        v3 = cutlass.Float32(_llvm.extractvalue(f32, res, [3], loc=loc, ip=ip))
        return v0, v1, v2, v3

    class _DecodeSwaSm100Base:
        """Shared SM100 Blackwell TMA+UMMA SWA1024/R128/KV32 0-ULP decode primitives."""

        _q_stages: int = 1
        _is_persist: bool = False
        _is_cluster: bool = False

        def __init__(
            self,
            *,
            k_stages: int = 2,
            p_stages: int = 3,
            sV_slots: int = 8,
            maxreg_w45: int = 96,
            maxreg_wg0: int = 192,
            ev_k: bool = True,
            ev_v: bool = True,
        ):
            self.k_stages = k_stages
            self.p_stages = p_stages
            self.sV_slots = sV_slots
            self.v_stages = sV_slots // 2
            self.maxreg_w45 = maxreg_w45
            self.maxreg_wg0 = maxreg_wg0
            self.ev_k = ev_k
            self.ev_v = ev_v
            self.s_stride = 3

        @cute.jit
        def __call__(
            self,
            mQ: cute.Tensor,
            mK: cute.Tensor,
            mV: cute.Tensor,
            mOut: cute.Tensor,
            mLse: cute.Tensor,
            mTable: cute.Tensor,
            mQStart: cute.Tensor,
            mSeqLen: cute.Tensor,
            B: cutlass.Int32,
            stream,
        ):
            bh = _cute_bh
            mma_qk = bh.make_trivial_tiled_mma(
                cutlass.BFloat16,
                cutlass.BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
                cutlass.Float32,
                tcgen05.CtaGroup.ONE,
                (64, 8),
            )
            mma_qk16 = bh.make_trivial_tiled_mma(
                cutlass.BFloat16,
                cutlass.BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
                cutlass.Float32,
                tcgen05.CtaGroup.ONE,
                (64, 16),
            )
            mma_pv = bh.make_trivial_tiled_mma(
                cutlass.BFloat16,
                cutlass.BFloat16,
                cute.nvgpu.OperandMajorMode.MN,
                cute.nvgpu.OperandMajorMode.K,
                cutlass.Float32,
                tcgen05.CtaGroup.ONE,
                (128, 8),
            )
            mma_pv64 = bh.make_trivial_tiled_mma(
                cutlass.BFloat16,
                cutlass.BFloat16,
                cute.nvgpu.OperandMajorMode.MN,
                cute.nvgpu.OperandMajorMode.K,
                cutlass.Float32,
                tcgen05.CtaGroup.ONE,
                (64, 8),
            )
            tiler_qk = (64, 8, 256)
            tiler_pv = (128, 8, 32)
            atom_k = bh.make_smem_layout_atom(
                bh.get_smem_layout_atom_ab(
                    cute.nvgpu.OperandMajorMode.K, cutlass.BFloat16, (64, 256)
                ),
                cutlass.BFloat16,
            )
            sK_layout = bh.tile_to_mma_shape(
                atom_k,
                cute.append(
                    mma_qk.partition_shape_A(cute.dice(tiler_qk, (1, None, 1))),
                    self.k_stages,
                ),
                order=(2, 1, 3),
            )
            sK16_layout = bh.tile_to_mma_shape(
                atom_k,
                cute.append(
                    mma_qk16.partition_shape_B(cute.dice((64, 16, 256), (None, 1, 1))), 1
                ),
                order=(2, 1, 3),
            )
            sQ_layout = bh.make_smem_layout_b(
                mma_qk, tiler_qk, cutlass.BFloat16, self._q_stages
            )
            sV_layout = bh.make_smem_layout_a(
                mma_pv, tiler_pv, cutlass.BFloat16, self.sV_slots
            )
            sV64_layout = bh.make_smem_layout_a(mma_pv64, (64, 8, 16), cutlass.BFloat16, 1)
            sP_layout = bh.make_smem_layout_b(
                mma_pv, tiler_pv, cutlass.BFloat16, self.p_stages
            )

            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            tma_K, mK_tma = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op,
                mK,
                cute.select(sK16_layout, mode=[0, 1, 2]),
                (64, 16, 256),
                mma_qk16,
                (1, 1, 1, 1),
            )
            tma_V, mV_tma = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op,
                mV,
                cute.select(sV64_layout, mode=[0, 1, 2]),
                (64, 8, 16),
                mma_pv64,
                (1, 1, 1, 1),
            )
            tx_k = (
                cute.size_in_bytes(
                    cutlass.BFloat16, cute.select(sK16_layout, mode=[0, 1, 2])
                )
                * 4
            )
            tx_v = (
                cute.size_in_bytes(
                    cutlass.BFloat16, cute.select(sV64_layout, mode=[0, 1, 2])
                )
                * 8
            )

            if cutlass.const_expr(self._is_cluster):

                @cute.struct
                class SS:
                    mk: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.k_stages * 2], 8]
                    mq: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self._q_stages * 2], 8]
                    mv: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.v_stages * 2], 8]
                    mqk: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 4], 8]
                    mp: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.p_stages * 2], 8]
                    mpv: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]
                    mres: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]
                    ta: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 1], 16]
                    sDoRescale: cute.struct.Align[
                        cute.struct.MemRange[cutlass.Int32, self.p_stages * 2], 16
                    ]
                    sAlpha: cute.struct.Align[
                        cute.struct.MemRange[cutlass.Float32, self.p_stages * 8], 16
                    ]
                    sS: cute.struct.Align[
                        cute.struct.MemRange[cutlass.Float32, 64 * self.s_stride], 16
                    ]
                    sRegM: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 8], 16]
                    sRegL: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 8], 16]
                    sPeerML: cute.struct.Align[
                        cute.struct.MemRange[cutlass.Float32, self.max_peer_regs * 4], 16
                    ]
                    sPeerO: cute.struct.Align[
                        cute.struct.MemRange[cutlass.Float32, self.max_peer_regs * 128 * 4], 16
                    ]
                    sK: cute.struct.Align[
                        cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sK_layout)], 1024
                    ]
                    sQ: cute.struct.Align[
                        cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sQ_layout)], 1024
                    ]
                    sV: cute.struct.Align[
                        cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sV_layout)], 1024
                    ]
                    sP: cute.struct.Align[
                        cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sP_layout)], 128
                    ]

                self.ss = SS
                self.kernel(
                    mQ, mK_tma, mV_tma, mOut, mLse, mTable, mQStart, mSeqLen,
                    tma_K, tma_V, mma_qk, mma_qk16, mma_pv, mma_pv64,
                    sK_layout, sK16_layout, sQ_layout, sV_layout, sV64_layout, sP_layout,
                    tx_k, tx_v, B,
                ).launch(
                    grid=(self.cluster_size, 8, B),
                    block=(224, 1, 1),
                    cluster=(self.cluster_size, 1, 1),
                    smem=SS.size_in_bytes(),
                    stream=stream,
                )
            else:

                @cute.struct
                class SS:
                    mk: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.k_stages * 2], 8]
                    mq: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self._q_stages * 2], 8]
                    mv: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.v_stages * 2], 8]
                    mqk: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 4], 8]
                    mp: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.p_stages * 2], 8]
                    mpv: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]
                    mres: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]
                    ta: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 1], 16]
                    sDoRescale: cute.struct.Align[
                        cute.struct.MemRange[cutlass.Int32, self.p_stages * 2], 16
                    ]
                    sAlpha: cute.struct.Align[
                        cute.struct.MemRange[cutlass.Float32, self.p_stages * 8], 16
                    ]
                    sS: cute.struct.Align[
                        cute.struct.MemRange[cutlass.Float32, 64 * self.s_stride], 16
                    ]
                    sRegM: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 8], 16]
                    sRegL: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 8], 16]
                    sK: cute.struct.Align[
                        cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sK_layout)], 1024
                    ]
                    sQ: cute.struct.Align[
                        cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sQ_layout)], 1024
                    ]
                    sV: cute.struct.Align[
                        cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sV_layout)], 1024
                    ]
                    sP: cute.struct.Align[
                        cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sP_layout)], 128
                    ]

                self.ss = SS
                grid = (
                    (self.grid_ctas if (B * 8) > self.grid_ctas else (B * 8), 1, 1)
                    if cutlass.const_expr(self._is_persist)
                    else (8, B, 1)
                )
                self.kernel(
                    mQ, mK_tma, mV_tma, mOut, mLse, mTable, mQStart, mSeqLen,
                    tma_K, tma_V, mma_qk, mma_qk16, mma_pv, mma_pv64,
                    sK_layout, sK16_layout, sQ_layout, sV_layout, sV64_layout, sP_layout,
                    tx_k, tx_v, B,
                ).launch(
                    grid=grid,
                    block=(224, 1, 1),
                    smem=SS.size_in_bytes(),
                    stream=stream,
                )

        @cute.jit
        def _init_smem_tensors(self, storage, sK_layout, sQ_layout, sV_layout, sP_layout):
            sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
            sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
            sV = storage.sV.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
            sP = storage.sP.get_tensor(sP_layout.outer, swizzle=sP_layout.inner)
            sS = storage.sS.get_tensor(
                cute.make_layout((64, self.s_stride), stride=(self.s_stride, 1))
            )
            sAlpha = storage.sAlpha.get_tensor(
                cute.make_layout((self.p_stages, 8), stride=(8, 1))
            )
            sDoRescale = storage.sDoRescale.get_tensor(
                cute.make_layout((self.p_stages, 2), stride=(2, 1))
            )
            sRegM = storage.sRegM.get_tensor(cute.make_layout(8))
            sRegL = storage.sRegL.get_tensor(cute.make_layout(8))
            return sK, sQ, sV, sP, sS, sAlpha, sDoRescale, sRegM, sRegL

        @cute.jit
        def _init_pipelines(
            self,
            storage,
            tx_k: cutlass.Constexpr[int],
            tx_v: cutlass.Constexpr[int],
            q_stages: cutlass.Constexpr[int],
        ):
            cv = cute.make_layout((1, 1, 1, 1))
            tg1 = pipeline.CooperativeGroup(pipeline.Agent.Thread)
            tw32 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 32)
            tw5 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 32)
            twg0 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
            pk = pipeline.PipelineTmaUmma.create(
                num_stages=self.k_stages,
                producer_group=tg1,
                consumer_group=tg1,
                tx_count=tx_k,
                barrier_storage=storage.mk.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            pq = pipeline.PipelineAsync.create(
                num_stages=q_stages,
                producer_group=tw32 if cutlass.const_expr(q_stages == 2) else twg0,
                consumer_group=tg1,
                barrier_storage=storage.mq.data_ptr(),
                defer_sync=True,
            )
            pv = pipeline.PipelineTmaUmma.create(
                num_stages=self.v_stages,
                producer_group=tg1,
                consumer_group=tg1,
                tx_count=tx_v,
                barrier_storage=storage.mv.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            pqk = pipeline.PipelineUmmaAsync.create(
                num_stages=2,
                producer_group=tg1,
                consumer_group=twg0,
                barrier_storage=storage.mqk.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            pp = pipeline.PipelineAsyncUmma.create(
                num_stages=self.p_stages,
                producer_group=tw32,
                consumer_group=tg1,
                barrier_storage=storage.mp.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            ppv = pipeline.PipelineUmmaAsync.create(
                num_stages=1,
                producer_group=tg1,
                consumer_group=twg0,
                barrier_storage=storage.mpv.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            pres = pipeline.PipelineAsync.create(
                num_stages=1,
                producer_group=twg0,
                consumer_group=tw5,
                barrier_storage=storage.mres.data_ptr(),
                defer_sync=True,
            )
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()
            return pk, pq, pv, pqk, pp, ppv, pres

        @cute.jit
        def _init_tmem_and_frags(self, storage, warp_idx, mma_qk, mma_pv, sK, sQ, sV, sP):
            thr_qk = mma_qk.get_slice(0)
            thr_pv = mma_pv.get_slice(0)
            tm = utils.TmemAllocator(
                storage.ta.data_ptr(),
                barrier_for_retrieve=pipeline.NamedBarrier(1, 160),
            )
            tm.allocate(32)
            tm.relinquish_alloc_permit()
            if warp_idx < 4 or warp_idx == 5:
                tm.wait_for_alloc()
            tmem_ptr = tm.retrieve_ptr(cutlass.Float32)
            tStS_l = thr_qk.make_fragment_C(thr_qk.partition_shape_C((64, 8))).layout
            tOtO_l = thr_pv.make_fragment_C(thr_pv.partition_shape_C((128, 8))).layout
            tSrK = thr_qk.make_fragment_A(sK)
            tSrQ_all = thr_qk.make_fragment_B(sQ)
            tOrV = thr_pv.make_fragment_A(sV)
            tOrP = thr_pv.make_fragment_B(sP)
            return tm, tmem_ptr, thr_qk, thr_pv, tStS_l, tOtO_l, tSrK, tSrQ_all, tOrV, tOrP

        @cute.jit
        def _decode_seq_geom(self, mQStart, mSeqLen, b):
            q_start = mQStart[b]
            q_end = mQStart[b + 1]
            seq_len = mSeqLen[b]
            active = (q_end - q_start > cutlass.Int32(0)) and (seq_len > cutlass.Int32(0))
            query_abs = seq_len - cutlass.Int32(1)
            first_visible = (
                cutlass.Int32(0)
                if query_abs < cutlass.Int32(1024)
                else (query_abs - cutlass.Int32(1023))
            )
            first_region = first_visible >> cutlass.Int32(7)
            last_region = query_abs >> cutlass.Int32(7)
            num_regs = last_region - first_region + cutlass.Int32(1)
            first_tile_g = first_visible >> cutlass.Int32(5)
            last_tile_g = query_abs >> cutlass.Int32(5)
            max_page = (seq_len - cutlass.Int32(1)) >> cutlass.Int32(4)
            return (
                q_start,
                q_end,
                seq_len,
                active,
                query_abs,
                first_region,
                num_regs,
                first_tile_g,
                last_tile_g,
                max_page,
            )

        @cute.jit
        def _region_tile_bounds(self, r_abs, first_tile_g, last_tile_g):
            r_ft = r_abs * cutlass.Int32(4)
            r_lt = r_ft + cutlass.Int32(3)
            ft = r_ft if r_ft > first_tile_g else first_tile_g
            lt = r_lt if r_lt < last_tile_g else last_tile_g
            fp = ft >> cutlass.Int32(1)
            lp = lt >> cutlass.Int32(1)
            return ft, lt, fp, lp

        @cute.jit
        def _tma_k_regions(
            self,
            b,
            kh,
            reg_start,
            reg_count,
            first_tile_g,
            last_tile_g,
            max_page,
            mK,
            mTable,
            storage,
            mma_qk16,
            sK16_layout,
            tma_K,
            pk,
            skp,
        ):
            cp_k = (
                dict(cache_policy=cutlass.Int64(_CUTE_DECODE_EVICT_FIRST))
                if self.ev_k
                else {}
            )
            thr_qk16 = mma_qk16.get_slice(0)
            gK = cute.local_tile(mK[None, None, kh, None], (16, 256, 1), (None, 0, None))
            tKg_raw = cute.group_modes(thr_qk16.partition_B(gK), 0, 3)
            sK_0 = cute.make_tensor(
                cute.recast_ptr(
                    storage.sK.data_ptr(), sK16_layout.inner, dtype=cutlass.BFloat16
                ),
                sK16_layout.outer,
            )
            _, tKg = cpasync.tma_partition(
                tma_K, 0, cute.make_layout(1), cute.group_modes(sK_0, 0, 3), tKg_raw
            )
            k_parts = tuple(
                tuple(
                    cpasync.tma_partition(
                        tma_K,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(
                            cute.make_tensor(
                                cute.recast_ptr(
                                    storage.sK.data_ptr() + ks_i * 16384 + c_i * 4096,
                                    sK16_layout.inner,
                                    dtype=cutlass.BFloat16,
                                ),
                                sK16_layout.outer,
                            ),
                            0,
                            3,
                        ),
                        tKg_raw,
                    )[0]
                    for c_i in range(4)
                )
                for ks_i in range(self.k_stages)
            )
            for r_i in cutlass.range(0, reg_count, unroll=1):
                _, _, fp, lp = self._region_tile_bounds(
                    reg_start + r_i, first_tile_g, last_tile_g
                )
                for pair in cutlass.range(fp, lp + cutlass.Int32(1), unroll=1):
                    base_pg = pair * cutlass.Int32(4)
                    pg0 = base_pg if base_pg <= max_page else max_page
                    pg1 = (base_pg + 1) if (base_pg + 1) <= max_page else pg0
                    pg2 = (base_pg + 2) if (base_pg + 2) <= max_page else pg0
                    pg3 = (base_pg + 3) if (base_pg + 3) <= max_page else pg0
                    p0 = mTable[b, pg0]
                    p1 = mTable[b, pg1]
                    p2 = mTable[b, pg2]
                    p3 = mTable[b, pg3]
                    pk.producer_acquire(skp)
                    bk = pk.producer_get_barrier(skp)
                    for ks_i in cutlass.range_constexpr(self.k_stages):
                        if skp.index == ks_i:
                            cute.copy(
                                tma_K, tKg[None, 0, 0, p0], k_parts[ks_i][0][None, 0], tma_bar_ptr=bk, **cp_k
                            )
                            cute.copy(
                                tma_K, tKg[None, 0, 0, p1], k_parts[ks_i][1][None, 0], tma_bar_ptr=bk, **cp_k
                            )
                            cute.copy(
                                tma_K, tKg[None, 0, 0, p2], k_parts[ks_i][2][None, 0], tma_bar_ptr=bk, **cp_k
                            )
                            cute.copy(
                                tma_K, tKg[None, 0, 0, p3], k_parts[ks_i][3][None, 0], tma_bar_ptr=bk, **cp_k
                            )
                    skp.advance()
            return skp

        @cute.jit
        def _tma_v_regions(
            self,
            b,
            kh,
            reg_start,
            reg_count,
            first_tile_g,
            last_tile_g,
            max_page,
            mV,
            mTable,
            storage,
            mma_pv64,
            sV64_layout,
            tma_V,
            pv,
            svp,
        ):
            cp_v = (
                dict(cache_policy=cutlass.Int64(_CUTE_DECODE_EVICT_FIRST))
                if self.ev_v
                else {}
            )
            thr_pv64 = mma_pv64.get_slice(0)
            gV = cute.local_tile(mV[None, None, kh, None], (64, 16, 1), (None, 0, None))
            tVg_raw = cute.group_modes(thr_pv64.partition_A(gV), 0, 3)
            sV_tmp = cute.make_tensor(
                cute.recast_ptr(
                    storage.sV.data_ptr(), sV64_layout.inner, dtype=cutlass.BFloat16
                ),
                sV64_layout.outer,
            )
            _, tVg = cpasync.tma_partition(
                tma_V, 0, cute.make_layout(1), cute.group_modes(sV_tmp, 0, 3), tVg_raw
            )
            v_parts = tuple(
                tuple(
                    (
                        cpasync.tma_partition(
                            tma_V,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(
                                cute.make_tensor(
                                    cute.recast_ptr(
                                        storage.sV.data_ptr() + vs_i * 8192 + d_blk * 2048,
                                        sV64_layout.inner,
                                        dtype=cutlass.BFloat16,
                                    ),
                                    sV64_layout.outer,
                                ),
                                0,
                                3,
                            ),
                            tVg_raw,
                        )[0],
                        cpasync.tma_partition(
                            tma_V,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(
                                cute.make_tensor(
                                    cute.recast_ptr(
                                        storage.sV.data_ptr() + vs_i * 8192 + d_blk * 2048 + 1024,
                                        sV64_layout.inner,
                                        dtype=cutlass.BFloat16,
                                    ),
                                    sV64_layout.outer,
                                ),
                                0,
                                3,
                            ),
                            tVg_raw,
                        )[0],
                    )
                    for d_blk in range(4)
                )
                for vs_i in range(self.v_stages)
            )
            for r_i in cutlass.range(0, reg_count, unroll=1):
                ft, lt, _, _ = self._region_tile_bounds(
                    reg_start + r_i, first_tile_g, last_tile_g
                )
                for tile_idx in cutlass.range(ft, lt + cutlass.Int32(1), unroll=1):
                    pg0 = tile_idx * cutlass.Int32(2)
                    pg1 = pg0 + cutlass.Int32(1)
                    p0 = mTable[b, pg0]
                    p1 = mTable[b, pg1] if pg1 <= max_page else p0
                    pv.producer_acquire(svp)
                    bv = pv.producer_get_barrier(svp)
                    for vs_i in cutlass.range_constexpr(self.v_stages):
                        if svp.index == vs_i:
                            for d_blk in cutlass.range_constexpr(4):
                                cute.copy(
                                    tma_V,
                                    tVg[None, 0, d_blk, p0],
                                    v_parts[vs_i][d_blk][0][None, 0],
                                    tma_bar_ptr=bv,
                                    **cp_v,
                                )
                                cute.copy(
                                    tma_V,
                                    tVg[None, 0, d_blk, p1],
                                    v_parts[vs_i][d_blk][1][None, 0],
                                    tma_bar_ptr=bv,
                                    **cp_v,
                                )
                    svp.advance()
            return svp

        @cute.jit
        def _qk_gemm_step(self, mma_qk, tStS_0, tStS_1, tSrK, tSrQ, pk, skc, pqk, sqkp):
            pk.consumer_wait(skc)
            pqk.producer_acquire(sqkp)
            _fa_bh.gemm(
                mma_qk,
                tStS_0 if sqkp.index == 0 else tStS_1,
                tSrK[None, None, None, skc.index],
                tSrQ,
                zero_init=True,
            )
            pk.consumer_release(skc)
            skc.advance()
            pqk.producer_commit(sqkp)
            sqkp.advance()
            return skc, sqkp

        @cute.jit
        def _pv_step(
            self,
            is_first_pv: cutlass.Constexpr[bool],
            tidx,
            v_tile,
            last_tile_g,
            seq_len,
            sV_ptr,
            sV64_layout,
            mma_pv,
            tmem_ptr,
            tOtO_l,
            tOrV,
            tOrP,
            sDoRescale,
            pipe_v,
            st_v_c,
            pipe_p,
            st_p_c,
            pipe_pv,
            st_pv_p,
            pipe_res,
            st_res_c,
        ):
            pipe_p.consumer_wait(st_p_c)
            p_slot = st_p_c.index
            if not is_first_pv:
                if sDoRescale[p_slot, 0] != 0:
                    pipe_pv.producer_acquire(st_pv_p)
                    pipe_pv.producer_commit(st_pv_p)
                    st_pv_p.advance()
                    pipe_res.consumer_wait(st_res_c)
                    pipe_res.consumer_release(st_res_c)
                    st_res_c.advance()
            pipe_v.consumer_wait(st_v_c)
            vs_i = st_v_c.index
            if (v_tile == last_tile_g) and (
                (seq_len & cutlass.Int32(15)) != cutlass.Int32(0)
            ):
                # Guard 0.0 * NaN/Inf on partial last pages by zeroing padded rows before UMMA.
                lane = tidx & cutlass.Int32(31)
                valid_toks = seq_len - last_tile_g * cutlass.Int32(32)
                for vs_k in cutlass.range_constexpr(self.v_stages):
                    if vs_i == vs_k:
                        for half in cutlass.range_constexpr(2):
                            h_lo = half * 16
                            for d_blk in cutlass.range_constexpr(4):
                                sV64_p = cute.make_tensor(
                                    cute.recast_ptr(
                                        sV_ptr + vs_k * 8192 + d_blk * 2048 + half * 1024,
                                        sV64_layout.inner,
                                        dtype=cutlass.BFloat16,
                                    ),
                                    sV64_layout.outer,
                                )
                                for r in cutlass.range(0, 16, unroll=1):
                                    if h_lo + r >= valid_toks:
                                        sV64_p[((lane, r), 0, 0, 0)] = cutlass.BFloat16(0.0)
                                        sV64_p[((lane + 32, r), 0, 0, 0)] = cutlass.BFloat16(
                                            0.0
                                        )
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
            base_s = vs_i * 2
            for md in cutlass.range_constexpr(2):
                tOm = cute.make_tensor(tmem_ptr + 16 + md * 8, tOtO_l)
                _fa_bh.gemm(
                    mma_pv,
                    tOm,
                    tOrV[None, None, None, base_s + md],
                    tOrP[None, None, None, p_slot],
                    zero_init=is_first_pv,
                )
            pipe_v.consumer_release(st_v_c)
            st_v_c.advance()
            pipe_p.consumer_release(st_p_c)
            st_p_c.advance()
            return st_v_c, st_p_c, st_pv_p, st_res_c

        @cute.jit
        def _umma_regions(
            self,
            tidx,
            reg_start,
            reg_count,
            first_tile_g,
            last_tile_g,
            seq_len,
            sV_ptr,
            sV64_layout,
            mma_qk,
            mma_pv,
            tmem_ptr,
            tStS_0,
            tStS_1,
            tOtO_l,
            tSrK,
            tSrQ,
            tOrV,
            tOrP,
            sDoRescale,
            pk,
            skc,
            pv,
            svc,
            pqk,
            sqkp,
            pp,
            spc,
            ppv,
            spvp,
            pres,
            sresc,
        ):
            for r_i in cutlass.range(0, reg_count, unroll=1):
                ft, lt, fp, lp = self._region_tile_bounds(
                    reg_start + r_i, first_tile_g, last_tile_g
                )
                v_tile = ft
                skc, sqkp = self._qk_gemm_step(
                    mma_qk, tStS_0, tStS_1, tSrK, tSrQ, pk, skc, pqk, sqkp
                )
                if (fp + cutlass.Int32(1)) <= lp:
                    skc, sqkp = self._qk_gemm_step(
                        mma_qk, tStS_0, tStS_1, tSrK, tSrQ, pk, skc, pqk, sqkp
                    )
                if (ft & cutlass.Int32(1)) == cutlass.Int32(0):
                    svc, spc, spvp, sresc = self._pv_step(
                        True, tidx, v_tile, last_tile_g, seq_len, sV_ptr, sV64_layout,
                        mma_pv, tmem_ptr, tOtO_l, tOrV, tOrP, sDoRescale,
                        pv, svc, pp, spc, ppv, spvp, pres, sresc,
                    )
                    v_tile = v_tile + cutlass.Int32(1)
                    if (fp * cutlass.Int32(2) + cutlass.Int32(1)) <= lt:
                        svc, spc, spvp, sresc = self._pv_step(
                            False, tidx, v_tile, last_tile_g, seq_len, sV_ptr, sV64_layout,
                            mma_pv, tmem_ptr, tOtO_l, tOrV, tOrP, sDoRescale,
                            pv, svc, pp, spc, ppv, spvp, pres, sresc,
                        )
                        v_tile = v_tile + cutlass.Int32(1)
                else:
                    svc, spc, spvp, sresc = self._pv_step(
                        True, tidx, v_tile, last_tile_g, seq_len, sV_ptr, sV64_layout,
                        mma_pv, tmem_ptr, tOtO_l, tOrV, tOrP, sDoRescale,
                        pv, svc, pp, spc, ppv, spvp, pres, sresc,
                    )
                    v_tile = v_tile + cutlass.Int32(1)
                for pair in cutlass.range(fp + cutlass.Int32(1), lp + cutlass.Int32(1), unroll=1):
                    svc, spc, spvp, sresc = self._pv_step(
                        False, tidx, v_tile, last_tile_g, seq_len, sV_ptr, sV64_layout,
                        mma_pv, tmem_ptr, tOtO_l, tOrV, tOrP, sDoRescale,
                        pv, svc, pp, spc, ppv, spvp, pres, sresc,
                    )
                    v_tile = v_tile + cutlass.Int32(1)
                    if (pair + cutlass.Int32(1)) <= lp:
                        skc, sqkp = self._qk_gemm_step(
                            mma_qk, tStS_0, tStS_1, tSrK, tSrQ, pk, skc, pqk, sqkp
                        )
                    if (pair * cutlass.Int32(2) + cutlass.Int32(1)) <= lt:
                        svc, spc, spvp, sresc = self._pv_step(
                            False, tidx, v_tile, last_tile_g, seq_len, sV_ptr, sV64_layout,
                            mma_pv, tmem_ptr, tOtO_l, tOrV, tOrP, sDoRescale,
                            pv, svc, pp, spc, ppv, spvp, pres, sresc,
                        )
                        v_tile = v_tile + cutlass.Int32(1)
                ppv.producer_acquire(spvp)
                ppv.producer_commit(spvp)
                spvp.advance()
            return skc, svc, sqkp, spc, spvp, sresc

        @cute.jit
        def _softmax_step_32t(
            self,
            is_first_in_reg: cutlass.Constexpr[bool],
            row_base,
            tile_abs,
            seq_len,
            query_abs,
            tidx,
            sm_h,
            sm_c,
            scale,
            r_m,
            r_l,
            sS,
            sP,
            sAlpha,
            sDoRescale,
            rO0,
            tOgO_0,
            tOdO_0,
            rO1,
            tOgO_1,
            tOdO_1,
            thr_ld_o,
            thr_st_o,
            wg0_bar,
            pipe_p,
            st_p_p,
            pipe_pv,
            st_pv_c,
            pipe_res,
            st_res_p,
        ):
            p_slot = st_p_p.index
            if tidx < 32:
                pipe_p.producer_acquire(st_p_p)
                c0 = sm_c & 1
                c1 = (sm_c >> 1) & 1
                c2 = (sm_c >> 2) & 1
                c3 = sm_c >> 3
                col0 = (c0 << 2) + (c1 << 1) + (c2 << 4) + (c3 << 3)
                col1 = col0 + cutlass.Int32(1)
                kv0 = tile_abs + col0
                kv1 = kv0 + cutlass.Int32(1)
                in0 = (
                    (kv0 < seq_len)
                    and (kv0 <= query_abs)
                    and ((query_abs - kv0) < cutlass.Int32(1024))
                )
                in1 = (
                    (kv1 < seq_len)
                    and (kv1 <= query_abs)
                    and ((query_abs - kv1) < cutlass.Int32(1024))
                )
                v0 = (
                    _cute_mul_rn(sS[row_base + col0, sm_h], scale)
                    if in0
                    else cutlass.Float32(-float("inf"))
                )
                v1 = (
                    _cute_mul_rn(sS[row_base + col1, sm_h], scale)
                    if in1
                    else cutlass.Float32(-float("inf"))
                )
                m_val = cute.arch.fmax(v0, v1)
                if not is_first_in_reg:
                    m_val = cute.arch.fmax(r_m, m_val)
                for off in cutlass.range_constexpr(4):
                    m_val = cute.arch.fmax(
                        m_val,
                        cute.arch.shuffle_sync_bfly(
                            m_val, offset=1 << off, mask=-1, mask_and_clamp=31
                        ),
                    )
                safe = (
                    cutlass.Float32(0.0)
                    if m_val == cutlass.Float32(-float("inf"))
                    else m_val
                )
                a = cutlass.Float32(0.0)
                prev_m = r_m
                if not is_first_in_reg:
                    a = (
                        _cute_ex2_ftz(_cute_sub_rn(prev_m, safe))
                        if prev_m > cutlass.Float32(-float("inf"))
                        else cutlass.Float32(0.0)
                    )
                e0 = _cute_ex2_ftz(_cute_sub_rn(v0, safe))
                e1 = _cute_ex2_ftz(_cute_sub_rn(v1, safe))
                sP[((sm_h, col0 & 15), 0, col0 >> 4, p_slot)] = _cute_cvt_bf16_rn(e0)
                sP[((sm_h, col1 & 15), 0, col1 >> 4, p_slot)] = _cute_cvt_bf16_rn(e1)
                s_val = _cute_add_rn(e0, e1)
                for off in cutlass.range_constexpr(4):
                    s_val = _cute_add_rn(
                        s_val,
                        cute.arch.shuffle_sync_bfly(
                            s_val, offset=1 << off, mask=-1, mask_and_clamp=31
                        ),
                    )
                if not is_first_in_reg:
                    s_val = _cute_fma_rn(r_l, a, s_val)
                r_m = m_val
                r_l = s_val
                if not is_first_in_reg:
                    if sm_c == 0:
                        sAlpha[p_slot, sm_h] = a
                    need_res = (a != cutlass.Float32(1.0)) and (
                        prev_m > cutlass.Float32(-float("inf"))
                    )
                    any_res = cute.arch.vote_any_sync(need_res)
                    if tidx == 0:
                        sDoRescale[p_slot, 0] = 1 if any_res else 0
                cute.arch.fence_proxy("async.shared", space="cta")
                pipe_p.producer_commit(st_p_p)
            st_p_p.advance()
            if not is_first_in_reg:
                wg0_bar.arrive_and_wait()
                if sDoRescale[p_slot, 0] != 0:
                    pipe_pv.consumer_wait(st_pv_c)
                    pipe_pv.consumer_release(st_pv_c)
                    st_pv_c.advance()
                    cute.copy(thr_ld_o, tOgO_0, rO0)
                    cute.copy(thr_ld_o, tOgO_1, rO1)
                    cute.arch.fence_view_async_tmem_load()
                    a0 = sAlpha[p_slot, 0]
                    a1 = sAlpha[p_slot, 1]
                    rO0[0] = _cute_mul_rn(rO0[0], a0)
                    rO0[1] = _cute_mul_rn(rO0[1], a1)
                    rO1[0] = _cute_mul_rn(rO1[0], a0)
                    rO1[1] = _cute_mul_rn(rO1[1], a1)
                    cute.copy(thr_st_o, rO0, tOdO_0)
                    cute.copy(thr_st_o, rO1, tOdO_1)
                    cute.arch.fence_view_async_tmem_store()
                    pipe_res.producer_acquire(st_res_p)
                    pipe_res.producer_commit(st_res_p)
                    st_res_p.advance()
            return r_m, r_l, st_p_p, st_pv_c, st_res_p

        @cute.jit
        def _wg0_load_q_128t(self, mQ, sQ, q_start, kh, tidx, pq):
            sqp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            pq.producer_acquire(sqp)
            for q_i in cutlass.range_constexpr(4):
                elem = q_i * 128 + tidx
                n = elem >> 8
                k_col = elem & 255
                sQ[((n, k_col & 15), 0, ((k_col >> 4) & 3, k_col >> 6), 0)] = mQ[
                    q_start, kh * 2 + n, k_col
                ]
            cute.arch.fence_proxy("async.shared", space="cta")
            pq.producer_commit(sqp)

        @cute.jit
        def _wg0_setup_tmem_copies(self, tidx, tmem_ptr, thr_qk, thr_pv, tStS_l):
            tS_sub_0 = cute.make_tensor(tmem_ptr, tStS_l)[(None, None), 0, 0]
            tS_sub_1 = cute.make_tensor(tmem_ptr + 8, tStS_l)[(None, None), 0, 0]
            ld_atom_s = cute.make_copy_atom(
                tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(1)), cutlass.Float32
            )
            thr_ld_0 = tcgen05.make_tmem_copy(ld_atom_s, tS_sub_0).get_slice(tidx)
            tScS_r = thr_ld_0.partition_D(
                thr_qk.partition_C(cute.make_identity_tensor((64, 8)))[(None, None), 0, 0]
            )
            rS = cute.make_rmem_tensor(tScS_r.shape, cutlass.Float32)
            tO8_l = thr_pv.make_fragment_C(thr_pv.partition_shape_C((128, 8))).layout
            tO_0_t = cute.local_tile(
                cute.make_tensor(tmem_ptr + 16, tO8_l)[(None, None), 0, 0], (128, 2), (0, 0)
            )
            tO_1_t = cute.local_tile(
                cute.make_tensor(tmem_ptr + 24, tO8_l)[(None, None), 0, 0], (128, 2), (0, 0)
            )
            ld_atom_o = cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(2)), cutlass.Float32
            )
            st_atom_o = cute.make_copy_atom(
                tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(2)), cutlass.Float32
            )
            thr_ld_o = tcgen05.make_tmem_copy(ld_atom_o, tO_0_t).get_slice(tidx)
            thr_st_o = tcgen05.make_tmem_copy(st_atom_o, tO_0_t).get_slice(tidx)
            id_t = cute.local_tile(
                thr_pv.partition_C(cute.make_identity_tensor((128, 8)))[(None, None), 0, 0],
                (128, 2),
                (0, 0),
            )
            rO0 = cute.make_rmem_tensor(thr_ld_o.partition_D(id_t).shape, cutlass.Float32)
            rO1 = cute.make_rmem_tensor(thr_ld_o.partition_D(id_t).shape, cutlass.Float32)
            tOgO_0 = thr_ld_o.partition_S(tO_0_t)
            tOgO_1 = thr_ld_o.partition_S(tO_1_t)
            tOdO_0 = thr_st_o.partition_D(tO_0_t)
            tOdO_1 = thr_st_o.partition_D(tO_1_t)
            return (
                tS_sub_0, tS_sub_1, thr_ld_0, tScS_r, rS,
                thr_ld_o, thr_st_o, rO0, rO1, tOgO_0, tOgO_1, tOdO_0, tOdO_1,
            )

        @cute.jit
        def _wg0_load_s_to_smem(
            self, pqk, sqkc, thr_ld_0, tS_sub_0, tS_sub_1, rS, tScS_r, sS, wg0_bar
        ):
            pqk.consumer_wait(sqkc)
            cute.copy(
                thr_ld_0,
                thr_ld_0.partition_S(tS_sub_0 if sqkc.index == 0 else tS_sub_1),
                rS,
            )
            cute.arch.fence_view_async_tmem_load()
            pqk.consumer_release(sqkc)
            sqkc.advance()
            for i in cutlass.range_constexpr(cute.size(rS)):
                coord = tScS_r[i]
                if coord[1] < 2:
                    sS[coord[0], coord[1]] = rS[i]
            wg0_bar.arrive_and_wait()
            return sqkc

        @cute.jit
        def _wg0_run_region(
            self,
            r_abs,
            first_tile_g,
            last_tile_g,
            seq_len,
            query_abs,
            tidx,
            sm_h,
            sm_c,
            scale,
            sS,
            sP,
            sAlpha,
            sDoRescale,
            sRegM,
            sRegL,
            tS_sub_0,
            tS_sub_1,
            thr_ld_0,
            tScS_r,
            rS,
            rO0,
            tOgO_0,
            tOdO_0,
            rO1,
            tOgO_1,
            tOdO_1,
            thr_ld_o,
            thr_st_o,
            wg0_bar,
            pqk,
            sqkc,
            pp,
            spp,
            ppv,
            spvc,
            pres,
            sresp,
        ):
            ft, lt, fp, lp = self._region_tile_bounds(r_abs, first_tile_g, last_tile_g)
            r_m = cutlass.Float32(-float("inf"))
            r_l = cutlass.Float32(0.0)
            sqkc = self._wg0_load_s_to_smem(
                pqk, sqkc, thr_ld_0, tS_sub_0, tS_sub_1, rS, tScS_r, sS, wg0_bar
            )
            ti0_f = fp * cutlass.Int32(2)
            ti1_f = ti0_f + cutlass.Int32(1)
            if (ft & cutlass.Int32(1)) == cutlass.Int32(0):
                r_m, r_l, spp, spvc, sresp = self._softmax_step_32t(
                    True, 0, ti0_f * cutlass.Int32(32), seq_len, query_abs, tidx, sm_h, sm_c,
                    scale, r_m, r_l, sS, sP, sAlpha, sDoRescale, rO0, tOgO_0, tOdO_0, rO1,
                    tOgO_1, tOdO_1, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp,
                )
                if ti1_f <= lt:
                    r_m, r_l, spp, spvc, sresp = self._softmax_step_32t(
                        False, 32, ti1_f * cutlass.Int32(32), seq_len, query_abs, tidx, sm_h, sm_c,
                        scale, r_m, r_l, sS, sP, sAlpha, sDoRescale, rO0, tOgO_0, tOdO_0, rO1,
                        tOgO_1, tOdO_1, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp,
                    )
            else:
                r_m, r_l, spp, spvc, sresp = self._softmax_step_32t(
                    True, 32, ti1_f * cutlass.Int32(32), seq_len, query_abs, tidx, sm_h, sm_c,
                    scale, r_m, r_l, sS, sP, sAlpha, sDoRescale, rO0, tOgO_0, tOdO_0, rO1,
                    tOgO_1, tOdO_1, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp,
                )
                # Prevent warps 1..3 from advancing into pair=fp+1 and
                # overwriting sS[32..63] before warp 0 finishes reading it.
                wg0_bar.arrive_and_wait()
            for pair in cutlass.range(fp + cutlass.Int32(1), lp + cutlass.Int32(1), unroll=1):
                sqkc = self._wg0_load_s_to_smem(
                    pqk, sqkc, thr_ld_0, tS_sub_0, tS_sub_1, rS, tScS_r, sS, wg0_bar
                )
                ti0 = pair * cutlass.Int32(2)
                ti1 = ti0 + cutlass.Int32(1)
                r_m, r_l, spp, spvc, sresp = self._softmax_step_32t(
                    False, 0, ti0 * cutlass.Int32(32), seq_len, query_abs, tidx, sm_h, sm_c,
                    scale, r_m, r_l, sS, sP, sAlpha, sDoRescale, rO0, tOgO_0, tOdO_0, rO1,
                    tOgO_1, tOdO_1, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp,
                )
                if ti1 <= lt:
                    r_m, r_l, spp, spvc, sresp = self._softmax_step_32t(
                        False, 32, ti1 * cutlass.Int32(32), seq_len, query_abs, tidx, sm_h, sm_c,
                        scale, r_m, r_l, sS, sP, sAlpha, sDoRescale, rO0, tOgO_0, tOdO_0, rO1,
                        tOgO_1, tOdO_1, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp,
                    )
            if tidx < 32 and sm_c == 0:
                sRegM[sm_h] = r_m
                sRegL[sm_h] = r_l
            ppv.consumer_wait(spvc)
            cute.copy(thr_ld_o, tOgO_0, rO0)
            cute.copy(thr_ld_o, tOgO_1, rO1)
            cute.arch.fence_view_async_tmem_load()
            ppv.consumer_release(spvc)
            spvc.advance()
            wg0_bar.arrive_and_wait()
            return sqkc, spp, spvc, sresp

        @cute.jit
        def _merge_region_acc(
            self,
            acc_m0, acc_l0, acc_00, acc_10,
            acc_m1, acc_l1, acc_01, acc_11,
            rm0, rl0, o00, o10,
            rm1, rl1, o01, o11,
        ):
            m_n0 = cute.arch.fmax(acc_m0, rm0)
            f0 = m_n0 > cutlass.Float32(-float("inf"))
            sf0 = m_n0 if f0 else cutlass.Float32(0.0)
            wa0 = (
                _cute_ex2_ftz(_cute_sub_rn(acc_m0, sf0))
                if acc_m0 > cutlass.Float32(-float("inf"))
                else cutlass.Float32(0.0)
            )
            wb0 = (
                _cute_ex2_ftz(_cute_sub_rn(rm0, sf0))
                if rm0 > cutlass.Float32(-float("inf"))
                else cutlass.Float32(0.0)
            )
            acc_l0 = _cute_fma_rn(acc_l0, wa0, _cute_mul_rn(rl0, wb0))
            acc_00 = _cute_fma_rn(acc_00, wa0, _cute_mul_rn(o00, wb0))
            acc_10 = _cute_fma_rn(acc_10, wa0, _cute_mul_rn(o10, wb0))
            acc_m0 = m_n0 if f0 else cutlass.Float32(-float("inf"))
            m_n1 = cute.arch.fmax(acc_m1, rm1)
            f1 = m_n1 > cutlass.Float32(-float("inf"))
            sf1 = m_n1 if f1 else cutlass.Float32(0.0)
            wa1 = (
                _cute_ex2_ftz(_cute_sub_rn(acc_m1, sf1))
                if acc_m1 > cutlass.Float32(-float("inf"))
                else cutlass.Float32(0.0)
            )
            wb1 = (
                _cute_ex2_ftz(_cute_sub_rn(rm1, sf1))
                if rm1 > cutlass.Float32(-float("inf"))
                else cutlass.Float32(0.0)
            )
            acc_l1 = _cute_fma_rn(acc_l1, wa1, _cute_mul_rn(rl1, wb1))
            acc_01 = _cute_fma_rn(acc_01, wa1, _cute_mul_rn(o01, wb1))
            acc_11 = _cute_fma_rn(acc_11, wa1, _cute_mul_rn(o11, wb1))
            acc_m1 = m_n1 if f1 else cutlass.Float32(-float("inf"))
            return acc_m0, acc_l0, acc_00, acc_10, acc_m1, acc_l1, acc_01, acc_11

        @cute.jit
        def _store_epilogue(
            self,
            mOut, mLse, q_start, kh, tidx,
            acc_m0, acc_l0, acc_00, acc_10,
            acc_m1, acc_l1, acc_01, acc_11,
        ):
            mOut[q_start, kh * 2 + 0, tidx] = _cute_cvt_bf16_rn(_cute_div_full(acc_00, acc_l0))
            mOut[q_start, kh * 2 + 0, 128 + tidx] = _cute_cvt_bf16_rn(
                _cute_div_full(acc_10, acc_l0)
            )
            mOut[q_start, kh * 2 + 1, tidx] = _cute_cvt_bf16_rn(_cute_div_full(acc_01, acc_l1))
            mOut[q_start, kh * 2 + 1, 128 + tidx] = _cute_cvt_bf16_rn(
                _cute_div_full(acc_11, acc_l1)
            )
            if tidx == cutlass.Int32(0):
                mLse[q_start, kh * 2 + 0] = _cute_add_rn(
                    _cute_mul_rn(acc_m0, cutlass.Float32(_LN2)), _cute_nv_logf(acc_l0)
                )
            if tidx == cutlass.Int32(16):
                mLse[q_start, kh * 2 + 1] = _cute_add_rn(
                    _cute_mul_rn(acc_m1, cutlass.Float32(_LN2)), _cute_nv_logf(acc_l1)
                )

        @cute.jit
        def _store_empty_epilogue(self, mOut, mLse, q_start, kh, tidx):
            z0 = _cute_cvt_bf16_rn(_cute_div_full(cutlass.Float32(0.0), cutlass.Float32(0.0)))
            mOut[q_start, kh * 2 + 0, tidx] = z0
            mOut[q_start, kh * 2 + 0, 128 + tidx] = z0
            mOut[q_start, kh * 2 + 1, tidx] = z0
            mOut[q_start, kh * 2 + 1, 128 + tidx] = z0
            if tidx == cutlass.Int32(0):
                mLse[q_start, kh * 2 + 0] = cutlass.Float32(-float("inf"))
            if tidx == cutlass.Int32(16):
                mLse[q_start, kh * 2 + 1] = cutlass.Float32(-float("inf"))

    class _DecodeSwaSm100(_DecodeSwaSm100Base):
        """SM100 Blackwell warp-specialized TMA+UMMA SWA1024/R128/KV32 0-ULP decode kernel."""

        @cute.kernel
        def kernel(
            self,
            mQ, mK, mV, mOut, mLse, mTable, mQStart, mSeqLen,
            tma_K, tma_V, mma_qk, mma_qk16, mma_pv, mma_pv64,
            sK_layout, sK16_layout, sQ_layout, sV_layout, sV64_layout, sP_layout,
            tx_k: cutlass.Constexpr[int],
            tx_v: cutlass.Constexpr[int],
            B: cutlass.Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            kh, b, _ = cute.arch.block_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            smem = utils.SmemAllocator()
            storage = smem.allocate(self.ss)
            sK, sQ, sV, sP, sS, sAlpha, sDoRescale, sRegM, sRegL = self._init_smem_tensors(
                storage, sK_layout, sQ_layout, sV_layout, sP_layout
            )
            (
                q_start, q_end, seq_len, active, query_abs,
                first_region, num_regs, first_tile_g, last_tile_g, max_page,
            ) = self._decode_seq_geom(mQStart, mSeqLen, b)
            pk, pq, pv, pqk, pp, ppv, pres = self._init_pipelines(storage, tx_k, tx_v, 1)
            (
                tm, tmem_ptr, thr_qk, thr_pv, tStS_l, tOtO_l, tSrK, tSrQ_all, tOrV, tOrP,
            ) = self._init_tmem_and_frags(storage, warp_idx, mma_qk, mma_pv, sK, sQ, sV, sP)
            tSrQ = tSrQ_all[None, None, None, 0]

            if warp_idx == 4:
                if cutlass.const_expr(self.maxreg_w45 > 0):
                    cute.arch.setmaxregister_decrease(self.maxreg_w45)
                if active:
                    skp = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.k_stages
                    )
                    self._tma_k_regions(
                        b, kh, first_region, num_regs, first_tile_g, last_tile_g, max_page,
                        mK, mTable, storage, mma_qk16, sK16_layout, tma_K, pk, skp,
                    )
            elif warp_idx == 6:
                if cutlass.const_expr(self.maxreg_w45 > 0):
                    cute.arch.setmaxregister_decrease(self.maxreg_w45)
                if active:
                    svp = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.v_stages
                    )
                    self._tma_v_regions(
                        b, kh, first_region, num_regs, first_tile_g, last_tile_g, max_page,
                        mV, mTable, storage, mma_pv64, sV64_layout, tma_V, pv, svp,
                    )
            elif warp_idx == 5:
                if cutlass.const_expr(self.maxreg_w45 > 0):
                    cute.arch.setmaxregister_decrease(self.maxreg_w45)
                if active:
                    sqc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    skc = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.k_stages
                    )
                    svc = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.v_stages
                    )
                    sqkp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
                    spc = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.p_stages
                    )
                    spvp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    sresc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    tStS_0 = cute.make_tensor(tmem_ptr, tStS_l)
                    tStS_1 = cute.make_tensor(tmem_ptr + 8, tStS_l)
                    sV_ptr = storage.sV.data_ptr()
                    pq.consumer_wait(sqc)
                    self._umma_regions(
                        tidx, first_region, num_regs, first_tile_g, last_tile_g, seq_len,
                        sV_ptr, sV64_layout, mma_qk, mma_pv, tmem_ptr, tStS_0, tStS_1,
                        tOtO_l, tSrK, tSrQ, tOrV, tOrP, sDoRescale,
                        pk, skc, pv, svc, pqk, sqkp, pp, spc, ppv, spvp, pres, sresc,
                    )
            elif warp_idx < 4:
                if cutlass.const_expr(self.maxreg_wg0 > 0):
                    cute.arch.setmaxregister_increase(self.maxreg_wg0)
                if active:
                    self._wg0_load_q_128t(mQ, sQ, q_start, kh, tidx, pq)
                    wg0_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=128)
                    sqkc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
                    spp = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.p_stages
                    )
                    spvc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    sresp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    (
                        tS_sub_0, tS_sub_1, thr_ld_0, tScS_r, rS,
                        thr_ld_o, thr_st_o, rO0, rO1, tOgO_0, tOgO_1, tOdO_0, tOdO_1,
                    ) = self._wg0_setup_tmem_copies(tidx, tmem_ptr, thr_qk, thr_pv, tStS_l)
                    acc_m0 = cutlass.Float32(-float("inf"))
                    acc_m1 = cutlass.Float32(-float("inf"))
                    acc_l0 = cutlass.Float32(0.0)
                    acc_l1 = cutlass.Float32(0.0)
                    acc_00 = cutlass.Float32(0.0)
                    acc_01 = cutlass.Float32(0.0)
                    acc_10 = cutlass.Float32(0.0)
                    acc_11 = cutlass.Float32(0.0)
                    scale = cutlass.Float32(_LOG2E)
                    sm_h = tidx >> 4
                    sm_c = tidx & 15
                    for r_idx in cutlass.range(0, num_regs, unroll=1):
                        sqkc, spp, spvc, sresp = self._wg0_run_region(
                            first_region + r_idx, first_tile_g, last_tile_g, seq_len, query_abs,
                            tidx, sm_h, sm_c, scale, sS, sP, sAlpha, sDoRescale, sRegM, sRegL,
                            tS_sub_0, tS_sub_1, thr_ld_0, tScS_r, rS,
                            rO0, tOgO_0, tOdO_0, rO1, tOgO_1, tOdO_1, thr_ld_o, thr_st_o,
                            wg0_bar, pqk, sqkc, pp, spp, ppv, spvc, pres, sresp,
                        )
                        acc_m0, acc_l0, acc_00, acc_10, acc_m1, acc_l1, acc_01, acc_11 = (
                            self._merge_region_acc(
                                acc_m0, acc_l0, acc_00, acc_10, acc_m1, acc_l1, acc_01, acc_11,
                                sRegM[0], sRegL[0], rO0[0], rO1[0],
                                sRegM[1], sRegL[1], rO0[1], rO1[1],
                            )
                        )
                    self._store_epilogue(
                        mOut, mLse, q_start, kh, tidx,
                        acc_m0, acc_l0, acc_00, acc_10, acc_m1, acc_l1, acc_01, acc_11,
                    )
                elif q_end - q_start > cutlass.Int32(0):
                    self._store_empty_epilogue(mOut, mLse, q_start, kh, tidx)
            cute.arch.barrier()
            tm.free(tmem_ptr)

    class _DecodeSwaSm100Persist(_DecodeSwaSm100Base):
        """Persistent SM100 Blackwell warp-specialized TMA+UMMA SWA1024/R128/KV32 decode."""

        _q_stages: int = 2
        _is_persist: bool = True

        def __init__(
            self,
            *,
            k_stages: int = 2,
            p_stages: int = 3,
            sV_slots: int = 8,
            maxreg_w45: int = 96,
            maxreg_wg0: int = 192,
            ev_k: bool = True,
            ev_v: bool = True,
            grid_ctas: int | None = None,
        ):
            super().__init__(
                k_stages=k_stages,
                p_stages=p_stages,
                sV_slots=sV_slots,
                maxreg_w45=maxreg_w45,
                maxreg_wg0=maxreg_wg0,
                ev_k=ev_k,
                ev_v=ev_v,
            )
            self.grid_ctas = max(1, sm_count()) * 2 if grid_ctas is None else int(grid_ctas)

        @cute.kernel
        def kernel(
            self,
            mQ, mK, mV, mOut, mLse, mTable, mQStart, mSeqLen,
            tma_K, tma_V, mma_qk, mma_qk16, mma_pv, mma_pv64,
            sK_layout, sK16_layout, sQ_layout, sV_layout, sV64_layout, sP_layout,
            tx_k: cutlass.Constexpr[int],
            tx_v: cutlass.Constexpr[int],
            B: cutlass.Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            pid_x, _, _ = cute.arch.block_idx()
            n_ctas = cute.arch.grid_dim()[0]
            total_items = B * cutlass.Int32(8)
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            smem = utils.SmemAllocator()
            storage = smem.allocate(self.ss)
            sK, sQ, sV, sP, sS, sAlpha, sDoRescale, sRegM, sRegL = self._init_smem_tensors(
                storage, sK_layout, sQ_layout, sV_layout, sP_layout
            )
            pk, pq, pv, pqk, pp, ppv, pres = self._init_pipelines(storage, tx_k, tx_v, 2)
            (
                tm, tmem_ptr, thr_qk, thr_pv, tStS_l, tOtO_l, tSrK, tSrQ_all, tOrV, tOrP,
            ) = self._init_tmem_and_frags(storage, warp_idx, mma_qk, mma_pv, sK, sQ, sV, sP)

            if warp_idx == 4:
                if cutlass.const_expr(self.maxreg_w45 > 0):
                    cute.arch.setmaxregister_decrease(self.maxreg_w45)
                skp = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.k_stages
                )
                sqp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
                lane4 = tidx & cutlass.Int32(31)
                for item in cutlass.range(pid_x, total_items, n_ctas, unroll=1):
                    b = item >> cutlass.Int32(3)
                    kh = item & cutlass.Int32(7)
                    (
                        q_start, _, _, active, _,
                        first_region, num_regs, first_tile_g, last_tile_g, max_page,
                    ) = self._decode_seq_geom(mQStart, mSeqLen, b)
                    if active:
                        pq.producer_acquire(sqp)
                        q_slot = sqp.index
                        for q_i in cutlass.range_constexpr(16):
                            elem = q_i * 32 + lane4
                            n = elem >> 8
                            k_col = elem & 255
                            sQ[((n, k_col & 15), 0, ((k_col >> 4) & 3, k_col >> 6), q_slot)] = mQ[
                                q_start, kh * 2 + n, k_col
                            ]
                        cute.arch.fence_proxy("async.shared", space="cta")
                        pq.producer_commit(sqp)
                        sqp.advance()
                        skp = self._tma_k_regions(
                            b, kh, first_region, num_regs, first_tile_g, last_tile_g, max_page,
                            mK, mTable, storage, mma_qk16, sK16_layout, tma_K, pk, skp,
                        )
            elif warp_idx == 6:
                if cutlass.const_expr(self.maxreg_w45 > 0):
                    cute.arch.setmaxregister_decrease(self.maxreg_w45)
                svp = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.v_stages
                )
                for item in cutlass.range(pid_x, total_items, n_ctas, unroll=1):
                    b = item >> cutlass.Int32(3)
                    kh = item & cutlass.Int32(7)
                    (
                        _, _, _, active, _,
                        first_region, num_regs, first_tile_g, last_tile_g, max_page,
                    ) = self._decode_seq_geom(mQStart, mSeqLen, b)
                    if active:
                        svp = self._tma_v_regions(
                            b, kh, first_region, num_regs, first_tile_g, last_tile_g, max_page,
                            mV, mTable, storage, mma_pv64, sV64_layout, tma_V, pv, svp,
                        )
            elif warp_idx == 5:
                if cutlass.const_expr(self.maxreg_w45 > 0):
                    cute.arch.setmaxregister_decrease(self.maxreg_w45)
                sqc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
                skc = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.k_stages
                )
                svc = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.v_stages
                )
                sqkp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
                spc = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.p_stages
                )
                spvp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                sresc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                tStS_0 = cute.make_tensor(tmem_ptr, tStS_l)
                tStS_1 = cute.make_tensor(tmem_ptr + 8, tStS_l)
                sV_ptr = storage.sV.data_ptr()
                for item in cutlass.range(pid_x, total_items, n_ctas, unroll=1):
                    b = item >> cutlass.Int32(3)
                    (
                        _, _, seq_len, active, _,
                        first_region, num_regs, first_tile_g, last_tile_g, _,
                    ) = self._decode_seq_geom(mQStart, mSeqLen, b)
                    if active:
                        pq.consumer_wait(sqc)
                        tSrQ_cur = tSrQ_all[None, None, None, sqc.index]
                        skc, svc, sqkp, spc, spvp, sresc = self._umma_regions(
                            tidx, first_region, num_regs, first_tile_g, last_tile_g, seq_len,
                            sV_ptr, sV64_layout, mma_qk, mma_pv, tmem_ptr, tStS_0, tStS_1,
                            tOtO_l, tSrK, tSrQ_cur, tOrV, tOrP, sDoRescale,
                            pk, skc, pv, svc, pqk, sqkp, pp, spc, ppv, spvp, pres, sresc,
                        )
                        if (tidx & cutlass.Int32(31)) == cutlass.Int32(0):
                            pq.consumer_release(sqc)
                        sqc.advance()
            elif warp_idx < 4:
                if cutlass.const_expr(self.maxreg_wg0 > 0):
                    cute.arch.setmaxregister_increase(self.maxreg_wg0)
                wg0_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=128)
                sqkc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
                spp = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.p_stages
                )
                spvc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                sresp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                (
                    tS_sub_0, tS_sub_1, thr_ld_0, tScS_r, rS,
                    thr_ld_o, thr_st_o, rO0, rO1, tOgO_0, tOgO_1, tOdO_0, tOdO_1,
                ) = self._wg0_setup_tmem_copies(tidx, tmem_ptr, thr_qk, thr_pv, tStS_l)
                scale = cutlass.Float32(_LOG2E)
                sm_h = tidx >> 4
                sm_c = tidx & 15
                for item in cutlass.range(pid_x, total_items, n_ctas, unroll=1):
                    b = item >> cutlass.Int32(3)
                    kh = item & cutlass.Int32(7)
                    (
                        q_start, q_end, seq_len, active, query_abs,
                        first_region, num_regs, first_tile_g, last_tile_g, _,
                    ) = self._decode_seq_geom(mQStart, mSeqLen, b)
                    if active:
                        acc_m0 = cutlass.Float32(-float("inf"))
                        acc_m1 = cutlass.Float32(-float("inf"))
                        acc_l0 = cutlass.Float32(0.0)
                        acc_l1 = cutlass.Float32(0.0)
                        acc_00 = cutlass.Float32(0.0)
                        acc_01 = cutlass.Float32(0.0)
                        acc_10 = cutlass.Float32(0.0)
                        acc_11 = cutlass.Float32(0.0)
                        for r_idx in cutlass.range(0, num_regs, unroll=1):
                            sqkc, spp, spvc, sresp = self._wg0_run_region(
                                first_region + r_idx, first_tile_g, last_tile_g, seq_len,
                                query_abs, tidx, sm_h, sm_c, scale, sS, sP, sAlpha, sDoRescale,
                                sRegM, sRegL, tS_sub_0, tS_sub_1, thr_ld_0, tScS_r, rS,
                                rO0, tOgO_0, tOdO_0, rO1, tOgO_1, tOdO_1, thr_ld_o, thr_st_o,
                                wg0_bar, pqk, sqkc, pp, spp, ppv, spvc, pres, sresp,
                            )
                            acc_m0, acc_l0, acc_00, acc_10, acc_m1, acc_l1, acc_01, acc_11 = (
                                self._merge_region_acc(
                                    acc_m0, acc_l0, acc_00, acc_10, acc_m1, acc_l1, acc_01, acc_11,
                                    sRegM[0], sRegL[0], rO0[0], rO1[0],
                                    sRegM[1], sRegL[1], rO0[1], rO1[1],
                                )
                            )
                        self._store_epilogue(
                            mOut, mLse, q_start, kh, tidx,
                            acc_m0, acc_l0, acc_00, acc_10, acc_m1, acc_l1, acc_01, acc_11,
                        )
                    elif q_end - q_start > cutlass.Int32(0):
                        self._store_empty_epilogue(mOut, mLse, q_start, kh, tidx)
            cute.arch.barrier()
            tm.free(tmem_ptr)

    class _DecodeSwaSm100Cluster(_DecodeSwaSm100Base):
        """SM100 cluster DSMEM split-KV SWA1024/R128/KV32 0-ULP decode kernel (0 HBM workspace)."""

        _is_cluster: bool = True

        def __init__(
            self,
            *,
            cluster_size: int = 4,
            k_stages: int = 2,
            p_stages: int = 3,
            sV_slots: int = 4,
            maxreg_w45: int = 80,
            maxreg_wg0: int = 160,
            ev_k: bool = True,
            ev_v: bool = True,
        ):
            super().__init__(
                k_stages=k_stages,
                p_stages=p_stages,
                sV_slots=sV_slots,
                maxreg_w45=maxreg_w45,
                maxreg_wg0=maxreg_wg0,
                ev_k=ev_k,
                ev_v=ev_v,
            )
            if cluster_size not in (2, 4, 8):
                raise ValueError(f"cluster_size must be 2, 4, or 8; got {cluster_size}")
            self.cluster_size = cluster_size
            self.max_peer_regs = 9 // cluster_size

        @cute.kernel
        def kernel(
            self,
            mQ, mK, mV, mOut, mLse, mTable, mQStart, mSeqLen,
            tma_K, tma_V, mma_qk, mma_qk16, mma_pv, mma_pv64,
            sK_layout, sK16_layout, sQ_layout, sV_layout, sV64_layout, sP_layout,
            tx_k: cutlass.Constexpr[int],
            tx_v: cutlass.Constexpr[int],
            B: cutlass.Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bx, kh, b = cute.arch.block_idx()
            rank = cute.arch.block_idx_in_cluster()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            smem = utils.SmemAllocator()
            storage = smem.allocate(self.ss)
            sK, sQ, sV, sP, sS, sAlpha, sDoRescale, sRegM, sRegL = self._init_smem_tensors(
                storage, sK_layout, sQ_layout, sV_layout, sP_layout
            )
            sPeerML = storage.sPeerML.get_tensor(
                cute.make_layout((self.max_peer_regs, 4), stride=(4, 1))
            )
            sPeerO = storage.sPeerO.get_tensor(
                cute.make_layout((self.max_peer_regs, 128, 4), stride=(512, 4, 1))
            )
            (
                q_start, q_end, seq_len, active, query_abs,
                first_region, num_regs, first_tile_g, last_tile_g, max_page,
            ) = self._decode_seq_geom(mQStart, mSeqLen, b)

            c_val = cutlass.Int32(self.cluster_size)
            base_r = num_regs // c_val
            rem_r = num_regs - base_r * c_val
            my_count = base_r + (cutlass.Int32(1) if rank < rem_r else cutlass.Int32(0))
            my_start = rank * base_r + (rank if rank < rem_r else rem_r)
            my_active = active and (my_count > cutlass.Int32(0))

            pk, pq, pv, pqk, pp, ppv, pres = self._init_pipelines(storage, tx_k, tx_v, 1)
            (
                tm, tmem_ptr, thr_qk, thr_pv, tStS_l, tOtO_l, tSrK, tSrQ_all, tOrV, tOrP,
            ) = self._init_tmem_and_frags(storage, warp_idx, mma_qk, mma_pv, sK, sQ, sV, sP)
            tSrQ = tSrQ_all[None, None, None, 0]

            acc_m0 = cutlass.Float32(-float("inf"))
            acc_m1 = cutlass.Float32(-float("inf"))
            acc_l0 = cutlass.Float32(0.0)
            acc_l1 = cutlass.Float32(0.0)
            acc_00 = cutlass.Float32(0.0)
            acc_01 = cutlass.Float32(0.0)
            acc_10 = cutlass.Float32(0.0)
            acc_11 = cutlass.Float32(0.0)

            if warp_idx == 4:
                if cutlass.const_expr(self.maxreg_w45 > 0):
                    cute.arch.setmaxregister_decrease(self.maxreg_w45)
                if my_active:
                    skp = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.k_stages
                    )
                    self._tma_k_regions(
                        b, kh, first_region + my_start, my_count, first_tile_g, last_tile_g,
                        max_page, mK, mTable, storage, mma_qk16, sK16_layout, tma_K, pk, skp,
                    )
            elif warp_idx == 6:
                if cutlass.const_expr(self.maxreg_w45 > 0):
                    cute.arch.setmaxregister_decrease(self.maxreg_w45)
                if my_active:
                    svp = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.v_stages
                    )
                    self._tma_v_regions(
                        b, kh, first_region + my_start, my_count, first_tile_g, last_tile_g,
                        max_page, mV, mTable, storage, mma_pv64, sV64_layout, tma_V, pv, svp,
                    )
            elif warp_idx == 5:
                if cutlass.const_expr(self.maxreg_w45 > 0):
                    cute.arch.setmaxregister_decrease(self.maxreg_w45)
                if my_active:
                    sqc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    skc = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.k_stages
                    )
                    svc = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.v_stages
                    )
                    sqkp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
                    spc = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.p_stages
                    )
                    spvp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    sresc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    tStS_0 = cute.make_tensor(tmem_ptr, tStS_l)
                    tStS_1 = cute.make_tensor(tmem_ptr + 8, tStS_l)
                    sV_ptr = storage.sV.data_ptr()
                    pq.consumer_wait(sqc)
                    self._umma_regions(
                        tidx, first_region + my_start, my_count, first_tile_g, last_tile_g,
                        seq_len, sV_ptr, sV64_layout, mma_qk, mma_pv, tmem_ptr, tStS_0, tStS_1,
                        tOtO_l, tSrK, tSrQ, tOrV, tOrP, sDoRescale,
                        pk, skc, pv, svc, pqk, sqkp, pp, spc, ppv, spvp, pres, sresc,
                    )
            elif warp_idx < 4:
                if cutlass.const_expr(self.maxreg_wg0 > 0):
                    cute.arch.setmaxregister_increase(self.maxreg_wg0)
                if my_active:
                    self._wg0_load_q_128t(mQ, sQ, q_start, kh, tidx, pq)
                    wg0_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=128)
                    sqkc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
                    spp = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.p_stages
                    )
                    spvc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    sresp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    (
                        tS_sub_0, tS_sub_1, thr_ld_0, tScS_r, rS,
                        thr_ld_o, thr_st_o, rO0, rO1, tOgO_0, tOgO_1, tOdO_0, tOdO_1,
                    ) = self._wg0_setup_tmem_copies(tidx, tmem_ptr, thr_qk, thr_pv, tStS_l)
                    scale = cutlass.Float32(_LOG2E)
                    sm_h = tidx >> 4
                    sm_c = tidx & 15
                    for r_local in cutlass.range(0, my_count, unroll=1):
                        sqkc, spp, spvc, sresp = self._wg0_run_region(
                            first_region + my_start + r_local, first_tile_g, last_tile_g, seq_len,
                            query_abs, tidx, sm_h, sm_c, scale, sS, sP, sAlpha, sDoRescale,
                            sRegM, sRegL, tS_sub_0, tS_sub_1, thr_ld_0, tScS_r, rS,
                            rO0, tOgO_0, tOdO_0, rO1, tOgO_1, tOdO_1, thr_ld_o, thr_st_o,
                            wg0_bar, pqk, sqkc, pp, spp, ppv, spvc, pres, sresp,
                        )
                        if rank == cutlass.Int32(0):
                            acc_m0, acc_l0, acc_00, acc_10, acc_m1, acc_l1, acc_01, acc_11 = (
                                self._merge_region_acc(
                                    acc_m0, acc_l0, acc_00, acc_10, acc_m1, acc_l1, acc_01, acc_11,
                                    sRegM[0], sRegL[0], rO0[0], rO1[0],
                                    sRegM[1], sRegL[1], rO0[1], rO1[1],
                                )
                            )
                        else:
                            sPeerO[r_local, tidx, 0] = rO0[0]
                            sPeerO[r_local, tidx, 1] = rO1[0]
                            sPeerO[r_local, tidx, 2] = rO0[1]
                            sPeerO[r_local, tidx, 3] = rO1[1]
                            if tidx == cutlass.Int32(0):
                                sPeerML[r_local, 0] = sRegM[0]
                                sPeerML[r_local, 1] = sRegL[0]
                                sPeerML[r_local, 2] = sRegM[1]
                                sPeerML[r_local, 3] = sRegL[1]

            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

            if rank == cutlass.Int32(0) and warp_idx < 4 and active:
                for peer in cutlass.range_constexpr(1, self.cluster_size):
                    p_cnt = base_r + (
                        cutlass.Int32(1) if cutlass.Int32(peer) < rem_r else cutlass.Int32(0)
                    )
                    peer_ml_base = cutlass.Int32(
                        cute.arch.map_dsmem_ptr(storage.sPeerML.data_ptr(), peer).toint()
                    )
                    peer_o_base = cutlass.Int32(
                        cute.arch.map_dsmem_ptr(storage.sPeerO.data_ptr(), peer).toint()
                    )
                    for r_local in cutlass.range(0, p_cnt, unroll=1):
                        rm0, rl0, rm1, rl1 = _ld_shared_cluster_v4_f32(
                            peer_ml_base + r_local * cutlass.Int32(16)
                        )
                        o00, o10, o01, o11 = _ld_shared_cluster_v4_f32(
                            peer_o_base
                            + (r_local * cutlass.Int32(128) + tidx) * cutlass.Int32(16)
                        )
                        acc_m0, acc_l0, acc_00, acc_10, acc_m1, acc_l1, acc_01, acc_11 = (
                            self._merge_region_acc(
                                acc_m0, acc_l0, acc_00, acc_10, acc_m1, acc_l1, acc_01, acc_11,
                                rm0, rl0, o00, o10, rm1, rl1, o01, o11,
                            )
                        )

            # Release peer CTAs immediately after DSMEM reads finish, before final div & GMEM stores.
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()

            if rank == cutlass.Int32(0) and warp_idx < 4:
                if active:
                    self._store_epilogue(
                        mOut, mLse, q_start, kh, tidx,
                        acc_m0, acc_l0, acc_00, acc_10, acc_m1, acc_l1, acc_01, acc_11,
                    )
                elif q_end - q_start > cutlass.Int32(0):
                    self._store_empty_epilogue(mOut, mLse, q_start, kh, tidx)

            cute.arch.barrier()
            tm.free(tmem_ptr)


def _get_or_compile_cute_swa_fn(
    device: torch.device,
    *,
    cache_key: tuple,
    aot_key_parts: tuple,
    make_mod,
):
    if not _HAS_CUTE_SM100:
        return None
    cache = _compiled_cache()
    fn = cache.get(cache_key)
    if fn is not None:
        return fn
    if torch.cuda.is_current_stream_capturing():
        return None

    def _build():
        cu_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        cq = torch.empty((2, _N_Q_HEADS, _HEAD_DIM), dtype=torch.bfloat16, device=device)
        ck = torch.empty(
            (2, _VLLM_BLOCK_SIZE, _N_KV_HEADS, _HEAD_DIM),
            dtype=torch.bfloat16,
            device=device,
        ).permute(1, 3, 2, 0)
        cv = torch.empty(
            (2, _VLLM_BLOCK_SIZE, _N_KV_HEADS, _HEAD_DIM),
            dtype=torch.bfloat16,
            device=device,
        ).permute(3, 1, 2, 0)
        cout = torch.empty((2, _N_Q_HEADS, _HEAD_DIM), dtype=torch.bfloat16, device=device)
        clse = torch.empty((2, _N_Q_HEADS), dtype=torch.float32, device=device)
        cbt = torch.empty((2, 4), dtype=torch.int32, device=device)
        cqsl = torch.empty((3,), dtype=torch.int32, device=device)
        csl = torch.empty((2,), dtype=torch.int32, device=device)
        return cute.compile(
            make_mod(),
            to_cute_tensor(cq, assumed_align=16),
            to_cute_tensor(ck, assumed_align=16, leading_dim=1),
            to_cute_tensor(cv, assumed_align=16, leading_dim=0),
            to_cute_tensor(cout, assumed_align=16),
            to_cute_tensor(clse, assumed_align=4),
            to_cute_tensor(cbt, assumed_align=4),
            to_cute_tensor(cqsl, assumed_align=4),
            to_cute_tensor(csl, assumed_align=4),
            2,
            cu_stream,
            options="--enable-tvm-ffi",
        )

    fn = load_or_compile_cute_aot(
        key_parts=aot_key_parts,
        source_files=(
            Path(__file__),
            Path(_cute_ptx_math.__file__),
            Path(_cute_ptx_math.__file__).with_name("fa4") / "fa4-helper-sha256.json",
        ),
        compile_options="--enable-tvm-ffi",
        cuda_arch="sm_100a",
        enable_tvm_ffi=True,
        build_fn=_build,
    )
    cache[cache_key] = fn
    return fn


def _get_cute_swa_decode_fn(
    device: torch.device,
    *,
    rw: int,
    rg: int,
    ev_k: bool,
    ev_v: bool,
):
    dev_idx = 0 if device.index is None else int(device.index)
    return _get_or_compile_cute_swa_fn(
        device,
        cache_key=("decode", dev_idx, rw, rg, ev_k, ev_v),
        aot_key_parts=("gemma4_invariant_swa_decode", rw, rg, ev_k, ev_v),
        make_mod=lambda: _DecodeSwaSm100(
            k_stages=2,
            p_stages=3,
            sV_slots=8,
            maxreg_w45=rw,
            maxreg_wg0=rg,
            ev_k=ev_k,
            ev_v=ev_v,
        ),
    )


def _get_cute_swa_persist_fn(
    device: torch.device,
    *,
    ks: int,
    ps: int,
    sv: int,
    rw: int,
    rg: int,
    ev_k: bool,
    ev_v: bool,
    grid_ctas: int,
):
    dev_idx = 0 if device.index is None else int(device.index)
    return _get_or_compile_cute_swa_fn(
        device,
        cache_key=("persist", dev_idx, ks, ps, sv, rw, rg, ev_k, ev_v, grid_ctas),
        aot_key_parts=("gemma4_invariant_swa_persist", ks, ps, sv, rw, rg, ev_k, ev_v, grid_ctas),
        make_mod=lambda: _DecodeSwaSm100Persist(
            k_stages=ks,
            p_stages=ps,
            sV_slots=sv,
            maxreg_w45=rw,
            maxreg_wg0=rg,
            ev_k=ev_k,
            ev_v=ev_v,
            grid_ctas=grid_ctas,
        ),
    )


def _get_cute_swa_decode_cluster_fn(
    device: torch.device,
    *,
    cluster_size: int = 4,
    ks: int = 2,
    ps: int = 3,
    sv: int = 4,
    rw: int = 80,
    rg: int = 160,
    ev_k: bool = True,
    ev_v: bool = True,
):
    dev_idx = 0 if device.index is None else int(device.index)
    return _get_or_compile_cute_swa_fn(
        device,
        cache_key=("decode_cluster_v1", dev_idx, cluster_size, ks, ps, sv, rw, rg, ev_k, ev_v),
        aot_key_parts=(
            "gemma4_invariant_swa_decode_cluster_v1",
            cluster_size,
            ks,
            ps,
            sv,
            rw,
            rg,
            ev_k,
            ev_v,
        ),
        make_mod=lambda: _DecodeSwaSm100Cluster(
            cluster_size=cluster_size,
            k_stages=ks,
            p_stages=ps,
            sV_slots=sv,
            maxreg_w45=rw,
            maxreg_wg0=rg,
            ev_k=ev_k,
            ev_v=ev_v,
        ),
    )


if not _HAS_CUTE_SM100:
    _DecodeSwaSm100Base = None
    _DecodeSwaSm100 = None
    _DecodeSwaSm100Cluster = None
    _DecodeSwaSm100Persist = None

__all__ = [
    "_CUTE_DECODE_EVICT_FIRST",
    "_DecodeSwaSm100",
    "_DecodeSwaSm100Base",
    "_DecodeSwaSm100Cluster",
    "_DecodeSwaSm100Persist",
    "_HAS_CUTE_SM100",
    "_can_use_cute_swa_decode",
    "_compiled_cache",
    "_get_cute_swa_decode_cluster_fn",
    "_get_cute_swa_decode_fn",
    "_get_cute_swa_persist_fn",
]
