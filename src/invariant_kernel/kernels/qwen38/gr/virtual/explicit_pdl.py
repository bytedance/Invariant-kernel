# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Scoped GR S10 launch using Lean SM100 UMMA / pinned Quack plan and a PDL reducer.

For decode/short-M (``M <= 384`` for ``N in {320, 336}``, ``M <= 128`` for ``N == 4``),
executes a lightweight 4-warp non-persistent SM100 CuTe split-10 GEMM (1-CTA or 2-CTA
with vectorized partial-tile FP32 stores and early PDL launch) into a reusable per-device
workspace followed by a PDL-overlapped ascending split-10 reducer (1-warp Triton for N=4,
CuTe ``GrSplitKReducePDL`` for N in {320, 336}). For medium M on ``N == 4`` (``128 < M < 2048``),
replays QuACK's validated staged split-10 producer with ``GrSplitKReducePDL``.
All routes preserve the exact S10/UMMA_K16 FP32 accumulation DAG (0-ULP).
"""

from __future__ import annotations

from pathlib import Path
import threading

import triton
import triton.language as tl

from ...spec import ALL_QWEN4_SPECS
from ....common.arch import sm_count

_PLANS: dict = {}
_LEAN_S10_RUNNERS: dict = {}
_LEAN_S10_WORKSPACES: dict = {}
_LEAN_S10_FAST_CACHE: dict = {}
_LEAN_N4_FAST_CACHE: dict = {}
_LEAN_S10_CLS: type | None = None
_SPLIT_K_REDUCE = None
_GET_RAW_STREAM = None
_GET_REDUCE_PDL_LAUNCHER = None
_LEAN_S10_LOCK = threading.Lock()
_LEAN_S10_MAX_M = 384
_LEAN_WIDE_NS: frozenset[int] = frozenset(
    n for s in ALL_QWEN4_SPECS for n in (s.gr.low_rank, s.gr.merged_down_width)
)


@triton.jit(do_not_specialize=["M", "out_stride"])
def _tiny_reduce_s10_n4_pdl(WS, OUT, M, out_stride, SPLIT_K: tl.constexpr = 10):
    """1-warp PDL-overlapped deterministic ascending split-K reducer for N=4."""
    m64 = M + tl.zeros((), dtype=tl.int64)
    out_rs = out_stride + tl.zeros((), dtype=tl.int64)
    rm = tl.program_id(0).to(tl.int64) * 16 + tl.arange(0, 16).to(tl.int64)
    rn = tl.arange(0, 4).to(tl.int64)
    mask = rm[:, None] < m64
    tl.extra.cuda.gdc_wait()
    acc = tl.load(WS + rm[:, None] * 4 + rn[None, :], mask=mask, other=0.0)
    for s in tl.static_range(1, SPLIT_K):
        acc = acc + tl.load(
            WS + s * (m64 * 4) + rm[:, None] * 4 + rn[None, :],
            mask=mask,
            other=0.0,
        )
    tl.store(OUT + rm[:, None] * out_rs + rn[None, :], acc.to(tl.bfloat16), mask=mask)


def _get_lean_s10_workspace(m: int, n: int, device, split_k: int = 10):
    """Return a reusable ``(split_k, m, n)`` FP32 view over a per-device scratch buffer."""
    import torch

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, split_k, n)
    buf = _LEAN_S10_WORKSPACES.get(key)
    if buf is None or buf.shape[1] < m:
        cap_m = max(_LEAN_S10_MAX_M, m)
        with torch.cuda.device(dev_idx):
            buf = torch.empty((split_k, cap_m, n), device=device, dtype=torch.float32)
        if not torch.cuda.is_current_stream_capturing():
            _LEAN_S10_WORKSPACES[key] = buf
    return buf.view(-1)[: split_k * m * n].view(split_k, m, n)


def _build_lean_s10_class() -> type:
    """Build the 4-warp non-persistent SM100 CuTe split-10 GEMM class lazily."""
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
    import cutlass.utils.blackwell_helpers as sm100_utils
    from cutlass import Boolean, const_expr
    from cutlass.cute.nvgpu import cpasync, tcgen05
    from cutlass.utils import LayoutEnum
    import quack.copy_utils as copy_utils
    from quack import layout_utils
    from quack.pipeline import PipelineTmaUmma, PipelineUmmaAsync
    from ....common.linear.sm100_core import EVICT_POLICY_HINTS, _validate_2cta_tile_n

    class _LeanSplitK10Sm100:
        def __init__(
            self,
            tile_m: int,
            tile_n: int,
            tile_k: int,
            ab_stage: int | None,
            early_pdl_tail: int,
            cluster_m: int = 1,
            cluster_n: int = 1,
            evict_a: str | None = None,
            evict_b: str | None = None,
            split_k: int = 10,
        ):
            _validate_2cta_tile_n(cluster_m, tile_n, context="_LeanSplitK10Sm100")
            self.mma_tiler = (tile_m, tile_n, tile_k)
            self.cluster_shape_mnk = (cluster_m, cluster_n, 1)
            self.split_k = int(split_k)
            self._ab_stage_override = ab_stage
            self.early_pdl_tail = early_pdl_tail
            self.policy_a = EVICT_POLICY_HINTS[evict_a] if evict_a is not None else None
            self.policy_b = EVICT_POLICY_HINTS[evict_b] if evict_b is not None else None
            self.acc_dtype = cutlass.Float32
            self.mma_warp_id = 0
            self.ab_load_warp_id = 1
            self.allocator_warp_id = 2
            self.use_2cta_instrs = (cluster_m % 2 == 0) and (tile_m in (128, 256))
            self.cta_group = (
                tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE
            )

        @cute.jit
        def __call__(self, mA_in, mB_in, mWs_in, stream):
            mA = layout_utils.expand(mA_in, 2, 1)
            mB = layout_utils.expand(mB_in, 2, 1)
            a_dtype, b_dtype = mA.element_type, mB.element_type
            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                a_dtype,
                b_dtype,
                LayoutEnum.from_tensor(mA).mma_major_mode(),
                LayoutEnum.from_tensor(mB).mma_major_mode(),
                self.acc_dtype,
                self.cta_group,
                self.mma_tiler[:2],
            )
            atom_thr_size = cute.size(tiled_mma.thr_id.shape)
            self.cta_tile_shape_mnk = (
                self.mma_tiler[0] // atom_thr_size,
                self.mma_tiler[1],
                self.mma_tiler[2],
            )
            cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout(self.cluster_shape_mnk), (tiled_mma.thr_id.shape,)
            )
            self.num_mcast_ctas_a = cute.size(cluster_layout_vmnk.shape[2])
            self.num_mcast_ctas_b = cute.size(cluster_layout_vmnk.shape[1])
            a_one = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, a_dtype, 1)
            b_one = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, b_dtype, 1)
            ab_bytes = cute.size_in_bytes(a_dtype, a_one) + cute.size_in_bytes(b_dtype, b_one)
            max_stages = (cutlass.utils.get_smem_capacity_in_bytes("sm_100") - 1024) // ab_bytes
            self.ab_stage = (
                min(max_stages, self._ab_stage_override)
                if self._ab_stage_override is not None
                else max_stages
            )
            a_smem_staged = sm100_utils.make_smem_layout_a(
                tiled_mma, self.mma_tiler, a_dtype, self.ab_stage
            )
            b_smem_staged = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler, b_dtype, self.ab_stage
            )
            a_smem_1 = cute.slice_(a_smem_staged, (None, None, None, 0))
            b_smem_1 = cute.slice_(b_smem_staged, (None, None, None, 0))
            tma_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            tma_a, mA_tma = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mA, a_smem_1, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape
            )
            tma_b, mB_tma = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mB, b_smem_1, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape
            )
            self.num_tma_bytes = (
                cute.size_in_bytes(a_dtype, a_smem_1) + cute.size_in_bytes(b_dtype, b_smem_1)
            ) * atom_thr_size
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 1))
            self.num_tmem_cols = cutlass.utils.get_num_tmem_alloc_cols(tCtAcc_fake)
            epi_tile = sm100_utils.compute_epilogue_tile_shape(
                self.cta_tile_shape_mnk,
                self.use_2cta_instrs,
                LayoutEnum.ROW_MAJOR,
                cutlass.Float32,
            )

            @cute.struct
            class SharedStorage:
                sA: cute.struct.Align[
                    cute.struct.MemRange[a_dtype, cute.cosize(a_smem_staged.outer)], 1024
                ]
                sB: cute.struct.Align[
                    cute.struct.MemRange[b_dtype, cute.cosize(b_smem_staged.outer)], 1024
                ]

            self.shared_storage = SharedStorage
            cm, cn, _ = self.cluster_shape_mnk
            grid_m = cute.ceil_div(cute.size(mA_in, mode=[0]), cm * self.cta_tile_shape_mnk[0]) * cm
            grid_n = cute.ceil_div(cute.size(mB_in, mode=[0]), cn * self.cta_tile_shape_mnk[1]) * cn
            launch_kw = {
                "grid": (grid_m, grid_n, self.split_k),
                "block": (128, 1, 1),
                "stream": stream,
                "use_pdl": True,
            }
            if const_expr(cm > 1 or cn > 1):
                launch_kw["cluster"] = self.cluster_shape_mnk
            self.kernel(
                tiled_mma,
                tma_a,
                mA_tma,
                tma_b,
                mB_tma,
                mWs_in,
                cluster_layout_vmnk,
                a_smem_staged,
                b_smem_staged,
                epi_tile,
            ).launch(**launch_kw)

        @cute.kernel
        def kernel(
            self,
            tiled_mma,
            tma_a,
            mA_mkl,
            tma_b,
            mB_nkl,
            mWs,
            cluster_layout_vmnk,
            a_smem_layout,
            b_smem_layout,
            epi_tile,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == self.ab_load_warp_id:
                cpasync.prefetch_descriptor(tma_a)
                cpasync.prefetch_descriptor(tma_b)
            bidx, bidy, split_id = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            atom_thr_size = cute.size(tiled_mma.thr_id.shape)
            use_2cta_instrs = atom_thr_size == 2
            mma_tile_coord_v = bidx % atom_thr_size
            is_leader_cta = mma_tile_coord_v == 0
            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            mcast_size = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
            ab_pipeline = PipelineTmaUmma.create(
                num_stages=self.ab_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, mcast_size),
                tx_count=self.num_tma_bytes,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            acc_pipeline = PipelineUmmaAsync.create(
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 4 * atom_thr_size
                ),
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
                elect_one_release=True,
                syncwarp_before_release=False,
            )
            tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=96)
            tmem_free_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=128)
            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=tmem_alloc_barrier,
                allocator_warp_id=self.allocator_warp_id,
                is_two_cta=use_2cta_instrs,
            )
            if const_expr(cute.size(cluster_layout_vmnk) > 1):
                pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)
                pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)
            else:
                cute.arch.mbarrier_init_fence()
                cute.arch.barrier()
            tmem.allocate(self.num_tmem_cols)
            sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
            sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
            mA_mk = mA_mkl[None, None, 0]
            mB_nk = mB_nkl[None, None, 0]
            k_per_split = const_expr(1024 // self.mma_tiler[2])
            k_start = split_id * k_per_split

            if warp_idx == self.ab_load_warp_id:
                cute.arch.griddepcontrol_wait()
                gA_mk = cute.local_tile(
                    mA_mk, cute.select(self.mma_tiler, [0, 2]), (bidx // atom_thr_size, None)
                )
                gB_nk = cute.local_tile(
                    mB_nk, cute.select(self.mma_tiler, [1, 2]), (bidy, None)
                )
                tCgA = thr_mma.partition_A(gA_mk)
                tCgB = thr_mma.partition_B(gB_nk)
                a_tma_multicast = {
                    "cluster_shape": self.cluster_shape_mnk[:2],
                    "multicast_dim": "M",
                }
                b_tma_multicast = {
                    "cluster_shape": self.cluster_shape_mnk[:2],
                    "multicast_dim": "N",
                }
                copy_A = (
                    copy_utils.tma_get_block_copy_fn(
                        tma_a,
                        src_tensor=tCgA,
                        dst_tensor=sA,
                        tma_multicast=a_tma_multicast,
                        cache_policy=cutlass.Int64(self.policy_a),
                    )
                    if const_expr(self.policy_a is not None)
                    else copy_utils.tma_get_block_copy_fn(
                        tma_a,
                        src_tensor=tCgA,
                        dst_tensor=sA,
                        tma_multicast=a_tma_multicast,
                    )
                )
                copy_B = (
                    copy_utils.tma_get_block_copy_fn(
                        tma_b,
                        src_tensor=tCgB,
                        dst_tensor=sB,
                        tma_multicast=b_tma_multicast,
                        cache_policy=cutlass.Int64(self.policy_b),
                    )
                    if const_expr(self.policy_b is not None)
                    else copy_utils.tma_get_block_copy_fn(
                        tma_b,
                        src_tensor=tCgB,
                        dst_tensor=sB,
                        tma_multicast=b_tma_multicast,
                    )
                )
                ab_prod = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.ab_stage
                )
                peek = ab_pipeline.producer_try_acquire(ab_prod)
                pdl_trig = const_expr(max(0, k_per_split - self.early_pdl_tail))
                for k_i in cutlass.range(k_per_split, unroll=1):
                    ab_pipeline.producer_acquire(ab_prod, peek)
                    bar = ab_pipeline.producer_get_barrier(ab_prod)
                    copy_A(k_start + k_i, ab_prod.index, tma_bar_ptr=bar)
                    copy_B(k_start + k_i, ab_prod.index, tma_bar_ptr=bar)
                    ab_pipeline.producer_commit(ab_prod)
                    if const_expr(self.early_pdl_tail > 0):
                        if k_i == pdl_trig:
                            cute.arch.griddepcontrol_launch_dependents()
                    ab_prod.advance()
                    peek = Boolean(True)
                    if k_i + 1 < k_per_split:
                        peek = ab_pipeline.producer_try_acquire(ab_prod)

            if warp_idx != self.ab_load_warp_id:
                tmem.wait_for_alloc()
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 1))

            if warp_idx == self.mma_warp_id:
                acc_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(acc_ptr, tCtAcc_fake.layout)
                tCrA = tiled_mma.make_fragment_A(sA)
                tCrB = tiled_mma.make_fragment_B(sB)
                acc = tCtAcc_base[None, None, None, 0]
                ab_cons = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.ab_stage
                )
                acc_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                peek = Boolean(True)
                if is_leader_cta:
                    peek = ab_pipeline.consumer_try_wait(ab_cons)
                    acc_pipeline.producer_acquire(acc_prod)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                num_kb = cute.size(tCrA, mode=[2])
                for k_i in cutlass.range(k_per_split, unroll=1):
                    if is_leader_cta:
                        ab_pipeline.consumer_wait(ab_cons, peek)
                        for kb in cutlass.range(num_kb, unroll_full=True):
                            kc = (None, None, kb, ab_cons.index)
                            cute.gemm(tiled_mma, acc, tCrA[kc], tCrB[kc], acc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab_pipeline.consumer_release(ab_cons)
                    ab_cons.advance()
                    peek = Boolean(True)
                    if k_i + 1 < k_per_split and is_leader_cta:
                        peek = ab_pipeline.consumer_try_wait(ab_cons)
                if is_leader_cta:
                    acc_pipeline.producer_commit(acc_prod)
                if const_expr(self.early_pdl_tail == 0):
                    cute.arch.griddepcontrol_launch_dependents()

            acc_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            acc_pipeline.consumer_wait(acc_cons)
            acc_ptr_epi = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(acc_ptr_epi, tCtAcc_fake.layout)

            tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
            t2r_op = sm100_utils.get_tmem_load_op(
                self.cta_tile_shape_mnk,
                LayoutEnum.ROW_MAJOR,
                cutlass.Float32,
                self.acc_dtype,
                epi_tile,
                use_2cta_instrs,
            )
            tiled_t2r = tcgen05.make_tmem_copy(t2r_op, tAcc_epi[(None, None, 0, 0, 0)])
            thr_t2r = tiled_t2r.get_slice(tidx)
            tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
            cAcc = cute.make_identity_tensor(self.cta_tile_shape_mnk[:2])
            cAcc_epi = cute.flat_divide(cAcc, epi_tile)
            tTR_cAcc = thr_t2r.partition_D(cAcc_epi)
            tTR_rAcc = cute.make_rmem_tensor(
                tTR_cAcc[None, None, None, 0, 0].shape, self.acc_dtype
            )
            mWs_mn = mWs[split_id, None, None]
            gWs_mn = cute.local_tile(mWs_mn, self.cta_tile_shape_mnk[:2], (bidx, bidy))
            gWs_epi = cute.flat_divide(gWs_mn, epi_tile)
            tTR_gWs = thr_t2r.partition_D(gWs_epi)
            m_limit = cute.size(mWs_mn, mode=[0]) - bidx * self.cta_tile_shape_mnk[0]
            n_limit = cute.size(mWs_mn, mode=[1]) - bidy * self.cta_tile_shape_mnk[1]
            full_tile = (m_limit >= self.cta_tile_shape_mnk[0]) and (
                n_limit >= self.cta_tile_shape_mnk[1]
            )
            copy_atom_r2g = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.acc_dtype)
            for epi_m in cutlass.range_constexpr(cute.size(tTR_tAcc, mode=[3])):
                for epi_n in cutlass.range_constexpr(cute.size(tTR_tAcc, mode=[4])):
                    cute.copy(tiled_t2r, tTR_tAcc[None, None, None, epi_m, epi_n, 0], tTR_rAcc)
                    tTR_gWs_sub = tTR_gWs[None, None, None, epi_m, epi_n]
                    if full_tile:
                        cute.copy(copy_atom_r2g, tTR_rAcc, tTR_gWs_sub)
                    else:
                        tTR_cAcc_sub = tTR_cAcc[None, None, None, epi_m, epi_n]
                        c_first = tTR_cAcc_sub[0]
                        c_last = tTR_cAcc_sub[cute.size(tTR_rAcc) - 1]
                        if (c_last[0] < m_limit) and (c_last[1] < n_limit):
                            cute.copy(copy_atom_r2g, tTR_rAcc, tTR_gWs_sub)
                        elif (c_first[0] < m_limit) and (c_first[1] < n_limit):
                            for idx in cutlass.range(cute.size(tTR_rAcc), unroll_full=True):
                                coord = tTR_cAcc_sub[idx]
                                if (coord[0] < m_limit) and (coord[1] < n_limit):
                                    tTR_gWs_sub[idx] = tTR_rAcc[idx]
            cute.arch.fence_view_async_tmem_load()
            acc_pipeline.consumer_release(acc_cons)

            tmem.relinquish_alloc_permit()
            tmem_free_barrier.arrive_and_wait()
            if const_expr(cute.size(cluster_layout_vmnk) > 1):
                cute.arch.cluster_arrive_relaxed()
                cute.arch.cluster_wait()
            tmem.free(acc_ptr_epi)

    return _LeanSplitK10Sm100


def _get_lean_s10_runner(
    tile_m: int,
    tile_n: int,
    tile_k: int,
    ab_stage: int | None,
    early_pdl_tail: int,
    n: int,
    device,
    *,
    cluster_m: int = 1,
    cluster_n: int = 1,
    evict_a: str | None = None,
    evict_b: str | None = None,
    k: int = 10240,
):
    """Return AOT-cached compiled Lean SM100 split-K GEMM runner."""
    global _LEAN_S10_CLS
    split_k = k // 1024
    key = (
        tile_m,
        tile_n,
        tile_k,
        ab_stage,
        early_pdl_tail,
        cluster_m,
        cluster_n,
        evict_a,
        evict_b,
        n,
        k,
    )
    runner = _LEAN_S10_RUNNERS.get(key)
    if runner is not None:
        return runner

    with _LEAN_S10_LOCK:
        runner = _LEAN_S10_RUNNERS.get(key)
        if runner is not None:
            return runner
        import torch
        from ....common.cute_aot_cache import load_or_compile_cute_aot

        torch.cuda.set_device(device)

        def _build():
            global _LEAN_S10_CLS
            import cutlass
            import cutlass.cute as cute
            from quack.compile_utils import make_fake_stream, make_fake_tensor as fake_tensor

            if _LEAN_S10_CLS is None:
                _LEAN_S10_CLS = _build_lean_s10_class()
            m_sym = cute.sym_int()
            a_f = fake_tensor(cutlass.BFloat16, (m_sym, k), divisibility=8, leading_dim=1)
            b_f = fake_tensor(cutlass.BFloat16, (n, k), divisibility=8, leading_dim=1)
            ws_f = fake_tensor(cutlass.Float32, (split_k, m_sym, n), divisibility=4, leading_dim=2)
            obj = _LEAN_S10_CLS(
                tile_m,
                tile_n,
                tile_k,
                ab_stage,
                early_pdl_tail,
                cluster_m=cluster_m,
                cluster_n=cluster_n,
                evict_a=evict_a,
                evict_b=evict_b,
                split_k=split_k,
            )
            return cute.compile(
                obj, a_f, b_f, ws_f, make_fake_stream(), options="--enable-tvm-ffi"
            )

        compiled = load_or_compile_cute_aot(
            key_parts=(
                "qwen38_gr_lean_s10_sm100_v3",
                tile_m,
                tile_n,
                tile_k,
                ab_stage,
                early_pdl_tail,
                cluster_m,
                cluster_n,
                evict_a,
                evict_b,
                n,
                k,
            ),
            source_files=(Path(__file__).resolve(),),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _LEAN_S10_RUNNERS[key] = compiled
        return compiled


def _select_lean_s10_config(m: int, n: int, device):
    """Select tile/cluster/stage configuration for Lean SM100 split-K GEMM."""
    if n == 256:
        # S8 BK64/UMMA_K16 DAG: keep 1-wave occupancy across 148/152 SMs.
        if m <= 4:
            return (64, 64, 64, 12, 2, 1, 1, None, None)
        if m <= 128:
            return (64, 32, 128, 8, 2, 1, 1, None, None)
        if m <= 256:
            return (64, 64, 64, 12, 2, 1, 1, None, None)
        return (256, 64, 64, None, 4, 2, 1, "last", "first")
    if n == 320 and m > 256:
        # 128x64x64 c11 gives 150 CTAs on 152-SM GB300; 148-SM B200 stays on 256x128x64 c21.
        if sm_count(device) >= 150:
            return (128, 64, 64, None, 4, 1, 1, None, None)
        return (256, 128, 64, None, 4, 2, 1, "last", "first")
    if m <= 4:
        return (64, 64, 64, 12, 2, 1, 1, None, None)
    if m <= 64:
        return (64, 32, 128, 8, 2, 1, 1, None, None)
    if m <= 128:
        return (64, 64, 64, 12, 2, 1, 1, None, None)
    if m <= 256:
        return (256, 64, 64, None, 4, 2, 1, "last", "first")
    return (256, 128, 64, None, 4, 2, 1, "last", "first")


def _explicit_gemm_pdl_validated(x, weight, out, m, n, k):
    """Internal fast path for callers that already validated operands, set device, and patched QuACK."""
    global _SPLIT_K_REDUCE, _GET_RAW_STREAM, _GET_REDUCE_PDL_LAUNCHER
    import torch

    split_k = k // 1024
    dev_idx = x.device.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    compiling = torch.compiler.is_compiling()

    # Decode / small-M Lean SM100 split-K + PDL reducer with reusable scratch workspace.
    if n == 4 and m <= 128:
        fast_key = (dev_idx, m, k)
        entry = None if compiling else _LEAN_N4_FAST_CACHE.get(fast_key)
        if entry is None:
            ws = _get_lean_s10_workspace(m, n, x.device, split_k=split_k)
            runner = _get_lean_s10_runner(64, 8, 128, 8, 2, n, x.device, k=k)
            grid_m = (m + 15) >> 4
            if not compiling and not torch.cuda.is_current_stream_capturing():
                _LEAN_N4_FAST_CACHE[fast_key] = (ws, runner, grid_m)
        else:
            ws, runner, grid_m = entry
        runner(x, weight, ws)
        _tiny_reduce_s10_n4_pdl[(grid_m,)](
            ws, out, m, out.stride(0), SPLIT_K=split_k, num_warps=1, launch_pdl=True
        )
        return out

    if n in _LEAN_WIDE_NS and m <= _LEAN_S10_MAX_M:
        fast_key = (dev_idx, m, n, k)
        entry = None if compiling else _LEAN_S10_FAST_CACHE.get(fast_key)
        if entry is not None:
            ws, ws_ptr, runner, reduce_fn = entry
            runner(x, weight, ws)
            if reduce_fn is not None and reduce_fn(
                ws_ptr, out.data_ptr(), m, n, out.stride(0), split_k, _GET_RAW_STREAM(dev_idx)
            ) == 0:
                return out
            if _SPLIT_K_REDUCE is None:
                from .reduce_pdl import split_k_reduce
                _SPLIT_K_REDUCE = split_k_reduce
            _SPLIT_K_REDUCE(ws, out.unsqueeze(0), split_k)
            return out

        ws = _get_lean_s10_workspace(m, n, x.device, split_k=split_k)
        tile_m, tile_n, tile_k, ab_stage, early_pdl_tail, cluster_m, cluster_n, evict_a, evict_b = (
            _select_lean_s10_config(m, n, x.device)
        )
        runner = _get_lean_s10_runner(
            tile_m,
            tile_n,
            tile_k,
            ab_stage,
            early_pdl_tail,
            n,
            x.device,
            cluster_m=cluster_m,
            cluster_n=cluster_n,
            evict_a=evict_a,
            evict_b=evict_b,
            k=k,
        )
        reduce_fn = None
        if not compiling and split_k in (8, 10) and (n & 3) == 0 and out.is_cuda:
            if _GET_RAW_STREAM is None:
                _GET_RAW_STREAM = torch._C._cuda_getCurrentRawStream
            if _GET_REDUCE_PDL_LAUNCHER is None:
                from .reduce_pdl_host import get_reduce_pdl_launcher
                _GET_REDUCE_PDL_LAUNCHER = get_reduce_pdl_launcher
            reduce_fn = _GET_REDUCE_PDL_LAUNCHER(dev_idx)
        if not compiling and not torch.cuda.is_current_stream_capturing() and out.is_cuda:
            _LEAN_S10_FAST_CACHE[fast_key] = (ws, ws.data_ptr(), runner, reduce_fn)
        runner(x, weight, ws)
        if reduce_fn is not None and reduce_fn(
            ws.data_ptr(), out.data_ptr(), m, n, out.stride(0), split_k, _GET_RAW_STREAM(dev_idx)
        ) == 0:
            return out
        if _SPLIT_K_REDUCE is None:
            from .reduce_pdl import split_k_reduce
            _SPLIT_K_REDUCE = split_k_reduce
        _SPLIT_K_REDUCE(ws, out.unsqueeze(0), split_k)
        return out

    from quack.gemm import gemm, _staged_split_k_workspace
    from quack.gemm_config import SplitKMode
    from quack.gemm_tvm_ffi_utils import (
        tensor_key, plan_scheduler_args, make_varlen_args, launch_gemm,
    )

    tile_m = 128 if n == 4 else (64 if m <= 512 else 128)
    tile_n = 16 if n == 4 else 64
    a, b, d = x.unsqueeze(0), weight.unsqueeze(0), out.unsqueeze(0)
    key = (tensor_key(a), tensor_key(b), tensor_key(d), tile_m, tile_n, split_k, x.device)
    plan = _PLANS.get(key)
    if plan is None:
        plan = gemm(a, b, d, None, None,
                    tile_M=tile_m, tile_N=tile_n, tile_K=64, cluster_M=1, cluster_N=1,
                    pingpong=False, persistent=True, is_dynamic_persistent=False,
                    split_k=split_k, split_k_mode=SplitKMode.SEPARATE)
        assert plan.epi_static is not None and not plan.use_d_as_c
        _PLANS[key] = plan
    # Always run the candidate path, including the cold call, so an un-warmed
    # shape cannot silently capture only the parent reducer in a CUDA graph.
    workspace = _staged_split_k_workspace(d, split_k)
    sched = plan_scheduler_args(plan, None, None, None, A=a)
    launch_gemm(plan, a, b, workspace, None, plan.epi_static, sched,
                make_varlen_args(None, None, None), None, None)
    if _SPLIT_K_REDUCE is None:
        from .reduce_pdl import split_k_reduce
        _SPLIT_K_REDUCE = split_k_reduce
    _SPLIT_K_REDUCE(workspace, d, split_k)
    return out


def explicit_gemm_pdl(x, weight, out):
    import torch
    from . import _ensure_quack_patched, _validate_operands

    m, n = _validate_operands(x, weight, out)
    k = int(x.shape[1])
    torch.cuda.set_device(x.device)
    _ensure_quack_patched()
    return _explicit_gemm_pdl_validated(x, weight, out, m, n, k)


_ORIG_EXPLICIT_GEMM_PDL = explicit_gemm_pdl
