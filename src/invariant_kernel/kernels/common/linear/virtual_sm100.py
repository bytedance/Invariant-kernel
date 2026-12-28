# Copyright (c) 2025-2026, QuACK team.
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-09-21.
#
# Original file was released under the Apache License 2.0, with the full
# license text available at src/invariant_kernel/kernels/qwen38/gr/virtual/LICENSE.quack.
#
# This modified file is released under the same license.

"""BF16 SM100 virtual split-K, derived from Quack 0.6.4.

Quack revision 4709411169dcc3dc4e23f8f32f385eb4b6871d9d, gemm_sm100.py.
The kernel method retains the upstream TMA/UMMA scheduler and transport.
The two changed regions publish/consume a TMEM partial every K1024 and
fold it into a per-thread FP32 prefix. See PROVENANCE.md and LICENSE.quack.
Used by the Qwen3.8 / Qwen4 GR projections (``kernels/qwen38/gr/virtual``),
the TP4 single-GPU tree replay (``Qwen38OProjectionKernel``) and the FP8 TP tree
(``kernels/common/fp8/tp_tree_cute``).
"""
from typing import Optional, Type, Tuple, Union, Callable, Literal
from functools import partial
import math

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync, tcgen05
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass.cute.nvgpu.warp import (
    LdMatrix8x8x16bOp,
    LdMatrix16x16x8bOp,
    StMatrix8x8x16bOp,
    StMatrix16x8x8bOp,
)
from cutlass import Int32, Float32, Boolean, const_expr
from cutlass.utils import LayoutEnum
from cutlass.cute.experimental import iket


from quack.pipeline import (
    PipelineAsync as QuackPipelineAsync,
    PipelineCpAsync,
    PipelineTmaUmma,
    PipelineTmaCpAsyncUmma,
    PipelineUmmaAsync,
    mbarrier_arrive_release_cluster,
    mbarrier_acquire_cluster,
)
from quack.dsl.smem_struct import Reserved, partitioned_struct
from quack.tile_scheduler import (
    TileSchedulerOptions,
    ag_wait_m_tile,
)
from quack.varlen_utils import VarlenArguments, VarlenManager
from quack.gemm_base import GemmTmaBase, NamedBarrierGemm
from quack.gemm_config import SplitKMode
from quack import layout_utils
from quack import pipeline_checks
import quack.copy_utils as copy_utils
import quack.sm100_utils as quack_sm100_utils
from quack.epilogue.quantize_out import active_row_sfd_reqs
from quack.layout_utils import tile_atom_to_shape_SF_strided

from typing import NamedTuple
from quack.cute_dsl_utils import mlir_namedtuple
from quack.gemm_default_epi import GemmDefaultSm100
from quack.rounding import RoundingMode


@mlir_namedtuple
class VirtualEpilogueArguments(NamedTuple):
    alpha: Optional[Float32 | cute.Tensor] = None
    beta: Optional[Float32 | cute.Tensor] = None
    mRowVecBroadcast: Optional[cute.Tensor] = None
    mColVecBroadcast: Optional[cute.Tensor] = None
    add_to_output: cutlass.Constexpr[bool] = False
    rounding_mode: cutlass.Constexpr[int] = RoundingMode.RN
    sr_seed: Optional[Int32 | cute.Tensor] = None
    split_k_semaphore: Optional[cute.Tensor] = None
    split_k_workspace: Optional[cute.Tensor] = None
    mSFD: Optional[cute.Tensor] = None
    sfd_norm_const: Optional[Float32] = None
    mSFDCol: Optional[cute.Tensor] = None
    debug: Optional[cute.Tensor] = None


class VirtualGemmSm100(GemmDefaultSm100):
    """BF16 SM100 virtual split-K GEMM with configurable K1024 logical regions."""

    EpilogueArguments = VirtualEpilogueArguments
    _extra_param_fields = GemmDefaultSm100._extra_param_fields + (
        ("debug", Optional[cute.Tensor], None),
    )

    def __init__(self, tile_m=128, tile_n=128, *, ab_stages=None, acc_stages=None, epilogue_n=None, region_unroll=1,
                 cluster_m=1, cluster_n=1, tile_k=64, persistent=True, use_clc_persistence=False, epi_stages=None,
                 virtual_splits: int = 10):
        from .sm100_core import _validate_2cta_tile_n

        _validate_2cta_tile_n(cluster_m, tile_n, context="VirtualGemmSm100")
        super().__init__(Float32, cutlass.BFloat16, (tile_m, tile_n, tile_k), (cluster_m, cluster_n, 1),
                         use_clc_persistence=use_clc_persistence, use_pdl=True, split_k=1)
        self.is_persistent = persistent
        self.virtual_splits = int(virtual_splits)
        self.requested_ab_stages = ab_stages
        self.requested_acc_stages = acc_stages
        self.requested_epi_stages = epi_stages
        self.requested_epilogue_n = epilogue_n
        self.region_unroll = region_unroll
        self.prefix_dtype = self.acc_dtype

    def _compute_stages(self, *args, **kwargs):
        # This hook runs before SMEM layouts/TMA atoms are formed. Changing the
        # epilogue subtile here keeps their transport and allocation consistent.
        args = list(args)
        if self.requested_epilogue_n is not None:
            self.epi_tile = (self.epi_tile[0], self.requested_epilogue_n)
            args[3] = self.epi_tile
        acc, ab, epi, epi_c = super()._compute_stages(*args, **kwargs)
        if self.requested_ab_stages is not None:
            if not 2 <= self.requested_ab_stages <= ab:
                raise ValueError('requested AB stages exceed the existing SMEM budget')
            ab = self.requested_ab_stages
        if self.requested_acc_stages is not None:
            acc = self.requested_acc_stages
        if self.requested_epi_stages is not None:
            epi = min(epi, self.requested_epi_stages)
        self.schedule_summary = {
            'epilogue_tile': str(self.epi_tile), 'cta_shape': str(self.cta_tile_shape_mnk),
            'ab_stages': ab, 'acc_stages': acc, 'epi_stages': epi,
        }
        return acc, ab, epi, epi_c

    def epi_to_underlying_arguments(self, args, *, loc=None, ip=None):
        params = super().epi_to_underlying_arguments(args, loc=loc, ip=ip)
        params.debug = args.debug
        return params

    @cute.jit
    def load_prefix_subtile(self, tiled_copy_r2s, prefix, tRS_rD, epi_coord, **kwargs):
        r = tiled_copy_r2s.retile(prefix[None, None, None, epi_coord[1]])
        if const_expr(self.prefix_dtype != self.acc_dtype):
            tRS_rD.store(r.load().to(self.acc_dtype))
        else:
            tRS_rD.store(r.load())

    @cute.jit
    def make_aux_fold_buffer(self, tTR_rAcc, epi_tile_num):
        return None

    @cute.jit
    def fold_virtual_region(self, prefix, aux_buf, tTR_rAcc, virtual_region, epi_idx):
        p = prefix[None, None, None, epi_idx]
        if virtual_region == 0:
            p.store(tTR_rAcc.load())
        else:
            p.store(p.load() + tTR_rAcc.load())

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: Optional[cute.CopyAtom],
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_sfa: Optional[cute.CopyAtom],
        mSFA_mkl: Optional[cute.Tensor],
        tma_atom_sfb: Optional[cute.CopyAtom],
        mSFB_chunks: Optional[cute.Tensor],
        tma_atom_d: Optional[cute.CopyAtom],
        mD_mnl: Optional[cute.Tensor],
        tma_atom_c: Optional[cute.CopyAtom],
        mC_mnl: Optional[cute.Tensor],
        epilogue_params,
        varlen_params: VarlenManager.Params,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout: cute.ComposedLayout,
        a_smem_load_layout: cute.ComposedLayout,
        b_smem_layout: cute.ComposedLayout,
        sfa_smem_layout: Optional[cute.Layout],
        sfb_smem_layout: Optional[cute.Layout],
        epi_smem_layout: Union[cute.Layout, cute.ComposedLayout, None],
        epi_c_smem_layout: Union[cute.Layout, cute.ComposedLayout, None],
        epi_tile: cute.Tile,
        tile_sched_params,
        TileSchedulerCls: cutlass.Constexpr[Callable],
    ):
        """
        GPU device kernel performing the Persistent batched GEMM computation.
        """

        varlen_m = const_expr(varlen_params.cu_seqlens_m is not None)
        varlen_k = const_expr(varlen_params.cu_seqlens_k is not None)
        assert not (varlen_m and varlen_k)
        if const_expr(self.gather_A):
            assert varlen_m or varlen_k
        has_D = const_expr(mD_mnl is not None)
        has_C = const_expr(mC_mnl is not None)
        has_epi_load = const_expr(self.epi_c_stage > 0)

        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        # Prefetch Tma desc
        if warp_idx == self.ab_load_warp_id:
            for tma_atom in (
                tma_atom_a,
                tma_atom_b,
                tma_atom_sfa,
                tma_atom_sfb,
                tma_atom_d,
                tma_atom_c,
            ):
                if const_expr(tma_atom is not None):
                    cpasync.prefetch_descriptor(tma_atom)

        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2

        # Setup cta/thread coordinates
        # Coords inside cluster
        bidx, _, _ = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        # Coord inside cta
        tidx, _, _ = cute.arch.thread_idx()

        # Alloc and init: a+b full/empty, accumulator full/empty, tensor memory dealloc barrier
        smem = cutlass.utils.SmemAllocator()
        storage = self.shared_storage.allocate(smem)

        # Initialize pipelines and states
        ab_pipeline = self.make_ab_pipeline(
            tiled_mma=tiled_mma,
            cluster_layout_vmnk=cluster_layout_vmnk,
            is_leader_cta=is_leader_cta,
        )
        epi_pipeline = None
        if const_expr(has_epi_load):
            epi_pipeline = self.make_epi_pipeline(tx_count=self.epi_load_bytes_per_stage)
        acc_pipeline = self.make_acc_pipeline(cluster_layout_vmnk=cluster_layout_vmnk)
        sched_pipeline = None
        sched_data = None
        if const_expr(self.is_persistent):
            sched_pipeline = self.make_sched_pipeline(self.cluster_shape_mnk, has_C=has_epi_load)
            sched_data = storage.sched_data.get_tensor(cute.make_layout((4, self.sched_stage)))
        a_prefetch_pipeline = None
        if const_expr(self.gather_A):
            a_prefetch_pipeline = self.make_a_prefetch_pipeline()

        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierGemm.TmemPtr),
            num_threads=cute.arch.WARP_SIZE * len((self.mma_warp_id, *self.epilog_warp_id)),
        )
        # Tensor memory dealloc barrier init
        tmem = cutlass.utils.TmemAllocator(
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilog_warp_id[0],
            is_two_cta=use_2cta_instrs,
        )

        # Cluster arrive after barrier init
        pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)

        # Setup smem tensor A/B/D
        # (MMA, MMA_M, MMA_K, STAGE)
        sA_mma = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
        sA = storage.sA.get_tensor(a_smem_load_layout.outer, swizzle=a_smem_load_layout.inner)
        # (MMA, MMA_N, MMA_K, STAGE)
        sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
        sAIdx = None
        if const_expr(self.gather_A):
            a_idx_smem_dim = self.cta_tile_shape_mnk[0] if varlen_m else self.cta_tile_shape_mnk[2]
            a_idx_smem_layout = cute.make_layout((a_idx_smem_dim, self.a_prefetch_stage))
            sAIdx = storage.sAIdx.get_tensor(a_idx_smem_layout)
        sSFA, sSFB, sSFB_chunks = None, None, None
        if const_expr(self.blockscaled):
            # (MMA, MMA_M, MMA_K, STAGE)
            sSFA = storage.sSFA.get_tensor(sfa_smem_layout)
            # (MMA, MMA_N, MMA_K, STAGE)
            sSFB = storage.sSFB.get_tensor(sfb_smem_layout)
            # Chunk view of the same bytes for the SFB TMA load: one 512-B SF
            # atom-chunk = 256 x Int16, k-chunks inner, atoms outer (the order
            # make_smem_layout_sfb produces; asserted against sfb_smem_layout
            # at TMA setup). Compact column-major.
            sSFB_chunks = cute.make_tensor(
                cute.recast_ptr(sSFB.iterator, dtype=cutlass.Int16),
                cute.make_layout(
                    (256, self.sfb_chunks_per_ktile, self.sfb_window_atoms, self.ab_stage)
                ),
            )
        sD = None
        if const_expr(has_D):
            # (EPI_TILE_M, EPI_TILE_N, STAGE)
            sD = storage.sD.get_tensor(epi_smem_layout.outer, swizzle=epi_smem_layout.inner)
        sC = None
        if const_expr(has_C):
            sC = storage.sC.get_tensor(epi_c_smem_layout.outer, swizzle=epi_c_smem_layout.inner)
        epi_smem_tensors = self.epi_get_smem_tensors(epilogue_params, storage)

        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)

        # (MMA, MMA_M, MMA_N)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        # (MMA, MMA_M, MMA_N, STAGE)
        tCtAcc_fake = tiled_mma.make_fragment_C(
            cute.append(acc_shape, self.num_acc_stage if not self.overlap_accum_sf else 2)
        )

        varlen_manager = VarlenManager.create(
            varlen_params,
            # Only used if not varlen_m
            len_m_static=Int32(
                cute.size(mA_mkl, mode=[0])
                if varlen_k or varlen_params.mAIdx is None
                else varlen_params.mAIdx.shape[0]
            ),
            len_k_static=Int32(cute.size(mA_mkl, mode=[1])),
            len_n_static=Int32(cute.size(mB_nkl, mode=[0])),
        )

        TileSchedulerCls = partial(
            TileSchedulerCls.create,
            tile_sched_params,
            sched_data,
            sched_pipeline,
            throttle_barrier=self.clc_throttle_barrier,
        )

        epi_load_barrier = None
        if const_expr(has_epi_load):
            epi_load_barrier = pipeline.NamedBarrier(
                barrier_id=int(NamedBarrierGemm.EpilogueLoad),
                num_threads=(self.num_ab_load_warps + 1) * cute.arch.WARP_SIZE,
            )

        # Cluster wait before tensor memory alloc
        pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)

        # Specialized AB load warps
        if (
            warp_idx >= self.ab_load_warp_id
            and warp_idx < self.ab_load_warp_id + self.num_ab_load_warps
        ):
            # PDL: wait for prior kernel before any TMA loads (matches cutlass C++ main_load)
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            if const_expr(self.gather_A):
                cute.arch.setmaxregister_decrease(self.num_regs_other)
            # Persistent tile scheduling loop
            tile_scheduler = TileSchedulerCls()
            work_tile = tile_scheduler.initial_work_tile_info()
            ag_last_gate = Int32(-1)  # 1-entry satisfied-gate cache (see ag_wait_m_tile)
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.ab_stage
            )
            a_prefetch_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.a_prefetch_stage
            )
            do_epi_load_barrier_arrive = Boolean(True)
            # CLC throttle producer: only the first load warp of CTA 0 in the
            # cluster signals; commit once per work tile started, or the scheduler
            # warp starves of credits.
            is_throttle_producer = Boolean(warp_idx == self.ab_load_warp_id)
            if const_expr(cute.size(cluster_layout_vmnk) > 1):
                is_throttle_producer = is_throttle_producer & Boolean(
                    cute.arch.block_idx_in_cluster() == 0
                )
            while work_tile.is_valid_tile:
                tile_scheduler.throttle_producer_commit(is_throttle_producer)
                # (pid_m, pid_n, split_idx | None, batch_idx), decoded by the scheduler
                tile_coord_mnkl = work_tile.tile_idx
                batch_idx, split_idx = tile_coord_mnkl[3], tile_coord_mnkl[2]
                # AllGather+GEMM: block until this tile's M-shard of A has been
                # pulled into local HBM by the copy stream. Only the load warp
                # gates — the MMA/epilogue warps are downstream of the AB
                # pipeline. With the ring-rotated shard-major schedule the flag
                # is normally already set and this is a single L2 load.
                # getattr: the varlen/triangular scheduler Params classes have
                # no ag_* fields at all (pre-existing trace error since the AG
                # gate landed; surfaced on any cold-cache varlen compile).
                if const_expr(getattr(tile_sched_params, "ag", None) is not None):
                    iket.range_push("ag_wait")
                    ag_last_gate = ag_wait_m_tile(
                        tile_sched_params,
                        tile_coord_mnkl[0],
                        self.cluster_shape_mnk[0],
                        ag_last_gate,
                    )
                    iket.range_pop()
                # Local_tile partition global tensors
                mma_tile_coord_mnl = (
                    tile_coord_mnkl[0] // cute.size(tiled_mma.thr_id.shape),
                    tile_coord_mnkl[1],
                    tile_coord_mnkl[3],
                )
                gA_mk = None
                if const_expr(not self.gather_A):
                    mA_mk = varlen_manager.offset_batch_A(mA_mkl, batch_idx)
                    # (bM, bK, RestK)
                    gA_mk = cute.local_tile(
                        mA_mk,
                        cute.select(self.mma_tiler, [0, 2]),
                        (mma_tile_coord_mnl[0], None),
                    )
                # (bN, bK, RestK)
                gB_nk = cute.local_tile(
                    varlen_manager.offset_batch_B(mB_nkl, batch_idx),
                    cute.select(self.mma_tiler, [1, 2]),
                    (mma_tile_coord_mnl[1], None),
                )
                if const_expr(self.blockscaled):
                    # (bM, bK)
                    # SFA uses the tile-aligned per-batch offset (padded SF layout), not
                    # the A-data offset — allows varlen_m seqlens that aren't
                    # multiples of 128.
                    gSFA_mkl = cute.local_tile(
                        varlen_manager.offset_batch_SFA(mSFA_mkl, batch_idx),
                        cute.select(self.mma_tiler, [0, 2]),
                        (mma_tile_coord_mnl[0], None),
                    )
                    # (chunk, chunks-per-k-tile, window-atoms, RestK)
                    # SFB is chunk-granular: place the tile's SF window at atom
                    # coordinate j*tile_n/128, as a domain_offset because it is
                    # free-form, not a tiler multiple (tile_n=64 shares an atom
                    # between adjacent tiles, tile_n=192 advances 1.5 atoms per
                    # tile — both are just this one formula).
                    sfb_first_atom = (mma_tile_coord_mnl[1] * self.cta_tile_shape_mnk[1]) // 128
                    gSFB_chunks = cute.local_tile(
                        cute.domain_offset(
                            (None, None, sfb_first_atom),
                            varlen_manager.offset_batch_SFB(mSFB_chunks, batch_idx),
                        ),
                        (256, self.sfb_chunks_per_ktile, self.sfb_window_atoms),
                        (0, None, 0),
                    )

                # Partition global tensor for TiledMMA_A/B/D
                # Then partition global/shared tensor for TMA load A/B
                len_k = varlen_manager.len_k(batch_idx)
                # block_copy's lowering wants the coordinate held fixed by the
                # multicast mask: A/SFA are same-M across N peers, while B/SFB
                # are same-N across M peers. Degenerate cluster dimensions are
                # left for the compiler lowering to simplify.
                a_tma_multicast = {
                    "cluster_shape": self.cluster_shape_mnk[:2],
                    "multicast_dim": "M",
                }
                b_tma_multicast = {
                    "cluster_shape": self.cluster_shape_mnk[:2],
                    "multicast_dim": "N",
                }
                # SFB is duplicated (not V-split like B) across the 2-CTA MMA
                # pair, so unlike B its multicast group spans every cluster-M
                # CTA including the pair peer: use_2cta_mma_inst=False makes
                # the lowering slice/multicast across all of them (halving SFB
                # gmem traffic within a pair), while the op's cta_group still
                # aggregates transaction bytes at the pair leader's barrier.
                sfb_tma_multicast = {
                    "cluster_shape": self.cluster_shape_mnk[:2],
                    "multicast_dim": "N",
                    "use_2cta_mma_inst": False,
                }
                copy_A, prefetch_A = None, None
                if const_expr(not self.gather_A):
                    # (MMA, MMA_M, MMA_K, RestK)
                    tCgA = thr_mma.partition_A(gA_mk)
                    copy_A = copy_utils.tma_get_block_copy_fn(
                        tma_atom_a, src_tensor=tCgA, dst_tensor=sA, tma_multicast=a_tma_multicast
                    )
                else:
                    # For varlen_m paths (TMA or cp.async): consume indices from
                    # a_prefetch_pipeline once per work tile.
                    sAIdx_stage = sAIdx
                    if const_expr(varlen_m):
                        a_prefetch_pipeline.consumer_wait(a_prefetch_consumer_state)
                        sAIdx_stage = sAIdx[None, a_prefetch_consumer_state.index]
                    copy_A, prefetch_A = self._make_gather_A_copy(
                        mA_mkl,
                        sA,
                        sAIdx_stage,
                        tma_atom_a,
                        varlen_manager,
                        tile_coord_mnkl,
                        batch_idx,
                        warp_idx,
                    )
                    if const_expr(varlen_m):
                        a_prefetch_pipeline.consumer_release(a_prefetch_consumer_state)
                        a_prefetch_consumer_state.advance()
                    if const_expr(prefetch_A is not None):
                        prefetch_A = partial(prefetch_A, a_prefetch_pipeline)
                # (MMA, MMA_N, MMA_K, RestK)
                tCgB = thr_mma.partition_B(gB_nk)
                if const_expr(self.blockscaled):
                    # (MMA, MMA_M, MMA_K)
                    tCgSFA = thr_mma.partition_A(gSFA_mkl)
                # TMA load B partition_S/D
                copy_B = copy_utils.tma_get_block_copy_fn(
                    tma_atom_b, src_tensor=tCgB, dst_tensor=sB, tma_multicast=b_tma_multicast
                )
                copy_SFA, copy_SFB = None, None
                if const_expr(self.blockscaled):
                    #  TMA load SFA partition_S/D
                    copy_SFA = copy_utils.tma_get_block_copy_fn(
                        tma_atom_sfa,
                        src_tensor=tCgSFA,
                        dst_tensor=sSFA,
                        tma_multicast=a_tma_multicast,
                    )
                    # SFB multicast: same-N across all cluster-M CTAs (see
                    # sfb_tma_multicast above).
                    copy_SFB = copy_utils.tma_get_block_copy_fn(
                        tma_atom_sfb,
                        src_tensor=gSFB_chunks,
                        dst_tensor=sSFB_chunks,
                        tma_multicast=sfb_tma_multicast,
                    )
                k_tile_total = cute.ceil_div(len_k, self.cta_tile_shape_mnk[2])
                k_tile_start, k_tile_cnt = tile_scheduler.get_split_k_tile_range(
                    k_tile_total, split_idx
                )
                iket.range_push("tma_load")
                if const_expr(not self.gather_A):
                    ab_producer_state = self.load_tma(
                        ab_pipeline,
                        ab_producer_state,
                        [copy_A, copy_B, copy_SFA, copy_SFB],
                        k_tile_cnt,
                        k_tile_start=k_tile_start,
                    )
                elif const_expr(self.use_tma_gather):
                    ab_producer_state, a_prefetch_consumer_state = self.load_AB_tma_gather(
                        ab_pipeline,
                        ab_producer_state,
                        a_prefetch_consumer_state,
                        copy_A,
                        prefetch_A,
                        copy_B,
                        k_tile_cnt,
                    )
                else:
                    ab_producer_state, a_prefetch_consumer_state = self.load_AB_gather_A(
                        ab_pipeline,
                        ab_producer_state,
                        a_prefetch_consumer_state,
                        copy_A,
                        prefetch_A,
                        copy_B,
                        k_tile_cnt,
                    )
                iket.range_pop()
                if const_expr(epi_load_barrier is not None):
                    # In the first work tile, the epi load warp will wait for the signal
                    # from the mainloop load warp to start loading C, to avoid interfering
                    # with loading A and B.
                    if do_epi_load_barrier_arrive:
                        epi_load_barrier.arrive()
                        do_epi_load_barrier_arrive = Boolean(False)
                # Advance to next tile
                iket.range_push("sched_fetch")
                tile_scheduler.advance_to_next_work()
                work_tile = tile_scheduler.get_current_work()
                iket.range_pop()
            # Wait A/B buffer empty
            if warp_idx == self.ab_load_warp_id:
                ab_pipeline.producer_tail(ab_producer_state)

        # Specialized scheduler warp
        if const_expr(self.is_persistent or self.gather_A):
            if warp_idx == self.scheduler_warp_id:
                # PDL: wait for prior kernel before reading CLC state (matches cutlass C++ sched)
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                if const_expr(self.gather_A):
                    cute.arch.setmaxregister_decrease(self.num_regs_other)
                is_scheduler_warp = True
                if const_expr(cute.size(cluster_layout_vmnk) > 1):
                    is_scheduler_warp = cute.arch.block_idx_in_cluster() == 0
                # Persistent tile scheduling loop
                tile_scheduler = TileSchedulerCls(is_scheduler_warp=is_scheduler_warp)
                work_tile = tile_scheduler.initial_work_tile_info()
                while work_tile.is_valid_tile:
                    # Advance to next tile
                    iket.range_push("clc_produce")
                    tile_scheduler.advance_to_next_work(is_scheduler_warp=is_scheduler_warp)
                    iket.range_pop()
                    iket.range_push("clc_consume")
                    work_tile = tile_scheduler.get_current_work()
                    iket.range_pop()
                    # End of persistent scheduler loop
                if is_scheduler_warp:
                    tile_scheduler.producer_tail()
                    # Drain the pending padding tail with SERIAL-OBSERVED
                    # cancels (issue -> wait -> decode, one at a time), gated
                    # on a decoded-phantom retirement. The old fire-and-forget
                    # burst spray caused the July 2026 varlen corruption; see
                    # cancel_pending_tail and
                    # AI/clc_spurious_invalid_investigation.md.
                    tile_scheduler.cancel_pending_tail()

        # Specialized A-index prefetch warp (gather_A only)
        if const_expr(self.gather_A):
            if warp_idx == self.a_prefetch_warp_id:
                cute.arch.setmaxregister_decrease(self.num_regs_other)
                tile_M = self.cta_tile_shape_mnk[0]
                tile_K = self.cta_tile_shape_mnk[2]
                tiled_copy_AIdx = copy_utils.tiled_copy_1d(Int32, num_threads=32, is_async=True)
                thr_copy_AIdx = tiled_copy_AIdx.get_slice(cute.arch.lane_idx())
                tAsAIdx = thr_copy_AIdx.partition_D(sAIdx)
                tAcAIdx = thr_copy_AIdx.partition_S(
                    cute.make_identity_tensor(tile_M if varlen_m else tile_K)
                )
                # Persistent tile scheduling loop
                tile_scheduler = TileSchedulerCls()
                work_tile = tile_scheduler.initial_work_tile_info()
                a_prefetch_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.a_prefetch_stage
                )
                while work_tile.is_valid_tile:
                    tile_coord_mnkl = work_tile.tile_idx
                    batch_idx = tile_coord_mnkl[3]
                    mAIdx_mk = varlen_manager.offset_batch_AIdx(batch_idx)
                    if const_expr(varlen_m):
                        # (tile_M,)
                        gAIdx = cute.local_tile(mAIdx_mk, (tile_M,), (tile_coord_mnkl[0],))
                        tAgAIdx = thr_copy_AIdx.partition_S(gAIdx)
                        len_m = varlen_manager.len_m(batch_idx)
                        m_limit = len_m - tile_coord_mnkl[0] * tile_M
                        tApAIdx_m = cute.make_rmem_tensor((1, tAsAIdx.shape[1]), Boolean)
                        for m in cutlass.range(tAsAIdx.shape[1], unroll_full=True):
                            tApAIdx_m[0, m] = tAcAIdx[0, m] < m_limit
                        a_prefetch_pipeline.producer_acquire(a_prefetch_producer_state)
                        cute.copy(
                            thr_copy_AIdx,
                            tAgAIdx,
                            tAsAIdx[None, None, a_prefetch_producer_state.index],
                            pred=tApAIdx_m,
                        )
                        a_prefetch_pipeline.producer_commit(a_prefetch_producer_state)
                        a_prefetch_producer_state.advance()
                    else:
                        # (tile_K, RestK)
                        gAIdx = cute.flat_divide(mAIdx_mk, (tile_K,))
                        tAgAIdx = thr_copy_AIdx.partition_S(gAIdx)
                        len_k = varlen_manager.len_k(batch_idx)
                        k_tile_cnt = cute.ceil_div(len_k, tile_K)
                        for k_tile in cutlass.range(k_tile_cnt - 1, unroll=1):
                            a_prefetch_pipeline.producer_acquire(a_prefetch_producer_state)
                            cute.copy(
                                thr_copy_AIdx,
                                tAgAIdx[None, None, k_tile],
                                tAsAIdx[None, None, a_prefetch_producer_state.index],
                            )
                            a_prefetch_pipeline.producer_commit(a_prefetch_producer_state)
                            a_prefetch_producer_state.advance()
                        if 0 < k_tile_cnt:
                            k_tile = k_tile_cnt - 1
                            k_limit = len_k - k_tile * tile_K
                            tApAIdx_k = cute.make_rmem_tensor((1, tAsAIdx.shape[1]), Boolean)
                            for m in cutlass.range(tAsAIdx.shape[1], unroll_full=True):
                                tApAIdx_k[0, m] = tAcAIdx[0, m] < k_limit
                            a_prefetch_pipeline.producer_acquire(a_prefetch_producer_state)
                            cute.copy(
                                tiled_copy_AIdx,
                                tAgAIdx[None, None, k_tile],
                                tAsAIdx[None, None, a_prefetch_producer_state.index],
                                pred=tApAIdx_k,
                            )
                            a_prefetch_pipeline.producer_commit(a_prefetch_producer_state)
                            a_prefetch_producer_state.advance()
                    # Advance to next tile
                    tile_scheduler.advance_to_next_work()
                    work_tile = tile_scheduler.get_current_work()

        # Specialized TMA epi load warp
        if warp_idx == self.epi_load_warp_id:
            if const_expr(self.gather_A):
                cute.arch.setmaxregister_decrease(self.num_regs_other)
            # PDL: wait for prior kernel before any C TMA loads (matches cutlass C++ epi_load)
            if const_expr(self.use_pdl and has_epi_load):
                cute.arch.griddepcontrol_wait()
            if const_expr(has_epi_load):
                epi_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.epi_c_stage
                )
                do_epi_load_barrier_wait = Boolean(True)
                # Persistent tile scheduling loop
                tile_scheduler = TileSchedulerCls()
                work_tile = tile_scheduler.initial_work_tile_info()
                while work_tile.is_valid_tile:
                    # Get tile coord from tile scheduler
                    # (pid_m, pid_n, split_idx | None, batch_idx), decoded by the scheduler
                    tile_coord_mnkl = work_tile.tile_idx
                    batch_idx, split_idx = tile_coord_mnkl[3], tile_coord_mnkl[2]
                    copy_C = None
                    if const_expr(has_C):
                        copy_C_fn, _, _ = self.epilog_gmem_copy_and_partition(
                            tma_atom_c,
                            varlen_manager.offset_batch_epi(mC_mnl, batch_idx),
                            self.cta_tile_shape_mnk[:2],
                            epi_tile,
                            sC,
                            tile_coord_mnkl,
                        )
                        copy_C = copy_utils.tma_producer_copy_fn(copy_C_fn, epi_pipeline)
                    tile_load_copy_fns = self.epi_tile_load_g2s_copy_fns(
                        epilogue_params,
                        epi_smem_tensors,
                        tile_coord_mnkl,
                        varlen_manager,
                        epi_pipeline,
                    )
                    copy_epi_load = copy_utils.chain_tma_producer_copy_fns(
                        (copy_C, *tile_load_copy_fns)
                    )
                    if do_epi_load_barrier_wait:
                        epi_load_barrier.arrive_and_wait()
                        do_epi_load_barrier_wait = Boolean(False)
                    epi_tile_shape = cute.zipped_divide(
                        cute.make_layout(self.cta_tile_shape_mnk[:2]), epi_tile
                    ).shape[1]
                    epi_tile_num = const_expr(cute.size(epi_tile_shape))
                    # Hier subtile coords, ordered exactly as the epilogue store
                    # loop consumes stages (gemm_base.epilogue): every copy fn
                    # receives a subscriptable (epi_m, epi_n) coordinate — flat
                    # indices only match consumption order for m-major epilogues.
                    epi_load_layout = cute.make_ordered_layout(
                        epi_tile_shape, order=(0, 1) if const_expr(self.epi_m_major) else (1, 0)
                    )
                    # Split-K (serial/parallel): only the finalizing split runs the
                    # epilogue, so only its tiles consume C — skip the loads (and the
                    # pipeline slots) for non-finalizing splits, symmetric with the
                    # epilogue warps' skip in epilogue_split_k. The const_expr prefix
                    # folds at trace time (quack.dsl.mixed_constexpr_if), so
                    # split_k == 1 codegen has no dynamic if at all.
                    if (
                        const_expr(self.split_k == 1 or self.split_k_mode == SplitKMode.SEPARATE)
                        or split_idx == self.split_k - 1
                    ):
                        for epi_idx in cutlass.range(epi_tile_num, unroll=1):
                            epi_pipeline.producer_acquire(epi_producer_state)
                            copy_epi_load(
                                src_idx=epi_load_layout.get_hier_coord(epi_idx),
                                producer_state=epi_producer_state,
                            )
                            # Epi pipeline's producer commit is a NOP
                            epi_pipeline.producer_commit(epi_producer_state)
                            epi_producer_state.advance()
                    # Advance to next tile
                    tile_scheduler.advance_to_next_work()
                    work_tile = tile_scheduler.get_current_work()
                    # End of persistent scheduler loop
                epi_pipeline.producer_tail(epi_producer_state)

        # Specialized MMA warp
        if warp_idx == self.mma_warp_id:
            if const_expr(self.gather_A):
                cute.arch.setmaxregister_decrease(self.num_regs_other)
            # Retrieving tensor memory ptr and make accumulator tensor
            tmem.wait_for_alloc()
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            # Partition shared/tensor memory tensor for TiledMMA_A/B/D
            # (MMA, MMA_M, MMA_K, STAGE)
            tCrA = tiled_mma.make_fragment_A(sA_mma)
            # (MMA, MMA_N, MMA_K, STAGE)
            tCrB = tiled_mma.make_fragment_B(sB)
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            if const_expr(self.blockscaled):
                # Make SFA tmem tensor
                acc_tmem_col_offset = const_expr(
                    tcgen05.find_tmem_tensor_col_offset(
                        tCtAcc_base
                        if const_expr(not self.overlap_accum_sf)
                        else tCtAcc_base[None, None, None, 0]
                    )
                )
                sfa_tmem_ptr = cute.recast_ptr(
                    acc_tmem_ptr + acc_tmem_col_offset, dtype=self.sf_dtype
                )
                # (MMA, MMA_M, MMA_K)
                tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                    tiled_mma,
                    self.mma_tiler,
                    self.sf_vec_size,
                    cute.slice_(sfa_smem_layout, (None, None, None, 0)),
                )
                tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)
                # Make SFB tmem tensor
                sfa_tmem_col_offset = tcgen05.find_tmem_tensor_col_offset(tCtSFA)
                sfb_tmem_col_offset = acc_tmem_col_offset + sfa_tmem_col_offset
                sfb_tmem_base_ptr = acc_tmem_ptr + sfb_tmem_col_offset
                sfb_tmem_ptr = cute.recast_ptr(sfb_tmem_base_ptr, dtype=self.sf_dtype)
                # (MMA, MMA_N, MMA_K)
                tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                    tiled_mma,
                    self.mma_tiler,
                    self.sf_vec_size,
                    cute.slice_(sfb_smem_layout, (None, None, None, 0)),
                )
                tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)
            else:
                tCtSFA, tCtSFB = None, None

            # Persistent tile scheduling loop
            tile_scheduler = TileSchedulerCls()
            work_tile = tile_scheduler.initial_work_tile_info()
            ab_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.ab_stage
            )
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            while work_tile.is_valid_tile:
                # Get tile coord from tile scheduler
                # (pid_m, pid_n, split_idx | None, batch_idx), decoded by the scheduler
                tile_coord_mnkl = work_tile.tile_idx
                batch_idx, split_idx = tile_coord_mnkl[3], tile_coord_mnkl[2]
                k_len = varlen_manager.len_k(batch_idx)
                k_tile_total = cute.ceil_div(k_len, self.mma_tiler[2])
                _, k_tile_cnt = tile_scheduler.get_split_k_tile_range(k_tile_total, split_idx)
                # Set tensor memory buffer for current tile
                # (MMA, MMA_M, MMA_N)
                acc_stage_idx = (
                    acc_producer_state.phase ^ 1
                    if const_expr(self.overlap_accum_sf)
                    else acc_producer_state.index
                )
                tCtAcc = tCtAcc_base[None, None, None, acc_stage_idx]
                tCtSFB_mma = tCtSFB
                if const_expr(self.blockscaled and self.sfb_n_atom_misaligned):
                    # Odd N-tiles start 64 into a 128-wide SF atom: shift the SFB
                    # tmem base by 2 columns (in the atom layout (32,4):(16,4),
                    # N+64 is element offset 8 = 2 tmem columns).
                    tCtSFB_mma = cute.make_tensor(
                        cute.recast_ptr(
                            sfb_tmem_base_ptr + Int32((tile_coord_mnkl[1] % 2) * 2),
                            dtype=self.sf_dtype,
                        ),
                        tCtSFB.layout,
                    )
                copy_s2t_sfa, copy_s2t_sfb = None, None
                sf_valid_insts = None
                if const_expr(self.blockscaled):
                    copy_s2t_sfa = copy_utils.s2t_get_copy_fn(sSFA, tCtSFA, self.cta_group)
                    copy_s2t_sfb = copy_utils.s2t_get_copy_fn(sSFB, tCtSFB, self.cta_group)
                    # Exploits the fact that for mxfp8 the MMA instruction K size
                    # equals the SF vec size (== 32), so one instruction consumes
                    # exactly one SF block and the mma loop can skip the
                    # instructions for SF pad blocks on a ragged-K last tile (see
                    # the comment in self.mma). fp4 has inst_k 64 spanning
                    # multiple SF blocks, but we don't do varlen_k for
                    # mxfp4/nvfp4. Valid instructions in that tile; % maps
                    # "aligned or full tile" to 0 = nothing to skip.
                    if const_expr(self.mma_inst_shape_mnk[2] == self.sf_vec_size):
                        num_insts = self.mma_tiler[2] // self.mma_inst_shape_mnk[2]
                        sf_valid_insts = (
                            cute.ceil_div(k_len % self.mma_tiler[2], self.sf_vec_size) % num_insts
                        )
                iket.range_push("mma")
                for virtual_region in cutlass.range(self.virtual_splits, unroll=self.region_unroll):
                    tCtAcc = tCtAcc_base[None, None, None, acc_producer_state.index]
                    ab_consumer_state, acc_producer_state, tiled_mma = self.mma(
                        ab_pipeline,
                        acc_pipeline,
                        ab_consumer_state,
                        acc_producer_state,
                        tiled_mma,
                        tCrA,
                        tCrB,
                        tCtAcc,
                        k_tile_cnt // self.virtual_splits,
                        is_leader_cta,
                        cta_rank_in_cluster,
                        tCtSFA,
                        tCtSFB_mma,
                        copy_s2t_sfa,
                        copy_s2t_sfb,
                        sf_valid_insts,
                    )
                if const_expr(self.overlap_accum_sf):
                    # After iter 0, 2, ..., shift tmem ptr by -256.
                    # After iter 1, 3, ..., shift tmem ptr by 256.
                    tCtSFA, tCtSFB = [
                        cute.make_tensor(
                            cute.recast_ptr(
                                # Doing tmem ptr arithmetic requires 32-bit type, wrong otherwise
                                cute.recast_ptr(mT.iterator, dtype=Float32)
                                + cute.assume(
                                    acc_tmem_col_offset * (acc_producer_state.phase * 2 - 1),
                                    divby=acc_tmem_col_offset,
                                ),
                                dtype=self.sf_dtype,
                            ),
                            mT.layout,
                        )
                        for mT in [tCtSFA, tCtSFB]
                    ]
                iket.range_pop()
                # Advance to next tile
                tile_scheduler.advance_to_next_work()
                work_tile = tile_scheduler.get_current_work()

            # PDL: hint the next kernel to launch early now that all MMAs are issued
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

            tmem_alloc_barrier.arrive()
            # Wait for accumulator buffer empty
            acc_pipeline.producer_tail(acc_producer_state)

        #
        # Specialized epilogue warps
        #
        if warp_idx < self.mma_warp_id:
            if const_expr(self.gather_A):
                cute.arch.setmaxregister_increase(self.num_regs_epi)
            # Alloc tensor memory buffer
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()

            is_tma_warp = Boolean(warp_idx == self.epilog_warp_id[0])

            # Retrieving tensor memory ptr and make accumulator tensor
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            # Partition for epilogue
            epi_tidx = tidx
            tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = self.epilog_tmem_copy_and_partition(
                epi_tidx, tCtAcc_base, epi_tile, use_2cta_instrs
            )

            tTR_rD = cute.make_rmem_tensor(tTR_rAcc.shape, self.acc_dtype)
            tiled_copy_r2s, tRS_rD, tRS_sD = self.epilog_smem_store_and_partition(
                tiled_copy_t2r, self.d_layout, self.d_dtype, tTR_rD, sD, epi_tidx
            )
            tRS_rC, tSR_rC, tSR_sC = None, None, None
            tiled_copy_s2r = None
            if const_expr(mC_mnl is not None):
                tiled_copy_s2r, tRS_rC, tSR_rC, tSR_sC = self.epilog_smem_load_and_partition(
                    tiled_copy_t2r, self.c_layout, self.c_dtype, sC, tRS_rD.layout, epi_tidx
                )

            # Persistent tile scheduling loop
            tile_scheduler = TileSchedulerCls()
            work_tile = tile_scheduler.initial_work_tile_info()
            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            epi_store_pipeline = self.make_epi_store_pipeline()
            epi_read_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.epi_c_stage
            )
            while work_tile.is_valid_tile:
                # Prefetch the next work tile before the epilogue: the response is
                # already in smem (3-stage sched pipeline), and consuming it here
                # hides the ~300ns decode (swizzle + async fence) behind this tile's
                # epilogue — the pacing chain for small-K / double-store epilogues.
                # advance_to_next_work stays after the body: num_tiles_executed must
                # count completed tiles during the body (sD stage cycling).
                next_work_tile = tile_scheduler.get_current_work()
                # Get tile coord from tile scheduler
                # (pid_m, pid_n, split_idx | None, batch_idx), decoded by the scheduler
                tile_coord_mnkl = work_tile.tile_idx
                batch_idx, split_idx = tile_coord_mnkl[3], tile_coord_mnkl[2]
                copy_D = None
                if const_expr(has_D):
                    # Staged split-K: D is the f32 partials workspace, whose batch mode is the
                    # combined (l * split_k + split) index from the scheduler.
                    d_batch_idx = batch_idx
                    if const_expr(self.split_k > 1 and self.split_k_mode == SplitKMode.SEPARATE):
                        d_batch_idx = tile_scheduler.get_combined_batch_idx(batch_idx, split_idx)
                    copy_D, _, _ = self.epilog_gmem_copy_and_partition(
                        tma_atom_d,
                        varlen_manager.offset_batch_epi(mD_mnl, d_batch_idx),
                        self.cta_tile_shape_mnk[:2],
                        epi_tile,
                        sD,
                        tile_coord_mnkl,
                    )

                copy_C = None  # We're using a separate warp to load C

                # Each generation protects one canonical FP32 partial. The
                # AB producer runs continuously through all 160 BK64 tiles.
                epi_tile_num = cute.size(
                    cute.zipped_divide(cute.make_layout(self.cta_tile_shape_mnk[:2]), epi_tile),
                    mode=[1],
                )
                prefix = cute.make_rmem_tensor(
                    cute.append(tTR_rAcc.shape, epi_tile_num), self.prefix_dtype
                )
                aux_buf = self.make_aux_fold_buffer(tTR_rAcc, epi_tile_num)
                if const_expr(epilogue_params.debug is not None):
                    identity = cute.make_identity_tensor(self.cta_tile_shape_mnk[:2])
                    c_epi = cute.flat_divide(identity, epi_tile)
                    c_thread = tiled_copy_t2r.get_slice(epi_tidx).partition_D(c_epi)
                for virtual_region in cutlass.range(self.virtual_splits, unroll=self.region_unroll):
                    acc_pipeline.consumer_wait(acc_consumer_state)
                    tTR_tAcc = tTR_tAcc_base[None, None, None, None, None, acc_consumer_state.index]
                    tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
                    for epi_idx in cutlass.range(epi_tile_num, unroll_full=True):
                        cute.copy(tiled_copy_t2r, tTR_tAcc[None, None, None, (0, epi_idx)], tTR_rAcc)
                        self.fold_virtual_region(prefix, aux_buf, tTR_rAcc, virtual_region, epi_idx)
                        p = prefix[None, None, None, epi_idx]
                        if const_expr(epilogue_params.debug is not None):
                            coords = c_thread[None, None, None, 0, epi_idx]
                            for v in cutlass.range(cute.size(tTR_rAcc), unroll_full=True):
                                mi = tile_coord_mnkl[0] * self.cta_tile_shape_mnk[0] + coords[v][0]
                                ni = tile_coord_mnkl[1] * self.cta_tile_shape_mnk[1] + coords[v][1]
                                if mi < varlen_manager.len_m(batch_idx) and ni < varlen_manager.len_n():
                                    epilogue_params.debug[0, virtual_region, mi, ni] = tTR_rAcc[v]
                                    epilogue_params.debug[1, virtual_region, mi, ni] = Float32(p[v])
                    cute.arch.fence_view_async_tmem_load()
                    acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()
                load_acc_subtile = partial(self.load_prefix_subtile, tiled_copy_r2s, prefix)

                # Split-K (serial/parallel): non-finalizing splits commit raw f32 partials
                # to the tile's workspace and skip the epilogue; the last split waits for
                # the tile's completion flag and runs the full epilogue on the summed
                # accumulator (CUTLASS-3.x stream-K fixup semantics).
                iket.range_push("epilogue")
                epi_fn = partial(
                    self.epilogue,
                    epilogue_params,
                    epi_smem_tensors,
                    epi_pipeline,
                    epi_store_pipeline,
                    epi_read_state,
                    None,  # epi_producer_state
                    epi_tile,
                    # load_acc_subtile is the one argument left unbound
                    tRS_rD=tRS_rD,
                    tRS_rC=tRS_rC,
                    tiled_copy_t2r=tiled_copy_t2r,
                    tiled_copy_r2s=tiled_copy_r2s,
                    tRS_sD=tRS_sD,
                    tiled_copy_s2r=tiled_copy_s2r,
                    tSR_rC=tSR_rC,
                    tSR_sC=tSR_sC,
                    copy_D=copy_D,
                    copy_C=copy_C,
                    tile_coord_mnkl=tile_coord_mnkl,
                    varlen_manager=varlen_manager,
                    epilogue_barrier=self.epilogue_barrier,
                    tile_scheduler=tile_scheduler,
                    tidx=epi_tidx,
                    is_tma_warp=is_tma_warp,
                )
                epi_read_state, _ = self.epilogue_split_k(
                    epilogue_params,
                    epi_fn,
                    load_acc_subtile,
                    tRS_rD,
                    epi_tile,
                    epi_read_state,
                    None,  # epi_producer_state
                    epi_store_pipeline,
                    tile_coord_mnkl,
                    self.epilogue_barrier,
                    epi_tidx,
                    is_tma_warp,
                )
                # The complete partial ring was consumed above.
                iket.range_pop()

                # Advance to next tile
                tile_scheduler.advance_to_next_work()
                work_tile = next_work_tile

            # Wait for D store complete
            if is_tma_warp:
                epi_store_pipeline.producer_tail()

            # Dealloc the tensor memory buffer
            tmem.relinquish_alloc_permit()
            tmem_alloc_barrier.arrive_and_wait()
            tmem.free(acc_tmem_ptr)
