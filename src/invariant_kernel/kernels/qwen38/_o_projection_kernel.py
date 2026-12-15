# Copyright (c) 2026, QuACK team.
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-11-20.
#
# Original file was released under the Apache License 2.0, with the full
# license text available at src/invariant_kernel/kernels/qwen38/gr/virtual/LICENSE.quack.
#
# This modified file is released under the same license.

from __future__ import annotations
import math
from typing import Optional

import cutlass
import cutlass.cute as cute
from cutlass import Boolean, const_expr
from cutlass.cute.nvgpu import cpasync, tcgen05  # noqa: F401
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.utils import LayoutEnum
import cutlass.utils.blackwell_helpers as sm100_utils
from quack import layout_utils
from quack.pipeline import PipelineTmaUmma, PipelineUmmaAsync

from ..common.linear.sm100_core import EVICT_POLICY_HINTS
from .gr.virtual.sm100 import VirtualGemmSm100


QWEN38_O_PROJECTION_K = 6144
QWEN38_O_PROJECTION_LEAF_K = 1536
QWEN38_O_PROJECTION_LEAVES = 4


class Qwen38OProjectionKernel(VirtualGemmSm100):
    """2-CTA CLC SM100 CuTe 4-leaf O-projection kernel.

    With 4 TMEM accumulator stages on 256x128 tiles, leaf 3 resides at
    ``tmem_ptr + 3 * self.num_tmem_leaf_cols``. In the epilogue, each leaf casts
    to BF16 and folds ``pair01.to(self.acc_dtype) + pair23.to(self.acc_dtype)``.
    """

    def __init__(
        self,
        tile_m: int = 256,
        tile_n: int = 256,
        *,
        cluster_m: int = 2,
        cluster_n: int = 1,
        tile_k: int = 64,
        persistent: bool = True,
        use_clc_persistence: bool = True,
        ab_stages: Optional[int] = None,
        acc_stages: Optional[int] = None,
        epi_stages: Optional[int] = 2,
        output_leaf: int = -1,
        virtual_splits: int = QWEN38_O_PROJECTION_LEAVES,
    ):
        if virtual_splits not in (2, 4):
            raise ValueError(f"virtual_splits must be 2 or 4, got {virtual_splits}")
        if output_leaf != -1 and not (0 <= output_leaf < virtual_splits):
            raise ValueError(f"output_leaf must be -1 or in [0, {virtual_splits})")
        super().__init__(
            tile_m,
            tile_n,
            ab_stages=ab_stages,
            acc_stages=acc_stages,
            epi_stages=epi_stages,
            cluster_m=cluster_m,
            cluster_n=cluster_n,
            tile_k=tile_k,
            persistent=persistent,
            use_clc_persistence=use_clc_persistence,
            region_unroll=(1 if output_leaf >= 0 else virtual_splits),
            virtual_splits=virtual_splits,
        )
        self.virtual_splits = virtual_splits
        self.num_tmem_leaf_cols = tile_n
        self.output_leaf = output_leaf
        self.prefix_dtype = cutlass.BFloat16

    @cute.jit
    def make_aux_fold_buffer(self, tTR_rAcc, epi_tile_num):
        if const_expr(self.output_leaf >= 0 or self.virtual_splits == 2):
            return None
        return cute.make_rmem_tensor(
            cute.append(tTR_rAcc.shape, epi_tile_num), cutlass.BFloat16
        )

    @cute.jit
    def fold_virtual_region(self, prefix, aux_buf, tTR_rAcc, virtual_region, epi_idx):
        leaf_bf16 = tTR_rAcc.load().to(cutlass.BFloat16)
        cur = prefix[None, None, None, epi_idx]
        if const_expr(self.output_leaf >= 0):
            if virtual_region == self.output_leaf:
                cur.store(leaf_bf16)
        elif const_expr(self.virtual_splits == 2):
            if virtual_region == 0:
                cur.store(leaf_bf16)
            else:
                pair01 = (cur.load().to(self.acc_dtype) + leaf_bf16.to(self.acc_dtype)).to(
                    cutlass.BFloat16
                )
                cur.store(pair01)
        else:
            p23 = aux_buf[None, None, None, epi_idx]
            if virtual_region == 0:
                cur.store(leaf_bf16)
            elif virtual_region == 1:
                pair01 = (cur.load().to(self.acc_dtype) + leaf_bf16.to(self.acc_dtype)).to(cutlass.BFloat16)
                cur.store(pair01)
            elif virtual_region == 2:
                p23.store(leaf_bf16)
            else:
                pair01 = cur.load()
                pair23 = (p23.load().to(self.acc_dtype) + leaf_bf16.to(self.acc_dtype)).to(cutlass.BFloat16)
                cur.store((pair01.to(self.acc_dtype) + pair23.to(self.acc_dtype)).to(cutlass.BFloat16))


class LeanQwen38OProjectionKernel:
    """Lean 4-warp/6-warp non-persistent SM100 4-leaf BF16-tree O-projection with TMA S2G.

    - Zero scheduler warp, zero epi-load warp, zero aux_buf, zero workspace.
    - Uses ``cute.select(..., mode=[0, 1, 2])`` so 2-CTA odd-N tiles (80, 144) compile
      cleanly on CUTLASS 4.6.2 and 4.7.1 without Swizzle<3,4,3> slice-verifier aborts.
    - ``acc_stage == 4`` (``tile_n <= 128``, 4 warps): holds all 4 FP32 leaves in TMEM
      simultaneously (zero ``prefix`` RMEM buffer) and folds
      ``pair01.to(self.acc_dtype) + pair23.to(self.acc_dtype)`` directly to ``sD``.
    - ``acc_stage == 3`` (``tile_n == 144``, 6 warps): folds leaf0+leaf1 into ``prefix``,
      keeps leaf2 in TMEM until leaf3 finishes, and folds leaf2+leaf3 directly to ``sD``.
    """

    def __init__(
        self,
        mma_tiler_mnk: tuple[int, int, int],
        cluster_shape_mn: tuple[int, int] = (2, 1),
        *,
        ab_stage: Optional[int] = None,
        acc_stage: Optional[int] = None,
        epi_stage: int = 3,
        epi_tile_n: Optional[int] = None,
        early_pdl_tail: int = 8,
        use_pdl: bool = True,
        evict_a: Optional[str] = None,
        evict_b: Optional[str] = None,
        num_warps: int = 6,
    ):
        self.mma_tiler = mma_tiler_mnk
        self.cluster_shape_mnk = (cluster_shape_mn[0], cluster_shape_mn[1], 1)
        self._ab_stage_override = ab_stage
        self._acc_stage_override = acc_stage
        self.epi_stage = epi_stage
        self._epi_tile_n = epi_tile_n
        self.early_pdl_tail = early_pdl_tail
        self.use_pdl = use_pdl
        self.policy_a = EVICT_POLICY_HINTS[evict_a] if evict_a is not None else None
        self.policy_b = EVICT_POLICY_HINTS[evict_b] if evict_b is not None else None
        self.num_warps = num_warps
        self.threads_per_cta = num_warps * 32
        self.mma_warp_id = 4 if num_warps >= 6 else 0
        self.ab_load_warp_id = 5 if num_warps >= 6 else 1
        self.allocator_warp_id = 0 if num_warps >= 6 else 2
        self.acc_dtype = cutlass.Float32
        self.use_2cta_instrs = (cluster_shape_mn[0] % 2 == 0) and (
            mma_tiler_mnk[0] in (128, 256)
        )
        self.cta_group = (
            tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE
        )
        self.pass_cluster = cluster_shape_mn != (1, 1)

    def _setup(self, mA, mB, mD) -> None:
        self.a_dtype = mA.element_type
        self.b_dtype = mB.element_type
        self.d_dtype = mD.element_type
        self.a_layout = LayoutEnum.from_tensor(mA)
        self.b_layout = LayoutEnum.from_tensor(mB)
        self.d_layout = LayoutEnum.from_tensor(mD)
        self.a_major_mode = self.a_layout.mma_major_mode()
        self.b_major_mode = self.b_layout.mma_major_mode()
        self.tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.cta_group,
            (self.mma_tiler[0], self.mma_tiler[1]),
        )
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(self.tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (self.tiled_mma.thr_id.shape,),
        )
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        default_et = sm100_utils.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk,
            self.use_2cta_instrs,
            self.d_layout,
            self.d_dtype,
        )
        self._epi_m = int(cute.size(default_et[0]))
        if self._epi_tile_n is not None:
            self._epi_n = int(self._epi_tile_n)
        elif self.cta_tile_shape_mnk[1] % int(cute.size(default_et[1])) != 0:
            self._epi_n = math.gcd(self.cta_tile_shape_mnk[1], int(cute.size(default_et[1])))
        else:
            self._epi_n = int(cute.size(default_et[1]))
        self._epi_warp_n = (
            2 if (self.cta_tile_shape_mnk[0] == 64 and self.use_2cta_instrs) else 1
        )
        self.epi_tile = (
            (self._epi_m, self._epi_n)
            if self._epi_warp_n == 1
            else (
                cute.make_layout(self._epi_m),
                cute.coalesce(
                    cute.make_layout(
                        (self._epi_n // self._epi_warp_n, self._epi_warp_n),
                        stride=(1, self.cta_tile_shape_mnk[1] // self._epi_warp_n),
                    )
                ),
            )
        )
        self.epi_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.d_dtype, self.d_layout, self.epi_tile, self.epi_stage
        )
        epi_bytes = cute.size_in_bytes(self.d_dtype, self.epi_smem_layout_staged)
        a_one = sm100_utils.make_smem_layout_a(self.tiled_mma, self.mma_tiler, self.a_dtype, 1)
        b_one = sm100_utils.make_smem_layout_b(self.tiled_mma, self.mma_tiler, self.b_dtype, 1)
        ab_bytes = cute.size_in_bytes(self.a_dtype, a_one) + cute.size_in_bytes(
            self.b_dtype, b_one
        )
        smem_cap = cutlass.utils.get_smem_capacity_in_bytes("sm_100")
        max_stages = max(1, (smem_cap - epi_bytes - 2048) // ab_bytes)
        self.ab_stage = (
            min(max_stages, self._ab_stage_override)
            if self._ab_stage_override is not None
            else max_stages
        )
        self.acc_stage = (
            self._acc_stage_override
            if self._acc_stage_override is not None
            else min(QWEN38_O_PROJECTION_LEAVES, 512 // self.mma_tiler[1])
        )
        if self.acc_stage < QWEN38_O_PROJECTION_LEAVES and self.num_warps < 6:
            raise ValueError(
                "LeanQwen38OProjectionKernel requires num_warps >= 6 when acc_stage < 4 "
                f"(got acc_stage={self.acc_stage}, num_warps={self.num_warps})"
            )
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            self.tiled_mma, self.mma_tiler, self.a_dtype, self.ab_stage
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler, self.b_dtype, self.ab_stage
        )
        acc_shape = self.tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = self.tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stage))
        self.num_tmem_alloc_cols = cutlass.utils.get_num_tmem_alloc_cols(tCtAcc_fake)

    @cute.jit
    def __call__(self, mA_in, mB_in, mD_in, stream):
        mA = layout_utils.expand(mA_in, 2, 1)
        mB = layout_utils.expand(mB_in, 2, 1)
        mD = layout_utils.expand(mD_in, 2, 1)
        self._setup(mA, mB, mD)

        a_smem_layout = cute.select(self.a_smem_layout_staged, mode=[0, 1, 2])
        b_smem_layout = cute.select(self.b_smem_layout_staged, mode=[0, 1, 2])
        epi_smem_layout = cute.slice_(self.epi_smem_layout_staged, (None, None, 0))

        a_op = (
            cpasync.CopyBulkTensorTileG2SMulticastOp(self.cta_group)
            if const_expr(self.num_mcast_ctas_a > 1)
            else cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
        )
        b_op = (
            cpasync.CopyBulkTensorTileG2SMulticastOp(self.cta_group)
            if const_expr(self.num_mcast_ctas_b > 1)
            else cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
        )
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mA, a_smem_layout, self.mma_tiler, self.tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mB, b_smem_layout, self.mma_tiler, self.tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        d_cta_v_layout = cute.composition(cute.make_identity_layout(mD_in.shape), self.epi_tile)
        tma_atom_d, tma_tensor_d = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), mD_in, epi_smem_layout, d_cta_v_layout
        )

        atom_thr_size = cute.size(self.tiled_mma.thr_id.shape)
        self.num_tma_load_bytes = (
            cute.size_in_bytes(self.a_dtype, a_smem_layout)
            + cute.size_in_bytes(self.b_dtype, b_smem_layout)
        ) * atom_thr_size

        @cute.struct
        class SharedStorage:
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)
                ],
                1024,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    self.b_dtype, cute.cosize(self.b_smem_layout_staged.outer)
                ],
                1024,
            ]
            sD: cute.struct.Align[
                cute.struct.MemRange[
                    self.d_dtype, cute.cosize(self.epi_smem_layout_staged.outer)
                ],
                1024,
            ]

        self.shared_storage = SharedStorage

        m_eff, n_eff = cute.size(mD, mode=[0]), cute.size(mD, mode=[1])
        cm, cn, _ = self.cluster_shape_mnk
        grid_m = cute.ceil_div(m_eff, cm * self.cta_tile_shape_mnk[0]) * cm
        grid_n = cute.ceil_div(n_eff, cn * self.cta_tile_shape_mnk[1]) * cn

        launch_kw = {
            "grid": (grid_m, grid_n, 1),
            "block": (self.threads_per_cta, 1, 1),
            "stream": stream,
            "use_pdl": self.use_pdl,
        }
        if const_expr(self.pass_cluster or cm > 1 or cn > 1):
            launch_kw["cluster"] = self.cluster_shape_mnk

        self.kernel(
            self.tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_d,
            tma_tensor_d,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.epi_smem_layout_staged,
        ).launch(**launch_kw)

    @cute.kernel
    def kernel(
        self,
        tiled_mma,
        tma_atom_a,
        mA_mkl,
        tma_atom_b,
        mB_nkl,
        tma_atom_d,
        mD_mnl,
        cluster_layout_vmnk,
        a_smem_layout,
        b_smem_layout,
        epi_smem_layout,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == self.ab_load_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_d)

        use_2cta_instrs = self.use_2cta_instrs
        bidx, bidy, _ = cute.arch.block_idx()
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)
        mma_tile_coord_v = bidx % atom_thr_size
        is_leader_cta = mma_tile_coord_v == 0
        tidx, _, _ = cute.arch.thread_idx()
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        ab_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        mcast_size = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, mcast_size)
        ab_pipeline = PipelineTmaUmma.create(
            num_stages=self.ab_stage,
            producer_group=ab_producer_group,
            consumer_group=ab_consumer_group,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        acc_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumers = 4 * (2 if use_2cta_instrs else 1)
        acc_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, num_acc_consumers)
        acc_pipeline = PipelineUmmaAsync.create(
            num_stages=self.acc_stage,
            producer_group=acc_producer_group,
            consumer_group=acc_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
            elect_one_release=True,
            syncwarp_before_release=False,
        )

        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=1, num_threads=(self.num_warps - 1) * 32
        )
        tmem_free_barrier = pipeline.NamedBarrier(
            barrier_id=2, num_threads=self.threads_per_cta
        )
        epi_barrier = pipeline.NamedBarrier(barrier_id=3, num_threads=128)
        tmem = cutlass.utils.TmemAllocator(
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.allocator_warp_id,
            is_two_cta=use_2cta_instrs,
        )
        if const_expr(cute.size(cluster_layout_vmnk) > 1):
            pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)
            tmem.allocate(self.num_tmem_alloc_cols)
            pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)
        else:
            cute.arch.mbarrier_init_fence()
            tmem.allocate(self.num_tmem_alloc_cols)
            cute.arch.barrier()

        sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
        sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
        sD = storage.sD.get_tensor(epi_smem_layout.outer, swizzle=epi_smem_layout.inner)

        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        mA_mk = mA_mkl[None, None, 0]
        mB_nk = mB_nkl[None, None, 0]
        mD_mn = mD_mnl
        leaf_k_tiles = QWEN38_O_PROJECTION_LEAF_K // self.cta_tile_shape_mnk[2]
        k_tile_cnt = QWEN38_O_PROJECTION_LEAVES * leaf_k_tiles

        if warp_idx == self.ab_load_warp_id:
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            gA_mk = cute.local_tile(
                mA_mk, cute.select(self.mma_tiler, [0, 2]), (bidx // atom_thr_size, None)
            )
            gB_nk = cute.local_tile(mB_nk, cute.select(self.mma_tiler, [1, 2]), (bidy, None))
            tCgA = thr_mma.partition_A(gA_mk)
            tCgB = thr_mma.partition_B(gB_nk)
            a_mcast_mask = (
                cpasync.create_tma_multicast_mask(
                    cluster_layout_vmnk, cluster_coord_vmnk, mcast_mode=2
                )
                if const_expr(self.num_mcast_ctas_a > 1)
                else None
            )
            b_mcast_mask = (
                cpasync.create_tma_multicast_mask(
                    cluster_layout_vmnk, cluster_coord_vmnk, mcast_mode=1
                )
                if const_expr(self.num_mcast_ctas_b > 1)
                else None
            )
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                cluster_coord_vmnk[2],
                cute.make_layout(cute.size(cluster_layout_vmnk, mode=[2])),
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA, 0, 3),
            )
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_b,
                cluster_coord_vmnk[1],
                cute.make_layout(cute.size(cluster_layout_vmnk, mode=[1])),
                cute.group_modes(sB, 0, 3),
                cute.group_modes(tCgB, 0, 3),
            )
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.ab_stage
            )
            peek_empty = ab_pipeline.producer_try_acquire(ab_producer_state)
            pdl_trigger = k_tile_cnt - self.early_pdl_tail
            for k_tile in cutlass.range(k_tile_cnt, unroll=1):
                ab_pipeline.producer_acquire(ab_producer_state, peek_empty)
                tma_bar_ptr = ab_pipeline.producer_get_barrier(ab_producer_state)
                smem_idx = ab_producer_state.index
                if const_expr(self.num_mcast_ctas_a > 1):
                    if const_expr(self.policy_a is not None):
                        cute.copy(
                            tma_atom_a, tAgA[(None, k_tile)], tAsA[(None, smem_idx)],
                            tma_bar_ptr=tma_bar_ptr, mcast_mask=a_mcast_mask,
                            cache_policy=cutlass.Int64(self.policy_a),
                        )
                    else:
                        cute.copy(
                            tma_atom_a, tAgA[(None, k_tile)], tAsA[(None, smem_idx)],
                            tma_bar_ptr=tma_bar_ptr, mcast_mask=a_mcast_mask,
                        )
                else:
                    if const_expr(self.policy_a is not None):
                        cute.copy(
                            tma_atom_a, tAgA[(None, k_tile)], tAsA[(None, smem_idx)],
                            tma_bar_ptr=tma_bar_ptr, cache_policy=cutlass.Int64(self.policy_a),
                        )
                    else:
                        cute.copy(
                            tma_atom_a, tAgA[(None, k_tile)], tAsA[(None, smem_idx)],
                            tma_bar_ptr=tma_bar_ptr,
                        )
                if const_expr(self.num_mcast_ctas_b > 1):
                    if const_expr(self.policy_b is not None):
                        cute.copy(
                            tma_atom_b, tBgB[(None, k_tile)], tBsB[(None, smem_idx)],
                            tma_bar_ptr=tma_bar_ptr, mcast_mask=b_mcast_mask,
                            cache_policy=cutlass.Int64(self.policy_b),
                        )
                    else:
                        cute.copy(
                            tma_atom_b, tBgB[(None, k_tile)], tBsB[(None, smem_idx)],
                            tma_bar_ptr=tma_bar_ptr, mcast_mask=b_mcast_mask,
                        )
                else:
                    if const_expr(self.policy_b is not None):
                        cute.copy(
                            tma_atom_b, tBgB[(None, k_tile)], tBsB[(None, smem_idx)],
                            tma_bar_ptr=tma_bar_ptr, cache_policy=cutlass.Int64(self.policy_b),
                        )
                    else:
                        cute.copy(
                            tma_atom_b, tBgB[(None, k_tile)], tBsB[(None, smem_idx)],
                            tma_bar_ptr=tma_bar_ptr,
                        )
                ab_pipeline.producer_commit(ab_producer_state)
                if const_expr(self.use_pdl and self.early_pdl_tail > 0):
                    if k_tile == pdl_trigger:
                        cute.arch.griddepcontrol_launch_dependents()
                ab_producer_state.advance()
                peek_empty = Boolean(True)
                if k_tile + 1 < k_tile_cnt:
                    peek_empty = ab_pipeline.producer_try_acquire(ab_producer_state)

        if warp_idx != self.ab_load_warp_id:
            tmem.wait_for_alloc()

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stage))

        if warp_idx == self.mma_warp_id:
            acc_tmem_ptr_mma = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base_mma = cute.make_tensor(acc_tmem_ptr_mma, tCtAcc_fake.layout)
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            ab_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.ab_stage
            )
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.acc_stage
            )
            num_k_blocks = cute.size(tCrA, mode=[2])
            if is_leader_cta:
                peek_full = ab_pipeline.consumer_try_wait(ab_consumer_state)
                for leaf in cutlass.range_constexpr(QWEN38_O_PROJECTION_LEAVES):
                    acc = tCtAcc_base_mma[None, None, None, acc_producer_state.index]
                    acc_pipeline.producer_acquire(acc_producer_state)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for k_local in cutlass.range(leaf_k_tiles, unroll=1):
                        ab_pipeline.consumer_wait(ab_consumer_state, peek_full)
                        for k_blk_idx in cutlass.range(num_k_blocks, unroll_full=True):
                            k_coord = (None, None, k_blk_idx, ab_consumer_state.index)
                            cute.gemm(tiled_mma, acc, tCrA[k_coord], tCrB[k_coord], acc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab_pipeline.consumer_release(ab_consumer_state)
                        ab_consumer_state.advance()
                        peek_full = Boolean(True)
                        if const_expr(leaf < QWEN38_O_PROJECTION_LEAVES - 1) or (
                            k_local + 1 < leaf_k_tiles
                        ):
                            peek_full = ab_pipeline.consumer_try_wait(ab_consumer_state)
                    acc_pipeline.producer_commit(acc_producer_state)
                    acc_producer_state.advance()
            if const_expr(self.use_pdl and self.early_pdl_tail == 0):
                cute.arch.griddepcontrol_launch_dependents()

        epi_store_pipeline = pipeline.PipelineTmaStore.create(
            num_stages=self.epi_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        )
        if const_expr(self.num_warps == 4) or (warp_idx < 4):
            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.acc_stage
            )
            # In 4-warp mode, wait on leaf 0 before retrieving the TMEM pointer so
            # the TMA warp (which skips tmem.wait_for_alloc) is formally synchronized
            # after tmem.allocate() via warp 0's MMA commit.
            acc_pipeline.consumer_wait(acc_consumer_state)
            acc_tmem_ptr_epi = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr_epi, tCtAcc_fake.layout)
            epi_tile = (
                (self._epi_m, self._epi_n)
                if const_expr(self._epi_warp_n == 1)
                else (
                    cute.make_layout(self._epi_m),
                    cute.coalesce(
                        cute.make_layout(
                            (self._epi_n // self._epi_warp_n, self._epi_warp_n),
                            stride=(1, self.cta_tile_shape_mnk[1] // self._epi_warp_n),
                        )
                    ),
                )
            )
            copy_atom_t2r = sm100_utils.get_tmem_load_op(
                self.cta_tile_shape_mnk,
                self.d_layout,
                self.d_dtype,
                self.acc_dtype,
                epi_tile,
                use_2cta_instrs,
            )
            tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
            tiled_copy_t2r = tcgen05.make_tmem_copy(
                copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
            )
            thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
            tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)
            cAcc_epi = cute.flat_divide(
                cute.make_identity_tensor(self.cta_tile_shape_mnk[:2]), epi_tile
            )
            tTR_cAcc = thr_copy_t2r.partition_D(cAcc_epi)
            sub_shape = tTR_cAcc[None, None, None, 0, 0].shape
            tTR_rAcc = cute.make_rmem_tensor(sub_shape, self.acc_dtype)
            tTR_rD = cute.make_rmem_tensor(sub_shape, self.d_dtype)
            copy_atom_r2s = sm100_utils.get_smem_store_op(
                self.d_layout, self.d_dtype, self.acc_dtype, tiled_copy_t2r
            )
            tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
            thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
            tRS_sD = thr_copy_r2s.partition_D(sD)
            tRS_rD = tiled_copy_r2s.retile(tTR_rD)
            gD_mn = cute.local_tile(mD_mn, self.cta_tile_shape_mnk[:2], (bidx, bidy))
            gD_epi = cute.zipped_divide(gD_mn, epi_tile)
            bSG_sD, bSG_gD = cpasync.tma_partition(
                tma_atom_d,
                0,
                cute.make_layout(1),
                cute.group_modes(sD, 0, 2),
                gD_epi,
            )

            is_tma_warp = warp_idx == 0
            num_m = cute.size(tTR_tAcc_base, mode=[3])
            num_n = cute.size(tTR_tAcc_base, mode=[4])
            if const_expr(self.acc_stage == QWEN38_O_PROJECTION_LEAVES):
                acc_consumer_state.advance()
                for _leaf in cutlass.range_constexpr(QWEN38_O_PROJECTION_LEAVES - 1):
                    acc_pipeline.consumer_wait(acc_consumer_state)
                    acc_consumer_state.advance()
                tTR_rAcc1 = cute.make_rmem_tensor(sub_shape, self.acc_dtype)
                for epi_m in cutlass.range_constexpr(num_m):
                    for epi_n in cutlass.range_constexpr(num_n):
                        epi_buf = (epi_m * num_n + epi_n) % self.epi_stage
                        cute.copy(
                            tiled_copy_t2r,
                            tTR_tAcc_base[None, None, None, epi_m, epi_n, 0],
                            tTR_rAcc,
                        )
                        l0 = tTR_rAcc.load().to(cutlass.BFloat16)
                        cute.copy(
                            tiled_copy_t2r,
                            tTR_tAcc_base[None, None, None, epi_m, epi_n, 1],
                            tTR_rAcc1,
                        )
                        l1 = tTR_rAcc1.load().to(cutlass.BFloat16)
                        pair01 = (l0.to(self.acc_dtype) + l1.to(self.acc_dtype)).to(cutlass.BFloat16)
                        cute.copy(
                            tiled_copy_t2r,
                            tTR_tAcc_base[None, None, None, epi_m, epi_n, 2],
                            tTR_rAcc,
                        )
                        l2 = tTR_rAcc.load().to(cutlass.BFloat16)
                        cute.copy(
                            tiled_copy_t2r,
                            tTR_tAcc_base[None, None, None, epi_m, epi_n, 3],
                            tTR_rAcc1,
                        )
                        l3 = tTR_rAcc1.load().to(cutlass.BFloat16)
                        pair23 = (l2.to(self.acc_dtype) + l3.to(self.acc_dtype)).to(cutlass.BFloat16)
                        tTR_rD.store(
                            (pair01.to(self.acc_dtype) + pair23.to(self.acc_dtype)).to(cutlass.BFloat16)
                        )
                        if const_expr((epi_m * num_n + epi_n) >= self.epi_stage):
                            if is_tma_warp:
                                epi_store_pipeline.producer_acquire()
                            epi_barrier.arrive_and_wait()
                        cute.copy(tiled_copy_r2s, tRS_rD, tRS_sD[None, None, None, epi_buf])
                        cute.arch.fence_proxy("async.shared", space="cta")
                        epi_barrier.arrive_and_wait()
                        if is_tma_warp:
                            cute.copy(
                                tma_atom_d,
                                bSG_sD[(None, epi_buf)],
                                bSG_gD[(None, (epi_m, epi_n))],
                            )
                            epi_store_pipeline.producer_commit()
                cute.arch.fence_view_async_tmem_load()
            else:
                prefix = cute.make_rmem_tensor(
                    cute.append(sub_shape, num_m * num_n), cutlass.BFloat16
                )
                # Leaf 0 already waited above
                for epi_m in cutlass.range_constexpr(num_m):
                    for epi_n in cutlass.range_constexpr(num_n):
                        cute.copy(
                            tiled_copy_t2r,
                            tTR_tAcc_base[None, None, None, epi_m, epi_n, acc_consumer_state.index],
                            tTR_rAcc,
                        )
                        prefix[None, None, None, epi_m * num_n + epi_n].store(
                            tTR_rAcc.load().to(cutlass.BFloat16)
                        )
                cute.arch.fence_view_async_tmem_load()
                acc_pipeline.consumer_release(acc_consumer_state)
                acc_consumer_state.advance()
                # Leaf 1 -> fold pair01 into prefix
                acc_pipeline.consumer_wait(acc_consumer_state)
                for epi_m in cutlass.range_constexpr(num_m):
                    for epi_n in cutlass.range_constexpr(num_n):
                        cute.copy(
                            tiled_copy_t2r,
                            tTR_tAcc_base[None, None, None, epi_m, epi_n, acc_consumer_state.index],
                            tTR_rAcc,
                        )
                        l1 = tTR_rAcc.load().to(cutlass.BFloat16)
                        p0 = prefix[None, None, None, epi_m * num_n + epi_n].load()
                        prefix[None, None, None, epi_m * num_n + epi_n].store(
                            (p0.to(self.acc_dtype) + l1.to(self.acc_dtype)).to(cutlass.BFloat16)
                        )
                cute.arch.fence_view_async_tmem_load()
                acc_pipeline.consumer_release(acc_consumer_state)
                acc_consumer_state.advance()
                # Hold leaf 2 in TMEM until leaf 3 finishes -> zero aux_buf
                acc_pipeline.consumer_wait(acc_consumer_state)
                s2 = acc_consumer_state.index
                acc_consumer_state.advance()
                acc_pipeline.consumer_wait(acc_consumer_state)
                s3 = acc_consumer_state.index
                for epi_m in cutlass.range_constexpr(num_m):
                    for epi_n in cutlass.range_constexpr(num_n):
                        epi_buf = (epi_m * num_n + epi_n) % self.epi_stage
                        cute.copy(
                            tiled_copy_t2r,
                            tTR_tAcc_base[None, None, None, epi_m, epi_n, s2],
                            tTR_rAcc,
                        )
                        l2 = tTR_rAcc.load().to(cutlass.BFloat16)
                        cute.copy(
                            tiled_copy_t2r,
                            tTR_tAcc_base[None, None, None, epi_m, epi_n, s3],
                            tTR_rAcc,
                        )
                        l3 = tTR_rAcc.load().to(cutlass.BFloat16)
                        pair23 = (l2.to(self.acc_dtype) + l3.to(self.acc_dtype)).to(cutlass.BFloat16)
                        pair01 = prefix[None, None, None, epi_m * num_n + epi_n].load()
                        tTR_rD.store(
                            (pair01.to(self.acc_dtype) + pair23.to(self.acc_dtype)).to(cutlass.BFloat16)
                        )
                        if const_expr((epi_m * num_n + epi_n) >= self.epi_stage):
                            if is_tma_warp:
                                epi_store_pipeline.producer_acquire()
                            epi_barrier.arrive_and_wait()
                        cute.copy(tiled_copy_r2s, tRS_rD, tRS_sD[None, None, None, epi_buf])
                        cute.arch.fence_proxy("async.shared", space="cta")
                        epi_barrier.arrive_and_wait()
                        if is_tma_warp:
                            cute.copy(
                                tma_atom_d,
                                bSG_sD[(None, epi_buf)],
                                bSG_gD[(None, (epi_m, epi_n))],
                            )
                            epi_store_pipeline.producer_commit()
                cute.arch.fence_view_async_tmem_load()

        tmem.relinquish_alloc_permit()
        tmem_free_barrier.arrive_and_wait()
        if const_expr(cute.size(cluster_layout_vmnk) > 2):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
        acc_tmem_ptr_free = tmem.retrieve_ptr(self.acc_dtype)
        tmem.free(acc_tmem_ptr_free)
        if warp_idx == 0:
            epi_store_pipeline.producer_tail()
