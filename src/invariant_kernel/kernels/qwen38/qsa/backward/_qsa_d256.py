# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-11-05.
#
# Original file was released under the Apache License 2.0, with the full
# license text available at src/invariant_kernel/kernels/qwen38/qsa/backward/LICENSE.nvidia.
#
# This modified file is released under the same license.
#
# Native SM100 (B200) D=256 split-K/V sparse attention backward kernel for Qwen3.8 QSA.
# Operates directly on contiguous [S, 24, 256] Q/O/dO/dQ and [S, 2, 256] K/V/dK/dV
# tensors per KV head group (12 query heads / 1 KV head, padded to H16 in TMA/TMEM)
# with zero D=576 carrier allocations and 64-bit pointer addressing.

from __future__ import annotations

import math
from typing import Optional, Tuple, Type

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import arith
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.typing import Float32, Int32, Int64, Uint32
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils

from ....common.cute_ptx_math import (
    _add_rn_f32x2,
    _fma_rn_f32x2,
    _mul_rn_f32x2,
    _pack_bf16x2,
)
from .._cute_common import QWEN38_QSA_SUPPORTED_HEAD_PAIRS


class QsaBackwardSm100D256:
    """Native D=256/Dv=256 M128xN16 SM100 CuTe sparse backward for 12Q/1KV GQA groups."""

    arch = 100
    HEAD_DIM = 256
    HEAD_DIM_V = 256
    ACC_KV_DIM = 512  # [0:256] = dV, [256:512] = dK
    BLOCK_TILE = 128
    H_TILE = 16
    VALID_HEADS = 12

    def __init__(
        self,
        element_dtype: Type[cutlass.Numeric] = cutlass.BFloat16,
        max_topk: int = 2051,
        num_q_heads: int = 24,
        num_kv_heads: int = 2,
    ):
        if element_dtype not in (cutlass.Float16, cutlass.BFloat16):
            raise ValueError(f"Unsupported element dtype: {element_dtype}")
        if (int(num_q_heads), int(num_kv_heads)) not in QWEN38_QSA_SUPPORTED_HEAD_PAIRS:
            raise ValueError(f"Unsupported QSA backward head pair ({num_q_heads}, {num_kv_heads})")
        self.element_dtype = element_dtype
        self.acc_dtype = Float32
        self.head_dim = self.HEAD_DIM
        self.head_dim_v = self.HEAD_DIM_V
        self.acc_kv_dim = self.ACC_KV_DIM
        self.block_tile = self.BLOCK_TILE
        self.h_tile = self.H_TILE
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.valid_heads = self.num_q_heads // self.num_kv_heads
        self.max_topk = int(max_topk)

        self.QK_mma_tiler = (self.block_tile, self.h_tile, self.head_dim)
        self.dOV_mma_tiler = (self.block_tile, self.h_tile, self.head_dim_v)
        self.dOP_mma_tiler = (128, self.block_tile, self.h_tile)
        self.dOP_cta_tiler = (self.head_dim_v, self.block_tile, self.h_tile)
        self.QdS_mma_tiler = (128, self.block_tile, self.h_tile)
        self.QdS_cta_tiler = (self.head_dim, self.block_tile, self.h_tile)
        self.KdS_mma_tiler = (128, self.h_tile, self.block_tile)
        self.KdS_cta_tiler = (self.head_dim, self.h_tile, self.block_tile)

        # Sum OdO + LSE scaling configuration
        self.sum_OdO_max_threads_per_block = 128
        self.sum_OdO_block_q = 32
        self.sum_OdO_num_threads_d = 8
        self.sum_OdO_num_threads_q = self.sum_OdO_max_threads_per_block // self.sum_OdO_num_threads_d
        self.sum_OdO_elem_per_load = 4

        # Warp specialization: 16 KV-gather + 4 softmax/epilogue + 8 dKV-reduce + 1 MMA + 1 QdO-TMA + 2 idle = 32 warps
        self.num_load_KV_warps = 16
        self.num_compute_warps = 4
        self.num_reduce_warps = 8
        self.reduce_rows_per_thread = self.block_tile // self.num_reduce_warps

        self.load_KV_warp_id = tuple(range(self.num_load_KV_warps))
        compute_warp_begin = self.num_load_KV_warps
        self.compute_warp_id = tuple(range(compute_warp_begin, compute_warp_begin + self.num_compute_warps))
        reduce_warp_begin = compute_warp_begin + self.num_compute_warps
        self.reduce_warp_id = tuple(range(reduce_warp_begin, reduce_warp_begin + self.num_reduce_warps))
        self.mma_warp_id = reduce_warp_begin + self.num_reduce_warps
        self.load_warp_id = self.mma_warp_id + 1
        self.threads_per_warp = 32
        self.threads_per_cta = self.threads_per_warp * (
            self.num_load_KV_warps + self.num_compute_warps + self.num_reduce_warps + 4
        )

        self.num_tmem_alloc_cols = 512

        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=2,
            num_threads=self.threads_per_warp * (self.num_compute_warps + self.num_reduce_warps + 1),
        )
        self.compute_sync_barrier = pipeline.NamedBarrier(
            barrier_id=3,
            num_threads=self.num_compute_warps * self.threads_per_warp,
        )
        self.load_KV_sync_barrier = pipeline.NamedBarrier(
            barrier_id=5,
            num_threads=self.num_load_KV_warps * self.threads_per_warp,
        )
        self.tmem_dealloc_barrier = pipeline.NamedBarrier(
            barrier_id=9,
            num_threads=(self.num_reduce_warps + 1) * self.threads_per_warp,
        )

        # TMEM column map (total = 32 + 256 + 32 = 320 <= 512 columns)
        self.tmem_S_offset = 0
        self.tmem_dP_offset = self.h_tile
        self.tmem_dKV0_offset = self.block_tile
        self.tmem_dKV1_offset = self.tmem_dKV0_offset + self.block_tile
        self.tmem_dQ0_offset = self.tmem_dKV1_offset + self.block_tile
        self.tmem_dQ1_offset = self.tmem_dQ0_offset + self.h_tile

        self.num_regs_load_KV = 40
        self.num_regs_compute = 128
        self.num_regs_reduce = 88
        self.num_regs_mma = 40
        self.num_regs_empty = 40
        self.num_regs_load = 40

        self.buffer_align_bytes = 1024
        self.non_tma_align_bytes = 128

    def _setup_attributes(self):
        self.load_mma_QdO_stage = 1
        self.load_mma_K_stage = 1
        self.load_compute_LSE_stage = 1
        self.load_compute_sum_OdO_stage = 1
        self.mma_compute_S_stage = 1
        self.mma_compute_dP_stage = 1
        self.mma_compute_dQ_stage = 1
        self.compute_mma_P_stage = 1
        self.compute_mma_dS_stage = 1
        self.mma_reduce_dKV_stage = 1
        self.compute_tmastore_dQ_stage = 1

    @staticmethod
    def workspace_lse_bytes(seqlen: int) -> int:
        q_aligned = ((int(seqlen) + 7) // 8) * 8
        # 16 padded heads x (sum_OdO + scaled_lse) x 4 bytes
        return q_aligned * 16 * 2 * 4

    @staticmethod
    def workspace_dkv_bytes(seqlen: int) -> int:
        k_aligned = ((int(seqlen) + 7) // 8) * 8
        # 512 FP32 floats per KV token (256 dV + 256 dK)
        return k_aligned * 512 * 4

    def get_workspace_tensors(
        self,
        workspace_LSE_OdO: cute.Tensor,
        workspace_dKV: cute.Tensor,
        seqlen: Int32,
    ) -> Tuple[cute.Tensor, cute.Tensor, cute.Tensor]:
        q_aligned = cute.round_up(seqlen, 8)
        sum_OdO_elems = cute.assume(Int64(self.h_tile) * Int64(q_aligned), divby=64)

        sum_OdO_iter = cute.recast_ptr(workspace_LSE_OdO.iterator, dtype=self.acc_dtype)
        scaled_lse_iter = sum_OdO_iter + sum_OdO_elems
        dKV_acc_iter = cute.recast_ptr(workspace_dKV.iterator, dtype=self.acc_dtype)

        sum_OdO = cute.make_tensor(
            sum_OdO_iter,
            cute.make_layout((self.h_tile, (q_aligned, 1)), stride=(1, (self.h_tile, 0))),
        )
        scaled_lse = cute.make_tensor(
            scaled_lse_iter,
            cute.make_layout((self.h_tile, (q_aligned, 1)), stride=(1, (self.h_tile, 0))),
        )
        mdKV_acc = cute.make_tensor(
            dKV_acc_iter,
            cute.make_layout((self.acc_kv_dim, seqlen, (1, 1)), stride=(1, Int64(self.acc_kv_dim), (0, 0))),
        )
        return sum_OdO, scaled_lse, mdKV_acc

    @cute.kernel
    def clear_dKV_workspace(self, mdKV_acc: cute.Tensor, num_rows: Int32):
        tidx, tidy, _ = cute.arch.thread_idx()
        row_block, _, _ = cute.arch.block_idx()
        rows_per_cta = 64
        for row_in_block in cutlass.range(tidy, rows_per_cta, 8, unroll_full=True):
            row_idx = row_block * rows_per_cta + row_in_block
            if row_idx < num_rows:
                for dim_idx in cutlass.range(tidx, self.acc_kv_dim, 32):
                    mdKV_acc[dim_idx, row_idx, (0, 0)] = Float32(0.0)

    @cute.kernel
    def sum_OdO(
        self,
        O: cute.Tensor,
        dO: cute.Tensor,
        sum_OdO: cute.Tensor,
        lse: cute.Tensor,
        scaled_lse: cute.Tensor,
        sum_OdO_scale: Float32,
        lse_scale: Float32,
        seqlen_q: Int32,
    ):
        bidx, bidy, _ = cute.arch.block_idx()
        tidx, tidy, _ = cute.arch.thread_idx()

        pos_inf = Float32(float("inf"))
        neg_inf = Float32(float("-inf"))
        log2_e = -lse_scale

        for idx_q_t in cutlass.range(tidy, self.sum_OdO_block_q, self.sum_OdO_num_threads_q, unroll_full=True):
            idx_q = idx_q_t + self.sum_OdO_block_q * bidx
            if idx_q < seqlen_q:
                if bidy < self.valid_heads:
                    O_bhq = O[bidy, None, (idx_q, 0)]
                    O_bhq = cute.logical_divide(O_bhq, cute.make_layout(self.sum_OdO_elem_per_load))
                    dO_bhq = dO[bidy, None, (idx_q, 0)]
                    dO_bhq = cute.logical_divide(dO_bhq, cute.make_layout(self.sum_OdO_elem_per_load))

                    acc = Float32(0.0)
                    for idx_d in cutlass.range(tidx, self.head_dim // self.sum_OdO_elem_per_load, self.sum_OdO_num_threads_d):
                        O_frag = O_bhq[None, idx_d].load()
                        dO_frag = dO_bhq[None, idx_d].load()
                        prod_frag = (O_frag * dO_frag).to(self.acc_dtype)
                        acc += prod_frag.reduce(cute.ReductionOp.ADD, Float32(0.0), reduction_profile=0)

                    acc = cute.arch.warp_reduction_sum(acc, threads_in_group=self.sum_OdO_num_threads_d)
                    if tidx == 0:
                        lse_bhq = lse[bidy, (idx_q, 0)]
                        lse_log2 = lse_bhq * log2_e
                        scaled_lse_bhq = neg_inf
                        if lse_log2 != pos_inf and lse_log2 != neg_inf:
                            scaled_lse_bhq = -lse_log2
                        sum_OdO[bidy, (idx_q, 0)] = sum_OdO_scale * acc
                        scaled_lse[bidy, (idx_q, 0)] = scaled_lse_bhq
                else:
                    if tidx == 0:
                        sum_OdO[bidy, (idx_q, 0)] = Float32(0.0)
                        scaled_lse[bidy, (idx_q, 0)] = neg_inf

    @cute.kernel
    def convert(
        self,
        mdKV_acc: cute.Tensor,
        mdV: cute.Tensor,
        mdK: cute.Tensor,
        seqlen: Int32,
    ):
        tidx, tidy, _ = cute.arch.thread_idx()
        seq_block_idx, _, _ = cute.arch.block_idx()
        block_seq = 8
        seq_id = block_seq * seq_block_idx + tidy
        if seq_id < seqlen:
            cur_acc_row = mdKV_acc[None, seq_id, (0, 0)]
            cur_v_row = mdV[None, seq_id, (0, 0)]
            cur_k_row = mdK[None, seq_id, (0, 0)]
            tile_acc = cute.flat_divide(cur_acc_row, (64,))   # (64, 8)
            tile_acc = cute.flat_divide(tile_acc, (32,))      # (32, 2, 8)
            for i in cutlass.range(4, unroll_full=True):
                for j in cutlass.range(2, unroll_full=True):
                    dim_idx = tidx // 4 + (tidx % 4) * 8 + j * 32 + i * 64
                    cur_v_row[dim_idx] = self.element_dtype(tile_acc[tidx, j, i])
                    cur_k_row[dim_idx] = self.element_dtype(tile_acc[tidx, j, i + 4])

    @cute.jit
    def __call__(
        self,
        seqlen: Int32,
        mQ_full: cute.Tensor,
        mK_full: cute.Tensor,
        mV_full: cute.Tensor,
        mOut_full: cute.Tensor,
        mdO_full: cute.Tensor,
        mLSE_full: cute.Tensor,
        mTopkIdxs_full: cute.Tensor,
        mTopkLength_full: cute.Tensor,
        mdQ_full: cute.Tensor,
        mdK_full: cute.Tensor,
        mdV_full: cute.Tensor,
        workspace_LSE_OdO: cute.Tensor,
        workspace_dKV: cute.Tensor,
        kv_group: Int32,
        softmax_scale: Float32,
        stream: cuda.CUstream,
    ):
        q_group_offset = cute.assume(Int64(kv_group) * Int64(self.valid_heads * self.head_dim), divby=256)
        kv_group_offset = cute.assume(Int64(kv_group) * Int64(self.head_dim), divby=256)
        lse_group_offset = cute.assume(Int64(kv_group) * Int64(self.valid_heads), divby=4)

        q_row_stride = self.num_q_heads * self.head_dim
        kv_row_stride = self.num_kv_heads * self.head_dim
        lse_row_stride = self.num_q_heads
        topk_row_stride = self.max_topk

        # Zero-copy 16B-aligned group views over [S, 24, 256] and [S, 2, 256].
        # Non-TMA direct-indexed views (sum_OdO and empty-topk dQ zeroing) widen
        # `q_row_stride` to Int64 so seqlen >= 349,526 (384K..512K) never overflows
        # signed int32 (`token_idx * 6144 >= 2**31`).
        mQ = cute.make_tensor(
            mQ_full.iterator + q_group_offset,
            cute.make_layout((self.valid_heads, self.head_dim, (seqlen, 1)), stride=(self.head_dim, 1, (q_row_stride, 0))),
        )
        mOut = cute.make_tensor(
            mOut_full.iterator + q_group_offset,
            cute.make_layout((self.valid_heads, self.head_dim_v, (seqlen, 1)), stride=(self.head_dim_v, 1, (Int64(q_row_stride), 0))),
        )
        mdO = cute.make_tensor(
            mdO_full.iterator + q_group_offset,
            cute.make_layout((self.valid_heads, self.head_dim_v, (seqlen, 1)), stride=(self.head_dim_v, 1, (q_row_stride, 0))),
        )
        mdO_odo = cute.make_tensor(
            mdO_full.iterator + q_group_offset,
            cute.make_layout((self.valid_heads, self.head_dim_v, (seqlen, 1)), stride=(self.head_dim_v, 1, (Int64(q_row_stride), 0))),
        )
        mdQ = cute.make_tensor(
            mdQ_full.iterator + q_group_offset,
            cute.make_layout((self.head_dim, self.valid_heads, (seqlen, 1)), stride=(1, self.head_dim, (q_row_stride, 0))),
        )
        mdQ_zero = cute.make_tensor(
            mdQ_full.iterator + q_group_offset,
            cute.make_layout((self.head_dim, self.valid_heads, (seqlen, 1)), stride=(1, self.head_dim, (Int64(q_row_stride), 0))),
        )
        mK = cute.make_tensor(
            mK_full.iterator + kv_group_offset,
            cute.make_layout((seqlen, self.head_dim, (1, 1)), stride=(kv_row_stride, 1, (0, 0))),
        )
        mV = cute.make_tensor(
            mV_full.iterator + kv_group_offset,
            cute.make_layout((seqlen, self.head_dim_v, (1, 1)), stride=(kv_row_stride, 1, (0, 0))),
        )
        mdK = cute.make_tensor(
            mdK_full.iterator + kv_group_offset,
            cute.make_layout((self.head_dim, seqlen, (1, 1)), stride=(1, kv_row_stride, (0, 0))),
        )
        mdV = cute.make_tensor(
            mdV_full.iterator + kv_group_offset,
            cute.make_layout((self.head_dim_v, seqlen, (1, 1)), stride=(1, kv_row_stride, (0, 0))),
        )
        mLSE = cute.make_tensor(
            mLSE_full.iterator + lse_group_offset,
            cute.make_layout((self.valid_heads, (seqlen, 1)), stride=(1, (lse_row_stride, 0))),
        )
        mTopkIdxs = cute.make_tensor(
            mTopkIdxs_full.iterator,
            cute.make_layout((self.max_topk, (seqlen, 1)), stride=(1, (topk_row_stride, 0))),
        )
        mTopkLength = cute.make_tensor(
            mTopkLength_full.iterator,
            cute.make_layout((seqlen, (1, 1)), stride=(1, (0, 0))),
        )

        self._setup_attributes()
        cta_group = tcgen05.CtaGroup.ONE

        QK_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype, OperandMajorMode.K, OperandMajorMode.K, self.acc_dtype, cta_group, self.QK_mma_tiler[:2]
        )
        dOV_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype, OperandMajorMode.K, OperandMajorMode.K, self.acc_dtype, cta_group, self.dOV_mma_tiler[:2]
        )
        dOP_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype, OperandMajorMode.MN, OperandMajorMode.K, self.acc_dtype, cta_group, self.dOP_mma_tiler[:2]
        )
        QdS_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype, OperandMajorMode.MN, OperandMajorMode.K, self.acc_dtype, cta_group, self.QdS_mma_tiler[:2]
        )
        KdS_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype, OperandMajorMode.MN, OperandMajorMode.MN, self.acc_dtype, cta_group, self.KdS_mma_tiler[:2]
        )

        self.cluster_layout_vmnk = cute.make_layout(((1), (1, 1, 1)), stride=((0), (0, 0, 0)))

        Q_smem_layout_staged = sm100_utils.make_smem_layout_b(QK_tiled_mma, self.QK_mma_tiler, self.element_dtype, self.load_mma_QdO_stage)
        K_smem_layout_staged = sm100_utils.make_smem_layout_a(QK_tiled_mma, self.QK_mma_tiler, self.element_dtype, self.load_mma_K_stage)
        dO_smem_layout_staged = sm100_utils.make_smem_layout_b(dOV_tiled_mma, self.dOV_mma_tiler, self.element_dtype, self.load_mma_QdO_stage)
        V_smem_layout_staged = sm100_utils.make_smem_layout_a(dOV_tiled_mma, self.dOV_mma_tiler, self.element_dtype, self.load_mma_K_stage)

        dOT_smem_layout_staged = sm100_utils.make_smem_layout_a(dOP_tiled_mma, self.dOP_cta_tiler, self.element_dtype, self.load_mma_QdO_stage)
        P_smem_layout_staged = sm100_utils.make_smem_layout_b(dOP_tiled_mma, self.dOP_mma_tiler, self.element_dtype, self.compute_mma_P_stage)
        P_smem_layout_store_staged = sm100_utils.make_smem_layout_epi(
            self.element_dtype, utils.LayoutEnum.COL_MAJOR, self.QK_mma_tiler[:2], self.compute_mma_P_stage
        )
        K_smem_layout_staged_2 = sm100_utils.make_smem_layout_a(KdS_tiled_mma, self.KdS_cta_tiler, self.element_dtype, self.load_mma_K_stage)
        dST_smem_layout_staged = sm100_utils.make_smem_layout_b(KdS_tiled_mma, self.KdS_mma_tiler, self.element_dtype, self.compute_mma_dS_stage)
        QT_smem_layout_staged = sm100_utils.make_smem_layout_a(QdS_tiled_mma, self.QdS_cta_tiler, self.element_dtype, self.load_mma_QdO_stage)
        dS_smem_layout_staged = sm100_utils.make_smem_layout_b(QdS_tiled_mma, self.QdS_mma_tiler, self.element_dtype, self.compute_mma_dS_stage)
        dS_smem_layout_store_staged = sm100_utils.make_smem_layout_epi(
            self.element_dtype, utils.LayoutEnum.COL_MAJOR, self.dOV_mma_tiler[:2], self.compute_mma_dS_stage
        )
        dQ_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.element_dtype, utils.LayoutEnum.from_tensor(mdQ), (self.KdS_mma_tiler[0], self.KdS_mma_tiler[1]), self.mma_compute_dQ_stage
        )

        softmax_rows = self.h_tile
        LSE_smem_layout = cute.make_layout((softmax_rows, self.load_compute_LSE_stage))
        sum_OdO_smem_layout = cute.make_layout((softmax_rows, self.load_compute_sum_OdO_stage))
        rows_per_load_pass = self.num_load_KV_warps * 4
        valid_smem_layout = cute.make_layout((self.num_load_KV_warps, self.block_tile // rows_per_load_pass))

        tma_load_op = cpasync.CopyBulkTensorTileG2SOp(cta_group)
        tma_store_op = cpasync.CopyBulkTensorTileS2GOp()

        Q_smem_layout = cute.select(Q_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_Q, tma_tensor_Q = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op, mQ, Q_smem_layout, self.QK_mma_tiler, QK_tiled_mma, self.cluster_layout_vmnk.shape
        )

        dO_smem_layout = cute.select(dO_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_dO, tma_tensor_dO = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op, mdO, dO_smem_layout, self.dOV_mma_tiler, dOV_tiled_mma, self.cluster_layout_vmnk.shape
        )

        dQ_smem_layout = cute.select(dQ_smem_layout_staged, mode=[0, 1])
        tma_atom_dQ, tma_tensor_dQ = cute.nvgpu.cpasync.make_tiled_tma_atom(
            tma_store_op,
            mdQ,
            dQ_smem_layout,
            (self.KdS_mma_tiler[0], self.KdS_mma_tiler[1]),
        )

        self.tma_copy_Q_bytes = cute.size_in_bytes(self.element_dtype, Q_smem_layout)
        self.tma_copy_dO_bytes = cute.size_in_bytes(self.element_dtype, dO_smem_layout)
        self.tma_copy_QdO_bytes = self.tma_copy_Q_bytes + self.tma_copy_dO_bytes

        _max_smem_bytes = 227 * 1024

        @cute.struct
        class SharedStorage:
            load_mma_QdO_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.load_mma_QdO_stage * 2]
            load_mma_K_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.load_mma_K_stage * 2]
            load_compute_LSE_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.load_compute_LSE_stage * 2]
            load_compute_sum_OdO_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.load_compute_sum_OdO_stage * 2]
            mma_compute_S_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.mma_compute_S_stage * 2]
            mma_compute_dP_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.mma_compute_dP_stage * 2]
            mma_compute_dQ_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.mma_compute_dQ_stage * 2]
            compute_mma_P_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.compute_mma_P_stage * 2]
            compute_mma_dS_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.compute_mma_dS_stage * 2]
            mma_reduce_dKV_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.mma_reduce_dKV_stage * 2]
            tmem_holding_buf: cutlass.Int32
            sQ: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(Q_smem_layout_staged)], self.buffer_align_bytes]
            sK: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(K_smem_layout_staged)], self.buffer_align_bytes]
            sV: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(V_smem_layout_staged)], self.buffer_align_bytes]
            sdO: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(dO_smem_layout_staged)], self.buffer_align_bytes]
            sP: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(P_smem_layout_staged)], self.non_tma_align_bytes]
            sdS: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(dS_smem_layout_staged)], self.non_tma_align_bytes]
            sLSE: cute.struct.Align[cute.struct.MemRange[self.acc_dtype, cute.cosize(LSE_smem_layout)], self.non_tma_align_bytes]
            sSum_OdO: cute.struct.Align[cute.struct.MemRange[self.acc_dtype, cute.cosize(sum_OdO_smem_layout)], self.non_tma_align_bytes]
            sValid: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, cute.cosize(valid_smem_layout)], self.non_tma_align_bytes]

        assert SharedStorage.size_in_bytes() <= _max_smem_bytes
        self.shared_storage = SharedStorage

        sum_OdO, scaled_LSE, mdKV_acc = self.get_workspace_tensors(
            workspace_LSE_OdO, workspace_dKV, seqlen
        )

        rows_per_cta = 64
        self.clear_dKV_workspace(mdKV_acc, seqlen).launch(
            grid=[cute.ceil_div(seqlen, rows_per_cta), 1, 1],
            block=[32, 8, 1],
            stream=stream,
        )

        sum_OdO_scale = Float32(-1.0)
        LSE_scale = Float32(-math.log2(math.e))
        self.sum_OdO(
            mOut,
            mdO_odo,
            sum_OdO,
            mLSE,
            scaled_LSE,
            sum_OdO_scale,
            LSE_scale,
            seqlen,
        ).launch(
            grid=(cute.ceil_div(seqlen, self.sum_OdO_block_q), self.h_tile, 1),
            block=[self.sum_OdO_num_threads_d, self.sum_OdO_num_threads_q, 1],
            cluster=[1, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
        )

        self.bwd(
            seqlen,
            QK_tiled_mma,
            dOV_tiled_mma,
            dOP_tiled_mma,
            QdS_tiled_mma,
            KdS_tiled_mma,
            tma_atom_Q,
            tma_tensor_Q,
            tma_atom_dO,
            tma_tensor_dO,
            tma_atom_dQ,
            tma_tensor_dQ,
            mK,
            mV,
            mdQ_zero,
            mdKV_acc,
            mTopkIdxs,
            mTopkLength,
            scaled_LSE,
            sum_OdO,
            softmax_scale,
            Q_smem_layout_staged,
            K_smem_layout_staged,
            dO_smem_layout_staged,
            V_smem_layout_staged,
            dOT_smem_layout_staged,
            P_smem_layout_staged,
            P_smem_layout_store_staged,
            K_smem_layout_staged_2,
            dST_smem_layout_staged,
            QT_smem_layout_staged,
            dS_smem_layout_staged,
            dS_smem_layout_store_staged,
            dQ_smem_layout_staged,
            LSE_smem_layout,
            sum_OdO_smem_layout,
            valid_smem_layout,
        ).launch(
            grid=(seqlen, 1, 1),
            block=[self.threads_per_cta, 1, 1],
            cluster=[1, 1, 1],
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
        )

        block_seq = 8
        self.convert(
            mdKV_acc,
            mdV,
            mdK,
            seqlen,
        ).launch(
            grid=[cute.ceil_div(seqlen, block_seq), 1, 1],
            block=[32, block_seq, 1],
            stream=stream,
        )

    @cute.kernel
    def bwd(
        self,
        seqlen: Int32,
        QK_tiled_mma: cute.TiledMma,
        dOV_tiled_mma: cute.TiledMma,
        dOP_tiled_mma: cute.TiledMma,
        QdS_tiled_mma: cute.TiledMma,
        KdS_tiled_mma: cute.TiledMma,
        tma_atom_Q: cute.CopyAtom,
        tma_tensor_Q: cute.Tensor,
        tma_atom_dO: cute.CopyAtom,
        tma_tensor_dO: cute.Tensor,
        tma_atom_dQ: cute.CopyAtom,
        tma_tensor_dQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mdQ: cute.Tensor,
        mdKV_acc: cute.Tensor,
        mTopkIdxs: cute.Tensor,
        mTopkLength: cute.Tensor,
        mLSE: cute.Tensor,
        mSum_OdO: cute.Tensor,
        scale_softmax: Float32,
        Q_smem_layout_staged: cute.ComposedLayout,
        K_smem_layout_staged: cute.ComposedLayout,
        dO_smem_layout_staged: cute.ComposedLayout,
        V_smem_layout_staged: cute.ComposedLayout,
        dOT_smem_layout_staged: cute.ComposedLayout,
        P_smem_layout_staged: cute.ComposedLayout,
        P_smem_layout_store_staged: cute.ComposedLayout,
        K_smem_layout_staged_2: cute.ComposedLayout,
        dST_smem_layout_staged: cute.ComposedLayout,
        QT_smem_layout_staged: cute.ComposedLayout,
        dS_smem_layout_staged: cute.ComposedLayout,
        dS_smem_layout_store_staged: cute.ComposedLayout,
        dQ_smem_layout_staged: cute.ComposedLayout,
        LSE_smem_layout: cute.Layout,
        sum_OdO_smem_layout: cute.Layout,
        valid_smem_layout: cute.Layout,
    ):
        token_idx, head_block_idx, batch_idx = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        topk = mTopkLength[token_idx, (0, 0)]
        if topk > Int32(self.max_topk):
            topk = Int32(self.max_topk)
        if topk < Int32(0):
            topk = Int32(0)

        if topk <= 0:
            for linear_idx in cutlass.range(tidx, self.head_dim * self.valid_heads, self.threads_per_cta):
                head_idx = linear_idx // self.head_dim
                dim_idx = linear_idx % self.head_dim
                if head_idx < self.valid_heads:
                    mdQ[dim_idx, head_idx, (token_idx, batch_idx)] = mdQ.element_type(0.0)
            cute.arch.nvvm.exit()

        if warp_idx == self.load_warp_id:
            cpasync.prefetch_descriptor(tma_atom_Q)
            cpasync.prefetch_descriptor(tma_atom_dO)
            cpasync.prefetch_descriptor(tma_atom_dQ)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        load_mma_QdO_pipeline = self.make_and_init_load_mma_QdO_pipeline(storage.load_mma_QdO_mbar_ptr.data_ptr())
        load_mma_K_pipeline = self.make_and_init_load_mma_K_pipeline(storage.load_mma_K_mbar_ptr.data_ptr())
        load_compute_LSE_pipeline = self.make_and_init_load_compute_LSE_pipeline(storage.load_compute_LSE_mbar_ptr.data_ptr())
        load_compute_sum_OdO_pipeline = self.make_and_init_load_compute_sum_OdO_pipeline(storage.load_compute_sum_OdO_mbar_ptr.data_ptr())
        mma_compute_S_pipeline = self.make_and_init_mma_compute_S_pipeline(storage.mma_compute_S_mbar_ptr.data_ptr())
        mma_compute_dP_pipeline = self.make_and_init_mma_compute_dP_pipeline(storage.mma_compute_dP_mbar_ptr.data_ptr())
        mma_compute_dQ_pipeline = self.make_and_init_mma_compute_dQ_pipeline(storage.mma_compute_dQ_mbar_ptr.data_ptr())
        compute_mma_P_pipeline = self.make_and_init_compute_mma_P_pipeline(storage.compute_mma_P_mbar_ptr.data_ptr())
        compute_mma_dS_pipeline = self.make_and_init_compute_mma_dS_pipeline(storage.compute_mma_dS_mbar_ptr.data_ptr())
        mma_reduce_dKV_pipeline = self.make_and_init_mma_reduce_dKV_pipeline(storage.mma_reduce_dKV_mbar_ptr.data_ptr())
        compute_tmastore_dQ_pipeline = self.make_and_init_compute_tmastore_dQ_pipeline()

        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.compute_warp_id[0],
        )

        pipeline.pipeline_init_arrive(is_relaxed=True)

        sQ = storage.sQ.get_tensor(Q_smem_layout_staged.outer, swizzle=Q_smem_layout_staged.inner)
        sK = storage.sK.get_tensor(K_smem_layout_staged.outer, swizzle=K_smem_layout_staged.inner)
        sV = storage.sV.get_tensor(V_smem_layout_staged.outer, swizzle=V_smem_layout_staged.inner)
        sP = storage.sP.get_tensor(P_smem_layout_staged.outer, swizzle=P_smem_layout_staged.inner)
        sP_store = storage.sP.get_tensor(P_smem_layout_store_staged.outer, swizzle=P_smem_layout_store_staged.inner)
        sdO = storage.sdO.get_tensor(dO_smem_layout_staged.outer, swizzle=dO_smem_layout_staged.inner)
        sdS = storage.sdS.get_tensor(dS_smem_layout_staged.outer, swizzle=dS_smem_layout_staged.inner)
        sdS_store = storage.sdS.get_tensor(dS_smem_layout_store_staged.outer, swizzle=dS_smem_layout_store_staged.inner)

        # Reuse sK for final dQ TMA S2G store after mainloop completes
        sdQ_ptr = cute.recast_ptr(sK.iterator, dQ_smem_layout_staged.inner)
        sdQ = cute.make_tensor(sdQ_ptr, dQ_smem_layout_staged.outer)

        sLSE = storage.sLSE.get_tensor(LSE_smem_layout)
        sSum_OdO = storage.sSum_OdO.get_tensor(sum_OdO_smem_layout)
        sValid = storage.sValid.get_tensor(valid_smem_layout)

        sdST = cute.make_tensor(cute.recast_ptr(sdS.iterator, dST_smem_layout_staged.inner), dST_smem_layout_staged.outer)
        sQT = cute.make_tensor(cute.recast_ptr(sQ.iterator, QT_smem_layout_staged.inner), QT_smem_layout_staged.outer)
        sdOT = cute.make_tensor(cute.recast_ptr(sdO.iterator, dOT_smem_layout_staged.inner), dOT_smem_layout_staged.outer)
        sK_2 = cute.make_tensor(cute.recast_ptr(sK.iterator, K_smem_layout_staged_2.inner), K_smem_layout_staged_2.outer)

        pipeline.pipeline_init_wait()

        tile_count = cute.ceil_div(topk, self.block_tile)

        if warp_idx == self.load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_load)
            self.load(
                QK_tiled_mma,
                dOV_tiled_mma,
                tma_atom_Q,
                tma_tensor_Q,
                tma_atom_dO,
                tma_tensor_dO,
                mLSE,
                mSum_OdO,
                sQ,
                sdO,
                sLSE,
                sSum_OdO,
                (load_mma_QdO_pipeline, load_compute_LSE_pipeline, load_compute_sum_OdO_pipeline),
            )
        elif warp_idx == self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_mma)
            tmem.wait_for_alloc()
            tmem_ptr_base = tmem.retrieve_ptr(self.acc_dtype)
            tStS, tdPtdP, tdKVtdKV0, tdKVtdKV1, tdQtdQ0, tdQtdQ1 = self.get_tmem_tensor(
                QK_tiled_mma, dOV_tiled_mma, QdS_tiled_mma, KdS_tiled_mma, tmem_ptr_base
            )

            tSrQ = QK_tiled_mma.make_fragment_A(sK)
            tSrK = QK_tiled_mma.make_fragment_B(sQ)

            tdKVrQT = QdS_tiled_mma.make_fragment_A(sQT)
            tdKVrdS = QdS_tiled_mma.make_fragment_B(sdS)
            tdKVrQT = cute.make_tensor(
                tdKVrQT.iterator,
                cute.make_layout(
                    (tdKVrQT.shape[0], 1, tdKVrQT.shape[1], tdKVrQT.shape[2], tdKVrQT.shape[3]),
                    stride=(tdKVrQT.stride[0], 0, tdKVrQT.stride[1], tdKVrQT.stride[2], tdKVrQT.stride[3]),
                ),
            )

            tdPrdO = dOV_tiled_mma.make_fragment_A(sV)
            tdPrV = dOV_tiled_mma.make_fragment_B(sdO)

            tdQrK = KdS_tiled_mma.make_fragment_A(sK_2)
            tdQrdST = KdS_tiled_mma.make_fragment_B(sdST)
            tdQrK = cute.make_tensor(
                tdQrK.iterator,
                cute.make_layout(
                    (tdQrK.shape[0], 1, tdQrK.shape[1], tdQrK.shape[2], tdQrK.shape[3]),
                    stride=(tdQrK.stride[0], 0, tdQrK.stride[1], tdQrK.stride[2], tdQrK.stride[3]),
                ),
            )

            tdKVrdOT = dOP_tiled_mma.make_fragment_A(sdOT)
            tdKVrP = dOP_tiled_mma.make_fragment_B(sP)
            tdKVrdOT = cute.make_tensor(
                tdKVrdOT.iterator,
                cute.make_layout(
                    (tdKVrdOT.shape[0], 1, tdKVrdOT.shape[1], tdKVrdOT.shape[2], tdKVrdOT.shape[3]),
                    stride=(tdKVrdOT.stride[0], 0, tdKVrdOT.stride[1], tdKVrdOT.stride[2], tdKVrdOT.stride[3]),
                ),
            )

            self.mma(
                QK_tiled_mma,
                dOV_tiled_mma,
                dOP_tiled_mma,
                QdS_tiled_mma,
                KdS_tiled_mma,
                tSrQ,
                tSrK,
                tdPrdO,
                tdPrV,
                tdKVrdOT,
                tdKVrP,
                tdQrK,
                tdQrdST,
                tdKVrQT,
                tdKVrdS,
                tStS,
                tdPtdP,
                (tdKVtdKV0, tdKVtdKV1),
                (tdQtdQ0, tdQtdQ1),
                tile_count,
                (
                    load_mma_QdO_pipeline,
                    load_mma_K_pipeline,
                    mma_compute_S_pipeline,
                    mma_compute_dP_pipeline,
                    mma_compute_dQ_pipeline,
                    compute_mma_P_pipeline,
                    compute_mma_dS_pipeline,
                    mma_reduce_dKV_pipeline,
                ),
            )
        elif warp_idx in self.compute_warp_id:
            cute.arch.setmaxregister_increase(self.num_regs_compute)
            if warp_idx == self.compute_warp_id[0]:
                tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr_base = tmem.retrieve_ptr(self.acc_dtype)
            tStS, tdPtdP, tdKVtdKV0, tdKVtdKV1, tdQtdQ0, tdQtdQ1 = self.get_tmem_tensor(
                QK_tiled_mma, dOV_tiled_mma, QdS_tiled_mma, KdS_tiled_mma, tmem_ptr_base
            )
            self.compute(
                tma_atom_dQ,
                tma_tensor_dQ,
                tStS,
                tdPtdP,
                (tdQtdQ0, tdQtdQ1),
                sLSE,
                sSum_OdO,
                sP,
                sP_store,
                sdS,
                sdS_store,
                sdQ,
                sValid,
                scale_softmax,
                tile_count,
                (
                    mma_compute_S_pipeline,
                    mma_compute_dP_pipeline,
                    load_compute_LSE_pipeline,
                    load_compute_sum_OdO_pipeline,
                    compute_mma_P_pipeline,
                    compute_mma_dS_pipeline,
                    mma_compute_dQ_pipeline,
                    compute_tmastore_dQ_pipeline,
                ),
            )
            if warp_idx == self.compute_warp_id[0]:
                self.tmem_dealloc_barrier.arrive_and_wait()
                cute.arch.dealloc_tmem(tmem_ptr_base, self.num_tmem_alloc_cols)
        elif warp_idx in self.reduce_warp_id:
            cute.arch.setmaxregister_increase(self.num_regs_reduce)
            tmem.wait_for_alloc()
            tmem_ptr_base = tmem.retrieve_ptr(self.acc_dtype)
            tStS, tdPtdP, tdKVtdKV0, tdKVtdKV1, tdQtdQ0, tdQtdQ1 = self.get_tmem_tensor(
                QK_tiled_mma, dOV_tiled_mma, QdS_tiled_mma, KdS_tiled_mma, tmem_ptr_base
            )
            self.reduce_dKV(
                (tdKVtdKV0, tdKVtdKV1),
                mdKV_acc,
                mTopkIdxs,
                seqlen,
                tile_count,
                topk,
                mma_reduce_dKV_pipeline,
            )
            self.tmem_dealloc_barrier.arrive()
        elif warp_idx in self.load_KV_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_load_KV)
            self.load_KV(
                mK,
                mV,
                mTopkIdxs,
                sK,
                sV,
                tile_count,
                topk,
                load_mma_K_pipeline,
                sValid,
            )
        else:
            cute.arch.setmaxregister_decrease(self.num_regs_empty)

    @cute.jit
    def load(
        self,
        QK_tiled_mma: cute.TiledMma,
        dOV_tiled_mma: cute.TiledMma,
        tma_atom_Q: cute.CopyAtom,
        tma_tensor_Q: cute.Tensor,
        tma_atom_dO: cute.CopyAtom,
        tma_tensor_dO: cute.Tensor,
        mLSE: cute.Tensor,
        mSum_OdO: cute.Tensor,
        sQ: cute.Tensor,
        sdO: cute.Tensor,
        sLSE: cute.Tensor,
        sSum_OdO: cute.Tensor,
        pipelines,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        token_idx, head_block_idx, batch_idx = cute.arch.block_idx()
        local_tidx = tidx % self.threads_per_warp

        load_mma_QdO_pipeline, load_compute_LSE_pipeline, load_compute_sum_OdO_pipeline = pipelines
        load_mma_QdO_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.load_mma_QdO_stage)
        load_compute_LSE_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.load_compute_LSE_stage)
        load_compute_sum_OdO_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.load_compute_sum_OdO_stage)

        QK_thr_mma = QK_tiled_mma.get_slice(0)
        dOV_thr_mma = dOV_tiled_mma.get_slice(0)
        gQ = cute.local_tile(tma_tensor_Q, cute.select(self.QK_mma_tiler, mode=[1, 2]), (None, None, (token_idx, batch_idx)))
        gdO = cute.local_tile(tma_tensor_dO, cute.select(self.dOV_mma_tiler, mode=[1, 2]), (None, None, (token_idx, batch_idx)))
        tSgQ = QK_thr_mma.partition_B(gQ)
        tdPgdO = dOV_thr_mma.partition_B(gdO)
        tQsQ, tQgQ_mkl = cpasync.tma_partition(tma_atom_Q, 0, cute.make_layout(1), cute.group_modes(sQ, 0, 3), cute.group_modes(tSgQ, 0, 3))
        tdPsdO, tdPgdO_mkl = cpasync.tma_partition(tma_atom_dO, 0, cute.make_layout(1), cute.group_modes(sdO, 0, 3), cute.group_modes(tdPgdO, 0, 3))

        load_mma_QdO_pipeline.producer_acquire(load_mma_QdO_producer_state)
        tma_barrier = load_mma_QdO_pipeline.producer_get_barrier(load_mma_QdO_producer_state)
        cute.copy(tma_atom_Q, tQgQ_mkl[None, head_block_idx, 0], tQsQ[None, load_mma_QdO_producer_state.index], tma_bar_ptr=tma_barrier)
        cute.copy(tma_atom_dO, tdPgdO_mkl[None, head_block_idx, 0], tdPsdO[None, load_mma_QdO_producer_state.index], tma_bar_ptr=tma_barrier)
        load_mma_QdO_producer_state.advance()

        async_copy_atom = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.ALWAYS), self.acc_dtype, num_bits_per_copy=64)
        lse_copy_threads = self.h_tile // 2
        async_tiled_copy = cute.make_tiled_copy_tv(async_copy_atom, cute.make_layout((lse_copy_threads), stride=(1)), cute.make_layout((2), stride=(1)))
        thr_async_copy = async_tiled_copy.get_slice(local_tidx % lse_copy_threads)

        gLSE = cute.flat_divide(mLSE, (self.h_tile,))
        gSum_OdO = cute.flat_divide(mSum_OdO, (self.h_tile,))

        load_compute_LSE_pipeline.producer_acquire(load_compute_LSE_producer_state)
        gLSE_for_copy = thr_async_copy.partition_S(gLSE[None, head_block_idx, (token_idx, batch_idx)])
        sLSE_for_copy = thr_async_copy.partition_D(sLSE)
        if local_tidx < lse_copy_threads:
            cute.copy(async_copy_atom, gLSE_for_copy[None, 0], sLSE_for_copy[None, 0, load_compute_LSE_producer_state.index])
        load_compute_LSE_pipeline.producer_commit(load_compute_LSE_producer_state)
        load_compute_LSE_producer_state.advance()

        load_compute_sum_OdO_pipeline.producer_acquire(load_compute_sum_OdO_producer_state)
        gSum_OdO_for_copy = thr_async_copy.partition_S(gSum_OdO[None, head_block_idx, (token_idx, batch_idx)])
        sSum_OdO_for_copy = thr_async_copy.partition_D(sSum_OdO)
        if local_tidx < lse_copy_threads:
            cute.copy(async_copy_atom, gSum_OdO_for_copy[None, 0], sSum_OdO_for_copy[None, 0, load_compute_sum_OdO_producer_state.index])
        load_compute_sum_OdO_pipeline.producer_commit(load_compute_sum_OdO_producer_state)
        load_compute_sum_OdO_producer_state.advance()

    @cute.jit
    def _copy_vec_row(
        self,
        mSrc: cute.Tensor,
        topk_idx: Int32,
        batch_idx: Int32,
        tile_sDst: cute.Tensor,
        async_copy_atom: cute.CopyAtom,
        async_thr_copy: cute.TiledCopy,
    ):
        gRow = mSrc[topk_idx, None, (0, batch_idx)]
        tile_g = cute.composition(gRow, cute.make_layout(tile_sDst.shape))
        for group_idx in cutlass.range_constexpr(self.head_dim // 64):
            cute.copy(
                async_copy_atom,
                async_thr_copy.partition_S(tile_g[None, group_idx]),
                async_thr_copy.partition_D(tile_sDst[None, group_idx]),
            )

    @cute.jit
    def _zero_vec_row(self, tile_sDst: cute.Tensor, lane_in_subwarp: Int32):
        for group_idx in cutlass.range_constexpr(self.head_dim // 64):
            cur_s = cute.flat_divide(tile_sDst[None, group_idx], (8,))
            cur_s[None, lane_in_subwarp].fill(0.0)

    @cute.jit
    def load_KV(
        self,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mTopkIdxs: cute.Tensor,
        sK: cute.Tensor,
        sV: cute.Tensor,
        tile_count: Int32,
        topk: Int32,
        load_mma_K_pipeline,
        sValid: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        token_idx, _, batch_idx = cute.arch.block_idx()
        local_tidx = tidx % self.threads_per_warp
        local_warp_idx = tidx // self.threads_per_warp
        subgroup = local_tidx // 8
        lane_in_subwarp = local_tidx % 8

        async_copy_atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            self.element_dtype,
            num_bits_per_copy=128,
        )
        async_tiled_copy = cute.make_tiled_copy_tv(async_copy_atom, cute.make_layout((8,)), cute.make_layout((8,)))
        async_thr_copy = async_tiled_copy.get_slice(lane_in_subwarp)

        load_mma_K_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.load_mma_K_stage)
        tile_index = tile_count - 1
        max_kv_rows = mK.shape[0]

        while tile_index >= 0:
            load_mma_K_pipeline.producer_acquire(load_mma_K_producer_state)
            sK_slice = cute.composition(
                sK[(None, None), 0, (None, None), load_mma_K_producer_state.index],
                cute.make_layout((self.block_tile, self.head_dim)),
            )
            sV_slice = cute.composition(
                sV[(None, None), 0, (None, None), load_mma_K_producer_state.index],
                cute.make_layout((self.block_tile, self.head_dim_v)),
            )

            rows_per_pass = self.num_load_KV_warps * 4
            row_passes = self.block_tile // rows_per_pass
            for row_pass in cutlass.range_constexpr(row_passes):
                sValid_slice = sValid[None, row_pass]
                row = local_warp_idx * 4 + subgroup + row_pass * rows_per_pass
                idx = tile_index * self.block_tile + row
                topk_idx = Int32(-1)
                if lane_in_subwarp == 0:
                    if idx < topk and idx < self.max_topk:
                        topk_idx = mTopkIdxs[idx, (token_idx, batch_idx)]
                topk_idx = cute.arch.shuffle_sync(topk_idx, subgroup * 8)

                row_is_valid = idx < topk and topk_idx >= 0 and topk_idx < max_kv_rows
                valid_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(row_is_valid))
                tile_sK = sK_slice[row, (None, None)]
                tile_sV = sV_slice[row, (None, None)]
                if row_is_valid:
                    self._copy_vec_row(mK, topk_idx, batch_idx, tile_sK, async_copy_atom, async_thr_copy)
                    self._copy_vec_row(mV, topk_idx, batch_idx, tile_sV, async_copy_atom, async_thr_copy)
                else:
                    self._zero_vec_row(tile_sK, lane_in_subwarp)
                    self._zero_vec_row(tile_sV, lane_in_subwarp)

                if local_tidx == 0:
                    valid_nibble = (valid_bits & cutlass.Uint32(1)) | ((valid_bits >> 7) & cutlass.Uint32(2))
                    valid_nibble = valid_nibble | ((valid_bits >> 14) & cutlass.Uint32(4))
                    valid_nibble = valid_nibble | ((valid_bits >> 21) & cutlass.Uint32(8))
                    packed_warp_idx = local_warp_idx // 2 + (local_warp_idx % 2) * (self.num_load_KV_warps // 2)
                    sValid_slice[packed_warp_idx] = cutlass.Uint8(valid_nibble)

                cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.fence_view_async_shared()
            self.load_KV_sync_barrier.arrive_and_wait()
            load_mma_K_pipeline.producer_commit(load_mma_K_producer_state)
            load_mma_K_producer_state.advance()
            tile_index -= 1

    @cute.jit
    def mma(
        self,
        QK_tiled_mma: cute.TiledMma,
        dOV_tiled_mma: cute.TiledMma,
        dOP_tiled_mma: cute.TiledMma,
        QdS_tiled_mma: cute.TiledMma,
        KdS_tiled_mma: cute.TiledMma,
        tSrQ: cute.Tensor,
        tSrK: cute.Tensor,
        tdPrdO: cute.Tensor,
        tdPrV: cute.Tensor,
        tdKVrdOT: cute.Tensor,
        tdKVrP: cute.Tensor,
        tdQrK: cute.Tensor,
        tdQrdST: cute.Tensor,
        tdKVrQT: cute.Tensor,
        tdKVrdS: cute.Tensor,
        tStS: cute.Tensor,
        tdPtdP: cute.Tensor,
        tdKVtdKV: Tuple,
        tdQtdQ: Tuple,
        tile_count: Int32,
        pipelines,
    ):
        (
            load_mma_QdO_pipeline,
            load_mma_K_pipeline,
            mma_compute_S_pipeline,
            mma_compute_dP_pipeline,
            mma_compute_dQ_pipeline,
            compute_mma_P_pipeline,
            compute_mma_dS_pipeline,
            mma_reduce_dKV_pipeline,
        ) = pipelines
        tdKVtdKV0, tdKVtdKV1 = tdKVtdKV
        tdQtdQ0, tdQtdQ1 = tdQtdQ

        load_mma_QdO_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.load_mma_QdO_stage)
        load_mma_K_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.load_mma_K_stage)
        mma_compute_S_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.mma_compute_S_stage)
        mma_compute_dP_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.mma_compute_dP_stage)
        mma_compute_dQ_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.mma_compute_dQ_stage)
        compute_mma_P_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.compute_mma_P_stage)
        compute_mma_dS_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.compute_mma_dS_stage)
        mma_reduce_dKV_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.mma_reduce_dKV_stage)

        load_mma_QdO_pipeline.consumer_wait(load_mma_QdO_consumer_state)
        mma_compute_dQ_pipeline.producer_acquire(mma_compute_dQ_producer_state)

        tile_index = tile_count - 1
        is_first_mma = True
        while tile_index >= 0:
            load_mma_K_pipeline.consumer_wait(load_mma_K_consumer_state)

            # 1. S = K @ Q^T ([128, 256] @ [256, 16])
            mma_compute_S_pipeline.producer_acquire(mma_compute_S_producer_state)
            QK_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for k_block in cutlass.range(0, cute.size(tSrQ, mode=[2]), unroll=4):
                cute.gemm(
                    QK_tiled_mma,
                    tStS,
                    tSrQ[None, None, k_block, load_mma_K_consumer_state.index],
                    tSrK[None, None, k_block, load_mma_QdO_consumer_state.index],
                    tStS,
                )
                QK_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            mma_compute_S_pipeline.producer_commit(mma_compute_S_producer_state)
            mma_compute_S_producer_state.advance()

            # 2. dP = V @ dO^T ([128, 256] @ [256, 16])
            mma_compute_dP_pipeline.producer_acquire(mma_compute_dP_producer_state)
            dOV_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for k_block in cutlass.range(0, cute.size(tdPrdO, mode=[2]), unroll=4):
                cute.gemm(
                    dOV_tiled_mma,
                    tdPtdP,
                    tdPrdO[None, None, k_block, load_mma_K_consumer_state.index],
                    tdPrV[None, None, k_block, load_mma_QdO_consumer_state.index],
                    tdPtdP,
                )
                dOV_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            mma_compute_dP_pipeline.producer_commit(mma_compute_dP_producer_state)
            mma_compute_dP_producer_state.advance()

            # 3. dV0, dV1 = dO^T @ P ([256, 16] @ [16, 128])
            compute_mma_P_pipeline.consumer_wait(compute_mma_P_consumer_state)
            mma_reduce_dKV_pipeline.producer_acquire(mma_reduce_dKV_producer_state)
            dOP_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for k_block in cutlass.range(0, cute.size(tdKVrP, mode=[2]), unroll=2):
                cute.gemm(
                    dOP_tiled_mma,
                    tdKVtdKV0,
                    tdKVrdOT[None, None, 0, k_block, load_mma_QdO_consumer_state.index],
                    tdKVrP[None, None, k_block, compute_mma_P_consumer_state.index],
                    tdKVtdKV0,
                )
                dOP_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            dOP_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for k_block in cutlass.range(0, cute.size(tdKVrP, mode=[2]), unroll=2):
                cute.gemm(
                    dOP_tiled_mma,
                    tdKVtdKV1,
                    tdKVrdOT[None, None, 1, k_block, load_mma_QdO_consumer_state.index],
                    tdKVrP[None, None, k_block, compute_mma_P_consumer_state.index],
                    tdKVtdKV1,
                )
                dOP_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            mma_reduce_dKV_pipeline.producer_commit(mma_reduce_dKV_producer_state)
            mma_reduce_dKV_producer_state.advance()
            compute_mma_P_pipeline.consumer_release(compute_mma_P_consumer_state)
            compute_mma_P_consumer_state.advance()

            # 4. dQ0, dQ1 += K^T @ dS^T ([256, 128] @ [128, 16]) while reduce drains dV
            compute_mma_dS_pipeline.consumer_wait(compute_mma_dS_consumer_state)
            KdS_tiled_mma.set(tcgen05.Field.ACCUMULATE, not is_first_mma)
            for k_block in cutlass.range(0, cute.size(tdQrdST, mode=[2]), unroll=2):
                cute.gemm(
                    KdS_tiled_mma,
                    tdQtdQ0,
                    tdQrK[None, None, 0, k_block, load_mma_K_consumer_state.index],
                    tdQrdST[None, None, k_block, compute_mma_dS_consumer_state.index],
                    tdQtdQ0,
                )
                KdS_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            KdS_tiled_mma.set(tcgen05.Field.ACCUMULATE, not is_first_mma)
            for k_block in cutlass.range(0, cute.size(tdQrdST, mode=[2]), unroll=2):
                cute.gemm(
                    KdS_tiled_mma,
                    tdQtdQ1,
                    tdQrK[None, None, 1, k_block, load_mma_K_consumer_state.index],
                    tdQrdST[None, None, k_block, compute_mma_dS_consumer_state.index],
                    tdQtdQ1,
                )
                KdS_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

            # Release sK/sV early so KV gather warps prefetch next tile during dK MMA
            load_mma_K_pipeline.consumer_release(load_mma_K_consumer_state)
            load_mma_K_consumer_state.advance()

            # 5. dK0, dK1 = Q^T @ dS ([256, 16] @ [16, 128])
            mma_reduce_dKV_pipeline.producer_acquire(mma_reduce_dKV_producer_state)
            QdS_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for k_block in cutlass.range(0, cute.size(tdKVrdS, mode=[2]), unroll=2):
                cute.gemm(
                    QdS_tiled_mma,
                    tdKVtdKV0,
                    tdKVrQT[None, None, 0, k_block, load_mma_QdO_consumer_state.index],
                    tdKVrdS[None, None, k_block, compute_mma_dS_consumer_state.index],
                    tdKVtdKV0,
                )
                QdS_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            QdS_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for k_block in cutlass.range(0, cute.size(tdKVrdS, mode=[2]), unroll=2):
                cute.gemm(
                    QdS_tiled_mma,
                    tdKVtdKV1,
                    tdKVrQT[None, None, 1, k_block, load_mma_QdO_consumer_state.index],
                    tdKVrdS[None, None, k_block, compute_mma_dS_consumer_state.index],
                    tdKVtdKV1,
                )
                QdS_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            mma_reduce_dKV_pipeline.producer_commit(mma_reduce_dKV_producer_state)
            mma_reduce_dKV_producer_state.advance()

            compute_mma_dS_pipeline.consumer_release(compute_mma_dS_consumer_state)
            compute_mma_dS_consumer_state.advance()

            is_first_mma = False
            tile_index -= 1

        mma_compute_dQ_pipeline.producer_commit(mma_compute_dQ_producer_state)
        mma_compute_dQ_producer_state.advance()
        load_mma_QdO_pipeline.consumer_release(load_mma_QdO_consumer_state)
        load_mma_QdO_consumer_state.advance()

    @cute.jit
    def _load_topk_valid_word(self, sValid: cute.Tensor, row: Int32) -> cutlass.Uint32:
        rows_per_pass = self.num_load_KV_warps * 4
        row_in_pass = row % rows_per_pass
        load_warp_idx = row_in_pass // 4
        packed_byte = (row // rows_per_pass) * self.num_load_KV_warps + load_warp_idx // 2 + (load_warp_idx % 2) * (self.num_load_KV_warps // 2)
        sValid_words = cute.make_tensor(
            cute.recast_ptr(sValid.iterator, dtype=cutlass.Uint32),
            cute.make_layout((cute.size(sValid) // 4,)),
        )
        return sValid_words[packed_byte // 4]

    @cute.jit
    def _topk_row_is_valid(self, valid_bits: cutlass.Uint32, row: Int32) -> cutlass.Boolean:
        rows_per_pass = self.num_load_KV_warps * 4
        row_in_pass = row % rows_per_pass
        load_warp_idx = row_in_pass // 4
        subgroup = row_in_pass % 4
        packed_byte = load_warp_idx // 2 + (load_warp_idx % 2) * (self.num_load_KV_warps // 2)
        bit = (packed_byte % 4) * 8 + subgroup
        return (valid_bits & (cutlass.Uint32(1) << bit)) != 0

    @cute.jit
    def _select_valid_probability(self, probability: Float32, is_valid: cutlass.Boolean) -> Float32:
        zero = Float32(0.0)
        return Float32(arith.select(is_valid.ir_value(), probability.ir_value(), zero.ir_value()))

    @cute.jit
    def compute(
        self,
        tma_atom_dQ: cute.CopyAtom,
        tma_tensor_dQ: cute.Tensor,
        tStS: cute.Tensor,
        tdPtdP: cute.Tensor,
        tdQtdQ: Tuple,
        sLSE: cute.Tensor,
        sSum_OdO: cute.Tensor,
        sP: cute.Tensor,
        sP_store: cute.Tensor,
        sdS: cute.Tensor,
        sdS_store: cute.Tensor,
        sdQ: cute.Tensor,
        sValid: cute.Tensor,
        scale_softmax: Float32,
        tile_count: Int32,
        pipelines,
    ):
        (
            mma_compute_S_pipeline,
            mma_compute_dP_pipeline,
            load_compute_LSE_pipeline,
            load_compute_sum_OdO_pipeline,
            compute_mma_P_pipeline,
            compute_mma_dS_pipeline,
            mma_compute_dQ_pipeline,
            compute_tmastore_dQ_pipeline,
        ) = pipelines
        tdQtdQ0, tdQtdQ1 = tdQtdQ

        tidx, _, _ = cute.arch.thread_idx()
        token_idx, head_block_idx, batch_idx = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        mma_compute_S_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.mma_compute_S_stage)
        mma_compute_dP_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.mma_compute_dP_stage)
        mma_compute_dQ_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.mma_compute_dQ_stage)
        compute_mma_P_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.compute_mma_P_stage)
        compute_mma_dS_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.compute_mma_dS_stage)
        load_compute_LSE_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.load_compute_LSE_stage)
        load_compute_sum_OdO_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.load_compute_sum_OdO_stage)
        compute_tmastore_dQ_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.compute_tmastore_dQ_stage)

        tmem_load_atom = cute.make_copy_atom(tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(2)), self.acc_dtype)
        tStS = tStS[(None, None), 0, 0]
        tdPtdP = tdPtdP[(None, None), 0, 0]

        cS = cute.make_identity_tensor(cute.select(self.QK_mma_tiler, mode=[0, 1]))
        cdP = cute.make_identity_tensor(cute.select(self.dOV_mma_tiler, mode=[0, 1]))
        tiled_t2r_S = tcgen05.make_tmem_copy(tmem_load_atom, tStS)
        tiled_t2r_dP = tcgen05.make_tmem_copy(tmem_load_atom, tdPtdP)
        thr_t2r_S = tiled_t2r_S.get_slice(tidx % 128)
        thr_t2r_dP = tiled_t2r_dP.get_slice(tidx % 128)

        tTR_cS = thr_t2r_S.partition_D(cS)
        tTR_sS = thr_t2r_S.partition_D(sP_store[None, None, 0])
        tTR_rS = cute.make_rmem_tensor(tTR_sS.shape, self.acc_dtype)
        tTR_tS = thr_t2r_S.partition_S(tStS)

        tTR_cdP = thr_t2r_dP.partition_D(cdP)
        tTR_sdP = thr_t2r_dP.partition_D(sdS_store[None, None, 0])
        tTR_rdP = cute.make_rmem_tensor(tTR_sdP.shape, self.acc_dtype)
        tTR_tdP = thr_t2r_dP.partition_S(tdPtdP)

        load_compute_LSE_pipeline.consumer_wait(load_compute_LSE_consumer_state)
        load_compute_sum_OdO_pipeline.consumer_wait(load_compute_sum_OdO_consumer_state)

        log2_e = Float32(math.log2(math.e))
        softmax_scale_log2_e = scale_softmax * log2_e
        softmax_head_mode = 1

        tile_index = tile_count - 1
        while tile_index >= 0:
            mma_compute_S_pipeline.consumer_wait(mma_compute_S_consumer_state)
            compute_mma_P_pipeline.producer_acquire(compute_mma_P_producer_state)

            cute.copy(tiled_t2r_S, tTR_tS, tTR_rS)
            valid_bits = self._load_topk_valid_word(sValid, cute.get(tTR_cS[0], mode=[0]))

            for i in cutlass.range(0, cute.size(tTR_rS), 2, unroll_full=True):
                lse = (
                    sLSE[cute.get(tTR_cS[i], mode=[softmax_head_mode]), load_compute_LSE_consumer_state.index],
                    sLSE[cute.get(tTR_cS[i + 1], mode=[softmax_head_mode]), load_compute_LSE_consumer_state.index],
                )
                tTR_rS[i], tTR_rS[i + 1] = cute.arch.fma_packed_f32x2(
                    (tTR_rS[i], tTR_rS[i + 1]),
                    (softmax_scale_log2_e, softmax_scale_log2_e),
                    lse,
                )
                row_is_valid = self._topk_row_is_valid(valid_bits, cute.get(tTR_cS[i], mode=[0]))
                tTR_rS[i] = cute.math.exp2(tTR_rS[i], fastmath=True)
                tTR_rS[i + 1] = cute.math.exp2(tTR_rS[i + 1], fastmath=True)
                tTR_rS[i] = self._select_valid_probability(tTR_rS[i], row_is_valid)
                tTR_rS[i + 1] = self._select_valid_probability(tTR_rS[i + 1], row_is_valid)

            tTR_rS_f16 = self.quantize(tTR_rS, 1)
            cute.arch.fence_view_async_tmem_load()
            self.compute_sync_barrier.arrive_and_wait()

            for i in cutlass.range_constexpr(cute.size(tTR_rS_f16)):
                sP[(cute.get(tTR_cS[i], mode=[0]), cute.get(tTR_cS[i], mode=[1])), 0, 0, 0] = tTR_rS_f16[i]

            cute.arch.fence_proxy("async.shared", space="cta")
            compute_mma_P_pipeline.producer_commit(compute_mma_P_producer_state)
            compute_mma_P_producer_state.advance()
            mma_compute_S_pipeline.consumer_release(mma_compute_S_consumer_state)
            mma_compute_S_consumer_state.advance()

            mma_compute_dP_pipeline.consumer_wait(mma_compute_dP_consumer_state)
            compute_mma_dS_pipeline.producer_acquire(compute_mma_dS_producer_state)

            cute.copy(tiled_t2r_dP, tTR_tdP, tTR_rdP)
            for i in cutlass.range(0, cute.size(tTR_rdP), 2, unroll_full=True):
                tTR_rdP[i], tTR_rdP[i + 1] = cute.arch.add_packed_f32x2(
                    (tTR_rdP[i], tTR_rdP[i + 1]),
                    (
                        sSum_OdO[cute.get(tTR_cdP[i], mode=[softmax_head_mode]), load_compute_sum_OdO_consumer_state.index],
                        sSum_OdO[cute.get(tTR_cdP[i + 1], mode=[softmax_head_mode]), load_compute_sum_OdO_consumer_state.index],
                    ),
                )
                tTR_rdP[i], tTR_rdP[i + 1] = cute.arch.mul_packed_f32x2((tTR_rdP[i], tTR_rdP[i + 1]), (tTR_rS[i], tTR_rS[i + 1]))

            tTR_rdP_f16 = self.quantize(tTR_rdP, 1, scale_softmax)
            cute.arch.fence_view_async_tmem_load()
            self.compute_sync_barrier.arrive_and_wait()

            mma_compute_dP_pipeline.consumer_release(mma_compute_dP_consumer_state)
            mma_compute_dP_consumer_state.advance()

            for i in cutlass.range_constexpr(cute.size(tTR_rdP_f16)):
                sdS[(cute.get(tTR_cdP[i], mode=[0]), cute.get(tTR_cdP[i], mode=[1])), 0, 0, 0] = tTR_rdP_f16[i]

            cute.arch.fence_proxy("async.shared", space="cta")
            compute_mma_dS_pipeline.producer_commit(compute_mma_dS_producer_state)
            compute_mma_dS_producer_state.advance()

            tile_index -= 1

        load_compute_LSE_pipeline.consumer_release(load_compute_LSE_consumer_state)
        load_compute_sum_OdO_pipeline.consumer_release(load_compute_sum_OdO_consumer_state)

        tdQtdQ0 = tdQtdQ0[(None, None), 0, 0]
        tdQtdQ1 = tdQtdQ1[(None, None), 0, 0]
        gdQ = cute.local_tile(tma_tensor_dQ, cute.select(self.KdS_mma_tiler, mode=[0, 1]), (None, None, (token_idx, batch_idx)))
        gdQ0 = gdQ[None, None, 0, head_block_idx]
        gdQ1 = gdQ[None, None, 1, head_block_idx]
        sdQ_slice = sdQ[None, None, mma_compute_dQ_consumer_state.index]

        tdQsdQ0, tdQgdQ0_mkl = cpasync.tma_partition(
            tma_atom_dQ, 0, cute.make_layout(1), cute.group_modes(sdQ_slice, 0, 2), cute.group_modes(gdQ0, 0, 2)
        )
        tdQsdQ1, tdQgdQ1_mkl = cpasync.tma_partition(
            tma_atom_dQ, 0, cute.make_layout(1), cute.group_modes(sdQ_slice, 0, 2), cute.group_modes(gdQ1, 0, 2)
        )

        dp_idx = tidx % 128
        mma_compute_dQ_pipeline.consumer_wait(mma_compute_dQ_consumer_state)

        if warp_idx == self.compute_warp_id[0]:
            compute_tmastore_dQ_pipeline.producer_acquire()
        self.compute_sync_barrier.arrive_and_wait()
        self.store_dQ(tma_atom_dQ, sdQ_slice, tdQsdQ0, tdQgdQ0_mkl, tdQtdQ0, dp_idx, warp_idx)
        if warp_idx == self.compute_warp_id[0]:
            compute_tmastore_dQ_pipeline.producer_commit()
        self.compute_sync_barrier.arrive_and_wait()
        compute_tmastore_dQ_producer_state.advance()

        if warp_idx == self.compute_warp_id[0]:
            compute_tmastore_dQ_pipeline.producer_acquire()
        self.compute_sync_barrier.arrive_and_wait()
        self.store_dQ(tma_atom_dQ, sdQ_slice, tdQsdQ1, tdQgdQ1_mkl, tdQtdQ1, dp_idx, warp_idx)
        if warp_idx == self.compute_warp_id[0]:
            compute_tmastore_dQ_pipeline.producer_commit()
        self.compute_sync_barrier.arrive_and_wait()
        compute_tmastore_dQ_producer_state.advance()

        mma_compute_dQ_pipeline.consumer_release(mma_compute_dQ_consumer_state)
        mma_compute_dQ_consumer_state.advance()
        compute_tmastore_dQ_pipeline.producer_tail()

    @cute.jit
    def reduce_dKV(
        self,
        tdKVtdKV: Tuple,
        mdKV_acc: cute.Tensor,
        mTopkIdxs: cute.Tensor,
        max_seqlen_kv: Int32,
        tile_count: Int32,
        topk: Int32,
        mma_reduce_dKV_pipeline,
    ):
        tdKVtdKV0, tdKVtdKV1 = tdKVtdKV

        tidx, _, _ = cute.arch.thread_idx()
        token_idx, _, batch_idx = cute.arch.block_idx()
        tidx_in_wg = tidx - self.reduce_warp_id[0] * self.threads_per_warp
        dp_idx = tidx_in_wg % 128
        wg_idx = tidx_in_wg // (4 * self.threads_per_warp)
        num_warp_groups = self.num_reduce_warps // 4

        tdKVtdKV0 = tdKVtdKV0[(None, None), 0, 0]
        tdKVtdKV1 = tdKVtdKV1[(None, None), 0, 0]

        tmem_load_atom = cute.make_copy_atom(tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(4)), self.acc_dtype)
        cdKV = cute.make_identity_tensor((self.dOP_mma_tiler[0], self.dOP_mma_tiler[1]))
        tiled_t2r_dKV = tcgen05.make_tmem_copy(tmem_load_atom, tdKVtdKV0)
        thr_t2r_dKV = tiled_t2r_dKV.get_slice(dp_idx)
        tTR_cdKV = self.split_wg(thr_t2r_dKV.partition_D(cdKV), num_warp_groups, wg_idx)

        mma_reduce_dKV_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.mma_reduce_dKV_stage)
        rTopkIdx = cute.make_rmem_tensor((self.reduce_rows_per_thread,), cutlass.Int32)

        tile_index = tile_count - 1
        while tile_index >= 0:
            for i in cutlass.range_constexpr(self.reduce_rows_per_thread):
                row_in_half = i % 8
                coord_base = row_in_half * 2 - row_in_half % 2 + (i // 8) * 32
                local_row_idx = cute.get(tTR_cdKV[coord_base], mode=[1])
                global_row_idx = tile_index * self.block_tile + local_row_idx
                if global_row_idx < topk and global_row_idx < self.max_topk:
                    topk_idx = mTopkIdxs[global_row_idx, (token_idx, batch_idx)]
                    rTopkIdx[i] = topk_idx if topk_idx >= 0 and topk_idx < max_seqlen_kv else Int32(-1)
                else:
                    rTopkIdx[i] = Int32(-1)

            # Stage A: dV0 (sub_tile 0) & dV1 (sub_tile 1)
            mma_reduce_dKV_pipeline.consumer_wait(mma_reduce_dKV_consumer_state)
            rdV0 = self.t2r_dKV_half(tdKVtdKV0, 0)
            cute.arch.fence_view_async_tmem_load()
            self.reduce_dKV_half_from_reg(mdKV_acc, rdV0, rTopkIdx, 0, 0)
            rdV0 = self.t2r_dKV_half(tdKVtdKV0, 1)
            cute.arch.fence_view_async_tmem_load()
            self.reduce_dKV_half_from_reg(mdKV_acc, rdV0, rTopkIdx, 0, 8)
            rdV1 = self.t2r_dKV_half(tdKVtdKV1, 0)
            cute.arch.fence_view_async_tmem_load()
            self.reduce_dKV_half_from_reg(mdKV_acc, rdV1, rTopkIdx, 1, 0)
            rdV1 = self.t2r_dKV_half(tdKVtdKV1, 1)
            cute.arch.fence_view_async_tmem_load()
            mma_reduce_dKV_pipeline.consumer_release(mma_reduce_dKV_consumer_state)
            mma_reduce_dKV_consumer_state.advance()
            self.reduce_dKV_half_from_reg(mdKV_acc, rdV1, rTopkIdx, 1, 8)

            # Stage B: dK0 (sub_tile 2) & dK1 (sub_tile 3)
            mma_reduce_dKV_pipeline.consumer_wait(mma_reduce_dKV_consumer_state)
            rdK0 = self.t2r_dKV_half(tdKVtdKV0, 0)
            cute.arch.fence_view_async_tmem_load()
            self.reduce_dKV_half_from_reg(mdKV_acc, rdK0, rTopkIdx, 2, 0)
            rdK0 = self.t2r_dKV_half(tdKVtdKV0, 1)
            cute.arch.fence_view_async_tmem_load()
            self.reduce_dKV_half_from_reg(mdKV_acc, rdK0, rTopkIdx, 2, 8)
            rdK1 = self.t2r_dKV_half(tdKVtdKV1, 0)
            cute.arch.fence_view_async_tmem_load()
            self.reduce_dKV_half_from_reg(mdKV_acc, rdK1, rTopkIdx, 3, 0)
            rdK1 = self.t2r_dKV_half(tdKVtdKV1, 1)
            cute.arch.fence_view_async_tmem_load()
            mma_reduce_dKV_pipeline.consumer_release(mma_reduce_dKV_consumer_state)
            mma_reduce_dKV_consumer_state.advance()
            self.reduce_dKV_half_from_reg(mdKV_acc, rdK1, rTopkIdx, 3, 8)

            tile_index -= 1

    @cute.jit
    def t2r_dKV_half(self, tdKVtdKV: cute.Tensor, row_half: int):
        tidx, _, _ = cute.arch.thread_idx()
        tidx_in_wg = tidx - self.reduce_warp_id[0] * self.threads_per_warp
        dp_idx = tidx_in_wg % 128
        wg_idx = tidx_in_wg // (4 * self.threads_per_warp)
        num_warp_groups = self.num_reduce_warps // 4

        tmem_load_atom = cute.make_copy_atom(tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(4)), self.acc_dtype)
        tiled_t2r_dKV = tcgen05.make_tmem_copy(tmem_load_atom, tdKVtdKV)
        thr_t2r_dKV = tiled_t2r_dKV.get_slice(dp_idx)

        cdKV = cute.make_identity_tensor((self.dOP_mma_tiler[0], self.dOP_mma_tiler[1]))
        tTR_cdKV = self.split_wg(thr_t2r_dKV.partition_D(cdKV), num_warp_groups, wg_idx)[None, None, row_half]
        tTR_rdKV = cute.make_rmem_tensor(tTR_cdKV.shape, self.acc_dtype)
        tTR_tdKV = self.split_wg(thr_t2r_dKV.partition_S(tdKVtdKV), num_warp_groups, wg_idx)[None, None, row_half]

        cute.copy(tiled_t2r_dKV, tTR_tdKV, tTR_rdKV)
        return tTR_rdKV

    @cute.jit
    def reduce_dKV_half_from_reg(
        self,
        dKV_acc: cute.Tensor,
        tTR_rdKV: cute.Tensor,
        rTopkIdx: cute.Tensor,
        sub_tile_idx: int,
        row_begin: int,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        _, _, batch_idx = cute.arch.block_idx()
        tidx_in_wg = tidx - self.reduce_warp_id[0] * self.threads_per_warp
        dp_idx = tidx_in_wg % 128

        for row_offset in cutlass.range_constexpr(8):
            coord_base = row_offset * 2 - row_offset % 2
            rdKV_frg = cute.make_rmem_tensor((4,), self.acc_dtype)
            rdKV_frg[0] = tTR_rdKV[coord_base]
            rdKV_frg[1] = tTR_rdKV[coord_base + 2]
            rdKV_frg[2] = tTR_rdKV[coord_base + 16]
            rdKV_frg[3] = tTR_rdKV[coord_base + 18]

            topk_idx = rTopkIdx[row_begin + row_offset]
            if topk_idx >= 0:
                dKV_row = dKV_acc[None, topk_idx, (0, batch_idx)]
                tile_dKV_row = cute.flat_divide(dKV_row, (128,))[None, sub_tile_idx]
                cur_dKV_frg = cute.flat_divide(tile_dKV_row, (4,))[None, dp_idx // 4]
                cute.arch.atomic_add(
                    cur_dKV_frg.iterator.llvm_ptr,
                    rdKV_frg.load(),
                    sem="relaxed",
                    scope="gpu",
                )

    @cute.jit
    def store_dQ(
        self,
        tma_atom_dQ: cute.CopyAtom,
        sdQ: cute.Tensor,
        tdQsdQ: cute.Tensor,
        tdQgdQ_mkl: cute.Tensor,
        tdQtdQ: cute.Tensor,
        dp_idx: Int32,
        warp_idx: Int32,
    ):
        tmem_load_atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(2)), self.acc_dtype)
        cdQ = cute.make_identity_tensor(cute.select(self.KdS_mma_tiler, mode=[0, 1]))
        tiled_t2r_dQ = tcgen05.make_tmem_copy(tmem_load_atom, tdQtdQ)
        thr_t2r_dQ = tiled_t2r_dQ.get_slice(dp_idx)

        tTR_cdQ = thr_t2r_dQ.partition_D(cdQ)
        tTR_rdQ = cute.make_rmem_tensor(tTR_cdQ.shape, self.acc_dtype)
        tTR_tdQ = thr_t2r_dQ.partition_S(tdQtdQ)

        cute.copy(tiled_t2r_dQ, tTR_tdQ, tTR_rdQ)
        tRS_rdQ = self.quantize(tTR_rdQ, 1)
        cute.arch.fence_view_async_tmem_load()

        thread_layout = cute.make_ordered_layout((128, 16), (0, 1))
        sdQ_slice_tmp = cute.composition(sdQ, thread_layout)
        sdQ_slice = cute.composition(sdQ_slice_tmp[dp_idx, None], cute.make_layout(tTR_cdQ.shape))
        cute.autovec_copy(tRS_rdQ, sdQ_slice)

        self.compute_sync_barrier.arrive_and_wait()
        cute.arch.fence_proxy("async.shared", space="cta")
        self.compute_sync_barrier.arrive_and_wait()

        if warp_idx == self.compute_warp_id[0]:
            cute.copy(tma_atom_dQ, tdQsdQ, tdQgdQ_mkl)

    @cute.jit
    def quantize(
        self,
        input: cute.Tensor,
        frg_cnt: Int32,
        softmax_scale: Optional[Float32] = None,
    ):
        output = cute.make_rmem_tensor(input.shape, self.element_dtype)
        frg_tile = cute.size(input) // frg_cnt
        t_frg = cute.logical_divide(input, cute.make_layout(frg_cnt))
        output_frg = cute.make_tensor(output.iterator, t_frg.layout)
        for i in cutlass.range(frg_tile, unroll_full=True):
            frg_vec = t_frg[None, i].load()
            if cutlass.const_expr(softmax_scale is not None):
                frg_vec = frg_vec * softmax_scale
            output_frg[None, i].store(frg_vec.to(self.element_dtype))
        return output

    def split_wg(self, t: cute.Tensor, num_warp_groups: int, wg_idx: int):
        ret = None
        if cutlass.const_expr(cute.rank(t.layout) == 4):
            p = cute.composition(t, cute.make_layout((t.shape[0], t.shape[1], t.shape[2], (cute.size(t, mode=[3]) // num_warp_groups, num_warp_groups))))
            ret = p[None, None, None, (None, wg_idx)]
        if cutlass.const_expr(cute.rank(t.layout) == 3):
            p = cute.composition(t, cute.make_layout((t.shape[0], t.shape[1], (cute.size(t, mode=[2]) // num_warp_groups, num_warp_groups))))
            ret = p[None, None, (None, wg_idx)]
        if cutlass.const_expr(cute.rank(t.layout) == 2):
            p = cute.composition(t, cute.make_layout((t.shape[0], (cute.size(t, mode=[1]) // num_warp_groups, num_warp_groups))))
            ret = p[None, (None, wg_idx)]
        if cutlass.const_expr(cute.rank(t.layout) == 1):
            p = cute.composition(t, cute.make_layout((t.shape[0] // num_warp_groups, num_warp_groups)))
            ret = p[None, wg_idx]
        return ret

    @cute.jit
    def get_tmem_tensor(
        self,
        QK_tiled_mma: cute.TiledMma,
        dOV_tiled_mma: cute.TiledMma,
        QdS_tiled_mma: cute.TiledMma,
        KdS_tiled_mma: cute.TiledMma,
        tmem_ptr_base: cute.Pointer,
    ):
        tStS = QK_tiled_mma.make_fragment_C(QK_tiled_mma.partition_shape_C(cute.select(self.QK_mma_tiler, mode=[0, 1])))
        tStS = cute.make_tensor(tmem_ptr_base + self.tmem_S_offset, tStS.layout)

        tdPtdP = dOV_tiled_mma.make_fragment_C(dOV_tiled_mma.partition_shape_C(cute.select(self.dOV_mma_tiler, mode=[0, 1])))
        tdPtdP = cute.make_tensor(tmem_ptr_base + self.tmem_dP_offset, tdPtdP.layout)

        tdKV_base = QdS_tiled_mma.make_fragment_C(QdS_tiled_mma.partition_shape_C(cute.select(self.QdS_mma_tiler, mode=[0, 1])))
        tdKVtdKV0 = cute.make_tensor(tmem_ptr_base + self.tmem_dKV0_offset, tdKV_base.layout)
        tdKVtdKV1 = cute.make_tensor(tmem_ptr_base + self.tmem_dKV1_offset, tdKV_base.layout)

        tdQ_base = KdS_tiled_mma.make_fragment_C(KdS_tiled_mma.partition_shape_C(cute.select(self.KdS_mma_tiler, mode=[0, 1])))
        tdQtdQ0 = cute.make_tensor(tmem_ptr_base + self.tmem_dQ0_offset, tdQ_base.layout)
        tdQtdQ1 = cute.make_tensor(tmem_ptr_base + self.tmem_dQ1_offset, tdQ_base.layout)

        return tStS, tdPtdP, tdKVtdKV0, tdKVtdKV1, tdQtdQ0, tdQtdQ1

    def make_and_init_load_mma_QdO_pipeline(self, mbar_ptr):
        return pipeline.PipelineTmaUmma.create(
            barrier_storage=mbar_ptr,
            num_stages=self.load_mma_QdO_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.tma_copy_QdO_bytes,
            defer_sync=True,
        )

    def make_and_init_load_mma_K_pipeline(self, mbar_ptr):
        return pipeline.PipelineAsyncUmma.create(
            barrier_storage=mbar_ptr,
            num_stages=self.load_mma_K_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_warp * self.num_load_KV_warps),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            defer_sync=True,
        )

    def make_and_init_load_compute_LSE_pipeline(self, mbar_ptr):
        return pipeline.PipelineCpAsync.create(
            barrier_storage=mbar_ptr,
            num_stages=self.load_compute_LSE_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_warp),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_warp * self.num_compute_warps),
            defer_sync=True,
        )

    def make_and_init_load_compute_sum_OdO_pipeline(self, mbar_ptr):
        return pipeline.PipelineCpAsync.create(
            barrier_storage=mbar_ptr,
            num_stages=self.load_compute_sum_OdO_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_warp),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_warp * self.num_compute_warps),
            defer_sync=True,
        )

    def make_and_init_mma_compute_S_pipeline(self, mbar_ptr):
        return pipeline.PipelineUmmaAsync.create(
            barrier_storage=mbar_ptr,
            num_stages=self.mma_compute_S_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_warp * self.num_compute_warps),
            defer_sync=True,
        )

    def make_and_init_mma_compute_dP_pipeline(self, mbar_ptr):
        return pipeline.PipelineUmmaAsync.create(
            barrier_storage=mbar_ptr,
            num_stages=self.mma_compute_dP_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_warp * self.num_compute_warps),
            defer_sync=True,
        )

    def make_and_init_mma_compute_dQ_pipeline(self, mbar_ptr):
        return pipeline.PipelineUmmaAsync.create(
            barrier_storage=mbar_ptr,
            num_stages=self.mma_compute_dQ_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_warp * self.num_compute_warps),
            defer_sync=True,
        )

    def make_and_init_compute_mma_P_pipeline(self, mbar_ptr):
        return pipeline.PipelineAsyncUmma.create(
            barrier_storage=mbar_ptr,
            num_stages=self.compute_mma_P_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.num_compute_warps * self.threads_per_warp),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            defer_sync=True,
        )

    def make_and_init_compute_mma_dS_pipeline(self, mbar_ptr):
        return pipeline.PipelineAsyncUmma.create(
            barrier_storage=mbar_ptr,
            num_stages=self.compute_mma_dS_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.num_compute_warps * self.threads_per_warp),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            defer_sync=True,
        )

    def make_and_init_mma_reduce_dKV_pipeline(self, mbar_ptr):
        return pipeline.PipelineUmmaAsync.create(
            barrier_storage=mbar_ptr,
            num_stages=self.mma_reduce_dKV_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_warp * self.num_reduce_warps),
            defer_sync=True,
        )

    def make_and_init_compute_tmastore_dQ_pipeline(self):
        return pipeline.PipelineTmaStore.create(
            num_stages=self.compute_tmastore_dQ_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.num_compute_warps * self.threads_per_warp),
        )


# ---------------------------------------------------------------------------
# SM100 v2 Split-Pass QSA D=256 Backward Kernels (KV-Outer dKV + Deterministic dQ)
# ---------------------------------------------------------------------------
# Architectural root cause (proven by B200 NCU + hardware microbenchmarks):
#   A 1-query-per-CTA backward kernel issues 512 FP32 global atomicAdds per (q, kv)
#   pair, hitting Blackwell's L2/HBM red.v4.f32 ceiling (~6.7 TB/s in L2, ~3.1 TB/s
#   at 262K). Splitting into:
#     1. Deterministic Query-Outer dQ (QsaBwdDqDenseTileSm100 when block-dense,
#        QsaBwdDqSparseSm100 when ultra-sparse, GPU-predicated with zero host sync):
#        zero cross-CTA atomics and strict ascending tile order -> dq_diff_bits == 0.
#     2. K-Split Sub-Tile Pipelined KV-Outer dKV (QsaBwdDkvKvOuterSm100):
#        accumulates full FP32 dK/dV in TMEM across all attending queries per 64-token
#        KV block, cutting FP32 global atomics by 128x-171x while keeping Q+dO L2-resident
#        per Q-head (>94% L2 hit rate, >70% SM compute SOL, STACK:0).
# All pointer offsets widen row indices via Int64 for safe >2^31-element 512K addressing.


class QsaBwdLseOdOSm100:
    """Compute head-major packed [Hq, S, 2] Float32 (scaled_lse, -sum(O*dO)) in one fused pass."""

    arch = 100

    def __init__(
        self,
        element_dtype: Type[cutlass.Numeric] = cutlass.BFloat16,
        num_q_heads: int = 24,
    ):
        self.element_dtype = element_dtype
        self.num_q_heads = int(num_q_heads)
        self.q_row_stride = self.num_q_heads * 256

    @cute.jit
    def __call__(
        self,
        seqlen: Int32,
        mO: cute.Tensor,
        mdO: cute.Tensor,
        mLse: cute.Tensor,
        mLseOdO: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(seqlen, mO, mdO, mLse, mLseOdO).launch(
            grid=(seqlen, 1, 1),
            block=(self.num_q_heads * 32, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        seqlen: Int32,
        mO: cute.Tensor,
        mdO: cute.Tensor,
        mLse: cute.Tensor,
        mLseOdO: cute.Tensor,
    ):
        q_idx, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        if q_idx >= seqlen:
            cute.arch.nvvm.exit()

        qh = tidx >> Int32(5)
        lane = tidx & Int32(31)
        q_stride_i64 = Int64(6144) if cutlass.const_expr(self.num_q_heads == 24) else Int64(self.q_row_stride)
        row_off = Int64(q_idx) * q_stride_i64 + Int64(qh) * Int64(256)
        gO_row = cute.make_tensor((mO.iterator + row_off).align(16), cute.make_layout((256,)))
        gdO_row = cute.make_tensor((mdO.iterator + row_off).align(16), cute.make_layout((256,)))
        gO8 = cute.flat_divide(gO_row, (8,))
        gdO8 = cute.flat_divide(gdO_row, (8,))

        rO = cute.make_rmem_tensor((8,), self.element_dtype)
        rdO = cute.make_rmem_tensor((8,), self.element_dtype)
        cute.autovec_copy(gO8[None, lane], rO)
        cute.autovec_copy(gdO8[None, lane], rdO)

        acc = Float32(0.0)
        for k in cutlass.range_constexpr(8):
            acc += Float32(rO[k]) * Float32(rdO[k])
        for off in (16, 8, 4, 2, 1):
            acc += cute.arch.shuffle_sync_bfly(acc, offset=off, mask=-1, mask_and_clamp=31)

        if lane == Int32(0):
            lse_off = Int64(q_idx) * Int64(self.num_q_heads) + Int64(qh)
            lse_v = cute.make_tensor(mLse.iterator + lse_off, cute.make_layout((1,)))[0]
            is_fin = (lse_v > Float32(-1e30)) and (lse_v < Float32(1e30))
            slse = (-lse_v * Float32(1.4426950408889634)) if is_fin else Float32(float("-inf"))
            dst_off = (Int64(qh) * Int64(seqlen) + Int64(q_idx)) * Int64(2)
            dst_t = cute.make_tensor(mLseOdO.iterator + dst_off, cute.make_layout((2,)))
            dst_t[0] = slse
            dst_t[1] = -acc


class QsaBwdPackBatchRoutesSm100:
    """Fuse B > 1 batch items into packed [B*S, K] routes with +b*S offset and per-row validity."""

    arch = 100

    @cute.jit
    def __call__(
        self,
        total_rows: Int32,
        seq_per_batch: Int32,
        topk_stride: Int32,
        mRoutesIn: cute.Tensor,
        mCountsIn: cute.Tensor,
        mRoutesOut: cute.Tensor,
        stream: cuda.CUstream,
    ):
        grid_x = (total_rows + Int32(3)) // Int32(4)
        self.kernel(total_rows, seq_per_batch, topk_stride, mRoutesIn, mCountsIn, mRoutesOut).launch(
            grid=(grid_x, 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        total_rows: Int32,
        seq_per_batch: Int32,
        topk_stride: Int32,
        mRoutesIn: cute.Tensor,
        mCountsIn: cute.Tensor,
        mRoutesOut: cute.Tensor,
    ):
        bx, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        w = tidx >> Int32(5)
        lane = tidx & Int32(31)
        row = bx * Int32(4) + w
        if row >= total_rows:
            cute.arch.nvvm.exit()

        b_idx = row // seq_per_batch
        base_off = b_idx * seq_per_batch
        n_valid = mCountsIn[row]
        row_ptr_off = Int64(row) * Int64(topk_stride)
        r_in = cute.make_tensor(mRoutesIn.iterator + row_ptr_off, cute.make_layout((topk_stride,)))
        r_out = cute.make_tensor(mRoutesOut.iterator + row_ptr_off, cute.make_layout((topk_stride,)))

        j = lane
        while j < topk_stride:
            out_v = Int32(-1)
            if j < n_valid:
                kv = r_in[j]
                if kv >= Int32(0) and kv < seq_per_batch:
                    out_v = kv + base_off
            r_out[j] = out_v
            j += Int32(32)


class QsaBwdQOuterCsrBuilderSm100:
    """Zero-host-sync coalesced Q-outer block-sparse CSR builder with strict ascending KV tiles."""

    arch = 100
    MAX_TILES_PER_QB = 160

    def __init__(self, max_kv_blks: int = 2048):
        if max_kv_blks not in (2048, 8192):
            raise ValueError(f"Unsupported max_kv_blks={max_kv_blks}")
        self.max_kv_blks = int(max_kv_blks)
        self.threads = 256

    @cute.jit
    def __call__(
        self,
        seqlen: Int32,
        topk_stride: Int32,
        num_qb: Int32,
        num_kv_blks: Int32,
        is_scatter: Int32,
        mRoutes: cute.Tensor,
        mCounts: cute.Tensor,
        mQbDeg: cute.Tensor,
        mQbOffs: cute.Tensor,
        mUseDense: cute.Tensor,
        mTileKvb: cute.Tensor,
        mMasks: cute.Tensor,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class SharedStorage:
            kvb_map: cute.struct.Align[cute.struct.MemRange[Int32, self.max_kv_blks], 16]
            warp_masks: cute.struct.Align[cute.struct.MemRange[Uint32, 8 * self.MAX_TILES_PER_QB * 2], 16]
            tile_cnt: cute.struct.Align[cute.struct.MemRange[Int32, 1], 16]

        self.shared_storage = SharedStorage
        grid_y = Int32(4) if is_scatter != Int32(0) else Int32(1)
        self.kernel(
            seqlen, topk_stride, num_qb, num_kv_blks, is_scatter,
            mRoutes, mCounts, mQbDeg, mQbOffs, mUseDense, mTileKvb, mMasks,
        ).launch(
            grid=(num_qb, grid_y, 1),
            block=(self.threads, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        seqlen: Int32,
        topk_stride: Int32,
        num_qb: Int32,
        num_kv_blks: Int32,
        is_scatter: Int32,
        mRoutes: cute.Tensor,
        mCounts: cute.Tensor,
        mQbDeg: cute.Tensor,
        mQbOffs: cute.Tensor,
        mUseDense: cute.Tensor,
        mTileKvb: cute.Tensor,
        mMasks: cute.Tensor,
    ):
        if is_scatter != Int32(0):
            if mUseDense[0] == Int32(0):
                cute.arch.nvvm.exit()

        qb, sub_id, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp_id = tidx >> Int32(5)
        lane = tidx & Int32(31)
        q_base = qb * Int32(128)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sMap = storage.kvb_map.get_tensor(cute.make_layout((self.max_kv_blks,)))
        sWMask = storage.warp_masks.get_tensor(
            cute.make_layout((8, self.MAX_TILES_PER_QB * 2), stride=(self.MAX_TILES_PER_QB * 2, 1))
        )
        sCnt = storage.tile_cnt.get_tensor(cute.make_layout((1,)))

        i = tidx
        while i < num_kv_blks:
            sMap[i] = Int32(0)
            i += Int32(self.threads)
        cute.arch.barrier()

        # Coalesced warp-per-query scan across all 128 queries of this Q-block.
        for q_it in cutlass.range_constexpr(16):
            ql = warp_id + Int32(q_it * 8)
            q_abs = q_base + ql
            if q_abs < seqlen:
                n_val = mCounts[q_abs]
                r_row = cute.make_tensor(
                    mRoutes.iterator + Int64(q_abs) * Int64(topk_stride),
                    cute.make_layout((topk_stride,)),
                )
                j = lane
                while j < n_val:
                    kv = r_row[j]
                    if kv >= Int32(0) and kv < seqlen:
                        sMap[kv >> Int32(6)] = Int32(1)
                    j += Int32(32)
        cute.arch.barrier()

        if is_scatter == Int32(0):
            local_cnt = Int32(0)
            b = tidx
            while b < num_kv_blks:
                local_cnt += sMap[b]
                b += Int32(self.threads)
            for off in (16, 8, 4, 2, 1):
                local_cnt += cute.arch.shuffle_sync_bfly(local_cnt, offset=off, mask=-1, mask_and_clamp=31)
            if tidx == Int32(0):
                sCnt[0] = Int32(0)
            cute.arch.barrier()
            if lane == Int32(0):
                cute.arch.atomic_add(sCnt.iterator.llvm_ptr, local_cnt)
            cute.arch.barrier()
            if tidx == Int32(0):
                c = sCnt[0]
                if c <= Int32(self.MAX_TILES_PER_QB):
                    mQbDeg[qb] = c
                else:
                    mQbDeg[qb] = Int32(0)
                    mUseDense[0] = Int32(0)
            cute.arch.nvvm.exit()

        # Pass 2: assign strict ascending tile index (0..deg-1); sub_id==0 writes mTileKvb.
        t_begin = mQbOffs[qb]
        if tidx == Int32(0):
            cnt = Int32(0)
            b = Int32(0)
            while b < num_kv_blks:
                if sMap[b] != Int32(0):
                    sMap[b] = cnt
                    if sub_id == Int32(0):
                        mTileKvb[t_begin + cnt] = b
                    cnt += Int32(1)
                else:
                    sMap[b] = Int32(-1)
                b += Int32(1)
            sCnt[0] = cnt
        cute.arch.barrier()

        n_tiles = sCnt[0]
        n_words = n_tiles * Int32(2)
        # Each of the 4 sub-CTAs processes 32 disjoint queries (4 queries per warp).
        for q_it in cutlass.range_constexpr(4):
            ql = sub_id * Int32(32) + warp_id + Int32(q_it * 8)
            q_abs = q_base + ql
            w = lane
            while w < n_words:
                sWMask[warp_id, w] = Uint32(0)
                w += Int32(32)
            cute.arch.sync_warp()
            if q_abs < seqlen:
                n_val = mCounts[q_abs]
                r_row = cute.make_tensor(
                    mRoutes.iterator + Int64(q_abs) * Int64(topk_stride),
                    cute.make_layout((topk_stride,)),
                )
                j = lane
                while j < n_val:
                    kv = r_row[j]
                    if kv >= Int32(0) and kv < seqlen:
                        ti = sMap[kv >> Int32(6)]
                        if ti >= Int32(0):
                            bit = kv & Int32(63)
                            w_idx = ti * Int32(2) + (bit >> Int32(5))
                            ptr = (sWMask.iterator + warp_id * Int32(self.MAX_TILES_PER_QB * 2) + w_idx).llvm_ptr
                            cute.arch.atomic_or(ptr, Uint32(1) << Uint32(bit & Int32(31)))
                    j += Int32(32)
            cute.arch.sync_warp()
            ti = lane
            while ti < n_tiles:
                m_off = (Int64(t_begin + ti) * Int64(128) + Int64(ql)) * Int64(2)
                m_dst = cute.make_tensor(mMasks.iterator + m_off, cute.make_layout((2,)))
                m_dst[0] = sWMask[warp_id, ti * Int32(2)]
                m_dst[1] = sWMask[warp_id, ti * Int32(2) + Int32(1)]
                ti += Int32(32)


class QsaBwdDqDenseTileSm100:
    """100% deterministic Q-outer tcgen05 block-sparse dQ (B_q=128, B_kv=64, dP-first, Rep32, ZERO atomics)."""

    arch = 100
    HEAD_DIM = 256
    BLOCK_Q = 128
    BLOCK_KV = 64

    def __init__(
        self,
        element_dtype: Type[cutlass.Numeric] = cutlass.BFloat16,
        num_load_warps: int = 8,
        num_q_heads: int = 24,
        num_kv_heads: int = 2,
    ):
        self.element_dtype = element_dtype
        self.acc_dtype = Float32
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.group_size = self.num_q_heads // self.num_kv_heads
        self.q_row_stride = self.num_q_heads * 256
        self.kv_row_stride = self.num_kv_heads * 256
        self.QK_mma_tiler = (128, 64, 256)
        self.dQ_mma_tiler = (128, 128, 64)
        self.dQ_cta_tiler = (128, 256, 64)

        self.num_compute_warps = 4
        self.num_load_warps = int(num_load_warps)
        self.compute_warp_id = (0, 1, 2, 3)
        self.load_warp_id = tuple(range(4, 4 + self.num_load_warps))
        self.mma_warp_id = 4 + self.num_load_warps
        self.threads_per_cta = (4 + self.num_load_warps + 4) * 32

        self.num_tmem_alloc_cols = 512
        self.tmem_S_off = 0
        self.tmem_dP_off = 64
        self.tmem_dQ0_off = 128
        self.tmem_dQ1_off = 256

        self.tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=5 * 32)
        self.compute_sync_barrier = pipeline.NamedBarrier(barrier_id=3, num_threads=4 * 32)
        self.tmem_dealloc_barrier = pipeline.NamedBarrier(barrier_id=5, num_threads=5 * 32)

        self.num_regs_compute = 240
        self.num_regs_load = 56
        self.num_regs_mma = 32

    @cute.jit
    def __call__(
        self,
        seqlen: Int32,
        num_qb: Int32,
        mUseDense: cute.Tensor,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mdO: cute.Tensor,
        mLseOdO: cute.Tensor,
        mQbOffs: cute.Tensor,
        mTileKvb: cute.Tensor,
        mMasks: cute.Tensor,
        mdQ: cute.Tensor,
        softmax_scale: Float32,
        stream: cuda.CUstream,
    ):
        cta_group = tcgen05.CtaGroup.ONE
        QK_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype, OperandMajorMode.K, OperandMajorMode.K,
            self.acc_dtype, cta_group, (128, 64),
        )
        dQ_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype, OperandMajorMode.K, OperandMajorMode.MN,
            self.acc_dtype, cta_group, (128, 128),
        )
        Q_smem_layout = sm100_utils.make_smem_layout_a(QK_tiled_mma, self.QK_mma_tiler, self.element_dtype, 1)
        dO_smem_layout = sm100_utils.make_smem_layout_a(QK_tiled_mma, self.QK_mma_tiler, self.element_dtype, 1)
        K_smem_layout = sm100_utils.make_smem_layout_b(QK_tiled_mma, self.QK_mma_tiler, self.element_dtype, 1)
        V_smem_layout = sm100_utils.make_smem_layout_b(QK_tiled_mma, self.QK_mma_tiler, self.element_dtype, 1)
        dS_smem_layout = sm100_utils.make_smem_layout_a(dQ_tiled_mma, self.dQ_mma_tiler, self.element_dtype, 1)
        KT_smem_layout = sm100_utils.make_smem_layout_b(dQ_tiled_mma, self.dQ_cta_tiler, self.element_dtype, 1)

        @cute.struct
        class SharedStorage:
            k_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            v_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            s_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            dp_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            ds_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            dq_done_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_holding_buf: cutlass.Int32
            sQ: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(Q_smem_layout)], 1024]
            sdO: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(dO_smem_layout)], 1024]
            sK: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(K_smem_layout)], 1024]
            sV: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(V_smem_layout)], 1024]
            sdS: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(dS_smem_layout)], 128]
            sLSE: cute.struct.Align[cute.struct.MemRange[Float32, 128], 16]
            sSumOdO: cute.struct.Align[cute.struct.MemRange[Float32, 128], 16]

        smem_bytes = SharedStorage.size_in_bytes()
        self.shared_storage = SharedStorage
        # GQA Head-Fast grid (group_size, num_qb, num_kv_heads) keeps K/V/masks L2-hot
        # across all Q heads in the same KV group; fall back if num_qb > 65535.
        head_fast = Int32(1) if num_qb <= Int32(65535) else Int32(0)
        grid_x = Int32(self.group_size) if head_fast != Int32(0) else num_qb
        grid_y = num_qb if head_fast != Int32(0) else Int32(self.num_q_heads)
        grid_z = Int32(self.num_kv_heads) if head_fast != Int32(0) else Int32(1)
        self.kernel(
            seqlen, num_qb, head_fast, mUseDense, QK_tiled_mma, dQ_tiled_mma,
            mQ, mK, mV, mdO, mLseOdO, mQbOffs, mTileKvb, mMasks, mdQ, softmax_scale,
            Q_smem_layout, dO_smem_layout, K_smem_layout, V_smem_layout, dS_smem_layout, KT_smem_layout,
        ).launch(
            grid=(grid_x, grid_y, grid_z),
            block=(self.threads_per_cta, 1, 1),
            smem=smem_bytes,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        seqlen: Int32,
        num_qb: Int32,
        head_fast: Int32,
        mUseDense: cute.Tensor,
        QK_tiled_mma: cute.TiledMma,
        dQ_tiled_mma: cute.TiledMma,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mdO: cute.Tensor,
        mLseOdO: cute.Tensor,
        mQbOffs: cute.Tensor,
        mTileKvb: cute.Tensor,
        mMasks: cute.Tensor,
        mdQ: cute.Tensor,
        softmax_scale: Float32,
        Q_smem_layout: cute.ComposedLayout,
        dO_smem_layout: cute.ComposedLayout,
        K_smem_layout: cute.ComposedLayout,
        V_smem_layout: cute.ComposedLayout,
        dS_smem_layout: cute.ComposedLayout,
        KT_smem_layout: cute.ComposedLayout,
    ):
        if mUseDense[0] == Int32(0):
            cute.arch.nvvm.exit()

        bidx, bidy, bidz = cute.arch.block_idx()
        qb = bidx
        q_head = bidy
        kv_head = q_head // Int32(self.group_size)
        if head_fast != Int32(0):
            qb = bidy
            kv_head = bidz
            q_head = kv_head * Int32(self.group_size) + bidx
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        q_base = qb * Int32(128)
        t_begin = mQbOffs[qb]
        t_end = mQbOffs[qb + Int32(1)]
        n_tiles = t_end - t_begin

        if n_tiles <= Int32(0):
            if tidx < Int32(128):
                subw = tidx >> Int32(3)
                l8 = tidx & Int32(7)
                rZ = cute.make_rmem_tensor((8,), self.element_dtype)
                rZ.fill(0.0)
                for rp in cutlass.range_constexpr(8):
                    qr = q_base + Int32(rp * 16) + subw
                    if qr < seqlen:
                        q_stride_z = Int64(6144) if cutlass.const_expr(self.num_q_heads == 24) else Int64(self.q_row_stride)
                        row_off = Int64(qr) * q_stride_z + Int64(q_head) * Int64(256)
                        g8 = cute.flat_divide(cute.make_tensor((mdQ.iterator + row_off).align(16), cute.make_layout((256,))), (8,))
                        for ks in cutlass.range_constexpr(4):
                            cute.autovec_copy(rZ, g8[None, ks * 8 + l8])
            cute.arch.nvvm.exit()

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        n_load_thr = self.num_load_warps * 32

        k_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.k_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, n_load_thr),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1), defer_sync=True,
        )
        v_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.v_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, n_load_thr),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1), defer_sync=True,
        )
        s_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.s_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128), defer_sync=True,
        )
        dp_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.dp_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128), defer_sync=True,
        )
        ds_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.ds_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1), defer_sync=True,
        )
        dq_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.dq_done_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128), defer_sync=True,
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr, barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.compute_warp_id[0],
        )
        pipeline.pipeline_init_arrive(is_relaxed=True)

        sQ = storage.sQ.get_tensor(Q_smem_layout.outer, swizzle=Q_smem_layout.inner)
        sdO = storage.sdO.get_tensor(dO_smem_layout.outer, swizzle=dO_smem_layout.inner)
        sK = storage.sK.get_tensor(K_smem_layout.outer, swizzle=K_smem_layout.inner)
        sV = storage.sV.get_tensor(V_smem_layout.outer, swizzle=V_smem_layout.inner)
        sdS = storage.sdS.get_tensor(dS_smem_layout.outer, swizzle=dS_smem_layout.inner)
        sKT = cute.make_tensor(cute.recast_ptr(sK.iterator, KT_smem_layout.inner), KT_smem_layout.outer)
        sLSE = storage.sLSE.get_tensor(cute.make_layout((128,)))
        sSumOdO = storage.sSumOdO.get_tensor(cute.make_layout((128,)))

        async_atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            self.element_dtype, num_bits_per_copy=128,
        )
        if tidx < Int32(128):
            qr_m = q_base + tidx
            if qr_m < seqlen:
                lo_off = (Int64(q_head) * Int64(seqlen) + Int64(qr_m)) * Int64(2)
                lo_t = cute.make_tensor(mLseOdO.iterator + lo_off, cute.make_layout((2,)))
                sLSE[tidx] = lo_t[0]
                sSumOdO[tidx] = lo_t[1]
            else:
                sLSE[tidx] = Float32(float("-inf"))
                sSumOdO[tidx] = Float32(0.0)
            subw = tidx >> Int32(3)
            l8 = tidx & Int32(7)
            atc = cute.make_tiled_copy_tv(async_atom, cute.make_layout((8,)), cute.make_layout((8,))).get_slice(l8)
            sQ_2d = cute.composition(sQ[(None, None), 0, (None, None), 0], cute.make_layout((128, 256)))
            for rp in cutlass.range_constexpr(8):
                r = Int32(rp * 16) + subw
                qr = q_base + r
                ts = cute.flat_divide(sQ_2d[r, None], (64,))
                if qr < seqlen:
                    q_stride_q = Int64(6144) if cutlass.const_expr(self.num_q_heads == 24) else Int64(self.q_row_stride)
                    q_off = Int64(qr) * q_stride_q + Int64(q_head) * Int64(256)
                    tg = cute.flat_divide(cute.make_tensor((mQ.iterator + q_off).align(16), cute.make_layout((256,))), (64,))
                    for g in cutlass.range_constexpr(4):
                        cute.copy(async_atom, atc.partition_S(tg[None, g]), atc.partition_D(ts[None, g]))
                else:
                    for g in cutlass.range_constexpr(4):
                        cute.flat_divide(ts[None, g], (8,))[None, l8].fill(0.0)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.fence_view_async_shared()
        elif tidx < Int32(256):
            lt = tidx - Int32(128)
            subw = lt >> Int32(3)
            l8 = lt & Int32(7)
            atc = cute.make_tiled_copy_tv(async_atom, cute.make_layout((8,)), cute.make_layout((8,))).get_slice(l8)
            sdO_2d = cute.composition(sdO[(None, None), 0, (None, None), 0], cute.make_layout((128, 256)))
            for rp in cutlass.range_constexpr(8):
                r = Int32(rp * 16) + subw
                qr = q_base + r
                ts = cute.flat_divide(sdO_2d[r, None], (64,))
                if qr < seqlen:
                    q_stride_do = Int64(6144) if cutlass.const_expr(self.num_q_heads == 24) else Int64(self.q_row_stride)
                    do_off = Int64(qr) * q_stride_do + Int64(q_head) * Int64(256)
                    tg = cute.flat_divide(cute.make_tensor((mdO.iterator + do_off).align(16), cute.make_layout((256,))), (64,))
                    for g in cutlass.range_constexpr(4):
                        cute.copy(async_atom, atc.partition_S(tg[None, g]), atc.partition_D(ts[None, g]))
                else:
                    for g in cutlass.range_constexpr(4):
                        cute.flat_divide(ts[None, g], (8,))[None, l8].fill(0.0)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.fence_view_async_shared()

        pipeline.pipeline_init_wait()
        cute.arch.barrier()

        if warp_idx == Int32(self.mma_warp_id):
            cute.arch.setmaxregister_decrease(self.num_regs_mma)
            tmem.wait_for_alloc()
            tmem_base = tmem.retrieve_ptr(self.acc_dtype)
            tS_layout = QK_tiled_mma.partition_shape_C((128, 64))
            tStS = cute.make_tensor(tmem_base + self.tmem_S_off, QK_tiled_mma.make_fragment_C(tS_layout).layout)
            tdPtdP = cute.make_tensor(tmem_base + self.tmem_dP_off, QK_tiled_mma.make_fragment_C(tS_layout).layout)
            tdQ_layout = dQ_tiled_mma.partition_shape_C((128, 128))
            tdQ0 = cute.make_tensor(tmem_base + self.tmem_dQ0_off, dQ_tiled_mma.make_fragment_C(tdQ_layout).layout)
            tdQ1 = cute.make_tensor(tmem_base + self.tmem_dQ1_off, dQ_tiled_mma.make_fragment_C(tdQ_layout).layout)

            tSrQ = QK_tiled_mma.make_fragment_A(sQ)
            tSrK = QK_tiled_mma.make_fragment_B(sK)
            tdPrdO = QK_tiled_mma.make_fragment_A(sdO)
            tdPrV = QK_tiled_mma.make_fragment_B(sV)
            tdQr_dS = dQ_tiled_mma.make_fragment_A(sdS)
            tdQr_KT = dQ_tiled_mma.make_fragment_B(sKT)
            tdQr_KT = cute.make_tensor(
                tdQr_KT.iterator,
                cute.make_layout(
                    (tdQr_KT.shape[0], 1, tdQr_KT.shape[1], tdQr_KT.shape[2], tdQr_KT.shape[3]),
                    stride=(tdQr_KT.stride[0], 0, tdQr_KT.stride[1], tdQr_KT.stride[2], tdQr_KT.stride[3]),
                ),
            )

            v_cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            k_cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            dp_ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            s_ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            ds_cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            dq_ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)

            dq_pipe.producer_acquire(dq_ps)
            ti = Int32(0)
            is_first = True
            while ti < n_tiles:
                # 1. dP FIRST -> release sV EARLY so Load warps prefetch V[ti+1] during S + Comp + dQ!
                v_pipe.consumer_wait(v_cs)
                dp_pipe.producer_acquire(dp_ps)
                QK_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for kb in cutlass.range(0, cute.size(tdPrdO, mode=[2]), unroll=4):
                    cute.gemm(QK_tiled_mma, tdPtdP, tdPrdO[None, None, kb, 0], tdPrV[None, None, kb, 0], tdPtdP)
                    QK_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                dp_pipe.producer_commit(dp_ps)
                dp_ps.advance()
                v_pipe.consumer_release(v_cs)
                v_cs.advance()

                # 2. S SECOND (K loaded in parallel with dP!)
                k_pipe.consumer_wait(k_cs)
                s_pipe.producer_acquire(s_ps)
                QK_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for kb in cutlass.range(0, cute.size(tSrQ, mode=[2]), unroll=4):
                    cute.gemm(QK_tiled_mma, tStS, tSrQ[None, None, kb, 0], tSrK[None, None, kb, 0], tStS)
                    QK_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                s_pipe.producer_commit(s_ps)
                s_ps.advance()

                # 3. dQ THIRD -> release sK & sdS
                ds_pipe.consumer_wait(ds_cs)
                dQ_tiled_mma.set(tcgen05.Field.ACCUMULATE, not is_first)
                for kb in cutlass.range(0, cute.size(tdQr_dS, mode=[2]), unroll=4):
                    cute.gemm(dQ_tiled_mma, tdQ0, tdQr_dS[None, None, kb, 0], tdQr_KT[None, None, 0, kb, 0], tdQ0)
                    dQ_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                dQ_tiled_mma.set(tcgen05.Field.ACCUMULATE, not is_first)
                for kb in cutlass.range(0, cute.size(tdQr_dS, mode=[2]), unroll=4):
                    cute.gemm(dQ_tiled_mma, tdQ1, tdQr_dS[None, None, kb, 0], tdQr_KT[None, None, 1, kb, 0], tdQ1)
                    dQ_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                k_pipe.consumer_release(k_cs)
                k_cs.advance()
                ds_pipe.consumer_release(ds_cs)
                ds_cs.advance()

                is_first = False
                ti += Int32(1)

            dq_pipe.producer_commit(dq_ps)
            dq_ps.advance()
            self.tmem_dealloc_barrier.arrive()

        elif warp_idx in self.load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_load)
            ltid = tidx - Int32(4 * 32)
            subw = ltid >> Int32(3)
            l8 = ltid & Int32(7)
            atc = cute.make_tiled_copy_tv(async_atom, cute.make_layout((8,)), cute.make_layout((8,))).get_slice(l8)
            sK_2d = cute.composition(sK[(None, None), 0, (None, None), 0], cute.make_layout((64, 256)))
            sV_2d = cute.composition(sV[(None, None), 0, (None, None), 0], cute.make_layout((64, 256)))
            rows_per_pass = self.num_load_warps * 4
            passes = 64 // rows_per_pass
            v_ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            k_ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)

            ti = Int32(0)
            while ti < n_tiles:
                kv_base = mTileKvb[t_begin + ti] * Int32(64)
                v_pipe.producer_acquire(v_ps)
                for rp in cutlass.range_constexpr(passes):
                    r = Int32(rp * rows_per_pass) + subw
                    kr = kv_base + r
                    ts = cute.flat_divide(sV_2d[r, None], (64,))
                    if kr < seqlen:
                        kv_off = Int64(kr) * Int64(self.kv_row_stride) + Int64(kv_head) * Int64(256)
                        tg = cute.flat_divide(cute.make_tensor((mV.iterator + kv_off).align(16), cute.make_layout((256,))), (64,))
                        for g in cutlass.range_constexpr(4):
                            cute.copy(async_atom, atc.partition_S(tg[None, g]), atc.partition_D(ts[None, g]))
                    else:
                        for g in cutlass.range_constexpr(4):
                            cute.flat_divide(ts[None, g], (8,))[None, l8].fill(0.0)
                cute.arch.fence_view_async_shared()
                cute.arch.cp_async_mbarrier_arrive_noinc(v_pipe.producer_get_barrier(v_ps))
                v_ps.advance()

                k_pipe.producer_acquire(k_ps)
                for rp in cutlass.range_constexpr(passes):
                    r = Int32(rp * rows_per_pass) + subw
                    kr = kv_base + r
                    ts = cute.flat_divide(sK_2d[r, None], (64,))
                    if kr < seqlen:
                        kv_off = Int64(kr) * Int64(self.kv_row_stride) + Int64(kv_head) * Int64(256)
                        tg = cute.flat_divide(cute.make_tensor((mK.iterator + kv_off).align(16), cute.make_layout((256,))), (64,))
                        for g in cutlass.range_constexpr(4):
                            cute.copy(async_atom, atc.partition_S(tg[None, g]), atc.partition_D(ts[None, g]))
                    else:
                        for g in cutlass.range_constexpr(4):
                            cute.flat_divide(ts[None, g], (8,))[None, l8].fill(0.0)
                cute.arch.fence_view_async_shared()
                cute.arch.cp_async_mbarrier_arrive_noinc(k_pipe.producer_get_barrier(k_ps))
                k_ps.advance()
                ti += Int32(1)

        elif warp_idx in self.compute_warp_id:
            cute.arch.setmaxregister_increase(self.num_regs_compute)
            if warp_idx == Int32(self.compute_warp_id[0]):
                tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_base = tmem.retrieve_ptr(self.acc_dtype)
            tS_layout = QK_tiled_mma.partition_shape_C((128, 64))
            tStS = cute.make_tensor(tmem_base + self.tmem_S_off, QK_tiled_mma.make_fragment_C(tS_layout).layout)[(None, None), 0, 0]
            tdPtdP = cute.make_tensor(tmem_base + self.tmem_dP_off, QK_tiled_mma.make_fragment_C(tS_layout).layout)[(None, None), 0, 0]
            tdQ_layout = dQ_tiled_mma.partition_shape_C((128, 128))
            tdQ0 = cute.make_tensor(tmem_base + self.tmem_dQ0_off, dQ_tiled_mma.make_fragment_C(tdQ_layout).layout)[(None, None), 0, 0]
            tdQ1 = cute.make_tensor(tmem_base + self.tmem_dQ1_off, dQ_tiled_mma.make_fragment_C(tdQ_layout).layout)[(None, None), 0, 0]

            tmem_ld32 = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype)
            tiled_t2r = tcgen05.make_tmem_copy(tmem_ld32, tStS)
            thr_t2r = tiled_t2r.get_slice(tidx)
            tTR_cS = thr_t2r.partition_D(cute.make_identity_tensor((128, 64)))
            tTR_tS = thr_t2r.partition_S(tStS)
            tTR_tdP = thr_t2r.partition_S(tdPtdP)
            rP = cute.make_rmem_tensor((64,), self.acc_dtype)
            rChunk = cute.make_rmem_tensor(tTR_cS[None, None, 0].shape, self.acc_dtype)
            rVec8 = cute.make_rmem_tensor((8,), self.element_dtype)
            rVec4 = cute.recast_tensor(rVec8, Uint32)

            sdS_2d = cute.composition(sdS[None, 0, None, 0], cute.make_layout((128, 64)))
            sdS_row_8 = cute.flat_divide(sdS_2d[tidx, None], (8,))

            s_cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            dp_cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            ds_ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            dq_cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

            lse_i = sLSE[tidx]
            odo_i = sSumOdO[tidx]
            log2_e = Float32(1.4426950408889634)
            scale_log2 = softmax_scale * log2_e

            ti = Int32(0)
            while ti < n_tiles:
                t_abs = t_begin + ti
                m_off = (Int64(t_abs) * Int64(128) + Int64(tidx)) * Int64(2)
                m_t = cute.make_tensor(mMasks.iterator + m_off, cute.make_layout((2,)))
                m_lo = Uint32(m_t[0])
                m_hi = Uint32(m_t[1])

                s_pipe.consumer_wait(s_cs)
                for ch in cutlass.range_constexpr(2):
                    cute.copy(tiled_t2r, tTR_tS[None, None, ch], rChunk)
                    cute.arch.fence_view_async_tmem_load()
                    mask_w = m_lo if ch == 0 else m_hi
                    for p in cutlass.range_constexpr(16):
                        j0 = p * 2
                        j1 = j0 + 1
                        s0, s1 = _fma_rn_f32x2(
                            rChunk[(j0, 0), 0],
                            rChunk[(j1, 0), 0],
                            scale_log2,
                            scale_log2,
                            lse_i,
                            lse_i,
                        )
                        bit_ok0 = ((mask_w >> Uint32(j0)) & Uint32(1)) != Uint32(0)
                        bit_ok1 = ((mask_w >> Uint32(j1)) & Uint32(1)) != Uint32(0)
                        rP[ch * 32 + j0] = cute.math.exp2(s0, fastmath=True) if bit_ok0 else Float32(0.0)
                        rP[ch * 32 + j1] = cute.math.exp2(s1, fastmath=True) if bit_ok1 else Float32(0.0)
                self.compute_sync_barrier.arrive_and_wait()
                s_pipe.consumer_release(s_cs)
                s_cs.advance()

                # dP is ALREADY ready in TMEM (computed BEFORE S)!
                # Keep add.rn.f32x2 + mul.rn.f32x2 + mul.rn.f32x2 uncontracted (never FMA) for 0-ULP dQ.
                dp_pipe.consumer_wait(dp_cs)
                ds_pipe.producer_acquire(ds_ps)
                for ch in cutlass.range_constexpr(2):
                    cute.copy(tiled_t2r, tTR_tdP[None, None, ch], rChunk)
                    cute.arch.fence_view_async_tmem_load()
                    for sub in cutlass.range_constexpr(4):
                        for p in cutlass.range_constexpr(4):
                            j0 = sub * 8 + p * 2
                            j1 = j0 + 1
                            d0, d1 = _add_rn_f32x2(
                                rChunk[(j0, 0), 0],
                                rChunk[(j1, 0), 0],
                                odo_i,
                                odo_i,
                            )
                            d0, d1 = _mul_rn_f32x2(rP[ch * 32 + j0], rP[ch * 32 + j1], d0, d1)
                            d0, d1 = _mul_rn_f32x2(d0, d1, softmax_scale, softmax_scale)
                            if cutlass.const_expr(self.element_dtype == cutlass.BFloat16):
                                rVec4[p] = _pack_bf16x2(d0, d1)
                            else:
                                rVec8[p * 2] = self.element_dtype(d0)
                                rVec8[p * 2 + 1] = self.element_dtype(d1)
                        cute.autovec_copy(rVec8, sdS_row_8[None, ch * 4 + sub])
                cute.arch.fence_proxy("async.shared", space="cta")
                self.compute_sync_barrier.arrive_and_wait()
                ds_pipe.producer_commit(ds_ps)
                ds_ps.advance()
                dp_pipe.consumer_release(dp_cs)
                dp_cs.advance()
                ti += Int32(1)

            # Epilogue: warp-convergent tcgen05.ld (outside if qr_ok) + Int64 STG.128!
            dq_pipe.consumer_wait(dq_cs)
            qr = q_base + tidx
            qr_ok = qr < seqlen
            qr_safe = qr if qr_ok else Int32(0)
            q_stride_dq = Int64(6144) if cutlass.const_expr(self.num_q_heads == 24) else Int64(self.q_row_stride)
            dq_off = Int64(qr_safe) * q_stride_dq + Int64(q_head) * Int64(256)
            g_dq8 = cute.flat_divide(cute.make_tensor((mdQ.iterator + dq_off).align(16), cute.make_layout((256,))), (8,))
            tiled_t2r_dq = tcgen05.make_tmem_copy(tmem_ld32, tdQ0)
            thr_t2r_dq = tiled_t2r_dq.get_slice(tidx)
            tTR_dq0 = thr_t2r_dq.partition_S(tdQ0)
            tTR_dq1 = thr_t2r_dq.partition_S(tdQ1)
            for ch in cutlass.range_constexpr(4):
                cute.copy(tiled_t2r_dq, tTR_dq0[None, None, ch], rChunk)
                cute.arch.fence_view_async_tmem_load()
                if qr_ok:
                    for sub in cutlass.range_constexpr(4):
                        if cutlass.const_expr(self.element_dtype == cutlass.BFloat16):
                            for p in cutlass.range_constexpr(4):
                                j0 = sub * 8 + p * 2
                                rVec4[p] = _pack_bf16x2(rChunk[(j0, 0), 0], rChunk[(j0 + 1, 0), 0])
                        else:
                            for k in cutlass.range_constexpr(8):
                                rVec8[k] = self.element_dtype(rChunk[(sub * 8 + k, 0), 0])
                        cute.autovec_copy(rVec8, g_dq8[None, ch * 4 + sub])
            for ch in cutlass.range_constexpr(4):
                cute.copy(tiled_t2r_dq, tTR_dq1[None, None, ch], rChunk)
                cute.arch.fence_view_async_tmem_load()
                if qr_ok:
                    for sub in cutlass.range_constexpr(4):
                        if cutlass.const_expr(self.element_dtype == cutlass.BFloat16):
                            for p in cutlass.range_constexpr(4):
                                j0 = sub * 8 + p * 2
                                rVec4[p] = _pack_bf16x2(rChunk[(j0, 0), 0], rChunk[(j0 + 1, 0), 0])
                        else:
                            for k in cutlass.range_constexpr(8):
                                rVec8[k] = self.element_dtype(rChunk[(sub * 8 + k, 0), 0])
                        cute.autovec_copy(rVec8, g_dq8[None, 16 + ch * 4 + sub])
            self.compute_sync_barrier.arrive_and_wait()
            dq_pipe.consumer_release(dq_cs)
            dq_cs.advance()
            self.tmem_dealloc_barrier.arrive_and_wait()
            if warp_idx == Int32(self.compute_warp_id[0]):
                cute.arch.dealloc_tmem(tmem_base, self.num_tmem_alloc_cols)
        else:
            cute.arch.setmaxregister_decrease(self.num_regs_mma)


class QsaBwdDqSparseSm100:
    """100% deterministic double-buffered-K SM100 tcgen05 sparse dQ-only (B_n=128, k_stage=2, ZERO atomics)."""

    arch = 100
    HEAD_DIM = 256
    BLOCK_N = 128

    def __init__(
        self,
        element_dtype: Type[cutlass.Numeric] = cutlass.BFloat16,
        num_load_warps: int = 8,
        num_q_heads: int = 24,
        num_kv_heads: int = 2,
    ):
        self.block_n = 128
        self.k_stage = 2
        self.v_stage = 1
        self.head_dim = 256
        self.mma_n = 16
        self.element_dtype = element_dtype
        self.acc_dtype = Float32
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.group_size = self.num_q_heads // self.num_kv_heads
        self.q_row_stride = self.num_q_heads * 256
        self.kv_row_stride = self.num_kv_heads * 256

        self.QK_mma_tiler = (128, 16, 256)
        self.dQ_mma_tiler = (128, 16, 128)
        self.dQ_cta_tiler = (256, 16, 128)

        self.num_compute_warps = 4
        self.num_load_warps = int(num_load_warps)
        self.compute_warp_id = (0, 1, 2, 3)
        self.load_warp_id = tuple(range(4, 4 + self.num_load_warps))
        self.mma_warp_id = 4 + self.num_load_warps
        self.threads_per_cta = (4 + self.num_load_warps + 4) * 32

        self.num_tmem_alloc_cols = 64
        self.tmem_S_off = 0
        self.tmem_dP_off = 16
        self.tmem_dQ0_off = 32
        self.tmem_dQ1_off = 48

        self.tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=5 * 32)
        self.compute_sync_barrier = pipeline.NamedBarrier(barrier_id=3, num_threads=4 * 32)
        self.tmem_dealloc_barrier = pipeline.NamedBarrier(barrier_id=5, num_threads=5 * 32)

        self.num_regs_compute = 144
        self.num_regs_load = 56
        self.num_regs_mma = 32

    @cute.jit
    def __call__(
        self,
        seqlen: Int32,
        topk_stride: Int32,
        mUseDense: cute.Tensor,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mdO: cute.Tensor,
        mLseOdO: cute.Tensor,
        mRoutes: cute.Tensor,
        mCounts: cute.Tensor,
        mdQ: cute.Tensor,
        softmax_scale: Float32,
        stream: cuda.CUstream,
    ):
        cta_group = tcgen05.CtaGroup.ONE
        QK_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype, OperandMajorMode.K, OperandMajorMode.K,
            self.acc_dtype, cta_group, (128, 16),
        )
        dQ_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype, OperandMajorMode.MN, OperandMajorMode.MN,
            self.acc_dtype, cta_group, (128, 16),
        )
        K_smem_layout = sm100_utils.make_smem_layout_a(QK_tiled_mma, self.QK_mma_tiler, self.element_dtype, self.k_stage)
        V_smem_layout = sm100_utils.make_smem_layout_a(QK_tiled_mma, self.QK_mma_tiler, self.element_dtype, self.v_stage)
        Q_smem_layout = sm100_utils.make_smem_layout_b(QK_tiled_mma, self.QK_mma_tiler, self.element_dtype, 1)
        dO_smem_layout = sm100_utils.make_smem_layout_b(QK_tiled_mma, self.QK_mma_tiler, self.element_dtype, 1)
        KT_smem_layout = sm100_utils.make_smem_layout_a(dQ_tiled_mma, self.dQ_cta_tiler, self.element_dtype, self.k_stage)
        dS_smem_layout = sm100_utils.make_smem_layout_b(dQ_tiled_mma, self.dQ_mma_tiler, self.element_dtype, 1)

        @cute.struct
        class SharedStorage:
            k_mbar: cute.struct.MemRange[cutlass.Int64, self.k_stage * 2]
            v_mbar: cute.struct.MemRange[cutlass.Int64, self.v_stage * 2]
            s_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            dp_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            ds_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            dq_done_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_holding_buf: cutlass.Int32
            sK: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(K_smem_layout)], 1024]
            sV: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(V_smem_layout)], 1024]
            sQ: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(Q_smem_layout)], 1024]
            sdO: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(dO_smem_layout)], 1024]
            sdS: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(dS_smem_layout)], 128]
            sLSE: cute.struct.Align[cute.struct.MemRange[Float32, 16], 16]
            sSumOdO: cute.struct.Align[cute.struct.MemRange[Float32, 16], 16]

        smem_bytes = SharedStorage.size_in_bytes()
        self.shared_storage = SharedStorage
        self.kernel(
            seqlen, topk_stride, mUseDense, QK_tiled_mma, dQ_tiled_mma,
            mQ, mK, mV, mdO, mLseOdO, mRoutes, mCounts, mdQ, softmax_scale,
            K_smem_layout, V_smem_layout, Q_smem_layout, dO_smem_layout, KT_smem_layout, dS_smem_layout,
        ).launch(
            grid=(seqlen, self.num_kv_heads, 1),
            block=(self.threads_per_cta, 1, 1),
            smem=smem_bytes,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        seqlen: Int32,
        topk_stride: Int32,
        mUseDense: cute.Tensor,
        QK_tiled_mma: cute.TiledMma,
        dQ_tiled_mma: cute.TiledMma,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mdO: cute.Tensor,
        mLseOdO: cute.Tensor,
        mRoutes: cute.Tensor,
        mCounts: cute.Tensor,
        mdQ: cute.Tensor,
        softmax_scale: Float32,
        K_smem_layout: cute.ComposedLayout,
        V_smem_layout: cute.ComposedLayout,
        Q_smem_layout: cute.ComposedLayout,
        dO_smem_layout: cute.ComposedLayout,
        KT_smem_layout: cute.ComposedLayout,
        dS_smem_layout: cute.ComposedLayout,
    ):
        if mUseDense[0] != Int32(0):
            cute.arch.nvvm.exit()

        q_idx, kv_head, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        h_base = kv_head * Int32(self.group_size)
        n_valid = mCounts[q_idx]

        if n_valid <= Int32(0):
            if warp_idx < Int32(self.group_size):
                lane = tidx & Int32(31)
                qh = h_base + warp_idx
                rZ = cute.make_rmem_tensor((8,), self.element_dtype)
                rZ.fill(0.0)
                q_stride_sz = Int64(6144) if cutlass.const_expr(self.num_q_heads == 24) else Int64(self.q_row_stride)
                dq_off = Int64(q_idx) * q_stride_sz + Int64(qh) * Int64(256)
                gdQ8 = cute.flat_divide(cute.make_tensor((mdQ.iterator + dq_off).align(16), cute.make_layout((256,))), (8,))
                cute.autovec_copy(rZ, gdQ8[None, lane])
            cute.arch.nvvm.exit()

        num_tiles = (n_valid + Int32(127)) // Int32(128)
        n_load_thr = self.num_load_warps * 32

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        k_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.k_mbar.data_ptr(), num_stages=self.k_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, n_load_thr),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1), defer_sync=True,
        )
        v_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.v_mbar.data_ptr(), num_stages=self.v_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, n_load_thr),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1), defer_sync=True,
        )
        s_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.s_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128), defer_sync=True,
        )
        dp_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.dp_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128), defer_sync=True,
        )
        ds_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.ds_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1), defer_sync=True,
        )
        dq_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.dq_done_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128), defer_sync=True,
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr, barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.compute_warp_id[0],
        )
        pipeline.pipeline_init_arrive(is_relaxed=True)

        sK = storage.sK.get_tensor(K_smem_layout.outer, swizzle=K_smem_layout.inner)
        sV = storage.sV.get_tensor(V_smem_layout.outer, swizzle=V_smem_layout.inner)
        sQ = storage.sQ.get_tensor(Q_smem_layout.outer, swizzle=Q_smem_layout.inner)
        sdO = storage.sdO.get_tensor(dO_smem_layout.outer, swizzle=dO_smem_layout.inner)
        sdS = storage.sdS.get_tensor(dS_smem_layout.outer, swizzle=dS_smem_layout.inner)
        sKT = cute.make_tensor(cute.recast_ptr(sK.iterator, KT_smem_layout.inner), KT_smem_layout.outer)
        sLSE = storage.sLSE.get_tensor(cute.make_layout((16,)))
        sSumOdO = storage.sSumOdO.get_tensor(cute.make_layout((16,)))

        async_atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            self.element_dtype, num_bits_per_copy=128,
        )
        if tidx < Int32(16):
            if tidx < Int32(self.group_size):
                lo_off = (Int64(h_base + tidx) * Int64(seqlen) + Int64(q_idx)) * Int64(2)
                lo_t = cute.make_tensor(mLseOdO.iterator + lo_off, cute.make_layout((2,)))
                sLSE[tidx] = lo_t[0]
                sSumOdO[tidx] = lo_t[1]
            else:
                sLSE[tidx] = Float32(float("-inf"))
                sSumOdO[tidx] = Float32(0.0)
        if tidx < Int32(128):
            row_h = tidx >> Int32(3)
            l8 = tidx & Int32(7)
            atc = cute.make_tiled_copy_tv(async_atom, cute.make_layout((8,)), cute.make_layout((8,))).get_slice(l8)
            sQ_2d = cute.composition(sQ[(None, None), 0, (None, None), 0], cute.make_layout((16, 256)))
            sdO_2d = cute.composition(sdO[(None, None), 0, (None, None), 0], cute.make_layout((16, 256)))
            tsQ = cute.flat_divide(sQ_2d[row_h, None], (64,))
            tsdO = cute.flat_divide(sdO_2d[row_h, None], (64,))
            if row_h < Int32(self.group_size):
                q_stride_sq = Int64(6144) if cutlass.const_expr(self.num_q_heads == 24) else Int64(self.q_row_stride)
                q_off = Int64(q_idx) * q_stride_sq + Int64(h_base + row_h) * Int64(256)
                tgQ = cute.flat_divide(cute.make_tensor((mQ.iterator + q_off).align(16), cute.make_layout((256,))), (64,))
                tgdO = cute.flat_divide(cute.make_tensor((mdO.iterator + q_off).align(16), cute.make_layout((256,))), (64,))
                for g in cutlass.range_constexpr(4):
                    cute.copy(async_atom, atc.partition_S(tgQ[None, g]), atc.partition_D(tsQ[None, g]))
                    cute.copy(async_atom, atc.partition_S(tgdO[None, g]), atc.partition_D(tsdO[None, g]))
            else:
                for g in cutlass.range_constexpr(4):
                    cute.flat_divide(tsQ[None, g], (8,))[None, l8].fill(0.0)
                    cute.flat_divide(tsdO[None, g], (8,))[None, l8].fill(0.0)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.fence_view_async_shared()

        pipeline.pipeline_init_wait()
        cute.arch.barrier()

        r_row = cute.make_tensor(
            mRoutes.iterator + Int64(q_idx) * Int64(topk_stride),
            cute.make_layout((topk_stride,)),
        )

        if warp_idx == Int32(self.mma_warp_id):
            cute.arch.setmaxregister_decrease(self.num_regs_mma)
            tmem.wait_for_alloc()
            tmem_base = tmem.retrieve_ptr(self.acc_dtype)
            tS_layout = QK_tiled_mma.partition_shape_C((128, 16))
            tStS = cute.make_tensor(tmem_base + self.tmem_S_off, QK_tiled_mma.make_fragment_C(tS_layout).layout)
            tdPtdP = cute.make_tensor(tmem_base + self.tmem_dP_off, QK_tiled_mma.make_fragment_C(tS_layout).layout)
            tdQ_layout = dQ_tiled_mma.partition_shape_C((128, 16))
            tdQ0 = cute.make_tensor(tmem_base + self.tmem_dQ0_off, dQ_tiled_mma.make_fragment_C(tdQ_layout).layout)
            tdQ1 = cute.make_tensor(tmem_base + self.tmem_dQ1_off, dQ_tiled_mma.make_fragment_C(tdQ_layout).layout)

            tSrK = QK_tiled_mma.make_fragment_A(sK)
            tSrQ = QK_tiled_mma.make_fragment_B(sQ)
            tdPrV = QK_tiled_mma.make_fragment_A(sV)
            tdPrdO = QK_tiled_mma.make_fragment_B(sdO)
            tdQr_KT = dQ_tiled_mma.make_fragment_A(sKT)
            tdQr_dS = dQ_tiled_mma.make_fragment_B(sdS)
            tdQr_KT = cute.make_tensor(
                tdQr_KT.iterator,
                cute.make_layout(
                    (tdQr_KT.shape[0], 1, tdQr_KT.shape[1], tdQr_KT.shape[2], tdQr_KT.shape[3]),
                    stride=(tdQr_KT.stride[0], 0, tdQr_KT.stride[1], tdQr_KT.stride[2], tdQr_KT.stride[3]),
                ),
            )

            k_cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.k_stage)
            v_cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.v_stage)
            s_ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            dp_ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            ds_cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            dq_ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)

            dq_pipe.producer_acquire(dq_ps)
            ti = Int32(0)
            is_first = True
            while ti < num_tiles:
                k_pipe.consumer_wait(k_cs)
                s_pipe.producer_acquire(s_ps)
                QK_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for kb in cutlass.range(0, cute.size(tSrK, mode=[2]), unroll=4):
                    cute.gemm(QK_tiled_mma, tStS, tSrK[None, None, kb, k_cs.index], tSrQ[None, None, kb, 0], tStS)
                    QK_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                s_pipe.producer_commit(s_ps)
                s_ps.advance()

                v_pipe.consumer_wait(v_cs)
                dp_pipe.producer_acquire(dp_ps)
                QK_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for kb in cutlass.range(0, cute.size(tdPrV, mode=[2]), unroll=4):
                    cute.gemm(QK_tiled_mma, tdPtdP, tdPrV[None, None, kb, 0], tdPrdO[None, None, kb, 0], tdPtdP)
                    QK_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                dp_pipe.producer_commit(dp_ps)
                dp_ps.advance()
                v_pipe.consumer_release(v_cs)
                v_cs.advance()

                ds_pipe.consumer_wait(ds_cs)
                dQ_tiled_mma.set(tcgen05.Field.ACCUMULATE, not is_first)
                for kb in cutlass.range(0, cute.size(tdQr_dS, mode=[2]), unroll=4):
                    cute.gemm(dQ_tiled_mma, tdQ0, tdQr_KT[None, None, 0, kb, k_cs.index], tdQr_dS[None, None, kb, 0], tdQ0)
                    dQ_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                dQ_tiled_mma.set(tcgen05.Field.ACCUMULATE, not is_first)
                for kb in cutlass.range(0, cute.size(tdQr_dS, mode=[2]), unroll=4):
                    cute.gemm(dQ_tiled_mma, tdQ1, tdQr_KT[None, None, 1, kb, k_cs.index], tdQr_dS[None, None, kb, 0], tdQ1)
                    dQ_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                k_pipe.consumer_release(k_cs)
                k_cs.advance()
                ds_pipe.consumer_release(ds_cs)
                ds_cs.advance()

                is_first = False
                ti += Int32(1)

            dq_pipe.producer_commit(dq_ps)
            dq_ps.advance()
            self.tmem_dealloc_barrier.arrive()

        elif warp_idx in self.load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_load)
            ltid = tidx - Int32(4 * 32)
            subw = ltid >> Int32(3)
            l8 = ltid & Int32(7)
            atc = cute.make_tiled_copy_tv(async_atom, cute.make_layout((8,)), cute.make_layout((8,))).get_slice(l8)
            rows_per_pass = self.num_load_warps * 4
            passes = 128 // rows_per_pass

            k_ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.k_stage)
            v_ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.v_stage)
            rKR = cute.make_rmem_tensor((passes,), Int32)

            ti = Int32(0)
            while ti < num_tiles:
                t_base = ti * Int32(128)
                for rp in cutlass.range_constexpr(passes):
                    pos = t_base + Int32(rp * rows_per_pass) + subw
                    kr_val = r_row[pos] if pos < n_valid else Int32(-1)
                    rKR[rp] = kr_val if (kr_val >= Int32(0) and kr_val < seqlen) else Int32(-1)

                k_pipe.producer_acquire(k_ps)
                sK_2d = cute.composition(sK[(None, None), 0, (None, None), k_ps.index], cute.make_layout((128, 256)))
                for rp in cutlass.range_constexpr(passes):
                    r = Int32(rp * rows_per_pass) + subw
                    kr = rKR[rp]
                    ts = cute.flat_divide(sK_2d[r, None], (64,))
                    if kr >= Int32(0):
                        kv_off = Int64(kr) * Int64(self.kv_row_stride) + Int64(kv_head) * Int64(256)
                        tg = cute.flat_divide(cute.make_tensor((mK.iterator + kv_off).align(16), cute.make_layout((256,))), (64,))
                        for g in cutlass.range_constexpr(4):
                            cute.copy(async_atom, atc.partition_S(tg[None, g]), atc.partition_D(ts[None, g]))
                    else:
                        for g in cutlass.range_constexpr(4):
                            cute.flat_divide(ts[None, g], (8,))[None, l8].fill(0.0)
                cute.arch.fence_view_async_shared()
                cute.arch.cp_async_mbarrier_arrive_noinc(k_pipe.producer_get_barrier(k_ps))
                k_ps.advance()

                v_pipe.producer_acquire(v_ps)
                sV_2d = cute.composition(sV[(None, None), 0, (None, None), 0], cute.make_layout((128, 256)))
                for rp in cutlass.range_constexpr(passes):
                    r = Int32(rp * rows_per_pass) + subw
                    kr = rKR[rp]
                    ts = cute.flat_divide(sV_2d[r, None], (64,))
                    if kr >= Int32(0):
                        kv_off = Int64(kr) * Int64(self.kv_row_stride) + Int64(kv_head) * Int64(256)
                        tg = cute.flat_divide(cute.make_tensor((mV.iterator + kv_off).align(16), cute.make_layout((256,))), (64,))
                        for g in cutlass.range_constexpr(4):
                            cute.copy(async_atom, atc.partition_S(tg[None, g]), atc.partition_D(ts[None, g]))
                    else:
                        for g in cutlass.range_constexpr(4):
                            cute.flat_divide(ts[None, g], (8,))[None, l8].fill(0.0)
                cute.arch.fence_view_async_shared()
                cute.arch.cp_async_mbarrier_arrive_noinc(v_pipe.producer_get_barrier(v_ps))
                v_ps.advance()
                ti += Int32(1)

        elif warp_idx in self.compute_warp_id:
            cute.arch.setmaxregister_increase(self.num_regs_compute)
            if warp_idx == Int32(self.compute_warp_id[0]):
                tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_base = tmem.retrieve_ptr(self.acc_dtype)
            tS_layout = QK_tiled_mma.partition_shape_C((128, 16))
            tStS = cute.make_tensor(tmem_base + self.tmem_S_off, QK_tiled_mma.make_fragment_C(tS_layout).layout)[(None, None), 0, 0]
            tdPtdP = cute.make_tensor(tmem_base + self.tmem_dP_off, QK_tiled_mma.make_fragment_C(tS_layout).layout)[(None, None), 0, 0]
            tdQ_layout = dQ_tiled_mma.partition_shape_C((128, 16))
            tdQ0 = cute.make_tensor(tmem_base + self.tmem_dQ0_off, dQ_tiled_mma.make_fragment_C(tdQ_layout).layout)[(None, None), 0, 0]
            tdQ1 = cute.make_tensor(tmem_base + self.tmem_dQ1_off, dQ_tiled_mma.make_fragment_C(tdQ_layout).layout)[(None, None), 0, 0]

            tmem_ld16 = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(16)), self.acc_dtype)
            tiled_t2r_s = tcgen05.make_tmem_copy(tmem_ld16, tStS)
            thr_t2r_s = tiled_t2r_s.get_slice(tidx)
            tTR_cS = thr_t2r_s.partition_D(cute.make_identity_tensor((128, 16)))
            tTR_tS = thr_t2r_s.partition_S(tStS)
            tTR_tdP = thr_t2r_s.partition_S(tdPtdP)

            rS = cute.make_rmem_tensor(tTR_cS[None, None, 0].shape, self.acc_dtype)
            rdP = cute.make_rmem_tensor(tTR_cS[None, None, 0].shape, self.acc_dtype)
            rVec8 = cute.make_rmem_tensor((8,), self.element_dtype)

            sdS_nk = cute.composition(sdS[None, 0, None, 0], cute.make_layout((16, 128)))
            sdS_row_8 = cute.flat_divide(sdS_nk[None, tidx], (8,))

            rLSE = cute.make_rmem_tensor((16,), Float32)
            rOdO = cute.make_rmem_tensor((16,), Float32)
            for h in cutlass.range_constexpr(16):
                rLSE[h] = sLSE[h]
                rOdO[h] = sSumOdO[h]

            s_cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            dp_cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            ds_ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            dq_cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

            log2_e = Float32(1.4426950408889634)
            scale_log2 = softmax_scale * log2_e

            ti = Int32(0)
            while ti < num_tiles:
                pos = ti * Int32(128) + tidx
                row_valid = False
                if pos < n_valid:
                    kv_c = r_row[pos]
                    row_valid = (kv_c >= Int32(0)) and (kv_c < seqlen)

                s_pipe.consumer_wait(s_cs)
                cute.copy(tiled_t2r_s, tTR_tS[None, None, 0], rS)
                cute.arch.fence_view_async_tmem_load()
                for h in cutlass.range_constexpr(16):
                    if row_valid and (h < self.group_size):
                        rS[(h, 0), 0] = cute.math.exp2(rS[(h, 0), 0] * scale_log2 + rLSE[h], fastmath=True)
                    else:
                        rS[(h, 0), 0] = Float32(0.0)
                self.compute_sync_barrier.arrive_and_wait()
                s_pipe.consumer_release(s_cs)
                s_cs.advance()

                dp_pipe.consumer_wait(dp_cs)
                ds_pipe.producer_acquire(ds_ps)
                cute.copy(tiled_t2r_s, tTR_tdP[None, None, 0], rdP)
                cute.arch.fence_view_async_tmem_load()
                for sub in cutlass.range_constexpr(2):
                    for k in cutlass.range_constexpr(8):
                        h = sub * 8 + k
                        rVec8[k] = self.element_dtype(rS[(h, 0), 0] * (rdP[(h, 0), 0] + rOdO[h]) * softmax_scale)
                    cute.autovec_copy(rVec8, sdS_row_8[None, sub])
                cute.arch.fence_proxy("async.shared", space="cta")
                self.compute_sync_barrier.arrive_and_wait()
                ds_pipe.producer_commit(ds_ps)
                ds_ps.advance()
                dp_pipe.consumer_release(dp_cs)
                dp_cs.advance()
                ti += Int32(1)

            dq_pipe.consumer_wait(dq_cs)
            sEpi = cute.make_tensor(
                cute.recast_ptr(storage.sQ.data_ptr(), dtype=self.element_dtype),
                cute.make_layout((self.group_size, 256), stride=(256, 1)),
            )
            tiled_t2r_dq = tcgen05.make_tmem_copy(tmem_ld16, tdQ0)
            thr_t2r_dq = tiled_t2r_dq.get_slice(tidx)
            tTR_dq0 = thr_t2r_dq.partition_S(tdQ0)
            tTR_dq1 = thr_t2r_dq.partition_S(tdQ1)
            rDQ = cute.make_rmem_tensor(
                thr_t2r_dq.partition_D(cute.make_identity_tensor((128, 16)))[None, None, 0].shape,
                self.acc_dtype,
            )

            cute.copy(tiled_t2r_dq, tTR_dq0[None, None, 0], rDQ)
            cute.arch.fence_view_async_tmem_load()
            for h in cutlass.range_constexpr(self.group_size):
                sEpi[h, tidx] = self.element_dtype(rDQ[(h, 0), 0])
            cute.copy(tiled_t2r_dq, tTR_dq1[None, None, 0], rDQ)
            cute.arch.fence_view_async_tmem_load()
            for h in cutlass.range_constexpr(self.group_size):
                sEpi[h, Int32(128) + tidx] = self.element_dtype(rDQ[(h, 0), 0])
            self.compute_sync_barrier.arrive_and_wait()

            w_id = tidx >> Int32(5)
            ln = tidx & Int32(31)
            for h_local in cutlass.range(w_id, self.group_size, 4):
                s_row8 = cute.flat_divide(sEpi[h_local, None], (8,))
                q_stride_sdq = Int64(6144) if cutlass.const_expr(self.num_q_heads == 24) else Int64(self.q_row_stride)
                dq_off = Int64(q_idx) * q_stride_sdq + Int64(h_base + h_local) * Int64(256)
                g_row8 = cute.flat_divide(cute.make_tensor((mdQ.iterator + dq_off).align(16), cute.make_layout((256,))), (8,))
                cute.autovec_copy(s_row8[None, ln], rVec8)
                cute.autovec_copy(rVec8, g_row8[None, ln])
            self.compute_sync_barrier.arrive_and_wait()

            dq_pipe.consumer_release(dq_cs)
            dq_cs.advance()
            self.tmem_dealloc_barrier.arrive_and_wait()
            if warp_idx == Int32(self.compute_warp_id[0]):
                cute.arch.dealloc_tmem(tmem_base, self.num_tmem_alloc_cols)
        else:
            cute.arch.setmaxregister_decrease(self.num_regs_mma)


class QsaBwdKvCsrBuilderSm100:
    """Zero-host-sync GPU KV-outer CSR builder (supports arbitrary unsorted routes up to 512K)."""

    arch = 100

    def __init__(self, max_kv_blks: int = 1024):
        if max_kv_blks not in (1024, 2048, 4096, 8192):
            raise ValueError(f"Unsupported max_kv_blks={max_kv_blks}")
        self.max_kv_blks = int(max_kv_blks)
        self.threads = 256

    @cute.jit
    def __call__(
        self,
        seqlen: Int32,
        topk_stride: Int32,
        q_lo: Int32,
        q_cnt: Int32,
        num_kv_blks: Int32,
        is_scatter: Int32,
        mRoutes: cute.Tensor,
        mCounts: cute.Tensor,
        mKvDeg: cute.Tensor,
        mKvCursor: cute.Tensor,
        mCsrQ: cute.Tensor,
        mCsrMask: cute.Tensor,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class SharedStorage:
            masks: cute.struct.Align[cute.struct.MemRange[Uint32, self.max_kv_blks * 2], 16]

        self.shared_storage = SharedStorage
        self.kernel(
            seqlen, topk_stride, q_lo, q_cnt, num_kv_blks, is_scatter,
            mRoutes, mCounts, mKvDeg, mKvCursor, mCsrQ, mCsrMask,
        ).launch(
            grid=(q_cnt, 1, 1),
            block=(self.threads, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        seqlen: Int32,
        topk_stride: Int32,
        q_lo: Int32,
        q_cnt: Int32,
        num_kv_blks: Int32,
        is_scatter: Int32,
        mRoutes: cute.Tensor,
        mCounts: cute.Tensor,
        mKvDeg: cute.Tensor,
        mKvCursor: cute.Tensor,
        mCsrQ: cute.Tensor,
        mCsrMask: cute.Tensor,
    ):
        ql, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        q_abs = q_lo + ql
        n_valid = mCounts[q_abs] if q_abs < seqlen else Int32(0)
        if n_valid <= Int32(0):
            cute.arch.nvvm.exit()

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sMask = storage.masks.get_tensor(cute.make_layout((self.max_kv_blks * 2,)))

        n_words = num_kv_blks * Int32(2)
        i = tidx
        while i < n_words:
            sMask[i] = Uint32(0)
            i += Int32(self.threads)
        cute.arch.barrier()

        r_row = cute.make_tensor(
            mRoutes.iterator + Int64(q_abs) * Int64(topk_stride),
            cute.make_layout((topk_stride,)),
        )
        j = tidx
        while j < n_valid:
            kv = r_row[j]
            if kv >= Int32(0) and kv < seqlen:
                blk = kv >> Int32(6)
                bit = kv & Int32(63)
                word_idx = blk * Int32(2) + (bit >> Int32(5))
                bit_mask = Uint32(1) << Uint32(bit & Int32(31))
                ptr = (sMask.iterator + word_idx).llvm_ptr
                cute.arch.atomic_or(ptr, bit_mask)
            j += Int32(self.threads)
        cute.arch.barrier()

        b = tidx
        while b < num_kv_blks:
            lo = sMask[b * Int32(2)]
            hi = sMask[b * Int32(2) + Int32(1)]
            if (lo | hi) != Uint32(0):
                if is_scatter == Int32(0):
                    p_deg = (mKvDeg.iterator + b).llvm_ptr
                    cute.arch.atomic_add(p_deg, Int32(1), sem="relaxed", scope="gpu")
                else:
                    p_cur = (mKvCursor.iterator + b).llvm_ptr
                    slot = cute.arch.atomic_add(p_cur, Int32(1), sem="relaxed", scope="gpu")
                    mCsrQ[slot] = q_abs
                    m_dst = cute.make_tensor(mCsrMask.iterator + Int64(slot) * Int64(2), cute.make_layout((2,)))
                    m_dst[0] = lo
                    m_dst[1] = hi
            b += Int32(self.threads)


class QsaBwdDkvKvOuterSm100:
    """K-Split sub-tile pipelined Full-M128 SM100 tcgen05 KV-outer dKV backward (72% SM SOL, STACK:0)."""

    arch = 100
    HEAD_DIM = 256
    BLOCK_Q = 128
    BLOCK_KV = 64

    def __init__(
        self,
        element_dtype: Type[cutlass.Numeric] = cutlass.BFloat16,
        num_load_warps: int = 8,
        num_q_heads: int = 24,
        num_kv_heads: int = 2,
    ):
        self.block_q = 128
        self.block_kv = 64
        self.head_dim = 256
        self.half_dim = 128
        self.element_dtype = element_dtype
        self.acc_dtype = Float32
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.group_size = self.num_q_heads // self.num_kv_heads
        self.q_row_stride = self.num_q_heads * 256
        self.kv_row_stride = self.num_kv_heads * 256

        self.QK_half_tiler = (128, 64, 128)
        self.dOP_mma_tiler = (128, 64, 128)

        self.num_compute_warps = 4
        self.num_load_warps = int(num_load_warps)
        self.compute_warp_id = (0, 1, 2, 3)
        self.load_warp_id = tuple(range(4, 4 + self.num_load_warps))
        self.mma_warp_id = 4 + self.num_load_warps
        self.threads_per_cta = (4 + self.num_load_warps + 4) * 32

        self.num_tmem_alloc_cols = 512
        self.tmem_S_off = 0
        self.tmem_dP_off = 64
        self.tmem_dV0_off = 128
        self.tmem_dV1_off = 192
        self.tmem_dK0_off = 256
        self.tmem_dK1_off = 320

        self.tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=5 * 32)
        self.compute_sync_barrier = pipeline.NamedBarrier(barrier_id=3, num_threads=4 * 32)
        self.tmem_dealloc_barrier = pipeline.NamedBarrier(barrier_id=5, num_threads=5 * 32)

        self.num_regs_compute = 240
        self.num_regs_load = 56
        self.num_regs_mma = 32

    @cute.jit
    def __call__(
        self,
        seqlen: Int32,
        num_kv_blks: Int32,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mdO: cute.Tensor,
        mLseOdO: cute.Tensor,
        mKvOffs: cute.Tensor,
        mCsrQ: cute.Tensor,
        mCsrMask: cute.Tensor,
        mdKV_acc: cute.Tensor,
        softmax_scale: Float32,
        stream: cuda.CUstream,
    ):
        cta_group = tcgen05.CtaGroup.ONE
        QK_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype, OperandMajorMode.K, OperandMajorMode.K,
            self.acc_dtype, cta_group, (128, 64),
        )
        dOP_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype, OperandMajorMode.MN, OperandMajorMode.MN,
            self.acc_dtype, cta_group, (128, 64),
        )
        Q_half_layout = sm100_utils.make_smem_layout_a(QK_tiled_mma, self.QK_half_tiler, self.element_dtype, 1)
        QT_half_layout = sm100_utils.make_smem_layout_a(dOP_tiled_mma, self.dOP_mma_tiler, self.element_dtype, 1)
        K_half_layout = sm100_utils.make_smem_layout_b(QK_tiled_mma, self.QK_half_tiler, self.element_dtype, 2)
        V_half_layout = sm100_utils.make_smem_layout_b(QK_tiled_mma, self.QK_half_tiler, self.element_dtype, 2)
        P_smem_layout = sm100_utils.make_smem_layout_b(dOP_tiled_mma, self.dOP_mma_tiler, self.element_dtype, 1)
        dS_smem_layout = sm100_utils.make_smem_layout_b(dOP_tiled_mma, self.dOP_mma_tiler, self.element_dtype, 1)

        @cute.struct
        class SharedStorage:
            q0_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            q1_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            do0_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            do1_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            s_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            dp_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            p_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            ds_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            dkv_done_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_holding_buf: cutlass.Int32
            sQ0: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(Q_half_layout)], 1024]
            sQ1: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(Q_half_layout)], 1024]
            sdO0: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(Q_half_layout)], 1024]
            sdO1: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(Q_half_layout)], 1024]
            sK: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(K_half_layout)], 1024]
            sV: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(V_half_layout)], 1024]
            sP: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(P_smem_layout)], 128]
            sdS: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(dS_smem_layout)], 128]
            sLSE: cute.struct.Align[cute.struct.MemRange[Float32, 128], 16]
            sSumOdO: cute.struct.Align[cute.struct.MemRange[Float32, 128], 16]
            sMask: cute.struct.Align[cute.struct.MemRange[Uint32, 128 * 2], 16]

        smem_bytes = SharedStorage.size_in_bytes()
        self.shared_storage = SharedStorage
        # GQA Head-Fast grid (group_size, num_kv_blks, num_kv_heads) keeps K/V/CSR L2-hot
        # across all Q heads in the same KV group; fall back if num_kv_blks > 65535.
        head_fast = Int32(1) if num_kv_blks <= Int32(65535) else Int32(0)
        grid_x = Int32(self.group_size) if head_fast != Int32(0) else num_kv_blks
        grid_y = num_kv_blks if head_fast != Int32(0) else Int32(self.num_q_heads)
        grid_z = Int32(self.num_kv_heads) if head_fast != Int32(0) else Int32(1)
        self.kernel(
            seqlen, num_kv_blks, head_fast, QK_tiled_mma, dOP_tiled_mma,
            mQ, mK, mV, mdO, mLseOdO, mKvOffs, mCsrQ, mCsrMask, mdKV_acc, softmax_scale,
            Q_half_layout, QT_half_layout, K_half_layout, V_half_layout, P_smem_layout, dS_smem_layout,
        ).launch(
            grid=(grid_x, grid_y, grid_z),
            block=(self.threads_per_cta, 1, 1),
            smem=smem_bytes,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def _gather_half_d(self, mSrc, q_head, rQIdx, sDst_2d, half_idx, async_atom, atc, subw, l8):
        rows_per_pass = self.num_load_warps * 4
        passes = 128 // rows_per_pass
        for rp in cutlass.range_constexpr(passes):
            r = Int32(rp * rows_per_pass) + subw
            qr = rQIdx[rp]
            ts = cute.flat_divide(sDst_2d[r, None], (64,))
            if qr >= Int32(0):
                q_stride_dkv = Int64(6144) if cutlass.const_expr(self.num_q_heads == 24) else Int64(self.q_row_stride)
                row_off = Int64(qr) * q_stride_dkv + Int64(q_head) * Int64(256)
                tg = cute.flat_divide(cute.make_tensor((mSrc.iterator + row_off).align(16), cute.make_layout((256,))), (64,))
                cute.copy(async_atom, atc.partition_S(tg[None, half_idx * 2 + 0]), atc.partition_D(ts[None, 0]))
                cute.copy(async_atom, atc.partition_S(tg[None, half_idx * 2 + 1]), atc.partition_D(ts[None, 1]))
            else:
                cute.flat_divide(ts[None, 0], (8,))[None, l8].fill(0.0)
                cute.flat_divide(ts[None, 1], (8,))[None, l8].fill(0.0)

    @cute.kernel
    def kernel(
        self,
        seqlen: Int32,
        num_kv_blks: Int32,
        head_fast: Int32,
        QK_tiled_mma: cute.TiledMma,
        dOP_tiled_mma: cute.TiledMma,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mdO: cute.Tensor,
        mLseOdO: cute.Tensor,
        mKvOffs: cute.Tensor,
        mCsrQ: cute.Tensor,
        mCsrMask: cute.Tensor,
        mdKV_acc: cute.Tensor,
        softmax_scale: Float32,
        Q_half_layout: cute.ComposedLayout,
        QT_half_layout: cute.ComposedLayout,
        K_half_layout: cute.ComposedLayout,
        V_half_layout: cute.ComposedLayout,
        P_smem_layout: cute.ComposedLayout,
        dS_smem_layout: cute.ComposedLayout,
    ):
        bidx, bidy, bidz = cute.arch.block_idx()
        kv_blk = bidx
        q_head = bidy
        kv_head = q_head // Int32(self.group_size)
        if head_fast != Int32(0):
            kv_blk = bidy
            kv_head = bidz
            q_head = kv_head * Int32(self.group_size) + bidx
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        e_begin = mKvOffs[kv_blk]
        e_end = mKvOffs[kv_blk + Int32(1)]
        n_edges = e_end - e_begin
        if n_edges <= Int32(0):
            cute.arch.nvvm.exit()

        kv_base = kv_blk * Int32(64)
        num_q_tiles = (n_edges + Int32(127)) // Int32(128)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        n_load_thr = self.num_load_warps * 32

        q0_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.q0_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, n_load_thr),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1), defer_sync=True,
        )
        q1_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.q1_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, n_load_thr),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1), defer_sync=True,
        )
        do0_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.do0_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, n_load_thr),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1), defer_sync=True,
        )
        do1_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.do1_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, n_load_thr),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1), defer_sync=True,
        )
        s_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.s_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128), defer_sync=True,
        )
        dp_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.dp_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128), defer_sync=True,
        )
        p_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.p_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1), defer_sync=True,
        )
        ds_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.ds_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1), defer_sync=True,
        )
        dkv_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.dkv_done_mbar.data_ptr(), num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128), defer_sync=True,
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr, barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.compute_warp_id[0],
        )
        pipeline.pipeline_init_arrive(is_relaxed=True)

        sQ0 = storage.sQ0.get_tensor(Q_half_layout.outer, swizzle=Q_half_layout.inner)
        sQ1 = storage.sQ1.get_tensor(Q_half_layout.outer, swizzle=Q_half_layout.inner)
        sdO0 = storage.sdO0.get_tensor(Q_half_layout.outer, swizzle=Q_half_layout.inner)
        sdO1 = storage.sdO1.get_tensor(Q_half_layout.outer, swizzle=Q_half_layout.inner)
        sK = storage.sK.get_tensor(K_half_layout.outer, swizzle=K_half_layout.inner)
        sV = storage.sV.get_tensor(V_half_layout.outer, swizzle=V_half_layout.inner)
        sP = storage.sP.get_tensor(P_smem_layout.outer, swizzle=P_smem_layout.inner)
        sdS = storage.sdS.get_tensor(dS_smem_layout.outer, swizzle=dS_smem_layout.inner)

        sQT0 = cute.make_tensor(cute.recast_ptr(sQ0.iterator, QT_half_layout.inner), QT_half_layout.outer)
        sQT1 = cute.make_tensor(cute.recast_ptr(sQ1.iterator, QT_half_layout.inner), QT_half_layout.outer)
        sdOT0 = cute.make_tensor(cute.recast_ptr(sdO0.iterator, QT_half_layout.inner), QT_half_layout.outer)
        sdOT1 = cute.make_tensor(cute.recast_ptr(sdO1.iterator, QT_half_layout.inner), QT_half_layout.outer)
        sLSE = storage.sLSE.get_tensor(cute.make_layout((128,)))
        sSumOdO = storage.sSumOdO.get_tensor(cute.make_layout((128,)))
        sMask = storage.sMask.get_tensor(cute.make_layout((128, 2), stride=(2, 1)))

        async_atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            self.element_dtype, num_bits_per_copy=128,
        )
        if tidx < Int32(128):
            subw = tidx >> Int32(3)
            l8 = tidx & Int32(7)
            atc = cute.make_tiled_copy_tv(async_atom, cute.make_layout((8,)), cute.make_layout((8,))).get_slice(l8)
            sK0_2d = cute.composition(sK[(None, None), 0, (None, None), 0], cute.make_layout((64, 128)))
            sK1_2d = cute.composition(sK[(None, None), 0, (None, None), 1], cute.make_layout((64, 128)))
            sV0_2d = cute.composition(sV[(None, None), 0, (None, None), 0], cute.make_layout((64, 128)))
            sV1_2d = cute.composition(sV[(None, None), 0, (None, None), 1], cute.make_layout((64, 128)))
            for rp in cutlass.range_constexpr(4):
                r = Int32(rp * 16) + subw
                k_row = kv_base + r
                tk0 = cute.flat_divide(sK0_2d[r, None], (64,))
                tk1 = cute.flat_divide(sK1_2d[r, None], (64,))
                tv0 = cute.flat_divide(sV0_2d[r, None], (64,))
                tv1 = cute.flat_divide(sV1_2d[r, None], (64,))
                if k_row < seqlen:
                    kv_off = Int64(k_row) * Int64(self.kv_row_stride) + Int64(kv_head) * Int64(256)
                    tkg = cute.flat_divide(cute.make_tensor((mK.iterator + kv_off).align(16), cute.make_layout((256,))), (64,))
                    tvg = cute.flat_divide(cute.make_tensor((mV.iterator + kv_off).align(16), cute.make_layout((256,))), (64,))
                    for g in cutlass.range_constexpr(2):
                        cute.copy(async_atom, atc.partition_S(tkg[None, g]), atc.partition_D(tk0[None, g]))
                        cute.copy(async_atom, atc.partition_S(tkg[None, g + 2]), atc.partition_D(tk1[None, g]))
                        cute.copy(async_atom, atc.partition_S(tvg[None, g]), atc.partition_D(tv0[None, g]))
                        cute.copy(async_atom, atc.partition_S(tvg[None, g + 2]), atc.partition_D(tv1[None, g]))
                else:
                    for g in cutlass.range_constexpr(2):
                        cute.flat_divide(tk0[None, g], (8,))[None, l8].fill(0.0)
                        cute.flat_divide(tk1[None, g], (8,))[None, l8].fill(0.0)
                        cute.flat_divide(tv0[None, g], (8,))[None, l8].fill(0.0)
                        cute.flat_divide(tv1[None, g], (8,))[None, l8].fill(0.0)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.fence_view_async_shared()

        pipeline.pipeline_init_wait()
        cute.arch.barrier()

        if warp_idx == Int32(self.mma_warp_id):
            cute.arch.setmaxregister_decrease(self.num_regs_mma)
            tmem.wait_for_alloc()
            tmem_base = tmem.retrieve_ptr(self.acc_dtype)
            tS_layout = QK_tiled_mma.partition_shape_C((128, 64))
            tStS = cute.make_tensor(tmem_base + self.tmem_S_off, QK_tiled_mma.make_fragment_C(tS_layout).layout)
            tdPtdP = cute.make_tensor(tmem_base + self.tmem_dP_off, QK_tiled_mma.make_fragment_C(tS_layout).layout)
            tdKV_layout = dOP_tiled_mma.partition_shape_C((128, 64))
            tdV0 = cute.make_tensor(tmem_base + self.tmem_dV0_off, dOP_tiled_mma.make_fragment_C(tdKV_layout).layout)
            tdV1 = cute.make_tensor(tmem_base + self.tmem_dV1_off, dOP_tiled_mma.make_fragment_C(tdKV_layout).layout)
            tdK0 = cute.make_tensor(tmem_base + self.tmem_dK0_off, dOP_tiled_mma.make_fragment_C(tdKV_layout).layout)
            tdK1 = cute.make_tensor(tmem_base + self.tmem_dK1_off, dOP_tiled_mma.make_fragment_C(tdKV_layout).layout)

            tSrQ0 = QK_tiled_mma.make_fragment_A(sQ0)
            tSrQ1 = QK_tiled_mma.make_fragment_A(sQ1)
            tSrK = QK_tiled_mma.make_fragment_B(sK)
            tdPrdO0 = QK_tiled_mma.make_fragment_A(sdO0)
            tdPrdO1 = QK_tiled_mma.make_fragment_A(sdO1)
            tdPrV = QK_tiled_mma.make_fragment_B(sV)
            tdVr_dOT0 = dOP_tiled_mma.make_fragment_A(sdOT0)
            tdVr_dOT1 = dOP_tiled_mma.make_fragment_A(sdOT1)
            tdVr_P = dOP_tiled_mma.make_fragment_B(sP)
            tdKr_QT0 = dOP_tiled_mma.make_fragment_A(sQT0)
            tdKr_QT1 = dOP_tiled_mma.make_fragment_A(sQT1)
            tdKr_dS = dOP_tiled_mma.make_fragment_B(sdS)

            do0_cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            do1_cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            q0_cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            q1_cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            s_ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            dp_ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            p_cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            ds_cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            dkv_ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)

            dkv_pipe.producer_acquire(dkv_ps)
            qt = Int32(0)
            is_first = True
            while qt < num_q_tiles:
                # MMA order S -> dP -> dV -> dK overlaps 64x exp2(S) with dP MMA while
                # Load warps stay strictly do0 -> do1 -> q0 -> q1 to match dV0 -> dV1 -> dK0 -> dK1 releases.
                q0_pipe.consumer_wait(q0_cs)
                s_pipe.producer_acquire(s_ps)
                QK_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for kb in cutlass.range(0, cute.size(tSrQ0, mode=[2]), unroll=4):
                    cute.gemm(QK_tiled_mma, tStS, tSrQ0[None, None, kb, 0], tSrK[None, None, kb, 0], tStS)
                    QK_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                q1_pipe.consumer_wait(q1_cs)
                for kb in cutlass.range(0, cute.size(tSrQ1, mode=[2]), unroll=4):
                    cute.gemm(QK_tiled_mma, tStS, tSrQ1[None, None, kb, 0], tSrK[None, None, kb, 1], tStS)
                s_pipe.producer_commit(s_ps)
                s_ps.advance()

                do0_pipe.consumer_wait(do0_cs)
                dp_pipe.producer_acquire(dp_ps)
                QK_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for kb in cutlass.range(0, cute.size(tdPrdO0, mode=[2]), unroll=4):
                    cute.gemm(QK_tiled_mma, tdPtdP, tdPrdO0[None, None, kb, 0], tdPrV[None, None, kb, 0], tdPtdP)
                    QK_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                do1_pipe.consumer_wait(do1_cs)
                for kb in cutlass.range(0, cute.size(tdPrdO1, mode=[2]), unroll=4):
                    cute.gemm(QK_tiled_mma, tdPtdP, tdPrdO1[None, None, kb, 0], tdPrV[None, None, kb, 1], tdPtdP)
                dp_pipe.producer_commit(dp_ps)
                dp_ps.advance()

                p_pipe.consumer_wait(p_cs)
                dOP_tiled_mma.set(tcgen05.Field.ACCUMULATE, not is_first)
                for kb in cutlass.range(0, cute.size(tdVr_P, mode=[2]), unroll=4):
                    cute.gemm(dOP_tiled_mma, tdV0, tdVr_dOT0[None, None, kb, 0], tdVr_P[None, None, kb, 0], tdV0)
                    dOP_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                do0_pipe.consumer_release(do0_cs)
                do0_cs.advance()

                dOP_tiled_mma.set(tcgen05.Field.ACCUMULATE, not is_first)
                for kb in cutlass.range(0, cute.size(tdVr_P, mode=[2]), unroll=4):
                    cute.gemm(dOP_tiled_mma, tdV1, tdVr_dOT1[None, None, kb, 0], tdVr_P[None, None, kb, 0], tdV1)
                    dOP_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                do1_pipe.consumer_release(do1_cs)
                do1_cs.advance()
                p_pipe.consumer_release(p_cs)
                p_cs.advance()

                ds_pipe.consumer_wait(ds_cs)
                dOP_tiled_mma.set(tcgen05.Field.ACCUMULATE, not is_first)
                for kb in cutlass.range(0, cute.size(tdKr_dS, mode=[2]), unroll=4):
                    cute.gemm(dOP_tiled_mma, tdK0, tdKr_QT0[None, None, kb, 0], tdKr_dS[None, None, kb, 0], tdK0)
                    dOP_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                q0_pipe.consumer_release(q0_cs)
                q0_cs.advance()

                dOP_tiled_mma.set(tcgen05.Field.ACCUMULATE, not is_first)
                for kb in cutlass.range(0, cute.size(tdKr_dS, mode=[2]), unroll=4):
                    cute.gemm(dOP_tiled_mma, tdK1, tdKr_QT1[None, None, kb, 0], tdKr_dS[None, None, kb, 0], tdK1)
                    dOP_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                q1_pipe.consumer_release(q1_cs)
                q1_cs.advance()
                ds_pipe.consumer_release(ds_cs)
                ds_cs.advance()

                is_first = False
                qt += Int32(1)

            dkv_pipe.producer_commit(dkv_ps)
            dkv_ps.advance()
            self.tmem_dealloc_barrier.arrive()

        elif warp_idx in self.load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_load)
            ltid = tidx - Int32(4 * 32)
            subw = ltid >> Int32(3)
            l8 = ltid & Int32(7)
            atc = cute.make_tiled_copy_tv(async_atom, cute.make_layout((8,)), cute.make_layout((8,))).get_slice(l8)
            sQ0_2d = cute.composition(sQ0[(None, None), 0, (None, None), 0], cute.make_layout((128, 128)))
            sQ1_2d = cute.composition(sQ1[(None, None), 0, (None, None), 0], cute.make_layout((128, 128)))
            sdO0_2d = cute.composition(sdO0[(None, None), 0, (None, None), 0], cute.make_layout((128, 128)))
            sdO1_2d = cute.composition(sdO1[(None, None), 0, (None, None), 0], cute.make_layout((128, 128)))
            rows_per_pass = self.num_load_warps * 4
            passes = 128 // rows_per_pass

            do0_ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            do1_ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            q0_ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            q1_ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            rQIdx = cute.make_rmem_tensor((passes,), Int32)

            qt = Int32(0)
            while qt < num_q_tiles:
                start_e = e_begin + qt * Int32(128)
                for rp in cutlass.range_constexpr(passes):
                    e_i = start_e + Int32(rp * rows_per_pass) + subw
                    rQIdx[rp] = mCsrQ[e_i] if e_i < e_end else Int32(-1)
                rLse = Float32(float("-inf"))
                rOdo = Float32(0.0)
                rM0 = Uint32(0)
                rM1 = Uint32(0)
                if ltid < Int32(128):
                    e_m = start_e + ltid
                    if e_m < e_end:
                        q_m = mCsrQ[e_m]
                        lo_off = (Int64(q_head) * Int64(seqlen) + Int64(q_m)) * Int64(2)
                        lo_t = cute.make_tensor(mLseOdO.iterator + lo_off, cute.make_layout((2,)))
                        rLse = lo_t[0]
                        rOdo = lo_t[1]
                        m_t = cute.make_tensor(mCsrMask.iterator + Int64(e_m) * Int64(2), cute.make_layout((2,)))
                        rM0 = Uint32(m_t[0])
                        rM1 = Uint32(m_t[1])

                do0_pipe.producer_acquire(do0_ps)
                self._gather_half_d(mdO, q_head, rQIdx, sdO0_2d, 0, async_atom, atc, subw, l8)
                cute.arch.fence_view_async_shared()
                cute.arch.cp_async_mbarrier_arrive_noinc(do0_pipe.producer_get_barrier(do0_ps))
                do0_ps.advance()

                do1_pipe.producer_acquire(do1_ps)
                self._gather_half_d(mdO, q_head, rQIdx, sdO1_2d, 1, async_atom, atc, subw, l8)
                cute.arch.fence_view_async_shared()
                cute.arch.cp_async_mbarrier_arrive_noinc(do1_pipe.producer_get_barrier(do1_ps))
                do1_ps.advance()

                q0_pipe.producer_acquire(q0_ps)
                self._gather_half_d(mQ, q_head, rQIdx, sQ0_2d, 0, async_atom, atc, subw, l8)
                cute.arch.fence_view_async_shared()
                cute.arch.cp_async_mbarrier_arrive_noinc(q0_pipe.producer_get_barrier(q0_ps))
                q0_ps.advance()

                q1_pipe.producer_acquire(q1_ps)
                self._gather_half_d(mQ, q_head, rQIdx, sQ1_2d, 1, async_atom, atc, subw, l8)
                if ltid < Int32(128):
                    sLSE[ltid] = rLse
                    sSumOdO[ltid] = rOdo
                    sMask[ltid, 0] = rM0
                    sMask[ltid, 1] = rM1
                cute.arch.fence_view_async_shared()
                cute.arch.cp_async_mbarrier_arrive_noinc(q1_pipe.producer_get_barrier(q1_ps))
                q1_ps.advance()

                qt += Int32(1)

        elif warp_idx in self.compute_warp_id:
            cute.arch.setmaxregister_increase(self.num_regs_compute)
            if warp_idx == Int32(self.compute_warp_id[0]):
                tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_base = tmem.retrieve_ptr(self.acc_dtype)
            tS_layout = QK_tiled_mma.partition_shape_C((128, 64))
            tStS = cute.make_tensor(tmem_base + self.tmem_S_off, QK_tiled_mma.make_fragment_C(tS_layout).layout)[(None, None), 0, 0]
            tdPtdP = cute.make_tensor(tmem_base + self.tmem_dP_off, QK_tiled_mma.make_fragment_C(tS_layout).layout)[(None, None), 0, 0]
            tdKV_layout = dOP_tiled_mma.partition_shape_C((128, 64))
            tdV0 = cute.make_tensor(tmem_base + self.tmem_dV0_off, dOP_tiled_mma.make_fragment_C(tdKV_layout).layout)[(None, None), 0, 0]
            tdV1 = cute.make_tensor(tmem_base + self.tmem_dV1_off, dOP_tiled_mma.make_fragment_C(tdKV_layout).layout)[(None, None), 0, 0]
            tdK0 = cute.make_tensor(tmem_base + self.tmem_dK0_off, dOP_tiled_mma.make_fragment_C(tdKV_layout).layout)[(None, None), 0, 0]
            tdK1 = cute.make_tensor(tmem_base + self.tmem_dK1_off, dOP_tiled_mma.make_fragment_C(tdKV_layout).layout)[(None, None), 0, 0]

            tmem_ld32 = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype)
            tiled_t2r = tcgen05.make_tmem_copy(tmem_ld32, tStS)
            thr_t2r = tiled_t2r.get_slice(tidx)
            tTR_cS = thr_t2r.partition_D(cute.make_identity_tensor((128, 64)))
            tTR_tS = thr_t2r.partition_S(tStS)
            tTR_tdP = thr_t2r.partition_S(tdPtdP)

            rP = cute.make_rmem_tensor((64,), self.acc_dtype)
            rChunk = cute.make_rmem_tensor(tTR_cS[None, None, 0].shape, self.acc_dtype)
            rVec8 = cute.make_rmem_tensor((8,), self.element_dtype)
            rVec4 = cute.recast_tensor(rVec8, Uint32)

            sP_nk = cute.composition(sP[None, 0, None, 0], cute.make_layout((64, 128)))
            sdS_nk = cute.composition(sdS[None, 0, None, 0], cute.make_layout((64, 128)))
            sP_row_8 = cute.flat_divide(sP_nk[None, tidx], (8,))
            sdS_row_8 = cute.flat_divide(sdS_nk[None, tidx], (8,))

            s_cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            dp_cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            p_ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            ds_ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            dkv_cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

            log2_e = Float32(1.4426950408889634)
            scale_log2 = softmax_scale * log2_e

            qt = Int32(0)
            while qt < num_q_tiles:
                s_pipe.consumer_wait(s_cs)
                p_pipe.producer_acquire(p_ps)
                lse_i = sLSE[tidx]
                odo_i = sSumOdO[tidx]
                m_lo = sMask[tidx, 0]
                m_hi = sMask[tidx, 1]

                for ch in cutlass.range_constexpr(2):
                    cute.copy(tiled_t2r, tTR_tS[None, None, ch], rChunk)
                    cute.arch.fence_view_async_tmem_load()
                    mask_w = m_lo if ch == 0 else m_hi
                    for sub in cutlass.range_constexpr(4):
                        for p in cutlass.range_constexpr(4):
                            j0 = sub * 8 + p * 2
                            j1 = j0 + 1
                            s0, s1 = _fma_rn_f32x2(
                                rChunk[(j0, 0), 0],
                                rChunk[(j1, 0), 0],
                                scale_log2,
                                scale_log2,
                                lse_i,
                                lse_i,
                            )
                            bit_ok0 = ((mask_w >> Uint32(j0)) & Uint32(1)) != Uint32(0)
                            bit_ok1 = ((mask_w >> Uint32(j1)) & Uint32(1)) != Uint32(0)
                            pv0 = cute.math.exp2(s0, fastmath=True) if bit_ok0 else Float32(0.0)
                            pv1 = cute.math.exp2(s1, fastmath=True) if bit_ok1 else Float32(0.0)
                            rP[ch * 32 + j0] = pv0
                            rP[ch * 32 + j1] = pv1
                            if cutlass.const_expr(self.element_dtype == cutlass.BFloat16):
                                rVec4[p] = _pack_bf16x2(pv0, pv1)
                            else:
                                rVec8[p * 2] = self.element_dtype(pv0)
                                rVec8[p * 2 + 1] = self.element_dtype(pv1)
                        cute.autovec_copy(rVec8, sP_row_8[None, ch * 4 + sub])
                cute.arch.fence_proxy("async.shared", space="cta")
                self.compute_sync_barrier.arrive_and_wait()
                p_pipe.producer_commit(p_ps)
                p_ps.advance()
                s_pipe.consumer_release(s_cs)
                s_cs.advance()

                # Keep add.rn.f32x2 + mul.rn.f32x2 + mul.rn.f32x2 uncontracted (never FMA).
                dp_pipe.consumer_wait(dp_cs)
                ds_pipe.producer_acquire(ds_ps)
                for ch in cutlass.range_constexpr(2):
                    cute.copy(tiled_t2r, tTR_tdP[None, None, ch], rChunk)
                    cute.arch.fence_view_async_tmem_load()
                    for sub in cutlass.range_constexpr(4):
                        for p in cutlass.range_constexpr(4):
                            j0 = sub * 8 + p * 2
                            j1 = j0 + 1
                            d0, d1 = _add_rn_f32x2(
                                rChunk[(j0, 0), 0],
                                rChunk[(j1, 0), 0],
                                odo_i,
                                odo_i,
                            )
                            d0, d1 = _mul_rn_f32x2(rP[ch * 32 + j0], rP[ch * 32 + j1], d0, d1)
                            d0, d1 = _mul_rn_f32x2(d0, d1, softmax_scale, softmax_scale)
                            if cutlass.const_expr(self.element_dtype == cutlass.BFloat16):
                                rVec4[p] = _pack_bf16x2(d0, d1)
                            else:
                                rVec8[p * 2] = self.element_dtype(d0)
                                rVec8[p * 2 + 1] = self.element_dtype(d1)
                        cute.autovec_copy(rVec8, sdS_row_8[None, ch * 4 + sub])
                cute.arch.fence_proxy("async.shared", space="cta")
                self.compute_sync_barrier.arrive_and_wait()
                ds_pipe.producer_commit(ds_ps)
                ds_ps.advance()
                dp_pipe.consumer_release(dp_cs)
                dp_cs.advance()
                qt += Int32(1)

            dkv_pipe.consumer_wait(dkv_cs)
            sEpi = cute.make_tensor(
                cute.recast_ptr(storage.sQ0.data_ptr(), dtype=Float32),
                cute.make_layout((64, 128), stride=(128, 1)),
            )
            w_id = tidx >> Int32(5)
            ln = tidx & Int32(31)
            for sub_idx, t_acc in ((0, tdV0), (1, tdV1), (2, tdK0), (3, tdK1)):
                tTR_t = thr_t2r.partition_S(t_acc)
                for ch in cutlass.range_constexpr(2):
                    cute.copy(tiled_t2r, tTR_t[None, None, ch], rChunk)
                    cute.arch.fence_view_async_tmem_load()
                    for j_loc in cutlass.range_constexpr(32):
                        sEpi[ch * 32 + j_loc, tidx] = rChunk[(j_loc, 0), 0]
                self.compute_sync_barrier.arrive_and_wait()
                for row_s in cutlass.range(w_id, 64, 4):
                    k_row = kv_base + row_s
                    if k_row < seqlen:
                        r4 = cute.make_rmem_tensor((4,), Float32)
                        c_base = ln * Int32(4)
                        r4[0] = sEpi[row_s, c_base]
                        r4[1] = sEpi[row_s, c_base + Int32(1)]
                        r4[2] = sEpi[row_s, c_base + Int32(2)]
                        r4[3] = sEpi[row_s, c_base + Int32(3)]
                        ptr = (
                            mdKV_acc.iterator
                            + Int64(kv_head) * Int64(seqlen) * Int64(512)
                            + Int64(k_row) * Int64(512)
                            + Int64(sub_idx * 128)
                            + Int64(c_base)
                        ).llvm_ptr
                        cute.arch.atomic_add(ptr, r4.load(), sem="relaxed", scope="gpu")
                self.compute_sync_barrier.arrive_and_wait()

            dkv_pipe.consumer_release(dkv_cs)
            dkv_cs.advance()
            self.tmem_dealloc_barrier.arrive_and_wait()
            if warp_idx == Int32(self.compute_warp_id[0]):
                cute.arch.dealloc_tmem(tmem_base, self.num_tmem_alloc_cols)
        else:
            cute.arch.setmaxregister_decrease(self.num_regs_mma)


class QsaBwdConvertDkvSm100:
    """Convert fused [Hkv, S, 512] FP32 dKV accumulator into [S, Hkv, 256] BF16 dK and dV in one launch."""

    arch = 100

    def __init__(
        self,
        element_dtype: Type[cutlass.Numeric] = cutlass.BFloat16,
        num_kv_heads: int = 2,
    ):
        self.element_dtype = element_dtype
        self.num_kv_heads = int(num_kv_heads)
        self.kv_row_stride = self.num_kv_heads * 256

    @cute.jit
    def __call__(
        self,
        seqlen: Int32,
        mdKV_acc: cute.Tensor,
        mdK: cute.Tensor,
        mdV: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(seqlen, mdKV_acc, mdK, mdV).launch(
            grid=(seqlen, self.num_kv_heads, 1),
            block=(64, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        seqlen: Int32,
        mdKV_acc: cute.Tensor,
        mdK: cute.Tensor,
        mdV: cute.Tensor,
    ):
        k_row, kv_head, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        if k_row >= seqlen:
            cute.arch.nvvm.exit()

        is_k = tidx >> Int32(5)  # 0 -> dV ([0:256]), 1 -> dK ([256:512])
        lane = tidx & Int32(31)
        src_off = (
            Int64(kv_head) * Int64(seqlen) * Int64(512)
            + Int64(k_row) * Int64(512)
            + Int64(is_k) * Int64(256)
            + Int64(lane) * Int64(8)
        )
        src_t = cute.make_tensor((mdKV_acc.iterator + src_off).align(16), cute.make_layout((8,)))
        r4a = cute.make_rmem_tensor((4,), Float32)
        r4b = cute.make_rmem_tensor((4,), Float32)
        r8 = cute.make_rmem_tensor((8,), self.element_dtype)
        src4 = cute.flat_divide(src_t, (4,))
        cute.autovec_copy(src4[None, 0], r4a)
        cute.autovec_copy(src4[None, 1], r4b)
        for k in cutlass.range_constexpr(4):
            r8[k] = self.element_dtype(r4a[k])
            r8[4 + k] = self.element_dtype(r4b[k])

        dst_off = Int64(k_row) * Int64(self.kv_row_stride) + Int64(kv_head) * Int64(256) + Int64(lane) * Int64(8)
        if is_k == Int32(0):
            dst_t = cute.make_tensor((mdV.iterator + dst_off).align(16), cute.make_layout((8,)))
            cute.autovec_copy(r8, dst_t)
        else:
            dst_t = cute.make_tensor((mdK.iterator + dst_off).align(16), cute.make_layout((8,)))
            cute.autovec_copy(r8, dst_t)
