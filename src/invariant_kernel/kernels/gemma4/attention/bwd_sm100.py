# Copyright (c) 2022, the respective contributors, as shown by the flash-attention AUTHORS file
# Copyright (c) 2025, Siyu Wang, Shengbin Di, Yuxi Chi, Johnsonms, Linfeng Zheng, Haoyan Huang, Lanbo Li, Yun Zhong, Man Yuan, Minmin Sun, Yong Li, Wei Lin.
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: BSD-3-Clause
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-11-21.
#
# Original file was released under the BSD 3-Clause License, with the full
# license text available at src/invariant_kernel/kernels/gemma4/attention/fa4/LICENSE.flash-attention.
#
# This modified file is released under the same license.

"""SM100 tcgen05 2-CTA D=512 GQA backward kernels (dQ, dK/dV) and fused preprocess."""

from __future__ import annotations
from ...common.arch import sm_capability

import functools
import math
from pathlib import Path
from typing import Optional, Tuple, Type

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.tcgen05 as tcgen05
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Float32, Int32, Int64
from cutlass.cute.nvgpu import cpasync
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.utils import ClcDynamicPersistentTileScheduler
import torch
import triton
import triton.language as tl

import flash_attn.cute.copy_utils as fa_copy_utils
from flash_attn.cute.cute_dsl_utils import assume_tensor_aligned, to_cute_tensor
from flash_attn.cute.tile_scheduler import SchedulerState
from ...common.fa4 import sm100_bwd_helpers as _sm100_bwd_helpers
from ...common.fa4.sm100_bwd_helpers import (
    SM100_TMEM_CAPACITY_COLUMNS,
    Sm100FmhaClcDynamicTileScheduler as FmhaClcDynamicTileScheduler,
    Sm100FmhaClcDynamicTileSchedulerParams as FmhaClcDynamicTileSchedulerParams,
    Sm100FmhaStaticTileScheduler as FmhaStaticTileScheduler,
    Sm100FmhaStaticTileSchedulerParams as FmhaStaticTileSchedulerParams,
    Sm100FusedMask as FusedMask,
    _as_bshkrd_tensor,
    _as_shhb_tensor,
    compute_sm100_fmha_grid as compute_grid,
    compute_sm100_fmha_grid_clc as compute_grid_clc,
    make_sm100_thread_cooperative_group as make_thread_cooperative_group,
    split_wg,
)


@triton.jit
def _bwd_preprocess_d512_kernel(
    O_ptr,
    dO_ptr,
    LSE_ptr,
    LSE_log2_ptr,
    Dpsum_ptr,
    stride_ob,
    stride_oh,
    stride_on,
    stride_od,
    stride_dob,
    stride_doh,
    stride_don,
    stride_dod,
    stride_lb,
    stride_lh,
    stride_ln,
    stride_outb,
    stride_outh,
    stride_outn,
    N_Q_HEADS,
    SEQ_LEN,
    BLOCK_Q: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Fused single-pass preprocess computing lse_log2 and rowsum(O * dO) without FP32 tensor intermediates."""
    pid = tl.program_id(0).to(tl.int64)
    h64 = tl.program_id(1).to(tl.int64)
    n_q_blks = tl.cdiv(SEQ_LEN + tl.zeros((), dtype=tl.int64), BLOCK_Q)
    b64 = pid // n_q_blks
    q_blk = pid % n_q_blks

    q64 = q_blk * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
    q_mask = q64 < SEQ_LEN
    d_offs = tl.arange(0, HEAD_DIM).to(tl.int64)

    o_ptrs = O_ptr + b64 * stride_ob + h64 * stride_oh + q64[:, None] * stride_on + d_offs[None, :] * stride_od
    do_ptrs = dO_ptr + b64 * stride_dob + h64 * stride_doh + q64[:, None] * stride_don + d_offs[None, :] * stride_dod
    o_blk = tl.load(o_ptrs, mask=q_mask[:, None], other=0.0).to(tl.float32)
    do_blk = tl.load(do_ptrs, mask=q_mask[:, None], other=0.0).to(tl.float32)
    dpsum = tl.sum(o_blk * do_blk, axis=1)

    lse_ptrs = LSE_ptr + b64 * stride_lb + h64 * stride_lh + q64 * stride_ln
    lse = tl.load(lse_ptrs, mask=q_mask, other=0.0)
    LOG2E: tl.constexpr = 1.4426950408889634
    lse_log2 = lse * LOG2E

    out_off = b64 * stride_outb + h64 * stride_outh + q64 * stride_outn
    tl.store(LSE_log2_ptr + out_off, lse_log2, mask=q_mask)
    tl.store(Dpsum_ptr + out_off, dpsum, mask=q_mask)


class Sm100D512BackwardDQKernel:
    def __init__(
        self,
        acc_dtype: Type[cutlass.Numeric],
        mma_tiler: Tuple[int, int, int],
        is_causal: bool,
        window_size_left: int | None,
        window_size_right: int | None,
        is_persistent: bool,
        split_head: bool,
        use_clc_scheduler: bool = False,
    ):
        self.acc_dtype = acc_dtype
        self.mma_tiler = mma_tiler
        self.is_causal = is_causal
        self.window_size_left = window_size_left
        # Keep original behavior (known-good in this repo)
        window_size_left = (
            None
            if (window_size_left is None or window_size_left < 0)
            else cutlass.Int32(window_size_left)
        )
        window_size_right = (
            None
            if (window_size_right is None or window_size_right < 0)
            else cutlass.Int32(window_size_right)
        )
        self.window_size_left = None if self.is_causal else window_size_left
        self.window_size_right = cutlass.Int32(0) if self.is_causal else window_size_right
        self.is_local = (not self.is_causal) and (
            self.window_size_left is not None or self.window_size_right is not None
        )
        assert mma_tiler[0] in (64, 128) and mma_tiler[1] == 128
        assert mma_tiler[2] in (256, 512)
        self.cta_tiler = (
            mma_tiler[0],
            mma_tiler[1],
            mma_tiler[2],
        )
        self.qk_mma_tiler = (
            2 * mma_tiler[0],
            mma_tiler[1],
            min(self.cta_tiler[2], 128) if split_head else self.cta_tiler[2],
        )
        self.dov_mma_tiler = self.qk_mma_tiler
        self.dsk_mma_tiler = (
            2 * mma_tiler[0],
            min(self.cta_tiler[2], 128) if split_head else self.cta_tiler[2],
            mma_tiler[1],
        )

        self.dsk_block_tiler = (
            self.dsk_mma_tiler[0] // 2,
            self.dsk_mma_tiler[1],
            self.dsk_mma_tiler[2],
        )
        self.iterations_qk = self.cta_tiler[2] // self.qk_mma_tiler[2]
        self.iterations_dov = self.cta_tiler[2] // self.dov_mma_tiler[2]
        self.iterations_dsk = self.cta_tiler[2] // self.dsk_mma_tiler[1]
        self.cluster_shape_mn = (2, 1)
        self.tmem_warp_shape_mn = (4, 1)
        self.is_persistent = is_persistent
        self.use_clc_scheduler = use_clc_scheduler
        self.use_semantic_trip_range = self.is_causal or self.is_local

        self.compute_warp_ids = (0, 1, 2, 3)
        self.epilogue_warp_ids = (4, 5, 6, 7)
        self.mma_warp_id = 8
        self.load_warp_id = 9
        self.empty_warp_id = (10, 11)
        self.sched_warp_id = self.empty_warp_id[0] if use_clc_scheduler else None
        self.tmem_alloc_cols = SM100_TMEM_CAPACITY_COLUMNS
        self.num_compute_warps = len(self.compute_warp_ids)

        self.cta_sync_bar_id = 0
        self.tmem_alloc_sync_bar_id = 1
        self.compute_sync_bar_id = 2

        self.threads_per_warp = 32
        self.threads_per_cta = self.threads_per_warp * len(
            (
                *self.compute_warp_ids,  # this is to get a round num threads
                *self.epilogue_warp_ids,
                self.mma_warp_id,
                self.load_warp_id,
                *self.empty_warp_id,
            )
        )

        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=1,
            num_threads=self.threads_per_cta,
        )

        half = self.cta_tiler[0] == 64
        self.tmem_s_offset = 0
        self.tmem_dp_offset = 64 if half else 128
        self.tmem_dq_offset = 128 if half else 256

        self.num_regs_compute = 256
        self.num_regs_epilogue = 160
        self.num_regs_other = 32

        self.buffer_align_bytes = 1024

    def _setup_attributes(self):
        self.q_stage = self.iterations_qk
        self.k_stage = 2 if self.cta_tiler[2] >= 512 else self.iterations_qk
        self.do_stage = self.iterations_dov
        self.v_stage = 2 if self.cta_tiler[2] >= 512 else self.iterations_dov
        self.kt_stage = 1
        self.qk_acc_stage = 1
        self.dov_acc_stage = 1
        self.dsk_acc_stage = 1
        self.epi_stage = 1
        self.load_compute_LSE_stage = 1
        self.load_compute_sum_OdO_stage = 1
        if cutlass.const_expr(self.use_clc_scheduler):
            self.num_clc_stage = 1
            self.num_clc_response_bytes = 16

    @cute.jit
    def __call__(
        self,
        q_tensor: cute.Tensor,
        k_tensor: cute.Tensor,
        v_tensor: cute.Tensor,
        dq_tensor: cute.Tensor,
        do_tensor: cute.Tensor,
        lse_tensor: cute.Tensor,
        sum_odo_tensor: cute.Tensor,
        cum_seqlen_q: Optional[cute.Tensor],
        cum_seqlen_k: Optional[cute.Tensor],
        max_seqlen_q: Optional[Int32],
        scale_softmax: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        varlen = cum_seqlen_q is not None or cum_seqlen_k is not None
        # Infer shape metadata from normalized 5D tensors (B, S, H_k, H_r, D),
        # similar to the dedicated hd256 forward path.
        s_q = q_tensor.shape[1]
        s_k = k_tensor.shape[1]
        d = q_tensor.shape[4]
        h_k = q_tensor.shape[2]
        h_r = q_tensor.shape[3]
        if cutlass.const_expr(cum_seqlen_q is not None):
            b = cum_seqlen_q.shape[0] - 1
        elif cutlass.const_expr(cum_seqlen_k is not None):
            b = cum_seqlen_k.shape[0] - 1
        else:
            b = q_tensor.shape[0]
        # `lse_tensor` / `sum_odo_tensor` are preallocated FP32 buffers (lse_log2 / dpsum)
        # whose sequence dimension is padded (rounded up) by the caller.
        # Use their leading dimension as the LSE length to ensure correct batch strides.
        s_lse = lse_tensor.shape[0]
        s_q64 = Int64(s_q)
        s_k64 = Int64(s_k)
        s_lse64 = Int64(s_lse)
        h_r64 = Int64(h_r)
        h_k64 = Int64(h_k)
        b64 = Int64(b)
        # Packed-varlen representation uses batch-dim = 1 and sequence-dim = total_{q,k}.
        # Keep the *physical* sequence extent in the tensor layouts so that applying
        # `cuseqlen_*` offsets stays within the tensor domain.
        s_q_total = q_tensor.shape[1] if cum_seqlen_q is not None else s_q64
        s_k_total = k_tensor.shape[1] if cum_seqlen_k is not None else s_k64
        b_lse = b64 if cum_seqlen_q is None else 1
        stride_b_lse = h_r64 * h_k64 * s_lse64 if cum_seqlen_q is None else 0

        # (s, d, ((h_r, h_k), b))
        q_layout = cute.make_layout(
            (s_q_total, d, ((h_r, h_k), b)),
            stride=(
                cute.assume(q_tensor.stride[1], divby=64),
                q_tensor.stride[4],
                (
                    (q_tensor.stride[3], q_tensor.stride[2]),
                    0 if cum_seqlen_q is not None else cute.assume(q_tensor.stride[0], divby=64),
                ),
            ),
        )
        q = cute.make_tensor(q_tensor.iterator, q_layout)
        # (s, d, ((h_r, h_k), b))
        do_layout = cute.make_layout(
            (s_q_total, d, ((h_r, h_k), b)),
            stride=(
                cute.assume(do_tensor.stride[1], divby=64),
                do_tensor.stride[4],
                (
                    (do_tensor.stride[3], do_tensor.stride[2]),
                    0 if cum_seqlen_q is not None else cute.assume(do_tensor.stride[0], divby=64),
                ),
            ),
        )
        do = cute.make_tensor(do_tensor.iterator, do_layout)
        # (s, d, ((h_r, h_k), b)), 0-stride for h_r to broadcast
        k_layout = cute.make_layout(
            (s_k_total, d, ((h_r, h_k), b)),
            stride=(
                cute.assume(k_tensor.stride[1], divby=64),
                k_tensor.stride[4],
                (
                    (0, k_tensor.stride[2]),
                    0 if cum_seqlen_k is not None else cute.assume(k_tensor.stride[0], divby=64),
                ),
            ),
        )
        k = cute.make_tensor(k_tensor.iterator, k_layout)
        # (d, s, ((h_r, h_k), b)), 0-stride for h_r to broadcast
        kt_layout = cute.make_layout(
            (d, s_k_total, ((h_r, h_k), b)),
            stride=(
                k_tensor.stride[4],
                cute.assume(k_tensor.stride[1], divby=64),
                (
                    (0, k_tensor.stride[2]),
                    0 if cum_seqlen_k is not None else cute.assume(k_tensor.stride[0], divby=64),
                ),
            ),
        )
        kt = cute.make_tensor(k_tensor.iterator, kt_layout)
        # (s, d, ((h_r, h_k), b)), 0-stride for h_r to broadcast
        v_layout = cute.make_layout(
            (s_k_total, d, ((h_r, h_k), b)),
            stride=(
                cute.assume(v_tensor.stride[1], divby=64),
                v_tensor.stride[4],
                (
                    (0, v_tensor.stride[2]),
                    0 if cum_seqlen_k is not None else cute.assume(v_tensor.stride[0], divby=64),
                ),
            ),
        )
        v = cute.make_tensor(v_tensor.iterator, v_layout)
        # (s, ((h_r, h_k), b))
        lse = cute.make_tensor(lse_tensor.iterator, lse_tensor.layout)
        # (s, ((h_r, h_k), b))
        sum_odo = cute.make_tensor(sum_odo_tensor.iterator, sum_odo_tensor.layout)
        # (s, d, ((h_r, h_k), b))
        dq_layout = cute.make_layout(
            (s_q_total, d, ((h_r, h_k), b)),
            stride=(
                cute.assume(dq_tensor.stride[1], divby=64),
                dq_tensor.stride[4],
                (
                    (dq_tensor.stride[3], dq_tensor.stride[2]),
                    0 if cum_seqlen_q is not None else cute.assume(dq_tensor.stride[0], divby=64),
                ),
            ),
        )
        dq = cute.make_tensor(dq_tensor.iterator, dq_layout)

        # setup static attributes before smem/grid/tma computation
        self.q_dtype = q.element_type
        self.k_dtype = k.element_type
        self.v_dtype = v.element_type
        self.do_dtype = do.element_type
        self.dq_dtype = dq.element_type
        self.tilePlikeFP32 = self.qk_mma_tiler[1] // Float32.width * self.q_dtype.width

        grid_s_q = max_seqlen_q if cutlass.const_expr(max_seqlen_q is not None) else s_q
        num_head = cute.size(dq.shape[2][0])
        if cutlass.const_expr(self.use_clc_scheduler):
            self.tile_sched_params, clc_grid = compute_grid_clc(
                (grid_s_q, dq.shape[1], dq.shape[2]) if cum_seqlen_q is not None else dq.shape,
                self.cta_tiler,
                (*self.cluster_shape_mn, 1),
            )
            grid_x = cute.round_up(clc_grid[0], self.cluster_shape_mn[0])
            grid_y = 1
            grid_z = num_head
        else:
            self.tile_sched_params, static_grid = compute_grid(
                (grid_s_q, dq.shape[1], dq.shape[2]) if cum_seqlen_q is not None else dq.shape,
                self.cta_tiler,
                self.is_persistent,
                cluster_shape_m=self.cluster_shape_mn[0],
            )
            grid_x = cute.round_up(static_grid[0], self.cluster_shape_mn[0])
            grid_y = 1 if cutlass.const_expr(self.is_persistent) else num_head
            grid_z = 1

        self.q_major_mode = utils.LayoutEnum.from_tensor(q).mma_major_mode()
        self.do_major_mode = utils.LayoutEnum.from_tensor(do).mma_major_mode()
        self.k_major_mode = utils.LayoutEnum.from_tensor(k).mma_major_mode()
        self.v_major_mode = utils.LayoutEnum.from_tensor(v).mma_major_mode()
        self.dq_layout = utils.LayoutEnum.from_tensor(dq)

        if cutlass.const_expr(self.q_major_mode != tcgen05.OperandMajorMode.K):
            raise RuntimeError("The layout of q is not supported")
        if cutlass.const_expr(self.k_major_mode != tcgen05.OperandMajorMode.K):
            raise RuntimeError("The layout of k is not supported")
        if cutlass.const_expr(self.v_major_mode != tcgen05.OperandMajorMode.K):
            raise RuntimeError("The layout of v is not supported")
        if cutlass.const_expr(self.do_major_mode != tcgen05.OperandMajorMode.K):
            raise RuntimeError("The layout of v is not supported")

        # check type consistency
        if cutlass.const_expr(self.q_dtype != self.k_dtype):
            raise TypeError(f"Type mismatch: {self.q_dtype} != {self.k_dtype}")
        if cutlass.const_expr(self.q_dtype != self.v_dtype):
            raise TypeError(f"Type mismatch: {self.q_dtype} != {self.v_dtype}")
        if cutlass.const_expr(self.q_dtype != self.do_dtype):
            raise TypeError(f"Type mismatch: {self.q_dtype} != {self.do_dtype}")

        self._setup_attributes()

        cta_group = tcgen05.CtaGroup.TWO
        # the intermediate tensor p is from tmem & k-major
        ds_source = tcgen05.OperandSource.SMEM
        ds_major_mode = tcgen05.OperandMajorMode.K
        k_trans_major_mode = tcgen05.OperandMajorMode.MN
        qk_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.q_dtype,
            self.q_major_mode,
            self.k_major_mode,
            self.acc_dtype,
            cta_group,
            self.qk_mma_tiler[:2],
        )
        dov_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.do_dtype,
            self.do_major_mode,
            self.v_major_mode,
            self.acc_dtype,
            cta_group,
            self.dov_mma_tiler[:2],
        )
        dsk_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.q_dtype,
            ds_major_mode,
            k_trans_major_mode,
            self.acc_dtype,
            cta_group,
            self.dsk_mma_tiler[:2],
            ds_source,
        )

        self.cluster_shape_mnk = (*self.cluster_shape_mn, 1)
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (qk_tiled_mma.thr_id.shape,),
        )

        self.epi_tile = self.dsk_block_tiler[:2]

        q_smem_layout_staged = sm100_utils.make_smem_layout_a(
            qk_tiled_mma,
            self.qk_mma_tiler,
            self.q_dtype,
            self.q_stage,
        )
        k_smem_layout_staged = sm100_utils.make_smem_layout_b(
            qk_tiled_mma,
            self.qk_mma_tiler,
            self.k_dtype,
            self.k_stage,
        )
        do_smem_layout_staged = sm100_utils.make_smem_layout_a(
            dov_tiled_mma,
            self.dov_mma_tiler,
            self.do_dtype,
            self.do_stage,
        )
        v_smem_layout_staged = sm100_utils.make_smem_layout_b(
            dov_tiled_mma,
            self.dov_mma_tiler,
            self.v_dtype,
            self.v_stage,
        )
        ds_tmem_layout_staged = sm100_utils.make_smem_layout_a(
            dsk_tiled_mma,
            self.dsk_mma_tiler,
            self.q_dtype,
            self.dsk_acc_stage,
        )
        sdS_epi_layout = sm100_utils.make_smem_layout_epi(
            self.q_dtype,
            utils.LayoutEnum.ROW_MAJOR,
            (self.cta_tiler[0], self.dsk_mma_tiler[2]),
            self.dsk_acc_stage,
        )
        ds_tmem_layout = cute.select(ds_tmem_layout_staged, mode=[0, 1, 2])
        kt_smem_layout_staged = sm100_utils.make_smem_layout_b(
            dsk_tiled_mma,
            self.dsk_mma_tiler,
            self.k_dtype,
            self.dsk_acc_stage,
        )

        # TMA load for Q
        tma_load_op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(cta_group)

        q_smem_layout = cute.select(q_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_q, tma_tensor_q = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op,
            q,
            q_smem_layout,
            self.qk_mma_tiler,
            qk_tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        # TMA load for K
        k_smem_layout = cute.select(k_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_k, tma_tensor_k = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op,
            k,
            k_smem_layout,
            self.qk_mma_tiler,
            qk_tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        # TMA load for dO
        do_smem_layout = cute.select(do_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_do, tma_tensor_do = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op,
            do,
            do_smem_layout,
            self.dov_mma_tiler,
            dov_tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        # TMA load for V
        v_smem_layout = cute.select(v_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_v, tma_tensor_v = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op,
            v,
            v_smem_layout,
            self.dov_mma_tiler,
            dov_tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        # TMA load for KT
        kt_smem_layout = cute.select(kt_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_kt, tma_tensor_kt = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op,
            kt,
            kt_smem_layout,
            self.dsk_mma_tiler,
            dsk_tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        lse_smem_layout = cute.make_layout((self.cta_tiler[0], self.load_compute_LSE_stage))
        sum_odo_smem_layout = cute.make_layout((self.cta_tiler[0], self.load_compute_sum_OdO_stage))

        q_copy_size = cute.size_in_bytes(self.q_dtype, q_smem_layout)
        k_copy_size = cute.size_in_bytes(self.k_dtype, k_smem_layout)
        do_copy_size = cute.size_in_bytes(self.do_dtype, do_smem_layout)
        v_copy_size = cute.size_in_bytes(self.v_dtype, v_smem_layout)
        kt_copy_size = cute.size_in_bytes(self.k_dtype, kt_smem_layout)
        self.tma_copy_q_bytes = q_copy_size * cute.size(qk_tiled_mma.thr_id.shape)
        self.tma_copy_k_bytes = k_copy_size * cute.size(qk_tiled_mma.thr_id.shape)
        self.tma_copy_do_bytes = do_copy_size * cute.size(qk_tiled_mma.thr_id.shape)
        self.tma_copy_v_bytes = v_copy_size * cute.size(qk_tiled_mma.thr_id.shape)
        self.tma_copy_kt_bytes = kt_copy_size * cute.size(qk_tiled_mma.thr_id.shape)

        # dQ epilogue TMA store. Use a single (M, 64) SMEM stage and rotate it
        # across the hd=256 N dimension to stay within the SMEM budget.
        tma_store_op = cpasync.CopyBulkTensorTileS2GOp()
        epi_cols_dQ = math.gcd(128 // (dq.element_type.width // 8), self.epi_tile[1])
        epi_tile_dQ = (self.epi_tile[0], epi_cols_dQ)
        sdQ_epi_layout = sm100_utils.make_smem_layout_epi(
            dq.element_type,
            self.dq_layout,
            epi_tile_dQ,
            1,
        )
        tma_atom_dQ, tma_tensor_dQ = cpasync.make_tiled_tma_atom(
            tma_store_op,
            dq,
            cute.select(sdQ_epi_layout, mode=[0, 1]),
            epi_tile_dQ,
        )

        @cute.struct
        class SharedStorage:
            # TMA G2S load barriers: LOAD warp (producer) -> MMA warp (consumer)
            load_q_mbar_ptr: cute.struct.MemRange[
                Int64, self.q_stage * 2
            ]  # load_q_{producer,consumer}
            load_do_mbar_ptr: cute.struct.MemRange[
                Int64, self.do_stage * 2
            ]  # load_do_{producer,consumer}
            load_k_mbar_ptr: cute.struct.MemRange[
                Int64, self.k_stage * 2
            ]  # load_k_{producer,consumer}
            load_kt_mbar_ptr: cute.struct.MemRange[
                Int64, self.kt_stage * 2
            ]  # load_kt_{producer,consumer}
            load_v_mbar_ptr: cute.struct.MemRange[
                Int64, self.v_stage * 2
            ]  # load_v_{producer,consumer}
            mma_s_mbar_ptr: cute.struct.MemRange[Int64, self.qk_acc_stage * 2]
            mma_dp_mbar_ptr: cute.struct.MemRange[Int64, self.dov_acc_stage * 2]
            mma_dq_mbar_ptr: cute.struct.MemRange[Int64, self.epi_stage * 2]
            ds_mma_mbar_ptr: cute.struct.MemRange[Int64, self.dsk_acc_stage * 2]
            lse_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.load_compute_LSE_stage * 2]
            sum_odo_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.load_compute_sum_OdO_stage * 2
            ]
            # A CTA-wide "TMEM lifetime" barrier used to safely deallocate TMEM after all users finish.
            tmem_dealloc_mbar_ptr: Int64
            # Tmem holding buffer
            tmem_holding_buf: Int32
            # CLC pipeline barriers and response buffer
            clc_mbar_ptr: cute.struct.MemRange[Int64, 2]
            clc_response: cute.struct.MemRange[Int32, 4]

        self.shared_storage = SharedStorage

        # Launch the kernel synchronously (grid_x folds num_m_blocks_even * b)
        self.kernel(
            qk_tiled_mma,
            dov_tiled_mma,
            dsk_tiled_mma,
            tma_atom_q,
            tma_tensor_q,
            tma_atom_k,
            tma_tensor_k,
            tma_atom_v,
            tma_tensor_v,
            tma_atom_do,
            tma_tensor_do,
            tma_atom_kt,
            tma_tensor_kt,
            tma_atom_dQ,
            tma_tensor_dQ,
            lse,
            sum_odo,
            dq,
            cum_seqlen_q,
            cum_seqlen_k,
            scale_softmax,
            self.window_size_left,
            self.window_size_right,
            self.cluster_layout_vmnk,
            q_smem_layout_staged,
            k_smem_layout_staged,
            v_smem_layout_staged,
            do_smem_layout_staged,
            kt_smem_layout_staged,
            ds_tmem_layout_staged,
            sdQ_epi_layout,
            sdS_epi_layout,
            lse_smem_layout,
            sum_odo_smem_layout,
            self.tile_sched_params,
        ).launch(
            grid=(grid_x, grid_y, grid_z),
            block=[self.threads_per_cta, 1, 1],
            cluster=self.cluster_shape_mnk,
            stream=stream,
            min_blocks_per_mp=1,
        )

    #  GPU device kernel
    @cute.kernel
    def kernel(
        self,
        qk_tiled_mma: cute.TiledMma,
        dov_tiled_mma: cute.TiledMma,
        dsk_tiled_mma: cute.TiledMma,
        tma_atom_q: cute.CopyAtom,
        mQ_qdl: cute.Tensor,
        tma_atom_k: cute.CopyAtom,
        mK_kdl: cute.Tensor,
        tma_atom_v: cute.CopyAtom,
        mV_dkl: cute.Tensor,
        tma_atom_do: cute.CopyAtom,
        mdO_qdl: cute.Tensor,
        tma_atom_kt: cute.CopyAtom,
        mK_dkl: cute.Tensor,
        tma_atom_dQ: cute.CopyAtom,
        mdQ_tma: cute.Tensor,
        mLSE: cute.Tensor,
        mSum_OdO: cute.Tensor,
        mdQ_qdl: cute.Tensor,
        cum_seqlen_q: Optional[cute.Tensor],
        cum_seqlen_k: Optional[cute.Tensor],
        scale_softmax: Float32,
        window_size_left: Optional[Int32],
        window_size_right: Optional[Int32],
        cluster_layout_vmnk: cute.Layout,
        q_smem_layout_staged: cute.ComposedLayout,
        k_smem_layout_staged: cute.ComposedLayout,
        v_smem_layout_staged: cute.ComposedLayout,
        do_smem_layout_staged: cute.ComposedLayout,
        kt_smem_layout_staged: cute.ComposedLayout,
        ds_tmem_layout_staged: cute.ComposedLayout,
        sdQ_epi_layout: cute.ComposedLayout,
        sdS_epi_layout: cute.ComposedLayout,
        lse_smem_layout: cute.Layout,
        sum_odo_smem_layout: cute.Layout,
        tile_sched_params: FmhaStaticTileSchedulerParams | FmhaClcDynamicTileSchedulerParams,
    ):
        # llvm.inline_asm(
        #     None,
        #     [],
        #     '.pragma "global knob CommonIntoMultiBlockLoop=1";',
        #     "",
        #     has_side_effects=True,
        #     is_align_stack=False,
        #     asm_dialect=llvm.AsmDialect.AD_ATT,
        # )

        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        #
        # Prefetch tma desc
        #
        if warp_idx == self.load_warp_id:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_q)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_k)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_v)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_do)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_kt)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_dQ)

        bidx, bidy, bidz = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        varlen = cum_seqlen_q is not None or cum_seqlen_k is not None
        mma_tile_coord_v = bidx % cute.size(qk_tiled_mma.thr_id.shape)
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)

        # Alloc
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        load_q_producer, load_q_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.q_stage,
            producer_group=make_thread_cooperative_group(len([self.load_warp_id])),
            consumer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            tx_count=self.tma_copy_q_bytes,
            barrier_storage=storage.load_q_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        load_k_producer, load_k_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.k_stage,
            producer_group=make_thread_cooperative_group(len([self.load_warp_id])),
            consumer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            tx_count=self.tma_copy_k_bytes,
            barrier_storage=storage.load_k_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        load_v_producer, load_v_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.v_stage,
            producer_group=make_thread_cooperative_group(len([self.load_warp_id])),
            consumer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            tx_count=self.tma_copy_v_bytes,
            barrier_storage=storage.load_v_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        load_do_producer, load_do_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.do_stage,
            producer_group=make_thread_cooperative_group(len([self.load_warp_id])),
            consumer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            tx_count=self.tma_copy_do_bytes,
            barrier_storage=storage.load_do_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        load_kt_producer, load_kt_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.kt_stage,
            producer_group=make_thread_cooperative_group(len([self.load_warp_id])),
            consumer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            tx_count=self.tma_copy_kt_bytes,
            barrier_storage=storage.load_kt_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        mma_s_producer, mma_s_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=self.qk_acc_stage,
            producer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            consumer_group=make_thread_cooperative_group(
                len(self.compute_warp_ids) * self.threads_per_warp * self.cluster_shape_mnk[0],
            ),
            barrier_storage=storage.mma_s_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        mma_dp_producer, mma_dp_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=self.dov_acc_stage,
            producer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            consumer_group=make_thread_cooperative_group(
                len(self.compute_warp_ids) * self.threads_per_warp * self.cluster_shape_mnk[0],
            ),
            barrier_storage=storage.mma_dp_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        ds_mma_producer, ds_mma_consumer = pipeline.PipelineAsyncUmma.create(
            num_stages=self.dsk_acc_stage,
            producer_group=make_thread_cooperative_group(
                len(self.compute_warp_ids) * self.threads_per_warp * self.cluster_shape_mnk[0],
            ),
            consumer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            barrier_storage=storage.ds_mma_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        mma_dq_producer, mma_dq_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=self.epi_stage,
            producer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            consumer_group=make_thread_cooperative_group(
                len(self.epilogue_warp_ids) * self.threads_per_warp * self.cluster_shape_mnk[0],
            ),
            barrier_storage=storage.mma_dq_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()

        load_lse_producer, load_lse_consumer = pipeline.PipelineCpAsync.create(
            num_stages=self.load_compute_LSE_stage,
            producer_group=make_thread_cooperative_group(self.threads_per_warp),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.num_compute_warps
            ),
            barrier_storage=storage.lse_mbar_ptr.data_ptr(),
        ).make_participants()
        load_sum_odo_producer, load_sum_odo_consumer = pipeline.PipelineCpAsync.create(
            num_stages=self.load_compute_sum_OdO_stage,
            producer_group=make_thread_cooperative_group(self.threads_per_warp),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.num_compute_warps
            ),
            barrier_storage=storage.sum_odo_mbar_ptr.data_ptr(),
        ).make_participants()

        # Tensor memory dealloc barrier init
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.epilogue_warp_ids[0],
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar_ptr,
        )
        tmem.allocate(self.tmem_alloc_cols)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)

        # Initialize CLC state if using dynamic scheduler
        if cutlass.const_expr(self.use_clc_scheduler):
            clc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
            cluster_size = cute.size(self.cluster_shape_mnk)
            num_clc_consumer_threads = self.threads_per_warp * (
                1  # sched_warp (CTA 0 only)
                + cluster_size
                * (
                    len(self.compute_warp_ids)
                    + len(self.epilogue_warp_ids)
                    + 1  # mma_warp
                    + 1  # load_warp
                )
            )
            clc_pipeline_consumer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread, num_clc_consumer_threads
            )
            clc_response_ptr = storage.clc_response.data_ptr()
            clc = SchedulerState.create_clc(
                hw_scheduler=ClcDynamicPersistentTileScheduler.create(
                    self.tile_sched_params.clc_hw_params(),
                    cute.arch.block_idx(),
                    cute.arch.grid_dim(),
                    clc_response_ptr,
                ),
                pipeline=pipeline.PipelineClcFetchAsync.create(
                    barrier_storage=storage.clc_mbar_ptr.data_ptr(),
                    num_stages=self.num_clc_stage,
                    producer_group=clc_pipeline_producer_group,
                    consumer_group=clc_pipeline_consumer_group,
                    tx_count=self.num_clc_response_bytes,
                    cta_layout_vmnk=cluster_layout_vmnk,
                    defer_sync=True,
                ),
                consumer_state=pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_clc_stage
                ),
                producer_state=pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_clc_stage
                ),
            )
        else:
            clc = None
            clc_response_ptr = None

        # Cluster arrive after barrier init
        pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)

        sQ = smem.allocate_tensor(
            element_type=self.q_dtype,
            layout=q_smem_layout_staged.outer,
            swizzle=q_smem_layout_staged.inner,
            byte_alignment=128,
        )
        sK = smem.allocate_tensor(
            element_type=self.k_dtype,
            layout=k_smem_layout_staged.outer,
            swizzle=k_smem_layout_staged.inner,
            byte_alignment=128,
        )
        # K and V now use separate memory since we removed the transform stage
        sV = smem.allocate_tensor(
            element_type=self.v_dtype,
            layout=v_smem_layout_staged.outer,
            swizzle=v_smem_layout_staged.inner,
            byte_alignment=128,
        )
        sdO = smem.allocate_tensor(
            element_type=self.do_dtype,
            layout=do_smem_layout_staged.outer,
            swizzle=do_smem_layout_staged.inner,
            byte_alignment=128,
        )
        sKT = smem.allocate_tensor(
            element_type=self.k_dtype,
            layout=kt_smem_layout_staged.outer,
            swizzle=kt_smem_layout_staged.inner,
            byte_alignment=128,
        )
        sLSE = smem.allocate_tensor(
            element_type=self.acc_dtype,
            layout=lse_smem_layout,
            byte_alignment=128,
        )
        sdS = smem.allocate_tensor(
            element_type=self.q_dtype,
            layout=ds_tmem_layout_staged.outer,
            swizzle=ds_tmem_layout_staged.inner,
            byte_alignment=128,
        )
        sdS_mat = cute.make_tensor(
            cute.recast_ptr(sdS.iterator, sdS_epi_layout.inner, self.q_dtype),
            sdS_epi_layout.outer,
        )
        sSum_OdO = smem.allocate_tensor(
            element_type=self.acc_dtype,
            layout=sum_odo_smem_layout,
            byte_alignment=128,
        )
        # Alias the dQ TMA epilogue staging buffer onto sdO.  A standalone
        # (128, 64) bf16 allocation exceeds B200's per-block SMEM limit for
        # this kernel, while sdO is no longer needed by the epilogue warp once
        # the dQ accumulator is ready to store.
        s_epi_dQ = cute.make_tensor(
            cute.recast_ptr(sdO.iterator, sdQ_epi_layout.inner, self.dq_dtype),
            sdQ_epi_layout.outer,
        )
        qk_thr_mma = qk_tiled_mma.get_slice(mma_tile_coord_v)  # default 1sm
        dov_thr_mma = dov_tiled_mma.get_slice(mma_tile_coord_v)  # default 1sm
        dsk_thr_mma = dsk_tiled_mma.get_slice(mma_tile_coord_v)  # default 1sm
        tSrQ = qk_thr_mma.make_fragment_A(sQ)
        tSrK = qk_thr_mma.make_fragment_B(sK)
        tdPrdO = dov_thr_mma.make_fragment_A(sdO)
        tdPrV = dov_thr_mma.make_fragment_B(sV)
        tdQrKT = dsk_thr_mma.make_fragment_B(sKT)
        tdQrdS = dsk_thr_mma.make_fragment_A(sdS)
        qk_acc_shape = qk_thr_mma.partition_shape_C((self.qk_mma_tiler[0], self.qk_mma_tiler[1]))
        tStS = qk_thr_mma.make_fragment_C(cute.append(qk_acc_shape, self.qk_acc_stage))
        dov_acc_shape = dov_thr_mma.partition_shape_C(
            (self.dov_mma_tiler[0], self.dov_mma_tiler[1])
        )
        tdPtdP = dov_thr_mma.make_fragment_C(cute.append(dov_acc_shape, self.dov_acc_stage))
        dsk_acc_shape = dsk_thr_mma.partition_shape_C(
            (self.dsk_mma_tiler[0], self.dsk_mma_tiler[1])
        )
        tdQtdQ = dsk_thr_mma.make_fragment_C(dsk_acc_shape)
        tdQtdQ_layout = cute.append(
            tdQtdQ.layout,
            cute.make_layout(
                self.iterations_dsk,
                stride=(self.dsk_mma_tiler[1] // 2) if self.cta_tiler[0] == 64 else (self.dsk_mma_tiler[1] // self.tmem_warp_shape_mn[1]),
            ),
        )
        tStS = cute.make_tensor(tStS.iterator + self.tmem_s_offset, tStS.layout)
        tdPtdP = cute.make_tensor(tdPtdP.iterator + self.tmem_dp_offset, tdPtdP.layout)
        tdQtdQ_staged = cute.make_tensor(tdQtdQ.iterator + self.tmem_dq_offset, tdQtdQ_layout)

        # ///////////////////////////////////////////////////////////////////////////////
        #  EMPTY
        # ///////////////////////////////////////////////////////////////////////////////
        for _i in cutlass.range_constexpr(len(self.empty_warp_id)):
            if warp_idx == self.empty_warp_id[_i]:
                cute.arch.warpgroup_reg_dealloc(self.num_regs_other)

        if cutlass.const_expr(self.use_clc_scheduler):
            tile_sched = FmhaClcDynamicTileScheduler.create(
                tile_sched_params,
                cute.arch.block_idx(),
                cute.arch.grid_dim(),
                clc_response_ptr,
                clc,
            )
        else:
            blk_idx = cute.arch.block_idx()
            tile_sched = FmhaStaticTileScheduler(
                tile_sched_params, blk_idx[0], blk_idx, cute.arch.grid_dim()
            )
        work_tile = tile_sched.initial_work_tile_info()

        # Cluster wait
        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)

        # ///////////////////////////////////////////////////////////////////////////////
        #  LOAD
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.load_warp_id:
            cute.arch.warpgroup_reg_dealloc(self.num_regs_other)

            while work_tile.is_valid_tile:
                curr_block_coord = work_tile.tile_idx
                mma_block_coord = (
                    curr_block_coord[0] // cute.size(qk_tiled_mma.thr_id.shape),
                    curr_block_coord[1],
                    curr_block_coord[2],
                )
                batch_coord = curr_block_coord[2][1]
                seqlen_q = mQ_qdl.shape[0]
                seqlen_k = mK_kdl.shape[0]
                cuseqlen_q = Int32(0)
                cuseqlen_k = Int32(0)
                is_valid_q = True
                if cutlass.const_expr(cum_seqlen_q is not None):
                    cuseqlen_q = cum_seqlen_q[batch_coord]
                    seqlen_q = cum_seqlen_q[batch_coord + 1] - cuseqlen_q
                    is_valid_q = FmhaStaticTileScheduler.check_valid_work_for_seqlen_q(
                        self.qk_mma_tiler[0],
                        mma_block_coord[0],
                        seqlen_q,
                    )
                if cutlass.const_expr(cum_seqlen_k is not None):
                    cuseqlen_k = cum_seqlen_k[batch_coord]
                    seqlen_k = cum_seqlen_k[batch_coord + 1] - cuseqlen_k
                seqlen_kv_loop_start, seqlen_kv_loop_steps = (
                    FusedMask.get_trip_start_count_via_block_info(
                        mma_block_coord,
                        self.qk_mma_tiler,
                        seqlen_q,
                        seqlen_k,
                        self.is_causal,
                        self.is_local,
                        window_size_left,
                        window_size_right,
                    )
                )
                is_valid_k = seqlen_kv_loop_steps > 0
                has_work = is_valid_q and is_valid_k

                if has_work:
                    block_offset = (
                        cuseqlen_q,
                        cuseqlen_k,
                        Int32(0),
                        ((Int32(0), Int32(0)), Int32(0)),
                    )
                    mQ_qdl_ = cute.domain_offset(cute.select(block_offset, mode=[0, 2, 3]), mQ_qdl)
                    mK_kdl_ = cute.domain_offset(cute.select(block_offset, mode=[1, 2, 3]), mK_kdl)
                    mdO_qdl_ = cute.domain_offset(
                        cute.select(block_offset, mode=[0, 2, 3]), mdO_qdl
                    )
                    mV_dkl_ = cute.domain_offset(cute.select(block_offset, mode=[1, 2, 3]), mV_dkl)
                    mK_dkl_ = cute.domain_offset(cute.select(block_offset, mode=[2, 1, 3]), mK_dkl)
                    # Unpadded packed LSE/sum_OdO buffers use exact cuseqlen_q offsets.
                    LSE = cute.domain_offset(cute.select(block_offset, mode=[0, 3]), mLSE)
                    sum_OdO = cute.domain_offset(
                        cute.select(block_offset, mode=[0, 3]), mSum_OdO
                    )

                    # Local tile partition global tensors
                    q_cta_layout = cute.make_layout(
                        cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
                    )
                    # (bM, bK, loopM, loopK, loopL)
                    gQ_qdl = cute.flat_divide(mQ_qdl_, cute.select(self.qk_mma_tiler, mode=[0, 2]))
                    tSgQ_qdl = qk_thr_mma.partition_A(gQ_qdl)
                    tQsQ, tQgQ_qdl = cute.nvgpu.cpasync.tma_partition(
                        tma_atom_q,
                        block_in_cluster_coord_vmnk[2],
                        q_cta_layout,
                        cute.group_modes(sQ, 0, 3),
                        cute.group_modes(tSgQ_qdl, 0, 3),
                    )
                    k_cta_layout = cute.make_layout(
                        cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
                    )
                    gK_kdl = cute.flat_divide(mK_kdl_, cute.select(self.qk_mma_tiler, mode=[1, 2]))
                    tSgK_kdl = qk_thr_mma.partition_B(gK_kdl)
                    tKsK, tKgK_kdl = cute.nvgpu.cpasync.tma_partition(
                        tma_atom_k,
                        block_in_cluster_coord_vmnk[1],
                        k_cta_layout,
                        cute.group_modes(sK, 0, 3),
                        cute.group_modes(tSgK_kdl, 0, 3),
                    )
                    do_cta_layout = cute.make_layout(
                        cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
                    )
                    # (bM, bK, loopM, loopK, loopL)
                    gdO_qdl = cute.flat_divide(
                        mdO_qdl_, cute.select(self.dov_mma_tiler, mode=[0, 2])
                    )
                    tdPgdO_qdl = dov_thr_mma.partition_A(gdO_qdl)
                    tdOsdO, tdOgdO_qdl = cute.nvgpu.cpasync.tma_partition(
                        tma_atom_do,
                        block_in_cluster_coord_vmnk[2],
                        do_cta_layout,
                        cute.group_modes(sdO, 0, 3),
                        cute.group_modes(tdPgdO_qdl, 0, 3),
                    )
                    v_cta_layout = cute.make_layout(
                        cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
                    )
                    gV_dkl = cute.flat_divide(mV_dkl_, cute.select(self.dov_mma_tiler, mode=[1, 2]))
                    tSgV_dkl = dov_thr_mma.partition_B(gV_dkl)
                    tVsV, tVgV_dkl = cute.nvgpu.cpasync.tma_partition(
                        tma_atom_v,
                        block_in_cluster_coord_vmnk[1],
                        v_cta_layout,
                        cute.group_modes(sV, 0, 3),
                        cute.group_modes(tSgV_dkl, 0, 3),
                    )
                    # kt layout
                    kt_cta_layout = cute.make_layout(
                        cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
                    )
                    gK_dkl = cute.flat_divide(mK_dkl_, cute.select(self.dsk_mma_tiler, mode=[1, 2]))
                    tdQgK_dkl = dsk_thr_mma.partition_B(gK_dkl)
                    tKTsKT, tKgK_dkl = cute.nvgpu.cpasync.tma_partition(
                        tma_atom_kt,
                        block_in_cluster_coord_vmnk[1],
                        kt_cta_layout,
                        cute.group_modes(sKT, 0, 3),
                        cute.group_modes(tdQgK_dkl, 0, 3),
                    )
                    # ((atom_v, rest_v), RestK)
                    tQgQ = tQgQ_qdl[None, mma_block_coord[0], None, mma_block_coord[2]]
                    # ((atom_v, rest_v), RestK)
                    tdOgdO = tdOgdO_qdl[None, mma_block_coord[0], None, mma_block_coord[2]]
                    # ((atom_v, rest_v), RestN, RestK)
                    tKgK = tKgK_kdl[None, None, None, mma_block_coord[2]]
                    # ((atom_v, rest_v), RestN, RestK)
                    tVgV = tVgV_dkl[None, None, None, mma_block_coord[2]]
                    # ((atom_v, rest_v), RestN, RestK)
                    tKTgKT = tKgK_dkl[None, None, None, mma_block_coord[2]]

                    # LSE
                    lse_handle = load_lse_producer.acquire_and_advance()
                    # 32 threads loading 128 values of 32b each
                    # so 4*32b = 128b
                    thread_idx = tidx % self.threads_per_warp
                    async_copy_num_elts = sLSE.shape[0] // self.threads_per_warp
                    atom_async_copy = cute.make_copy_atom(
                        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.ALWAYS),
                        self.acc_dtype,
                        num_bits_per_copy=self.acc_dtype.width,
                    )
                    sLSE_for_copy = cute.flat_divide(sLSE, (1,))
                    LSE_for_copy = cute.flat_divide(LSE, (1,))
                    for i in cutlass.range_constexpr(async_copy_num_elts):
                        LSE_idx = (
                            self.cta_tiler[0] * curr_block_coord[0]
                            + thread_idx * async_copy_num_elts
                        )
                        if cute.elem_less(LSE_idx + i, seqlen_q):
                            cute.copy(
                                atom_async_copy,
                                LSE_for_copy[None, LSE_idx + i, curr_block_coord[2]],
                                sLSE_for_copy[
                                    None,
                                    thread_idx * async_copy_num_elts + i,
                                    lse_handle.index,
                                ],
                            )
                        else:
                            sLSE_for_copy[
                                None,
                                thread_idx * async_copy_num_elts + i,
                                lse_handle.index,
                            ].fill(0.0)
                    lse_handle.commit()

                    sum_odo_handle = load_sum_odo_producer.acquire_and_advance()
                    sSum_OdO_for_copy = cute.flat_divide(sSum_OdO, (1,))
                    sum_OdO_for_copy = cute.flat_divide(sum_OdO, (1,))
                    for i in cutlass.range_constexpr(async_copy_num_elts):
                        sum_OdO_idx = (
                            self.cta_tiler[0] * curr_block_coord[0]
                            + thread_idx * async_copy_num_elts
                        )
                        if cute.elem_less(sum_OdO_idx + i, seqlen_q):
                            cute.copy(
                                atom_async_copy,
                                sum_OdO_for_copy[None, sum_OdO_idx + i, curr_block_coord[2]],
                                sSum_OdO_for_copy[
                                    None,
                                    thread_idx * async_copy_num_elts + i,
                                    sum_odo_handle.index,
                                ],
                            )
                        else:
                            sSum_OdO_for_copy[
                                None,
                                thread_idx * async_copy_num_elts + i,
                                sum_odo_handle.index,
                            ].fill(0.0)
                    sum_odo_handle.commit()

                    # Q
                    for iter in cutlass.range(self.iterations_qk, unroll=1):
                        q_handle = load_q_producer.acquire_and_advance()
                        cute.copy(
                            tma_atom_q,
                            tQgQ[None, iter],
                            tQsQ[None, q_handle.index],
                            tma_bar_ptr=q_handle.barrier,
                        )
                    # dO
                    for iter in cutlass.range(self.iterations_dov, unroll=1):
                        do_handle = load_do_producer.acquire_and_advance()
                        cute.copy(
                            tma_atom_do,
                            tdOgdO[None, iter],
                            tdOsdO[None, do_handle.index],
                            tma_bar_ptr=do_handle.barrier,
                        )

                    kv_coord = seqlen_kv_loop_start
                    for iter in cutlass.range(self.iterations_qk, unroll=1):
                        k_handle = load_k_producer.acquire_and_advance()
                        cute.copy(tma_atom_k, tKgK[None, kv_coord, iter], tKsK[None, k_handle.index], tma_bar_ptr=k_handle.barrier)
                    for iter in cutlass.range(self.iterations_dov, unroll=1):
                        v_handle = load_v_producer.acquire_and_advance()
                        cute.copy(tma_atom_v, tVgV[None, kv_coord, iter], tVsV[None, v_handle.index], tma_bar_ptr=v_handle.barrier)
                    for i in cutlass.range(1, seqlen_kv_loop_steps, 1, unroll=1):
                        kv_next = seqlen_kv_loop_start + i
                        for iter in cutlass.range(self.iterations_qk, unroll=1):
                            k_handle = load_k_producer.acquire_and_advance()
                            cute.copy(tma_atom_k, tKgK[None, kv_next, iter], tKsK[None, k_handle.index], tma_bar_ptr=k_handle.barrier)
                        for iter in cutlass.range(self.iterations_dsk, unroll=1):
                            kt_handle = load_kt_producer.acquire_and_advance()
                            cute.copy(tma_atom_kt, tKTgKT[None, iter, kv_next - 1], tKTsKT[None, kt_handle.index], tma_bar_ptr=kt_handle.barrier)
                        for iter in cutlass.range(self.iterations_dov, unroll=1):
                            v_handle = load_v_producer.acquire_and_advance()
                            cute.copy(tma_atom_v, tVgV[None, kv_next, iter], tVsV[None, v_handle.index], tma_bar_ptr=v_handle.barrier)
                    kv_last = seqlen_kv_loop_start + seqlen_kv_loop_steps - 1
                    for iter in cutlass.range(self.iterations_dsk, unroll=1):
                        kt_handle = load_kt_producer.acquire_and_advance()
                        cute.copy(tma_atom_kt, tKTgKT[None, iter, kv_last], tKTsKT[None, kt_handle.index], tma_bar_ptr=kt_handle.barrier)

                work_tile = tile_sched.advance_to_next_work()
                # End of persistent scheduler loop
            load_k_producer.tail()
            load_v_producer.tail()
            load_kt_producer.tail()
            load_q_producer.tail()
            load_do_producer.tail()
            load_lse_producer.tail()
            load_sum_odo_producer.tail()

        # ///////////////////////////////////////////////////////////////////////////////
        #  MMA
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.mma_warp_id:
            cute.arch.warpgroup_reg_dealloc(self.num_regs_other)

            cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            is_leader_cta = cta_rank_in_cluster % 2 == 0

            while work_tile.is_valid_tile:
                curr_block_coord = work_tile.tile_idx
                mma_block_coord = (
                    curr_block_coord[0] // cute.size(qk_tiled_mma.thr_id.shape),
                    curr_block_coord[1],
                    curr_block_coord[2],
                )
                seqlen_q = mQ_qdl.shape[0]
                seqlen_k = mK_kdl.shape[0]
                batch_coord = curr_block_coord[2][1]
                is_valid_q = True
                if cutlass.const_expr(cum_seqlen_q is not None):
                    cuseqlen_q = cum_seqlen_q[batch_coord]
                    seqlen_q = cum_seqlen_q[batch_coord + 1] - cuseqlen_q
                    is_valid_q = FmhaStaticTileScheduler.check_valid_work_for_seqlen_q(
                        self.qk_mma_tiler[0],
                        mma_block_coord[0],
                        seqlen_q,
                    )
                if cutlass.const_expr(cum_seqlen_k is not None):
                    cuseqlen_k = cum_seqlen_k[batch_coord]
                    seqlen_k = cum_seqlen_k[batch_coord + 1] - cuseqlen_k
                seqlen_kv_loop_start, seqlen_kv_loop_steps = (
                    FusedMask.get_trip_start_count_via_block_info(
                        mma_block_coord,
                        self.qk_mma_tiler,
                        seqlen_q,
                        seqlen_k,
                        self.is_causal,
                        self.is_local,
                        window_size_left,
                        window_size_right,
                    )
                )
                is_valid_k = seqlen_kv_loop_steps > 0
                has_work = is_valid_q and is_valid_k

                if has_work:
                    # dq_handle = mma_dq_producer.acquire_and_advance()
                    load_q_releaser = load_q_consumer.clone()
                    load_do_releaser = load_do_consumer.clone()
                    dsk_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)

                    num_innerloop = 8

                    if is_leader_cta:
                        dq_handle = mma_dq_producer.acquire_and_advance()
                        if seqlen_kv_loop_steps > 1:
                            # QK0
                            s_handle = mma_s_producer.acquire_and_advance()
                            tStS_slice = tStS[None, None, None, s_handle.index]
                            qk_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            for iter in cutlass.range(self.iterations_qk, unroll=1):
                                load_q_consumer.wait_and_advance()
                                tSrQ_slice = tSrQ[None, None, None, iter]

                                k_handle = load_k_consumer.wait_and_advance()
                                tSrK_trans_slice = tSrK[None, None, None, k_handle.index]
                                num_kphases = cute.size(tSrQ_slice, mode=[2])
                                if cutlass.const_expr(num_kphases % num_innerloop == 0):
                                    num_outer_iter = num_kphases // num_innerloop
                                    for outer_iter in cutlass.range(num_outer_iter, unroll=1):
                                        for kphase_idx in cutlass.range(
                                            num_innerloop, unroll_full=True
                                        ):
                                            kphase_coord = (
                                                None,
                                                None,
                                                outer_iter * num_innerloop + kphase_idx,
                                            )
                                            cute.gemm(
                                                qk_tiled_mma,
                                                tStS_slice,
                                                tSrQ_slice[kphase_coord],
                                                tSrK_trans_slice[kphase_coord],
                                                tStS_slice,
                                            )
                                            qk_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                else:
                                    for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                                        kphase_coord = (None, None, kphase_idx)
                                        cute.gemm(
                                            qk_tiled_mma,
                                            tStS_slice,
                                            tSrQ_slice[kphase_coord],
                                            tSrK_trans_slice[kphase_coord],
                                            tStS_slice,
                                        )
                                        qk_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                k_handle.release()
                            cute.arch.fence_view_async_tmem_store()
                            s_handle.commit()

                            # dOV0
                            dp_handle = mma_dp_producer.acquire_and_advance()
                            tdPtdP_slice = tdPtdP[None, None, None, dp_handle.index]
                            dov_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            for iter in cutlass.range(self.iterations_dov, unroll=1):
                                load_do_consumer.wait_and_advance()
                                tdPrdO_slice = tdPrdO[None, None, None, iter]
                                v_handle = load_v_consumer.wait_and_advance()
                                tdPrV_trans_slice = tdPrV[None, None, None, v_handle.index]
                                num_kphases = cute.size(tdPrdO_slice, mode=[2])
                                if cutlass.const_expr(num_kphases % num_innerloop == 0):
                                    num_outer_iter = num_kphases // num_innerloop
                                    for outer_iter in cutlass.range(num_outer_iter, unroll=1):
                                        for kphase_idx in cutlass.range(
                                            num_innerloop, unroll_full=True
                                        ):
                                            kphase_coord = (
                                                None,
                                                None,
                                                outer_iter * num_innerloop + kphase_idx,
                                            )
                                            cute.gemm(
                                                dov_tiled_mma,
                                                tdPtdP_slice,
                                                tdPrdO_slice[kphase_coord],
                                                tdPrV_trans_slice[kphase_coord],
                                                tdPtdP_slice,
                                            )
                                            dov_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                else:
                                    for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                                        kphase_coord = (None, None, kphase_idx)
                                        cute.gemm(
                                            dov_tiled_mma,
                                            tdPtdP_slice,
                                            tdPrdO_slice[kphase_coord],
                                            tdPrV_trans_slice[kphase_coord],
                                            tdPtdP_slice,
                                        )
                                        dov_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                v_handle.release()
                            cute.arch.fence_view_async_tmem_store()
                            dp_handle.commit()

                            for i in cutlass.range(1, seqlen_kv_loop_steps - 1, 1, unroll=1):
                                # QKi
                                s_handle = mma_s_producer.acquire_and_advance()

                                tStS_slice = tStS[None, None, None, s_handle.index]
                                qk_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                                for iter in cutlass.range(self.iterations_qk, unroll=1):
                                    tSrQ_slice = tSrQ[None, None, None, iter]
                                    k_handle = load_k_consumer.wait_and_advance()
                                    tSrK_trans_slice = tSrK[None, None, None, k_handle.index]
                                    num_kphases = cute.size(tSrQ_slice, mode=[2])
                                    if cutlass.const_expr(num_kphases % num_innerloop == 0):
                                        num_outer_iter = num_kphases // num_innerloop
                                        for outer_iter in cutlass.range(num_outer_iter, unroll=1):
                                            for kphase_idx in cutlass.range(
                                                num_innerloop, unroll_full=True
                                            ):
                                                kphase_coord = (
                                                    None,
                                                    None,
                                                    outer_iter * num_innerloop + kphase_idx,
                                                )
                                                cute.gemm(
                                                    qk_tiled_mma,
                                                    tStS_slice,
                                                    tSrQ_slice[kphase_coord],
                                                    tSrK_trans_slice[kphase_coord],
                                                    tStS_slice,
                                                )
                                                qk_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    else:
                                        for kphase_idx in cutlass.range(
                                            num_kphases, unroll_full=True
                                        ):
                                            kphase_coord = (None, None, kphase_idx)
                                            cute.gemm(
                                                qk_tiled_mma,
                                                tStS_slice,
                                                tSrQ_slice[kphase_coord],
                                                tSrK_trans_slice[kphase_coord],
                                                tStS_slice,
                                            )
                                            qk_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    k_handle.release()
                                s_handle.commit()

                                # dSKTi
                                ds_handle = ds_mma_consumer.wait_and_advance()
                                dsk_whether_acc = dsk_tiled_mma.get(tcgen05.Field.ACCUMULATE)
                                for iter in cutlass.range(self.iterations_dsk, unroll=1):
                                    kt_handle = load_kt_consumer.wait_and_advance()
                                    dsk_tiled_mma.set(tcgen05.Field.ACCUMULATE, dsk_whether_acc)
                                    tdQtdQ_slice = tdQtdQ_staged[None, None, None, iter]
                                    tdQrdS_slice = tdQrdS[None, None, None, ds_handle.index]

                                    tdQrKT_slice = tdQrKT[None, None, None, kt_handle.index]
                                    num_kphases = cute.size(tdQrKT_slice, mode=[2])
                                    if cutlass.const_expr(num_kphases % num_innerloop == 0):
                                        num_outer_iter = num_kphases // num_innerloop
                                        for outer_iter in cutlass.range(num_outer_iter, unroll=1):
                                            for kphase_idx in cutlass.range(
                                                num_innerloop, unroll_full=True
                                            ):
                                                kphase_coord = (
                                                    None,
                                                    None,
                                                    outer_iter * num_innerloop + kphase_idx,
                                                )
                                                cute.gemm(
                                                    dsk_tiled_mma,
                                                    tdQtdQ_slice,
                                                    tdQrdS_slice[kphase_coord],
                                                    tdQrKT_slice[kphase_coord],
                                                    tdQtdQ_slice,
                                                )
                                                dsk_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    else:
                                        for kphase_idx in cutlass.range(
                                            num_kphases, unroll_full=True
                                        ):
                                            kphase_coord = (None, None, kphase_idx)
                                            cute.gemm(
                                                dsk_tiled_mma,
                                                tdQtdQ_slice,
                                                tdQrdS_slice[kphase_coord],
                                                tdQrKT_slice[kphase_coord],
                                                tdQtdQ_slice,
                                            )
                                            dsk_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    kt_handle.release()
                                ds_handle.release()

                                # dOVi
                                dp_handle = mma_dp_producer.acquire_and_advance()
                                tdPtdP_slice = tdPtdP[None, None, None, dp_handle.index]
                                dov_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                                for iter in cutlass.range(self.iterations_dov, unroll=1):
                                    tdPrdO_slice = tdPrdO[None, None, None, iter]
                                    v_handle = load_v_consumer.wait_and_advance()
                                    tdPrV_trans_slice = tdPrV[None, None, None, v_handle.index]
                                    num_kphases = cute.size(tdPrdO_slice, mode=[2])
                                    if cutlass.const_expr(num_kphases % num_innerloop == 0):
                                        num_outer_iter = num_kphases // num_innerloop
                                        for outer_iter in cutlass.range(num_outer_iter, unroll=1):
                                            for kphase_idx in cutlass.range(
                                                num_innerloop, unroll_full=True
                                            ):
                                                kphase_coord = (
                                                    None,
                                                    None,
                                                    outer_iter * num_innerloop + kphase_idx,
                                                )
                                                cute.gemm(
                                                    dov_tiled_mma,
                                                    tdPtdP_slice,
                                                    tdPrdO_slice[kphase_coord],
                                                    tdPrV_trans_slice[kphase_coord],
                                                    tdPtdP_slice,
                                                )
                                                dov_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    else:
                                        for kphase_idx in cutlass.range(
                                            num_kphases, unroll_full=True
                                        ):
                                            kphase_coord = (None, None, kphase_idx)
                                            cute.gemm(
                                                dov_tiled_mma,
                                                tdPtdP_slice,
                                                tdPrdO_slice[kphase_coord],
                                                tdPrV_trans_slice[kphase_coord],
                                                tdPtdP_slice,
                                            )
                                            dov_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    v_handle.release()
                                dp_handle.commit()

                            # QKend
                            s_handle = mma_s_producer.acquire_and_advance()
                            tStS_slice = tStS[None, None, None, s_handle.index]
                            qk_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            for iter in cutlass.range(self.iterations_qk, unroll=1):
                                tSrQ_slice = tSrQ[None, None, None, iter]
                                k_handle = load_k_consumer.wait_and_advance()

                                tSrK_trans_slice = tSrK[None, None, None, k_handle.index]

                                num_kphases = cute.size(tSrQ_slice, mode=[2])
                                if cutlass.const_expr(num_kphases % num_innerloop == 0):
                                    num_outer_iter = num_kphases // num_innerloop
                                    for outer_iter in cutlass.range(num_outer_iter, unroll=1):
                                        for kphase_idx in cutlass.range(
                                            num_innerloop, unroll_full=True
                                        ):
                                            kphase_coord = (
                                                None,
                                                None,
                                                outer_iter * num_innerloop + kphase_idx,
                                            )
                                            cute.gemm(
                                                qk_tiled_mma,
                                                tStS_slice,
                                                tSrQ_slice[kphase_coord],
                                                tSrK_trans_slice[kphase_coord],
                                                tStS_slice,
                                            )
                                            qk_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                else:
                                    for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                                        kphase_coord = (None, None, kphase_idx)
                                        cute.gemm(
                                            qk_tiled_mma,
                                            tStS_slice,
                                            tSrQ_slice[kphase_coord],
                                            tSrK_trans_slice[kphase_coord],
                                            tStS_slice,
                                        )
                                        qk_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                k_handle.release()
                                load_q_releaser.release()
                                load_q_releaser.advance()
                            s_handle.commit()

                            # dSKTend - 1
                            ds_handle = ds_mma_consumer.wait_and_advance()
                            dsk_whether_acc = dsk_tiled_mma.get(tcgen05.Field.ACCUMULATE)
                            for iter in cutlass.range(self.iterations_dsk, unroll=1):
                                kt_handle = load_kt_consumer.wait_and_advance()
                                dsk_tiled_mma.set(tcgen05.Field.ACCUMULATE, dsk_whether_acc)
                                tdQtdQ_slice = tdQtdQ_staged[None, None, None, iter]
                                tdQrdS_slice = tdQrdS[None, None, None, ds_handle.index]

                                tdQrKT_slice = tdQrKT[None, None, None, kt_handle.index]
                                num_kphases = cute.size(tdQrKT_slice, mode=[2])
                                if cutlass.const_expr(num_kphases % num_innerloop == 0):
                                    num_outer_iter = num_kphases // num_innerloop
                                    for outer_iter in cutlass.range(num_outer_iter, unroll=1):
                                        for kphase_idx in cutlass.range(
                                            num_innerloop, unroll_full=True
                                        ):
                                            kphase_coord = (
                                                None,
                                                None,
                                                outer_iter * num_innerloop + kphase_idx,
                                            )
                                            cute.gemm(
                                                dsk_tiled_mma,
                                                tdQtdQ_slice,
                                                tdQrdS_slice[kphase_coord],
                                                tdQrKT_slice[kphase_coord],
                                                tdQtdQ_slice,
                                            )
                                            dsk_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                else:
                                    for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                                        kphase_coord = (None, None, kphase_idx)
                                        cute.gemm(
                                            dsk_tiled_mma,
                                            tdQtdQ_slice,
                                            tdQrdS_slice[kphase_coord],
                                            tdQrKT_slice[kphase_coord],
                                            tdQtdQ_slice,
                                        )
                                        dsk_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                kt_handle.release()
                            ds_handle.release()

                            # dOVend
                            dp_handle = mma_dp_producer.acquire_and_advance()
                            tdPtdP_slice = tdPtdP[None, None, None, dp_handle.index]
                            dov_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            for iter in cutlass.range(self.iterations_dov, unroll=1):
                                tdPrdO_slice = tdPrdO[None, None, None, iter]
                                v_handle = load_v_consumer.wait_and_advance()
                                tdPrV_trans_slice = tdPrV[None, None, None, v_handle.index]
                                num_kphases = cute.size(tdPrdO_slice, mode=[2])
                                if cutlass.const_expr(num_kphases % num_innerloop == 0):
                                    num_outer_iter = num_kphases // num_innerloop
                                    for outer_iter in cutlass.range(num_outer_iter, unroll=1):
                                        for kphase_idx in cutlass.range(
                                            num_innerloop, unroll_full=True
                                        ):
                                            kphase_coord = (
                                                None,
                                                None,
                                                outer_iter * num_innerloop + kphase_idx,
                                            )
                                            cute.gemm(
                                                dov_tiled_mma,
                                                tdPtdP_slice,
                                                tdPrdO_slice[kphase_coord],
                                                tdPrV_trans_slice[kphase_coord],
                                                tdPtdP_slice,
                                            )
                                            dov_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                else:
                                    for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                                        kphase_coord = (None, None, kphase_idx)
                                        cute.gemm(
                                            dov_tiled_mma,
                                            tdPtdP_slice,
                                            tdPrdO_slice[kphase_coord],
                                            tdPrV_trans_slice[kphase_coord],
                                            tdPtdP_slice,
                                        )
                                        dov_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                v_handle.release()
                                load_do_releaser.release()
                                load_do_releaser.advance()
                            dp_handle.commit()
                            # dSKTend
                            ds_handle = ds_mma_consumer.wait_and_advance()
                            dsk_whether_acc = dsk_tiled_mma.get(tcgen05.Field.ACCUMULATE)
                            for iter in cutlass.range(self.iterations_dsk, unroll=1):
                                kt_handle = load_kt_consumer.wait_and_advance()
                                dsk_tiled_mma.set(tcgen05.Field.ACCUMULATE, dsk_whether_acc)
                                tdQtdQ_slice = tdQtdQ_staged[None, None, None, iter]
                                tdQrdS_slice = tdQrdS[None, None, None, ds_handle.index]

                                tdQrKT_slice = tdQrKT[None, None, None, kt_handle.index]
                                num_kphases = cute.size(tdQrKT_slice, mode=[2])
                                if cutlass.const_expr(num_kphases % num_innerloop == 0):
                                    num_outer_iter = num_kphases // num_innerloop
                                    for outer_iter in cutlass.range(num_outer_iter, unroll=1):
                                        for kphase_idx in cutlass.range(
                                            num_innerloop, unroll_full=True
                                        ):
                                            kphase_coord = (
                                                None,
                                                None,
                                                outer_iter * num_innerloop + kphase_idx,
                                            )
                                            cute.gemm(
                                                dsk_tiled_mma,
                                                tdQtdQ_slice,
                                                tdQrdS_slice[kphase_coord],
                                                tdQrKT_slice[kphase_coord],
                                                tdQtdQ_slice,
                                            )
                                            dsk_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                else:
                                    for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                                        kphase_coord = (None, None, kphase_idx)
                                        cute.gemm(
                                            dsk_tiled_mma,
                                            tdQtdQ_slice,
                                            tdQrdS_slice[kphase_coord],
                                            tdQrKT_slice[kphase_coord],
                                            tdQtdQ_slice,
                                        )
                                        dsk_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                kt_handle.release()
                            ds_handle.release()
                        else:
                            # QK0
                            s_handle = mma_s_producer.acquire_and_advance()
                            tStS_slice = tStS[None, None, None, s_handle.index]
                            qk_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)

                            for iter in cutlass.range(self.iterations_qk, unroll=1):
                                load_q_consumer.wait_and_advance()
                                tSrQ_slice = tSrQ[None, None, None, iter]
                                k_handle = load_k_consumer.wait_and_advance()
                                tSrK_trans_slice = tSrK[None, None, None, k_handle.index]
                                num_kphases = cute.size(tSrQ_slice, mode=[2])
                                if cutlass.const_expr(num_kphases % num_innerloop == 0):
                                    num_outer_iter = num_kphases // num_innerloop
                                    for outer_iter in cutlass.range(num_outer_iter, unroll=1):
                                        for kphase_idx in cutlass.range(
                                            num_innerloop, unroll_full=True
                                        ):
                                            kphase_coord = (
                                                None,
                                                None,
                                                outer_iter * num_innerloop + kphase_idx,
                                            )
                                            cute.gemm(
                                                qk_tiled_mma,
                                                tStS_slice,
                                                tSrQ_slice[kphase_coord],
                                                tSrK_trans_slice[kphase_coord],
                                                tStS_slice,
                                            )
                                            qk_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                else:
                                    for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                                        kphase_coord = (None, None, kphase_idx)
                                        cute.gemm(
                                            qk_tiled_mma,
                                            tStS_slice,
                                            tSrQ_slice[kphase_coord],
                                            tSrK_trans_slice[kphase_coord],
                                            tStS_slice,
                                        )
                                        qk_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                k_handle.release()
                                load_q_releaser.release()
                                load_q_releaser.advance()
                            s_handle.commit()

                            # dOV0
                            dp_handle = mma_dp_producer.acquire_and_advance()
                            tdPtdP_slice = tdPtdP[None, None, None, dp_handle.index]
                            dov_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            for iter in cutlass.range(self.iterations_dov, unroll=1):
                                load_do_consumer.wait_and_advance()
                                tdPrdO_slice = tdPrdO[None, None, None, iter]
                                v_handle = load_v_consumer.wait_and_advance()
                                tdPrV_trans_slice = tdPrV[None, None, None, v_handle.index]
                                num_kphases = cute.size(tdPrdO_slice, mode=[2])
                                if cutlass.const_expr(num_kphases % num_innerloop == 0):
                                    num_outer_iter = num_kphases // num_innerloop
                                    for outer_iter in cutlass.range(num_outer_iter, unroll=1):
                                        for kphase_idx in cutlass.range(
                                            num_innerloop, unroll_full=True
                                        ):
                                            kphase_coord = (
                                                None,
                                                None,
                                                outer_iter * num_innerloop + kphase_idx,
                                            )
                                            cute.gemm(
                                                dov_tiled_mma,
                                                tdPtdP_slice,
                                                tdPrdO_slice[kphase_coord],
                                                tdPrV_trans_slice[kphase_coord],
                                                tdPtdP_slice,
                                            )
                                            dov_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                else:
                                    for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                                        kphase_coord = (None, None, kphase_idx)
                                        cute.gemm(
                                            dov_tiled_mma,
                                            tdPtdP_slice,
                                            tdPrdO_slice[kphase_coord],
                                            tdPrV_trans_slice[kphase_coord],
                                            tdPtdP_slice,
                                        )
                                        dov_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                v_handle.release()
                                load_do_releaser.release()
                                load_do_releaser.advance()
                            dp_handle.commit()

                            # dSKT0
                            ds_handle = ds_mma_consumer.wait_and_advance()
                            dsk_whether_acc = dsk_tiled_mma.get(tcgen05.Field.ACCUMULATE)
                            for iter in cutlass.range(self.iterations_dsk, unroll=1):
                                kt_handle = load_kt_consumer.wait_and_advance()
                                dsk_tiled_mma.set(tcgen05.Field.ACCUMULATE, dsk_whether_acc)
                                tdQtdQ_slice = tdQtdQ_staged[None, None, None, iter]
                                tdQrdS_slice = tdQrdS[None, None, None, ds_handle.index]

                                tdQrKT_slice = tdQrKT[None, None, None, kt_handle.index]
                                num_kphases = cute.size(tdQrKT_slice, mode=[2])
                                if cutlass.const_expr(num_kphases % num_innerloop == 0):
                                    num_outer_iter = num_kphases // num_innerloop
                                    for outer_iter in cutlass.range(num_outer_iter, unroll=1):
                                        for kphase_idx in cutlass.range(
                                            num_innerloop, unroll_full=True
                                        ):
                                            kphase_coord = (
                                                None,
                                                None,
                                                outer_iter * num_innerloop + kphase_idx,
                                            )
                                            cute.gemm(
                                                dsk_tiled_mma,
                                                tdQtdQ_slice,
                                                tdQrdS_slice[kphase_coord],
                                                tdQrKT_slice[kphase_coord],
                                                tdQtdQ_slice,
                                            )
                                            dsk_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                else:
                                    for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                                        kphase_coord = (None, None, kphase_idx)
                                        cute.gemm(
                                            dsk_tiled_mma,
                                            tdQtdQ_slice,
                                            tdQrdS_slice[kphase_coord],
                                            tdQrKT_slice[kphase_coord],
                                            tdQtdQ_slice,
                                        )
                                        dsk_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                kt_handle.release()
                            ds_handle.release()
                        dq_handle.commit()
                work_tile = tile_sched.advance_to_next_work()
            # End of persistent scheduler loop
            mma_s_producer.tail()
            mma_dp_producer.tail()
            mma_dq_producer.tail()

        # Softmax and dSoftmax warp
        if warp_idx >= self.compute_warp_ids[0] and warp_idx <= self.compute_warp_ids[-1]:
            # increase register after decreasing
            cute.arch.warpgroup_reg_alloc(self.num_regs_compute)
            while work_tile.is_valid_tile:
                curr_block_coord = work_tile.tile_idx
                mma_block_coord = (
                    curr_block_coord[0] // cute.size(qk_tiled_mma.thr_id.shape),
                    curr_block_coord[1],
                    curr_block_coord[2],
                )
                batch_coord = curr_block_coord[2][1]
                seqlen_q = mQ_qdl.shape[0]
                seqlen_k = mK_kdl.shape[0]
                cuseqlen_q = Int32(0)
                is_valid_q = True
                if cutlass.const_expr(cum_seqlen_q is not None):
                    cuseqlen_q = cum_seqlen_q[batch_coord]
                    seqlen_q = cum_seqlen_q[batch_coord + 1] - cuseqlen_q
                    is_valid_q = FmhaStaticTileScheduler.check_valid_work_for_seqlen_q(
                        self.qk_mma_tiler[0],
                        mma_block_coord[0],
                        seqlen_q,
                    )
                if cutlass.const_expr(cum_seqlen_k is not None):
                    cuseqlen_k = cum_seqlen_k[batch_coord]
                    seqlen_k = cum_seqlen_k[batch_coord + 1] - cuseqlen_k
                start_count, trip_count = FusedMask.get_trip_start_count_via_block_info(
                    mma_block_coord,
                    self.qk_mma_tiler,
                    seqlen_q,
                    seqlen_k,
                    self.is_causal,
                    self.is_local,
                    window_size_left,
                    window_size_right,
                )
                is_valid_k = trip_count > 0
                has_work = is_valid_q and is_valid_k

                if has_work:
                    end_count = start_count + trip_count
                    if cutlass.const_expr(self.use_semantic_trip_range):
                        n_block_min_causal_local_mask, n_block_min_before_local_mask = (
                            FusedMask.get_trip_mask_bounds_via_block_info(
                                mma_block_coord,
                                self.qk_mma_tiler,
                                seqlen_q,
                                seqlen_k,
                                self.is_causal,
                                self.is_local,
                                window_size_left,
                                window_size_right,
                            )
                        )

                    cS_base = cute.make_identity_tensor(
                        (self.qk_mma_tiler[0], self.qk_mma_tiler[1])
                    )
                    cS = cute.domain_offset((mma_block_coord[0] * self.qk_mma_tiler[0], 0), cS_base)
                    tScS = qk_thr_mma.partition_C(cS)

                    cdP_base = cute.make_identity_tensor(
                        (self.dov_mma_tiler[0], self.dov_mma_tiler[1])
                    )
                    cdP = cute.domain_offset(
                        (mma_block_coord[0] * self.dov_mma_tiler[0], 0), cdP_base
                    )
                    tdPcdP = dov_thr_mma.partition_C(cdP)

                    lse_handle = load_lse_consumer.wait_and_advance()
                    sum_odo_handle = load_sum_odo_consumer.wait_and_advance()
                    for step in cutlass.range(start_count, end_count, 1, unroll=1):
                        cS_iter = cute.domain_offset((0, step * self.qk_mma_tiler[1]), cS)
                        tScS_iter = qk_thr_mma.partition_C(cS_iter)

                        cdP_iter = cute.domain_offset((0, step * self.dov_mma_tiler[1]), cdP)

                        tdPcdP_iter = dov_thr_mma.partition_C(cdP_iter)

                        # Si, dPi -> dSi
                        if cutlass.const_expr(self.use_semantic_trip_range):
                            need_apply_mask = (
                                step >= n_block_min_causal_local_mask
                                or step < n_block_min_before_local_mask
                            )
                        else:
                            need_apply_mask = step == end_count - 1
                        mma_s_consumer, mma_dp_consumer, ds_mma_producer = self.compute_step(
                            (need_apply_mask, window_size_left, window_size_right),
                            (
                                seqlen_q,
                                seqlen_k,
                                scale_softmax,
                                batch_coord,
                                curr_block_coord[0],
                                varlen,
                            ),
                            (tStS, tScS_iter, tdPtdP, tdPcdP_iter, sLSE, sSum_OdO, sdS_mat),
                            (
                                mma_s_consumer,
                                mma_dp_consumer,
                                ds_mma_producer,
                                lse_handle,
                                sum_odo_handle,
                            ),
                            step,
                        )
                    lse_handle.release()
                    sum_odo_handle.release()

                work_tile = tile_sched.advance_to_next_work()
            ds_mma_producer.tail()

        # ///////////////////////////////////////////////////////////////////////////////
        #  Epilogue
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx >= self.epilogue_warp_ids[0] and warp_idx <= self.epilogue_warp_ids[-1]:
            cute.arch.warpgroup_reg_dealloc(self.num_regs_epilogue)

            while work_tile.is_valid_tile:
                curr_block_coord = work_tile.tile_idx
                mma_block_coord = (
                    curr_block_coord[0] // cute.size(qk_tiled_mma.thr_id.shape),
                    curr_block_coord[1],
                    curr_block_coord[2],
                )
                batch_coord = curr_block_coord[2][1]
                # cute.printf("batch_coord={}", batch_coord)
                seqlen_q = mQ_qdl.shape[0]
                seqlen_k = mK_kdl.shape[0]
                cuseqlen_q = Int32(0)
                is_valid_q = True
                if cutlass.const_expr(cum_seqlen_q is not None):
                    cuseqlen_q = cum_seqlen_q[batch_coord]
                    seqlen_q = cum_seqlen_q[batch_coord + 1] - cuseqlen_q
                    is_valid_q = FmhaStaticTileScheduler.check_valid_work_for_seqlen_q(
                        self.qk_mma_tiler[0],
                        mma_block_coord[0],
                        seqlen_q,
                    )
                if cutlass.const_expr(cum_seqlen_k is not None):
                    cuseqlen_k = cum_seqlen_k[batch_coord]
                    seqlen_k = cum_seqlen_k[batch_coord + 1] - cuseqlen_k
                seqlen_kv_loop_start, seqlen_kv_loop_steps = (
                    FusedMask.get_trip_start_count_via_block_info(
                        mma_block_coord,
                        self.qk_mma_tiler,
                        seqlen_q,
                        seqlen_k,
                        self.is_causal,
                        self.is_local,
                        window_size_left,
                        window_size_right,
                    )
                )
                is_valid_k = seqlen_kv_loop_steps > 0
                has_work = is_valid_q and is_valid_k

                mdQ_qdl_eff = mdQ_qdl
                mdQ_tma_eff = mdQ_tma
                if cutlass.const_expr(cum_seqlen_q is not None):
                    block_offset_dQ = (cuseqlen_q, Int32(0), ((Int32(0), Int32(0)), Int32(0)))
                    mdQ_qdl_eff = cute.domain_offset(block_offset_dQ, mdQ_qdl)
                    mdQ_tma_eff = cute.domain_offset(block_offset_dQ, mdQ_tma)

                # (bM, bN, loopM, loopN, loopL)
                gdQ_qdl = cute.flat_divide(
                    mdQ_qdl_eff, cute.select(self.dsk_block_tiler, mode=[0, 1])
                )
                cdQ_qdl = cute.flat_divide(
                    cute.make_identity_tensor(mdQ_qdl_eff.shape),
                    cute.select(self.dsk_block_tiler, mode=[0, 1]),
                )

                gdQ_staged = gdQ_qdl[None, None, curr_block_coord[0], None, curr_block_coord[2]]
                cdQ_staged = cdQ_qdl[None, None, curr_block_coord[0], None, curr_block_coord[2]]

                gdQ_tma_qdl = cute.flat_divide(
                    mdQ_tma_eff, cute.select(self.dsk_block_tiler, mode=[0, 1])
                )
                gdQ_tma_staged = gdQ_tma_qdl[
                    None, None, curr_block_coord[0], None, curr_block_coord[2]
                ]

                if has_work:
                    # dQ TMEM to GMEM
                    mma_dq_consumer = self.dQ_epilogue(
                        seqlen_q,
                        curr_block_coord[0],
                        (mma_dq_consumer, gdQ_staged, cdQ_staged, tdQtdQ_staged),
                        self.epi_tile,
                        (tma_atom_dQ, gdQ_tma_staged, s_epi_dQ, varlen),
                    )
                elif is_valid_q:
                    self.dQ_epilogue_write_zero(
                        seqlen_q,
                        gdQ_staged,
                        cdQ_staged,
                    )

                work_tile = tile_sched.advance_to_next_work()
            # NOTE: tmem.free() moved to kernel end to enable cluster-wide sync

        # ///////////////////////////////////////////////////////////////////////////////
        #  Scheduler Warp (only for CLC dynamic scheduler)
        # ///////////////////////////////////////////////////////////////////////////////
        if cutlass.const_expr(self.use_clc_scheduler):
            is_first_cta_in_cluster = cta_rank_in_cluster == 0

            if warp_idx == self.sched_warp_id and is_first_cta_in_cluster:
                cute.arch.warpgroup_reg_dealloc(self.num_regs_other)
                while work_tile.is_valid_tile:
                    tile_sched.prefetch_next_work()
                    work_tile = tile_sched.advance_to_next_work()
                tile_sched.producer_tail()

        # ///////////////////////////////////////////////////////////////////////////////
        #  Empty warps reg dealloc
        # ///////////////////////////////////////////////////////////////////////////////
        if cutlass.const_expr(self.use_clc_scheduler):
            if warp_idx > self.load_warp_id:
                if not (warp_idx == self.sched_warp_id and is_first_cta_in_cluster):
                    cute.arch.warpgroup_reg_dealloc(self.num_regs_other)
        else:
            if warp_idx > self.load_warp_id:
                cute.arch.warpgroup_reg_dealloc(self.num_regs_other)

        # ///////////////////////////////////////////////////////////////////////////////
        #  Cooperative TMEM Deallocation (2CTA)
        # ///////////////////////////////////////////////////////////////////////////////
        # All warps (including scheduler) have finished by this point.
        # Cluster-wide sync ensures both CTAs reach here before dealloc.
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        tmem.relinquish_alloc_permit()
        tmem.free(tmem_ptr)

        return

    @cute.jit
    def compute_step(
        self,
        mask_args: Tuple,
        value_args: Tuple,
        tensor_args: Tuple,
        pipeline_args: Tuple,
        step: Int32,
    ) -> Tuple[Float32, Float32, pipeline.PipelineConsumer, pipeline.PipelineProducer]:
        need_apply_mask, window_size_left, window_size_right = mask_args
        seqlen_q, seqlen_k, scale_softmax, batch_coord, block_m_idx, varlen = value_args
        tStS, tScS, tdPtdP, tdPcdP, sLSE, sSum_OdO, sdS_mat = tensor_args
        mma_s_consumer, mma_dp_consumer, ds_mma_producer, lse_handle, sum_odo_handle = pipeline_args

        bidx = block_m_idx
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * len(self.compute_warp_ids))
        s_handle = mma_s_consumer.wait_and_advance()
        tStS_slice = tStS[(None, None), 0, 0, s_handle.index]
        tScS_slice = tScS[(None, None), 0, 0]
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition(16)), self.acc_dtype
        )
        tmem_tiled_load = tcgen05.make_tmem_copy(tmem_load_atom, tStS_slice)
        thr_load = tmem_tiled_load.get_slice(thread_idx)
        tTMEM_LOADtS = thr_load.partition_S(tStS_slice)
        tTMEM_LOADcS = thr_load.partition_D(tScS_slice)
        tTMEM_LOADrS = cute.make_rmem_tensor(tTMEM_LOADcS.shape, self.acc_dtype)
        cute.copy(tmem_tiled_load, tTMEM_LOADtS, tTMEM_LOADrS)
        cute.arch.fence_view_async_tmem_load()
        s_handle.release()
        if need_apply_mask:
            FusedMask.apply_mask_via_causal_local(
                tTMEM_LOADrS,
                tTMEM_LOADcS,
                seqlen_q,
                seqlen_k,
                self.use_semantic_trip_range,
                self.is_causal,
                self.is_local,
                window_size_left,
                window_size_right,
            )

        log2_e = cutlass.Float32(math.log2(math.e))
        softmax_scale_log2_e = scale_softmax * log2_e
        tTMEM_STORErP = cute.make_rmem_tensor(tTMEM_LOADrS.shape, self.q_dtype)
        for k in cutlass.range(0, cute.size(tTMEM_LOADrS), 2, unroll_full=True):
            lse = (
                -sLSE[
                    cute.get(tTMEM_LOADcS[k], mode=[0]) - bidx * self.cta_tiler[0],
                    lse_handle.index,
                ],
                -sLSE[
                    cute.get(tTMEM_LOADcS[k + 1], mode=[0]) - bidx * self.cta_tiler[0],
                    lse_handle.index,
                ],
            )
            tTMEM_LOADrS[k], tTMEM_LOADrS[k + 1] = cute.arch.fma_packed_f32x2(
                (tTMEM_LOADrS[k], tTMEM_LOADrS[k + 1]),
                (softmax_scale_log2_e, softmax_scale_log2_e),
                lse,
            )
            tTMEM_LOADrS[k] = cute.math.exp2(tTMEM_LOADrS[k], fastmath=True)
            tTMEM_LOADrS[k + 1] = cute.math.exp2(tTMEM_LOADrS[k + 1], fastmath=True)

        dp_handle = mma_dp_consumer.wait_and_advance()
        tdPtdP_slice = tdPtdP[(None, None), 0, 0, dp_handle.index]
        tdPcdP_slice = tdPcdP[(None, None), 0, 0]
        thr_load = tmem_tiled_load.get_slice(thread_idx)
        tTMEM_LOADtdP = thr_load.partition_S(tdPtdP_slice)
        tTMEM_LOADcdP = thr_load.partition_D(tdPcdP_slice)
        tTMEM_LOADrdP = cute.make_rmem_tensor(tTMEM_LOADcdP.shape, self.acc_dtype)
        cute.copy(tmem_tiled_load, tTMEM_LOADtdP, tTMEM_LOADrdP)
        cute.arch.fence_view_async_tmem_load()
        dp_handle.release()
        tTMEM_STORErdP = cute.make_rmem_tensor(tTMEM_LOADrdP.shape, self.q_dtype)

        for k in cutlass.range(0, cute.size(tTMEM_LOADrdP), 2, unroll_full=True):
            dpsum_0 = -sSum_OdO[
                cute.get(tTMEM_LOADcdP[k], mode=[0]) - bidx * self.cta_tiler[0],
                sum_odo_handle.index,
            ]
            dpsum_1 = -sSum_OdO[
                cute.get(tTMEM_LOADcdP[k + 1], mode=[0]) - bidx * self.cta_tiler[0],
                sum_odo_handle.index,
            ]
            tTMEM_LOADrdP[k], tTMEM_LOADrdP[k + 1] = cute.arch.add_packed_f32x2(
                (tTMEM_LOADrdP[k], tTMEM_LOADrdP[k + 1]),
                (dpsum_0, dpsum_1),
            )
            tTMEM_LOADrdP[k], tTMEM_LOADrdP[k + 1] = cute.arch.mul_packed_f32x2(
                (tTMEM_LOADrdP[k], tTMEM_LOADrdP[k + 1]), (tTMEM_LOADrS[k], tTMEM_LOADrS[k + 1])
            )
            tTMEM_LOADrdP[k], tTMEM_LOADrdP[k + 1] = cute.arch.mul_packed_f32x2(
                (tTMEM_LOADrdP[k], tTMEM_LOADrdP[k + 1]), (scale_softmax, scale_softmax)
            )
        dp_vec = tTMEM_LOADrdP.load()
        tTMEM_STORErdP.store(dp_vec.to(self.q_dtype))

        ds_handle = ds_mma_producer.acquire_and_advance()
        m_off = bidx * self.cta_tiler[0]
        n_off = step * self.dov_mma_tiler[1]
        for k in cutlass.range_constexpr(cute.size(tTMEM_STORErdP)):
            c = tTMEM_LOADcdP[k]
            sdS_mat[cute.get(c, mode=[0]) - m_off, cute.get(c, mode=[1]) - n_off, ds_handle.index] = tTMEM_STORErdP[k]
        cute.arch.fence_view_async_shared()
        ds_handle.commit()
        return mma_s_consumer, mma_dp_consumer, ds_mma_producer

    @cute.jit
    def dQ_epilogue(
        self,
        seqlen_q: int,
        block_m_idx: Int32,
        dq_args: Tuple,
        epi_tile: cute.Tile,
        tma_args: Tuple,
    ) -> Tuple[pipeline.PipelineConsumer, pipeline.PipelineProducer]:
        (mma_dq_consumer, gdQ_staged, cdQ_staged, tdQtdQ_staged) = dq_args
        tma_atom_dQ, gdQ_tma_staged, s_epi_dQ, varlen = tma_args
        dq_handle = mma_dq_consumer.wait_and_advance()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cute.arch.fence_view_async_shared()

        epi_cols_dQ = math.gcd(128 // (self.dq_dtype.width // 8), epi_tile[1])
        num_epi_stages_dQ = epi_tile[1] // epi_cols_dQ
        epi_tile_dQ = (epi_tile[0], epi_cols_dQ)
        leader_warp = (cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4) == 0
        use_tma_store = True if cutlass.const_expr(not varlen) else (
            (block_m_idx + Int32(1)) * Int32(self.cta_tiler[0]) <= seqlen_q
        )

        for iter in cutlass.range(self.iterations_dsk):
            tdQtdQ = tdQtdQ_staged[(None, None), 0, 0, iter]
            tdQtdQ_epi = cute.zipped_divide(tdQtdQ, epi_tile)
            tidx, _, _ = cute.arch.thread_idx()
            thread_idx = tidx % (self.threads_per_warp * len(self.epilogue_warp_ids))
            tmem_copy_atom = cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype
            )
            tiled_tmem_load = tcgen05.make_tmem_copy(tmem_copy_atom, tdQtdQ_epi)
            thr_tmem_load = tiled_tmem_load.get_slice(thread_idx)
            tTMEM_LOADtdQ = thr_tmem_load.partition_S(tdQtdQ_epi)

            if use_tma_store:
                cdQ_local = cute.make_identity_tensor(epi_tile)
                cdQ_local_epi = cute.zipped_divide(cdQ_local, epi_tile)
                tTMEM_LOADcdQ_local = thr_tmem_load.partition_D(cdQ_local_epi)
                gdQ_tma = gdQ_tma_staged[None, None, iter]
                gdQ_tma_epi = cute.local_tile(gdQ_tma, epi_tile_dQ, (0, None))
                sdQ_stage = s_epi_dQ[None, None, 0]

                for stage_k in cutlass.range_constexpr(num_epi_stages_dQ):
                    for i in cutlass.range(cute.size(tTMEM_LOADtdQ, mode=[1]), unroll_full=True):
                        tTMEM_LOADtdQ_i = tTMEM_LOADtdQ[None, i, 0]
                        tTMEM_LOADcdQ_i_local = tTMEM_LOADcdQ_local[None, i, 0]
                        tTMrdQ = cute.make_rmem_tensor(tTMEM_LOADcdQ_i_local.shape, self.acc_dtype)
                        cute.copy(tiled_tmem_load, tTMEM_LOADtdQ_i, tTMrdQ)
                        tSMrdQ = cute.make_rmem_tensor(tTMrdQ.shape, self.q_dtype)
                        dq_vec = tTMrdQ.load()
                        tSMrdQ.store(dq_vec.to(self.q_dtype))
                        for j in cutlass.range_constexpr(cute.size(tTMEM_LOADcdQ_i_local)):
                            c = tTMEM_LOADcdQ_i_local[j]
                            m_pos = c[0]
                            n_pos = c[1]
                            if n_pos // epi_cols_dQ == stage_k:
                                s_epi_dQ[m_pos, n_pos % epi_cols_dQ, 0] = tSMrdQ[j]

                    cute.arch.fence_view_async_shared()
                    cute.arch.barrier(barrier_id=3, number_of_threads=128)

                    if leader_warp:
                        gdQ_stage = gdQ_tma_epi[None, None, stage_k]
                        td_sdQ, td_gdQ = cpasync.tma_partition(
                            tma_atom_dQ,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(sdQ_stage, 0, 2),
                            cute.group_modes(gdQ_stage, 0, 2),
                        )
                        cute.copy(tma_atom_dQ, td_sdQ, td_gdQ)
                        cute.arch.cp_async_bulk_commit_group()
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                    # Non-issuing threads must not rotate the SMEM buffer
                    # until the leader warp's TMA read has completed.
                    cute.arch.barrier(barrier_id=3, number_of_threads=128)
            else:
                gdQ = gdQ_staged[None, None, iter]
                cdQ = cdQ_staged[None, None, iter]
                cdQ_epi = cute.zipped_divide(cdQ, epi_tile)
                gdQ_epi = cute.zipped_divide(gdQ, epi_tile)
                tTMEM_LOADgdQ = thr_tmem_load.partition_D(gdQ_epi)
                tTMEM_LOADcdQ = thr_tmem_load.partition_D(cdQ_epi)
                for i in cutlass.range(cute.size(tTMEM_LOADtdQ, mode=[1]), unroll_full=True):
                    tTMEM_LOADtdQ_i = tTMEM_LOADtdQ[None, i, 0]
                    tTMEM_LOADgdQ_i = tTMEM_LOADgdQ[None, i, 0]
                    tTMEM_LOADcdQ_i = tTMEM_LOADcdQ[None, i, 0]
                    tTMrdQ = cute.make_rmem_tensor(tTMEM_LOADcdQ_i.shape, self.acc_dtype)
                    cute.copy(tiled_tmem_load, tTMEM_LOADtdQ_i, tTMrdQ)
                    tSMrdQ = cute.make_rmem_tensor(tTMrdQ.shape, self.q_dtype)
                    dq_vec = tTMrdQ.load()
                    tSMrdQ.store(dq_vec.to(self.q_dtype))
                    if cute.elem_less(tTMEM_LOADcdQ_i[0][0], seqlen_q):
                        cute.autovec_copy(tSMrdQ, tTMEM_LOADgdQ_i)
        dq_handle.release()
        return mma_dq_consumer

    @cute.jit
    def dQ_epilogue_write_zero(
        self,
        seqlen_q,
        gdQ_staged,
        cdQ_staged,
    ):
        num_epi_threads = self.threads_per_warp * len(self.epilogue_warp_ids)
        tidx = cute.arch.thread_idx()[0] % num_epi_threads

        tiled_copy_r2g = fa_copy_utils.tiled_copy_2d(
            self.dq_dtype, cute.size(gdQ_staged.shape[1]), num_epi_threads
        )

        thr_copy_r2g = tiled_copy_r2g.get_slice(tidx)
        tdQgdQ_staged = thr_copy_r2g.partition_D(gdQ_staged)
        tdQcdQ_staged = thr_copy_r2g.partition_D(cdQ_staged)

        tdQrdQ = cute.make_rmem_tensor_like(tdQgdQ_staged[None, 0, None, 0])
        tdQrdQ.fill(self.dq_dtype(0.0))

        for iter in cutlass.range(self.iterations_dsk, unroll_full=True):
            tdQgdQ = tdQgdQ_staged[None, None, None, iter]
            tdQcdQ = tdQcdQ_staged[None, None, None, iter]
            for m in cutlass.range(cute.size(tdQgdQ.shape[1]), unroll_full=True):
                if cute.elem_less(tdQcdQ[0, m, 0][0], seqlen_q):
                    cute.autovec_copy(tdQrdQ, tdQgdQ[None, m, None])


class Sm100D512BackwardDKDVFastKernel:
    """2-CTA SM100 Causal D=512 GQA dK/dV kernel with 4-stage unified streaming ring & LPT K-first grid."""

    def __init__(self, acc_dtype=Float32, d_chunk: int = 128, is_causal: bool = True):
        self.acc_dtype = acc_dtype
        self.tile_shape_Q = 128
        self.tile_shape_K = 64
        self.head_dim = 512
        self.d_chunk = d_chunk
        self.num_d_chunks = self.head_dim // d_chunk  # 4
        self.cta_tiler = (self.tile_shape_Q, self.tile_shape_K, self.head_dim)
        self.KQ_mma_tiler = (self.tile_shape_K * 2, self.tile_shape_Q, d_chunk)    # (128, 128, 128)
        self.VdO_mma_tiler = (self.tile_shape_K * 2, self.tile_shape_Q, d_chunk)   # (128, 128, 128)
        self.PdO_mma_tiler = (self.tile_shape_K * 2, d_chunk, self.tile_shape_Q)   # (128, 128, 128)
        self.dSQ_mma_tiler = (self.tile_shape_K * 2, d_chunk, self.tile_shape_Q)   # (128, 128, 128)
        self.cluster_shape_mn = (2, 1)
        self.is_causal = is_causal

        self.compute_warp_ids = (0, 1, 2, 3, 4, 5, 6, 7)
        self.num_compute_warps = 8
        self.mma_warp_id = 8
        self.load_warp_id = 9
        self.empty_warp_ids = (10, 11)
        self.threads_per_warp = 32
        self.threads_per_cta = self.threads_per_warp * 12  # 384 threads
        self.tmem_alloc_cols = SM100_TMEM_CAPACITY_COLUMNS  # 512

        self.cta_sync_bar_id = 0
        self.tmem_alloc_sync_bar_id = 1
        self.compute_sync_bar_id = 2

        self.tmem_dV_offset = 0
        self.tmem_dK_hi_offset = 256
        self.tmem_S_offset = 384
        self.tmem_dP_offset = 448
        self.tmem_dK_lo_offset = 384

        self.num_regs_compute = 176
        self.num_regs_other = 56
        self.buffer_align_bytes = 1024
        self.stream_stages = 4
        self.half_stages = 2

    @cute.jit
    def __call__(
        self,
        Q: cute.Tensor,
        K: cute.Tensor,
        V: cute.Tensor,
        dK: cute.Tensor,
        dV: cute.Tensor,
        dO: cute.Tensor,
        scaled_LSE: cute.Tensor,
        sum_OdO: cute.Tensor,
        cum_seqlen_q: Optional[cute.Tensor],
        cum_seqlen_k: Optional[cute.Tensor],
        max_seqlen_k: Optional[Int32],
        scale_softmax: Float32,
        stream: cuda.CUstream,
    ):
        h_r = Q.shape[3]
        h_k = Q.shape[2]
        if cutlass.const_expr(cum_seqlen_k is not None):
            b = cum_seqlen_k.shape[0] - 1
        elif cutlass.const_expr(cum_seqlen_q is not None):
            b = cum_seqlen_q.shape[0] - 1
        else:
            b = Q.shape[0]
        S_Q = Q.shape[1]
        S_K = K.shape[1]
        D = Q.shape[4]
        hb = ((h_r, h_k), b)
        problem_shape = (S_Q, S_K, D, hb)

        q_b_stride = 0 if cutlass.const_expr(cum_seqlen_q is not None) else cute.assume(Q.stride[0], divby=64)
        k_b_stride = 0 if cutlass.const_expr(cum_seqlen_k is not None) else cute.assume(K.stride[0], divby=64)
        v_b_stride = 0 if cutlass.const_expr(cum_seqlen_k is not None) else cute.assume(V.stride[0], divby=64)
        do_b_stride = 0 if cutlass.const_expr(cum_seqlen_q is not None) else cute.assume(dO.stride[0], divby=64)
        dk_b_stride = 0 if cutlass.const_expr(cum_seqlen_k is not None) else cute.assume(dK.stride[0], divby=64)
        dv_b_stride = 0 if cutlass.const_expr(cum_seqlen_k is not None) else cute.assume(dV.stride[0], divby=64)

        Q_3 = cute.make_tensor(Q.iterator, cute.make_layout((S_Q, D, hb), stride=(cute.assume(Q.stride[1], divby=64), Q.stride[4], ((Q.stride[3], Q.stride[2]), q_b_stride))))
        K_3 = cute.make_tensor(K.iterator, cute.make_layout((S_K, D, hb), stride=(cute.assume(K.stride[1], divby=64), K.stride[4], ((0, K.stride[2]), k_b_stride))))
        V_3 = cute.make_tensor(V.iterator, cute.make_layout((S_K, D, hb), stride=(cute.assume(V.stride[1], divby=64), V.stride[4], ((0, V.stride[2]), v_b_stride))))
        dO_3 = cute.make_tensor(dO.iterator, cute.make_layout((S_Q, D, hb), stride=(cute.assume(dO.stride[1], divby=64), dO.stride[4], ((dO.stride[3], dO.stride[2]), do_b_stride))))
        QT_3 = cute.make_tensor(Q_3.iterator, cute.make_layout((D, S_Q, hb), stride=(Q_3.stride[1], Q_3.stride[0], Q_3.stride[2])))
        dOT_3 = cute.make_tensor(dO_3.iterator, cute.make_layout((D, S_Q, hb), stride=(dO_3.stride[1], dO_3.stride[0], dO_3.stride[2])))
        dK_3 = cute.make_tensor(dK.iterator, cute.make_layout((S_K, D, hb), stride=(cute.assume(dK.stride[1], divby=64), dK.stride[4], ((0, dK.stride[2]), dk_b_stride))))
        dV_3 = cute.make_tensor(dV.iterator, cute.make_layout((S_K, D, hb), stride=(cute.assume(dV.stride[1], divby=64), dV.stride[4], ((0, dV.stride[2]), dv_b_stride))))
        LSE = cute.make_tensor(scaled_LSE.iterator, scaled_LSE.layout)
        Sum_OdO = cute.make_tensor(sum_OdO.iterator, sum_OdO.layout)

        cta_group = tcgen05.CtaGroup.TWO
        KQ_tiled_mma = sm100_utils.make_trivial_tiled_mma(Q.element_type, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K, self.acc_dtype, cta_group, self.KQ_mma_tiler[:2])
        VdO_tiled_mma = sm100_utils.make_trivial_tiled_mma(V.element_type, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K, self.acc_dtype, cta_group, self.VdO_mma_tiler[:2])
        PdO_tiled_mma = sm100_utils.make_trivial_tiled_mma(Q.element_type, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.MN, self.acc_dtype, cta_group, self.PdO_mma_tiler[:2])
        dSQ_tiled_mma = sm100_utils.make_trivial_tiled_mma(Q.element_type, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.MN, self.acc_dtype, cta_group, self.dSQ_mma_tiler[:2])

        atom_thr_size = cute.size(KQ_tiled_mma.thr_id.shape)
        self.cluster_shape_mnk = (*self.cluster_shape_mn, 1)
        cluster_layout_vmnk = cute.tiled_divide(cute.make_layout(self.cluster_shape_mnk), (atom_thr_size,))

        K_smem_layout_staged = sm100_utils.make_smem_layout_a(KQ_tiled_mma, self.KQ_mma_tiler, K.element_type, self.num_d_chunks)
        V_smem_layout_staged = sm100_utils.make_smem_layout_a(VdO_tiled_mma, self.VdO_mma_tiler, V.element_type, self.num_d_chunks)
        Q_smem_layout_staged = sm100_utils.make_smem_layout_b(KQ_tiled_mma, self.KQ_mma_tiler, Q.element_type, self.stream_stages)
        dO_smem_layout_staged = sm100_utils.make_smem_layout_b(VdO_tiled_mma, self.VdO_mma_tiler, dO.element_type, self.stream_stages)
        P_smem_layout_staged = sm100_utils.make_smem_layout_a(PdO_tiled_mma, self.PdO_mma_tiler, Q.element_type, 1)
        dOT_smem_layout_staged = sm100_utils.make_smem_layout_b(PdO_tiled_mma, self.PdO_mma_tiler, dO.element_type, self.stream_stages)
        dST_smem_layout_staged = sm100_utils.make_smem_layout_a(dSQ_tiled_mma, self.dSQ_mma_tiler, Q.element_type, 1)
        QT_smem_layout_staged = sm100_utils.make_smem_layout_b(dSQ_tiled_mma, self.dSQ_mma_tiler, Q.element_type, self.stream_stages)
        P_epi_layout = sm100_utils.make_smem_layout_epi(Q.element_type, utils.LayoutEnum.ROW_MAJOR, (self.tile_shape_K, self.tile_shape_Q), 1)
        LSE_smem_layout = cute.make_layout((self.tile_shape_Q, 2))
        sum_OdO_smem_layout = cute.make_layout((self.tile_shape_Q, 2))

        tma_load_op = cpasync.CopyBulkTensorTileG2SOp(cta_group)
        K_smem_layout = cute.select(K_smem_layout_staged, mode=[0, 1, 2])
        V_smem_layout = cute.select(V_smem_layout_staged, mode=[0, 1, 2])
        Q_smem_layout = cute.select(Q_smem_layout_staged, mode=[0, 1, 2])
        dO_smem_layout = cute.select(dO_smem_layout_staged, mode=[0, 1, 2])
        dOT_smem_layout = cute.select(dOT_smem_layout_staged, mode=[0, 1, 2])
        QT_smem_layout = cute.select(QT_smem_layout_staged, mode=[0, 1, 2])

        tma_atom_K, tma_tensor_K = cute.nvgpu.make_tiled_tma_atom_A(tma_load_op, K_3, K_smem_layout, self.KQ_mma_tiler, KQ_tiled_mma, cluster_layout_vmnk.shape)
        tma_atom_V, tma_tensor_V = cute.nvgpu.make_tiled_tma_atom_A(tma_load_op, V_3, V_smem_layout, self.VdO_mma_tiler, VdO_tiled_mma, cluster_layout_vmnk.shape)
        tma_atom_Q, tma_tensor_Q = cute.nvgpu.make_tiled_tma_atom_B(tma_load_op, Q_3, Q_smem_layout, self.KQ_mma_tiler, KQ_tiled_mma, cluster_layout_vmnk.shape)
        tma_atom_dO, tma_tensor_dO = cute.nvgpu.make_tiled_tma_atom_B(tma_load_op, dO_3, dO_smem_layout, self.VdO_mma_tiler, VdO_tiled_mma, cluster_layout_vmnk.shape)
        tma_atom_dOT, tma_tensor_dOT = cute.nvgpu.make_tiled_tma_atom_B(tma_load_op, dOT_3, dOT_smem_layout, self.PdO_mma_tiler, PdO_tiled_mma, cluster_layout_vmnk.shape)
        tma_atom_QT, tma_tensor_QT = cute.nvgpu.make_tiled_tma_atom_B(tma_load_op, QT_3, QT_smem_layout, self.dSQ_mma_tiler, dSQ_tiled_mma, cluster_layout_vmnk.shape)

        self.tma_copy_K_bytes = cute.size_in_bytes(K.element_type, K_smem_layout) * atom_thr_size
        self.tma_copy_V_bytes = cute.size_in_bytes(V.element_type, V_smem_layout) * atom_thr_size
        self.tma_copy_stream_bytes = cute.size_in_bytes(Q.element_type, Q_smem_layout) * atom_thr_size

        @cute.struct
        class SharedStorage:
            sK: cute.struct.Align[cute.struct.MemRange[K.element_type, cute.cosize(K_smem_layout_staged)], self.buffer_align_bytes]
            sV: cute.struct.Align[cute.struct.MemRange[V.element_type, cute.cosize(V_smem_layout_staged)], self.buffer_align_bytes]
            sStream: cute.struct.Align[cute.struct.MemRange[Q.element_type, cute.cosize(Q_smem_layout_staged)], self.buffer_align_bytes]
            sP: cute.struct.Align[cute.struct.MemRange[Q.element_type, cute.cosize(P_smem_layout_staged)], self.buffer_align_bytes]
            sdST: cute.struct.Align[cute.struct.MemRange[Q.element_type, cute.cosize(dST_smem_layout_staged)], self.buffer_align_bytes]
            sLSE: cute.struct.Align[cute.struct.MemRange[self.acc_dtype, cute.cosize(LSE_smem_layout)], 16]
            sSum_OdO: cute.struct.Align[cute.struct.MemRange[self.acc_dtype, cute.cosize(sum_OdO_smem_layout)], 16]
            load_mma_stream_mbar_ptr: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.half_stages * 2], 8]
            load_mma_K_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_d_chunks * 2]
            load_mma_V_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_d_chunks * 2]
            load_compute_lse_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 4]
            load_compute_sum_OdO_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 4]
            mma_compute_S_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
            mma_compute_dP_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
            compute_mma_P_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
            compute_mma_dS_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
            mma_compute_dK01_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
            mma_compute_dKdV_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_holding_buf: cutlass.Int32
            tmem_dealloc_mbar_ptr: cute.Int64

        self.shared_storage = SharedStorage
        grid_s_k = max_seqlen_k if cutlass.const_expr(max_seqlen_k is not None) else S_K
        num_k_clusters = cute.ceil_div(grid_s_k, self.tile_shape_K * 2)
        grid = (num_k_clusters * b * 2, h_k, 1)

        self.dkdv_kernel(
            KQ_tiled_mma, VdO_tiled_mma, PdO_tiled_mma, dSQ_tiled_mma,
            tma_atom_K, tma_tensor_K, K_3,
            tma_atom_V, tma_tensor_V,
            tma_atom_Q, tma_tensor_Q, Q_3,
            tma_atom_dO, tma_tensor_dO,
            tma_atom_dOT, tma_tensor_dOT,
            tma_atom_QT, tma_tensor_QT,
            dK_3, dV_3, LSE, Sum_OdO, cum_seqlen_q, cum_seqlen_k,
            scale_softmax, problem_shape,
            cluster_layout_vmnk,
            K_smem_layout_staged, V_smem_layout_staged,
            Q_smem_layout_staged, dO_smem_layout_staged,
            dOT_smem_layout_staged, QT_smem_layout_staged,
            P_smem_layout_staged, dST_smem_layout_staged, P_epi_layout,
            LSE_smem_layout, sum_OdO_smem_layout,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=self.cluster_shape_mnk,
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def dkdv_kernel(
        self,
        KQ_tiled_mma: cute.TiledMma,
        VdO_tiled_mma: cute.TiledMma,
        PdO_tiled_mma: cute.TiledMma,
        dSQ_tiled_mma: cute.TiledMma,
        tma_atom_K: cute.CopyAtom, K_in: cute.Tensor, K_ref: cute.Tensor,
        tma_atom_V: cute.CopyAtom, V_in: cute.Tensor,
        tma_atom_Q: cute.CopyAtom, Q_in: cute.Tensor, Q_ref: cute.Tensor,
        tma_atom_dO: cute.CopyAtom, dO_in: cute.Tensor,
        tma_atom_dOT: cute.CopyAtom, dOT_in: cute.Tensor,
        tma_atom_QT: cute.CopyAtom, QT_in: cute.Tensor,
        dK: cute.Tensor, dV: cute.Tensor,
        LSE_in: cute.Tensor, sum_OdO_in: cute.Tensor,
        cum_seqlen_q: Optional[cute.Tensor],
        cum_seqlen_k: Optional[cute.Tensor],
        scale_softmax: Float32,
        problem_shape: tuple,
        cluster_layout_vmnk: cute.Layout,
        K_smem_layout_staged: cute.ComposedLayout, V_smem_layout_staged: cute.ComposedLayout,
        Q_smem_layout_staged: cute.ComposedLayout, dO_smem_layout_staged: cute.ComposedLayout,
        dOT_smem_layout_staged: cute.ComposedLayout, QT_smem_layout_staged: cute.ComposedLayout,
        P_smem_layout_staged: cute.ComposedLayout, dST_smem_layout_staged: cute.ComposedLayout,
        P_epi_layout: cute.ComposedLayout,
        LSE_smem_layout: cute.Layout, sum_OdO_smem_layout: cute.Layout,
    ):
        bidx, bidy, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        h_k = problem_shape[3][0][1]
        h_r = problem_shape[3][0][0]
        b_size = problem_shape[3][1]
        mma_tile_coord_v = bidx % cute.size(KQ_tiled_mma.thr_id.shape)
        cluster_m = bidx // 2
        mma_tile_coord_m = cluster_m // b_size
        blk_coord_b = cluster_m % b_size
        blk_coord_h_k = bidy
        blk_coord_k = mma_tile_coord_m * 2 + mma_tile_coord_v
        is_leader_cta = mma_tile_coord_v == 0

        if warp_idx == self.load_warp_id:
            cpasync.prefetch_descriptor(tma_atom_K)
            cpasync.prefetch_descriptor(tma_atom_V)
            cpasync.prefetch_descriptor(tma_atom_Q)
            cpasync.prefetch_descriptor(tma_atom_dO)
            cpasync.prefetch_descriptor(tma_atom_dOT)
            cpasync.prefetch_descriptor(tma_atom_QT)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        load_K_p, load_K_c = pipeline.PipelineTmaUmma.create(
            num_stages=self.num_d_chunks, producer_group=make_thread_cooperative_group(1),
            consumer_group=make_thread_cooperative_group(1), tx_count=self.tma_copy_K_bytes,
            barrier_storage=storage.load_mma_K_mbar_ptr.data_ptr(), cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True,
        ).make_participants()
        load_V_p, load_V_c = pipeline.PipelineTmaUmma.create(
            num_stages=self.num_d_chunks, producer_group=make_thread_cooperative_group(1),
            consumer_group=make_thread_cooperative_group(1), tx_count=self.tma_copy_V_bytes,
            barrier_storage=storage.load_mma_V_mbar_ptr.data_ptr(), cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True,
        ).make_participants()
        load_S_p, load_S_c = pipeline.PipelineTmaUmma.create(
            num_stages=self.half_stages, producer_group=make_thread_cooperative_group(1),
            consumer_group=make_thread_cooperative_group(1), tx_count=self.tma_copy_stream_bytes * 2,
            barrier_storage=storage.load_mma_stream_mbar_ptr.data_ptr(), cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True,
        ).make_participants()
        load_LSE_p, load_LSE_c = pipeline.PipelineCpAsync.create(
            num_stages=2, producer_group=make_thread_cooperative_group(32),
            consumer_group=make_thread_cooperative_group(256), barrier_storage=storage.load_compute_lse_mbar_ptr.data_ptr(),
        ).make_participants()
        load_OdO_p, load_OdO_c = pipeline.PipelineCpAsync.create(
            num_stages=2, producer_group=make_thread_cooperative_group(32),
            consumer_group=make_thread_cooperative_group(256), barrier_storage=storage.load_compute_sum_OdO_mbar_ptr.data_ptr(),
        ).make_participants()
        mma_S_p, mma_S_c = pipeline.PipelineUmmaAsync.create(
            num_stages=1, producer_group=make_thread_cooperative_group(1),
            consumer_group=make_thread_cooperative_group(256 * cluster_layout_vmnk.shape[0][0]),
            barrier_storage=storage.mma_compute_S_mbar_ptr.data_ptr(), cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True,
        ).make_participants()
        mma_dP_p, mma_dP_c = pipeline.PipelineUmmaAsync.create(
            num_stages=1, producer_group=make_thread_cooperative_group(1),
            consumer_group=make_thread_cooperative_group(256 * cluster_layout_vmnk.shape[0][0]),
            barrier_storage=storage.mma_compute_dP_mbar_ptr.data_ptr(), cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True,
        ).make_participants()
        cmp_P_p, cmp_P_c = pipeline.PipelineAsyncUmma.create(
            num_stages=1, producer_group=make_thread_cooperative_group(256 * cluster_layout_vmnk.shape[0][0]),
            consumer_group=make_thread_cooperative_group(1),
            barrier_storage=storage.compute_mma_P_mbar_ptr.data_ptr(), cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True,
        ).make_participants()
        cmp_dS_p, cmp_dS_c = pipeline.PipelineAsyncUmma.create(
            num_stages=1, producer_group=make_thread_cooperative_group(256 * cluster_layout_vmnk.shape[0][0]),
            consumer_group=make_thread_cooperative_group(1),
            barrier_storage=storage.compute_mma_dS_mbar_ptr.data_ptr(), cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True,
        ).make_participants()
        mma_dK01_p, mma_dK01_c = pipeline.PipelineUmmaAsync.create(
            num_stages=1, producer_group=make_thread_cooperative_group(1),
            consumer_group=make_thread_cooperative_group(256 * cluster_layout_vmnk.shape[0][0]),
            barrier_storage=storage.mma_compute_dK01_mbar_ptr.data_ptr(), cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True,
        ).make_participants()
        mma_dKdV_p, mma_dKdV_c = pipeline.PipelineUmmaAsync.create(
            num_stages=1, producer_group=make_thread_cooperative_group(1),
            consumer_group=make_thread_cooperative_group(256 * cluster_layout_vmnk.shape[0][0]),
            barrier_storage=storage.mma_compute_dKdV_mbar_ptr.data_ptr(), cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True,
        ).make_participants()

        cute.arch.barrier(barrier_id=self.cta_sync_bar_id, number_of_threads=self.threads_per_cta)

        sK = storage.sK.get_tensor(K_smem_layout_staged.outer, swizzle=K_smem_layout_staged.inner)
        sV = storage.sV.get_tensor(V_smem_layout_staged.outer, swizzle=V_smem_layout_staged.inner)
        sQ = storage.sStream.get_tensor(Q_smem_layout_staged.outer, swizzle=Q_smem_layout_staged.inner)
        sdO = cute.make_tensor(cute.recast_ptr(sQ.iterator, dO_smem_layout_staged.inner, dtype=Q_ref.element_type), dO_smem_layout_staged.outer)
        sdOT = cute.make_tensor(cute.recast_ptr(sQ.iterator, dOT_smem_layout_staged.inner, dtype=Q_ref.element_type), dOT_smem_layout_staged.outer)
        sQT = cute.make_tensor(cute.recast_ptr(sQ.iterator, QT_smem_layout_staged.inner, dtype=Q_ref.element_type), QT_smem_layout_staged.outer)
        sP = storage.sP.get_tensor(P_smem_layout_staged.outer, swizzle=P_smem_layout_staged.inner)
        sdST = storage.sdST.get_tensor(dST_smem_layout_staged.outer, swizzle=dST_smem_layout_staged.inner)
        sP_mat = cute.make_tensor(cute.recast_ptr(sP.iterator, P_epi_layout.inner, dtype=Q_ref.element_type), cute.slice_(P_epi_layout.outer, (None, None, 0)))
        sdST_mat = cute.make_tensor(cute.recast_ptr(sdST.iterator, P_epi_layout.inner, dtype=Q_ref.element_type), cute.slice_(P_epi_layout.outer, (None, None, 0)))
        sLSE = storage.sLSE.get_tensor(LSE_smem_layout)
        sSum_OdO = storage.sSum_OdO.get_tensor(sum_OdO_smem_layout)

        tSTrK = KQ_tiled_mma.make_fragment_A(sK)
        tSTrQ = KQ_tiled_mma.make_fragment_B(sQ)
        tdPTrV = VdO_tiled_mma.make_fragment_A(sV)
        tdPTrdO = VdO_tiled_mma.make_fragment_B(sdO)
        tdVrP = PdO_tiled_mma.make_fragment_A(sP)
        tdVrdOT = PdO_tiled_mma.make_fragment_B(sdOT)
        tdKrdST = dSQ_tiled_mma.make_fragment_A(sdST)
        tdKrQT = dSQ_tiled_mma.make_fragment_B(sQT)

        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=self.tmem_alloc_sync_bar_id, num_threads=self.threads_per_cta)
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf, barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.load_warp_id, is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar_ptr,
        )
        tmem.allocate(self.tmem_alloc_cols)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
        pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)

        KQ_thr = KQ_tiled_mma.get_slice(0)
        VdO_thr = VdO_tiled_mma.get_slice(0)
        PdO_thr = PdO_tiled_mma.get_slice(0)
        dSQ_thr = dSQ_tiled_mma.get_slice(0)

        tSTtST = cute.make_tensor(tmem_ptr + self.tmem_S_offset, KQ_thr.make_fragment_C(cute.append(KQ_thr.partition_shape_C(self.KQ_mma_tiler[:2]), 1)).layout)
        tdPTtdPT = cute.make_tensor(tmem_ptr + self.tmem_dP_offset, VdO_thr.make_fragment_C(cute.append(VdO_thr.partition_shape_C(self.VdO_mma_tiler[:2]), 1)).layout)

        dV_base = PdO_thr.make_fragment_C(PdO_thr.partition_shape_C(self.PdO_mma_tiler[:2]))
        dV_staged_layout = cute.append(dV_base.layout, cute.make_layout(self.num_d_chunks, stride=64))
        tdVtdV = cute.make_tensor(tmem_ptr + self.tmem_dV_offset, dV_staged_layout)

        dK_base = dSQ_thr.make_fragment_C(dSQ_thr.partition_shape_C(self.dSQ_mma_tiler[:2]))
        dK_hi_layout = cute.append(dK_base.layout, cute.make_layout(2, stride=64))
        tdKtdK_hi = cute.make_tensor(tmem_ptr + self.tmem_dK_hi_offset, dK_hi_layout)
        dK_lo_layout = cute.append(dK_base.layout, cute.make_layout(2, stride=64))
        tdKtdK_lo = cute.make_tensor(tmem_ptr + self.tmem_dK_lo_offset, dK_lo_layout)

        q_start = Int32(0)
        k_start = Int32(0)
        Q_len = Q_ref.shape[0]
        K_len = K_ref.shape[0]
        if cutlass.const_expr(cum_seqlen_q is not None):
            q_start = cum_seqlen_q[blk_coord_b]
            Q_len = cum_seqlen_q[blk_coord_b + 1] - q_start
        if cutlass.const_expr(cum_seqlen_k is not None):
            k_start = cum_seqlen_k[blk_coord_b]
            K_len = cum_seqlen_k[blk_coord_b + 1] - k_start
        Q_block_min = Int32(0)
        if cutlass.const_expr(self.is_causal):
            k_min = mma_tile_coord_m * 2
            q_min_tmp = (k_min * self.tile_shape_K + Q_len - K_len) // self.tile_shape_Q
            Q_block_min = max(q_min_tmp, Q_block_min)
        iter_start = Q_block_min
        iter_end = cute.ceil_div(Q_len, self.tile_shape_Q)
        iter_count = (iter_end - iter_start) * h_r
        if mma_tile_coord_m * 2 * self.tile_shape_K >= K_len:
            iter_count = Int32(0)

        pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)

        if iter_count <= 0:
            pass
        elif warp_idx == self.load_warp_id:
            cute.arch.warpgroup_reg_dealloc(self.num_regs_other)
            cta_in_cluster = cluster_layout_vmnk.get_flat_coord(cute.arch.block_idx_in_cluster())
            K_in_eff = K_in
            V_in_eff = V_in
            Q_in_eff = Q_in
            dO_in_eff = dO_in
            dOT_in_eff = dOT_in
            QT_in_eff = QT_in
            LSE_in_eff = LSE_in
            sum_OdO_in_eff = sum_OdO_in
            if cutlass.const_expr(cum_seqlen_k is not None):
                k_off = (k_start, Int32(0), ((Int32(0), Int32(0)), Int32(0)))
                K_in_eff = cute.domain_offset(k_off, K_in)
                V_in_eff = cute.domain_offset(k_off, V_in)
            if cutlass.const_expr(cum_seqlen_q is not None):
                q_off = (q_start, Int32(0), ((Int32(0), Int32(0)), Int32(0)))
                qt_off = (Int32(0), q_start, ((Int32(0), Int32(0)), Int32(0)))
                lse_off = (q_start, ((Int32(0), Int32(0)), Int32(0)))
                Q_in_eff = cute.domain_offset(q_off, Q_in)
                dO_in_eff = cute.domain_offset(q_off, dO_in)
                dOT_in_eff = cute.domain_offset(qt_off, dOT_in)
                QT_in_eff = cute.domain_offset(qt_off, QT_in)
                LSE_in_eff = cute.domain_offset(lse_off, LSE_in)
                sum_OdO_in_eff = cute.domain_offset(lse_off, sum_OdO_in)
            gK = cute.local_tile(K_in_eff, cute.select(self.KQ_mma_tiler, mode=[0, 2]), (None, None, None))
            gV = cute.local_tile(V_in_eff, cute.select(self.VdO_mma_tiler, mode=[0, 2]), (None, None, None))
            gQ = cute.local_tile(Q_in_eff, cute.select(self.KQ_mma_tiler, mode=[1, 2]), (None, None, None))
            gdO = cute.local_tile(dO_in_eff, cute.select(self.VdO_mma_tiler, mode=[1, 2]), (None, None, None))
            gdOT = cute.local_tile(dOT_in_eff, cute.select(self.PdO_mma_tiler, mode=[1, 2]), (None, None, None))
            gQT = cute.local_tile(QT_in_eff, cute.select(self.dSQ_mma_tiler, mode=[1, 2]), (None, None, None))

            tSTgK = KQ_tiled_mma.get_slice(mma_tile_coord_v).partition_A(gK)
            tdPTgV = VdO_tiled_mma.get_slice(mma_tile_coord_v).partition_A(gV)
            tSTgQ = KQ_tiled_mma.get_slice(mma_tile_coord_v).partition_B(gQ)
            tdPTgdO = VdO_tiled_mma.get_slice(mma_tile_coord_v).partition_B(gdO)
            tdVgdOT = PdO_tiled_mma.get_slice(mma_tile_coord_v).partition_B(gdOT)
            tdKgQT = dSQ_tiled_mma.get_slice(mma_tile_coord_v).partition_B(gQT)

            tKsK, tKgK = cpasync.tma_partition(tma_atom_K, cta_in_cluster[2], cute.make_layout(cute.size(cluster_layout_vmnk, mode=[2])), cute.group_modes(sK, 0, 3), cute.group_modes(tSTgK, 0, 3))
            tVsV, tVgV = cpasync.tma_partition(tma_atom_V, cta_in_cluster[2], cute.make_layout(cute.size(cluster_layout_vmnk, mode=[2])), cute.group_modes(sV, 0, 3), cute.group_modes(tdPTgV, 0, 3))
            tQsQ, tQgQ = cpasync.tma_partition(tma_atom_Q, cta_in_cluster[1], cute.make_layout(cute.size(cluster_layout_vmnk, mode=[1])), cute.group_modes(sQ, 0, 3), cute.group_modes(tSTgQ, 0, 3))
            tdOsdO, tdOgdO = cpasync.tma_partition(tma_atom_dO, cta_in_cluster[1], cute.make_layout(cute.size(cluster_layout_vmnk, mode=[1])), cute.group_modes(sdO, 0, 3), cute.group_modes(tdPTgdO, 0, 3))
            tdOTsdOT, tdOTgdOT = cpasync.tma_partition(tma_atom_dOT, cta_in_cluster[1], cute.make_layout(cute.size(cluster_layout_vmnk, mode=[1])), cute.group_modes(sdOT, 0, 3), cute.group_modes(tdVgdOT, 0, 3))
            tQTsQT, tQTgQT = cpasync.tma_partition(tma_atom_QT, cta_in_cluster[1], cute.make_layout(cute.size(cluster_layout_vmnk, mode=[1])), cute.group_modes(sQT, 0, 3), cute.group_modes(tdKgQT, 0, 3))

            for c in cutlass.range_constexpr(self.num_d_chunks):
                kh = load_K_p.acquire_and_advance()
                cute.copy(tma_atom_K, tKgK[(None, mma_tile_coord_m, c, ((Int32(0), blk_coord_h_k), blk_coord_b))], tKsK[None, kh.index], tma_bar_ptr=kh.barrier)
            for c in cutlass.range_constexpr(self.num_d_chunks):
                vh = load_V_p.acquire_and_advance()
                cute.copy(tma_atom_V, tVgV[(None, mma_tile_coord_m, c, ((Int32(0), blk_coord_h_k), blk_coord_b))], tVsV[None, vh.index], tma_bar_ptr=vh.barrier)

            thread_idx = tidx % 32
            async_elts = sLSE.shape[0] // 32  # 4
            atom_cp = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.ALWAYS), self.acc_dtype, num_bits_per_copy=32)
            sLSE_1 = cute.flat_divide(sLSE, (1,))
            LSE_1 = cute.flat_divide(LSE_in_eff, (1,))
            sOdO_1 = cute.flat_divide(sSum_OdO, (1,))
            OdO_1 = cute.flat_divide(sum_OdO_in_eff, (1,))

            iter_idx = iter_start
            hr_idx = Int32(0)
            for _step in cutlass.range(0, iter_count, 1, unroll=1):
                bh = ((hr_idx, blk_coord_h_k), blk_coord_b)
                lh = load_LSE_p.acquire_and_advance()
                for i in cutlass.range_constexpr(async_elts):
                    qi = self.tile_shape_Q * iter_idx + thread_idx + i * 32
                    si = thread_idx + i * 32
                    if cute.elem_less(qi, Q_len):
                        cute.copy(atom_cp, LSE_1[None, qi, bh], sLSE_1[None, si, lh.index])
                    else:
                        sLSE_1[None, si, lh.index].fill(0.0)
                lh.commit()
                for g in cutlass.range_constexpr(2):
                    qh = load_S_p.acquire_and_advance()
                    bidx_s = qh.index * 2
                    cute.copy(tma_atom_Q, tQgQ[(None, iter_idx, g * 2, bh)], tQsQ[None, bidx_s], tma_bar_ptr=qh.barrier)
                    cute.copy(tma_atom_Q, tQgQ[(None, iter_idx, g * 2 + 1, bh)], tQsQ[None, bidx_s + 1], tma_bar_ptr=qh.barrier)

                oh = load_OdO_p.acquire_and_advance()
                for i in cutlass.range_constexpr(async_elts):
                    qi = self.tile_shape_Q * iter_idx + thread_idx + i * 32
                    si = thread_idx + i * 32
                    if cute.elem_less(qi, Q_len):
                        cute.copy(atom_cp, OdO_1[None, qi, bh], sOdO_1[None, si, oh.index])
                    else:
                        sOdO_1[None, si, oh.index].fill(0.0)
                oh.commit()
                for g in cutlass.range_constexpr(2):
                    doh = load_S_p.acquire_and_advance()
                    bidx_s = doh.index * 2
                    cute.copy(tma_atom_dO, tdOgdO[(None, iter_idx, g * 2, bh)], tdOsdO[None, bidx_s], tma_bar_ptr=doh.barrier)
                    cute.copy(tma_atom_dO, tdOgdO[(None, iter_idx, g * 2 + 1, bh)], tdOsdO[None, bidx_s + 1], tma_bar_ptr=doh.barrier)

                for g in cutlass.range_constexpr(2):
                    doth = load_S_p.acquire_and_advance()
                    bidx_s = doth.index * 2
                    cute.copy(tma_atom_dOT, tdOTgdOT[(None, g * 2, iter_idx, bh)], tdOTsdOT[None, bidx_s], tma_bar_ptr=doth.barrier)
                    cute.copy(tma_atom_dOT, tdOTgdOT[(None, g * 2 + 1, iter_idx, bh)], tdOTsdOT[None, bidx_s + 1], tma_bar_ptr=doth.barrier)

                for g in cutlass.range_constexpr(2):
                    qth = load_S_p.acquire_and_advance()
                    bidx_s = qth.index * 2
                    cute.copy(tma_atom_QT, tQTgQT[(None, g * 2, iter_idx, bh)], tQTsQT[None, bidx_s], tma_bar_ptr=qth.barrier)
                    cute.copy(tma_atom_QT, tQTgQT[(None, g * 2 + 1, iter_idx, bh)], tQTsQT[None, bidx_s + 1], tma_bar_ptr=qth.barrier)

                iter_idx += 1
                if iter_idx == iter_end:
                    iter_idx = iter_start
                    hr_idx += 1
            load_K_p.tail(); load_V_p.tail(); load_S_p.tail()
            load_LSE_p.tail(); load_OdO_p.tail()

        elif warp_idx == self.mma_warp_id:
            cute.arch.warpgroup_reg_dealloc(self.num_regs_other)
            if is_leader_cta:
                k0 = load_K_c.wait_and_advance(); k1 = load_K_c.wait_and_advance()
                k2 = load_K_c.wait_and_advance(); k3 = load_K_c.wait_and_advance()
                v0 = load_V_c.wait_and_advance(); v1 = load_V_c.wait_and_advance()
                v2 = load_V_c.wait_and_advance(); v3 = load_V_c.wait_and_advance()
                k_idxs = (k0.index, k1.index, k2.index, k3.index)
                v_idxs = (v0.index, v1.index, v2.index, v3.index)

                tST_s = tSTtST[None, None, None, 0]
                tdPT_s = tdPTtdPT[None, None, None, 0]

                for step_idx in cutlass.range(0, iter_count, 1, unroll=1):
                    mma_dK01_p.acquire()

                    sh = mma_S_p.acquire_and_advance()
                    KQ_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for g in cutlass.range_constexpr(2):
                        qh = load_S_c.wait_and_advance()
                        bidx_s = qh.index * 2
                        for sub in cutlass.range_constexpr(2):
                            c = g * 2 + sub
                            tK_c = tSTrK[None, None, None, k_idxs[c]]
                            tQ_c = tSTrQ[None, None, None, bidx_s + sub]
                            for kp in cutlass.range(cute.size(tK_c, mode=[2]), unroll_full=True):
                                cute.gemm(KQ_tiled_mma, tST_s, tK_c[None, None, kp], tQ_c[None, None, kp], tST_s)
                                KQ_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        qh.release()
                    sh.commit()

                    dph = mma_dP_p.acquire_and_advance()
                    VdO_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for g in cutlass.range_constexpr(2):
                        doh = load_S_c.wait_and_advance()
                        bidx_s = doh.index * 2
                        for sub in cutlass.range_constexpr(2):
                            c = g * 2 + sub
                            tV_c = tdPTrV[None, None, None, v_idxs[c]]
                            tdO_c = tdPTrdO[None, None, None, bidx_s + sub]
                            for kp in cutlass.range(cute.size(tV_c, mode=[2]), unroll_full=True):
                                cute.gemm(VdO_tiled_mma, tdPT_s, tV_c[None, None, kp], tdO_c[None, None, kp], tdPT_s)
                                VdO_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        doh.release()
                    dph.commit()

                    ph = cmp_P_c.wait_and_advance()
                    tP_s = tdVrP[None, None, None, ph.index]
                    for g in cutlass.range_constexpr(2):
                        doth = load_S_c.wait_and_advance()
                        bidx_s = doth.index * 2
                        for sub in cutlass.range_constexpr(2):
                            c = g * 2 + sub
                            tdV_c = tdVtdV[None, None, None, c]
                            tdOT_c = tdVrdOT[None, None, None, bidx_s + sub]
                            PdO_tiled_mma.set(tcgen05.Field.ACCUMULATE, step_idx > 0)
                            for kp in cutlass.range(cute.size(tdOT_c, mode=[2]), unroll_full=True):
                                cute.gemm(PdO_tiled_mma, tdV_c, tP_s[None, None, kp], tdOT_c[None, None, kp], tdV_c)
                                PdO_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        doth.release()
                    ph.release()

                    dsh = cmp_dS_c.wait_and_advance()
                    tdS_s = tdKrdST[None, None, None, dsh.index]
                    qt01 = load_S_c.wait_and_advance()
                    bidx_lo = qt01.index * 2
                    for c in cutlass.range_constexpr(2):
                        tdK_c = tdKtdK_lo[None, None, None, c]
                        tQT_c = tdKrQT[None, None, None, bidx_lo + c]
                        dSQ_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for kp in cutlass.range(cute.size(tQT_c, mode=[2]), unroll_full=True):
                            cute.gemm(dSQ_tiled_mma, tdK_c, tdS_s[None, None, kp], tQT_c[None, None, kp], tdK_c)
                            dSQ_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    qt01.release()
                    mma_dK01_p.commit()
                    mma_dK01_p.advance()

                    qt23 = load_S_c.wait_and_advance()
                    bidx_hi = qt23.index * 2
                    for c in cutlass.range_constexpr(2, self.num_d_chunks):
                        tdK_c = tdKtdK_hi[None, None, None, c - 2]
                        tQT_c = tdKrQT[None, None, None, bidx_hi + c - 2]
                        dSQ_tiled_mma.set(tcgen05.Field.ACCUMULATE, step_idx > 0)
                        for kp in cutlass.range(cute.size(tQT_c, mode=[2]), unroll_full=True):
                            cute.gemm(dSQ_tiled_mma, tdK_c, tdS_s[None, None, kp], tQT_c[None, None, kp], tdK_c)
                            dSQ_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    qt23.release()
                    dsh.release()

                dkdv_h = mma_dKdV_p.acquire_and_advance()
                dkdv_h.commit()
                k0.release(); k1.release(); k2.release(); k3.release()
                v0.release(); v1.release(); v2.release(); v3.release()
            mma_S_p.tail(); mma_dP_p.tail(); mma_dK01_p.tail(); mma_dKdV_p.tail()

        elif warp_idx >= self.compute_warp_ids[0] and warp_idx <= self.compute_warp_ids[-1]:
            cute.arch.warpgroup_reg_alloc(self.num_regs_compute)
            dp_idx = tidx % 128
            wg_idx = (tidx % 256) // 128
            cta_threads = 256

            tST_s = tSTtST[(None, None), 0, 0, 0]
            tdPT_s = tdPTtdPT[(None, None), 0, 0, 0]
            cST = cute.make_identity_tensor((self.tile_shape_K, self.tile_shape_Q))
            tiled_t2r_32 = tcgen05.make_tmem_copy(cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype), tST_s)
            thr_t2r_32 = tiled_t2r_32.get_slice(dp_idx)
            tTR_cST = split_wg(thr_t2r_32.partition_D(cST), 2, wg_idx)
            tTR_tST = split_wg(thr_t2r_32.partition_S(tST_s), 2, wg_idx)
            tTR_tdPT = split_wg(thr_t2r_32.partition_S(tdPT_s), 2, wg_idx)
            tTR_rST = cute.make_rmem_tensor(tTR_cST.shape, self.acc_dtype)
            tTR_rdPT = cute.make_rmem_tensor(tTR_cST.shape, self.acc_dtype)

            tdK0_s = tdKtdK_lo[(None, None), 0, 0, 0]
            tdK1_s = tdKtdK_lo[(None, None), 0, 0, 1]
            c_dK_slice = cute.make_identity_tensor((self.tile_shape_K, self.d_chunk))
            tiled_t2r_dk = tcgen05.make_tmem_copy(cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype), tdK0_s)
            thr_t2r_dk = tiled_t2r_dk.get_slice(dp_idx)
            tTR_cdK_local = split_wg(thr_t2r_dk.partition_D(c_dK_slice), 2, wg_idx)
            tTR_tdK0 = split_wg(thr_t2r_dk.partition_S(tdK0_s), 2, wg_idx)
            tTR_tdK1 = split_wg(thr_t2r_dk.partition_S(tdK1_s), 2, wg_idx)
            r_delta_dK0 = cute.make_rmem_tensor(tTR_cdK_local.shape, self.acc_dtype)
            r_delta_dK1 = cute.make_rmem_tensor(tTR_cdK_local.shape, self.acc_dtype)
            r_acc_dK0 = cute.make_rmem_tensor(tTR_cdK_local.shape, self.acc_dtype)
            r_acc_dK1 = cute.make_rmem_tensor(tTR_cdK_local.shape, self.acc_dtype)
            r_acc_dK0.fill(0.0)
            r_acc_dK1.fill(0.0)

            log2_e = Float32(math.log2(math.e))
            softmax_scale_log2_e = scale_softmax * log2_e
            iter_idx = iter_start

            k_row = dp_idx % 64
            q_blk32 = wg_idx + (dp_idx // 64) * 2
            q_col_base = q_blk32 * 32
            sP_row_32 = cute.local_tile(sP_mat, (1, 32), (k_row, q_blk32))[0, None]
            sdST_row_32 = cute.local_tile(sdST_mat, (1, 32), (k_row, q_blk32))[0, None]
            k_cluster_end = (mma_tile_coord_m * 2 + 2) * self.tile_shape_K
            is_residual_k = blk_coord_k * self.tile_shape_K + self.tile_shape_K > K_len

            for _step in cutlass.range(0, iter_count, 1, unroll=1):
                q_tile_start = iter_idx * self.tile_shape_Q
                need_causal_mask = (q_tile_start + K_len - Q_len) < k_cluster_end
                is_masked_tile = (self.is_causal and need_causal_mask) or is_residual_k or (q_tile_start + self.tile_shape_Q > Q_len)

                sh = mma_S_c.wait_and_advance()
                lh = load_LSE_c.wait_and_advance()
                cute.copy(tiled_t2r_32, tTR_tST, tTR_rST)
                cute.arch.fence_view_async_tmem_load()
                sh.release()

                if is_masked_tile:
                    for i in cutlass.range(cute.size(tTR_rST), unroll_full=True):
                        c = tTR_cST[i]
                        pos_k = cute.get(c, mode=[0]) + blk_coord_k * self.tile_shape_K
                        pos_q = cute.get(c, mode=[1]) + q_tile_start
                        if (self.is_causal and pos_q + K_len - Q_len < pos_k) or pos_q >= Q_len or pos_k >= K_len:
                            tTR_rST[i] = -Float32.inf
                for i in cutlass.range(0, 32, 2, unroll_full=True):
                    lse = (-sLSE[q_col_base + i, lh.index], -sLSE[q_col_base + i + 1, lh.index])
                    tTR_rST[i], tTR_rST[i + 1] = cute.arch.fma_packed_f32x2((tTR_rST[i], tTR_rST[i + 1]), (softmax_scale_log2_e, softmax_scale_log2_e), lse)
                    tTR_rST[i] = cute.math.exp2(tTR_rST[i], fastmath=True)
                    tTR_rST[i + 1] = cute.math.exp2(tTR_rST[i + 1], fastmath=True)
                lh.release()

                tTR_rPT = cute.make_rmem_tensor(tTR_rST.shape, Q_ref.element_type)
                tTR_rPT.store(tTR_rST.load().to(Q_ref.element_type))
                ph = cmp_P_p.acquire_and_advance()
                cute.autovec_copy(tTR_rPT[(None, 0), 0, 0], sP_row_32)
                cute.arch.fence_view_async_shared()
                cute.arch.barrier(barrier_id=self.compute_sync_bar_id, number_of_threads=cta_threads)
                ph.commit()

                oh = load_OdO_c.wait_and_advance()
                dph = mma_dP_c.wait_and_advance()
                cute.copy(tiled_t2r_32, tTR_tdPT, tTR_rdPT)
                cute.arch.fence_view_async_tmem_load()
                dph.release()

                for i in cutlass.range(0, 32, 2, unroll_full=True):
                    dp0 = -sSum_OdO[q_col_base + i, oh.index]
                    dp1 = -sSum_OdO[q_col_base + i + 1, oh.index]
                    tTR_rdPT[i], tTR_rdPT[i + 1] = cute.arch.add_packed_f32x2((tTR_rdPT[i], tTR_rdPT[i + 1]), (dp0, dp1))
                    tTR_rdPT[i], tTR_rdPT[i + 1] = cute.arch.mul_packed_f32x2((tTR_rdPT[i], tTR_rdPT[i + 1]), (tTR_rST[i], tTR_rST[i + 1]))
                oh.release()

                if is_masked_tile:
                    for i in cutlass.range(cute.size(tTR_rdPT), unroll_full=True):
                        c = tTR_cST[i]
                        pos_k = cute.get(c, mode=[0]) + blk_coord_k * self.tile_shape_K
                        pos_q = cute.get(c, mode=[1]) + q_tile_start
                        if (self.is_causal and pos_q + K_len - Q_len < pos_k) or pos_q >= Q_len or pos_k >= K_len:
                            tTR_rdPT[i] = Float32(0.0)

                tTR_rdST = cute.make_rmem_tensor(tTR_rdPT.shape, Q_ref.element_type)
                tTR_rdST.store(tTR_rdPT.load().to(Q_ref.element_type))
                dsh = cmp_dS_p.acquire_and_advance()
                cute.autovec_copy(tTR_rdST[(None, 0), 0, 0], sdST_row_32)
                cute.arch.fence_view_async_shared()
                cute.arch.barrier(barrier_id=self.compute_sync_bar_id, number_of_threads=cta_threads)
                dsh.commit()

                dk01h = mma_dK01_c.wait_and_advance()
                cute.copy(tiled_t2r_dk, tTR_tdK0, r_delta_dK0)
                cute.copy(tiled_t2r_dk, tTR_tdK1, r_delta_dK1)
                cute.arch.fence_view_async_tmem_load()
                dk01h.release()
                for i in cutlass.range(cute.size(r_acc_dK0), unroll_full=True):
                    r_acc_dK0[i] = r_acc_dK0[i] + r_delta_dK0[i]
                    r_acc_dK1[i] = r_acc_dK1[i] + r_delta_dK1[i]

                iter_idx += 1
                if iter_idx == iter_end:
                    iter_idx = iter_start

            dkdvh = mma_dKdV_c.wait_and_advance()
            dK_eff = dK
            dV_eff = dV
            if cutlass.const_expr(cum_seqlen_k is not None):
                dk_off = (k_start, Int32(0), ((Int32(0), Int32(0)), Int32(0)))
                dK_eff = cute.domain_offset(dk_off, dK)
                dV_eff = cute.domain_offset(dk_off, dV)
            dK_cur = dK_eff[None, None, ((0, blk_coord_h_k), blk_coord_b)]
            dV_cur = dV_eff[None, None, ((0, blk_coord_h_k), blk_coord_b)]
            k_base = blk_coord_k * self.tile_shape_K
            if k_base < K_len:
                r_f32 = cute.make_rmem_tensor(tTR_cdK_local.shape, self.acc_dtype)
                r_bf16 = cute.make_rmem_tensor(tTR_cdK_local.shape, dV.element_type)
                for c_slice in cutlass.range_constexpr(self.num_d_chunks):
                    tdV_slice = tdVtdV[(None, None), 0, 0, c_slice]
                    tTR_tdV_s = split_wg(thr_t2r_dk.partition_S(tdV_slice), 2, wg_idx)
                    cute.copy(tiled_t2r_dk, tTR_tdV_s, r_f32)
                    cute.arch.fence_view_async_tmem_load()
                    r_bf16.store(r_f32.load().to(dV.element_type))
                    for i in cutlass.range_constexpr(cute.size(r_bf16)):
                        coord = tTR_cdK_local[i]
                        k_g = k_base + cute.get(coord, mode=[0])
                        d_g = c_slice * self.d_chunk + cute.get(coord, mode=[1])
                        if cute.elem_less(k_g, K_len):
                            dV_cur[k_g, d_g] = r_bf16[i]

                for i in cutlass.range(cute.size(r_acc_dK0), unroll_full=True):
                    r_acc_dK0[i] = r_acc_dK0[i] * scale_softmax
                r_bf16.store(r_acc_dK0.load().to(dK.element_type))
                for i in cutlass.range_constexpr(cute.size(r_bf16)):
                    coord = tTR_cdK_local[i]
                    k_g = k_base + cute.get(coord, mode=[0])
                    d_g = cute.get(coord, mode=[1])
                    if cute.elem_less(k_g, K_len):
                        dK_cur[k_g, d_g] = r_bf16[i]

                for i in cutlass.range(cute.size(r_acc_dK1), unroll_full=True):
                    r_acc_dK1[i] = r_acc_dK1[i] * scale_softmax
                r_bf16.store(r_acc_dK1.load().to(dK.element_type))
                for i in cutlass.range_constexpr(cute.size(r_bf16)):
                    coord = tTR_cdK_local[i]
                    k_g = k_base + cute.get(coord, mode=[0])
                    d_g = self.d_chunk + cute.get(coord, mode=[1])
                    if cute.elem_less(k_g, K_len):
                        dK_cur[k_g, d_g] = r_bf16[i]

                for c_slice in cutlass.range_constexpr(2):
                    tdK_slice = tdKtdK_hi[(None, None), 0, 0, c_slice]
                    tTR_tdK_s = split_wg(thr_t2r_dk.partition_S(tdK_slice), 2, wg_idx)
                    cute.copy(tiled_t2r_dk, tTR_tdK_s, r_f32)
                    cute.arch.fence_view_async_tmem_load()
                    for i in cutlass.range(cute.size(r_f32), unroll_full=True):
                        r_f32[i] = r_f32[i] * scale_softmax
                    r_bf16.store(r_f32.load().to(dK.element_type))
                    for i in cutlass.range_constexpr(cute.size(r_bf16)):
                        coord = tTR_cdK_local[i]
                        k_g = k_base + cute.get(coord, mode=[0])
                        d_g = (c_slice + 2) * self.d_chunk + cute.get(coord, mode=[1])
                        if cute.elem_less(k_g, K_len):
                            dK_cur[k_g, d_g] = r_bf16[i]

            dkdvh.release()
            cmp_P_p.tail(); cmp_dS_p.tail()

        else:
            cute.arch.warpgroup_reg_dealloc(self.num_regs_other)

        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        tmem.relinquish_alloc_permit()
        tmem.free(tmem_ptr)
        return


@cute.jit
def run_dq512(
    Q: cute.Tensor,
    K: cute.Tensor,
    V: cute.Tensor,
    dQ: cute.Tensor,
    dO: cute.Tensor,
    lse_log2: cute.Tensor,
    dpsum: cute.Tensor,
    scale: cutlass.Float32,
    stream: cuda.CUstream,
):
    """Launch 2-CTA SM100 D=512 causal dQ kernel."""
    dq_k = Sm100D512BackwardDQKernel(
        cutlass.Float32, (64, 128, 512), True, None, None, False, True, use_clc_scheduler=False
    )
    h_k = K.shape[2]
    h_q = Q.shape[2]
    h_r = h_q // h_k
    b = Q.shape[0]
    Q, K, V, dQ, dO = [assume_tensor_aligned(t) for t in (Q, K, V, dQ, dO)]
    dq_k(
        _as_bshkrd_tensor(Q, h_k, h_r, False),
        _as_bshkrd_tensor(K, h_k, 1, False),
        _as_bshkrd_tensor(V, h_k, 1, False),
        _as_bshkrd_tensor(dQ, h_k, h_r, False),
        _as_bshkrd_tensor(dO, h_k, h_r, False),
        _as_shhb_tensor(lse_log2, h_k, h_r, b, False),
        _as_shhb_tensor(dpsum, h_k, h_r, b, False),
        None,
        None,
        None,
        scale,
        stream=stream,
    )


@cute.jit
def run_dq512_varlen(
    Q: cute.Tensor,
    K: cute.Tensor,
    V: cute.Tensor,
    dQ: cute.Tensor,
    dO: cute.Tensor,
    lse_log2: cute.Tensor,
    dpsum: cute.Tensor,
    cum_seqlen_q: cute.Tensor,
    cum_seqlen_k: cute.Tensor,
    max_seqlen_q: Int32,
    scale: cutlass.Float32,
    stream: cuda.CUstream,
):
    """Launch 2-CTA SM100 D=512 causal varlen dQ kernel."""
    dq_k = Sm100D512BackwardDQKernel(
        cutlass.Float32, (64, 128, 512), True, None, None, False, True, use_clc_scheduler=False
    )
    h_k = K.shape[1]
    h_q = Q.shape[1]
    h_r = h_q // h_k
    b = cum_seqlen_q.shape[0] - 1
    Q, K, V, dQ, dO = [assume_tensor_aligned(t) for t in (Q, K, V, dQ, dO)]
    dq_k(
        _as_bshkrd_tensor(Q, h_k, h_r, True),
        _as_bshkrd_tensor(K, h_k, 1, True),
        _as_bshkrd_tensor(V, h_k, 1, True),
        _as_bshkrd_tensor(dQ, h_k, h_r, True),
        _as_bshkrd_tensor(dO, h_k, h_r, True),
        _as_shhb_tensor(lse_log2, h_k, h_r, b, True),
        _as_shhb_tensor(dpsum, h_k, h_r, b, True),
        cum_seqlen_q,
        cum_seqlen_k,
        max_seqlen_q,
        scale,
        stream=stream,
    )


@cute.jit
def run_dkdv512_fast(
    Q: cute.Tensor,
    K: cute.Tensor,
    V: cute.Tensor,
    dK: cute.Tensor,
    dV: cute.Tensor,
    dO: cute.Tensor,
    lse_log2: cute.Tensor,
    dpsum: cute.Tensor,
    scale: Float32,
    stream: cuda.CUstream,
):
    """Launch 2-CTA SM100 D=512 causal dK/dV kernel with 4-stage ring and 2-stage LSE/dpsum."""
    k = Sm100D512BackwardDKDVFastKernel()
    h_k = K.shape[2]
    h_q = Q.shape[2]
    h_r = h_q // h_k
    b = Q.shape[0]
    Q, K, V, dK, dV, dO = [assume_tensor_aligned(t) for t in (Q, K, V, dK, dV, dO)]
    k(
        _as_bshkrd_tensor(Q, h_k, h_r, False),
        _as_bshkrd_tensor(K, h_k, 1, False),
        _as_bshkrd_tensor(V, h_k, 1, False),
        _as_bshkrd_tensor(dK, h_k, 1, False),
        _as_bshkrd_tensor(dV, h_k, 1, False),
        _as_bshkrd_tensor(dO, h_k, h_r, False),
        _as_shhb_tensor(lse_log2, h_k, h_r, b, False),
        _as_shhb_tensor(dpsum, h_k, h_r, b, False),
        None,
        None,
        None,
        scale,
        stream,
    )


@cute.jit
def run_dkdv512_fast_varlen(
    Q: cute.Tensor,
    K: cute.Tensor,
    V: cute.Tensor,
    dK: cute.Tensor,
    dV: cute.Tensor,
    dO: cute.Tensor,
    lse_log2: cute.Tensor,
    dpsum: cute.Tensor,
    cum_seqlen_q: cute.Tensor,
    cum_seqlen_k: cute.Tensor,
    max_seqlen_k: Int32,
    scale: Float32,
    stream: cuda.CUstream,
):
    """Launch 2-CTA SM100 D=512 causal varlen dK/dV kernel."""
    k = Sm100D512BackwardDKDVFastKernel()
    h_k = K.shape[1]
    h_q = Q.shape[1]
    h_r = h_q // h_k
    b = cum_seqlen_k.shape[0] - 1
    Q, K, V, dK, dV, dO = [assume_tensor_aligned(t) for t in (Q, K, V, dK, dV, dO)]
    k(
        _as_bshkrd_tensor(Q, h_k, h_r, True),
        _as_bshkrd_tensor(K, h_k, 1, True),
        _as_bshkrd_tensor(V, h_k, 1, True),
        _as_bshkrd_tensor(dK, h_k, 1, True),
        _as_bshkrd_tensor(dV, h_k, 1, True),
        _as_bshkrd_tensor(dO, h_k, h_r, True),
        _as_shhb_tensor(lse_log2, h_k, h_r, b, True),
        _as_shhb_tensor(dpsum, h_k, h_r, b, True),
        cum_seqlen_q,
        cum_seqlen_k,
        max_seqlen_k,
        scale,
        stream,
    )


@functools.lru_cache(maxsize=8)
def _compile_bwd_kernels(device_index: int):
    """Compile and cache TVM-FFI dQ and dKdV kernels once per device."""
    from ...common.cute_aot_cache import load_or_compile_cute_aot

    device = torch.device("cuda", device_index)
    cu_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    b, n, hq, hkv, d = 1, 256, 16, 2, 512

    def _build_dq():
        q_s = torch.empty((b, hq, n, d), dtype=torch.bfloat16, device=device).transpose(1, 2)
        k_s = torch.empty((b, hkv, n, d), dtype=torch.bfloat16, device=device).transpose(1, 2)
        v_s = torch.empty((b, hkv, n, d), dtype=torch.bfloat16, device=device).transpose(1, 2)
        dq_s = torch.empty((b, hq, n, d), dtype=torch.bfloat16, device=device).transpose(1, 2)
        do_s = torch.empty((b, hq, n, d), dtype=torch.bfloat16, device=device).transpose(1, 2)
        lse_s = torch.empty((b, hq, n), dtype=torch.float32, device=device)
        dp_s = torch.empty((b, hq, n), dtype=torch.float32, device=device)
        return cute.compile(
            run_dq512,
            to_cute_tensor(q_s, assumed_align=16),
            to_cute_tensor(k_s, assumed_align=16),
            to_cute_tensor(v_s, assumed_align=16),
            to_cute_tensor(dq_s, assumed_align=16),
            to_cute_tensor(do_s, assumed_align=16),
            to_cute_tensor(lse_s, assumed_align=4),
            to_cute_tensor(dp_s, assumed_align=4),
            Float32(1.0),
            cu_stream,
            options="--enable-tvm-ffi",
        )

    def _build_dkdv():
        q_s = torch.empty((b, hq, n, d), dtype=torch.bfloat16, device=device).transpose(1, 2)
        k_s = torch.empty((b, hkv, n, d), dtype=torch.bfloat16, device=device).transpose(1, 2)
        v_s = torch.empty((b, hkv, n, d), dtype=torch.bfloat16, device=device).transpose(1, 2)
        dk_s = torch.empty((b, hkv, n, d), dtype=torch.bfloat16, device=device).transpose(1, 2)
        dv_s = torch.empty((b, hkv, n, d), dtype=torch.bfloat16, device=device).transpose(1, 2)
        do_s = torch.empty((b, hq, n, d), dtype=torch.bfloat16, device=device).transpose(1, 2)
        lse_s = torch.empty((b, hq, n), dtype=torch.float32, device=device)
        dp_s = torch.empty((b, hq, n), dtype=torch.float32, device=device)
        return cute.compile(
            run_dkdv512_fast,
            to_cute_tensor(q_s, assumed_align=16),
            to_cute_tensor(k_s, assumed_align=16),
            to_cute_tensor(v_s, assumed_align=16),
            to_cute_tensor(dk_s, assumed_align=16),
            to_cute_tensor(dv_s, assumed_align=16),
            to_cute_tensor(do_s, assumed_align=16),
            to_cute_tensor(lse_s, assumed_align=4),
            to_cute_tensor(dp_s, assumed_align=4),
            Float32(1.0),
            cu_stream,
            options="--enable-tvm-ffi",
        )

    _bwd_aot_sources = (
        Path(__file__),
        Path(_sm100_bwd_helpers.__file__),
        Path(_sm100_bwd_helpers.__file__).with_name("fa4-helper-sha256.json"),
    )
    fn_dq = load_or_compile_cute_aot(
        key_parts=("gemma4_d512_bwd_dq_sm100_b39_v2",),
        source_files=_bwd_aot_sources,
        compile_options="--enable-tvm-ffi",
        cuda_arch="sm_100a",
        enable_tvm_ffi=True,
        build_fn=_build_dq,
    )
    fn_dkdv = load_or_compile_cute_aot(
        key_parts=("gemma4_d512_bwd_dkdv_sm100_b39",),
        source_files=_bwd_aot_sources,
        compile_options="--enable-tvm-ffi",
        cuda_arch="sm_100a",
        enable_tvm_ffi=True,
        build_fn=_build_dkdv,
    )
    return fn_dq, fn_dkdv


def is_sm100_d512_bwd_eligible(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    *,
    causal: bool,
    slide_size: int,
    softmax_exp2: bool,
) -> bool:
    """Return True when inputs satisfy the SM100 2-CTA D=512 causal backward contract."""
    if not (causal and slide_size == 0 and softmax_exp2):
        return False
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or o.ndim != 4 or do.ndim != 4 or lse.ndim != 3:
        return False
    b, h_q, seq_len, head_dim = q.shape
    if h_q != 16 or k.shape[1] != 2 or head_dim != 512:
        return False
    if k.shape != (b, 2, seq_len, 512) or v.shape != k.shape or o.shape != q.shape or do.shape != q.shape:
        return False
    if lse.shape != (b, h_q, seq_len):
        return False
    if seq_len < 1:
        return False
    if any(t.dtype != torch.bfloat16 for t in (q, k, v, o, do)) or lse.dtype != torch.float32:
        return False
    if not q.is_cuda or any(t.device != q.device for t in (k, v, o, do, lse)):
        return False
    if sm_capability(q.device)[0] != 10:
        return False
    for t in (q, k, v, o, do):
        if t.stride(-1) != 1 or t.data_ptr() % 16 != 0:
            return False
    for t in (q, k, v, do):
        if t.stride(0) % 64 != 0 or t.stride(1) % 64 != 0 or t.stride(2) % 64 != 0:
            return False
    return True


@torch.no_grad()
def gemma4_d512_backward_sm100(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    *,
    scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute BF16 BHND (dQ, dK, dV) on SM100 for Gemma 4 global D=512 causal attention."""
    torch.cuda.set_device(q.device)
    q = q.detach()
    k = k.detach()
    v = v.detach()
    o = o.detach()
    lse = lse.detach()
    do = do.detach()

    b, h_q, seq_len, _ = q.shape
    lse_log2 = torch.empty((b, h_q, seq_len), dtype=torch.float32, device=q.device)
    dpsum = torch.empty((b, h_q, seq_len), dtype=torch.float32, device=q.device)

    block_q = 8
    grid_pre = (b * triton.cdiv(seq_len, block_q), h_q)
    _bwd_preprocess_d512_kernel[grid_pre](
        o,
        do,
        lse,
        lse_log2,
        dpsum,
        o.stride(0),
        o.stride(1),
        o.stride(2),
        o.stride(3),
        do.stride(0),
        do.stride(1),
        do.stride(2),
        do.stride(3),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        lse_log2.stride(0),
        lse_log2.stride(1),
        lse_log2.stride(2),
        h_q,
        seq_len,
        BLOCK_Q=block_q,
        HEAD_DIM=512,
        num_warps=4,
    )

    dq = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    dk = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    dv = torch.empty(v.shape, dtype=v.dtype, device=v.device)

    qt = q.transpose(1, 2)
    kt = k.transpose(1, 2)
    vt = v.transpose(1, 2)
    dot = do.transpose(1, 2)
    dqt = dq.transpose(1, 2)
    dkt = dk.transpose(1, 2)
    dvt = dv.transpose(1, 2)

    dev_idx = q.device.index if q.device.index is not None else torch.cuda.current_device()
    fn_dq, fn_dkdv = _compile_bwd_kernels(dev_idx)
    scale_f = float(scale)
    fn_dq(qt, kt, vt, dqt, dot, lse_log2, dpsum, scale_f)
    fn_dkdv(qt, kt, vt, dkt, dvt, dot, lse_log2, dpsum, scale_f)
    return dq, dk, dv


@functools.lru_cache(maxsize=16)
def _compile_bwd_varlen_kernels(device_index: int, total_is_1: bool = False):
    """Compile and cache TVM-FFI varlen dQ and dKdV kernels once per device."""
    from ...common.cute_aot_cache import load_or_compile_cute_aot

    device = torch.device("cuda", device_index)
    cu_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    n = 1 if total_is_1 else 256
    hq, hkv, d = 16, 2, 512

    def _build_dq_varlen():
        q_s = torch.empty((n, hq, d), dtype=torch.bfloat16, device=device)
        k_s = torch.empty((n, hkv, d), dtype=torch.bfloat16, device=device)
        v_s = torch.empty((n, hkv, d), dtype=torch.bfloat16, device=device)
        dq_s = torch.empty((n, hq, d), dtype=torch.bfloat16, device=device)
        do_s = torch.empty((n, hq, d), dtype=torch.bfloat16, device=device)
        lse_s = torch.empty((hq, n), dtype=torch.float32, device=device)
        dp_s = torch.empty((hq, n), dtype=torch.float32, device=device)
        cu_s = torch.empty((3,), dtype=torch.int32, device=device)
        return cute.compile(
            run_dq512_varlen,
            to_cute_tensor(q_s, assumed_align=16),
            to_cute_tensor(k_s, assumed_align=16),
            to_cute_tensor(v_s, assumed_align=16),
            to_cute_tensor(dq_s, assumed_align=16),
            to_cute_tensor(do_s, assumed_align=16),
            to_cute_tensor(lse_s, assumed_align=4),
            to_cute_tensor(dp_s, assumed_align=4),
            to_cute_tensor(cu_s, assumed_align=4, leading_dim=0),
            to_cute_tensor(cu_s, assumed_align=4, leading_dim=0),
            Int32(n),
            Float32(1.0),
            cu_stream,
            options="--enable-tvm-ffi",
        )

    def _build_dkdv_varlen():
        q_s = torch.empty((n, hq, d), dtype=torch.bfloat16, device=device)
        k_s = torch.empty((n, hkv, d), dtype=torch.bfloat16, device=device)
        v_s = torch.empty((n, hkv, d), dtype=torch.bfloat16, device=device)
        dk_s = torch.empty((n, hkv, d), dtype=torch.bfloat16, device=device)
        dv_s = torch.empty((n, hkv, d), dtype=torch.bfloat16, device=device)
        do_s = torch.empty((n, hq, d), dtype=torch.bfloat16, device=device)
        lse_s = torch.empty((hq, n), dtype=torch.float32, device=device)
        dp_s = torch.empty((hq, n), dtype=torch.float32, device=device)
        cu_s = torch.empty((3,), dtype=torch.int32, device=device)
        return cute.compile(
            run_dkdv512_fast_varlen,
            to_cute_tensor(q_s, assumed_align=16),
            to_cute_tensor(k_s, assumed_align=16),
            to_cute_tensor(v_s, assumed_align=16),
            to_cute_tensor(dk_s, assumed_align=16),
            to_cute_tensor(dv_s, assumed_align=16),
            to_cute_tensor(do_s, assumed_align=16),
            to_cute_tensor(lse_s, assumed_align=4),
            to_cute_tensor(dp_s, assumed_align=4),
            to_cute_tensor(cu_s, assumed_align=4, leading_dim=0),
            to_cute_tensor(cu_s, assumed_align=4, leading_dim=0),
            Int32(n),
            Float32(1.0),
            cu_stream,
            options="--enable-tvm-ffi",
        )

    _bwd_aot_sources = (
        Path(__file__),
        Path(_sm100_bwd_helpers.__file__),
        Path(_sm100_bwd_helpers.__file__).with_name("fa4-helper-sha256.json"),
    )
    suffix = "t1" if total_is_1 else "tn"
    fn_dq = load_or_compile_cute_aot(
        key_parts=(f"gemma4_d512_bwd_dq_varlen_sm100_v4_{suffix}",),
        source_files=_bwd_aot_sources,
        compile_options="--enable-tvm-ffi",
        cuda_arch="sm_100a",
        enable_tvm_ffi=True,
        build_fn=_build_dq_varlen,
    )
    fn_dkdv = load_or_compile_cute_aot(
        key_parts=(f"gemma4_d512_bwd_dkdv_varlen_sm100_v1_{suffix}",),
        source_files=_bwd_aot_sources,
        compile_options="--enable-tvm-ffi",
        cuda_arch="sm_100a",
        enable_tvm_ffi=True,
        build_fn=_build_dkdv_varlen,
    )
    return fn_dq, fn_dkdv


def is_sm100_d512_bwd_varlen_eligible(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    causal: bool,
    slide_size: int,
    softmax_exp2: bool,
) -> bool:
    """Return True when packed varlen inputs satisfy the SM100 2-CTA D=512 causal backward contract."""
    if not (causal and slide_size == 0 and softmax_exp2):
        return False
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or o.ndim != 4 or do.ndim != 4 or lse.ndim != 3:
        return False
    b, h_q, total_q, head_dim = q.shape
    if b != 1 or h_q != 16 or k.shape[1] != 2 or head_dim != 512 or total_q < 1:
        return False
    if k.shape != (1, 2, total_q, 512) or v.shape != k.shape or o.shape != q.shape or do.shape != q.shape:
        return False
    if lse.shape != (1, h_q, total_q):
        return False
    if any(t.dtype != torch.bfloat16 for t in (q, k, v, o, do)) or lse.dtype != torch.float32:
        return False
    if not q.is_cuda or any(
        t.device != q.device for t in (k, v, o, do, lse, cu_seqlens_q, cu_seqlens_k)
    ):
        return False
    if sm_capability(q.device)[0] != 10:
        return False
    if (
        cu_seqlens_q.ndim != 1
        or cu_seqlens_k.ndim != 1
        or cu_seqlens_q.shape != cu_seqlens_k.shape
        or cu_seqlens_q.shape[0] < 2
        or cu_seqlens_q.dtype != torch.int32
        or cu_seqlens_k.dtype != torch.int32
    ):
        return False
    return True


def _as_contig_thd(t: torch.Tensor) -> torch.Tensor:
    v = t.detach().squeeze(0).transpose(0, 1)
    if not v.is_contiguous() or (v.data_ptr() % 16) != 0:
        v = v.clone() if v.is_contiguous() else v.contiguous()
    return v


@torch.no_grad()
def gemma4_d512_backward_sm100_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute BF16 BHND [1, H, T, 512] (dQ, dK, dV) on SM100 for packed varlen D=512 causal attention."""
    torch.cuda.set_device(q.device)
    q = q.detach()
    k = k.detach()
    v = v.detach()
    o = o.detach()
    lse = lse.detach()
    do = do.detach()

    _, h_q, total_q, _ = q.shape
    lse_log2 = torch.empty((1, h_q, total_q), dtype=torch.float32, device=q.device)
    dpsum = torch.empty((1, h_q, total_q), dtype=torch.float32, device=q.device)

    block_q = 8
    grid_pre = (triton.cdiv(total_q, block_q), h_q)
    _bwd_preprocess_d512_kernel[grid_pre](
        o,
        do,
        lse,
        lse_log2,
        dpsum,
        o.stride(0),
        o.stride(1),
        o.stride(2),
        o.stride(3),
        do.stride(0),
        do.stride(1),
        do.stride(2),
        do.stride(3),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        lse_log2.stride(0),
        lse_log2.stride(1),
        lse_log2.stride(2),
        h_q,
        total_q,
        BLOCK_Q=block_q,
        HEAD_DIM=512,
        num_warps=4,
    )

    qt = _as_contig_thd(q)
    kt = _as_contig_thd(k)
    vt = _as_contig_thd(v)
    dot = _as_contig_thd(do)
    cu_q = cu_seqlens_q.detach().contiguous()
    cu_k = cu_seqlens_k.detach().contiguous()
    lse_2d = lse_log2.squeeze(0)
    dp_2d = dpsum.squeeze(0)

    dq_bthd = torch.empty((1, total_q, h_q, 512), dtype=q.dtype, device=q.device)
    dk_bthd = torch.empty((1, total_q, 2, 512), dtype=k.dtype, device=k.device)
    dv_bthd = torch.empty((1, total_q, 2, 512), dtype=v.dtype, device=v.device)

    dev_idx = q.device.index if q.device.index is not None else torch.cuda.current_device()
    fn_dq, fn_dkdv = _compile_bwd_varlen_kernels(dev_idx, total_is_1=(total_q == 1))
    scale_f = float(scale)
    fn_dq(qt, kt, vt, dq_bthd[0], dot, lse_2d, dp_2d, cu_q, cu_k, int(max_seqlen_q), scale_f)
    fn_dkdv(qt, kt, vt, dk_bthd[0], dv_bthd[0], dot, lse_2d, dp_2d, cu_q, cu_k, int(max_seqlen_k), scale_f)
    return dq_bthd.transpose(1, 2), dk_bthd.transpose(1, 2), dv_bthd.transpose(1, 2)


__all__ = [
    "Sm100D512BackwardDKDVFastKernel",
    "Sm100D512BackwardDQKernel",
    "gemma4_d512_backward_sm100",
    "gemma4_d512_backward_sm100_varlen",
    "is_sm100_d512_bwd_eligible",
    "is_sm100_d512_bwd_varlen_eligible",
    "run_dkdv512_fast",
    "run_dkdv512_fast_varlen",
    "run_dq512",
    "run_dq512_varlen",
]
