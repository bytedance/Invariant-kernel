# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared SM100 FP8 W8A8 linear forward (Lean CuTe small-M + DeepGEMM + PDL) and BF16 STE backward."""

from __future__ import annotations

import contextlib
from pathlib import Path
import sys
import threading
from typing import Any

import torch

from ..arch import is_sm100, is_sm103, sm_count as _arch_sm_count
from ..cute_aot_cache import load_or_compile_cute_aot
from .backward import (
    fp8_quantize_col_128x1_packed,
    fp8_quantize_col_128x1_transposed_packed,
    fp8_quantize_row_and_col_t_packed,
    fp8_quantize_weight_128x128_nn,
    fp8_quantize_weight_128x128_transposed,
    fp8_transpose_weight_128x128,
    fp8_weight_scale_to_nn,
    sm100_fp8_backward_cute_prepare,
    sm100_fp8_dgrad,
    sm100_fp8_dgrad_eligible,
    sm100_fp8_linear_backward,
    sm100_fp8_swiglu_mlp_backward,
    sm100_fp8_wgrad,
    sm100_fp8_wgrad_eligible,
)
from .quant import (
    FP8_BLOCK_SIZE,
    _fp8_quantize_act_1x128_packed_sm100_fast,
    _get_sm100_act_quant_packed_runner,
    _load_fp8_deep_gemm,
    alloc_fp8_stream_scratch,
    extract_fp8_weight_for_deepgemm as _resolve_fwd_fp8_weight,
    fp8_quantize_weight_128x128,
    register_fp8_scratch_pool,
)

# PDL overlaps act-quant tail with DeepGEMM launch on latency-bound shapes (<= 34B MACs),
# while compute-bound large GEMMs (> 34B MACs) avoid persistent SM contention without PDL.
_FP8_LINEAR_PDL_MAX_MACS: int = 34_000_000_000
_SMALL_M_ACT_QUANT_MAX_M: int = 256
_LEAN_FP8_GEMM_MAX_M: int = 256
_SM103_LEAN_FP8_GEMM_MAX_M: int = 1024
_LEAN_FP8_GEMM_MAX_N: int = 16_384

# SM100 L2 cache eviction policies for Lean FP8 GEMM TMA descriptors.
_EVICT_FIRST: int = 0x12F0000000000000
_EVICT_LAST: int = 0x14F0000000000000

# Production 1-CTA Lean FP8 GEMM specs (exact 0-ULP parity with DeepGEMM fp8_gemm_nt):
#   spec_name -> (tile_n, tile_k, ab_stage, swap_ab)
_LEAN_FP8_GEMM_SPECS: dict[str, tuple[int, int, int, bool]] = {
    "sw_16_k256_s5": (16, 256, 5, True),
    "ns_32_k256_s5": (32, 256, 5, False),
    "ns_64_k256_s4": (64, 256, 4, False),
    "sw_16_s11": (16, 128, 11, True),
    "ns_32_s10": (32, 128, 10, False),
    "ns_64_s8": (64, 128, 8, False),
}

_CACHED_DG_MOD: Any = None
_CACHED_DG_MOD_NAME: str = ""
_CACHED_DG_OPS: tuple[Any, Any, Any] | None = None
_SM100_DEVICE_OK: dict[int, bool] = {}
_SM103_DEVICE_OK: dict[int, bool] = {}

_CUTE_LOCK = threading.Lock()
_LEAN_FP8_GEMM_CLS: type | None = None
_LEAN_FP8_GEMM_RUNNERS: dict[str, Any] = {}
_ACT_SCRATCH_BY_STREAM = register_fp8_scratch_pool({})


def _is_sm100_cached(dev: torch.device) -> bool:
    idx = dev.index
    if idx is None:
        return is_sm100(dev)
    ok = _SM100_DEVICE_OK.get(idx)
    if ok is None:
        ok = is_sm100(dev)
        _SM100_DEVICE_OK[idx] = ok
    return ok


def _is_sm103_cached(dev: torch.device) -> bool:
    idx = dev.index
    if idx is None:
        return is_sm103(dev)
    ok = _SM103_DEVICE_OK.get(idx)
    if ok is None:
        ok = is_sm103(dev)
        _SM103_DEVICE_OK[idx] = ok
    return ok


def _get_fp8_deepgemm_ops() -> tuple[Any, Any, Any]:
    """Return cached ``(fp8_gemm_nt, get_pdl, set_pdl)`` with ``sys.modules`` invalidation."""
    global _CACHED_DG_MOD, _CACHED_DG_MOD_NAME, _CACHED_DG_OPS
    mod = _CACHED_DG_MOD
    if (
        mod is not None
        and _CACHED_DG_MOD_NAME
        and sys.modules.get(_CACHED_DG_MOD_NAME) is mod
        and _CACHED_DG_OPS is not None
    ):
        return _CACHED_DG_OPS
    mod = _load_fp8_deep_gemm()
    mod_name = getattr(mod, "__name__", "") or "deep_gemm"
    ops = (
        mod.fp8_gemm_nt,
        getattr(mod, "get_pdl", None),
        getattr(mod, "set_pdl", None),
    )
    _CACHED_DG_MOD = mod
    _CACHED_DG_MOD_NAME = mod_name
    _CACHED_DG_OPS = ops
    return ops


def _call_fp8_gemm_nt(
    fp8_gemm_nt: Any,
    get_pdl: Any,
    set_pdl: Any,
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    out: torch.Tensor,
    enable_pdl: bool,
) -> None:
    if get_pdl is not None and set_pdl is not None:
        prev_pdl = bool(get_pdl())
        if prev_pdl != enable_pdl:
            set_pdl(enable_pdl)
            try:
                fp8_gemm_nt((x_fp8, x_scale), (w_fp8, w_scale), out)
            finally:
                set_pdl(prev_pdl)
            return
    fp8_gemm_nt((x_fp8, x_scale), (w_fp8, w_scale), out)


def _get_small_m_act_quant_runner() -> Any:
    """Return AOT-compiled 4-warp quarter-warp L2-warm early-PDL SM100 1x128 act quantizer."""
    return _get_sm100_act_quant_packed_runner(warps_per_cta=4, cs_store=False, early_pdl=True)


def _build_lean_sm100_fp8_gemm_class() -> type:
    """Lazily construct 6-warp SM100 CuTe block-scaled small-M FP8 dense GEMM class."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import Boolean, Int64, Uint32, const_expr
    from cutlass.cute.nvgpu import cpasync, tcgen05
    import cutlass.pipeline as pipeline
    from cutlass.utils import LayoutEnum
    import cutlass.utils.blackwell_helpers as sm100_utils
    import cutlass.utils.blockscaled_layout as blockscaled_utils
    from quack import copy_utils, layout_utils
    from quack.pipeline import PipelineAsyncUmma, PipelineTmaUmma, PipelineUmmaAsync

    from ..cute_ptx_mem import (
        ld_global_u32 as _ld_global_u32,
        st_shared_v4_u32 as _fp8_lean_st_shared_v4_u32,
    )

    class _LeanSm100Fp8Gemm:
        """1-CTA 6-warp SM100 CuTe block-scaled FP8 GEMM (0-ULP parity with DeepGEMM fp8_gemm_nt).

        Non-swapped (``swap_ab=False``): ``A = X_fp8 [M, K]``, ``B = W_fp8 [N, K]``, ``D = [M, N]``.
        Swapped (``swap_ab=True``):      ``A = W_fp8 [N, K]``, ``B = X_fp8 [M, K]``, ``D^T = [N, M]``.
        Warps 0..3: Epilogue (Warp 0 also unpacks packed INT32 UE8M0 scales every 4 k-tiles via
                    128-bit ``st.shared.v4.u32`` into ``sSFA``/``sSFB``).
        Warp 4:     ``tcgen05`` S2T scale copies + ``MmaMXF8F6F4Op`` (``UMMA_K=32``, ``sf_vec=32``).
        Warp 5:     TMA A + TMA B with L2 eviction hints and early PDL launch.
        """

        def __init__(
            self,
            tile_n: int,
            ab_stage: int,
            swap_ab: bool = False,
            tile_k: int = 128,
            early_pdl_tail: int = 2,
        ):
            self.tile_m = 128
            self.tile_n = tile_n
            self.tile_k = tile_k
            self.mma_tiler = (self.tile_m, self.tile_n, self.tile_k)
            self.cta_tile_shape_mnk = self.mma_tiler
            self.ab_stage = ab_stage
            self.swap_ab = swap_ab
            self.early_pdl_tail = early_pdl_tail
            self.sf_vec_size = 32
            self.acc_dtype = cutlass.Float32
            self.sf_dtype = cutlass.Float8E8M0FNU
            self.cta_group = tcgen05.CtaGroup.ONE
            self.allocator_warp_id = 1
            self.sf_warp_id = 0
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.threads_per_cta = 6 * 32

        def _setup(self, mD):
            self.a_dtype = cutlass.Float8E4M3FN
            self.b_dtype = cutlass.Float8E4M3FN
            self.d_dtype = mD.element_type
            self.d_layout = LayoutEnum.from_tensor(mD)

            self.tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
                self.a_dtype,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
                self.sf_dtype,
                self.sf_vec_size,
                self.cta_group,
                (self.tile_m, self.tile_n),
            )
            self.cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout((1, 1, 1)),
                (self.tiled_mma.thr_id.shape,),
            )
            self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
                self.cta_tile_shape_mnk,
                False,
                self.d_layout,
                self.d_dtype,
            )
            self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
                self.tiled_mma, self.mma_tiler, self.a_dtype, self.ab_stage
            )
            self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
                self.tiled_mma, self.mma_tiler, self.b_dtype, self.ab_stage
            )
            self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
                self.tiled_mma, self.mma_tiler, self.sf_vec_size, self.ab_stage
            )
            self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
                self.tiled_mma, self.mma_tiler, self.sf_vec_size, self.ab_stage
            )
            acc_shape = self.tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = self.tiled_mma.make_fragment_C(cute.append(acc_shape, 1))
            acc_cols = tcgen05.find_tmem_tensor_col_offset(tCtAcc_fake)
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                self.tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFA_fake = cute.make_tensor(
                cute.make_ptr(self.sf_dtype, 0, cute.AddressSpace.tmem), tCtSFA_layout
            )
            sfa_cols = tcgen05.find_tmem_tensor_col_offset(tCtSFA_fake)
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                self.tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFB_fake = cute.make_tensor(
                cute.make_ptr(self.sf_dtype, 0, cute.AddressSpace.tmem), tCtSFB_layout
            )
            sfb_cols = tcgen05.find_tmem_tensor_col_offset(tCtSFB_fake)
            total_cols = acc_cols + sfa_cols + sfb_cols
            alloc_cols = 32
            while alloc_cols < total_cols:
                alloc_cols *= 2
            self.num_tmem_alloc_cols = alloc_cols
            self.acc_tmem_col_offset = acc_cols
            self.sfa_tmem_col_offset = sfa_cols

        @cute.jit
        def __call__(self, mX_in, mSx_in, mW_in, mSw_in, mD_in, stream):
            if const_expr(self.swap_ab):
                mA_2d, mB_2d = mW_in, mX_in
                mSa_2d, mSb_2d = mSw_in, mSx_in
                mD_2d = cute.make_tensor(mD_in.iterator, cute.select(mD_in.layout, mode=[1, 0]))
            else:
                mA_2d, mB_2d = mX_in, mW_in
                mSa_2d, mSb_2d = mSx_in, mSw_in
                mD_2d = mD_in

            mA = layout_utils.expand(mA_2d, 2, 1)
            mB = layout_utils.expand(mB_2d, 2, 1)
            mD = layout_utils.expand(mD_2d, 2, 1)
            self._setup(mD)

            a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
            b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
                mA,
                a_smem_layout,
                self.mma_tiler,
                self.tiled_mma,
                self.cluster_layout_vmnk.shape,
            )
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
                mB,
                b_smem_layout,
                self.mma_tiler,
                self.tiled_mma,
                self.cluster_layout_vmnk.shape,
            )
            self.num_tma_load_bytes = (
                cute.size_in_bytes(self.a_dtype, a_smem_layout)
                + cute.size_in_bytes(self.b_dtype, b_smem_layout)
            )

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
                sSFA: cute.struct.Align[
                    cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)],
                    128,
                ]
                sSFB: cute.struct.Align[
                    cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfb_smem_layout_staged)],
                    128,
                ]

            self.shared_storage = SharedStorage
            a_rows = cute.size(mA_2d, mode=[0])
            b_rows = cute.size(mB_2d, mode=[0])
            grid_m = cute.ceil_div(a_rows, self.tile_m)
            grid_n = cute.ceil_div(b_rows, self.tile_n)
            sa_stride_k = mSa_2d.stride[1]
            sb_stride_k = mSb_2d.stride[1]

            self.kernel(
                self.tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                mSa_2d,
                sa_stride_k,
                mSb_2d,
                sb_stride_k,
                mD,
                self.cluster_layout_vmnk,
                self.a_smem_layout_staged,
                self.b_smem_layout_staged,
                self.sfa_smem_layout_staged,
                self.sfb_smem_layout_staged,
                self.epi_tile,
            ).launch(
                grid=(grid_m, grid_n, 1),
                block=(self.threads_per_cta, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(
            self,
            tiled_mma,
            tma_atom_a,
            mA_mkl,
            tma_atom_b,
            mB_nkl,
            mSa_mk,
            sa_stride_k,
            mSb_nk,
            sb_stride_k,
            mD_mnl,
            cluster_layout_vmnk,
            a_smem_layout,
            b_smem_layout,
            sfa_smem_layout,
            sfb_smem_layout,
            epi_tile,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)

            bidx, bidy, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)

            ab_pipeline = PipelineTmaUmma.create(
                num_stages=self.ab_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=self.num_tma_load_bytes,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            sf_pipeline = PipelineAsyncUmma.create(
                num_stages=self.ab_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
                elect_one_commit=True,
                syncwarp_before_commit=True,
                elect_one_release=False,
                syncwarp_before_release=False,
            )
            acc_pipeline = PipelineUmmaAsync.create(
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
                elect_one_release=True,
                syncwarp_before_release=False,
            )

            tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=4 * 32)
            tmem_free_barrier = pipeline.NamedBarrier(
                barrier_id=2, num_threads=self.threads_per_cta
            )
            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=tmem_alloc_barrier,
                allocator_warp_id=self.allocator_warp_id,
                is_two_cta=False,
            )

            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()
            tmem.allocate(self.num_tmem_alloc_cols)

            sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
            sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
            sSFA = storage.sSFA.get_tensor(sfa_smem_layout)
            sSFB = storage.sSFB.get_tensor(sfb_smem_layout)

            thr_mma = tiled_mma.get_slice(0)
            mA_mk = mA_mkl[None, None, 0]
            mB_nk = mB_nkl[None, None, 0]
            mD_mn = mD_mnl[None, None, 0]
            m_total = cute.size(mA_mk, mode=[0])
            n_total = cute.size(mB_nk, mode=[0])
            len_k = cute.size(mA_mk, mode=[1])
            k_tile_cnt = cute.ceil_div(len_k, self.tile_k)

            if warp_idx == self.tma_warp_id:
                cute.arch.griddepcontrol_wait()
                gA_mk = cute.local_tile(mA_mk, cute.select(self.mma_tiler, [0, 2]), (bidx, None))
                gB_nk = cute.local_tile(mB_nk, cute.select(self.mma_tiler, [1, 2]), (bidy, None))
                tCgA = thr_mma.partition_A(gA_mk)
                tCgB = thr_mma.partition_B(gB_nk)
                pol_a = Int64(_EVICT_FIRST if self.swap_ab else _EVICT_LAST)
                pol_b = Int64(_EVICT_LAST if self.swap_ab else _EVICT_FIRST)
                copy_A = copy_utils.tma_get_block_copy_fn(
                    tma_atom_a,
                    src_tensor=tCgA,
                    dst_tensor=sA,
                    tma_multicast={"cluster_shape": (1, 1), "multicast_dim": "M"},
                    cache_policy=pol_a,
                )
                copy_B = copy_utils.tma_get_block_copy_fn(
                    tma_atom_b,
                    src_tensor=tCgB,
                    dst_tensor=sB,
                    tma_multicast={"cluster_shape": (1, 1), "multicast_dim": "N"},
                    cache_policy=pol_b,
                )
                ab_prod_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.ab_stage
                )
                peek_empty = Boolean(True)
                if 0 < k_tile_cnt:
                    peek_empty = ab_pipeline.producer_try_acquire(ab_prod_state)
                pdl_trigger = k_tile_cnt - self.early_pdl_tail
                if pdl_trigger < 0:
                    pdl_trigger = 0
                for k_tile in cutlass.range(k_tile_cnt, unroll=1):
                    ab_pipeline.producer_acquire(ab_prod_state, peek_empty)
                    bar_ptr = ab_pipeline.producer_get_barrier(ab_prod_state)
                    stg = ab_prod_state.index
                    copy_A(k_tile, stg, tma_bar_ptr=bar_ptr)
                    copy_B(k_tile, stg, tma_bar_ptr=bar_ptr)
                    ab_pipeline.producer_commit(ab_prod_state)
                    if k_tile == pdl_trigger:
                        cute.arch.griddepcontrol_launch_dependents()
                    ab_prod_state.advance()
                    peek_empty = Boolean(True)
                    if k_tile + 1 < k_tile_cnt:
                        peek_empty = ab_pipeline.producer_try_acquire(ab_prod_state)

            if warp_idx != self.tma_warp_id and warp_idx != self.sf_warp_id:
                tmem.wait_for_alloc()

            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 1))

            if warp_idx == self.mma_warp_id:
                acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
                acc = tCtAcc_base[None, None, None, 0]

                sfa_tmem_ptr = cute.recast_ptr(
                    acc_tmem_ptr + self.acc_tmem_col_offset, dtype=self.sf_dtype
                )
                tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                    tiled_mma,
                    self.mma_tiler,
                    self.sf_vec_size,
                    cute.slice_(sfa_smem_layout, (None, None, None, 0)),
                )
                tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)

                sfb_tmem_ptr = cute.recast_ptr(
                    acc_tmem_ptr + self.acc_tmem_col_offset + self.sfa_tmem_col_offset,
                    dtype=self.sf_dtype,
                )
                tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                    tiled_mma,
                    self.mma_tiler,
                    self.sf_vec_size,
                    cute.slice_(sfb_smem_layout, (None, None, None, 0)),
                )
                tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)

                copy_s2t_sfa = copy_utils.s2t_get_copy_fn(sSFA, tCtSFA, self.cta_group)
                copy_s2t_sfb = copy_utils.s2t_get_copy_fn(sSFB, tCtSFB, self.cta_group)

                tCrA = tiled_mma.make_fragment_A(sA)
                tCrB = tiled_mma.make_fragment_B(sB)
                ab_cons_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.ab_stage
                )
                sf_cons_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.ab_stage
                )
                acc_prod_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, 1
                )

                peek_ab = Boolean(True)
                peek_sf = Boolean(True)
                if 0 < k_tile_cnt:
                    peek_ab = ab_pipeline.consumer_try_wait(ab_cons_state)
                    peek_sf = sf_pipeline.consumer_try_wait(sf_cons_state)

                acc_pipeline.producer_acquire(acc_prod_state)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                num_k_blocks = cute.size(tCrA, mode=[2])
                for k_tile in cutlass.range(k_tile_cnt, unroll=1):
                    ab_pipeline.consumer_wait(ab_cons_state, peek_ab)
                    sf_pipeline.consumer_wait(sf_cons_state, peek_sf)
                    stg = ab_cons_state.index
                    copy_s2t_sfa(stg)
                    copy_s2t_sfb(stg)
                    for k_blk_idx in cutlass.range(num_k_blocks, unroll_full=True):
                        sf_coord = (None, None, k_blk_idx)
                        k_coord = (None, None, k_blk_idx, stg)
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA[sf_coord].iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB[sf_coord].iterator)
                        cute.gemm(tiled_mma, acc, tCrA[k_coord], tCrB[k_coord], acc)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    ab_pipeline.consumer_release(ab_cons_state)
                    sf_pipeline.consumer_release(sf_cons_state)
                    ab_cons_state.advance()
                    sf_cons_state.advance()
                    peek_ab = Boolean(True)
                    peek_sf = Boolean(True)
                    if k_tile + 1 < k_tile_cnt:
                        peek_ab = ab_pipeline.consumer_try_wait(ab_cons_state)
                        peek_sf = sf_pipeline.consumer_try_wait(sf_cons_state)
                acc_pipeline.producer_commit(acc_prod_state)

            if warp_idx == self.sf_warp_id:
                lane = tidx & 31
                m64 = Int64(m_total)
                n64 = Int64(n_total)
                sa_sk64 = Int64(sa_stride_k)
                sb_sk64 = Int64(sb_stride_k)
                sa_base_ptr = mSa_mk.iterator.toint()
                sb_base_ptr = mSb_nk.iterator.toint()
                a_row_base = (Int64(bidx) << 7) + Int64(lane)
                b_row_base = Int64(bidy) * Int64(self.tile_n) + Int64(lane)

                sSFA_base_u32 = Uint32(storage.sSFA.data_ptr().toint())
                sSFB_base_u32 = Uint32(storage.sSFB.data_ptr().toint())
                lane_sf_off = Uint32(lane << 4)

                cute.arch.griddepcontrol_wait()
                sf_prod_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.ab_stage
                )
                peek_sf_empty = Boolean(True)
                if 0 < k_tile_cnt:
                    peek_sf_empty = sf_pipeline.producer_try_acquire(sf_prod_state)

                sa0 = Uint32(0)
                sa1 = Uint32(0)
                sa2 = Uint32(0)
                sa3 = Uint32(0)
                sb0 = Uint32(0)
                sb1 = Uint32(0)
                b_groups = (self.tile_n + 31) >> 5

                sub_mask = 3 if const_expr(self.tile_k == 128) else 1
                pack_shift = 2 if const_expr(self.tile_k == 128) else 1
                stage_bytes = 512 if const_expr(self.tile_k == 128) else 1024
                blocks_per_tile = self.tile_k >> 7

                for k_tile in cutlass.range(k_tile_cnt, unroll=1):
                    sub_k = k_tile & sub_mask
                    if sub_k == 0:
                        k_pack = Int64(k_tile) >> pack_shift
                        a_off = k_pack * sa_sk64 + a_row_base
                        sa0 = (
                            Uint32(_ld_global_u32(sa_base_ptr + a_off * Int64(4)))
                            if a_row_base < m64
                            else Uint32(0)
                        )
                        sa1 = (
                            Uint32(_ld_global_u32(sa_base_ptr + (a_off + Int64(32)) * Int64(4)))
                            if (a_row_base + Int64(32)) < m64
                            else Uint32(0)
                        )
                        sa2 = (
                            Uint32(_ld_global_u32(sa_base_ptr + (a_off + Int64(64)) * Int64(4)))
                            if (a_row_base + Int64(64)) < m64
                            else Uint32(0)
                        )
                        sa3 = (
                            Uint32(_ld_global_u32(sa_base_ptr + (a_off + Int64(96)) * Int64(4)))
                            if (a_row_base + Int64(96)) < m64
                            else Uint32(0)
                        )

                        b_off = k_pack * sb_sk64 + b_row_base
                        sb0 = (
                            Uint32(_ld_global_u32(sb_base_ptr + b_off * Int64(4)))
                            if (lane < self.tile_n and b_row_base < n64)
                            else Uint32(0)
                        )
                        if const_expr(b_groups >= 2):
                            sb1 = (
                                Uint32(_ld_global_u32(sb_base_ptr + (b_off + Int64(32)) * Int64(4)))
                                if ((32 + lane) < self.tile_n and (b_row_base + Int64(32)) < n64)
                                else Uint32(0)
                            )

                    sf_pipeline.producer_acquire(sf_prod_state, peek_sf_empty)
                    stg = Uint32(sf_prod_state.index)
                    sfa_s = sSFA_base_u32 + stg * Uint32(stage_bytes) + lane_sf_off
                    sfb_s = sSFB_base_u32 + stg * Uint32(stage_bytes) + lane_sf_off
                    sh_base = Uint32(sub_k << (3 if const_expr(self.tile_k == 128) else 4))

                    for blk in cutlass.range_constexpr(blocks_per_tile):
                        sh = sh_base + Uint32(blk * 8)
                        off_b = Uint32(blk * 512)
                        _fp8_lean_st_shared_v4_u32(
                            sfa_s + off_b,
                            ((sa0 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                            ((sa1 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                            ((sa2 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                            ((sa3 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                        )
                        _fp8_lean_st_shared_v4_u32(
                            sfb_s + off_b,
                            ((sb0 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                            ((sb1 >> sh) & Uint32(0xFF)) * Uint32(0x01010101)
                            if const_expr(b_groups >= 2)
                            else Uint32(0),
                            Uint32(0),
                            Uint32(0),
                        )

                    cute.arch.fence_proxy("async.shared", space="cta")
                    sf_pipeline.producer_commit(sf_prod_state)
                    sf_prod_state.advance()
                    peek_sf_empty = Boolean(True)
                    if k_tile + 1 < k_tile_cnt:
                        peek_sf_empty = sf_pipeline.producer_try_acquire(sf_prod_state)

            if warp_idx < 4:
                acc_cons_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, 1
                )
                acc_pipeline.consumer_wait(acc_cons_state)
                acc_tmem_ptr_epi = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(acc_tmem_ptr_epi, tCtAcc_fake.layout)
                copy_atom_t2r = sm100_utils.get_tmem_load_op(
                    self.cta_tile_shape_mnk,
                    self.d_layout,
                    self.d_dtype,
                    self.acc_dtype,
                    epi_tile,
                    False,
                )
                tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
                tiled_copy_t2r = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
                tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
                cAcc = cute.make_identity_tensor(self.cta_tile_shape_mnk[:2])
                cAcc_epi = cute.flat_divide(cAcc, epi_tile)
                tTR_cAcc = thr_copy_t2r.partition_D(cAcc_epi)
                tTR_rAcc = cute.make_rmem_tensor(
                    tTR_cAcc[None, None, None, 0, 0].shape, self.acc_dtype
                )
                tTR_rD = cute.make_rmem_tensor(tTR_rAcc.shape, self.d_dtype)
                gD_mn = cute.local_tile(mD_mn, self.cta_tile_shape_mnk[:2], (bidx, bidy))
                gD_epi = cute.flat_divide(gD_mn, epi_tile)
                tTR_gD = thr_copy_t2r.partition_D(gD_epi)
                m_limit = m_total - bidx * self.cta_tile_shape_mnk[0]
                n_limit = n_total - bidy * self.cta_tile_shape_mnk[1]
                full_tile = (m_limit >= self.cta_tile_shape_mnk[0]) and (
                    n_limit >= self.cta_tile_shape_mnk[1]
                )
                copy_atom_r2g = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.d_dtype)
                for epi_m in cutlass.range_constexpr(cute.size(tTR_tAcc, mode=[3])):
                    for epi_n in cutlass.range_constexpr(cute.size(tTR_tAcc, mode=[4])):
                        cute.copy(tiled_copy_t2r, tTR_tAcc[None, None, None, epi_m, epi_n, 0], tTR_rAcc)
                        tTR_rD.store(tTR_rAcc.load().to(self.d_dtype))
                        tTR_gD_sub = tTR_gD[None, None, None, epi_m, epi_n]
                        if full_tile:
                            cute.copy(copy_atom_r2g, tTR_rD, tTR_gD_sub)
                        else:
                            tTR_cAcc_sub = tTR_cAcc[None, None, None, epi_m, epi_n]
                            c_first = tTR_cAcc_sub[0]
                            c_last = tTR_cAcc_sub[cute.size(tTR_rD) - 1]
                            if (c_last[0] < m_limit) and (c_last[1] < n_limit):
                                cute.copy(copy_atom_r2g, tTR_rD, tTR_gD_sub)
                            elif (c_first[0] < m_limit) and (c_first[1] < n_limit):
                                for idx in cutlass.range(cute.size(tTR_rD), unroll_full=True):
                                    coord = tTR_cAcc_sub[idx]
                                    if (coord[0] < m_limit) and (coord[1] < n_limit):
                                        tTR_gD_sub[idx] = tTR_rD[idx]
                cute.arch.fence_view_async_tmem_load()
                acc_pipeline.consumer_release(acc_cons_state)

            tmem.relinquish_alloc_permit()
            tmem_free_barrier.arrive_and_wait()
            acc_tmem_ptr_free = tmem.retrieve_ptr(self.acc_dtype)
            tmem.free(acc_tmem_ptr_free)

    return _LeanSm100Fp8Gemm


def _get_lean_fp8_gemm_class() -> type:
    global _LEAN_FP8_GEMM_CLS
    cls = _LEAN_FP8_GEMM_CLS
    if cls is None:
        cls = _build_lean_sm100_fp8_gemm_class()
        _LEAN_FP8_GEMM_CLS = cls
    return cls


def _get_sm100_lean_fp8_gemm_runner(spec_name: str) -> Any:
    """Return AOT-compiled 1-CTA Lean SM100 FP8 dense GEMM runner for ``spec_name``."""
    runner = _LEAN_FP8_GEMM_RUNNERS.get(spec_name)
    if runner is not None:
        return runner
    tile_n, tile_k, ab_stage, swap_ab = _LEAN_FP8_GEMM_SPECS[spec_name]
    with _CUTE_LOCK:
        runner = _LEAN_FP8_GEMM_RUNNERS.get(spec_name)
        if runner is not None:
            return runner

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            cls = _get_lean_fp8_gemm_class()
            m_sym = cute.sym_int()
            n_sym = cute.sym_int(divisibility=64)
            k_sym = cute.sym_int(divisibility=tile_k)
            kp_sym = cute.sym_int()
            sx_sk_sym = cute.sym_int64(divisibility=4)
            sw_sk_sym = cute.sym_int64(divisibility=4)
            mX = cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN, (m_sym, k_sym), stride=(k_sym, 1), assumed_align=16
            )
            mSx = cute.runtime.make_fake_tensor(
                cutlass.Int32, (m_sym, kp_sym), stride=(1, sx_sk_sym), assumed_align=16
            )
            mW = cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN, (n_sym, k_sym), stride=(k_sym, 1), assumed_align=16
            )
            mSw = cute.runtime.make_fake_tensor(
                cutlass.Int32, (n_sym, kp_sym), stride=(1, sw_sk_sym), assumed_align=16
            )
            mD = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (m_sym, n_sym), stride=(n_sym, 1), assumed_align=16
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                cls(tile_n=tile_n, ab_stage=ab_stage, swap_ab=swap_ab, tile_k=tile_k),
                mX,
                mSx,
                mW,
                mSw,
                mD,
                stream,
                options="--enable-tvm-ffi",
            )

        common_dir = Path(__file__).resolve().parents[1]
        runner = load_or_compile_cute_aot(
            key_parts=("sm100_fp8_lean_gemm_v3", spec_name, tile_n, tile_k, ab_stage, swap_ab),
            source_files=(
                Path(__file__),
                common_dir / "cute_ptx_mem.py",
                common_dir / "cute_ptx_math.py",
            ),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _LEAN_FP8_GEMM_RUNNERS[spec_name] = runner
        return runner


def _select_lean_fp8_gemm_spec(
    m: int,
    n: int,
    k: int,
    dev: torch.device | None = None,
) -> str:
    ns32_max_n = _arch_sm_count(dev) * 32
    use_k256 = (k & 255) == 0
    m_tiles_16 = (m + 15) >> 4
    if (
        m <= 16
        or (m <= 32 and n <= ns32_max_n)
        or (m <= 128 and n <= 1536)
        or (m <= 64 and n <= ns32_max_n and (n * k * m_tiles_16) <= 18_000_000)
    ):
        return "sw_16_k256_s5" if use_k256 else "sw_16_s11"
    if m <= 128 and n <= ns32_max_n:
        return "ns_32_k256_s5" if use_k256 else "ns_32_s10"
    return "ns_64_k256_s4" if use_k256 else "ns_64_s8"


def _can_use_lean_fp8_gemm(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    out: torch.Tensor,
    m: int,
    n: int,
    k: int,
) -> bool:
    max_m = _SM103_LEAN_FP8_GEMM_MAX_M if _is_sm103_cached(x_fp8.device) else _LEAN_FP8_GEMM_MAX_M
    if m <= 0 or m > max_m or n > _LEAN_FP8_GEMM_MAX_N:
        return False
    s_cols = (k + 511) >> 9
    return (
        x_fp8.is_contiguous()
        and w_fp8.is_contiguous()
        and out.is_contiguous()
        and w_fp8.dtype is torch.float8_e4m3fn
        and w_scale.dtype is torch.int32
        and out.dtype is torch.bfloat16
        and x_scale.ndim == 2
        and w_scale.ndim == 2
        and x_scale.shape == (m, s_cols)
        and w_scale.shape == (n, s_cols)
        and x_scale.stride(0) == 1
        and w_scale.stride(0) == 1
        and (x_scale.stride(1) & 3) == 0
        and (w_scale.stride(1) & 3) == 0
        and (
            (
                x_fp8.data_ptr()
                | x_scale.data_ptr()
                | w_fp8.data_ptr()
                | w_scale.data_ptr()
                | out.data_ptr()
            )
            & 15
        )
        == 0
    )


def _run_lean_fp8_gemm(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    out: torch.Tensor,
    m: int,
    n: int,
    k: int | None = None,
) -> None:
    k_dim = int(x_fp8.shape[1]) if k is None else k
    spec_name = _select_lean_fp8_gemm_spec(m, n, k_dim, x_fp8.device)
    runner = _LEAN_FP8_GEMM_RUNNERS.get(spec_name)
    if runner is None:
        runner = _get_sm100_lean_fp8_gemm_runner(spec_name)
    runner(x_fp8, x_scale, w_fp8, w_scale, out)


def _dispatch_fp8_gemm(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    out: torch.Tensor,
    m: int,
    n: int,
    k: int,
    *,
    x_aligned: bool = False,
) -> None:
    on_sm103 = _is_sm103_cached(x_fp8.device)
    lean_max_m = _SM103_LEAN_FP8_GEMM_MAX_M if on_sm103 else _LEAN_FP8_GEMM_MAX_M
    if (
        m <= lean_max_m
        and n <= _LEAN_FP8_GEMM_MAX_N
        and (
            (
                x_aligned
                and w_fp8.is_contiguous()
                and out.is_contiguous()
                and w_fp8.dtype is torch.float8_e4m3fn
                and w_scale.dtype is torch.int32
                and out.dtype is torch.bfloat16
                and w_scale.ndim == 2
                and w_scale.shape == (n, (k + 511) >> 9)
                and w_scale.stride(0) == 1
                and (w_scale.stride(1) & 3) == 0
                and ((w_fp8.data_ptr() | w_scale.data_ptr() | out.data_ptr()) & 15) == 0
            )
            or _can_use_lean_fp8_gemm(x_fp8, x_scale, w_fp8, w_scale, out, m, n, k)
        )
    ):
        _run_lean_fp8_gemm(x_fp8, x_scale, w_fp8, w_scale, out, m, n, k)
        return
    fp8_gemm_nt, get_pdl, set_pdl = _get_fp8_deepgemm_ops()
    # On SM103 (DeepGEMM 2.8.1), toggling PDL per call adds ~10-20 us host/launch overhead
    # while Lean CuTe already handles M <= 1024; keep B200 SM100 PDL threshold unchanged.
    enable_pdl = (not on_sm103) and (m * n * k) <= _FP8_LINEAR_PDL_MAX_MACS
    _call_fp8_gemm_nt(
        fp8_gemm_nt, get_pdl, set_pdl, x_fp8, x_scale, w_fp8, w_scale, out, enable_pdl
    )


_CURRENT_DEVICE = torch.cuda.current_device


def _quantize_act_for_linear(
    x: torch.Tensor,
    m: int,
    k: int,
    dev: torch.device,
    dev_idx: int,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    x_contig = x if x.is_contiguous() else x.contiguous()
    s_cols = (k + 511) >> 9
    if (
        x_contig.dtype is torch.bfloat16
        and s_cols <= 65535
        and (x_contig.data_ptr() & 15) == 0
    ):
        aligned_m = (m + 3) & ~3
        q_buf, s_buf = alloc_fp8_stream_scratch(
            _ACT_SCRATCH_BY_STREAM,
            m,
            k,
            m * k,
            aligned_m * s_cols,
            (m, s_cols),
            (1, aligned_m),
            dev,
            dev_idx,
        )
        if m <= _SMALL_M_ACT_QUANT_MAX_M:
            runner = _get_small_m_act_quant_runner()
        else:
            runner = _get_sm100_act_quant_packed_runner()
        runner(x_contig, q_buf, s_buf)
        return q_buf, s_buf, True
    q_buf, s_buf = _fp8_quantize_act_1x128_packed_sm100_fast(x_contig)
    return q_buf, s_buf, False


def sm100_fp8_linear_cute_prepare(
    device: torch.device | int | None = None,
    *,
    forward_only: bool = False,
) -> dict[str, Any]:
    """Precompile and AOT-cache SM100 CuTe quantizers and Lean small-M FP8 GEMM runners."""
    if device is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    elif isinstance(device, int):
        dev = torch.device("cuda", device)
    else:
        dev = device
    if not _is_sm100_cached(dev):
        raise RuntimeError(f"sm100_fp8_linear_cute_prepare requires SM100 CUDA device, got {dev}")
    with torch.cuda.device(dev):
        torch.cuda.current_stream(dev)
        _get_small_m_act_quant_runner()
        _get_sm100_act_quant_packed_runner()
        for spec_name in _LEAN_FP8_GEMM_SPECS:
            _get_sm100_lean_fp8_gemm_runner(spec_name)
        bwd_kernels: tuple[str, ...] = ()
        if not forward_only:
            bwd_info = sm100_fp8_backward_cute_prepare(dev)
            bwd_kernels = bwd_info["kernels"]
    return {
        "device": str(dev),
        "small_m_max_m": _SMALL_M_ACT_QUANT_MAX_M,
        "lean_fp8_gemm_specs": tuple(_LEAN_FP8_GEMM_SPECS.keys()),
        "backward_kernels": bwd_kernels,
    }


def sm100_fp8_linear_eligible(in_features: int, out_features: int) -> bool:
    """Return True when weight ``[out_features, in_features]`` satisfies DeepGEMM FP8 bounds."""
    return (
        in_features > 0
        and out_features > 0
        and (in_features & (FP8_BLOCK_SIZE - 1)) == 0
        and out_features >= 64
        and (out_features & 63) == 0
    )


def sm100_fp8_linear_forward_prequant(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run batch-invariant SM100 FP8 W8A8 ``x_fp8 @ w_fp8.T`` -> BF16 with pre-quantized ``x``."""
    if x_fp8.ndim != 2 or w_fp8.ndim != 2:
        raise ValueError(
            f"sm100_fp8_linear_forward_prequant expects 2D tensors, "
            f"got x_fp8={tuple(x_fp8.shape)} w={tuple(w_fp8.shape)}"
        )
    m, k = x_fp8.shape
    n, k_w = w_fp8.shape
    if k != k_w:
        raise ValueError(f"Inner dimension mismatch: x has K={k}, weight has K={k_w}")
    if k <= 0 or n < 64 or (k & 127) != 0 or (n & 63) != 0:
        raise ValueError(
            f"Shape [N={n}, K={k}] is ineligible for DeepGEMM FP8 W8A8 (requires K%128==0, N%64==0)"
        )
    if x_fp8.dtype is not torch.float8_e4m3fn or x_scale.dtype is not torch.int32:
        raise ValueError(
            f"prequant_x expects (float8_e4m3fn, int32 UE8M0), got ({x_fp8.dtype}, {x_scale.dtype})"
        )
    dev = x_fp8.device
    if not x_fp8.is_cuda or not _is_sm100_cached(dev):
        raise RuntimeError("sm100_fp8_linear_forward_prequant requires SM100 CUDA tensors")

    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    if m == 0:
        return out

    dev_idx = dev.index
    need_dev_ctx = dev_idx is not None and _CURRENT_DEVICE() != dev_idx
    dev_ctx = torch.cuda.device(dev) if need_dev_ctx else contextlib.nullcontext()
    with dev_ctx:
        _dispatch_fp8_gemm(x_fp8, x_scale, w_fp8, w_scale, out, m, n, k)
    return out


def sm100_fp8_linear_forward(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    use_ue8m0: bool = True,
    out: torch.Tensor | None = None,
    prequant_x: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Run batch-invariant SM100 FP8 W8A8 ``x @ w_fp8.T`` -> BF16 (Lean CuTe small-M + DeepGEMM)."""
    if x.ndim != 2 or w_fp8.ndim != 2:
        raise ValueError(
            f"sm100_fp8_linear_forward expects 2D tensors, got x={tuple(x.shape)} w={tuple(w_fp8.shape)}"
        )
    m, k = x.shape
    n, k_w = w_fp8.shape
    if k != k_w:
        raise ValueError(f"Inner dimension mismatch: x has K={k}, weight has K={k_w}")
    if k <= 0 or n < 64 or (k & 127) != 0 or (n & 63) != 0:
        raise ValueError(
            f"Shape [N={n}, K={k}] is ineligible for DeepGEMM FP8 W8A8 (requires K%128==0, N%64==0)"
        )
    dev = x.device
    if not x.is_cuda or not _is_sm100_cached(dev):
        raise RuntimeError("sm100_fp8_linear_forward requires SM100 CUDA tensors")
    if not use_ue8m0:
        raise ValueError(
            "SM100 DeepGEMM FP8 W8A8 requires UE8M0 hardware scales (use_ue8m0=True); "
            "unpacked FP32 scales are unsupported on SM100"
        )

    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    if m == 0:
        return out

    cur_dev = _CURRENT_DEVICE()
    dev_idx = dev.index if dev.index is not None else cur_dev
    need_dev_ctx = dev_idx != cur_dev
    dev_ctx = torch.cuda.device(dev) if need_dev_ctx else contextlib.nullcontext()

    with dev_ctx:
        if prequant_x is not None:
            x_fp8, x_scale = prequant_x
            if (
                x_fp8.shape != (m, k)
                or x_fp8.dtype is not torch.float8_e4m3fn
                or x_scale.dtype is not torch.int32
            ):
                raise ValueError(
                    f"prequant_x mismatch: expected shape {(m, k)} (float8_e4m3fn, int32), "
                    f"got {tuple(x_fp8.shape)} ({x_fp8.dtype}, {x_scale.dtype})"
                )
            _dispatch_fp8_gemm(x_fp8, x_scale, w_fp8, w_scale, out, m, n, k)
            return out

        x_fp8, x_scale, x_aligned = _quantize_act_for_linear(x, m, k, dev, dev_idx)
        _dispatch_fp8_gemm(x_fp8, x_scale, w_fp8, w_scale, out, m, n, k, x_aligned=x_aligned)
    return out


class _Sm100Fp8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        use_ue8m0: bool,
        fp8_backward: bool = False,
    ) -> torch.Tensor:
        w_fp8, w_scale = _resolve_fwd_fp8_weight(weight, use_ue8m0=use_ue8m0)
        out = sm100_fp8_linear_forward(x, w_fp8, w_scale, use_ue8m0=use_ue8m0)
        ctx.fp8_backward = bool(fp8_backward)
        ctx.save_for_backward(x, weight)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if grad_out.is_cuda:
            torch.cuda.set_device(grad_out.device)
        x, weight = ctx.saved_tensors
        need_x = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        if ctx.fp8_backward:
            grad_x, grad_w = sm100_fp8_linear_backward(
                grad_out,
                x,
                weight,
                need_x=need_x,
                need_w=need_w,
            )
            return grad_x, grad_w, None, None

        grad_bf16 = (
            grad_out
            if (grad_out.dtype is torch.bfloat16 and grad_out.is_contiguous())
            else grad_out.to(torch.bfloat16).contiguous()
        )
        grad_x = None
        grad_w = None
        if need_x:
            w_bf16 = weight if weight.dtype is torch.bfloat16 else weight.to(torch.bfloat16)
            grad_x = torch.mm(grad_bf16, w_bf16)
            if x.dtype is not torch.bfloat16:
                grad_x = grad_x.to(x.dtype)
        if need_w:
            x_bf16 = (
                x
                if (x.dtype is torch.bfloat16 and x.is_contiguous())
                else x.to(torch.bfloat16).contiguous()
            )
            grad_w = torch.mm(grad_bf16.t(), x_bf16)
            if weight.dtype is not torch.bfloat16:
                grad_w = grad_w.to(weight.dtype)
        return grad_x, grad_w, None, None


def sm100_fp8_linear_autograd(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    use_ue8m0: bool = True,
    fp8_backward: bool = False,
) -> torch.Tensor:
    """Apply SM100 FP8 W8A8 0-ULP forward with BF16 STE (default) or pure-FP8 backward."""
    shape = x.shape
    is_2d = len(shape) == 2
    x_2d = (
        x
        if (is_2d and x.is_contiguous())
        else x.reshape(-1, shape[-1]).contiguous()
    )
    if torch.is_grad_enabled() and (x_2d.requires_grad or weight.requires_grad):
        out = _Sm100Fp8LinearFn.apply(x_2d, weight, use_ue8m0, bool(fp8_backward))
    else:
        w_fp8, w_scale = _resolve_fwd_fp8_weight(weight, use_ue8m0=use_ue8m0)
        out = sm100_fp8_linear_forward(x_2d, w_fp8, w_scale, use_ue8m0=use_ue8m0)
    return out if is_2d else out.view(*shape[:-1], out.shape[-1])


__all__ = [
    "fp8_quantize_col_128x1_packed",
    "fp8_quantize_col_128x1_transposed_packed",
    "fp8_quantize_row_and_col_t_packed",
    "fp8_quantize_weight_128x128_nn",
    "fp8_quantize_weight_128x128_transposed",
    "fp8_transpose_weight_128x128",
    "fp8_weight_scale_to_nn",
    "sm100_fp8_backward_cute_prepare",
    "sm100_fp8_dgrad",
    "sm100_fp8_dgrad_eligible",
    "sm100_fp8_linear_autograd",
    "sm100_fp8_linear_backward",
    "sm100_fp8_linear_cute_prepare",
    "sm100_fp8_linear_eligible",
    "sm100_fp8_linear_forward",
    "sm100_fp8_linear_forward_prequant",
    "sm100_fp8_swiglu_mlp_backward",
    "sm100_fp8_wgrad",
    "sm100_fp8_wgrad_eligible",
]
