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

# PDL overlaps act-quant tail with DeepGEMM launch (verified 0-ULP tie/win through 275G MACs on B200/GB300).
_FP8_LINEAR_PDL_MAX_MACS: int = 280_000_000_000
_SMALL_M_ACT_QUANT_MAX_M: int = 256
_LEAN_FP8_GEMM_MAX_M: int = 256
_SM103_LEAN_FP8_GEMM_MAX_M: int = 1024
_LEAN_FP8_2CTA_MAX_M: int = 2048
_LEAN_FP8_2CTA_NARROW_N_MAX_M: int = 4096
_LEAN_FP8_2CTA_MAX_N: int = 6144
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

# 2-CTA Lean FP8 specs (SM103 M=256..4096 for N<=4096 / M<=2048 for N<=6144;
# SM100 M==256: N==4096 -> ns_64_c21_k256_s5, 4096<N<=6144 -> ns_128_c21_k256_s4).
# Preserves exact sequential UMMA_K=32 (1x128 UE8M0) accumulation order (0-ULP vs DeepGEMM).
_LEAN_FP8_2CTA_GEMM_SPECS: dict[str, tuple[int, int, int, bool, int]] = {
    "ns_128_c21_k256_s4": (128, 256, 4, False, 2),
    "ns_128_c21_s7": (128, 128, 7, False, 2),
    "ns_64_c21_k256_s5": (64, 256, 5, False, 2),
}

# Persistent 1-CTA / 2-CTA FP8 GEMM candidate specs (unrouted until GPU-verified):
#   spec_name -> (tile_n, tile_k, ab_stage, acc_stage, sf_pipe_stages, cluster_m)
#   swap_ab=0 requires cluster=(1, 1) for 1-CTA or cluster=(2, 1) for 2-CTA (never (1, 2)).
_PERSISTENT_2CTA_FP8_SPECS: dict[str, tuple[int, int, int, int, int, int]] = {
    "p2cta_128_k128_s6": (128, 128, 6, 2, 2, 2),
    "p2cta_128_k256_s4": (128, 256, 4, 2, 2, 2),
    "p1cta_128x256_k128_s4": (256, 128, 4, 1, 2, 1),
    "p2cta_256x224_k128_s6": (224, 128, 6, 1, 2, 2),
    "p2cta_256x224_k128_s6_a2": (224, 128, 6, 2, 2, 2),
    "p2cta_256x256_k128_s5": (256, 128, 5, 1, 2, 2),
    "p2cta_256x176_k128_s7_e16_es2": (176, 128, 7, 2, 2, 2),
    "p2cta_256x192_k128_s6_e64_es1": (192, 128, 6, 2, 2, 2),
}
# Optional TMA_STORE epilogue config (epi_tn, epi_stage) keyed by persistent spec name.
_PERSISTENT_2CTA_FP8_TMA_EPI: dict[str, tuple[int, int]] = {
    "p2cta_256x176_k128_s7_e16_es2": (16, 2),
    "p2cta_256x192_k128_s6_e64_es1": (64, 1),
}

_CACHED_DG_MOD: Any = None
_CACHED_DG_MOD_NAME: str = ""
_CACHED_DG_OPS: tuple[Any, Any, Any] | None = None
_SM100_DEVICE_OK: dict[int, bool] = {}
_SM103_DEVICE_OK: dict[int, bool] = {}

_CUTE_LOCK = threading.Lock()
_LEAN_FP8_GEMM_CLS: type | None = None
_LEAN_FP8_GEMM_RUNNERS: dict[str, Any] = {}
_PERSISTENT_2CTA_FP8_GEMM_CLS: type | None = None
_PERSISTENT_2CTA_FP8_RUNNERS: dict[str, Any] = {}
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
    from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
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
            cluster_m: int = 1,
        ):
            self.cluster_m = int(cluster_m)
            self.use_2cta_instrs = self.cluster_m == 2
            self.tile_m = 256 if self.use_2cta_instrs else 128
            self.tile_n = tile_n
            self.tile_k = tile_k
            self.mma_tiler = (self.tile_m, self.tile_n, self.tile_k)
            self.cluster_shape_mnk = (self.cluster_m, 1, 1)
            self.cta_tile_shape_mnk = (
                self.tile_m // self.cluster_m,
                self.tile_n,
                self.tile_k,
            )
            self.ab_stage = ab_stage
            self.swap_ab = swap_ab
            self.early_pdl_tail = early_pdl_tail
            self.sf_vec_size = 32
            self.acc_dtype = cutlass.Float32
            self.sf_dtype = cutlass.Float8E8M0FNU
            self.cta_group = (
                tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE
            )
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
                cute.make_layout(self.cluster_shape_mnk),
                (self.tiled_mma.thr_id.shape,),
            )
            self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
                self.cta_tile_shape_mnk,
                self.use_2cta_instrs,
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
            grid_m = cute.ceil_div(a_rows, self.tile_m) * self.cluster_m
            grid_n = cute.ceil_div(b_rows, self.tile_n)
            sa_stride_k = mSa_2d.stride[1]
            sb_stride_k = mSb_2d.stride[1]

            launch_kw: dict[str, Any] = {
                "grid": (grid_m, grid_n, 1),
                "block": (self.threads_per_cta, 1, 1),
                "stream": stream,
                "use_pdl": True,
            }
            if const_expr(self.cluster_m > 1):
                launch_kw["cluster"] = self.cluster_shape_mnk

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
            ).launch(**launch_kw)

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
            atom_thr_size = cute.size(tiled_mma.thr_id.shape)
            use_2cta_instrs = atom_thr_size == 2
            mma_tile_coord_v = bidx % atom_thr_size
            is_leader_cta = mma_tile_coord_v == 0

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
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, atom_thr_size),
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
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 4 * atom_thr_size
                ),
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
                is_two_cta=use_2cta_instrs,
            )

            if const_expr(cute.size(cluster_layout_vmnk) > 1):
                pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)
                pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)
            else:
                cute.arch.mbarrier_init_fence()
                cute.arch.barrier()
            tmem.allocate(self.num_tmem_alloc_cols)

            sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
            sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
            sSFA = storage.sSFA.get_tensor(sfa_smem_layout)
            sSFB = storage.sSFB.get_tensor(sfb_smem_layout)

            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
            mA_mk = mA_mkl[None, None, 0]
            mB_nk = mB_nkl[None, None, 0]
            mD_mn = mD_mnl[None, None, 0]
            m_total = cute.size(mA_mk, mode=[0])
            n_total = cute.size(mB_nk, mode=[0])
            len_k = cute.size(mA_mk, mode=[1])
            k_tile_cnt = cute.ceil_div(len_k, self.tile_k)

            if warp_idx == self.tma_warp_id:
                cute.arch.griddepcontrol_wait()
                gA_mk = cute.local_tile(
                    mA_mk, cute.select(self.mma_tiler, [0, 2]), (bidx // atom_thr_size, None)
                )
                gB_nk = cute.local_tile(mB_nk, cute.select(self.mma_tiler, [1, 2]), (bidy, None))
                tCgA = thr_mma.partition_A(gA_mk)
                tCgB = thr_mma.partition_B(gB_nk)
                pol_a = Int64(_EVICT_FIRST if self.swap_ab else _EVICT_LAST)
                pol_b = Int64(_EVICT_LAST if self.swap_ab else _EVICT_FIRST)
                copy_A = copy_utils.tma_get_block_copy_fn(
                    tma_atom_a,
                    src_tensor=tCgA,
                    dst_tensor=sA,
                    tma_multicast={"cluster_shape": self.cluster_shape_mnk[:2], "multicast_dim": "M"},
                    cache_policy=pol_a,
                )
                copy_B = copy_utils.tma_get_block_copy_fn(
                    tma_atom_b,
                    src_tensor=tCgB,
                    dst_tensor=sB,
                    tma_multicast={"cluster_shape": self.cluster_shape_mnk[:2], "multicast_dim": "N"},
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
                if 0 < k_tile_cnt and is_leader_cta:
                    peek_ab = ab_pipeline.consumer_try_wait(ab_cons_state)
                    peek_sf = sf_pipeline.consumer_try_wait(sf_cons_state)

                if is_leader_cta:
                    acc_pipeline.producer_acquire(acc_prod_state)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                num_k_blocks = cute.size(tCrA, mode=[2])
                for k_tile in cutlass.range(k_tile_cnt, unroll=1):
                    if is_leader_cta:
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
                    if k_tile + 1 < k_tile_cnt and is_leader_cta:
                        peek_ab = ab_pipeline.consumer_try_wait(ab_cons_state)
                        peek_sf = sf_pipeline.consumer_try_wait(sf_cons_state)
                if is_leader_cta:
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
                sb2 = Uint32(0)
                sb3 = Uint32(0)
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
                        if const_expr(b_groups >= 3):
                            sb2 = (
                                Uint32(_ld_global_u32(sb_base_ptr + (b_off + Int64(64)) * Int64(4)))
                                if ((64 + lane) < self.tile_n and (b_row_base + Int64(64)) < n64)
                                else Uint32(0)
                            )
                        if const_expr(b_groups >= 4):
                            sb3 = (
                                Uint32(_ld_global_u32(sb_base_ptr + (b_off + Int64(96)) * Int64(4)))
                                if ((96 + lane) < self.tile_n and (b_row_base + Int64(96)) < n64)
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
                            ((sb2 >> sh) & Uint32(0xFF)) * Uint32(0x01010101)
                            if const_expr(b_groups >= 3)
                            else Uint32(0),
                            ((sb3 >> sh) & Uint32(0xFF)) * Uint32(0x01010101)
                            if const_expr(b_groups >= 4)
                            else Uint32(0),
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
                    use_2cta_instrs,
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
            if const_expr(cute.size(cluster_layout_vmnk) > 1):
                cute.arch.cluster_arrive_relaxed()
                cute.arch.cluster_wait()
            acc_tmem_ptr_free = tmem.retrieve_ptr(self.acc_dtype)
            tmem.free(acc_tmem_ptr_free)

    return _LeanSm100Fp8Gemm


def _build_persistent_2cta_sm100_fp8_gemm_class() -> type:
    """Lazily construct 7-warp persistent 1-CTA/2-CTA SM100/SM103 CuTe block-scaled FP8 GEMM class."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import Boolean, Int32, Int64, Uint32, const_expr
    from cutlass.cute.nvgpu import cpasync, tcgen05
    import cutlass.pipeline as pipeline
    from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
    from cutlass.utils import LayoutEnum
    import cutlass.utils.blackwell_helpers as sm100_utils
    import cutlass.utils.blockscaled_layout as blockscaled_utils
    from quack import copy_utils, layout_utils
    from quack.pipeline import PipelineAsyncUmma, PipelineTmaUmma, PipelineUmmaAsync

    from ..cute_ptx_mem import (
        ld_global_u32 as _ld_global_u32,
        st_shared_v4_u32 as _fp8_lean_st_shared_v4_u32,
    )

    class _Persistent2CtaSm100Fp8Gemm:
        """Persistent 7-warp 1-CTA (128xN) or 2-CTA (256xN) FP8 GEMM with GROUP_M=4 swizzle.

        Warps 0..3: Epilogue (TMEM -> BF16 -> global, independent from SF warp to prevent deadlock).
        Warp 4:     ``tcgen05`` S2T scale copies + ``MmaMXF8F6F4Op`` (``UMMA_K=32``, ``sf_vec=32``).
        Warp 5:     TMA A + TMA B across persistent tiles (single initial PDL wait, final-tile launch).
        Warp 6:     Batched per-``k_pack`` INT32 UE8M0 loads via ``_ld_global_u32`` + ``st.shared.v4.u32``.
        """

        def __init__(
            self,
            tile_n: int = 128,
            tile_k: int = 128,
            ab_stage: int = 6,
            acc_stage: int = 2,
            sf_pipe_stages: int = 2,
            early_pdl_tail: int = 2,
            cluster_m: int = 2,
            epi_tn: int = 0,
            epi_stage: int = 2,
        ):
            assert cluster_m in (1, 2), f"cluster_m must be 1 or 2, got {cluster_m}"
            assert (tile_n % 16 == 0) and 64 <= tile_n <= 256 and tile_k in (128, 256)
            assert acc_stage in (1, 2) and sf_pipe_stages >= 2
            self.use_tma_store = int(epi_tn) > 0
            self.epi_tn = int(epi_tn)
            self.epi_stage = int(epi_stage)
            self.cluster_m = int(cluster_m)
            self.use_2cta_instrs = self.cluster_m == 2
            self.tile_m = 256 if self.use_2cta_instrs else 128
            self.tile_n = tile_n
            self.tile_k = tile_k
            self.mma_tiler = (self.tile_m, self.tile_n, self.tile_k)
            self.cluster_shape_mnk = (self.cluster_m, 1, 1)
            self.cta_tile_shape_mnk = (128, self.tile_n, self.tile_k)
            self.ab_stage = ab_stage
            self.acc_stage = acc_stage
            self.sf_pipe_stages = sf_pipe_stages
            self.k_pack_tiles = 512 // self.tile_k
            self.k_pack_shift = 2 if self.tile_k == 128 else 1
            self.k_pack_mask = self.k_pack_tiles - 1
            self.blocks_per_tile = self.tile_k >> 7
            # sSFA covers 128 rows/CTA (1 atom = 512 B/block); make_smem_layout_sfb rounds tile_n up to 128.
            self.sfa_n_atoms = 1
            self.sfb_n_atoms = (self.tile_n + 127) >> 7
            self.sfa_stage_bytes = self.blocks_per_tile * self.sfa_n_atoms * 512
            self.sfb_stage_bytes = self.blocks_per_tile * self.sfb_n_atoms * 512
            self.sf_smem_stages = self.sf_pipe_stages * self.k_pack_tiles
            self.early_pdl_tail = early_pdl_tail
            self.group_m = 4
            self.sf_vec_size = 32
            self.acc_dtype = cutlass.Float32
            self.sf_dtype = cutlass.Float8E8M0FNU
            self.cta_group = (
                tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE
            )
            self.allocator_warp_id = 0
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.sf_warp_id = 6
            self.threads_per_cta = 7 * 32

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
                cute.make_layout(self.cluster_shape_mnk),
                (self.tiled_mma.thr_id.shape,),
            )
            if const_expr(self.use_tma_store):
                self.epi_tile = (128, self.epi_tn)
                self.epi_smem_layout_staged = sm100_utils.make_smem_layout_epi(
                    self.d_dtype, self.d_layout, self.epi_tile, self.epi_stage
                )
            else:
                self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
                    self.cta_tile_shape_mnk,
                    self.use_2cta_instrs,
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
                self.tiled_mma, self.mma_tiler, self.sf_vec_size, self.sf_smem_stages
            )
            self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
                self.tiled_mma, self.mma_tiler, self.sf_vec_size, self.sf_smem_stages
            )
            sfa_one_cosize = int(
                cute.cosize(cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0)))
            )
            sfb_one_cosize = int(
                cute.cosize(cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0)))
            )
            sfa_all_cosize = int(cute.cosize(self.sfa_smem_layout_staged))
            sfb_all_cosize = int(cute.cosize(self.sfb_smem_layout_staged))
            assert (
                sfa_one_cosize == self.sfa_stage_bytes
                and sfa_all_cosize == self.sfa_stage_bytes * self.sf_smem_stages
            ), (
                f"Persistent {self.cluster_m}-CTA sSFA layout mismatch for {self.mma_tiler}: "
                f"stage={sfa_one_cosize} (expected {self.sfa_stage_bytes}), "
                f"total={sfa_all_cosize} (expected {self.sfa_stage_bytes * self.sf_smem_stages})"
            )
            assert (
                sfb_one_cosize == self.sfb_stage_bytes
                and sfb_all_cosize == self.sfb_stage_bytes * self.sf_smem_stages
            ), (
                f"Persistent {self.cluster_m}-CTA sSFB layout mismatch for {self.mma_tiler}: "
                f"stage={sfb_one_cosize} (expected {self.sfb_stage_bytes}), "
                f"total={sfb_all_cosize} (expected {self.sfb_stage_bytes * self.sf_smem_stages})"
            )
            acc_shape = self.tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = self.tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stage))
            acc_cols = tcgen05.find_tmem_tensor_col_offset(tCtAcc_fake)
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                self.tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0)),
            )
            sfa_cols = tcgen05.find_tmem_tensor_col_offset(
                cute.make_tensor(
                    cute.make_ptr(self.sf_dtype, 0, cute.AddressSpace.tmem), tCtSFA_layout
                )
            )
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                self.tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0)),
            )
            sfb_cols = tcgen05.find_tmem_tensor_col_offset(
                cute.make_tensor(
                    cute.make_ptr(self.sf_dtype, 0, cute.AddressSpace.tmem), tCtSFB_layout
                )
            )
            raw_cols = const_expr(int(acc_cols) + int(sfa_cols) + int(sfb_cols))
            alloc_cols = const_expr(max(32, 1 << (raw_cols - 1).bit_length()))
            assert raw_cols <= 512 and alloc_cols <= 512, (
                f"Persistent {self.cluster_m}-CTA TMEM overflow "
                f"(tile={self.mma_tiler}, acc_stage={self.acc_stage}): "
                f"acc={int(acc_cols)} sfa={int(sfa_cols)} sfb={int(sfb_cols)} "
                f"raw={raw_cols} -> alloc={alloc_cols} > 512"
            )
            self.num_tmem_alloc_cols = alloc_cols
            self.acc_tmem_col_offset = acc_cols
            self.sfa_tmem_col_offset = sfa_cols
            self.tCtSFA_layout = tCtSFA_layout
            self.tCtSFB_layout = tCtSFB_layout

        @cute.jit
        def __call__(self, mX_in, mSx_in, mW_in, mSw_in, mD_in, num_clusters_cap, stream):
            mA = layout_utils.expand(mX_in, 2, 1)
            mB = layout_utils.expand(mW_in, 2, 1)
            mD = layout_utils.expand(mD_in, 2, 1)
            self._setup(mD)

            a_smem_layout = cute.select(self.a_smem_layout_staged, mode=[0, 1, 2])
            b_smem_layout = cute.select(self.b_smem_layout_staged, mode=[0, 1, 2])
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
            if const_expr(self.use_tma_store):
                epi_one = cute.slice_(self.epi_smem_layout_staged, (None, None, 0))
                d_cta_v_layout = cute.composition(
                    cute.make_identity_layout(mD_in.shape), self.epi_tile
                )
                tma_atom_d, tma_tensor_d = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileS2GOp(), mD_in, epi_one, d_cta_v_layout
                )
            atom_thr_size = cute.size(self.tiled_mma.thr_id.shape)
            self.num_tma_load_bytes = (
                cute.size_in_bytes(self.a_dtype, a_smem_layout)
                + cute.size_in_bytes(self.b_dtype, b_smem_layout)
            ) * atom_thr_size

            if const_expr(self.use_tma_store):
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
                    sD: cute.struct.Align[
                        cute.struct.MemRange[
                            self.d_dtype, cute.cosize(self.epi_smem_layout_staged.outer)
                        ],
                        1024,
                    ]
            else:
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

            smem_bytes = SharedStorage.size_in_bytes()
            assert smem_bytes <= 227 * 1024, (
                f"Persistent {self.cluster_m}-CTA SMEM overflow "
                f"(tile={self.mma_tiler}, ab_stage={self.ab_stage}, acc_stage={self.acc_stage}): "
                f"{smem_bytes} > {227 * 1024}"
            )
            self.shared_storage = SharedStorage
            num_m_tiles = cute.ceil_div(cute.size(mX_in, mode=[0]), self.tile_m)
            num_n_tiles = cute.ceil_div(cute.size(mW_in, mode=[0]), self.tile_n)
            total_tiles = num_m_tiles * num_n_tiles
            num_clusters = total_tiles if total_tiles < num_clusters_cap else num_clusters_cap
            sa_stride_k = mSx_in.stride[1]
            sb_stride_k = mSw_in.stride[1]

            launch_kw: dict[str, Any] = {
                "grid": (num_clusters * self.cluster_m, 1, 1),
                "block": (self.threads_per_cta, 1, 1),
                "stream": stream,
                "use_pdl": True,
                "min_blocks_per_mp": 1,
            }
            if const_expr(self.use_2cta_instrs):
                launch_kw["cluster"] = self.cluster_shape_mnk

            if const_expr(self.use_tma_store):
                self.kernel(
                    self.tiled_mma,
                    tma_atom_a,
                    tma_tensor_a,
                    tma_atom_b,
                    tma_tensor_b,
                    mSx_in,
                    sa_stride_k,
                    mSw_in,
                    sb_stride_k,
                    tma_tensor_d,
                    tma_atom_d,
                    self.cluster_layout_vmnk,
                    self.a_smem_layout_staged,
                    self.b_smem_layout_staged,
                    self.sfa_smem_layout_staged,
                    self.sfb_smem_layout_staged,
                    self.tCtSFA_layout,
                    self.tCtSFB_layout,
                    self.epi_smem_layout_staged,
                ).launch(**launch_kw)
            else:
                self.kernel(
                    self.tiled_mma,
                    tma_atom_a,
                    tma_tensor_a,
                    tma_atom_b,
                    tma_tensor_b,
                    mSx_in,
                    sa_stride_k,
                    mSw_in,
                    sb_stride_k,
                    mD,
                    None,
                    self.cluster_layout_vmnk,
                    self.a_smem_layout_staged,
                    self.b_smem_layout_staged,
                    self.sfa_smem_layout_staged,
                    self.sfb_smem_layout_staged,
                    self.tCtSFA_layout,
                    self.tCtSFB_layout,
                    self.epi_tile,
                ).launch(**launch_kw)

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
            tma_atom_d,
            cluster_layout_vmnk,
            a_smem_layout,
            b_smem_layout,
            sfa_smem_layout,
            sfb_smem_layout,
            tCtSFA_layout,
            tCtSFB_layout,
            epi_layout_or_tile,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)
                if const_expr(self.use_tma_store):
                    cpasync.prefetch_descriptor(tma_atom_d)

            bidx, _, _ = cute.arch.block_idx()
            grid_x, _, _ = cute.arch.grid_dim()
            tidx, _, _ = cute.arch.thread_idx()
            if const_expr(self.use_2cta_instrs):
                mma_tile_coord_v = bidx % Int32(2)
                is_leader_cta = mma_tile_coord_v == 0
                cluster_id = Int32(bidx) >> Int32(1)
                num_clusters = Int32(grid_x) >> Int32(1)
            else:
                mma_tile_coord_v = Int32(0)
                is_leader_cta = Boolean(True)
                cluster_id = Int32(bidx)
                num_clusters = Int32(grid_x)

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
                num_stages=self.sf_pipe_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.cluster_m),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
                elect_one_commit=True,
                syncwarp_before_commit=True,
                elect_one_release=False,
                syncwarp_before_release=False,
            )
            acc_pipeline = PipelineUmmaAsync.create(
                num_stages=self.acc_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 4 * self.cluster_m
                ),
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
                elect_one_release=True,
                syncwarp_before_release=False,
            )

            tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=5 * 32)
            tmem_free_barrier = pipeline.NamedBarrier(
                barrier_id=2, num_threads=self.threads_per_cta
            )
            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=tmem_alloc_barrier,
                allocator_warp_id=self.allocator_warp_id,
                is_two_cta=self.use_2cta_instrs,
            )
            cute.arch.mbarrier_init_fence()
            if const_expr(self.use_2cta_instrs):
                pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)
                pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)
            else:
                cute.arch.barrier()
            tmem.allocate(self.num_tmem_alloc_cols)

            sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
            sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
            sSFA = storage.sSFA.get_tensor(sfa_smem_layout)
            sSFB = storage.sSFB.get_tensor(sfb_smem_layout)
            if const_expr(self.use_tma_store):
                sD = storage.sD.get_tensor(
                    epi_layout_or_tile.outer, swizzle=epi_layout_or_tile.inner
                )

            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
            mA_mk = mA_mkl[None, None, 0]
            mB_nk = mB_nkl[None, None, 0]
            mD_mn = mD_mnl if const_expr(self.use_tma_store) else mD_mnl[None, None, 0]
            m_total = cute.size(mA_mk, mode=[0])
            n_total = cute.size(mB_nk, mode=[0])
            len_k = cute.size(mA_mk, mode=[1])
            k_tile_cnt = Int32(cute.ceil_div(len_k, self.tile_k))
            k_pack_cnt = (k_tile_cnt + Int32(self.k_pack_mask)) >> Int32(self.k_pack_shift)
            num_m_tiles = Int32(cute.ceil_div(m_total, self.tile_m))
            num_n_tiles = Int32(cute.ceil_div(n_total, self.tile_n))
            total_tiles = num_m_tiles * num_n_tiles
            group_m_i32 = Int32(self.group_m)
            group_size_m = group_m_i32 * num_n_tiles

            if warp_idx == self.tma_warp_id:
                cute.arch.griddepcontrol_wait()
                ab_prod_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.ab_stage
                )
                pdl_trigger = k_tile_cnt - Int32(self.early_pdl_tail)
                if pdl_trigger < Int32(0):
                    pdl_trigger = Int32(0)
                work_id = cluster_id
                while work_id < total_tiles:
                    group_id = work_id // group_size_m
                    first_m = group_id * group_m_i32
                    rem_m = num_m_tiles - first_m
                    cur_group_m = rem_m if rem_m < group_m_i32 else group_m_i32
                    in_group = work_id - group_id * group_size_m
                    n_tile = in_group // cur_group_m
                    m_tile = first_m + (in_group - n_tile * cur_group_m)
                    is_last_tile = (work_id + num_clusters) >= total_tiles

                    gA_mk = cute.local_tile(
                        mA_mk, cute.select(self.mma_tiler, [0, 2]), (m_tile, None)
                    )
                    gB_nk = cute.local_tile(
                        mB_nk, cute.select(self.mma_tiler, [1, 2]), (n_tile, None)
                    )
                    copy_A = copy_utils.tma_get_block_copy_fn(
                        tma_atom_a,
                        src_tensor=thr_mma.partition_A(gA_mk),
                        dst_tensor=sA,
                        tma_multicast={
                            "cluster_shape": self.cluster_shape_mnk[:2],
                            "multicast_dim": "M",
                        },
                    )
                    copy_B = copy_utils.tma_get_block_copy_fn(
                        tma_atom_b,
                        src_tensor=thr_mma.partition_B(gB_nk),
                        dst_tensor=sB,
                        tma_multicast={
                            "cluster_shape": self.cluster_shape_mnk[:2],
                            "multicast_dim": "N",
                        },
                    )
                    peek_empty = (
                        ab_pipeline.producer_try_acquire(ab_prod_state)
                        if Int32(0) < k_tile_cnt
                        else Boolean(True)
                    )
                    for k_tile in cutlass.range(k_tile_cnt, unroll=1):
                        ab_pipeline.producer_acquire(ab_prod_state, peek_empty)
                        bar_ptr = ab_pipeline.producer_get_barrier(ab_prod_state)
                        stg = ab_prod_state.index
                        copy_A(k_tile, stg, tma_bar_ptr=bar_ptr)
                        copy_B(k_tile, stg, tma_bar_ptr=bar_ptr)
                        ab_pipeline.producer_commit(ab_prod_state)
                        if is_last_tile and k_tile == pdl_trigger:
                            cute.arch.griddepcontrol_launch_dependents()
                        ab_prod_state.advance()
                        peek_empty = (
                            ab_pipeline.producer_try_acquire(ab_prod_state)
                            if (k_tile + Int32(1)) < k_tile_cnt
                            else Boolean(True)
                        )
                    if is_last_tile and k_tile_cnt == Int32(0):
                        cute.arch.griddepcontrol_launch_dependents()
                    work_id = work_id + num_clusters

            if warp_idx == self.sf_warp_id:
                lane = tidx & 31
                m64 = Int64(m_total)
                n64 = Int64(n_total)
                sa_sk64 = Int64(sa_stride_k)
                sb_sk64 = Int64(sb_stride_k)
                sa_base_ptr = mSa_mk.iterator.toint()
                sb_base_ptr = mSb_nk.iterator.toint()
                sSFA_base_u32 = Uint32(storage.sSFA.data_ptr().toint())
                sSFB_base_u32 = Uint32(storage.sSFB.data_ptr().toint())
                lane_sf_off = Uint32(lane << 4)

                cute.arch.griddepcontrol_wait()
                sf_prod_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.sf_pipe_stages
                )
                work_id = cluster_id
                while work_id < total_tiles:
                    group_id = work_id // group_size_m
                    first_m = group_id * group_m_i32
                    rem_m = num_m_tiles - first_m
                    cur_group_m = rem_m if rem_m < group_m_i32 else group_m_i32
                    in_group = work_id - group_id * group_size_m
                    n_tile = in_group // cur_group_m
                    m_tile = first_m + (in_group - n_tile * cur_group_m)

                    b_groups = (self.tile_n + 31) >> 5
                    if const_expr(self.use_2cta_instrs):
                        a_row_base = (
                            (Int64(m_tile) << Int64(8))
                            + (Int64(mma_tile_coord_v) << Int64(7))
                            + Int64(lane)
                        )
                    else:
                        a_row_base = (Int64(m_tile) << Int64(7)) + Int64(lane)
                    b_row_base = Int64(n_tile) * Int64(self.tile_n) + Int64(lane)
                    peek_sf_empty = (
                        sf_pipeline.producer_try_acquire(sf_prod_state)
                        if Int32(0) < k_pack_cnt
                        else Boolean(True)
                    )
                    for kp_i in cutlass.range(k_pack_cnt, unroll=1):
                        kp = Int64(kp_i)
                        a_off = kp * sa_sk64 + a_row_base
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
                        b_off = kp * sb_sk64 + b_row_base
                        sb0 = (
                            Uint32(_ld_global_u32(sb_base_ptr + b_off * Int64(4)))
                            if b_row_base < n64
                            else Uint32(0)
                        )
                        sb1 = (
                            Uint32(_ld_global_u32(sb_base_ptr + (b_off + Int64(32)) * Int64(4)))
                            if (b_row_base + Int64(32)) < n64
                            else Uint32(0)
                        )
                        sb2 = (
                            Uint32(_ld_global_u32(sb_base_ptr + (b_off + Int64(64)) * Int64(4)))
                            if (b_row_base + Int64(64)) < n64
                            else Uint32(0)
                        )
                        sb3 = (
                            Uint32(_ld_global_u32(sb_base_ptr + (b_off + Int64(96)) * Int64(4)))
                            if (b_row_base + Int64(96)) < n64
                            else Uint32(0)
                        )
                        if const_expr(self.sfb_n_atoms == 2):
                            sb4 = (
                                Uint32(
                                    _ld_global_u32(sb_base_ptr + (b_off + Int64(128)) * Int64(4))
                                )
                                if ((128 + lane) < self.tile_n and (b_row_base + Int64(128)) < n64)
                                else Uint32(0)
                            )
                            sb5 = (
                                Uint32(
                                    _ld_global_u32(sb_base_ptr + (b_off + Int64(160)) * Int64(4))
                                )
                                if ((160 + lane) < self.tile_n and (b_row_base + Int64(160)) < n64)
                                else Uint32(0)
                            )
                            sb6 = (
                                Uint32(
                                    _ld_global_u32(sb_base_ptr + (b_off + Int64(192)) * Int64(4))
                                )
                                if ((192 + lane) < self.tile_n and (b_row_base + Int64(192)) < n64)
                                else Uint32(0)
                            )
                            if const_expr(b_groups >= 8):
                                sb7 = (
                                    Uint32(
                                        _ld_global_u32(
                                            sb_base_ptr + (b_off + Int64(224)) * Int64(4)
                                        )
                                    )
                                    if (
                                        (224 + lane) < self.tile_n
                                        and (b_row_base + Int64(224)) < n64
                                    )
                                    else Uint32(0)
                                )

                        sf_pipeline.producer_acquire(sf_prod_state, peek_sf_empty)
                        base_slot = Uint32(sf_prod_state.index) << Int32(self.k_pack_shift)
                        for sub_k in cutlass.range_constexpr(self.k_pack_tiles):
                            if (kp_i << Int32(self.k_pack_shift)) + Int32(sub_k) < k_tile_cnt:
                                slot_idx = base_slot + Uint32(sub_k)
                                sfa_s = (
                                    sSFA_base_u32
                                    + slot_idx * Uint32(self.sfa_stage_bytes)
                                    + lane_sf_off
                                )
                                sfb_s = (
                                    sSFB_base_u32
                                    + slot_idx * Uint32(self.sfb_stage_bytes)
                                    + lane_sf_off
                                )
                                for blk in cutlass.range_constexpr(self.blocks_per_tile):
                                    sh = Uint32((sub_k * self.blocks_per_tile + blk) * 8)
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
                                        ((sb1 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                        ((sb2 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                        ((sb3 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                    )
                                    if const_expr(self.sfb_n_atoms == 2):
                                        # make_smem_layout_sfb order=(2,1): k-chunks inner, N-atoms outer.
                                        off_b1 = Uint32((self.blocks_per_tile + blk) * 512)
                                        _fp8_lean_st_shared_v4_u32(
                                            sfb_s + off_b1,
                                            ((sb4 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                            ((sb5 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                            ((sb6 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                            ((sb7 >> sh) & Uint32(0xFF)) * Uint32(0x01010101)
                                            if const_expr(b_groups >= 8)
                                            else Uint32(0),
                                        )
                        cute.arch.fence_proxy("async.shared", space="cta")
                        sf_pipeline.producer_commit(sf_prod_state)
                        sf_prod_state.advance()
                        peek_sf_empty = (
                            sf_pipeline.producer_try_acquire(sf_prod_state)
                            if (kp_i + Int32(1)) < k_pack_cnt
                            else Boolean(True)
                        )
                    work_id = work_id + num_clusters

            if warp_idx != self.tma_warp_id and warp_idx != self.sf_warp_id:
                tmem.wait_for_alloc()

            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stage))

            if warp_idx == self.mma_warp_id:
                if is_leader_cta:
                    acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                    tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
                    tCtSFA = cute.make_tensor(
                        cute.recast_ptr(
                            acc_tmem_ptr + self.acc_tmem_col_offset, dtype=self.sf_dtype
                        ),
                        tCtSFA_layout,
                    )
                    tCtSFB = cute.make_tensor(
                        cute.recast_ptr(
                            acc_tmem_ptr + self.acc_tmem_col_offset + self.sfa_tmem_col_offset,
                            dtype=self.sf_dtype,
                        ),
                        tCtSFB_layout,
                    )
                    copy_s2t_sfa = copy_utils.s2t_get_copy_fn(sSFA, tCtSFA, self.cta_group)
                    copy_s2t_sfb = copy_utils.s2t_get_copy_fn(sSFB, tCtSFB, self.cta_group)
                    tCrA = tiled_mma.make_fragment_A(sA)
                    tCrB = tiled_mma.make_fragment_B(sB)
                    num_k_blocks = cute.size(tCrA, mode=[2])
                    ab_cons_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.ab_stage
                    )
                    sf_cons_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.sf_pipe_stages
                    )
                    acc_prod_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.acc_stage
                    )
                    work_id = cluster_id
                    while work_id < total_tiles:
                        peek_ab = (
                            ab_pipeline.consumer_try_wait(ab_cons_state)
                            if Int32(0) < k_tile_cnt
                            else Boolean(True)
                        )
                        peek_sf = (
                            sf_pipeline.consumer_try_wait(sf_cons_state)
                            if Int32(0) < k_tile_cnt
                            else Boolean(True)
                        )
                        acc_pipeline.producer_acquire(acc_prod_state)
                        acc = tCtAcc_base[None, None, None, acc_prod_state.index]
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for k_tile in cutlass.range(k_tile_cnt, unroll=1):
                            sub_k = k_tile & Int32(self.k_pack_mask)
                            sf_done = (sub_k == Int32(self.k_pack_mask)) or (
                                (k_tile + Int32(1)) == k_tile_cnt
                            )
                            ab_pipeline.consumer_wait(ab_cons_state, peek_ab)
                            if sub_k == Int32(0):
                                sf_pipeline.consumer_wait(sf_cons_state, peek_sf)
                            stg = ab_cons_state.index
                            sf_stg = (sf_cons_state.index << Int32(self.k_pack_shift)) + sub_k
                            copy_s2t_sfa(sf_stg)
                            copy_s2t_sfb(sf_stg)
                            for k_blk_idx in cutlass.range_constexpr(num_k_blocks):
                                sf_coord = (None, None, k_blk_idx)
                                k_coord = (None, None, k_blk_idx, stg)
                                tiled_mma.set(tcgen05.Field.SFA, tCtSFA[sf_coord].iterator)
                                tiled_mma.set(tcgen05.Field.SFB, tCtSFB[sf_coord].iterator)
                                cute.gemm(tiled_mma, acc, tCrA[k_coord], tCrB[k_coord], acc)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            ab_pipeline.consumer_release(ab_cons_state)
                            ab_cons_state.advance()
                            if sf_done:
                                sf_pipeline.consumer_release(sf_cons_state)
                                sf_cons_state.advance()
                                peek_sf = (
                                    sf_pipeline.consumer_try_wait(sf_cons_state)
                                    if (k_tile + Int32(1)) < k_tile_cnt
                                    else Boolean(True)
                                )
                            peek_ab = (
                                ab_pipeline.consumer_try_wait(ab_cons_state)
                                if (k_tile + Int32(1)) < k_tile_cnt
                                else Boolean(True)
                            )
                        acc_pipeline.producer_commit(acc_prod_state)
                        acc_prod_state.advance()
                        work_id = work_id + num_clusters

            if warp_idx < 4:
                acc_cons_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.acc_stage
                )
                acc_tmem_ptr_epi = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(acc_tmem_ptr_epi, tCtAcc_fake.layout)
                epi_tile_k = (
                    self.epi_tile if const_expr(self.use_tma_store) else epi_layout_or_tile
                )
                copy_atom_t2r = sm100_utils.get_tmem_load_op(
                    self.cta_tile_shape_mnk,
                    self.d_layout,
                    self.d_dtype,
                    self.acc_dtype,
                    epi_tile_k,
                    self.use_2cta_instrs,
                )
                tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile_k)
                tiled_copy_t2r = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
                tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
                cAcc = cute.make_identity_tensor(self.cta_tile_shape_mnk[:2])
                cAcc_epi = cute.flat_divide(cAcc, epi_tile_k)
                tTR_cAcc = thr_copy_t2r.partition_D(cAcc_epi)
                tTR_rAcc = cute.make_rmem_tensor(
                    tTR_cAcc[None, None, None, 0, 0].shape, self.acc_dtype
                )
                tTR_rD = cute.make_rmem_tensor(tTR_rAcc.shape, self.d_dtype)
                if const_expr(self.use_tma_store):
                    copy_atom_r2s = sm100_utils.get_smem_store_op(
                        self.d_layout, self.d_dtype, self.acc_dtype, tiled_copy_t2r
                    )
                    tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
                    thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
                    tRS_sD = thr_copy_r2s.partition_D(sD)
                    tRS_rD = tiled_copy_r2s.retile(tTR_rD)
                    sD_grp = cute.group_modes(sD, 0, 2)
                    epi_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=128)
                    num_epi_n = cute.size(tTR_tAcc, mode=[4])
                    epi_buf = Int32(0)
                    work_id = cluster_id
                    while work_id < total_tiles:
                        group_id = work_id // group_size_m
                        first_m = group_id * group_m_i32
                        rem_m = num_m_tiles - first_m
                        cur_group_m = rem_m if rem_m < group_m_i32 else group_m_i32
                        in_group = work_id - group_id * group_size_m
                        n_tile = in_group // cur_group_m
                        m_tile = first_m + (in_group - n_tile * cur_group_m)
                        cta_m_tile = (
                            (m_tile << Int32(1)) + mma_tile_coord_v
                            if const_expr(self.use_2cta_instrs)
                            else m_tile
                        )
                        acc_pipeline.consumer_wait(acc_cons_state)
                        acc_idx = acc_cons_state.index
                        gD_mn = cute.local_tile(
                            mD_mn, self.cta_tile_shape_mnk[:2], (cta_m_tile, n_tile)
                        )
                        gD_epi = cute.zipped_divide(gD_mn, epi_tile_k)
                        bSG_sD, bSG_gD = cpasync.tma_partition(
                            tma_atom_d, 0, cute.make_layout(1), sD_grp, gD_epi
                        )
                        for epi_n in cutlass.range_constexpr(num_epi_n):
                            cute.copy(
                                tiled_copy_t2r,
                                tTR_tAcc[None, None, None, 0, epi_n, acc_idx],
                                tTR_rAcc,
                            )
                            if const_expr(epi_n == num_epi_n - 1):
                                cute.arch.fence_view_async_tmem_load()
                                acc_pipeline.consumer_release(acc_cons_state)
                            tTR_rD.store(tTR_rAcc.load().to(self.d_dtype))
                            if warp_idx == Int32(0):
                                cute.arch.cp_async_bulk_wait_group(self.epi_stage - 1, read=True)
                            epi_bar.arrive_and_wait()
                            cute.copy(tiled_copy_r2s, tRS_rD, tRS_sD[None, None, None, epi_buf])
                            cute.arch.fence_proxy("async.shared", space="cta")
                            epi_bar.arrive_and_wait()
                            if warp_idx == Int32(0):
                                cute.copy(
                                    tma_atom_d,
                                    bSG_sD[(None, epi_buf)],
                                    bSG_gD[(None, (0, epi_n))],
                                )
                                cute.arch.cp_async_bulk_commit_group()
                            epi_buf = epi_buf + Int32(1)
                            if epi_buf == Int32(self.epi_stage):
                                epi_buf = Int32(0)
                        acc_cons_state.advance()
                        work_id = work_id + num_clusters
                    if warp_idx == Int32(0):
                        cute.arch.cp_async_bulk_wait_group(0)
                else:
                    copy_atom_r2g = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.d_dtype)
                    num_epi_m = cute.size(tTR_tAcc, mode=[3])
                    num_epi_n = cute.size(tTR_tAcc, mode=[4])

                    work_id = cluster_id
                    while work_id < total_tiles:
                        group_id = work_id // group_size_m
                        first_m = group_id * group_m_i32
                        rem_m = num_m_tiles - first_m
                        cur_group_m = rem_m if rem_m < group_m_i32 else group_m_i32
                        in_group = work_id - group_id * group_size_m
                        n_tile = in_group // cur_group_m
                        m_tile = first_m + (in_group - n_tile * cur_group_m)
                        cta_m_tile = (
                            (m_tile << Int32(1)) + mma_tile_coord_v
                            if const_expr(self.use_2cta_instrs)
                            else m_tile
                        )

                        acc_pipeline.consumer_wait(acc_cons_state)
                        acc_idx = acc_cons_state.index
                        gD_mn = cute.local_tile(
                            mD_mn, self.cta_tile_shape_mnk[:2], (cta_m_tile, n_tile)
                        )
                        gD_epi = cute.flat_divide(gD_mn, epi_tile_k)
                        tTR_gD = thr_copy_t2r.partition_D(gD_epi)
                        m_limit = m_total - cta_m_tile * self.cta_tile_shape_mnk[0]
                        n_limit = n_total - n_tile * self.cta_tile_shape_mnk[1]
                        full_tile = (m_limit >= self.cta_tile_shape_mnk[0]) and (
                            n_limit >= self.cta_tile_shape_mnk[1]
                        )
                        for epi_m in cutlass.range_constexpr(num_epi_m):
                            for epi_n in cutlass.range_constexpr(num_epi_n):
                                cute.copy(
                                    tiled_copy_t2r,
                                    tTR_tAcc[None, None, None, epi_m, epi_n, acc_idx],
                                    tTR_rAcc,
                                )
                                if const_expr(epi_m == num_epi_m - 1 and epi_n == num_epi_n - 1):
                                    cute.arch.fence_view_async_tmem_load()
                                    acc_pipeline.consumer_release(acc_cons_state)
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
                        acc_cons_state.advance()
                        work_id = work_id + num_clusters

            tmem.relinquish_alloc_permit()
            tmem_free_barrier.arrive_and_wait()
            if const_expr(self.use_2cta_instrs):
                cute.arch.cluster_arrive_relaxed()
                cute.arch.cluster_wait()
            acc_tmem_ptr_free = tmem.retrieve_ptr(self.acc_dtype)
            tmem.free(acc_tmem_ptr_free)

    return _Persistent2CtaSm100Fp8Gemm


def _get_persistent_2cta_fp8_gemm_class() -> type:
    global _PERSISTENT_2CTA_FP8_GEMM_CLS
    cls = _PERSISTENT_2CTA_FP8_GEMM_CLS
    if cls is None:
        cls = _build_persistent_2cta_sm100_fp8_gemm_class()
        _PERSISTENT_2CTA_FP8_GEMM_CLS = cls
    return cls


def _get_persistent_2cta_fp8_runner(spec_name: str) -> Any:
    """Return AOT-compiled persistent 1-CTA/2-CTA SM100/SM103 FP8 GEMM runner for ``spec_name``."""
    runner = _PERSISTENT_2CTA_FP8_RUNNERS.get(spec_name)
    if runner is not None:
        return runner
    tile_n, tile_k, ab_stage, acc_stage, sf_pipe_stages, cluster_m = _PERSISTENT_2CTA_FP8_SPECS[
        spec_name
    ]
    epi_tn, epi_stage = _PERSISTENT_2CTA_FP8_TMA_EPI.get(spec_name, (0, 2))
    with _CUTE_LOCK:
        runner = _PERSISTENT_2CTA_FP8_RUNNERS.get(spec_name)
        if runner is not None:
            return runner

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            cls = _get_persistent_2cta_fp8_gemm_class()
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
                cls(
                    tile_n=tile_n,
                    tile_k=tile_k,
                    ab_stage=ab_stage,
                    acc_stage=acc_stage,
                    sf_pipe_stages=sf_pipe_stages,
                    cluster_m=cluster_m,
                    epi_tn=epi_tn,
                    epi_stage=epi_stage,
                ),
                mX,
                mSx,
                mW,
                mSw,
                mD,
                cutlass.Int32(152 if cluster_m == 1 else 76),
                stream,
                options="--enable-tvm-ffi",
            )

        common_dir = Path(__file__).resolve().parents[1]
        aot_key = (
            (
                "sm100_fp8_persistent_gemm_v3_tmas",
                spec_name,
                tile_n,
                tile_k,
                ab_stage,
                acc_stage,
                sf_pipe_stages,
                cluster_m,
                epi_tn,
                epi_stage,
            )
            if epi_tn > 0
            else (
                "sm100_fp8_persistent_gemm_v2",
                spec_name,
                tile_n,
                tile_k,
                ab_stage,
                acc_stage,
                sf_pipe_stages,
                cluster_m,
            )
        )
        compiled = load_or_compile_cute_aot(
            key_parts=aot_key,
            source_files=(
                Path(__file__),
                common_dir / "cute_ptx_mem.py",
                common_dir / "cute_ptx_math.py",
            ),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )

        def _run_persistent(
            x_fp8: torch.Tensor,
            x_scale: torch.Tensor,
            w_fp8: torch.Tensor,
            w_scale: torch.Tensor,
            out: torch.Tensor,
            num_clusters_cap: int | None = None,
        ) -> None:
            if x_fp8.shape[0] == 0:
                return
            cap = (
                max(1, _arch_sm_count(x_fp8.device) // cluster_m)
                if num_clusters_cap is None
                else max(1, int(num_clusters_cap))
            )
            compiled(x_fp8, x_scale, w_fp8, w_scale, out, cap)

        _PERSISTENT_2CTA_FP8_RUNNERS[spec_name] = _run_persistent
        return _run_persistent


def _get_lean_fp8_gemm_class() -> type:
    global _LEAN_FP8_GEMM_CLS
    cls = _LEAN_FP8_GEMM_CLS
    if cls is None:
        cls = _build_lean_sm100_fp8_gemm_class()
        _LEAN_FP8_GEMM_CLS = cls
    return cls


def _get_sm100_lean_fp8_gemm_runner(spec_name: str) -> Any:
    """Return AOT-compiled 1-CTA or 2-CTA Lean SM100 FP8 dense GEMM runner for ``spec_name``."""
    runner = _LEAN_FP8_GEMM_RUNNERS.get(spec_name)
    if runner is not None:
        return runner
    if spec_name in _LEAN_FP8_GEMM_SPECS:
        tile_n, tile_k, ab_stage, swap_ab = _LEAN_FP8_GEMM_SPECS[spec_name]
        cluster_m = 1
    else:
        tile_n, tile_k, ab_stage, swap_ab, cluster_m = _LEAN_FP8_2CTA_GEMM_SPECS[spec_name]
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
                cls(
                    tile_n=tile_n,
                    ab_stage=ab_stage,
                    swap_ab=swap_ab,
                    tile_k=tile_k,
                    cluster_m=cluster_m,
                ),
                mX,
                mSx,
                mW,
                mSw,
                mD,
                stream,
                options="--enable-tvm-ffi",
            )

        common_dir = Path(__file__).resolve().parents[1]
        aot_key = (
            ("sm100_fp8_lean_gemm_v3", spec_name, tile_n, tile_k, ab_stage, swap_ab)
            if cluster_m == 1
            else ("sm100_fp8_lean_gemm_v4_2cta", spec_name, tile_n, tile_k, ab_stage, swap_ab, cluster_m)
        )
        runner = load_or_compile_cute_aot(
            key_parts=aot_key,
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


def _use_2cta_lean_fp8(dev: torch.device | None, m: int, n: int, k: int = 256) -> bool:
    if dev is None or not _is_sm103_cached(dev):
        return False
    # Only route the verified SM103 winner (M=256, N=4096, K=2816: 0.964x vs DeepGEMM).
    return m == 256 and n == 4096 and k == 2816


def _lean_fp8_max_m(dev: torch.device, m: int, n: int, k: int = 256) -> int:
    if _use_2cta_lean_fp8(dev, m, n, k):
        return 256
    return 129


def _select_lean_fp8_gemm_spec(
    m: int,
    n: int,
    k: int,
    dev: torch.device | None = None,
) -> str | None:
    if _use_2cta_lean_fp8(dev, m, n, k):
        return "ns_64_c21_k256_s5"
    on_sm103 = dev is not None and _is_sm103_cached(dev)
    if k <= 512 and (k & 255) == 0:
        if m <= 65 and n == 2048:
            return "ns_32_k256_s5" if (on_sm103 and m == 65) else "sw_16_k256_s5"
        return None
    # Verified non-regressing Lean shapes vs DeepGEMM 2.8.1 (avoid 1.09-1.50x underfill/non-persistent tax).
    if not on_sm103:
        if m == 65 and n == 9216 and k == 2048:
            return "ns_64_k256_s4"
        return None
    if m == 65 and n == 2048 and k == 2048:
        return "ns_32_k256_s5"
    if m == 65 and n == 6144 and k == 2048:
        return "ns_64_k256_s4"
    return None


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
    max_m = _lean_fp8_max_m(x_fp8.device, m, n, k)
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
    if spec_name is None:
        fp8_gemm_nt, get_pdl, set_pdl = _get_fp8_deepgemm_ops()
        enable_pdl = (m * n * k_dim) <= _FP8_LINEAR_PDL_MAX_MACS
        _call_fp8_gemm_nt(
            fp8_gemm_nt, get_pdl, set_pdl, x_fp8, x_scale, w_fp8, w_scale, out, enable_pdl
        )
        return
    runner = _LEAN_FP8_GEMM_RUNNERS.get(spec_name)
    if runner is None:
        runner = _get_sm100_lean_fp8_gemm_runner(spec_name)
    runner(x_fp8, x_scale, w_fp8, w_scale, out)


def _select_persistent_fp8_spec(
    m: int,
    n: int,
    k: int,
    dev: torch.device,
) -> str | None:
    """Verified persistent 1-CTA/2-CTA FP8 GEMM selector (TMA_STORE + PDL, 0-ULP vs DeepGEMM)."""
    if (k & 127) != 0 or (n & 63) != 0 or n > _LEAN_FP8_GEMM_MAX_N:
        return None
    # GLM-5.3 TP8 narrow (N=1536, K=6144): TMA_STORE 256x176 beats DeepGEMM (even PDL=True) by 4-8% warm on both GPUs.
    if 2048 <= m <= 4096 and n == 1536 and k == 6144:
        return "p2cta_256x176_k128_s7_e16_es2"
    if _is_sm103_cached(dev) and m == 2048 and n == 2048 and k == 512:
        return "p1cta_128x256_k128_s4"
    return None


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
    p_spec = _select_persistent_fp8_spec(m, n, k, x_fp8.device)
    if (
        p_spec is not None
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
            or (
                m > 0
                and x_fp8.is_contiguous()
                and w_fp8.is_contiguous()
                and out.is_contiguous()
                and w_fp8.dtype is torch.float8_e4m3fn
                and w_scale.dtype is torch.int32
                and out.dtype is torch.bfloat16
                and x_scale.ndim == 2
                and w_scale.ndim == 2
                and x_scale.shape == (m, (k + 511) >> 9)
                and w_scale.shape == (n, (k + 511) >> 9)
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
        )
    ):
        runner = _PERSISTENT_2CTA_FP8_RUNNERS.get(p_spec)
        if runner is None:
            runner = _get_persistent_2cta_fp8_runner(p_spec)
        cluster_m = _PERSISTENT_2CTA_FP8_SPECS[p_spec][5]
        runner(x_fp8, x_scale, w_fp8, w_scale, out, max(1, _arch_sm_count(x_fp8.device) // cluster_m))
        return
    lean_max_m = _lean_fp8_max_m(x_fp8.device, m, n, k)
    if (
        m <= lean_max_m
        and n <= _LEAN_FP8_GEMM_MAX_N
        and _select_lean_fp8_gemm_spec(m, n, k, x_fp8.device) is not None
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
    # Verified on both B200 (seq=147) and GB300 (seq=145): DeepGEMM PDL=True wins E2E/w10/eager up to 64G MACs.
    enable_pdl = (m * n * k) <= _FP8_LINEAR_PDL_MAX_MACS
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
        for spec_name in _LEAN_FP8_2CTA_GEMM_SPECS:
            _get_sm100_lean_fp8_gemm_runner(spec_name)
        bwd_kernels: tuple[str, ...] = ()
        if not forward_only:
            bwd_info = sm100_fp8_backward_cute_prepare(dev)
            bwd_kernels = bwd_info["kernels"]
    return {
        "device": str(dev),
        "small_m_max_m": _SMALL_M_ACT_QUANT_MAX_M,
        "lean_fp8_gemm_specs": tuple(_LEAN_FP8_GEMM_SPECS.keys())
        + tuple(_LEAN_FP8_2CTA_GEMM_SPECS.keys()),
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
