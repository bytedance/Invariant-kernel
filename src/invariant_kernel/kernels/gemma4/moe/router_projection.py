# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared fixed-split router projection for Gemma 4 26B-A4B.

All SM100 execution tiers implement the exact frozen BF16-to-FP32 split-K=6
accumulation and left-to-right reduction DAG of ``LLBf16SplitK`` (0-ULP
bit-identical across every ``M``):
- ``M <= 128``: ``LLBf16SplitK`` clustered warp-MMA kernel.
- Mid-``M`` (``128 < M <= 2368`` on 148-SM B200): swap-AB ``tcgen05`` clustered
  split-K kernels (``cluster=[1, 1, 6|3|2]``, ``grid_n=1``) with zero-bank-conflict
  DSMEM reduction and 128-bit vectorized stores, eliminating the low-occupancy
  ``M=256 -> 257`` cliff while reading ``hidden_states`` exactly once.
- Large-``M`` (``M > 2368``): 1-wave serial split-K ``tcgen05`` kernels with TMA
  epilogue stores.
"""

from functools import cache
from pathlib import Path
from typing import Any

import torch

from ...common.arch import is_sm100, sm_capability, sm_count
from ...common.cute_aot_cache import load_or_compile_cute_aot

GEMMA4_26B_ROUTER_HIDDEN_SIZE = 2816
GEMMA4_26B_ROUTER_NUM_EXPERTS = 128
GEMMA4_26B_ROUTER_SPLIT_K = 6
GEMMA4_26B_ROUTER_NUM_STAGES = 4


def _stream(device: torch.device) -> Any:
    from cuda.bindings.driver import CUstream

    return CUstream(torch.cuda.current_stream(device).cuda_stream)


def _supports_pdl(device: torch.device) -> bool:
    major, _ = sm_capability(device)
    return major >= 9


@cache
def _query_router_wave_limits(device_index: int) -> tuple[int, int, int, int, int, int, int]:
    """Query hardware 1-wave M limits for SM100 router tiers on ``device_index``."""
    import cutlass.utils.hardware_info as hw_info

    device = torch.device("cuda", device_index)
    torch.cuda.set_device(device)
    info = hw_info.HardwareInfo(device_id=device_index)
    max_c6 = max(1, int(info.get_max_active_clusters(6)))
    max_c3 = max(1, int(info.get_max_active_clusters(3)))
    max_c2 = max(1, int(info.get_max_active_clusters(2)))
    sms = sm_count(device)
    return _derive_router_wave_limits(sms=sms, max_c6=max_c6, max_c3=max_c3, max_c2=max_c2)


def _derive_router_wave_limits(
    *,
    sms: int,
    max_c6: int,
    max_c3: int,
    max_c2: int,
) -> tuple[int, int, int, int, int, int, int]:
    """Compute strictly non-decreasing 1-wave M thresholds for all 8 dispatch tiers."""
    m_ll = 128
    m_c6_16 = max(m_ll, max_c6 * 16)
    m_c6_32 = max(m_c6_16, max_c6 * 32)
    m_c3_32 = max(m_c6_32, max_c3 * 32)
    m_c2_32 = max(m_c3_32, max_c2 * 32)
    m_c1_64 = max(m_c2_32, max(1, sms // 2) * 64)
    m_c1_128 = max(m_c1_64, max(1, sms // 2) * 128)
    return (m_ll, m_c6_16, m_c6_32, m_c3_32, m_c2_32, m_c1_64, m_c1_128)


def _get_router_wave_limits(device: torch.device) -> tuple[int, int, int, int, int, int, int]:
    """Return cached hardware wave limits without invoking driver queries during graph capture."""
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    if torch.cuda.is_current_stream_capturing():
        # Avoid cuModuleLoadData inside HardwareInfo if called cold during CUDA Graph capture.
        sms = sm_count(device)
        return _derive_router_wave_limits(
            sms=sms,
            max_c6=max(1, (sms * 11) // 74),
            max_c3=max(1, (sms * 45) // 148),
            max_c2=max(1, sms // 2),
        )
    return _query_router_wave_limits(device_index)


@cache
def _compile_router_projection() -> Any:
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32
    from quack.compile_utils import make_fake_tensor

    from . import router_projection_cute as _cute_mod
    from .router_projection_cute import LLBf16SplitK

    use_pdl = _supports_pdl(torch.device("cuda", torch.cuda.current_device()))

    def _build() -> Any:
        # Keep the vLLM compile contract fully shape-dynamic.  Fixing K/N here is
        # tempting for the target model but would create a different device-program
        # candidate rather than a source-ownership-only extraction.
        m = cute.sym_int()
        k = cute.sym_int()
        n = cute.sym_int()
        hidden_states = make_fake_tensor(BFloat16, (m, k), divisibility=8)
        router_weight = make_fake_tensor(BFloat16, (n, k), divisibility=8)
        output = make_fake_tensor(Float32, (m, n), divisibility=1)
        kernel = LLBf16SplitK(
            tile_n=16,
            tile_k=256,
            num_stages=GEMMA4_26B_ROUTER_NUM_STAGES,
            num_dma_warps=4,
            split_k=GEMMA4_26B_ROUTER_SPLIT_K,
            use_pdl=use_pdl,
        )
        return cute.compile(
            kernel,
            hidden_states,
            router_weight,
            output,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )

    return load_or_compile_cute_aot(
        key_parts=(
            "gemma4_26b_router_llbf16_splitk_env_stream",
            GEMMA4_26B_ROUTER_NUM_STAGES,
            GEMMA4_26B_ROUTER_SPLIT_K,
            use_pdl,
        ),
        source_files=(Path(__file__), Path(_cute_mod.__file__)),
        compile_options="--enable-tvm-ffi",
        cuda_arch="sm_100a",
        enable_tvm_ffi=True,
        build_fn=_build,
    )


def gemma4_26b_a4b_router_projection_status() -> dict[str, str | bool | int | None]:
    """Report whether the exact runtime imports needed by the provider exist."""
    try:
        import cutlass  # noqa: F401
        import cutlass.cute  # noqa: F401
        from cuda.bindings.driver import CUstream  # noqa: F401
        from quack.compile_utils import make_fake_tensor  # noqa: F401
    except Exception as exc:
        return {
            "available": False,
            "split_k": GEMMA4_26B_ROUTER_SPLIT_K,
            "num_stages": GEMMA4_26B_ROUTER_NUM_STAGES,
            "error": str(exc),
        }
    return {
        "available": True,
        "split_k": GEMMA4_26B_ROUTER_SPLIT_K,
        "num_stages": GEMMA4_26B_ROUTER_NUM_STAGES,
        "error": None,
    }


def _validate_router_projection(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
) -> None:
    if hidden_states.ndim != 2 or tuple(hidden_states.shape[1:]) != (
        GEMMA4_26B_ROUTER_HIDDEN_SIZE,
    ):
        raise RuntimeError(
            "Gemma 4 router projection requires input shape [M, 2816], got "
            f"{tuple(hidden_states.shape)}"
        )
    if tuple(router_weight.shape) != (
        GEMMA4_26B_ROUTER_NUM_EXPERTS,
        GEMMA4_26B_ROUTER_HIDDEN_SIZE,
    ):
        raise RuntimeError(
            "Gemma 4 router projection requires weight shape [128, 2816], got "
            f"{tuple(router_weight.shape)}"
        )
    if (
        hidden_states.dtype is not torch.bfloat16
        or router_weight.dtype is not torch.bfloat16
    ):
        raise RuntimeError("Gemma 4 router projection requires BF16 input and weight")
    if not hidden_states.is_cuda:
        raise RuntimeError("Gemma 4 router projection requires CUDA")
    if not is_sm100(hidden_states.device):
        raise RuntimeError("Gemma 4 router projection supports only B200/SM100")
    if hidden_states.device != router_weight.device:
        raise RuntimeError("Gemma 4 router projection tensors must share one device")
    if not hidden_states.is_contiguous() or not router_weight.is_contiguous():
        raise RuntimeError("Gemma 4 router projection requires contiguous tensors")


@cache
def _compile_tcgen05_cluster_splitk(
    tile_m: int,
    num_ab_stages: int,
    cluster_k: int,
) -> Any:
    """Compile swap-AB SM100 tcgen05 clustered split-K=6 router projection kernel."""
    if cluster_k not in (2, 3, 6):
        raise ValueError(f"cluster_k must be in (2, 3, 6), got {cluster_k}")
    if tile_m not in (16, 32):
        raise ValueError(f"tile_m must be in (16, 32), got {tile_m}")

    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils as utils
    import cutlass.utils.blackwell_helpers as sm100_utils
    from cuda.bindings.driver import CUstream
    from cutlass import BFloat16, Float32, Int32, Int64, Uint32, const_expr
    from cutlass.cute.nvgpu import cpasync, tcgen05
    from quack.compile_utils import make_fake_tensor

    from ...common import cute_ptx_mem as _ptx_mem
    from ...common.cute_ptx_mem import (
        ld_shared_v4_f32 as _ld_shared_v4_f32,
        st_global_v4_f32 as _st_global_v4_f32,
    )
    from . import router_projection_cute as _cute_mod
    from .router_projection_cute import set_block_rank, st_shared_remote_f32

    use_pdl = _supports_pdl(torch.device("cuda", torch.cuda.current_device()))

    class _Tcgen05SwapClusterSplitKMatmul:
        """SM100 tcgen05 swap-AB clustered split-K kernel (0-ULP vs LLBf16SplitK).

        Swapping A/B maps N=128 experts onto MMA M (``num_dp=32``, ``Ld32x32b``) and
        ``tile_m`` tokens onto MMA N with ``grid_n=1`` (each activation row is read once).
        ``cluster=[1, 1, cluster_k]`` distributes the 6 logical K-splits across ``cluster_k``
        CTAs; rank 0 folds its leftmost contiguous prefix in registers, non-zero ranks stream
        individual partials into zero-bank-conflict owner SMEM ``(num_slots, tile_m,
        experts_per_owner)``, and owner CTAs reduce strictly left-to-right with 128-bit
        ``ld.shared.v4.f32`` + ``st.global.v4.f32`` using 64-bit row addressing.
        """

        def __init__(self) -> None:
            self.tile_m = tile_m
            self.tile_n = GEMMA4_26B_ROUTER_NUM_EXPERTS
            self.mma_m = GEMMA4_26B_ROUTER_NUM_EXPERTS
            self.mma_n = tile_m
            self.stage_k = 64
            self.num_ab_stages = num_ab_stages
            self.cluster_k = cluster_k
            self.z_per_cta = GEMMA4_26B_ROUTER_SPLIT_K // cluster_k
            self.num_acc_stages = 1 if cluster_k == GEMMA4_26B_ROUTER_SPLIT_K else 2
            self.num_owners = 4 if cluster_k == GEMMA4_26B_ROUTER_SPLIT_K else 2
            self.experts_per_owner = GEMMA4_26B_ROUTER_NUM_EXPERTS // self.num_owners
            self.num_slots = 1 + (cluster_k - 1) * self.z_per_cta
            self.use_pdl = use_pdl
            self.mma_tiler = (self.mma_m, self.mma_n, self.stage_k)
            self.epi_tile = (self.mma_m, self.mma_n)
            self.num_tmem_cols = 4 * self.mma_n * self.num_acc_stages
            self.mma_warp = 4
            self.tma_warp = 5
            self.num_threads = 6 * 32

        @cute.jit
        def __call__(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, stream: CUstream):
            # Swap A/B: MMA A = router_weight [128, K, 1], MMA B = hidden_states [M, K, 1].
            m_a_mkl = cute.make_tensor(mB.iterator, cute.append(mB.layout, cute.make_layout(1)))
            m_b_nkl = cute.make_tensor(mA.iterator, cute.append(mA.layout, cute.make_layout(1)))

            io_dtype = m_a_mkl.element_type
            mma_op = tcgen05.MmaF16BF16Op(
                io_dtype, Float32, (self.mma_m, self.mma_n, 16),
                tcgen05.CtaGroup.ONE, tcgen05.OperandSource.SMEM,
                cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,
            )
            tiled_mma = cute.make_tiled_mma(mma_op)
            cta_layout_vmnk = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,))

            a_smem_layout_staged = sm100_utils.make_smem_layout_a(
                tiled_mma, self.mma_tiler, io_dtype, self.num_ab_stages
            )
            b_smem_layout_staged = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler, io_dtype, self.num_ab_stages
            )

            a_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            b_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
            b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))

            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, m_a_mkl, a_smem_layout, self.mma_tiler, tiled_mma, cta_layout_vmnk.shape
            )
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, m_b_nkl, b_smem_layout, self.mma_tiler, tiled_mma, cta_layout_vmnk.shape
            )

            grid_m = cute.ceil_div(mC.shape[0], self.tile_m)
            self.kernel(
                tiled_mma, tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, mC,
                cta_layout_vmnk, a_smem_layout_staged, b_smem_layout_staged,
            ).launch(
                grid=[grid_m, 1, self.cluster_k],
                block=[self.num_threads, 1, 1],
                cluster=[1, 1, self.cluster_k],
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.kernel
        def kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a: cute.CopyAtom,
            m_a_mkl: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            m_b_nkl: cute.Tensor,
            mC: cute.Tensor,
            cta_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            tidx, _, _ = cute.arch.thread_idx()
            bid_m, _, bid_z = cute.arch.block_idx()
            cta_rank = cute.arch.block_idx_in_cluster()

            if warp_idx == self.tma_warp:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)

            @cute.struct
            class SharedStorage:
                ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stages * 2]
                acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stages * 2]
                tmem_holding_buf: cutlass.Int32

            smem = utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)

            ab_tx_bytes = (
                cute.size_in_bytes(BFloat16, cute.slice_(a_smem_layout_staged, (None, None, None, 0)))
                + cute.size_in_bytes(BFloat16, cute.slice_(b_smem_layout_staged, (None, None, None, 0)))
            )
            ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
                num_stages=self.num_ab_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=ab_tx_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            ).make_participants()
            acc_pipeline = pipeline.PipelineUmmaAsync.create(
                barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
                num_stages=self.num_acc_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
            tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=5 * 32)
            tmem_dealloc_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=4 * 32)
            tmem = utils.TmemAllocator(
                storage.tmem_holding_buf.ptr, barrier_for_retrieve=tmem_alloc_barrier, allocator_warp_id=0
            )

            s_a = smem.allocate_tensor(
                element_type=BFloat16, layout=a_smem_layout_staged.outer,
                byte_alignment=128, swizzle=a_smem_layout_staged.inner,
            )
            s_b = smem.allocate_tensor(
                element_type=BFloat16, layout=b_smem_layout_staged.outer,
                byte_alignment=128, swizzle=b_smem_layout_staged.inner,
            )
            partials_layout = cute.make_layout(
                (self.num_slots, self.tile_m, self.experts_per_owner),
                stride=(self.tile_m * self.experts_per_owner, self.experts_per_owner, 1),
            )
            s_partials = smem.allocate_tensor(
                element_type=Float32, layout=partials_layout, byte_alignment=16
            )

            cute.arch.mbarrier_init_fence()
            cute.arch.cluster_arrive_relaxed()
            cute.arch.sync_threads()

            g_a_mkl = cute.local_tile(m_a_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
            g_b_nkl = cute.local_tile(m_b_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
            k64_count = cute.size(g_a_mkl, mode=[3])
            k256_count = k64_count // 4

            thr_mma = tiled_mma.get_slice(0)
            t_cg_a, t_cg_b = thr_mma.partition_A(g_a_mkl), thr_mma.partition_B(g_b_nkl)
            t_as_a, t_ag_a = cpasync.tma_partition(
                tma_atom_a, 0, cute.make_layout((1,)),
                cute.group_modes(s_a, 0, 3), cute.group_modes(t_cg_a, 0, 3),
            )
            t_bs_b, t_bg_b = cpasync.tma_partition(
                tma_atom_b, 0, cute.make_layout((1,)),
                cute.group_modes(s_b, 0, 3), cute.group_modes(t_cg_b, 0, 3),
            )
            t_cr_a = tiled_mma.make_fragment_A(s_a)
            t_cr_b = tiled_mma.make_fragment_B(s_b)
            acc_shape = tiled_mma.partition_shape_C((self.mma_m, self.mma_n))
            t_ct_acc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 4 * self.num_acc_stages))

            cute.arch.cluster_wait()
            z_base = bid_z * self.z_per_cta

            if warp_idx == self.tma_warp:
                t_ag_a_tile = t_ag_a[(None, 0, None, 0)]
                t_bg_b_tile = t_bg_b[(None, bid_m, None, 0)]
                if const_expr(self.use_pdl):
                    # Wait before loading either operand so dynamically produced weights
                    # (e.g. FSDP2 all-gather or casts) have zero RAW hazard.
                    cute.arch.griddepcontrol_wait()
                for zi in cutlass.range_constexpr(self.z_per_cta):
                    z = z_base + zi
                    for kt in cutlass.range(z, k256_count, GEMMA4_26B_ROUTER_SPLIT_K, unroll=1):
                        for w in cutlass.range_constexpr(4):
                            k64 = kt * 4 + w
                            handle = ab_producer.acquire_and_advance()
                            cute.copy(
                                tma_atom_a, t_ag_a_tile[(None, k64)],
                                t_as_a[(None, handle.index)], tma_bar_ptr=handle.barrier,
                            )
                            cute.copy(
                                tma_atom_b, t_bg_b_tile[(None, k64)],
                                t_bs_b[(None, handle.index)], tma_bar_ptr=handle.barrier,
                            )
                ab_producer.tail()

            if warp_idx == self.mma_warp:
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(Float32)
                t_ct_acc_base = cute.make_tensor(tmem_ptr, t_ct_acc_fake.layout)
                acc_prod_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_acc_stages
                )
                for zi in cutlass.range_constexpr(self.z_per_cta):
                    z = z_base + zi
                    acc_pipeline.producer_acquire(acc_prod_state)
                    acc_stg = acc_prod_state.index
                    num_z = cute.ceil_div(k256_count - z, GEMMA4_26B_ROUTER_SPLIT_K)
                    for it in cutlass.range(num_z, unroll=1):
                        for w in cutlass.range_constexpr(4):
                            handle = ab_consumer.wait_and_advance()
                            for k_block in cutlass.range(cute.size(t_cr_a, mode=[2]), unroll_full=True):
                                t_ct_k = t_ct_acc_base[(None, None, None, acc_stg * 4 + k_block)]
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, not (it == 0 and w == 0))
                                coord = (None, None, k_block, handle.index)
                                cute.gemm(tiled_mma, t_ct_k, t_cr_a[coord], t_cr_b[coord], t_ct_k)
                            handle.release()
                    acc_pipeline.producer_commit(acc_prod_state)
                    acc_prod_state.advance()
                acc_pipeline.producer_tail(acc_prod_state)

            if warp_idx < self.mma_warp:
                tmem.allocate(self.num_tmem_cols)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(Float32)
                t_ct_acc_base = cute.make_tensor(tmem_ptr, t_ct_acc_fake.layout)
                acc_cons_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_stages
                )

                copy_atom_t2r = sm100_utils.get_tmem_load_op(
                    (self.mma_m, self.mma_n), utils.LayoutEnum.ROW_MAJOR, Float32, Float32, self.epi_tile, False
                )
                t_acc_epi = cute.flat_divide(t_ct_acc_base[((None, None), 0, 0, None)], self.epi_tile)
                tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, t_acc_epi[(None, None, 0, 0, 0)])
                thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
                t_tr_t_acc = thr_copy_t2r.partition_S(t_acc_epi)
                t_tr_c = thr_copy_t2r.partition_D(cute.make_identity_tensor((self.mma_m, self.mma_n)))

                sub_shape = thr_copy_t2r.partition_D(t_acc_epi[(None, None, 0, 0, 0)]).shape
                t_tmp0 = cute.make_rmem_tensor(sub_shape, Float32)
                t_tmp1 = cute.make_rmem_tensor(sub_shape, Float32)

                if const_expr(self.num_owners == 4):
                    peer = warp_idx
                else:
                    peer = warp_idx >> 1
                exp_base = peer * self.experts_per_owner

                if const_expr(self.cluster_k == GEMMA4_26B_ROUTER_SPLIT_K):
                    acc_pipeline.consumer_wait(acc_cons_state)
                    cute.copy(tiled_copy_t2r, t_tr_t_acc[(None, None, None, 0, 0, 0)], t_tmp0)
                    cute.copy(tiled_copy_t2r, t_tr_t_acc[(None, None, None, 0, 0, 1)], t_tmp1)
                    for e in cutlass.range_constexpr(cute.size(t_tmp0)):
                        t_tmp0[e] = t_tmp0[e] + t_tmp1[e]
                    cute.copy(tiled_copy_t2r, t_tr_t_acc[(None, None, None, 0, 0, 2)], t_tmp1)
                    for e in cutlass.range_constexpr(cute.size(t_tmp0)):
                        t_tmp0[e] = t_tmp0[e] + t_tmp1[e]
                    cute.copy(tiled_copy_t2r, t_tr_t_acc[(None, None, None, 0, 0, 3)], t_tmp1)
                    for e in cutlass.range_constexpr(cute.size(t_tmp0)):
                        val = t_tmp0[e] + t_tmp1[e]
                        mm_idx, mn_idx = t_tr_c[e]
                        slot_ptr = cute.domain_offset((cta_rank, mn_idx, mm_idx - exp_base), s_partials).iterator
                        st_shared_remote_f32(set_block_rank(slot_ptr, peer), val)
                    with cute.arch.elect_one():
                        acc_pipeline.consumer_release(acc_cons_state)
                else:
                    t_fold = cute.make_rmem_tensor(sub_shape, Float32)
                    for zi in cutlass.range_constexpr(self.z_per_cta):
                        acc_pipeline.consumer_wait(acc_cons_state)
                        acc_stg = acc_cons_state.index
                        cute.copy(tiled_copy_t2r, t_tr_t_acc[(None, None, None, 0, 0, acc_stg * 4 + 0)], t_tmp0)
                        cute.copy(tiled_copy_t2r, t_tr_t_acc[(None, None, None, 0, 0, acc_stg * 4 + 1)], t_tmp1)
                        for e in cutlass.range_constexpr(cute.size(t_tmp0)):
                            t_tmp0[e] = t_tmp0[e] + t_tmp1[e]
                        cute.copy(tiled_copy_t2r, t_tr_t_acc[(None, None, None, 0, 0, acc_stg * 4 + 2)], t_tmp1)
                        for e in cutlass.range_constexpr(cute.size(t_tmp0)):
                            t_tmp0[e] = t_tmp0[e] + t_tmp1[e]
                        cute.copy(tiled_copy_t2r, t_tr_t_acc[(None, None, None, 0, 0, acc_stg * 4 + 3)], t_tmp1)
                        if cta_rank == 0:
                            for e in cutlass.range_constexpr(cute.size(t_tmp0)):
                                pz = t_tmp0[e] + t_tmp1[e]
                                t_fold[e] = pz if zi == 0 else t_fold[e] + pz
                        else:
                            slot_idx = 1 + (cta_rank - 1) * self.z_per_cta + zi
                            for e in cutlass.range_constexpr(cute.size(t_tmp0)):
                                val = t_tmp0[e] + t_tmp1[e]
                                mm_idx, mn_idx = t_tr_c[e]
                                slot_ptr = cute.domain_offset((slot_idx, mn_idx, mm_idx - exp_base), s_partials).iterator
                                st_shared_remote_f32(set_block_rank(slot_ptr, peer), val)
                        with cute.arch.elect_one():
                            acc_pipeline.consumer_release(acc_cons_state)
                        acc_cons_state.advance()

                    if cta_rank == 0:
                        for e in cutlass.range_constexpr(cute.size(t_tmp0)):
                            mm_idx, mn_idx = t_tr_c[e]
                            slot_ptr = cute.domain_offset((0, mn_idx, mm_idx - exp_base), s_partials).iterator
                            st_shared_remote_f32(set_block_rank(slot_ptr, peer), t_fold[e])

                tmem_dealloc_barrier.arrive_and_wait()
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)

            cute.arch.sync_threads()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

            if const_expr(self.use_pdl) and tidx == 0:
                cute.arch.griddepcontrol_launch_dependents()

            if cta_rank < self.num_owners and warp_idx < 4:
                m_limit = Int64(mC.shape[0])
                row_stride_bytes = Int64(mC.shape[1]) * Int64(4)
                base_gmem = Int64(mC.iterator.toint())
                vecs_per_row: cutlass.Constexpr = self.experts_per_owner // 4
                rows_per_step: cutlass.Constexpr = 128 // vecs_per_row
                n_steps: cutlass.Constexpr = self.tile_m // rows_per_step
                exp_vec_idx = tidx % vecs_per_row
                row_in_step = tidx // vecs_per_row
                local_e0 = exp_vec_idx * 4
                g_col0 = cta_rank * self.experts_per_owner + local_e0
                slot_stride_bytes: cutlass.Constexpr = self.tile_m * self.experts_per_owner * 4
                smem_base = Uint32(s_partials.iterator.toint())

                for st in cutlass.range_constexpr(n_steps):
                    tok = st * rows_per_step + row_in_step
                    g_row = Int64(bid_m) * Int64(self.tile_m) + Int64(tok)
                    if g_row < m_limit:
                        row_smem = smem_base + Uint32((tok * self.experts_per_owner + local_e0) * 4)
                        a0, a1, a2, a3 = _ld_shared_v4_f32(row_smem)
                        for sl in cutlass.range_constexpr(1, self.num_slots):
                            b0, b1, b2, b3 = _ld_shared_v4_f32(row_smem + Uint32(sl * slot_stride_bytes))
                            a0 = a0 + b0
                            a1 = a1 + b1
                            a2 = a2 + b2
                            a3 = a3 + b3
                        g_addr = base_gmem + g_row * row_stride_bytes + Int64(g_col0 * 4)
                        _st_global_v4_f32(g_addr, a0, a1, a2, a3)

    def _build_cluster() -> Any:
        m = cute.sym_int()
        k = cute.sym_int()
        n = cute.sym_int()
        hidden_states = make_fake_tensor(BFloat16, (m, k), divisibility=8)
        router_weight = make_fake_tensor(BFloat16, (n, k), divisibility=8)
        output = make_fake_tensor(Float32, (m, n), divisibility=4)
        kernel = _Tcgen05SwapClusterSplitKMatmul()
        return cute.compile(
            kernel,
            hidden_states,
            router_weight,
            output,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )

    return load_or_compile_cute_aot(
        key_parts=(
            "gemma4_26b_router_tcgen05_cluster_splitk_env_stream",
            tile_m,
            num_ab_stages,
            cluster_k,
            use_pdl,
        ),
        source_files=(Path(__file__), Path(_cute_mod.__file__), Path(_ptx_mem.__file__)),
        compile_options="--enable-tvm-ffi",
        cuda_arch="sm_100a",
        enable_tvm_ffi=True,
        build_fn=_build_cluster,
    )


@cache
def _compile_tcgen05_splitk(
    tile_m: int,
    tile_n: int,
    num_ab_stages: int,
    epi_n: int,
    num_acc_stages: int,
) -> Any:
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils as utils
    import cutlass.utils.blackwell_helpers as sm100_utils
    from cuda.bindings.driver import CUstream
    from cutlass import BFloat16, Float32, const_expr
    from cutlass.cute.nvgpu import cpasync, tcgen05
    from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
    from quack.compile_utils import make_fake_tensor

    # 128x128 uses 512 TMEM cols (100% of SM TMEM) + 4-subtile TMA store, where early
    # PDL launch increases TMEM contention; keep PDL on <= 128x64 tiles only.
    use_pdl = _supports_pdl(torch.device("cuda", torch.cuda.current_device())) and (
        tile_m * tile_n < 128 * 128
    )

    class _Tcgen05SplitKMatmul:
        """SM100 tcgen05 fixed split-K=6 kernel preserving LLBf16SplitK bitwise order."""

        def __init__(self) -> None:
            self.tile_m = tile_m
            self.tile_n = tile_n
            self.stage_k = 64
            self.num_ab_stages = num_ab_stages
            self.epi_n = epi_n
            self.num_acc_stages = num_acc_stages
            self.num_out_stages = 1 if epi_n == tile_n else 2
            self.use_pdl = use_pdl
            self.mma_tiler = (tile_m, tile_n, self.stage_k)
            self.epi_tile = (tile_m, epi_n)
            self.num_tmem_cols = 4 * tile_n * num_acc_stages
            self.epi_warps = (0, 1, 2, 3)
            self.mma_warp = 4
            self.tma_warp = 5
            self.num_threads = 6 * 32

        @cute.jit
        def __call__(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, stream: CUstream):
            m_a_mkl = cute.make_tensor(mA.iterator, cute.append(mA.layout, cute.make_layout(1)))
            m_b_nkl = cute.make_tensor(mB.iterator, cute.append(mB.layout, cute.make_layout(1)))
            m_out_mnl = cute.make_tensor(mC.iterator, cute.append(mC.layout, cute.make_layout(1)))

            io_dtype = m_a_mkl.element_type
            mma_op = tcgen05.MmaF16BF16Op(
                io_dtype, Float32, (self.tile_m, self.tile_n, 16),
                tcgen05.CtaGroup.ONE, tcgen05.OperandSource.SMEM,
                cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,
            )
            tiled_mma = cute.make_tiled_mma(mma_op)
            cluster_layout_vmnk = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,))

            a_smem_layout_staged = sm100_utils.make_smem_layout_a(
                tiled_mma, self.mma_tiler, io_dtype, self.num_ab_stages
            )
            b_smem_layout_staged = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler, io_dtype, self.num_ab_stages
            )
            out_smem_layout_staged = sm100_utils.make_smem_layout_epi(
                Float32, utils.LayoutEnum.ROW_MAJOR, self.epi_tile, self.num_out_stages
            )

            a_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            b_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
            b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))
            out_smem_layout = cute.select(out_smem_layout_staged, mode=[0, 1])

            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, m_a_mkl, a_smem_layout, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape
            )
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, m_b_nkl, b_smem_layout, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape
            )
            tma_atom_out, tma_tensor_out = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), m_out_mnl, out_smem_layout, self.epi_tile
            )

            grid_m = cute.ceil_div(mC.shape[0], self.tile_m)
            grid_n = cute.ceil_div(mC.shape[1], self.tile_n)
            self.kernel(
                tiled_mma, tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, tma_atom_out, tma_tensor_out,
                cluster_layout_vmnk, a_smem_layout_staged, b_smem_layout_staged, out_smem_layout_staged,
            ).launch(
                grid=[grid_m, grid_n, 1],
                block=[self.num_threads, 1, 1],
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.kernel
        def kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a: cute.CopyAtom,
            m_a_mkl: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            m_b_nkl: cute.Tensor,
            tma_atom_out: cute.CopyAtom,
            m_out_mnl: cute.Tensor,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            out_smem_layout_staged: cute.ComposedLayout,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            tidx, _, _ = cute.arch.thread_idx()
            bid_m, bid_n, _ = cute.arch.block_idx()

            if warp_idx == self.tma_warp:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)
                cpasync.prefetch_descriptor(tma_atom_out)

            @cute.struct
            class SharedStorage:
                ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stages * 2]
                acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stages * 2]
                tmem_holding_buf: cutlass.Int32

            smem = utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)

            ab_tx_bytes = (
                cute.size_in_bytes(BFloat16, cute.slice_(a_smem_layout_staged, (None, None, None, 0)))
                + cute.size_in_bytes(BFloat16, cute.slice_(b_smem_layout_staged, (None, None, None, 0)))
            )
            ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
                num_stages=self.num_ab_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=ab_tx_bytes,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            ).make_participants()
            acc_pipeline = pipeline.PipelineUmmaAsync.create(
                barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
                num_stages=self.num_acc_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, len(self.epi_warps)),
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=5 * 32)
            tmem_dealloc_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=4 * 32)
            epilogue_barrier = pipeline.NamedBarrier(barrier_id=3, num_threads=4 * 32)
            tmem = utils.TmemAllocator(
                storage.tmem_holding_buf.ptr, barrier_for_retrieve=tmem_alloc_barrier, allocator_warp_id=0
            )
            pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)

            s_a = smem.allocate_tensor(
                element_type=BFloat16, layout=a_smem_layout_staged.outer,
                byte_alignment=128, swizzle=a_smem_layout_staged.inner,
            )
            s_b = smem.allocate_tensor(
                element_type=BFloat16, layout=b_smem_layout_staged.outer,
                byte_alignment=128, swizzle=b_smem_layout_staged.inner,
            )
            s_out = smem.allocate_tensor(
                element_type=Float32, layout=out_smem_layout_staged.outer,
                byte_alignment=128, swizzle=out_smem_layout_staged.inner,
            )

            g_a_mkl = cute.local_tile(m_a_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
            g_b_nkl = cute.local_tile(m_b_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
            g_out_mnl = cute.local_tile(m_out_mnl, (self.tile_m, self.tile_n, 1), (None, None, None))
            k64_count = cute.size(g_a_mkl, mode=[3])
            k256_count = k64_count // 4

            thr_mma = tiled_mma.get_slice(0)
            t_cg_a, t_cg_b = thr_mma.partition_A(g_a_mkl), thr_mma.partition_B(g_b_nkl)
            t_cg_out = thr_mma.partition_C(g_out_mnl)

            t_as_a, t_ag_a = cpasync.tma_partition(
                tma_atom_a, 0, cute.make_layout((1,)),
                cute.group_modes(s_a, 0, 3), cute.group_modes(t_cg_a, 0, 3),
            )
            t_bs_b, t_bg_b = cpasync.tma_partition(
                tma_atom_b, 0, cute.make_layout((1,)),
                cute.group_modes(s_b, 0, 3), cute.group_modes(t_cg_b, 0, 3),
            )

            t_cr_a = tiled_mma.make_fragment_A(s_a)
            t_cr_b = tiled_mma.make_fragment_B(s_b)
            acc_shape = tiled_mma.partition_shape_C((self.tile_m, self.tile_n))
            t_ct_acc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 4 * self.num_acc_stages))
            pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)

            if warp_idx == self.tma_warp:
                cute.arch.setmaxregister_decrease(40)
                t_ag_a_tile, t_bg_b_tile = t_ag_a[(None, bid_m, None, 0)], t_bg_b[(None, bid_n, None, 0)]
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                for z in cutlass.range_constexpr(GEMMA4_26B_ROUTER_SPLIT_K):
                    for kt in cutlass.range(z, k256_count, GEMMA4_26B_ROUTER_SPLIT_K, unroll=1):
                        for w in cutlass.range_constexpr(4):
                            k64 = kt * 4 + w
                            handle = ab_producer.acquire_and_advance()
                            cute.copy(tma_atom_a, t_ag_a_tile[(None, k64)], t_as_a[(None, handle.index)], tma_bar_ptr=handle.barrier)
                            cute.copy(tma_atom_b, t_bg_b_tile[(None, k64)], t_bs_b[(None, handle.index)], tma_bar_ptr=handle.barrier)
                ab_producer.tail()

            if warp_idx == self.mma_warp:
                cute.arch.setmaxregister_decrease(40)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(Float32)
                t_ct_acc_base = cute.make_tensor(tmem_ptr, t_ct_acc_fake.layout)
                acc_prod_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_acc_stages)
                for z in cutlass.range_constexpr(GEMMA4_26B_ROUTER_SPLIT_K):
                    acc_pipeline.producer_acquire(acc_prod_state)
                    acc_stg = acc_prod_state.index
                    num_z = cute.ceil_div(k256_count - z, GEMMA4_26B_ROUTER_SPLIT_K)
                    for it in cutlass.range(num_z, unroll=1):
                        for w in cutlass.range_constexpr(4):
                            handle = ab_consumer.wait_and_advance()
                            for k_block in cutlass.range(cute.size(t_cr_a, mode=[2]), unroll_full=True):
                                t_ct_k = t_ct_acc_base[(None, None, None, acc_stg * 4 + k_block)]
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, not (it == 0 and w == 0))
                                coord = (None, None, k_block, handle.index)
                                cute.gemm(tiled_mma, t_ct_k, t_cr_a[coord], t_cr_b[coord], t_ct_k)
                            handle.release()
                    acc_pipeline.producer_commit(acc_prod_state)
                    acc_prod_state.advance()
                acc_pipeline.producer_tail(acc_prod_state)

            if warp_idx < self.mma_warp:
                cute.arch.setmaxregister_increase(168 if self.tile_m == 64 else 232)
                tmem.allocate(self.num_tmem_cols)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(Float32)
                t_ct_acc_base = cute.make_tensor(tmem_ptr, t_ct_acc_fake.layout)
                acc_cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_acc_stages)

                copy_atom_t2r = sm100_utils.get_tmem_load_op(
                    (self.tile_m, self.tile_n), utils.LayoutEnum.ROW_MAJOR, Float32, Float32, self.epi_tile, False
                )
                t_acc_epi = cute.flat_divide(t_ct_acc_base[((None, None), 0, 0, None)], self.epi_tile)
                tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, t_acc_epi[(None, None, 0, 0, 0)])
                thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
                t_tr_t_acc = thr_copy_t2r.partition_S(t_acc_epi)

                copy_atom_r2s = sm100_utils.get_smem_store_op(
                    utils.LayoutEnum.ROW_MAJOR, Float32, Float32, tiled_copy_t2r
                )
                tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
                thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
                t_rs_s_out = thr_copy_r2s.partition_D(s_out)

                t_cg_out_transformed = utils.gemm.sm100.transform_partitioned_tensor_layout(t_cg_out)
                t_cg_out_epi = cute.flat_divide(t_cg_out_transformed, self.epi_tile)
                b_sg_s_out, b_sg_g_out_part = cpasync.tma_partition(
                    tma_atom_out, 0, cute.make_layout(1),
                    cute.group_modes(s_out, 0, 2), cute.group_modes(t_cg_out_epi, 0, 2),
                )
                b_sg_g_out = cute.group_modes(b_sg_g_out_part[(None, None, None, 0, bid_m, bid_n, 0)], 1, 3)

                out_pipeline = pipeline.PipelineTmaStore.create(
                    num_stages=self.num_out_stages,
                    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
                )

                n_subs: cutlass.Constexpr = self.tile_n // self.epi_n
                sub_shape = thr_copy_t2r.partition_D(t_acc_epi[(None, None, 0, 0, 0)]).shape
                t_acc_full = cute.make_rmem_tensor(cute.append(sub_shape, n_subs), Float32)
                t_tmp0 = cute.make_rmem_tensor(sub_shape, Float32)
                t_tmp1 = cute.make_rmem_tensor(sub_shape, Float32)

                for z in cutlass.range(GEMMA4_26B_ROUTER_SPLIT_K, unroll=1):
                    acc_pipeline.consumer_wait(acc_cons_state)
                    acc_stg = acc_cons_state.index
                    for ns in cutlass.range_constexpr(n_subs):
                        cute.copy(tiled_copy_t2r, t_tr_t_acc[(None, None, None, 0, ns, acc_stg * 4 + 0)], t_tmp0)
                        cute.copy(tiled_copy_t2r, t_tr_t_acc[(None, None, None, 0, ns, acc_stg * 4 + 1)], t_tmp1)
                        for e in cutlass.range(cute.size(t_tmp0), unroll_full=True):
                            t_tmp0[e] = t_tmp0[e] + t_tmp1[e]
                        cute.copy(tiled_copy_t2r, t_tr_t_acc[(None, None, None, 0, ns, acc_stg * 4 + 2)], t_tmp1)
                        for e in cutlass.range(cute.size(t_tmp0), unroll_full=True):
                            t_tmp0[e] = t_tmp0[e] + t_tmp1[e]
                        cute.copy(tiled_copy_t2r, t_tr_t_acc[(None, None, None, 0, ns, acc_stg * 4 + 3)], t_tmp1)
                        t_acc_ns = t_acc_full[(None, None, None, ns)]
                        for e in cutlass.range(cute.size(t_tmp0), unroll_full=True):
                            pz = t_tmp0[e] + t_tmp1[e]
                            t_acc_ns[e] = pz if z == 0 else t_acc_ns[e] + pz
                    with cute.arch.elect_one():
                        acc_pipeline.consumer_release(acc_cons_state)
                    acc_cons_state.advance()

                if const_expr(self.use_pdl) and tidx == 0:
                    cute.arch.griddepcontrol_launch_dependents()

                for ns in cutlass.range_constexpr(n_subs):
                    out_buf = ns % self.num_out_stages
                    if warp_idx == 0:
                        out_pipeline.producer_acquire()
                    epilogue_barrier.arrive_and_wait()
                    t_rs_r_acc = tiled_copy_r2s.retile(t_acc_full[(None, None, None, ns)])
                    cute.copy(tiled_copy_r2s, t_rs_r_acc, t_rs_s_out[(None, None, None, out_buf)])
                    cute.arch.fence_proxy("async.shared", space="cta")
                    epilogue_barrier.arrive_and_wait()
                    if warp_idx == 0:
                        cute.copy(tma_atom_out, b_sg_s_out[(None, out_buf)], b_sg_g_out[(None, ns)])
                        out_pipeline.producer_commit()

                if warp_idx == 0:
                    out_pipeline.producer_tail()
                tmem_dealloc_barrier.arrive_and_wait()
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)

    def _build_tcgen05() -> Any:
        m = cute.sym_int()
        k = cute.sym_int()
        n = cute.sym_int()
        hidden_states = make_fake_tensor(BFloat16, (m, k), divisibility=8)
        router_weight = make_fake_tensor(BFloat16, (n, k), divisibility=8)
        output = make_fake_tensor(Float32, (m, n), divisibility=1)
        kernel = _Tcgen05SplitKMatmul()
        return cute.compile(
            kernel,
            hidden_states,
            router_weight,
            output,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )

    return load_or_compile_cute_aot(
        key_parts=(
            "gemma4_26b_router_tcgen05_splitk_env_stream_pdl",
            tile_m,
            tile_n,
            num_ab_stages,
            epi_n,
            num_acc_stages,
            use_pdl,
        ),
        source_files=(Path(__file__),),
        compile_options="--enable-tvm-ffi",
        cuda_arch="sm_100a",
        enable_tvm_ffi=True,
        build_fn=_build_tcgen05,
    )


def gemma4_26b_a4b_router_projection_forward(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
) -> torch.Tensor:
    """Run the rollout-selected BF16-to-FP32 fixed split-K projection."""
    _validate_router_projection(hidden_states, router_weight)
    m_rows = hidden_states.shape[0]
    output = torch.empty(
        (m_rows, GEMMA4_26B_ROUTER_NUM_EXPERTS),
        dtype=torch.float32,
        device=hidden_states.device,
    )
    if m_rows == 0:
        return output
    torch.cuda.set_device(hidden_states.device)
    m_ll, m_c6_16, m_c6_32, m_c3_32, m_c2_32, m_c1_64, m_c1_128 = _get_router_wave_limits(
        hidden_states.device
    )
    if m_rows <= m_ll:
        compiled = _compile_router_projection()
        compiled(
            hidden_states,
            router_weight,
            output,
            1.0,
        )
    elif m_rows <= m_c6_16:
        # 1 hardware wave of cluster=6, tile_m=16 (up to 22 clusters / 132 CTAs on B200).
        compiled = _compile_tcgen05_cluster_splitk(16, 8, 6)
        compiled(hidden_states, router_weight, output)
    elif m_rows <= m_c6_32:
        # 1 hardware wave of cluster=6, tile_m=32 (up to 22 clusters / 132 CTAs on B200).
        compiled = _compile_tcgen05_cluster_splitk(32, 8, 6)
        compiled(hidden_states, router_weight, output)
    elif m_rows <= m_c3_32:
        # 1 hardware wave of cluster=3, tile_m=32 (up to 45 clusters / 135 CTAs on B200).
        compiled = _compile_tcgen05_cluster_splitk(32, 8, 3)
        compiled(hidden_states, router_weight, output)
    elif m_rows <= m_c2_32:
        # 1 hardware wave of cluster=2, tile_m=32 (up to 74 clusters / 148 CTAs on B200).
        compiled = _compile_tcgen05_cluster_splitk(32, 8, 2)
        compiled(hidden_states, router_weight, output)
    elif m_rows <= m_c1_64:
        # 1 hardware wave of serial split-K tile=(64, 64), grid_n=2 (<= sm_count CTAs).
        compiled = _compile_tcgen05_splitk(64, 64, 8, 64, 2)
        compiled(hidden_states, router_weight, output)
    elif m_rows <= m_c1_128:
        # 1 hardware wave of serial split-K tile=(128, 64), grid_n=2 (<= sm_count CTAs).
        compiled = _compile_tcgen05_splitk(128, 64, 8, 32, 2)
        compiled(hidden_states, router_weight, output)
    else:
        compiled = _compile_tcgen05_splitk(128, 128, 6, 32, 1)
        compiled(hidden_states, router_weight, output)
    return output


__all__ = [
    "GEMMA4_26B_ROUTER_HIDDEN_SIZE",
    "GEMMA4_26B_ROUTER_NUM_EXPERTS",
    "GEMMA4_26B_ROUTER_NUM_STAGES",
    "GEMMA4_26B_ROUTER_SPLIT_K",
    "gemma4_26b_a4b_router_projection_forward",
    "gemma4_26b_a4b_router_projection_status",
]
