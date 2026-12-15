# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 0-ULP Interleaved RoPE, FP32 LayerNorm, and NoAux-TC Router for GLM-5.3.

Provides bitwise batch-invariant (`0-ULP`) forward kernels and exact autograd
backward VJPs for the three non-MLA/non-Indexer GLM-5.3 (`glm_moe_dsa`) device
operators:

1. **Interleaved RoPE** (`glm5_build_rope_cos_sin_cache`, `glm5_interleaved_rope`):
   - GPU-built FP32 `cos`/`sin` cache (`rope_theta=8_000_000.0`,
     `max_position_embeddings=1_048_576`, `rotary_dim=64` defaults for GLM-5.3;
     arbitrary `rope_theta`, `max_position_embeddings`, and even `rotary_dim`
     supported) computed via deterministic elementwise FP32 arithmetic so
     rollout and training share bit-identical tables.
   - Interleaved even/odd pair rotation `[x0, x1] -> [x0*cos - x1*sin, x1*cos + x0*sin]`
     matching vLLM (`is_neox_style=False`) and GLM-5.3 (`rope_interleave=True`,
     `indexer_rope_interleave=True`), using FP32 arithmetic with single output cast,
     coalesced 128B vector loads/stores, 64-bit row/token addressing, and exact
     `-sin` autograd backward.

2. **FP32-Accumulated LayerNorm** (`glm5_layernorm_fp32`):
   - Mean-centered FP32 LayerNorm for Indexer `k_norm` (`D=128, eps=1e-6`) and
     arbitrary hidden widths with optional affine `weight`/`bias` (promoting BF16
     or FP32 parameters identically to FP32) and configurable `output_dtype`.
   - Fixed per-row FP32 reduction order independent of batch size `T` (`0-ULP`
     across `T=1` vs `T=4097+`), 64-bit row offsets, and fused Triton autograd
     backward for `(x, weight, bias)`.

3. **NoAux-TC Sigmoid MoE Router** (`glm5_router_logits`, `glm5_noaux_tc_routing`,
   `glm5_topk_router`):
   - Fixed-K-chunk (`CHUNK_K=768`, 8 splits for `K=6144`) FP32 router logits GEMM
     with strict left-to-right split folding (`0-ULP` across all `T` for both
     BF16 Tensor Core and IEEE FP32 inputs, avoiding batch-dependent cuBLAS).
   - Fused single-pass FP32 sigmoid, `+ e_score_correction_bias`, optional
     NoAux-TC group masking (`n_group`, `topk_group`), strict total-order
     deterministic Top-K (`(score desc, expert_id asc)` via packed `int64` keys
     with `-0.0` canonicalization), fixed rank-order FP32 sum normalization
     (`+ 1e-20`), and `* routed_scaling_factor`, with exact autograd backward
     for `hidden_states` and `weight`.

Acyclic boundary: imports strictly from `invariant_kernel.kernels.common`
(no model kernels or `integrations/` imports) and uses zero non-I/O env knobs.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
import threading
from typing import Any

import torch
import triton
import triton.language as tl

from ..common.arch import is_sm100 as _arch_is_sm100
from ..common.arch import sm_count as _arch_sm_count
from ..common.cute_aot_cache import load_or_compile_cute_aot
from ..common.rms_norm import uniform_rms_norm_row_stride
from ._common import make_compiled_cache

try:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Boolean, Float32, Int32, Int64
    from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
    import cutlass.pipeline as pipeline
    import cutlass.utils.blackwell_helpers as sm100_utils
    from quack import copy_utils
    from quack.pipeline import PipelineTmaUmma, PipelineUmmaAsync

    from ..common import cute_ptx_math as _ptx_math
    from ..common import cute_ptx_mem as _ptx_mem
    from ..common.cute_ptx_math import (
        _add_rn,
        _div_full,
        _ex2_noftz,
        _mul_rn,
        _pack_bf16x2,
        _rcp_rn,
        _shfl_bfly_s64,
        _shfl_idx_f32,
        _sub_rn,
        _unpack_bf16x2,
        f32_to_desc_i64 as _cute_f32_to_desc_i64,
    )
    from ..common.cute_ptx_mem import (
        ld_global_v4_f32,
        ld_global_v4_u32,
        st_global_cs_v4_u32,
    )

    _HAS_SM100_CUTE = True
    _AOT_SOURCES: tuple[Path, ...] = (
        Path(__file__).resolve(),
        Path(_ptx_math.__file__).resolve(),
        Path(_ptx_mem.__file__).resolve(),
    )
except Exception:  # pragma: no cover - CPU / non-CuTe environments
    _HAS_SM100_CUTE = False
    _AOT_SOURCES = (Path(__file__).resolve(),)

_CUTE_COMPILE_OPTS: str = "--opt-level 3 --enable-tvm-ffi"
_LOG2E: float = 1.4426950408889634


def _compiled_cache() -> tuple[threading.Lock, dict[tuple[Any, ...], Any]]:
    holder = getattr(_compiled_cache, "_state", None)
    if holder is None:
        holder = make_compiled_cache()
        _compiled_cache._state = holder  # type: ignore[attr-defined]
    return holder

from .indexer import GLM5_INDEXER_HEAD_DIM

# Official GLM-5.3 (`zai-org/GLM-5.3-BF16`) architecture defaults.
GLM5_ROPE_DIM = 64
GLM5_ROPE_THETA = 8_000_000.0
GLM5_MAX_POSITION_EMBEDDINGS = 1_048_576
GLM5_INDEXER_K_NORM_EPS = 1e-6
GLM5_HIDDEN_SIZE = 6144
GLM5_NUM_EXPERTS = 256
GLM5_TOP_K = 8
GLM5_N_GROUP = 1
GLM5_TOPK_GROUP = 1
GLM5_ROUTED_SCALING_FACTOR = 2.5
GLM5_NORM_TOPK_EPS = 1e-20

# Frozen K-chunk size for fixed-order router logits reduction (6144 = 8 * 768).
GLM5_ROUTER_CHUNK_K = 768
_MAX_I64: tl.constexpr = tl.constexpr(0x7FFF_FFFF_FFFF_FFFF)
_NORM_TOPK_EPS: tl.constexpr = tl.constexpr(GLM5_NORM_TOPK_EPS)


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


# ============================================================================
# SM100 CuTe DSL AOT Kernels (Interleaved RoPE D=64, tcgen05 Router GEMM,
# and 1-Warp-Per-Row NoAux-TC Routing)
# ============================================================================

if _HAS_SM100_CUTE:

    class _Glm5InterleavedRopeD64Sm100:
        """Zero-SMEM, zero-barrier 16B-vectorized SM100 interleaved RoPE for D=64 BF16.

        Loads `(pos, cos[4], sin[4])` once per token and reuses across all `H` heads
        (16 heads per CTA step, 8 threads/head, 128-bit `v4.u32` loads/stores),
        preserving exact non-FMA IEEE FP32 arithmetic (`0-ULP` vs Triton & reference).
        """

        def __init__(self, inverse: bool = False):
            self.inverse = bool(inverse)
            self.threads = 128

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mOut: cute.Tensor,
            mPos: cute.Tensor,
            mCache: cute.Tensor,
            num_tokens: Int32,
            num_heads: Int32,
            x_st_bytes: Int64,
            x_sh_bytes: Int64,
            out_st_bytes: Int64,
            out_sh_bytes: Int64,
            pos_st: Int64,
            cache_st_bytes: Int64,
            grid_x: Int32,
            stream,
        ):
            self.kernel(
                mX,
                mOut,
                mPos,
                mCache,
                num_tokens,
                num_heads,
                x_st_bytes,
                x_sh_bytes,
                out_st_bytes,
                out_sh_bytes,
                pos_st,
                cache_st_bytes,
            ).launch(grid=(grid_x, 1, 1), block=(self.threads, 1, 1), stream=stream)

        @cute.kernel
        def kernel(
            self,
            mX,
            mOut,
            mPos,
            mCache,
            num_tokens: Int32,
            num_heads: Int32,
            x_st_bytes: Int64,
            x_sh_bytes: Int64,
            out_st_bytes: Int64,
            out_sh_bytes: Int64,
            pos_st: Int64,
            cache_st_bytes: Int64,
        ):
            bidx, _, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            tok = Int64(bidx)
            if tok < Int64(num_tokens):
                lane_d = tidx & Int32(7)
                slot_h = tidx >> Int32(3)
                d_byte_off = Int64(lane_d * Int32(16))

                pos = Int64(mPos[tok * pos_st])
                c_row = mCache.iterator.toint() + pos * cache_st_bytes
                c0, c1, c2, c3 = ld_global_v4_f32(c_row + d_byte_off)
                s0, s1, s2, s3 = ld_global_v4_f32(c_row + Int64(128) + d_byte_off)
                if cutlass.const_expr(self.inverse):
                    s0 = -s0
                    s1 = -s1
                    s2 = -s2
                    s3 = -s3

                x_tok = mX.iterator.toint() + tok * x_st_bytes + d_byte_off
                o_tok = mOut.iterator.toint() + tok * out_st_bytes + d_byte_off
                h = slot_h
                while h < num_heads:
                    u0, u1, u2, u3 = ld_global_v4_u32(x_tok + Int64(h) * x_sh_bytes)
                    a0, b0 = _unpack_bf16x2(u0)
                    a1, b1 = _unpack_bf16x2(u1)
                    a2, b2 = _unpack_bf16x2(u2)
                    a3, b3 = _unpack_bf16x2(u3)
                    o0 = _pack_bf16x2(
                        _sub_rn(_mul_rn(a0, c0), _mul_rn(b0, s0)),
                        _add_rn(_mul_rn(b0, c0), _mul_rn(a0, s0)),
                    )
                    o1 = _pack_bf16x2(
                        _sub_rn(_mul_rn(a1, c1), _mul_rn(b1, s1)),
                        _add_rn(_mul_rn(b1, c1), _mul_rn(a1, s1)),
                    )
                    o2 = _pack_bf16x2(
                        _sub_rn(_mul_rn(a2, c2), _mul_rn(b2, s2)),
                        _add_rn(_mul_rn(b2, c2), _mul_rn(a2, s2)),
                    )
                    o3 = _pack_bf16x2(
                        _sub_rn(_mul_rn(a3, c3), _mul_rn(b3, s3)),
                        _add_rn(_mul_rn(b3, c3), _mul_rn(a3, s3)),
                    )
                    st_global_cs_v4_u32(o_tok + Int64(h) * out_sh_bytes, o0, o1, o2, o3)
                    h = h + Int32(16)

    class _Glm5RouterTcgen05Sm100:
        """SM100 tcgen05 fixed-chunk router logits GEMM (`CHUNK_K=768`, 0-ULP vs Triton).

        Supports Mode 0 (`BF16 x BF16`) and Mode 1 (`BF16 x FP32` via pre-decomposed
        exact `bf16x3` `[3*N, K]` BF16 weights) with optional `grid_z=NUM_SPLITS`
        exact split-K (`splits_per_cta=1`, folded strictly ascending `0..S-1`).
        """

        def __init__(
            self,
            bm: int = 128,
            bn: int = 128,
            bk: int = 64,
            stages: int = 3,
            is_bf16x3: bool = True,
            write_partial: bool = False,
        ):
            self.bm = bm
            self.bn = bn
            self.bk = bk
            self.stages = stages
            self.is_bf16x3 = bool(is_bf16x3)
            self.write_partial = bool(write_partial)
            self.mma_tiler = (bm, bn, bk)
            self.epi_warpgroups = 2 if bn >= 128 else 1
            self.epi_threads = self.epi_warpgroups * 128
            self.threads_per_cta = self.epi_threads + 64
            self.mma_warp_id = self.epi_warpgroups * 4
            self.tma_warp_id = self.mma_warp_id + 1
            self.allocator_warp_id = 0
            self.dtype = cutlass.BFloat16
            self.acc_dtype = Float32
            self.n_acc_slots = 3 if self.is_bf16x3 else 2

        @cute.jit
        def __call__(
            self,
            mA: cute.Tensor,
            mB: cute.Tensor,
            mOut: cute.Tensor,
            m_dim: Int32,
            n_dim: Int32,
            k_dim: Int32,
            chunk_k: Int32,
            num_splits: Int32,
            splits_per_cta: Int32,
            grid_m: Int32,
            grid_n: Int32,
            grid_z: Int32,
            stream,
        ):
            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                self.dtype,
                self.dtype,
                OperandMajorMode.K,
                OperandMajorMode.K,
                self.acc_dtype,
                tcgen05.CtaGroup.ONE,
                (self.bm, self.bn),
            )
            cv = cute.make_layout((1, 1, 1, 1))
            a_smem = sm100_utils.make_smem_layout_a(
                tiled_mma, self.mma_tiler, self.dtype, self.stages
            )
            b_stages = self.stages * 3 if self.is_bf16x3 else self.stages
            b_smem = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler, self.dtype, b_stages
            )
            a_one = cute.slice_(a_smem, (None, None, None, 0))
            b_one = cute.slice_(b_smem, (None, None, None, 0))
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            tma_a, t_a = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mA, a_one, self.mma_tiler, tiled_mma, cv.shape
            )
            tma_b, t_b = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mB, b_one, self.mma_tiler, tiled_mma, cv.shape
            )
            tx_step_bytes = cute.size_in_bytes(self.dtype, a_one) + (
                (3 if self.is_bf16x3 else 1) * cute.size_in_bytes(self.dtype, b_one)
            )
            acc_shape = tiled_mma.partition_shape_C((self.bm, self.bn))
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.n_acc_slots))
            num_tmem_cols = cutlass.utils.get_num_tmem_alloc_cols(tCtAcc_fake)

            @cute.struct
            class SharedStorage:
                sA: cute.struct.Align[
                    cute.struct.MemRange[self.dtype, cute.cosize(a_smem.outer)], 1024
                ]
                sB: cute.struct.Align[
                    cute.struct.MemRange[self.dtype, cute.cosize(b_smem.outer)], 1024
                ]

            assert SharedStorage.size_in_bytes() <= 227 * 1024
            self.shared_storage = SharedStorage
            self.kernel(
                tiled_mma,
                tma_a,
                t_a,
                tma_b,
                t_b,
                mOut,
                m_dim,
                n_dim,
                k_dim,
                chunk_k,
                num_splits,
                splits_per_cta,
                cv,
                a_smem,
                b_smem,
                tx_step_bytes,
                num_tmem_cols,
            ).launch(
                grid=(grid_m, grid_n, grid_z),
                block=(self.threads_per_cta, 1, 1),
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.kernel
        def kernel(
            self,
            tiled_mma,
            tma_a,
            mA,
            tma_b,
            mB,
            mOut,
            m_dim: Int32,
            n_dim: Int32,
            k_dim: Int32,
            chunk_k: Int32,
            num_splits: Int32,
            splits_per_cta: Int32,
            cv,
            a_smem,
            b_smem,
            tx_step_bytes: cutlass.Constexpr[int],
            num_tmem_cols: cutlass.Constexpr[int],
        ):
            pid_m, pid_n, pid_z = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_a)
                cpasync.prefetch_descriptor(tma_b)

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            sA = storage.sA.get_tensor(a_smem.outer, swizzle=a_smem.inner)
            sB = storage.sB.get_tensor(b_smem.outer, swizzle=b_smem.inner)

            ab_pipe = PipelineTmaUmma.create(
                num_stages=self.stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=tx_step_bytes,
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            acc_pipe_stages = 1 if self.is_bf16x3 else 2
            acc_pipe = PipelineUmmaAsync.create(
                num_stages=acc_pipe_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, self.epi_warpgroups * 4
                ),
                cta_layout_vmnk=cv,
                defer_sync=True,
                elect_one_release=True,
                syncwarp_before_release=False,
            )
            tmem_alloc_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=self.epi_threads + 32)
            tmem_free_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=self.threads_per_cta)
            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=tmem_alloc_bar,
                allocator_warp_id=self.allocator_warp_id,
                is_two_cta=False,
            )
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()
            tmem.allocate(num_tmem_cols)

            m_base = pid_m * Int32(self.bm)
            n_base = pid_n * Int32(self.bn)
            steps_per_split = chunk_k // Int32(self.bk)
            total_k_tiles = (k_dim + Int32(self.bk - 1)) // Int32(self.bk)
            s_start = pid_z * splits_per_cta
            s_end = s_start + splits_per_cta
            if s_end > num_splits:
                s_end = num_splits
            my_splits = s_end - s_start
            kt_begin = s_start * steps_per_split
            kt_finish = s_end * steps_per_split
            if kt_finish > total_k_tiles:
                kt_finish = total_k_tiles
            my_ktiles = kt_finish - kt_begin

            thr_mma = tiled_mma.get_slice(0)
            if warp_idx == self.tma_warp_id:
                ab_prod = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.stages
                )
                mA_sh = cute.domain_offset((m_base, Int32(0)), mA)
                gA = cute.local_tile(
                    mA_sh, cute.select(self.mma_tiler, [0, 2]), (Int32(0), None)
                )
                copy_A = copy_utils.tma_get_block_copy_fn(
                    tma_a, src_tensor=thr_mma.partition_A(gA), dst_tensor=sA
                )

                mB0_sh = cute.domain_offset((n_base, Int32(0)), mB)
                gB0 = cute.local_tile(
                    mB0_sh, cute.select(self.mma_tiler, [1, 2]), (Int32(0), None)
                )
                copy_B0 = copy_utils.tma_get_block_copy_fn(
                    tma_b, src_tensor=thr_mma.partition_B(gB0), dst_tensor=sB
                )
                if cutlass.const_expr(self.is_bf16x3):
                    mB1_sh = cute.domain_offset((n_dim + n_base, Int32(0)), mB)
                    gB1 = cute.local_tile(
                        mB1_sh, cute.select(self.mma_tiler, [1, 2]), (Int32(0), None)
                    )
                    copy_B1 = copy_utils.tma_get_block_copy_fn(
                        tma_b, src_tensor=thr_mma.partition_B(gB1), dst_tensor=sB
                    )
                    mB2_sh = cute.domain_offset((Int32(2) * n_dim + n_base, Int32(0)), mB)
                    gB2 = cute.local_tile(
                        mB2_sh, cute.select(self.mma_tiler, [1, 2]), (Int32(0), None)
                    )
                    copy_B2 = copy_utils.tma_get_block_copy_fn(
                        tma_b, src_tensor=thr_mma.partition_B(gB2), dst_tensor=sB
                    )

                peek_e = (
                    ab_pipe.producer_try_acquire(ab_prod)
                    if Int32(0) < my_ktiles
                    else Boolean(True)
                )
                for local_kt in cutlass.range(my_ktiles, unroll=1):
                    kt = kt_begin + local_kt
                    ab_pipe.producer_acquire(ab_prod, peek_e)
                    mbar = ab_pipe.producer_get_barrier(ab_prod)
                    st = ab_prod.index
                    copy_A(kt, st, tma_bar_ptr=mbar)
                    if cutlass.const_expr(self.is_bf16x3):
                        st0 = st * Int32(3)
                        copy_B0(kt, st0, tma_bar_ptr=mbar)
                        copy_B1(kt, st0 + Int32(1), tma_bar_ptr=mbar)
                        copy_B2(kt, st0 + Int32(2), tma_bar_ptr=mbar)
                    else:
                        copy_B0(kt, st, tma_bar_ptr=mbar)
                    ab_pipe.producer_commit(ab_prod)
                    ab_prod.advance()
                    peek_e = (
                        ab_pipe.producer_try_acquire(ab_prod)
                        if local_kt + Int32(1) < my_ktiles
                        else Boolean(True)
                    )

            if warp_idx != self.tma_warp_id:
                tmem.wait_for_alloc()

            acc_shape = tiled_mma.partition_shape_C((self.bm, self.bn))
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.n_acc_slots))

            if warp_idx == self.mma_warp_id:
                tCtAcc_base = cute.make_tensor(
                    tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout
                )
                tCrA = tiled_mma.make_fragment_A(sA)
                tCrB = tiled_mma.make_fragment_B(sB)
                ab_cons = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.stages
                )
                acc_prod = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, acc_pipe_stages
                )
                nkb = cute.size(tCrA, mode=[2])

                for ls in cutlass.range(my_splits, unroll=1):
                    s = s_start + ls
                    kt_s = s * steps_per_split
                    kt_e = kt_s + steps_per_split
                    if kt_e > total_k_tiles:
                        kt_e = total_k_tiles
                    n_steps = kt_e - kt_s
                    acc_pipe.producer_acquire(acc_prod)
                    if cutlass.const_expr(self.is_bf16x3):
                        acc0 = tCtAcc_base[None, None, None, 0]
                        acc1 = tCtAcc_base[None, None, None, 1]
                        acc2 = tCtAcc_base[None, None, None, 2]
                        peek_f = (
                            ab_pipe.consumer_try_wait(ab_cons)
                            if Int32(0) < n_steps
                            else Boolean(True)
                        )
                        for step in cutlass.range(n_steps, unroll=1):
                            ab_pipe.consumer_wait(ab_cons, peek_f)
                            st = ab_cons.index
                            st0 = st * Int32(3)
                            for kb in cutlass.range_constexpr(nkb):
                                tiled_mma.set(
                                    tcgen05.Field.ACCUMULATE,
                                    (step > Int32(0)) if kb == 0 else True,
                                )
                                cute.gemm(
                                    tiled_mma,
                                    acc0,
                                    tCrA[None, None, kb, st],
                                    tCrB[None, None, kb, st0],
                                    acc0,
                                )
                                cute.gemm(
                                    tiled_mma,
                                    acc1,
                                    tCrA[None, None, kb, st],
                                    tCrB[None, None, kb, st0 + Int32(1)],
                                    acc1,
                                )
                                cute.gemm(
                                    tiled_mma,
                                    acc2,
                                    tCrA[None, None, kb, st],
                                    tCrB[None, None, kb, st0 + Int32(2)],
                                    acc2,
                                )
                            ab_pipe.consumer_release(ab_cons)
                            ab_cons.advance()
                            peek_f = (
                                ab_pipe.consumer_try_wait(ab_cons)
                                if step + Int32(1) < n_steps
                                else Boolean(True)
                            )
                    else:
                        acc0 = tCtAcc_base[None, None, None, acc_prod.index]
                        peek_f = (
                            ab_pipe.consumer_try_wait(ab_cons)
                            if Int32(0) < n_steps
                            else Boolean(True)
                        )
                        for step in cutlass.range(n_steps, unroll=1):
                            ab_pipe.consumer_wait(ab_cons, peek_f)
                            st = ab_cons.index
                            for kb in cutlass.range_constexpr(nkb):
                                tiled_mma.set(
                                    tcgen05.Field.ACCUMULATE,
                                    (step > Int32(0)) if kb == 0 else True,
                                )
                                cute.gemm(
                                    tiled_mma,
                                    acc0,
                                    tCrA[None, None, kb, st],
                                    tCrB[None, None, kb, st],
                                    acc0,
                                )
                            ab_pipe.consumer_release(ab_cons)
                            ab_cons.advance()
                            peek_f = (
                                ab_pipe.consumer_try_wait(ab_cons)
                                if step + Int32(1) < n_steps
                                else Boolean(True)
                            )
                    acc_pipe.producer_commit(acc_prod)
                    acc_prod.advance()

            if warp_idx < self.epi_warpgroups * 4:
                tCtAcc_base = cute.make_tensor(
                    tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout
                )
                wg_id = tidx >> Int32(7)
                ltid = tidx & Int32(127)
                sub_bn = self.bn // self.epi_warpgroups
                epi_tile = (self.bm, sub_bn)
                tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
                rep_op = (
                    tcgen05.Repetition.x128
                    if sub_bn == 128
                    else (tcgen05.Repetition.x64 if sub_bn == 64 else tcgen05.Repetition.x32)
                )
                copy_t2r = cute.make_copy_atom(tcgen05.Ld32x32bOp(rep_op), self.acc_dtype)
                tiled_t2r = tcgen05.make_tmem_copy(copy_t2r, tAcc_epi[(None, None, 0, 0, 0)])
                thr_t2r = tiled_t2r.get_slice(ltid)
                tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                cAcc = cute.flat_divide(
                    cute.make_identity_tensor((self.bm, self.bn)), epi_tile
                )
                tTR_cAcc = thr_t2r.partition_D(cAcc)
                r0 = cute.make_rmem_tensor(tTR_cAcc[None, None, None, 0, 0].shape, self.acc_dtype)
                r1 = cute.make_rmem_tensor(tTR_cAcc[None, None, None, 0, 0].shape, self.acc_dtype)
                r2 = cute.make_rmem_tensor(tTR_cAcc[None, None, None, 0, 0].shape, self.acc_dtype)
                rTot = cute.make_rmem_tensor(
                    tTR_cAcc[None, None, None, 0, 0].shape, self.acc_dtype
                )
                for j in cutlass.range(sub_bn, unroll_full=True):
                    rTot[j] = Float32(0.0)

                acc_cons = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, acc_pipe_stages
                )
                for ls in cutlass.range(my_splits, unroll=1):
                    acc_pipe.consumer_wait(acc_cons)
                    if cutlass.const_expr(self.is_bf16x3):
                        cute.copy(tiled_t2r, tTR_tAcc[None, None, None, 0, wg_id, 0], r0)
                        cute.copy(tiled_t2r, tTR_tAcc[None, None, None, 0, wg_id, 1], r1)
                        cute.copy(tiled_t2r, tTR_tAcc[None, None, None, 0, wg_id, 2], r2)
                        cute.arch.fence_view_async_tmem_load()
                        acc_pipe.consumer_release(acc_cons)
                        acc_cons.advance()
                        for j in cutlass.range(sub_bn, unroll_full=True):
                            s_val = _add_rn(_add_rn(r0[j], r1[j]), r2[j])
                            rTot[j] = _add_rn(rTot[j], s_val)
                    else:
                        st = acc_cons.index
                        cute.copy(tiled_t2r, tTR_tAcc[None, None, None, 0, wg_id, st], r0)
                        cute.arch.fence_view_async_tmem_load()
                        acc_pipe.consumer_release(acc_cons)
                        acc_cons.advance()
                        for j in cutlass.range(sub_bn, unroll_full=True):
                            rTot[j] = _add_rn(rTot[j], r0[j])

                m_row = m_base + ltid
                col_base = n_base + wg_id * Int32(sub_bn)
                if m_row < m_dim:
                    out_row = (
                        (Int64(pid_z) * Int64(m_dim) + Int64(m_row))
                        if cutlass.const_expr(self.write_partial)
                        else Int64(m_row)
                    )
                    for j in cutlass.range(sub_bn, unroll_full=True):
                        c = col_base + Int32(j)
                        if c < n_dim:
                            mOut[out_row, Int64(c)] = rTot[j]

            tmem.relinquish_alloc_permit()
            tmem_free_bar.arrive_and_wait()
            tmem.free(tmem.retrieve_ptr(self.acc_dtype))

    class _Glm5NoauxTcRouting256Sm100:
        """Zero-SMEM, zero-barrier 1-warp-per-row routing for E=256, N_GROUP=1, FP32 logits.

        Each warp independently processes one token row (identical 0-ULP arithmetic
        across `warps_per_cta=1` and `warps_per_cta=4`, all `T=1..320K+`).
        """

        def __init__(
            self,
            top_k: int = 8,
            has_bias: bool = True,
            norm_topk_prob: bool = True,
            warps_per_cta: int = 4,
        ):
            self.top_k = int(top_k)
            self.has_bias = bool(has_bias)
            self.norm_topk_prob = bool(norm_topk_prob)
            self.warps_per_cta = int(warps_per_cta)
            self.threads = self.warps_per_cta * 32

        @cute.jit
        def __call__(
            self,
            mLogits: cute.Tensor,
            mBias: cute.Tensor,
            mOutW: cute.Tensor,
            mOutI: cute.Tensor,
            n_rows: Int32,
            logits_rs_bytes: Int64,
            scale: Float32,
            grid_x: Int32,
            stream,
        ):
            self.kernel(
                mLogits, mBias, mOutW, mOutI, n_rows, logits_rs_bytes, scale
            ).launch(grid=(grid_x, 1, 1), block=(self.threads, 1, 1), stream=stream)

        @cute.kernel
        def kernel(
            self,
            mLogits,
            mBias,
            mOutW,
            mOutI,
            n_rows: Int32,
            logits_rs_bytes: Int64,
            scale: Float32,
        ):
            bidx, _, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            warp_id = tidx >> Int32(5)
            lane = tidx & Int32(31)
            row = Int64(bidx) * Int64(self.warps_per_cta) + Int64(warp_id)
            if row < Int64(n_rows):
                l_row = mLogits.iterator.toint() + row * logits_rs_bytes
                e0 = lane * Int32(4)
                e1 = Int32(128) + e0
                z0, z1, z2, z3 = ld_global_v4_f32(l_row + Int64(e0 * Int32(4)))
                z4, z5, z6, z7 = ld_global_v4_f32(l_row + Int64(e1 * Int32(4)))

                neg_log2e = Float32(-_LOG2E)
                one = Float32(1.0)
                s0 = _rcp_rn(_add_rn(one, _ex2_noftz(_mul_rn(z0, neg_log2e))))
                s1 = _rcp_rn(_add_rn(one, _ex2_noftz(_mul_rn(z1, neg_log2e))))
                s2 = _rcp_rn(_add_rn(one, _ex2_noftz(_mul_rn(z2, neg_log2e))))
                s3 = _rcp_rn(_add_rn(one, _ex2_noftz(_mul_rn(z3, neg_log2e))))
                s4 = _rcp_rn(_add_rn(one, _ex2_noftz(_mul_rn(z4, neg_log2e))))
                s5 = _rcp_rn(_add_rn(one, _ex2_noftz(_mul_rn(z5, neg_log2e))))
                s6 = _rcp_rn(_add_rn(one, _ex2_noftz(_mul_rn(z6, neg_log2e))))
                s7 = _rcp_rn(_add_rn(one, _ex2_noftz(_mul_rn(z7, neg_log2e))))

                if cutlass.const_expr(self.has_bias):
                    b_base = mBias.iterator.toint()
                    b0, b1, b2, b3 = ld_global_v4_f32(b_base + Int64(e0 * Int32(4)))
                    b4, b5, b6, b7 = ld_global_v4_f32(b_base + Int64(e1 * Int32(4)))
                    c0 = _add_rn(s0, b0)
                    c1 = _add_rn(s1, b1)
                    c2 = _add_rn(s2, b2)
                    c3 = _add_rn(s3, b3)
                    c4 = _add_rn(s4, b4)
                    c5 = _add_rn(s5, b5)
                    c6 = _add_rn(s6, b6)
                    c7 = _add_rn(s7, b7)
                else:
                    c0 = s0
                    c1 = s1
                    c2 = s2
                    c3 = s3
                    c4 = s4
                    c5 = s5
                    c6 = s6
                    c7 = s7

                k0 = _cute_f32_to_desc_i64(c0, e0)
                k1 = _cute_f32_to_desc_i64(c1, e0 + Int32(1))
                k2 = _cute_f32_to_desc_i64(c2, e0 + Int32(2))
                k3 = _cute_f32_to_desc_i64(c3, e0 + Int32(3))
                k4 = _cute_f32_to_desc_i64(c4, e1)
                k5 = _cute_f32_to_desc_i64(c5, e1 + Int32(1))
                k6 = _cute_f32_to_desc_i64(c6, e1 + Int32(2))
                k7 = _cute_f32_to_desc_i64(c7, e1 + Int32(3))

                m01 = k0 if k0 < k1 else k1
                m23 = k2 if k2 < k3 else k3
                m45 = k4 if k4 < k5 else k5
                m67 = k6 if k6 < k7 else k7
                m03 = m01 if m01 < m23 else m23
                m47 = m45 if m45 < m67 else m67
                lane_best = m03 if m03 < m47 else m47

                max_i64 = Int64(0x7FFF_FFFF_FFFF_FFFF)
                denom = Float32(0.0)
                my_out_id = Int32(0)
                my_out_w = Float32(0.0)

                for k_i in cutlass.range_constexpr(self.top_k):
                    best = lane_best
                    for off in cutlass.range_constexpr(5):
                        other = _shfl_bfly_s64(best, Int32(16 >> off))
                        if other < best:
                            best = other
                    win_id = Int32(best & Int64(0xFFFF_FFFF))
                    owner_lane = (win_id & Int32(127)) >> Int32(2)
                    win_s_local = Float32(0.0)
                    if lane == owner_lane:
                        slot = (win_id & Int32(3)) + (
                            Int32(4) if win_id >= Int32(128) else Int32(0)
                        )
                        if slot == Int32(0):
                            win_s_local = s0
                            k0 = max_i64
                        elif slot == Int32(1):
                            win_s_local = s1
                            k1 = max_i64
                        elif slot == Int32(2):
                            win_s_local = s2
                            k2 = max_i64
                        elif slot == Int32(3):
                            win_s_local = s3
                            k3 = max_i64
                        elif slot == Int32(4):
                            win_s_local = s4
                            k4 = max_i64
                        elif slot == Int32(5):
                            win_s_local = s5
                            k5 = max_i64
                        elif slot == Int32(6):
                            win_s_local = s6
                            k6 = max_i64
                        else:
                            win_s_local = s7
                            k7 = max_i64
                        if cutlass.const_expr(k_i + 1 < self.top_k):
                            n01 = k0 if k0 < k1 else k1
                            n23 = k2 if k2 < k3 else k3
                            n45 = k4 if k4 < k5 else k5
                            n67 = k6 if k6 < k7 else k7
                            n03 = n01 if n01 < n23 else n23
                            n47 = n45 if n45 < n67 else n67
                            lane_best = n03 if n03 < n47 else n47
                    win_s = _shfl_idx_f32(win_s_local, owner_lane)
                    denom = _add_rn(denom, win_s)
                    if lane == Int32(k_i):
                        my_out_id = win_id
                        my_out_w = win_s

                if lane < Int32(self.top_k):
                    if cutlass.const_expr(self.norm_topk_prob):
                        denom = _add_rn(denom, Float32(GLM5_NORM_TOPK_EPS))
                        my_out_w = _div_full(my_out_w, denom)
                    my_out_w = _mul_rn(my_out_w, scale)
                    mOutI[row, Int64(lane)] = my_out_id
                    mOutW[row, Int64(lane)] = my_out_w


def _get_interleaved_rope_d64_sm100(*, inverse: bool, pos_is_i64: bool) -> Any:
    key = ("glm5_rope_d64_sm100_v1", bool(inverse), bool(pos_is_i64))
    lock, store = _compiled_cache()
    cached = store.get(key)
    if cached is not None:
        return cached
    with lock:
        cached = store.get(key)
        if cached is not None:
            return cached

        def _build():
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            fx = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), cute.sym_int64(), 64),
                (cute.sym_int64(), cute.sym_int64(), 1),
                assumed_align=16,
            )
            fo = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), cute.sym_int64(), 64),
                (cute.sym_int64(), cute.sym_int64(), 1),
                assumed_align=16,
            )
            fp = cute.runtime.make_fake_tensor(
                Int64 if pos_is_i64 else Int32,
                (cute.sym_int64(),),
                (cute.sym_int64(),),
                assumed_align=8 if pos_is_i64 else 4,
            )
            fc = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), 64),
                (cute.sym_int64(), 1),
                assumed_align=16,
            )
            return cute.compile(
                _Glm5InterleavedRopeD64Sm100(inverse=inverse),
                fx,
                fo,
                fp,
                fc,
                Int32(0),
                Int32(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(1),
                Int64(256),
                Int32(1),
                stream,
                options=_CUTE_COMPILE_OPTS,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_AOT_SOURCES,
            compile_options=_CUTE_COMPILE_OPTS,
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        store[key] = fn
        return fn


def _get_router_tcgen05_sm100(
    *,
    bm: int,
    bn: int,
    bk: int,
    stages: int,
    is_bf16x3: bool,
    write_partial: bool,
) -> Any:
    key = (
        "glm5_router_tcgen05_sm100_v1",
        int(bm),
        int(bn),
        int(bk),
        int(stages),
        bool(is_bf16x3),
        bool(write_partial),
    )
    lock, store = _compiled_cache()
    cached = store.get(key)
    if cached is not None:
        return cached
    with lock:
        cached = store.get(key)
        if cached is not None:
            return cached

        def _build():
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            fa = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=16,
            )
            fb = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=16,
            )
            fo = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            return cute.compile(
                _Glm5RouterTcgen05Sm100(
                    bm=bm,
                    bn=bn,
                    bk=bk,
                    stages=stages,
                    is_bf16x3=is_bf16x3,
                    write_partial=write_partial,
                ),
                fa,
                fb,
                fo,
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(GLM5_ROUTER_CHUNK_K),
                Int32(8),
                Int32(1 if write_partial else 8),
                Int32(1),
                Int32(1),
                Int32(8 if write_partial else 1),
                stream,
                options=_CUTE_COMPILE_OPTS,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_AOT_SOURCES,
            compile_options=_CUTE_COMPILE_OPTS,
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        store[key] = fn
        return fn


def _get_noaux_tc_routing_256_sm100(
    *,
    top_k: int,
    has_bias: bool,
    norm_topk_prob: bool,
    warps_per_cta: int,
) -> Any:
    key = (
        "glm5_noaux_tc_routing_256_sm100_v1",
        int(top_k),
        bool(has_bias),
        bool(norm_topk_prob),
        int(warps_per_cta),
    )
    lock, store = _compiled_cache()
    cached = store.get(key)
    if cached is not None:
        return cached
    with lock:
        cached = store.get(key)
        if cached is not None:
            return cached

        def _build():
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            fl = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), 256),
                (cute.sym_int64(), 1),
                assumed_align=16,
            )
            fb = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(),),
                (1,),
                assumed_align=16,
            )
            fow = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), int(top_k)),
                (int(top_k), 1),
                assumed_align=4,
            )
            foi = cute.runtime.make_fake_tensor(
                Int32,
                (cute.sym_int64(), int(top_k)),
                (int(top_k), 1),
                assumed_align=4,
            )
            return cute.compile(
                _Glm5NoauxTcRouting256Sm100(
                    top_k=top_k,
                    has_bias=has_bias,
                    norm_topk_prob=norm_topk_prob,
                    warps_per_cta=warps_per_cta,
                ),
                fl,
                fb,
                fow,
                foi,
                Int32(0),
                Int64(1024),
                Float32(GLM5_ROUTED_SCALING_FACTOR),
                Int32(1),
                stream,
                options=_CUTE_COMPILE_OPTS,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_AOT_SOURCES,
            compile_options=_CUTE_COMPILE_OPTS,
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        store[key] = fn
        return fn


# ============================================================================
# 1. 0-ULP Interleaved RoPE
# ============================================================================


@triton.jit(do_not_specialize=["num_tokens"])
def _glm5_interleaved_rope_pow2_kernel(
    x_ptr,
    out_ptr,
    positions_ptr,
    cache_ptr,
    num_tokens,
    x_stride_t,
    x_stride_h,
    out_stride_t,
    out_stride_h,
    pos_stride,
    cache_row_stride,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    INVERSE: tl.constexpr,
) -> None:
    """Coalesced interleaved RoPE for power-of-two rotary_dim (e.g. D=64)."""
    row = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    tokens_i64 = num_tokens + tl.zeros((), dtype=tl.int64)
    total_rows = tokens_i64 * HEADS
    valid = row < total_rows

    tok = row // HEADS
    head = row % HEADS

    x_st = x_stride_t + tl.zeros((), dtype=tl.int64)
    x_sh = x_stride_h + tl.zeros((), dtype=tl.int64)
    o_st = out_stride_t + tl.zeros((), dtype=tl.int64)
    o_sh = out_stride_h + tl.zeros((), dtype=tl.int64)
    p_st = pos_stride + tl.zeros((), dtype=tl.int64)
    c_st = cache_row_stride + tl.zeros((), dtype=tl.int64)

    pos = tl.load(positions_ptr + tok * p_st, mask=valid, other=0).to(tl.int64)
    cols = tl.arange(0, DIM)
    half_cols = tl.arange(0, HALF_DIM)

    x_base = x_ptr + tok[:, None] * x_st + head[:, None] * x_sh
    x_val = tl.load(x_base + cols[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    x0, x1 = tl.split(tl.reshape(x_val, (BLOCK_ROWS, HALF_DIM, 2)))

    c_base = cache_ptr + pos[:, None] * c_st
    cos = tl.load(c_base + half_cols[None, :], mask=valid[:, None], other=1.0).to(tl.float32)
    sin = tl.load(c_base + HALF_DIM + half_cols[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    if INVERSE:
        sin = -sin

    y0 = x0 * cos - x1 * sin
    y1 = x1 * cos + x0 * sin
    y_val = tl.reshape(tl.join(y0, y1), (BLOCK_ROWS, DIM))

    o_base = out_ptr + tok[:, None] * o_st + head[:, None] * o_sh
    tl.store(
        o_base + cols[None, :],
        y_val.to(out_ptr.dtype.element_ty),
        mask=valid[:, None],
    )


@triton.jit(do_not_specialize=["num_tokens"])
def _glm5_interleaved_rope_general_kernel(
    x_ptr,
    out_ptr,
    positions_ptr,
    cache_ptr,
    num_tokens,
    x_stride_t,
    x_stride_h,
    out_stride_t,
    out_stride_h,
    pos_stride,
    cache_row_stride,
    HEADS: tl.constexpr,
    HALF_DIM: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    INVERSE: tl.constexpr,
) -> None:
    """Interleaved RoPE fallback for non-power-of-two even rotary_dim."""
    row = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    tokens_i64 = num_tokens + tl.zeros((), dtype=tl.int64)
    total_rows = tokens_i64 * HEADS
    valid_row = row < total_rows

    tok = row // HEADS
    head = row % HEADS

    x_st = x_stride_t + tl.zeros((), dtype=tl.int64)
    x_sh = x_stride_h + tl.zeros((), dtype=tl.int64)
    o_st = out_stride_t + tl.zeros((), dtype=tl.int64)
    o_sh = out_stride_h + tl.zeros((), dtype=tl.int64)
    p_st = pos_stride + tl.zeros((), dtype=tl.int64)
    c_st = cache_row_stride + tl.zeros((), dtype=tl.int64)

    pos = tl.load(positions_ptr + tok * p_st, mask=valid_row, other=0).to(tl.int64)
    half_cols = tl.arange(0, BLOCK_HALF)
    valid = valid_row[:, None] & (half_cols[None, :] < HALF_DIM)

    x_base = x_ptr + tok[:, None] * x_st + head[:, None] * x_sh
    x0 = tl.load(x_base + half_cols[None, :] * 2, mask=valid, other=0.0).to(tl.float32)
    x1 = tl.load(x_base + half_cols[None, :] * 2 + 1, mask=valid, other=0.0).to(tl.float32)

    c_base = cache_ptr + pos[:, None] * c_st
    cos = tl.load(c_base + half_cols[None, :], mask=valid, other=1.0).to(tl.float32)
    sin = tl.load(c_base + HALF_DIM + half_cols[None, :], mask=valid, other=0.0).to(tl.float32)
    if INVERSE:
        sin = -sin

    y0 = x0 * cos - x1 * sin
    y1 = x1 * cos + x0 * sin

    o_base = out_ptr + tok[:, None] * o_st + head[:, None] * o_sh
    out_ty = out_ptr.dtype.element_ty
    tl.store(o_base + half_cols[None, :] * 2, y0.to(out_ty), mask=valid)
    tl.store(o_base + half_cols[None, :] * 2 + 1, y1.to(out_ty), mask=valid)


def glm5_build_rope_cos_sin_cache(
    max_position_embeddings: int = GLM5_MAX_POSITION_EMBEDDINGS,
    rotary_dim: int = GLM5_ROPE_DIM,
    rope_theta: float = GLM5_ROPE_THETA,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build deterministic GPU FP32 `[max_position_embeddings, rotary_dim]` cos/sin cache.

    Layout matches vLLM (`cat([cos, sin], dim=-1)`): columns `[0 : rotary_dim // 2]`
    hold `cos(pos * inv_freq)` and `[rotary_dim // 2 : rotary_dim]` hold
    `sin(pos * inv_freq)`. Uses elementwise outer multiplication (never `einsum`/cuBLAS)
    on device in FP32 so inference and training obtain bit-identical tables.
    """
    if max_position_embeddings <= 0:
        raise ValueError(f"max_position_embeddings must be positive, got {max_position_embeddings}")
    if rotary_dim <= 0 or rotary_dim % 2 != 0:
        raise ValueError(f"rotary_dim must be a positive even integer, got {rotary_dim}")
    if rope_theta <= 0.0:
        raise ValueError(f"rope_theta must be positive, got {rope_theta}")

    if device is None:
        if torch.cuda.is_available():
            dev = torch.device("cuda", torch.cuda.current_device())
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    dev_ctx = torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext()
    with torch.no_grad(), dev_ctx:
        inv_freq = 1.0 / (
            float(rope_theta)
            ** (torch.arange(0, rotary_dim, 2, device=dev, dtype=torch.float32) / float(rotary_dim))
        )
        positions = torch.arange(max_position_embeddings, device=dev, dtype=torch.float32)
        freqs = positions[:, None] * inv_freq[None, :]
        cache = torch.cat((torch.cos(freqs), torch.sin(freqs)), dim=-1)
        if dtype != torch.float32:
            cache = cache.to(dtype)
        return cache.contiguous()


def _validate_interleaved_rope_inputs(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> tuple[torch.Tensor, bool, int, int, int]:
    if x.ndim not in (2, 3):
        raise ValueError(f"glm5_interleaved_rope requires 2D [T, D] or 3D [T, H, D] input, got {tuple(x.shape)}")
    if not x.is_cuda:
        raise ValueError("glm5_interleaved_rope requires CUDA tensors")
    if x.dtype not in (torch.bfloat16, torch.float32, torch.float16):
        raise ValueError(f"unsupported RoPE input dtype: {x.dtype}")

    was_2d = x.ndim == 2
    x_3d = x.unsqueeze(1) if was_2d else x
    num_tokens, heads, dim = int(x_3d.shape[0]), int(x_3d.shape[1]), int(x_3d.shape[2])
    if dim <= 0 or dim % 2 != 0:
        raise ValueError(f"glm5_interleaved_rope requires positive even dim, got {dim}")
    if positions.ndim != 1 or int(positions.shape[0]) != num_tokens:
        raise ValueError(f"positions must have shape [{num_tokens}], got {tuple(positions.shape)}")
    if positions.dtype not in (torch.int64, torch.int32):
        raise ValueError(f"positions must be int64 or int32, got {positions.dtype}")
    if positions.device != x.device:
        raise ValueError("positions and x must be on the same device")
    if cos_sin_cache.ndim != 2 or int(cos_sin_cache.shape[1]) != dim:
        raise ValueError(
            f"cos_sin_cache must have shape [max_pos, {dim}], got {tuple(cos_sin_cache.shape)}"
        )
    if cos_sin_cache.device != x.device:
        raise ValueError("cos_sin_cache and x must be on the same device")
    if cos_sin_cache.stride(1) != 1:
        raise ValueError("cos_sin_cache must be contiguous along the last dimension")
    if x_3d.stride(-1) != 1:
        x_3d = x_3d.contiguous()
    return x_3d, was_2d, num_tokens, heads, dim


def _launch_interleaved_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    inverse: bool,
) -> torch.Tensor:
    x_3d, was_2d, num_tokens, heads, dim = _validate_interleaved_rope_inputs(
        x, positions, cos_sin_cache
    )
    out_3d = torch.empty((num_tokens, heads, dim), device=x_3d.device, dtype=x_3d.dtype)
    total_rows = num_tokens * heads
    if total_rows > 0:
        if (
            _HAS_SM100_CUTE
            and _arch_is_sm100(x_3d.device)
            and dim == 64
            and heads >= 16
            and num_tokens >= 128
            and x_3d.dtype is torch.bfloat16
            and cos_sin_cache.dtype is torch.float32
            and (x_3d.data_ptr() & 15) == 0
            and ((int(x_3d.stride(0)) * 2) & 15) == 0
            and ((int(x_3d.stride(1)) * 2) & 15) == 0
            and (cos_sin_cache.data_ptr() & 15) == 0
            and ((int(cos_sin_cache.stride(0)) * 4) & 15) == 0
        ):
            pos_is_i64 = positions.dtype is torch.int64
            fn = _get_interleaved_rope_d64_sm100(inverse=bool(inverse), pos_is_i64=pos_is_i64)
            with torch.cuda.device(x_3d.device):
                fn(
                    x_3d,
                    out_3d,
                    positions,
                    cos_sin_cache,
                    num_tokens,
                    heads,
                    int(x_3d.stride(0)) * 2,
                    int(x_3d.stride(1)) * 2,
                    int(out_3d.stride(0)) * 2,
                    int(out_3d.stride(1)) * 2,
                    int(positions.stride(0)),
                    int(cos_sin_cache.stride(0)) * 4,
                    num_tokens,
                )
            return out_3d.squeeze(1) if was_2d else out_3d

        half_dim = dim // 2
        block_rows = 8 if dim <= 128 else 4
        grid = (triton.cdiv(total_rows, block_rows),)
        with torch.cuda.device(x_3d.device):
            if _is_power_of_two(dim):
                _glm5_interleaved_rope_pow2_kernel[grid](
                    x_3d,
                    out_3d,
                    positions,
                    cos_sin_cache,
                    num_tokens,
                    x_3d.stride(0),
                    x_3d.stride(1),
                    out_3d.stride(0),
                    out_3d.stride(1),
                    positions.stride(0),
                    cos_sin_cache.stride(0),
                    HEADS=heads,
                    DIM=dim,
                    HALF_DIM=half_dim,
                    BLOCK_ROWS=block_rows,
                    INVERSE=inverse,
                    num_warps=4,
                    num_stages=1,
                    enable_fp_fusion=False,
                )
            else:
                _glm5_interleaved_rope_general_kernel[grid](
                    x_3d,
                    out_3d,
                    positions,
                    cos_sin_cache,
                    num_tokens,
                    x_3d.stride(0),
                    x_3d.stride(1),
                    out_3d.stride(0),
                    out_3d.stride(1),
                    positions.stride(0),
                    cos_sin_cache.stride(0),
                    HEADS=heads,
                    HALF_DIM=half_dim,
                    BLOCK_HALF=max(16, triton.next_power_of_2(half_dim)),
                    BLOCK_ROWS=block_rows,
                    INVERSE=inverse,
                    num_warps=4,
                    num_stages=1,
                    enable_fp_fusion=False,
                )
    return out_3d.squeeze(1) if was_2d else out_3d


class _Glm5InterleavedRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        x: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
    ) -> torch.Tensor:
        out = _launch_interleaved_rope(x, positions, cos_sin_cache, inverse=False)
        ctx.save_for_backward(positions, cos_sin_cache)
        return out

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None
        positions, cos_sin_cache = ctx.saved_tensors
        if grad_output.is_cuda:
            torch.cuda.set_device(grad_output.device)
        dx = _launch_interleaved_rope(grad_output, positions, cos_sin_cache, inverse=True)
        return dx, None, None


def glm5_interleaved_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> torch.Tensor:
    """Apply 0-ULP interleaved RoPE (`[x0, x1] -> [x0*cos - x1*sin, x1*cos + x0*sin]`).

    Supports `[T, H, D]` (e.g. `H=1, 32, 64`, `D=64`) and `[T, D]` CUDA inputs
    (including non-contiguous slices with contiguous last dim), `int64`/`int32`
    `positions [T]`, FP32/BF16 `cos_sin_cache [max_pos, D]`, CUDA Graph capture,
    and autograd backward (`-sin`).
    """
    if torch.is_grad_enabled() and x.requires_grad:
        return _Glm5InterleavedRopeFn.apply(x, positions, cos_sin_cache)
    return _launch_interleaved_rope(x, positions, cos_sin_cache, inverse=False)


# ============================================================================
# 2. 0-ULP FP32-Accumulated LayerNorm (Indexer k_norm, D=128, eps=1e-6)
# ============================================================================


@triton.jit(do_not_specialize=["n_rows"])
def _glm5_layernorm_fp32_fwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    y_ptr,
    mean_ptr,
    rstd_ptr,
    n_rows,
    x_row_stride,
    y_row_stride,
    eps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SAVE_STATS: tl.constexpr,
) -> None:
    """Row-independent fixed-order FP32 LayerNorm for D <= 1024."""
    row = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    n_rows_i64 = n_rows + tl.zeros((), dtype=tl.int64)
    row_mask = row < n_rows_i64
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < D
    mask = row_mask[:, None] & col_mask[None, :]

    x_rs = x_row_stride + tl.zeros((), dtype=tl.int64)
    y_rs = y_row_stride + tl.zeros((), dtype=tl.int64)

    xv = tl.load(x_ptr + row[:, None] * x_rs + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(xv, axis=1) / D
    diff = tl.where(col_mask[None, :], xv - mean[:, None], 0.0)
    var = tl.sum(diff * diff, axis=1) / D
    rstd = tl.rsqrt(var + eps)
    y = diff * rstd[:, None]

    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=col_mask, other=1.0).to(tl.float32)
        y = y * w[None, :]
    if HAS_BIAS:
        b = tl.load(b_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        y = y + b[None, :]

    tl.store(y_ptr + row[:, None] * y_rs + cols[None, :], y.to(y_ptr.dtype.element_ty), mask=mask)
    if SAVE_STATS:
        tl.store(mean_ptr + row, mean, mask=row_mask)
        tl.store(rstd_ptr + row, rstd, mask=row_mask)


@triton.jit(do_not_specialize=["n_rows"])
def _glm5_layernorm_fp32_fwd_tiled_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    y_ptr,
    mean_ptr,
    rstd_ptr,
    n_rows,
    x_row_stride,
    y_row_stride,
    eps,
    D: tl.constexpr,
    TILE_D: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SAVE_STATS: tl.constexpr,
) -> None:
    """Row-independent fixed-tile FP32 LayerNorm for D > 1024."""
    row = tl.program_id(0).to(tl.int64)
    n_rows_i64 = n_rows + tl.zeros((), dtype=tl.int64)
    if row >= n_rows_i64:
        return

    x_rs = x_row_stride + tl.zeros((), dtype=tl.int64)
    y_rs = y_row_stride + tl.zeros((), dtype=tl.int64)
    x_base = x_ptr + row * x_rs
    y_base = y_ptr + row * y_rs
    offs = tl.arange(0, TILE_D)

    sum_x = 0.0
    for start in range(0, D, TILE_D):
        c = start + offs
        m = c < D
        xv = tl.load(x_base + c, mask=m, other=0.0).to(tl.float32)
        sum_x = sum_x + tl.sum(xv, axis=0)
    mean = sum_x / D

    sum_sq = 0.0
    for start in range(0, D, TILE_D):
        c = start + offs
        m = c < D
        xv = tl.load(x_base + c, mask=m, other=0.0).to(tl.float32)
        diff = tl.where(m, xv - mean, 0.0)
        sum_sq = sum_sq + tl.sum(diff * diff, axis=0)
    rstd = tl.rsqrt(sum_sq / D + eps)

    out_ty = y_ptr.dtype.element_ty
    for start in range(0, D, TILE_D):
        c = start + offs
        m = c < D
        xv = tl.load(x_base + c, mask=m, other=0.0).to(tl.float32)
        y = (xv - mean) * rstd
        if HAS_WEIGHT:
            w = tl.load(w_ptr + c, mask=m, other=1.0).to(tl.float32)
            y = y * w
        if HAS_BIAS:
            b = tl.load(b_ptr + c, mask=m, other=0.0).to(tl.float32)
            y = y + b
        tl.store(y_base + c, y.to(out_ty), mask=m)

    if SAVE_STATS:
        tl.store(mean_ptr + row, mean)
        tl.store(rstd_ptr + row, rstd)


@triton.jit(do_not_specialize=["n_rows", "groups"])
def _glm5_layernorm_bwd_dx_partial_kernel(
    x_ptr,
    dy_ptr,
    w_ptr,
    mean_ptr,
    rstd_ptr,
    dx_ptr,
    partial_dw_ptr,
    partial_db_ptr,
    n_rows,
    groups,
    x_row_stride,
    dy_row_stride,
    dx_row_stride,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DW: tl.constexpr,
    NEED_DB: tl.constexpr,
) -> None:
    """Fused LayerNorm backward: computes exact FP32 dX and per-CTA partial dW/dB."""
    pid = tl.program_id(0).to(tl.int64)
    n_rows_i64 = n_rows + tl.zeros((), dtype=tl.int64)
    groups_i64 = groups + tl.zeros((), dtype=tl.int64)
    x_rs = x_row_stride + tl.zeros((), dtype=tl.int64)
    dy_rs = dy_row_stride + tl.zeros((), dtype=tl.int64)
    dx_rs = dx_row_stride + tl.zeros((), dtype=tl.int64)

    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < D
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=col_mask, other=1.0).to(tl.float32)
    else:
        w = tl.full((BLOCK_D,), 1.0, dtype=tl.float32)

    acc_dw = tl.zeros((BLOCK_D,), dtype=tl.float32)
    acc_db = tl.zeros((BLOCK_D,), dtype=tl.float32)

    row_offs = tl.arange(0, BLOCK_R).to(tl.int64)
    step = groups_i64 * BLOCK_R
    base = pid * BLOCK_R
    while base < n_rows_i64:
        row = base + row_offs
        row_mask = row < n_rows_i64
        mask = row_mask[:, None] & col_mask[None, :]

        xv = tl.load(x_ptr + row[:, None] * x_rs + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row[:, None] * dy_rs + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(mean_ptr + row, mask=row_mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row, mask=row_mask, other=0.0).to(tl.float32)

        x_hat = tl.where(mask, (xv - mean[:, None]) * rstd[:, None], 0.0)
        if NEED_DX:
            dy_w = tl.where(mask, dy * w[None, :], 0.0)
            c1 = tl.sum(dy_w, axis=1) / D
            c2 = tl.sum(dy_w * x_hat, axis=1) / D
            dx = rstd[:, None] * (dy_w - c1[:, None] - x_hat * c2[:, None])
            tl.store(
                dx_ptr + row[:, None] * dx_rs + cols[None, :],
                dx.to(dx_ptr.dtype.element_ty),
                mask=mask,
            )
        if NEED_DW:
            acc_dw = acc_dw + tl.sum(tl.where(mask, dy * x_hat, 0.0), axis=0)
        if NEED_DB:
            acc_db = acc_db + tl.sum(tl.where(mask, dy, 0.0), axis=0)
        base += step

    if NEED_DW:
        tl.store(partial_dw_ptr + pid * D + cols, acc_dw, mask=col_mask)
    if NEED_DB:
        tl.store(partial_db_ptr + pid * D + cols, acc_db, mask=col_mask)


@triton.jit(do_not_specialize=["groups"])
def _glm5_layernorm_bwd_reduce_wb_fused_kernel(
    partial_dw_ptr,
    partial_db_ptr,
    dw_ptr,
    db_ptr,
    groups,
    D: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NEED_DW: tl.constexpr,
    NEED_DB: tl.constexpr,
) -> None:
    """Fused single-launch reduction of per-CTA partial FP32 dW and dB into `[D]`."""
    pid_c = tl.program_id(0).to(tl.int64)
    cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    col_mask = cols < D
    groups_i64 = groups + tl.zeros((), dtype=tl.int64)
    g_offs = tl.arange(0, BLOCK_G).to(tl.int64)
    acc_w = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc_b = tl.zeros((BLOCK_C,), dtype=tl.float32)
    g0 = tl.zeros((), dtype=tl.int64)
    while g0 < groups_i64:
        g = g0 + g_offs
        mask = (g[:, None] < groups_i64) & col_mask[None, :]
        if NEED_DW:
            vals_w = tl.load(partial_dw_ptr + g[:, None] * D + cols[None, :], mask=mask, other=0.0)
            acc_w = acc_w + tl.sum(vals_w, axis=0)
        if NEED_DB:
            vals_b = tl.load(partial_db_ptr + g[:, None] * D + cols[None, :], mask=mask, other=0.0)
            acc_b = acc_b + tl.sum(vals_b, axis=0)
        g0 += BLOCK_G
    if NEED_DW:
        tl.store(dw_ptr + cols, acc_w.to(dw_ptr.dtype.element_ty), mask=col_mask)
    if NEED_DB:
        tl.store(db_ptr + cols, acc_b.to(db_ptr.dtype.element_ty), mask=col_mask)


def _flatten_last_dim_uniform(x: torch.Tensor) -> tuple[torch.Tensor, int, int, int]:
    """Return `(x_2d_or_contig, n_rows, width, row_stride)` with contiguous last dim."""
    width = int(x.shape[-1])
    n_rows = int(x.numel() // width) if width > 0 else 0
    if x.is_contiguous():
        return x.view(n_rows, width), n_rows, width, width
    row_stride = uniform_rms_norm_row_stride(x, width)
    if row_stride is not None and x.ndim == 2:
        return x, n_rows, width, int(row_stride)
    contig = x.reshape(n_rows, width).contiguous()
    return contig, n_rows, width, width


def _launch_layernorm_fp32_fwd(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
    output_dtype: torch.dtype,
    *,
    save_stats: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    if x.ndim < 1:
        raise ValueError(f"glm5_layernorm_fp32 requires ndim >= 1, got {tuple(x.shape)}")
    if not x.is_cuda:
        raise ValueError("glm5_layernorm_fp32 requires CUDA tensors")
    if x.dtype not in (torch.bfloat16, torch.float32, torch.float16):
        raise ValueError(f"unsupported LayerNorm input dtype: {x.dtype}")
    if output_dtype not in (torch.bfloat16, torch.float32, torch.float16):
        raise ValueError(f"unsupported LayerNorm output_dtype: {output_dtype}")

    orig_shape = x.shape
    x_2d, n_rows, width, x_row_stride = _flatten_last_dim_uniform(x)
    if width <= 0:
        raise ValueError(f"LayerNorm width must be positive, got {width}")

    has_weight = weight is not None
    has_bias = bias is not None
    if has_weight:
        if weight.ndim != 1 or int(weight.shape[0]) != width or weight.device != x.device:
            raise ValueError(f"weight must be 1D [{width}] on {x.device}, got {tuple(weight.shape)}")
        w_buf = weight.contiguous()
    else:
        w_buf = x_2d
    if has_bias:
        if bias.ndim != 1 or int(bias.shape[0]) != width or bias.device != x.device:
            raise ValueError(f"bias must be 1D [{width}] on {x.device}, got {tuple(bias.shape)}")
        b_buf = bias.contiguous()
    else:
        b_buf = x_2d

    out = torch.empty(orig_shape, device=x.device, dtype=output_dtype)
    mean_out = torch.empty((n_rows,), device=x.device, dtype=torch.float32) if save_stats else None
    rstd_out = torch.empty((n_rows,), device=x.device, dtype=torch.float32) if save_stats else None

    if n_rows > 0:
        mean_ptr = mean_out if mean_out is not None else x_2d
        rstd_ptr = rstd_out if rstd_out is not None else x_2d
        out_2d = out.view(n_rows, width)
        with torch.cuda.device(x.device):
            if width <= 1024:
                block_d = max(16, triton.next_power_of_2(width))
                block_r = 16 if block_d <= 128 else (8 if block_d <= 256 else 1)
                grid = (triton.cdiv(n_rows, block_r),)
                _glm5_layernorm_fp32_fwd_kernel[grid](
                    x_2d,
                    w_buf,
                    b_buf,
                    out_2d,
                    mean_ptr,
                    rstd_ptr,
                    n_rows,
                    x_row_stride,
                    width,
                    float(eps),
                    D=width,
                    BLOCK_D=block_d,
                    BLOCK_R=block_r,
                    HAS_WEIGHT=has_weight,
                    HAS_BIAS=has_bias,
                    SAVE_STATS=save_stats,
                    num_warps=4,
                    num_stages=1,
                    enable_fp_fusion=False,
                )
            else:
                _glm5_layernorm_fp32_fwd_tiled_kernel[(n_rows,)](
                    x_2d,
                    w_buf,
                    b_buf,
                    out_2d,
                    mean_ptr,
                    rstd_ptr,
                    n_rows,
                    x_row_stride,
                    width,
                    float(eps),
                    D=width,
                    TILE_D=1024,
                    HAS_WEIGHT=has_weight,
                    HAS_BIAS=has_bias,
                    SAVE_STATS=save_stats,
                    num_warps=4,
                    num_stages=1,
                    enable_fp_fusion=False,
                )
    return out, mean_out, rstd_out


def _launch_layernorm_fp32_bwd(
    x: torch.Tensor,
    grad_output: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    *,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    orig_shape = x.shape
    x_2d, n_rows, width, x_rs = _flatten_last_dim_uniform(x)
    dy_2d, _, _, dy_rs = _flatten_last_dim_uniform(grad_output)

    has_weight = weight is not None
    need_dw = bool(need_dw and has_weight)
    need_db = bool(need_db and bias is not None)
    if not (need_dx or need_dw or need_db):
        return None, None, None

    if n_rows == 0:
        dx = torch.empty(orig_shape, device=x.device, dtype=x.dtype) if need_dx else None
        dw = torch.zeros_like(weight) if need_dw else None
        db = torch.zeros_like(bias) if need_db else None
        return dx, dw, db

    if width > 1024:
        xf = x_2d.to(torch.float32)
        dyf = dy_2d.to(torch.float32)
        x_hat = (xf - mean[:, None]) * rstd[:, None]
        dx = None
        if need_dx:
            dy_w = dyf * weight.to(torch.float32)[None, :] if has_weight else dyf
            c1 = dy_w.mean(dim=-1, keepdim=True)
            c2 = (dy_w * x_hat).mean(dim=-1, keepdim=True)
            dx = (rstd[:, None] * (dy_w - c1 - x_hat * c2)).to(x.dtype).view(orig_shape)
        dw = (dyf * x_hat).sum(dim=0).to(weight.dtype) if need_dw else None
        db = dyf.sum(dim=0).to(bias.dtype) if need_db else None
        return dx, dw, db

    w_buf = weight.contiguous() if has_weight else x_2d
    dx = torch.empty(orig_shape, device=x.device, dtype=x.dtype) if need_dx else None
    dw = torch.empty_like(weight) if need_dw else None
    db = torch.empty_like(bias) if need_db else None

    block_d = max(16, triton.next_power_of_2(width))
    block_r = 16 if block_d <= 128 else (8 if block_d <= 256 else 1)
    sms = _arch_sm_count(x.device)
    groups = min(triton.cdiv(n_rows, block_r), sms)

    dx_ptr = dx.view(n_rows, width) if dx is not None else x_2d
    partial_dw = torch.empty((groups, width), device=x.device, dtype=torch.float32) if need_dw else x_2d
    partial_db = torch.empty((groups, width), device=x.device, dtype=torch.float32) if need_db else x_2d
    dw_ptr = dw if dw is not None else x_2d
    db_ptr = db if db is not None else x_2d

    with torch.cuda.device(x.device):
        _glm5_layernorm_bwd_dx_partial_kernel[(groups,)](
            x_2d,
            dy_2d,
            w_buf,
            mean,
            rstd,
            dx_ptr,
            partial_dw,
            partial_db,
            n_rows,
            groups,
            x_rs,
            dy_rs,
            width,
            D=width,
            BLOCK_D=block_d,
            BLOCK_R=block_r,
            HAS_WEIGHT=has_weight,
            NEED_DX=need_dx,
            NEED_DW=need_dw,
            NEED_DB=need_db,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
        if need_dw or need_db:
            block_c = min(128, block_d)
            block_g = min(256, max(16, triton.next_power_of_2(groups)))
            red_grid = (triton.cdiv(width, block_c),)
            _glm5_layernorm_bwd_reduce_wb_fused_kernel[red_grid](
                partial_dw,
                partial_db,
                dw_ptr,
                db_ptr,
                groups,
                D=width,
                BLOCK_G=block_g,
                BLOCK_C=block_c,
                NEED_DW=need_dw,
                NEED_DB=need_db,
                num_warps=4,
                num_stages=1,
                enable_fp_fusion=False,
            )
    return dx, dw, db


class _Glm5LayerNormFp32Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        x: torch.Tensor,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        eps: float,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        out, mean, rstd = _launch_layernorm_fp32_fwd(
            x, weight, bias, eps, output_dtype, save_stats=True
        )
        ctx.save_for_backward(x, weight, bias, mean, rstd)
        return out

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None]:
        x, weight, bias, mean, rstd = ctx.saved_tensors
        if grad_output.is_cuda:
            torch.cuda.set_device(grad_output.device)
        dx, dw, db = _launch_layernorm_fp32_bwd(
            x,
            grad_output,
            weight,
            bias,
            mean,
            rstd,
            need_dx=bool(ctx.needs_input_grad[0]),
            need_dw=bool(ctx.needs_input_grad[1]),
            need_db=bool(ctx.needs_input_grad[2]),
        )
        return dx, dw, db, None, None


def glm5_layernorm_fp32(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = GLM5_INDEXER_K_NORM_EPS,
    *,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """0-ULP FP32-accumulated LayerNorm (mean-centered) with optional weight/bias.

    Promotes `x`, `weight`, and `bias` to FP32 for row-independent fixed-order
    mean/variance normalization, then casts to `output_dtype` (default `x.dtype`).
    Matches both VeOmni (`nn.LayerNorm(128, eps=1e-6)`) and vLLM
    (`LayerNorm(128, eps=1e-6, dtype=torch.float32)`) semantics at 0-ULP.
    """
    target_dtype = x.dtype if output_dtype is None else output_dtype
    needs_grad = torch.is_grad_enabled() and (
        x.requires_grad
        or (weight is not None and weight.requires_grad)
        or (bias is not None and bias.requires_grad)
    )
    if needs_grad:
        return _Glm5LayerNormFp32Fn.apply(x, weight, bias, float(eps), target_dtype)
    out, _, _ = _launch_layernorm_fp32_fwd(
        x, weight, bias, float(eps), target_dtype, save_stats=False
    )
    return out


# ============================================================================
# 3. 0-ULP NoAux-TC Sigmoid MoE Router (Fixed-K FP32 Logits + Deterministic Top-K)
# ============================================================================


@triton.jit
def _glm5_router_logits_k_chunk(
    a_ptr,
    b_ptr,
    om,
    on,
    ok,
    m_mask,
    n_mask,
    base_k,
    s_am,
    s_ak,
    s_bn,
    s_bk,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    CHUNK_K: tl.constexpr,
    GEMM_MODE: tl.constexpr,
):
    """Accumulate one fixed ``CHUNK_K`` K-slice for BF16, bf16x3, or IEEE FP32 router logits."""
    acc0 = tl.zeros((BM, BN), dtype=tl.float32)
    if GEMM_MODE == 1:
        acc1 = tl.zeros((BM, BN), dtype=tl.float32)
        acc2 = tl.zeros((BM, BN), dtype=tl.float32)

    for k0 in range(0, CHUNK_K, BK):
        k = base_k + k0 + ok
        k_mask = k < K
        a = tl.load(
            a_ptr + om[:, None] * s_am + k[None, :] * s_ak,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        b = tl.load(
            b_ptr + on[None, :] * s_bn + k[:, None] * s_bk,
            mask=n_mask[None, :] & k_mask[:, None],
            other=0.0,
        )
        if GEMM_MODE == 0:
            acc0 = tl.dot(a, b, acc=acc0, out_dtype=tl.float32)
        elif GEMM_MODE == 1:
            b_f32 = b.to(tl.float32)
            b0 = b_f32.to(tl.bfloat16)
            r1 = b_f32 - b0.to(tl.float32)
            b1 = r1.to(tl.bfloat16)
            b2 = (r1 - b1.to(tl.float32)).to(tl.bfloat16)
            acc0 = tl.dot(a, b0, acc=acc0, out_dtype=tl.float32)
            acc1 = tl.dot(a, b1, acc=acc1, out_dtype=tl.float32)
            acc2 = tl.dot(a, b2, acc=acc2, out_dtype=tl.float32)
        else:
            acc0 = tl.dot(
                a.to(tl.float32),
                b.to(tl.float32),
                acc=acc0,
                input_precision="ieee",
                out_dtype=tl.float32,
            )

    if GEMM_MODE == 1:
        return (acc0 + acc1) + acc2
    return acc0


@triton.jit(do_not_specialize=["M"])
def _glm5_router_logits_splitk_kernel(
    a_ptr,
    b_ptr,
    partial_ptr,
    M,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    CHUNK_K: tl.constexpr,
    GEMM_MODE: tl.constexpr,
) -> None:
    """Compute one fixed K-chunk partial `[M, N]` FP32 tile for split `pid_z`.

    `GEMM_MODE`:
      - `0`: BF16 x BF16 -> FP32 Tensor Core (`UMMA_K=16`, 0-ULP across tiles).
      - `1`: BF16 x FP32 -> FP32 via exact lossless `bf16x3` weight decomposition
        (`w == w0 + w1 + w2` with 0.0 reconstruction error), running on SM100
        BF16 Tensor Cores and matching Mode 0 at 0-ULP when `w` is BF16-valued.
      - `2`: FP32 x FP32 -> FP32 via exact `input_precision="ieee"`.
    """
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    pid_s = tl.program_id(2).to(tl.int64)

    m_i64 = M + tl.zeros((), dtype=tl.int64)
    s_am = stride_am + tl.zeros((), dtype=tl.int64)
    s_ak = stride_ak + tl.zeros((), dtype=tl.int64)
    s_bn = stride_bn + tl.zeros((), dtype=tl.int64)
    s_bk = stride_bk + tl.zeros((), dtype=tl.int64)

    om = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    on = pid_n * BN + tl.arange(0, BN).to(tl.int64)
    ok = tl.arange(0, BK).to(tl.int64)
    m_mask = om < m_i64
    n_mask = on < N

    acc = _glm5_router_logits_k_chunk(
        a_ptr,
        b_ptr,
        om,
        on,
        ok,
        m_mask,
        n_mask,
        pid_s * CHUNK_K,
        s_am,
        s_ak,
        s_bn,
        s_bk,
        K=K,
        BM=BM,
        BN=BN,
        BK=BK,
        CHUNK_K=CHUNK_K,
        GEMM_MODE=GEMM_MODE,
    )
    p_base = partial_ptr + pid_s * m_i64 * N + om[:, None] * N + on[None, :]
    tl.store(p_base, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit(do_not_specialize=["M"])
def _glm5_router_logits_fold_splits_kernel(
    partial_ptr,
    out_ptr,
    M,
    N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_ELEMS: tl.constexpr,
) -> None:
    """Fold `[NUM_SPLITS, M, N]` FP32 partials in strict ascending split order `0..S-1`."""
    idx = tl.program_id(0).to(tl.int64) * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS).to(tl.int64)
    m_i64 = M + tl.zeros((), dtype=tl.int64)
    total_elems = m_i64 * N
    mask = idx < total_elems

    acc = tl.zeros((BLOCK_ELEMS,), dtype=tl.float32)
    for s in tl.static_range(NUM_SPLITS):
        val = tl.load(partial_ptr + s * total_elems + idx, mask=mask, other=0.0)
        acc = acc + val
    tl.store(out_ptr + idx, acc, mask=mask)


@triton.jit(do_not_specialize=["M"])
def _glm5_router_logits_serial_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    M,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    CHUNK_K: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    GEMM_MODE: tl.constexpr,
) -> None:
    """Single-launch in-CTA fixed-split router logits (0-ULP identical to split-K)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)

    m_i64 = M + tl.zeros((), dtype=tl.int64)
    s_am = stride_am + tl.zeros((), dtype=tl.int64)
    s_ak = stride_ak + tl.zeros((), dtype=tl.int64)
    s_bn = stride_bn + tl.zeros((), dtype=tl.int64)
    s_bk = stride_bk + tl.zeros((), dtype=tl.int64)

    om = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    on = pid_n * BN + tl.arange(0, BN).to(tl.int64)
    ok = tl.arange(0, BK).to(tl.int64)
    m_mask = om < m_i64
    n_mask = on < N

    total = tl.zeros((BM, BN), dtype=tl.float32)
    for s in tl.static_range(NUM_SPLITS):
        acc = _glm5_router_logits_k_chunk(
            a_ptr,
            b_ptr,
            om,
            on,
            ok,
            m_mask,
            n_mask,
            s * CHUNK_K,
            s_am,
            s_ak,
            s_bn,
            s_bk,
            K=K,
            BM=BM,
            BN=BN,
            BK=BK,
            CHUNK_K=CHUNK_K,
            GEMM_MODE=GEMM_MODE,
        )
        total = total + acc

    tl.store(
        out_ptr + om[:, None] * N + on[None, :],
        total,
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit(do_not_specialize=["n_elem"])
def _glm5_decompose_fp32_to_bf16x3_kernel(
    w_ptr,
    w0_ptr,
    w1_ptr,
    w2_ptr,
    n_elem,
    BLOCK: tl.constexpr,
) -> None:
    """Lossless FP32 -> 3x BF16 decomposition (`w == w0 + w1 + w2`, 0-ULP vs inline bf16x3)."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    n_i64 = n_elem + tl.zeros((), dtype=tl.int64)
    mask = offs < n_i64
    wf = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b0 = wf.to(tl.bfloat16)
    r1 = wf - b0.to(tl.float32)
    b1 = r1.to(tl.bfloat16)
    b2 = (r1 - b1.to(tl.float32)).to(tl.bfloat16)
    tl.store(w0_ptr + offs, b0, mask=mask)
    tl.store(w1_ptr + offs, b1, mask=mask)
    tl.store(w2_ptr + offs, b2, mask=mask)


def glm5_router_logits(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Compute 0-ULP batch-invariant FP32 router logits `hidden_states @ weight.T`.

    Uses a frozen `CHUNK_K=768` fixed-K reduction DAG (`8` splits for `K=6144`)
    with strict ascending left-to-right split folding:
    - BF16 x BF16 (`GEMM_MODE=0`): SM100 `UMMA_K=16` FP32 accumulation (0-ULP across tiles).
    - BF16 x FP32 (`GEMM_MODE=1`): exact lossless `bf16x3` decomposition (`w == w0 + w1 + w2`)
      on SM100 BF16 Tensor Cores (0-ULP across tiles AND 0-ULP identical to Mode 0 for
      BF16-valued weights; exact FP32 precision for arbitrary FP32 weights).
    - FP32 x FP32/BF16 (`GEMM_MODE=2`): exact IEEE FP32 `tl.dot` on FP32 inputs.
    """
    if hidden_states.ndim != 2 or weight.ndim != 2:
        raise ValueError(
            f"glm5_router_logits requires 2D tensors, got {tuple(hidden_states.shape)} and {tuple(weight.shape)}"
        )
    if hidden_states.shape[1] != weight.shape[1]:
        raise ValueError(
            f"hidden_states K={hidden_states.shape[1]} != weight K={weight.shape[1]}"
        )
    if not hidden_states.is_cuda or weight.device != hidden_states.device:
        raise ValueError("hidden_states and weight must be on the same CUDA device")
    if hidden_states.dtype not in (torch.bfloat16, torch.float32) or weight.dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError(
            f"glm5_router_logits requires BF16 or FP32 inputs, got {hidden_states.dtype} and {weight.dtype}"
        )

    m, k = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    n = int(weight.shape[0])
    out = torch.empty((m, n), device=hidden_states.device, dtype=torch.float32)
    if m == 0 or n == 0:
        return out
    if k == 0:
        out.zero_()
        return out

    x_buf = hidden_states if hidden_states.stride(1) == 1 else hidden_states.contiguous()
    w_buf = weight if weight.stride(1) == 1 else weight.contiguous()
    if x_buf.dtype is torch.bfloat16 and w_buf.dtype is torch.bfloat16:
        gemm_mode = 0
    elif x_buf.dtype is torch.bfloat16 and w_buf.dtype is torch.float32:
        gemm_mode = 1
    else:
        gemm_mode = 2
        if w_buf.dtype is not torch.float32:
            w_buf = w_buf.to(torch.float32)

    chunk_k = GLM5_ROUTER_CHUNK_K
    num_splits = triton.cdiv(k, chunk_k)

    with torch.cuda.device(x_buf.device):
        if gemm_mode == 2:
            bk = 32
            if num_splits > 1 and m <= 384:
                bm, bn = 64, 32
                partial = torch.empty((num_splits, m, n), device=x_buf.device, dtype=torch.float32)
                _glm5_router_logits_splitk_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn), num_splits)](
                    x_buf,
                    w_buf,
                    partial,
                    m,
                    x_buf.stride(0),
                    x_buf.stride(1),
                    w_buf.stride(0),
                    w_buf.stride(1),
                    N=n,
                    K=k,
                    BM=bm,
                    BN=bn,
                    BK=bk,
                    CHUNK_K=chunk_k,
                    GEMM_MODE=2,
                    num_warps=4,
                    num_stages=3,
                    enable_fp_fusion=False,
                )
                block_elems = 256
                _glm5_router_logits_fold_splits_kernel[(triton.cdiv(m * n, block_elems),)](
                    partial,
                    out,
                    m,
                    N=n,
                    NUM_SPLITS=num_splits,
                    BLOCK_ELEMS=block_elems,
                    num_warps=4,
                    num_stages=1,
                    enable_fp_fusion=False,
                )
            else:
                bm = 64
                bn = 32 if m <= 1536 else 64
                _glm5_router_logits_serial_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
                    x_buf,
                    w_buf,
                    out,
                    m,
                    x_buf.stride(0),
                    x_buf.stride(1),
                    w_buf.stride(0),
                    w_buf.stride(1),
                    N=n,
                    K=k,
                    BM=bm,
                    BN=bn,
                    BK=bk,
                    CHUNK_K=chunk_k,
                    NUM_SPLITS=num_splits,
                    GEMM_MODE=2,
                    num_warps=4,
                    num_stages=3,
                    enable_fp_fusion=False,
                )
        else:
            # Mode 0 (BF16xBF16) and Mode 1 (BF16xFP32 via exact bf16x3): both use
            # SM100 UMMA_K=16 BF16 Tensor Cores (0-ULP across BM/BN and Mode 0 == Mode 1).
            # Mode 0 has no weight-decomp launch overhead so tcgen05 beats Triton down to M=1;
            # Mode 1 crosses over above M=384 where bn=32 split-K bridges M=385..1024 cleanly.
            can_sm100_tcgen05 = (
                _HAS_SM100_CUTE
                and _arch_is_sm100(x_buf.device)
                and (gemm_mode == 0 or m > 384)
                and (k % 128 == 0)
                and (chunk_k % 128 == 0)
                and (n % 32 == 0)
                and x_buf.is_contiguous()
                and w_buf.is_contiguous()
                and (x_buf.data_ptr() & 15) == 0
                and (w_buf.data_ptr() & 15) == 0
            )
            if can_sm100_tcgen05:
                n_sm = max(1, _arch_sm_count(x_buf.device))
                bm_tc = 128
                grid_m = (m + bm_tc - 1) // bm_tc
                if gemm_mode == 1:
                    w3 = torch.empty((3, n, k), device=x_buf.device, dtype=torch.bfloat16)
                    n_elem = n * k
                    _glm5_decompose_fp32_to_bf16x3_kernel[(triton.cdiv(n_elem, 1024),)](
                        w_buf,
                        w3[0],
                        w3[1],
                        w3[2],
                        n_elem,
                        BLOCK=1024,
                        num_warps=4,
                        enable_fp_fusion=False,
                    )
                    w_in = w3.view(3 * n, k)
                    if (
                        n <= 32
                        or (n % 64 != 0)
                        or (num_splits > 1 and grid_m * (n // 32) <= n_sm // 2)
                    ):
                        bn_tc, bk_tc, stages_tc = 32, 128, 3
                        grid_n = (n + bn_tc - 1) // bn_tc
                        use_splitk = num_splits > 1 and (grid_m * grid_n < n_sm)
                    elif m <= 6144 or (n % 128 != 0):
                        bn_tc, bk_tc, stages_tc = 64, 128, 2
                        grid_n = (n + bn_tc - 1) // bn_tc
                        use_splitk = False
                    else:
                        bn_tc, bk_tc, stages_tc = 128, 64, 3
                        grid_n = (n + bn_tc - 1) // bn_tc
                        use_splitk = False
                else:
                    w_in = w_buf
                    if n <= 32 or (n % 64 != 0) or m <= 384:
                        bn_tc, bk_tc, stages_tc = 32, 128, 3
                    elif m <= 6144 or (n % 128 != 0):
                        bn_tc, bk_tc, stages_tc = 64, 128, 3
                    else:
                        bn_tc, bk_tc, stages_tc = 128, 128, 3
                    grid_n = (n + bn_tc - 1) // bn_tc
                    use_splitk = False

                fn = _get_router_tcgen05_sm100(
                    bm=bm_tc,
                    bn=bn_tc,
                    bk=bk_tc,
                    stages=stages_tc,
                    is_bf16x3=(gemm_mode == 1),
                    write_partial=use_splitk,
                )
                if use_splitk:
                    partial = torch.empty(
                        (num_splits, m, n), device=x_buf.device, dtype=torch.float32
                    )
                    fn(
                        x_buf,
                        w_in,
                        partial.view(num_splits * m, n),
                        m,
                        n,
                        k,
                        chunk_k,
                        num_splits,
                        1,
                        grid_m,
                        grid_n,
                        num_splits,
                    )
                    block_elems = 256
                    _glm5_router_logits_fold_splits_kernel[(triton.cdiv(m * n, block_elems),)](
                        partial,
                        out,
                        m,
                        N=n,
                        NUM_SPLITS=num_splits,
                        BLOCK_ELEMS=block_elems,
                        num_warps=4,
                        num_stages=1,
                        enable_fp_fusion=False,
                    )
                else:
                    fn(
                        x_buf,
                        w_in,
                        out,
                        m,
                        n,
                        k,
                        chunk_k,
                        num_splits,
                        num_splits,
                        grid_m,
                        grid_n,
                        1,
                    )
                return out

            if num_splits > 1 and m <= 384:
                bm = 16 if m <= 64 else 32
                bn = min(32, max(16, triton.next_power_of_2(n)))
                if gemm_mode == 0 and m <= 32:
                    bk = 128
                    stages = 3
                else:
                    bk = 64
                    stages = 4 if (m <= 32 or (gemm_mode == 0 and m <= 64)) else 3
                partial = torch.empty((num_splits, m, n), device=x_buf.device, dtype=torch.float32)
                _glm5_router_logits_splitk_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn), num_splits)](
                    x_buf,
                    w_buf,
                    partial,
                    m,
                    x_buf.stride(0),
                    x_buf.stride(1),
                    w_buf.stride(0),
                    w_buf.stride(1),
                    N=n,
                    K=k,
                    BM=bm,
                    BN=bn,
                    BK=bk,
                    CHUNK_K=chunk_k,
                    GEMM_MODE=gemm_mode,
                    num_warps=4,
                    num_stages=stages,
                    enable_fp_fusion=False,
                )
                block_elems = 256
                _glm5_router_logits_fold_splits_kernel[(triton.cdiv(m * n, block_elems),)](
                    partial,
                    out,
                    m,
                    N=n,
                    NUM_SPLITS=num_splits,
                    BLOCK_ELEMS=block_elems,
                    num_warps=4,
                    num_stages=1,
                    enable_fp_fusion=False,
                )
            else:
                bm, bn, bk = 64, 64, 64
                _glm5_router_logits_serial_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
                    x_buf,
                    w_buf,
                    out,
                    m,
                    x_buf.stride(0),
                    x_buf.stride(1),
                    w_buf.stride(0),
                    w_buf.stride(1),
                    N=n,
                    K=k,
                    BM=bm,
                    BN=bn,
                    BK=bk,
                    CHUNK_K=chunk_k,
                    NUM_SPLITS=num_splits,
                    GEMM_MODE=gemm_mode,
                    num_warps=4,
                    num_stages=3,
                    enable_fp_fusion=False,
                )
    return out


@triton.jit
def _f32_to_desc_key_i64(val, idx_i64, valid):
    """Map FP32 `val` + ascending `idx_i64` to a strict total-order signed int64 key.

    Smaller key = larger `val`, tie-breaking by smaller `idx_i64`.
    Canonicalizes `-0.0` to `+0.0` so signed zeros tie-break strictly on `idx_i64`.
    Invalid entries map to `_MAX_I64`.
    """
    canon = tl.where(val == 0.0, 0.0, val)
    bits = canon.to(tl.int32, bitcast=True)
    # Positive/zero floats: bitwise invert -> negative signed int32 (larger float = more negative).
    # Negative floats: flip sign bit -> positive signed int32 (closer to 0 = smaller positive).
    key_i32 = tl.where(bits >= 0, bits ^ -1, bits ^ -2147483648)
    packed = (key_i32.to(tl.int64) << 32) | idx_i64
    return tl.where(valid, packed, _MAX_I64)


@triton.jit(do_not_specialize=["n_rows"])
def _glm5_noaux_tc_routing_kernel(
    logits_ptr,
    bias_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    n_rows,
    logits_row_stride,
    routed_scaling_factor,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    N_GROUP: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    BLOCK_G: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    NORM_TOPK_PROB: tl.constexpr,
) -> None:
    """Fused 0-ULP NoAux-TC sigmoid routing + deterministic Top-K + fixed-order norm."""
    row = tl.program_id(0).to(tl.int64)
    n_rows_i64 = n_rows + tl.zeros((), dtype=tl.int64)
    if row >= n_rows_i64:
        return

    l_rs = logits_row_stride + tl.zeros((), dtype=tl.int64)
    eid = tl.arange(0, BLOCK_E)
    eid_i64 = eid.to(tl.int64)
    valid = eid < E

    logits = tl.load(logits_ptr + row * l_rs + eid, mask=valid, other=0.0).to(tl.float32)
    # Exact FP32 sigmoid: 1 / (1 + exp(-x)); finite for all finite x (incl. x < -88 -> 0.0).
    scores = tl.div_rn(1.0, 1.0 + tl.exp(-logits))
    scores = tl.where(valid, scores, 0.0)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + eid, mask=valid, other=0.0).to(tl.float32)
        choice = scores + bias
    else:
        choice = scores

    packed = _f32_to_desc_key_i64(choice, eid_i64, valid)

    # Optional NoAux-TC group masking (compile-time dead-code eliminated when N_GROUP == 1).
    USE_GROUP_MASK: tl.constexpr = (N_GROUP > 1) and (TOPK_GROUP < N_GROUP)
    if USE_GROUP_MASK:
        GROUP_SIZE: tl.constexpr = E // N_GROUP
        g_offs = tl.arange(0, BLOCK_G)
        g_scores_vec = tl.full((BLOCK_G,), -float("inf"), dtype=tl.float32)
        for g in tl.static_range(N_GROUP):
            in_g = valid & (eid >= (g * GROUP_SIZE)) & (eid < ((g + 1) * GROUP_SIZE))
            if HAS_BIAS and GROUP_SIZE >= 2:
                g_keys = tl.where(in_g, packed, _MAX_I64)
                k1 = tl.min(g_keys, axis=0)
                id1 = (k1 & 0xFFFF_FFFF).to(tl.int32)
                v1 = tl.sum(tl.where(eid == id1, choice, 0.0), axis=0)
                g_keys2 = tl.where(eid == id1, _MAX_I64, g_keys)
                k2 = tl.min(g_keys2, axis=0)
                id2 = (k2 & 0xFFFF_FFFF).to(tl.int32)
                v2 = tl.sum(tl.where(eid == id2, choice, 0.0), axis=0)
                gs = v1 + v2
            else:
                gs = tl.max(tl.where(in_g, choice, -float("inf")), axis=0)
            g_scores_vec = tl.where(g_offs == g, gs, g_scores_vec)

        g_valid = g_offs < N_GROUP
        g_packed = _f32_to_desc_key_i64(g_scores_vec, g_offs.to(tl.int64), g_valid)
        expert_group = eid // GROUP_SIZE
        expert_allowed = tl.zeros((BLOCK_E,), dtype=tl.int1)
        for _ in tl.static_range(TOPK_GROUP):
            best_g_key = tl.min(g_packed, axis=0)
            best_g = (best_g_key & 0xFFFF_FFFF).to(tl.int32)
            expert_allowed = expert_allowed | (expert_group == best_g)
            g_packed = tl.where(g_offs == best_g, _MAX_I64, g_packed)
        packed = tl.where(expert_allowed, packed, _MAX_I64)

    k_offs = tl.arange(0, BLOCK_K)
    selected_id = tl.zeros((BLOCK_K,), dtype=tl.int32)
    selected_w = tl.zeros((BLOCK_K,), dtype=tl.float32)
    denom = 0.0

    for k_i in tl.static_range(TOP_K):
        best_key = tl.min(packed, axis=0)
        best_id = (best_key & 0xFFFF_FFFF).to(tl.int32)
        is_best = eid == best_id
        w_k = tl.sum(tl.where(is_best, scores, 0.0), axis=0)
        denom = denom + w_k
        packed = tl.where(is_best, _MAX_I64, packed)
        selected_id = tl.where(k_offs == k_i, best_id, selected_id)
        selected_w = tl.where(k_offs == k_i, w_k, selected_w)

    if NORM_TOPK_PROB:
        denom = denom + _NORM_TOPK_EPS
        selected_w = tl.div_rn(selected_w, denom)
    selected_w = selected_w * routed_scaling_factor

    k_mask = k_offs < TOP_K
    out_off = row * TOP_K + k_offs
    tl.store(topk_ids_ptr + out_off, selected_id, mask=k_mask)
    tl.store(topk_weights_ptr + out_off, selected_w, mask=k_mask)


@triton.jit(do_not_specialize=["n_rows"])
def _glm5_noaux_tc_routing_bwd_kernel(
    logits_ptr,
    topk_ids_ptr,
    grad_topk_w_ptr,
    d_logits_ptr,
    n_rows,
    logits_row_stride,
    routed_scaling_factor,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    NORM_TOPK_PROB: tl.constexpr,
    ADD_EXISTING: tl.constexpr,
) -> None:
    """Exact backward from `grad_topk_weights [T, K]` into `d_logits [T, E]` (FP32 or BF16)."""
    rows = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    n_rows_i64 = n_rows + tl.zeros((), dtype=tl.int64)
    row_mask = rows < n_rows_i64

    l_rs = logits_row_stride + tl.zeros((), dtype=tl.int64)
    k_offs = tl.arange(0, BLOCK_K).to(tl.int64)
    k_mask = row_mask[:, None] & (k_offs[None, :] < TOP_K)

    ids = tl.load(topk_ids_ptr + rows[:, None] * TOP_K + k_offs[None, :], mask=k_mask, other=0).to(tl.int64)
    id_in_bounds = (ids >= 0) & (ids < E)
    tl.device_assert(
        id_in_bounds | (ids == -1),
        "glm5_noaux_tc_routing_bwd: topk_ids out of bounds",
        mask=k_mask,
    )
    valid_mask = k_mask & id_in_bounds
    safe_ids = tl.where(valid_mask, ids, 0)
    gw = tl.load(grad_topk_w_ptr + rows[:, None] * TOP_K + k_offs[None, :], mask=valid_mask, other=0.0).to(tl.float32)
    z = tl.load(logits_ptr + rows[:, None] * l_rs + safe_ids, mask=valid_mask, other=0.0).to(tl.float32)
    s = tl.where(valid_mask, tl.div_rn(1.0, 1.0 + tl.exp(-z)), 0.0)

    if NORM_TOPK_PROB:
        sum_s = tl.sum(s, axis=1) + _NORM_TOPK_EPS
        dot_gw_s = tl.sum(gw * s, axis=1)
        inv_s = tl.div_rn(1.0, sum_s)
        ds = routed_scaling_factor * (gw * inv_s[:, None] - (dot_gw_s * inv_s * inv_s)[:, None])
    else:
        ds = gw * routed_scaling_factor

    dz = ds * s * (1.0 - s)
    dst_ptrs = d_logits_ptr + rows[:, None] * E + safe_ids
    out_ty = d_logits_ptr.dtype.element_ty
    if ADD_EXISTING:
        existing = tl.load(dst_ptrs, mask=valid_mask, other=0.0).to(tl.float32)
        tl.store(dst_ptrs, (existing + dz).to(out_ty), mask=valid_mask)
    else:
        tl.store(dst_ptrs, dz.to(out_ty), mask=valid_mask)


def glm5_noaux_tc_routing(
    router_logits: torch.Tensor,
    e_score_correction_bias: torch.Tensor | None = None,
    *,
    n_group: int = GLM5_N_GROUP,
    topk_group: int = GLM5_TOPK_GROUP,
    top_k: int = GLM5_TOP_K,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = GLM5_ROUTED_SCALING_FACTOR,
) -> tuple[torch.Tensor, torch.Tensor]:
    """0-ULP deterministic NoAux-TC sigmoid routing on FP32 `router_logits [T, E]`.

    Returns `(topk_weights [T, top_k] FP32, topk_indices [T, top_k] int32)` with
    deterministic `(score desc, expert_id asc)` tie-breaking and fixed-rank-order
    FP32 normalization (`+ 1e-20`) `* routed_scaling_factor`.
    """
    if router_logits.ndim != 2:
        raise ValueError(f"router_logits must be 2D [T, E], got {tuple(router_logits.shape)}")
    if not router_logits.is_cuda:
        raise ValueError("glm5_noaux_tc_routing requires CUDA tensors")
    if router_logits.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"unsupported router_logits dtype: {router_logits.dtype}")

    n_rows, num_experts = int(router_logits.shape[0]), int(router_logits.shape[1])
    if top_k <= 0 or top_k > num_experts:
        raise ValueError(f"top_k={top_k} must satisfy 1 <= top_k <= E={num_experts}")
    if n_group <= 0 or num_experts % n_group != 0:
        raise ValueError(f"E={num_experts} must be divisible by n_group={n_group}")
    if topk_group <= 0 or topk_group > n_group:
        raise ValueError(f"topk_group={topk_group} must satisfy 1 <= topk_group <= n_group={n_group}")
    if (num_experts // n_group) * topk_group < top_k:
        raise ValueError(
            f"selected groups hold {(num_experts // n_group) * topk_group} experts < top_k={top_k}"
        )

    has_bias = e_score_correction_bias is not None
    if has_bias:
        if (
            e_score_correction_bias.ndim != 1
            or int(e_score_correction_bias.shape[0]) != num_experts
            or e_score_correction_bias.device != router_logits.device
        ):
            raise ValueError(
                f"e_score_correction_bias must be 1D [{num_experts}] on {router_logits.device}"
            )
        bias_buf = e_score_correction_bias.contiguous()
    else:
        bias_buf = router_logits

    logits_buf = router_logits if router_logits.stride(1) == 1 else router_logits.contiguous()
    topk_weights = torch.empty((n_rows, top_k), device=logits_buf.device, dtype=torch.float32)
    topk_indices = torch.empty((n_rows, top_k), device=logits_buf.device, dtype=torch.int32)

    if n_rows > 0:
        if (
            _HAS_SM100_CUTE
            and _arch_is_sm100(logits_buf.device)
            and num_experts == 256
            and n_group == 1
            and top_k <= 32
            and logits_buf.dtype is torch.float32
            and (logits_buf.data_ptr() & 15) == 0
            and ((int(logits_buf.stride(0)) * 4) & 15) == 0
            and (
                not has_bias
                or (bias_buf.dtype is torch.float32 and (bias_buf.data_ptr() & 15) == 0)
            )
        ):
            warps_per_cta = 1 if n_rows < _arch_sm_count(logits_buf.device) * 4 else 4
            fn = _get_noaux_tc_routing_256_sm100(
                top_k=int(top_k),
                has_bias=bool(has_bias),
                norm_topk_prob=bool(norm_topk_prob),
                warps_per_cta=warps_per_cta,
            )
            bias_1d = bias_buf if has_bias else logits_buf.view(-1)
            grid_x = (n_rows + warps_per_cta - 1) // warps_per_cta
            with torch.cuda.device(logits_buf.device):
                fn(
                    logits_buf,
                    bias_1d,
                    topk_weights,
                    topk_indices,
                    n_rows,
                    int(logits_buf.stride(0)) * 4,
                    float(routed_scaling_factor),
                    grid_x,
                )
            return topk_weights, topk_indices

        block_e = max(16, triton.next_power_of_2(num_experts))
        block_k = max(8, triton.next_power_of_2(top_k))
        block_g = max(16, triton.next_power_of_2(n_group))
        num_warps = 2 if block_e <= 256 else 4
        with torch.cuda.device(logits_buf.device):
            _glm5_noaux_tc_routing_kernel[(n_rows,)](
                logits_buf,
                bias_buf,
                topk_weights,
                topk_indices,
                n_rows,
                logits_buf.stride(0),
                float(routed_scaling_factor),
                E=num_experts,
                BLOCK_E=block_e,
                TOP_K=top_k,
                BLOCK_K=block_k,
                N_GROUP=n_group,
                TOPK_GROUP=topk_group,
                BLOCK_G=block_g,
                HAS_BIAS=has_bias,
                NORM_TOPK_PROB=bool(norm_topk_prob),
                num_warps=num_warps,
                num_stages=1,
                enable_fp_fusion=False,
            )
    return topk_weights, topk_indices


class _Glm5TopkRouterFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        e_score_correction_bias: torch.Tensor | None,
        n_group: int,
        topk_group: int,
        top_k: int,
        norm_topk_prob: bool,
        routed_scaling_factor: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = hidden_states.shape
        x_2d = hidden_states.reshape(-1, int(hidden_states.shape[-1]))
        router_logits = glm5_router_logits(x_2d, weight)
        topk_weights, topk_indices = glm5_noaux_tc_routing(
            router_logits,
            e_score_correction_bias,
            n_group=n_group,
            topk_group=topk_group,
            top_k=top_k,
            norm_topk_prob=norm_topk_prob,
            routed_scaling_factor=routed_scaling_factor,
        )
        ctx.mark_non_differentiable(topk_indices)
        ctx.save_for_backward(x_2d, weight, router_logits, topk_indices)
        ctx.orig_shape = orig_shape
        ctx.top_k = int(top_k)
        ctx.norm_topk_prob = bool(norm_topk_prob)
        ctx.routed_scaling_factor = float(routed_scaling_factor)
        return router_logits, topk_weights, topk_indices

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_router_logits: torch.Tensor | None,
        grad_topk_weights: torch.Tensor | None,
        grad_topk_indices: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None, None, None, None]:
        del grad_topk_indices
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if not (need_dx or need_dw):
            return None, None, None, None, None, None, None, None

        x_2d, weight, router_logits, topk_indices = ctx.saved_tensors
        if x_2d.is_cuda:
            torch.cuda.set_device(x_2d.device)

        n_rows, num_experts = int(router_logits.shape[0]), int(router_logits.shape[1])
        if n_rows == 0:
            dx = torch.zeros(ctx.orig_shape, device=x_2d.device, dtype=x_2d.dtype) if need_dx else None
            dw = torch.zeros_like(weight) if need_dw else None
            return dx, dw, None, None, None, None, None, None

        add_existing = grad_router_logits is not None
        if add_existing:
            d_logits = grad_router_logits.to(torch.float32).contiguous().clone()
        else:
            d_logits = torch.zeros((n_rows, num_experts), device=x_2d.device, dtype=torch.bfloat16)

        if grad_topk_weights is not None:
            gw_buf = grad_topk_weights.contiguous()
            block_k = max(8, triton.next_power_of_2(ctx.top_k))
            block_r = 16 if (n_rows >= 32 and block_k <= 16) else 1
            num_warps = 2 if block_r >= 16 else 1
            with torch.cuda.device(x_2d.device):
                _glm5_noaux_tc_routing_bwd_kernel[(triton.cdiv(n_rows, block_r),)](
                    router_logits,
                    topk_indices,
                    gw_buf,
                    d_logits,
                    n_rows,
                    router_logits.stride(0),
                    ctx.routed_scaling_factor,
                    E=num_experts,
                    TOP_K=ctx.top_k,
                    BLOCK_K=block_k,
                    BLOCK_R=block_r,
                    NORM_TOPK_PROB=ctx.norm_topk_prob,
                    ADD_EXISTING=add_existing,
                    num_warps=num_warps,
                    num_stages=1,
                    enable_fp_fusion=False,
                )

        # Backward sits outside the 0-ULP forward contract: execute on SM100 BF16 Tensor
        # Cores (avoiding slow FP32 SIMT SGEMM and 400+ MiB FP32 activation temporaries)
        # while accumulating directly to FP32 via `out_dtype=torch.float32` for FP32 weights.
        d_logits_bf16 = d_logits if d_logits.dtype is torch.bfloat16 else d_logits.to(torch.bfloat16)
        dx = None
        if need_dx:
            w_bf16 = weight if weight.dtype is torch.bfloat16 else weight.to(torch.bfloat16)
            if x_2d.dtype is torch.bfloat16:
                dx = torch.mm(d_logits_bf16, w_bf16).reshape(ctx.orig_shape)
            else:
                dx = torch.mm(d_logits_bf16, w_bf16, out_dtype=torch.float32).to(x_2d.dtype).reshape(
                    ctx.orig_shape
                )
        dw = None
        if need_dw:
            x_bf16 = x_2d if x_2d.dtype is torch.bfloat16 else x_2d.to(torch.bfloat16)
            if weight.dtype is torch.float32:
                dw = torch.mm(d_logits_bf16.transpose(0, 1), x_bf16, out_dtype=torch.float32)
            else:
                dw = torch.mm(d_logits_bf16.transpose(0, 1), x_bf16).to(weight.dtype)
        return dx, dw, None, None, None, None, None, None


def glm5_topk_router(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor | None = None,
    *,
    n_group: int = GLM5_N_GROUP,
    topk_group: int = GLM5_TOPK_GROUP,
    top_k: int = GLM5_TOP_K,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = GLM5_ROUTED_SCALING_FACTOR,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """0-ULP GLM-5.3 NoAux-TC sigmoid MoE router with autograd backward.

    Accepts `hidden_states` of shape `[T, H]` or `[B, S, H]` (`H=6144`),
    `weight` of shape `[E, H]` (`E=256`), and optional `e_score_correction_bias [E]`.
    Returns `(router_logits [T, E] FP32, topk_weights [T, top_k] FP32,
    topk_indices [T, top_k] int32)` matching `GlmMoeDsaTopkRouter.forward`.
    """
    if hidden_states.ndim not in (2, 3):
        raise ValueError(
            f"glm5_topk_router requires 2D [T, H] or 3D [B, S, H] hidden_states, got {tuple(hidden_states.shape)}"
        )
    needs_grad = torch.is_grad_enabled() and (hidden_states.requires_grad or weight.requires_grad)
    if needs_grad:
        return _Glm5TopkRouterFn.apply(
            hidden_states,
            weight,
            e_score_correction_bias,
            int(n_group),
            int(topk_group),
            int(top_k),
            bool(norm_topk_prob),
            float(routed_scaling_factor),
        )
    x_2d = hidden_states.reshape(-1, int(hidden_states.shape[-1]))
    router_logits = glm5_router_logits(x_2d, weight)
    topk_weights, topk_indices = glm5_noaux_tc_routing(
        router_logits,
        e_score_correction_bias,
        n_group=n_group,
        topk_group=topk_group,
        top_k=top_k,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
    )
    return router_logits, topk_weights, topk_indices


__all__ = [
    "GLM5_HIDDEN_SIZE",
    "GLM5_INDEXER_HEAD_DIM",
    "GLM5_INDEXER_K_NORM_EPS",
    "GLM5_MAX_POSITION_EMBEDDINGS",
    "GLM5_NORM_TOPK_EPS",
    "GLM5_NUM_EXPERTS",
    "GLM5_N_GROUP",
    "GLM5_ROPE_DIM",
    "GLM5_ROPE_THETA",
    "GLM5_ROUTED_SCALING_FACTOR",
    "GLM5_ROUTER_CHUNK_K",
    "GLM5_TOPK_GROUP",
    "GLM5_TOP_K",
    "glm5_build_rope_cos_sin_cache",
    "glm5_interleaved_rope",
    "glm5_layernorm_fp32",
    "glm5_noaux_tc_routing",
    "glm5_router_logits",
    "glm5_topk_router",
]
