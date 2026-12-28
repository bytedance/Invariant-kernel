# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 0-ULP Dual Interleaved RoPE and VL-Aware ``sqrtsoftplus`` Top-6 Router for DeepSeek-V4.1.

Provides bitwise batch-invariant (``0-ULP``) forward kernels and exact autograd
backward VJPs for DeepSeek-V4.1-Flash (``deepseek-ai/DeepSeek-V4.1-Flash-1214``):

1. **Dual Interleaved RoPE** (``dsv41_build_rope_inv_freq``,
   ``dsv41_build_rope_cos_sin_cache``, ``dsv41_build_dual_rope_caches``,
   ``dsv41_interleaved_rope_forward``, ``dsv41_interleaved_rope``,
   ``dsv41_apply_trailing_rope``):
   - Strictly deterministic CPU-FP32 ``(freqs.cos(), freqs.sin())`` tables
     shared across vLLM rollout and VeOmni training (avoiding the 1-ULP
     ``torch.polar`` vs ``(cos, sin)`` discrepancy):
     - SWA layers (L0-1): ``rotary_dim=64``, ``rope_theta=10_000.0`` (no YaRN).
     - Compressed layers (L2-39): ``rotary_dim=64``,
       ``compress_rope_theta=160_000.0``, YaRN (``original_max_position_embeddings=65536``,
       ``factor=16.0``, ``beta_fast=32.0``, ``beta_slow=1.0``).
   - Zero-SMEM, 16B-vectorized SM100 CuTe kernel for ``D=64`` BF16 (supporting
     both multi-head ``q``/``o``/``index_q`` and single-head ``kv``/``index_k``)
     plus bit-identical Triton pow2/general fallback with 64-bit row addressing
     and bounds-checked ``positions``.
   - Supports BOTH ``inverse=False`` (forward rotation) and ``inverse=True``
     (conjugate rotation on attention outputs) with exact autograd backward
     (``inverse=not ctx.inverse``).

2. **VL-Aware ``sqrtsoftplus`` Top-6 MoE Router** (``dsv41_router_logits``,
   ``dsv41_noaux_tc_routing``, ``dsv41_topk_router`` + Pass-1 checkpoint cache):
   - Fixed-K-chunk (``CHUNK_K=640``, 8 splits for ``H=5120``) FP32 router
     logits GEMM with SM100 ``tcgen05`` (Mode 0 BF16xBF16 and Mode 1 BF16xFP32
     via lossless ``bf16x3``) and bit-identical Triton split-K/serial fallback
     (Modes 0/1/2), plus optional ``gate_temp != 1.0`` scaling.
   - Libdevice-free, exact IEEE-754 FP32 ``sqrt(softplus(z))`` (``threshold=20.0``,
     split-exponent Cody-Waite ``expf``, degree-7 ``log1p`` for ``z <= -2.0``,
     exact ``nv_logf(1 + exp(z))`` for ``-2.0 < z <= 20.0``, and ``sqrt.rn.f32``)
     ensuring ``0-ULP`` parity between SM100 CuTe and Triton across all inputs
     including extreme negatives (``z <= -104`` -> ``0.0``, zero NaN in backward).
   - Zero-SMEM, 1-warp-per-row SM100 CuTe Top-6 routing for ``E=384``
     (12 experts/lane = 3 coalesced 16B loads/lane, warp-uniform ``image_mask``
     selection between ``bias`` and ``bias_vl``, ascending expert-id tie-break,
     strict rank-order FP32 sum ``+ 1e-20``, ``* 1.5``), plus bit-identical
     Triton fallback for arbitrary ``(E, K)``.
   - Exact autograd backward (NaN-free for ``z <= -104``), ``0-ULP``
     ``fixed_topk_indices`` Pass-2 recompute, and weak-keyed Pass-1 ``uint16``
     checkpoint cache helpers.

Acyclic boundary: imports strictly from ``invariant_kernel.kernels.common``
(public symbols only, zero private ``_`` imports, zero sibling model imports,
zero non-I/O env knobs).
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import threading
from typing import Any
import weakref

import torch
import triton
import triton.language as tl

from ..common.arch import is_sm100 as _arch_is_sm100
from ..common.arch import sm_count as _arch_sm_count
from ..common.checkpoint_frame import active_checkpoint_frame
from ..common.cute_aot_cache import load_or_compile_cute_aot
from ..common.dummy_buf import get_dummy_out_buf
from ..common.linear.fp32_splitk import (
    decompose_fp32_to_bf16x3_kernel,
    fp32_serial_linear_kernel,
    fp32_splitk_fold_splits_kernel,
    fp32_splitk_linear_kernel,
)
from ..common.triton_ptx_math import tl_fma_rn, tl_mul_rn, tl_nv_logf

try:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Boolean, Float32, Int32, Int64, Uint8
    from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
    import cutlass.pipeline as pipeline
    import cutlass.utils.blackwell_helpers as sm100_utils
    from quack import copy_utils
    from quack.pipeline import PipelineTmaUmma, PipelineUmmaAsync

    from ..common import cute_ptx_math as _ptx_math
    from ..common import cute_ptx_mem as _ptx_mem
    from ..common.cute_ptx_math import (
        add_rn,
        bitcast_i32_to_f32,
        div_rn_f32,
        f32_to_desc_i64,
        fma_rn,
        max_f32,
        min_f32,
        mul_rn,
        nv_logf,
        pack_bf16x2,
        shfl_bfly_s64,
        shfl_idx_f32,
        sqrt_rn_f32,
        sub_rn,
        unpack_bf16x2,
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

# Official DeepSeek-V4.1-Flash-1214 architecture constants.
DSV41_ROPE_DIM: int = 64
DSV41_SWA_ROPE_THETA: float = 10_000.0
DSV41_COMPRESS_ROPE_THETA: float = 160_000.0
DSV41_YARN_ORIGINAL_MAX_POS: int = 65_536
DSV41_YARN_FACTOR: float = 16.0
DSV41_YARN_BETA_FAST: float = 32.0
DSV41_YARN_BETA_SLOW: float = 1.0
DSV41_MAX_POSITION_EMBEDDINGS: int = 1_048_576

DSV41_HIDDEN_SIZE: int = 5120
DSV41_NUM_EXPERTS: int = 384
DSV41_TOP_K: int = 6
DSV41_ROUTED_SCALING_FACTOR: float = 1.5
DSV41_GATE_TEMP: float = 1.0
DSV41_NORM_TOPK_EPS: float = 1e-20

# Frozen K-chunk size for fixed-order router logits reduction (5120 = 8 * 640, 640 % 128 == 0).
DSV41_ROUTER_CHUNK_K: int = 640

# Frozen FP32 constants for libdevice-free 0-ULP sqrtsoftplus (shared between CuTe & Triton).
_SP_LOG2E: float = 1.4426950408889634
_SP_LN2_HI: float = 0.693145751953125
_SP_LN2_LO: float = 1.428606765330187e-6
_SP_ROUND_MAGIC: float = 12582912.0  # 1.5 * 2**23 (exact IEEE-754 RN integer rounding)
_SP_EXP_C7: float = 1.0 / 5040.0
_SP_EXP_C6: float = 1.0 / 720.0
_SP_EXP_C5: float = 1.0 / 120.0
_SP_EXP_C4: float = 1.0 / 24.0
_SP_EXP_C3: float = 1.0 / 6.0
_SP_EXP_C2: float = 0.5
_SP_LOG1P_C7: float = 1.0 / 7.0
_SP_LOG1P_C6: float = -1.0 / 6.0
_SP_LOG1P_C5: float = 1.0 / 5.0
_SP_LOG1P_C4: float = -1.0 / 4.0
_SP_LOG1P_C3: float = 1.0 / 3.0
_SP_LOG1P_C2: float = -0.5
_SP_MIN_EXP_Z: float = -104.0
_SP_LOG1P_CUTOFF: float = -2.0
_SP_LINEAR_THRESHOLD: float = 20.0

_MAX_I64: tl.constexpr = tl.constexpr(0x7FFF_FFFF_FFFF_FFFF)
_NORM_TOPK_EPS: tl.constexpr = tl.constexpr(DSV41_NORM_TOPK_EPS)

_COMPILED_CACHE_LOCK = threading.Lock()
_COMPILED_CACHE: dict[tuple[Any, ...], Any] = {}


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


# ============================================================================
# SM100 CuTe DSL AOT Kernels (Interleaved RoPE D=64, tcgen05 Router GEMM,
# and Zero-SMEM 1-Warp-Per-Row VL-Aware sqrtsoftplus Routing for E=384)
# ============================================================================

if _HAS_SM100_CUTE:

    @cute.jit
    def _dsv41_cute_expf_clamped(z: Float32) -> Float32:
        """Exact libdevice-free Cody-Waite FP32 ``exp(z)`` for ``z <= 20.0`` (0-ULP vs Triton)."""
        z_c = max_f32(min_f32(z, Float32(_SP_LINEAR_THRESHOLD)), Float32(_SP_MIN_EXP_Z))
        magic = Float32(_SP_ROUND_MAGIC)
        kf = sub_rn(add_rn(mul_rn(z_c, Float32(_SP_LOG2E)), magic), magic)
        ki = Int32(kf)
        neg_kf = -kf
        r = fma_rn(neg_kf, Float32(_SP_LN2_LO), fma_rn(neg_kf, Float32(_SP_LN2_HI), z_c))
        one = Float32(1.0)
        p = fma_rn(Float32(_SP_EXP_C7), r, Float32(_SP_EXP_C6))
        p = fma_rn(p, r, Float32(_SP_EXP_C5))
        p = fma_rn(p, r, Float32(_SP_EXP_C4))
        p = fma_rn(p, r, Float32(_SP_EXP_C3))
        p = fma_rn(p, r, Float32(_SP_EXP_C2))
        p = fma_rn(p, r, one)
        p = fma_rn(p, r, one)
        k1 = ki >> Int32(1)
        k2 = ki - k1
        s1 = bitcast_i32_to_f32((k1 + Int32(127)) << Int32(23))
        s2 = bitcast_i32_to_f32((k2 + Int32(127)) << Int32(23))
        e = mul_rn(mul_rn(p, s1), s2)
        return Float32(0.0) if z < Float32(_SP_MIN_EXP_Z) else e

    @cute.jit
    def _dsv41_cute_sqrtsoftplus(z: Float32) -> Float32:
        """Exact libdevice-free FP32 ``sqrt(softplus(z))`` (0-ULP vs Triton)."""
        sp = Float32(0.0)
        if z > Float32(_SP_LINEAR_THRESHOLD):
            sp = z
        elif z <= Float32(_SP_LOG1P_CUTOFF):
            e = _dsv41_cute_expf_clamped(z)
            q = fma_rn(Float32(_SP_LOG1P_C7), e, Float32(_SP_LOG1P_C6))
            q = fma_rn(q, e, Float32(_SP_LOG1P_C5))
            q = fma_rn(q, e, Float32(_SP_LOG1P_C4))
            q = fma_rn(q, e, Float32(_SP_LOG1P_C3))
            q = fma_rn(q, e, Float32(_SP_LOG1P_C2))
            q = fma_rn(q, e, Float32(1.0))
            sp = mul_rn(e, q)
        else:
            e = _dsv41_cute_expf_clamped(z)
            sp = nv_logf(add_rn(Float32(1.0), e))
        return sqrt_rn_f32(sp)

    class _Dsv41InterleavedRopeD64Sm100:
        """Zero-SMEM, zero-barrier 16B-vectorized SM100 interleaved RoPE for D=64 BF16.

        - ``single_head=False``: 1 CTA per token (128 threads = 16 heads/step x 8 threads/head);
          loads ``(pos, cos[4], sin[4])`` once per token and reuses across all ``H`` heads.
        - ``single_head=True``: 1 CTA per 16 tokens (128 threads = 16 tokens x 8 threads/token)
          for ``H == 1`` tensors such as ``kv [T, 64]`` and ``index_k [T_comp, 64]``.
        Both emit identical non-FMA ``mul.rn``/``sub.rn``/``add.rn`` PTX (``0-ULP`` vs Triton).
        """

        def __init__(self, *, inverse: bool = False, single_head: bool = False):
            self.inverse = bool(inverse)
            self.single_head = bool(single_head)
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
            lane_d = tidx & Int32(7)
            slot = tidx >> Int32(3)
            d_byte_off = Int64(lane_d * Int32(16))

            if cutlass.const_expr(self.single_head):
                tok = Int64(bidx) * Int64(16) + Int64(slot)
                if tok < Int64(num_tokens):
                    pos = Int64(mPos[tok * pos_st])
                    c_row = mCache.iterator.toint() + pos * cache_st_bytes
                    c0, c1, c2, c3 = ld_global_v4_f32(c_row + d_byte_off)
                    s0, s1, s2, s3 = ld_global_v4_f32(c_row + Int64(128) + d_byte_off)
                    if cutlass.const_expr(self.inverse):
                        s0 = -s0
                        s1 = -s1
                        s2 = -s2
                        s3 = -s3
                    u0, u1, u2, u3 = ld_global_v4_u32(
                        mX.iterator.toint() + tok * x_st_bytes + d_byte_off
                    )
                    a0, b0 = unpack_bf16x2(u0)
                    a1, b1 = unpack_bf16x2(u1)
                    a2, b2 = unpack_bf16x2(u2)
                    a3, b3 = unpack_bf16x2(u3)
                    o0 = pack_bf16x2(
                        sub_rn(mul_rn(a0, c0), mul_rn(b0, s0)),
                        add_rn(mul_rn(b0, c0), mul_rn(a0, s0)),
                    )
                    o1 = pack_bf16x2(
                        sub_rn(mul_rn(a1, c1), mul_rn(b1, s1)),
                        add_rn(mul_rn(b1, c1), mul_rn(a1, s1)),
                    )
                    o2 = pack_bf16x2(
                        sub_rn(mul_rn(a2, c2), mul_rn(b2, s2)),
                        add_rn(mul_rn(b2, c2), mul_rn(a2, s2)),
                    )
                    o3 = pack_bf16x2(
                        sub_rn(mul_rn(a3, c3), mul_rn(b3, s3)),
                        add_rn(mul_rn(b3, c3), mul_rn(a3, s3)),
                    )
                    st_global_cs_v4_u32(
                        mOut.iterator.toint() + tok * out_st_bytes + d_byte_off,
                        o0,
                        o1,
                        o2,
                        o3,
                    )
            else:
                tok = Int64(bidx)
                if tok < Int64(num_tokens):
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
                    h = slot
                    while h < num_heads:
                        u0, u1, u2, u3 = ld_global_v4_u32(x_tok + Int64(h) * x_sh_bytes)
                        a0, b0 = unpack_bf16x2(u0)
                        a1, b1 = unpack_bf16x2(u1)
                        a2, b2 = unpack_bf16x2(u2)
                        a3, b3 = unpack_bf16x2(u3)
                        o0 = pack_bf16x2(
                            sub_rn(mul_rn(a0, c0), mul_rn(b0, s0)),
                            add_rn(mul_rn(b0, c0), mul_rn(a0, s0)),
                        )
                        o1 = pack_bf16x2(
                            sub_rn(mul_rn(a1, c1), mul_rn(b1, s1)),
                            add_rn(mul_rn(b1, c1), mul_rn(a1, s1)),
                        )
                        o2 = pack_bf16x2(
                            sub_rn(mul_rn(a2, c2), mul_rn(b2, s2)),
                            add_rn(mul_rn(b2, c2), mul_rn(a2, s2)),
                        )
                        o3 = pack_bf16x2(
                            sub_rn(mul_rn(a3, c3), mul_rn(b3, s3)),
                            add_rn(mul_rn(b3, c3), mul_rn(a3, s3)),
                        )
                        st_global_cs_v4_u32(o_tok + Int64(h) * out_sh_bytes, o0, o1, o2, o3)
                        h = h + Int32(16)

    _cutlass_mem = getattr(cutlass, "memory", cutlass.utils)
    _SmemAllocator = getattr(_cutlass_mem, "SmemAllocator", cutlass.utils.SmemAllocator)
    _TmemAllocator = getattr(_cutlass_mem, "TmemAllocator", cutlass.utils.TmemAllocator)
    _get_num_tmem_alloc_cols = getattr(
        _cutlass_mem, "get_num_tmem_alloc_cols", cutlass.utils.get_num_tmem_alloc_cols
    )

    class _Dsv41RouterTcgen05Sm100:
        """SM100 tcgen05 fixed-chunk router logits GEMM (``CHUNK_K=640``, 0-ULP vs Triton).

        Supports Mode 0 (``BF16 x BF16``) and Mode 1 (``BF16 x FP32`` via lossless
        ``bf16x3`` ``[3*N, K]`` BF16 weights) with optional ``grid_z=NUM_SPLITS``
        split-K folded strictly ascending ``0..S-1``.
        """

        def __init__(
            self,
            bm: int = 128,
            bn: int = 128,
            bk: int = 128,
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
            num_tmem_cols = _get_num_tmem_alloc_cols(tCtAcc_fake)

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

            smem = _SmemAllocator()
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
            tmem = _TmemAllocator(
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
                            s_val = add_rn(add_rn(r0[j], r1[j]), r2[j])
                            rTot[j] = add_rn(rTot[j], s_val)
                    else:
                        st = acc_cons.index
                        cute.copy(tiled_t2r, tTR_tAcc[None, None, None, 0, wg_id, st], r0)
                        cute.arch.fence_view_async_tmem_load()
                        acc_pipe.consumer_release(acc_cons)
                        acc_cons.advance()
                        for j in cutlass.range(sub_bn, unroll_full=True):
                            rTot[j] = add_rn(rTot[j], r0[j])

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

    class _Dsv41NoauxTcRouting384Sm100:
        """Zero-SMEM, zero-barrier 1-warp-per-row ``sqrtsoftplus`` Top-K routing for ``E=384``.

        384 experts = 32 lanes x 12 experts/lane (3 coalesced 16B ``v4.f32`` loads per lane).
        Warp-uniform ``image_mask`` selects between ``bias`` and ``bias_vl`` without extra HBM
        traffic or divergence. Bit-identical (``0-ULP``) to ``_dsv41_noaux_tc_routing_kernel``.
        """

        def __init__(
            self,
            top_k: int = DSV41_TOP_K,
            has_bias: bool = True,
            has_bias_vl: bool = False,
            norm_topk_prob: bool = True,
            warps_per_cta: int = 4,
        ):
            self.top_k = int(top_k)
            self.has_bias = bool(has_bias)
            self.has_bias_vl = bool(has_bias_vl)
            self.norm_topk_prob = bool(norm_topk_prob)
            self.warps_per_cta = int(warps_per_cta)
            self.threads = self.warps_per_cta * 32

        @cute.jit
        def __call__(
            self,
            mLogits: cute.Tensor,
            mBias: cute.Tensor,
            mBiasVl: cute.Tensor,
            mImgMask: cute.Tensor,
            mOutW: cute.Tensor,
            mOutI: cute.Tensor,
            n_rows: Int32,
            logits_rs_bytes: Int64,
            scale: Float32,
            grid_x: Int32,
            stream,
        ):
            self.kernel(
                mLogits,
                mBias,
                mBiasVl,
                mImgMask,
                mOutW,
                mOutI,
                n_rows,
                logits_rs_bytes,
                scale,
            ).launch(grid=(grid_x, 1, 1), block=(self.threads, 1, 1), stream=stream)

        @cute.kernel
        def kernel(
            self,
            mLogits,
            mBias,
            mBiasVl,
            mImgMask,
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
                e2 = Int32(256) + e0
                z0, z1, z2, z3 = ld_global_v4_f32(l_row + Int64(e0 * Int32(4)))
                z4, z5, z6, z7 = ld_global_v4_f32(l_row + Int64(e1 * Int32(4)))
                z8, z9, z10, z11 = ld_global_v4_f32(l_row + Int64(e2 * Int32(4)))

                s0 = _dsv41_cute_sqrtsoftplus(z0)
                s1 = _dsv41_cute_sqrtsoftplus(z1)
                s2 = _dsv41_cute_sqrtsoftplus(z2)
                s3 = _dsv41_cute_sqrtsoftplus(z3)
                s4 = _dsv41_cute_sqrtsoftplus(z4)
                s5 = _dsv41_cute_sqrtsoftplus(z5)
                s6 = _dsv41_cute_sqrtsoftplus(z6)
                s7 = _dsv41_cute_sqrtsoftplus(z7)
                s8 = _dsv41_cute_sqrtsoftplus(z8)
                s9 = _dsv41_cute_sqrtsoftplus(z9)
                s10 = _dsv41_cute_sqrtsoftplus(z10)
                s11 = _dsv41_cute_sqrtsoftplus(z11)

                c0, c1, c2, c3 = s0, s1, s2, s3
                c4, c5, c6, c7 = s4, s5, s6, s7
                c8, c9, c10, c11 = s8, s9, s10, s11

                if cutlass.const_expr(self.has_bias_vl):
                    is_img = Int32(mImgMask[row]) != Int32(0)
                    if is_img:
                        b_base = mBiasVl.iterator.toint()
                        b0, b1, b2, b3 = ld_global_v4_f32(b_base + Int64(e0 * Int32(4)))
                        b4, b5, b6, b7 = ld_global_v4_f32(b_base + Int64(e1 * Int32(4)))
                        b8, b9, b10, b11 = ld_global_v4_f32(b_base + Int64(e2 * Int32(4)))
                        c0, c1, c2, c3 = add_rn(s0, b0), add_rn(s1, b1), add_rn(s2, b2), add_rn(s3, b3)
                        c4, c5, c6, c7 = add_rn(s4, b4), add_rn(s5, b5), add_rn(s6, b6), add_rn(s7, b7)
                        c8, c9, c10, c11 = (
                            add_rn(s8, b8),
                            add_rn(s9, b9),
                            add_rn(s10, b10),
                            add_rn(s11, b11),
                        )
                    elif cutlass.const_expr(self.has_bias):
                        b_base = mBias.iterator.toint()
                        b0, b1, b2, b3 = ld_global_v4_f32(b_base + Int64(e0 * Int32(4)))
                        b4, b5, b6, b7 = ld_global_v4_f32(b_base + Int64(e1 * Int32(4)))
                        b8, b9, b10, b11 = ld_global_v4_f32(b_base + Int64(e2 * Int32(4)))
                        c0, c1, c2, c3 = add_rn(s0, b0), add_rn(s1, b1), add_rn(s2, b2), add_rn(s3, b3)
                        c4, c5, c6, c7 = add_rn(s4, b4), add_rn(s5, b5), add_rn(s6, b6), add_rn(s7, b7)
                        c8, c9, c10, c11 = (
                            add_rn(s8, b8),
                            add_rn(s9, b9),
                            add_rn(s10, b10),
                            add_rn(s11, b11),
                        )
                elif cutlass.const_expr(self.has_bias):
                    b_base = mBias.iterator.toint()
                    b0, b1, b2, b3 = ld_global_v4_f32(b_base + Int64(e0 * Int32(4)))
                    b4, b5, b6, b7 = ld_global_v4_f32(b_base + Int64(e1 * Int32(4)))
                    b8, b9, b10, b11 = ld_global_v4_f32(b_base + Int64(e2 * Int32(4)))
                    c0, c1, c2, c3 = add_rn(s0, b0), add_rn(s1, b1), add_rn(s2, b2), add_rn(s3, b3)
                    c4, c5, c6, c7 = add_rn(s4, b4), add_rn(s5, b5), add_rn(s6, b6), add_rn(s7, b7)
                    c8, c9, c10, c11 = (
                        add_rn(s8, b8),
                        add_rn(s9, b9),
                        add_rn(s10, b10),
                        add_rn(s11, b11),
                    )

                k0 = f32_to_desc_i64(c0, e0)
                k1 = f32_to_desc_i64(c1, e0 + Int32(1))
                k2 = f32_to_desc_i64(c2, e0 + Int32(2))
                k3 = f32_to_desc_i64(c3, e0 + Int32(3))
                k4 = f32_to_desc_i64(c4, e1)
                k5 = f32_to_desc_i64(c5, e1 + Int32(1))
                k6 = f32_to_desc_i64(c6, e1 + Int32(2))
                k7 = f32_to_desc_i64(c7, e1 + Int32(3))
                k8 = f32_to_desc_i64(c8, e2)
                k9 = f32_to_desc_i64(c9, e2 + Int32(1))
                k10 = f32_to_desc_i64(c10, e2 + Int32(2))
                k11 = f32_to_desc_i64(c11, e2 + Int32(3))

                m01 = k0 if k0 < k1 else k1
                m23 = k2 if k2 < k3 else k3
                m45 = k4 if k4 < k5 else k5
                m67 = k6 if k6 < k7 else k7
                m89 = k8 if k8 < k9 else k9
                m1011 = k10 if k10 < k11 else k11
                m03 = m01 if m01 < m23 else m23
                m47 = m45 if m45 < m67 else m67
                m811 = m89 if m89 < m1011 else m1011
                m07 = m03 if m03 < m47 else m47
                lane_best = m07 if m07 < m811 else m811

                max_i64 = Int64(0x7FFF_FFFF_FFFF_FFFF)
                denom = Float32(0.0)
                my_out_id = Int32(0)
                my_out_w = Float32(0.0)

                for k_i in cutlass.range_constexpr(self.top_k):
                    best = lane_best
                    for off in cutlass.range_constexpr(5):
                        other = shfl_bfly_s64(best, Int32(16 >> off))
                        if other < best:
                            best = other
                    win_id = Int32(best & Int64(0xFFFF_FFFF))
                    chunk = win_id >> Int32(7)
                    owner_lane = (win_id & Int32(127)) >> Int32(2)
                    win_s_local = Float32(0.0)
                    if lane == owner_lane:
                        slot = chunk * Int32(4) + (win_id & Int32(3))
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
                        elif slot == Int32(7):
                            win_s_local = s7
                            k7 = max_i64
                        elif slot == Int32(8):
                            win_s_local = s8
                            k8 = max_i64
                        elif slot == Int32(9):
                            win_s_local = s9
                            k9 = max_i64
                        elif slot == Int32(10):
                            win_s_local = s10
                            k10 = max_i64
                        else:
                            win_s_local = s11
                            k11 = max_i64
                        if cutlass.const_expr(k_i + 1 < self.top_k):
                            n01 = k0 if k0 < k1 else k1
                            n23 = k2 if k2 < k3 else k3
                            n45 = k4 if k4 < k5 else k5
                            n67 = k6 if k6 < k7 else k7
                            n89 = k8 if k8 < k9 else k9
                            n1011 = k10 if k10 < k11 else k11
                            n03 = n01 if n01 < n23 else n23
                            n47 = n45 if n45 < n67 else n67
                            n811 = n89 if n89 < n1011 else n1011
                            n07 = n03 if n03 < n47 else n47
                            lane_best = n07 if n07 < n811 else n811
                    win_s = shfl_idx_f32(win_s_local, owner_lane)
                    denom = add_rn(denom, win_s)
                    if lane == Int32(k_i):
                        my_out_id = win_id
                        my_out_w = win_s

                if lane < Int32(self.top_k):
                    if cutlass.const_expr(self.norm_topk_prob):
                        denom = add_rn(denom, Float32(DSV41_NORM_TOPK_EPS))
                        my_out_w = div_rn_f32(my_out_w, denom)
                    my_out_w = mul_rn(my_out_w, scale)
                    mOutI[row, Int64(lane)] = my_out_id
                    mOutW[row, Int64(lane)] = my_out_w


def _get_interleaved_rope_d64_sm100(
    *, inverse: bool, pos_is_i64: bool, single_head: bool
) -> Any:
    key = ("dsv41_rope_d64_sm100_v1", bool(inverse), bool(pos_is_i64), bool(single_head))
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    with _COMPILED_CACHE_LOCK:
        cached = _COMPILED_CACHE.get(key)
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
                _Dsv41InterleavedRopeD64Sm100(inverse=inverse, single_head=single_head),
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
        _COMPILED_CACHE[key] = fn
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
        "dsv41_router_tcgen05_sm100_v1",
        int(bm),
        int(bn),
        int(bk),
        int(stages),
        bool(is_bf16x3),
        bool(write_partial),
    )
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    with _COMPILED_CACHE_LOCK:
        cached = _COMPILED_CACHE.get(key)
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
                _Dsv41RouterTcgen05Sm100(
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
                Int32(DSV41_ROUTER_CHUNK_K),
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
        _COMPILED_CACHE[key] = fn
        return fn


def _get_noaux_tc_routing_384_sm100(
    *,
    top_k: int,
    has_bias: bool,
    has_bias_vl: bool,
    norm_topk_prob: bool,
    warps_per_cta: int,
) -> Any:
    key = (
        "dsv41_noaux_tc_routing_384_sm100_v1",
        int(top_k),
        bool(has_bias),
        bool(has_bias_vl),
        bool(norm_topk_prob),
        int(warps_per_cta),
    )
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    with _COMPILED_CACHE_LOCK:
        cached = _COMPILED_CACHE.get(key)
        if cached is not None:
            return cached

        def _build():
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            fl = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), 384),
                (cute.sym_int64(), 1),
                assumed_align=16,
            )
            fb = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(),),
                (1,),
                assumed_align=16,
            )
            fbv = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(),),
                (1,),
                assumed_align=16,
            )
            fm = cute.runtime.make_fake_tensor(
                Uint8,
                (cute.sym_int64(),),
                (1,),
                assumed_align=1,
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
                _Dsv41NoauxTcRouting384Sm100(
                    top_k=top_k,
                    has_bias=has_bias,
                    has_bias_vl=has_bias_vl,
                    norm_topk_prob=norm_topk_prob,
                    warps_per_cta=warps_per_cta,
                ),
                fl,
                fb,
                fbv,
                fm,
                fow,
                foi,
                Int32(0),
                Int64(1536),
                Float32(DSV41_ROUTED_SCALING_FACTOR),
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
        _COMPILED_CACHE[key] = fn
        return fn


# ============================================================================
# 1. 0-ULP Dual Interleaved RoPE (CPU-FP32 Tables + SM100 CuTe / Triton)
# ============================================================================


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "max_pos",
    ]
)
def _dsv41_interleaved_rope_pow2_kernel(
    x_ptr,
    out_ptr,
    positions_ptr,
    cache_ptr,
    num_tokens,
    heads,
    max_pos,
    x_stride_t,
    x_stride_h,
    out_stride_t,
    out_stride_h,
    pos_stride,
    cache_row_stride,
    NOPE_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    COPY_BLOCK: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    INVERSE: tl.constexpr,
    CONTIGUOUS_X: tl.constexpr,
    CONTIGUOUS_OUT: tl.constexpr,
) -> None:
    """Single-pass 0-ULP interleaved RoPE for power-of-two ``ROTARY_DIM`` with optional NoPE prefix copy.

    When ``NOPE_DIM == 0``, compiles to a pure rotary kernel with zero copy overhead.
    When ``CONTIGUOUS_X`` / ``CONTIGUOUS_OUT`` is ``True``, addresses rows via the compile-time
    constant ``TOTAL_DIM = NOPE_DIM + ROTARY_DIM`` so Triton preserves 16B vectorization while
    keeping dynamic strides unspecialized (zero stride-driven recompilations).
    """
    row = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    tokens_i64 = num_tokens + tl.zeros((), dtype=tl.int64)
    heads_i64 = heads + tl.zeros((), dtype=tl.int64)
    max_pos_i64 = max_pos + tl.zeros((), dtype=tl.int64)
    total_rows = tokens_i64 * heads_i64
    valid_row = row < total_rows

    tok = row // heads_i64
    TOTAL_DIM: tl.constexpr = NOPE_DIM + ROTARY_DIM

    if CONTIGUOUS_X:
        x_base = x_ptr + row[:, None] * TOTAL_DIM
    else:
        head_x = row % heads_i64
        x_st = x_stride_t + tl.zeros((), dtype=tl.int64)
        x_sh = x_stride_h + tl.zeros((), dtype=tl.int64)
        x_base = x_ptr + tok[:, None] * x_st + head_x[:, None] * x_sh

    if CONTIGUOUS_OUT:
        o_base = out_ptr + row[:, None] * TOTAL_DIM
    else:
        head_o = row % heads_i64
        o_st = out_stride_t + tl.zeros((), dtype=tl.int64)
        o_sh = out_stride_h + tl.zeros((), dtype=tl.int64)
        o_base = out_ptr + tok[:, None] * o_st + head_o[:, None] * o_sh

    p_st = pos_stride + tl.zeros((), dtype=tl.int64)
    c_st = cache_row_stride + tl.zeros((), dtype=tl.int64)

    # 1. Optional NoPE prefix copy [0, NOPE_DIM) (compiled away when NOPE_DIM == 0).
    if NOPE_DIM > 0:
        c_offs = tl.arange(0, COPY_BLOCK).to(tl.int64)
        for start in tl.static_range(0, NOPE_DIM, COPY_BLOCK):
            d_idx = start + c_offs
            d_mask = valid_row[:, None] & (d_idx[None, :] < NOPE_DIM)
            vals = tl.load(x_base + d_idx[None, :], mask=d_mask)
            tl.store(o_base + d_idx[None, :], vals, mask=d_mask)

    # 2. Exact 0-ULP non-FMA FP32 interleaved RoPE on [NOPE_DIM, NOPE_DIM + ROTARY_DIM).
    pos = tl.load(positions_ptr + tok * p_st, mask=valid_row, other=0).to(tl.int64)
    pos_ok = (pos >= 0) & (pos < max_pos_i64)
    tl.device_assert(pos_ok, "dsv41_interleaved_rope: position out of bounds", mask=valid_row)
    safe_pos = tl.where(valid_row & pos_ok, pos, 0)

    r_cols = tl.arange(0, ROTARY_DIM).to(tl.int64)
    half_cols = tl.arange(0, HALF_DIM).to(tl.int64)

    x_val = tl.load(
        x_base + (NOPE_DIM + r_cols[None, :]), mask=valid_row[:, None], other=0.0
    ).to(tl.float32)
    x0, x1 = tl.split(tl.reshape(x_val, (BLOCK_ROWS, HALF_DIM, 2)))

    c_base = cache_ptr + safe_pos[:, None] * c_st
    cos = tl.load(c_base + half_cols[None, :], mask=valid_row[:, None], other=1.0).to(tl.float32)
    sin = tl.load(c_base + HALF_DIM + half_cols[None, :], mask=valid_row[:, None], other=0.0).to(
        tl.float32
    )
    if INVERSE:
        sin = -sin

    y0 = x0 * cos - x1 * sin
    y1 = x1 * cos + x0 * sin
    y_val = tl.reshape(tl.join(y0, y1), (BLOCK_ROWS, ROTARY_DIM))

    tl.store(
        o_base + (NOPE_DIM + r_cols[None, :]),
        y_val.to(out_ptr.dtype.element_ty),
        mask=valid_row[:, None],
    )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "max_pos",
    ]
)
def _dsv41_interleaved_rope_general_kernel(
    x_ptr,
    out_ptr,
    positions_ptr,
    cache_ptr,
    num_tokens,
    max_pos,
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
    max_pos_i64 = max_pos + tl.zeros((), dtype=tl.int64)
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
    pos_ok = (pos >= 0) & (pos < max_pos_i64)
    tl.device_assert(pos_ok, "dsv41_interleaved_rope: position out of bounds", mask=valid_row)
    safe_pos = tl.where(valid_row & pos_ok, pos, 0)

    half_cols = tl.arange(0, BLOCK_HALF).to(tl.int64)
    valid = valid_row[:, None] & (half_cols[None, :] < HALF_DIM)

    x_base = x_ptr + tok[:, None] * x_st + head[:, None] * x_sh
    x0 = tl.load(x_base + half_cols[None, :] * 2, mask=valid, other=0.0).to(tl.float32)
    x1 = tl.load(x_base + half_cols[None, :] * 2 + 1, mask=valid, other=0.0).to(tl.float32)

    c_base = cache_ptr + safe_pos[:, None] * c_st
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


def dsv41_build_rope_inv_freq(
    rotary_dim: int = DSV41_ROPE_DIM,
    rope_theta: float = DSV41_SWA_ROPE_THETA,
    *,
    original_max_position_embeddings: int = 0,
    factor: float = 1.0,
    beta_fast: float = DSV41_YARN_BETA_FAST,
    beta_slow: float = DSV41_YARN_BETA_SLOW,
) -> torch.Tensor:
    """Build deterministic CPU-FP32 inverse frequencies ``[rotary_dim // 2]`` (SWA or YaRN).

    Matches both VeOmni ``DeepseekV41RotaryEmbedding._inv_freq`` and official
    ``precompute_freqs_cis`` bit-for-bit on CPU FP32.
    """
    if rotary_dim <= 0 or rotary_dim % 2 != 0:
        raise ValueError(f"rotary_dim must be a positive even integer, got {rotary_dim}")
    if not math.isfinite(float(rope_theta)) or float(rope_theta) <= 0.0:
        raise ValueError(f"rope_theta must be finite and positive, got {rope_theta}")
    if original_max_position_embeddings < 0:
        raise ValueError(
            f"original_max_position_embeddings must be >= 0, got {original_max_position_embeddings}"
        )
    if original_max_position_embeddings > 0:
        if not math.isfinite(float(factor)) or float(factor) <= 0.0:
            raise ValueError(f"YaRN factor must be finite and positive, got {factor}")
        if not math.isfinite(float(beta_fast)) or float(beta_fast) <= 0.0:
            raise ValueError(f"YaRN beta_fast must be finite and positive, got {beta_fast}")
        if not math.isfinite(float(beta_slow)) or float(beta_slow) <= 0.0:
            raise ValueError(f"YaRN beta_slow must be finite and positive, got {beta_slow}")

    base = float(rope_theta)
    with torch.no_grad():
        freqs = 1.0 / (
            base ** (torch.arange(0, rotary_dim, 2, device="cpu", dtype=torch.float32) / float(rotary_dim))
        )
        if original_max_position_embeddings > 0:
            orig_len = int(original_max_position_embeddings)

            def _corrected_dim(rotations: float) -> float:
                return (
                    float(rotary_dim)
                    * math.log(float(orig_len) / (rotations * 2.0 * math.pi))
                    / (2.0 * math.log(base))
                )

            low = max(math.floor(_corrected_dim(float(beta_fast))), 0)
            high = min(math.ceil(_corrected_dim(float(beta_slow))), rotary_dim - 1)
            ramp = (
                (torch.arange(rotary_dim // 2, device="cpu", dtype=torch.float32) - low)
                / max(high - low, 1e-3)
            ).clamp(0.0, 1.0)
            smooth = 1.0 - ramp
            freqs = freqs / float(factor) * (1.0 - smooth) + freqs * smooth
        return freqs.contiguous()


def dsv41_build_rope_cos_sin_cache(
    max_position_embeddings: int = DSV41_MAX_POSITION_EMBEDDINGS,
    rotary_dim: int = DSV41_ROPE_DIM,
    rope_theta: float = DSV41_SWA_ROPE_THETA,
    *,
    original_max_position_embeddings: int = 0,
    factor: float = 1.0,
    beta_fast: float = DSV41_YARN_BETA_FAST,
    beta_slow: float = DSV41_YARN_BETA_SLOW,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build deterministic CPU-FP32 ``[max_position_embeddings, rotary_dim]`` cos/sin cache.

    Strictly computes ``(freqs.cos(), freqs.sin())`` on CPU FP32 (never
    ``torch.polar`` and never GPU transcendental drift) before moving to
    ``device`` so vLLM rollout and VeOmni training share bit-identical tables.
    Layout: ``[:, :rotary_dim // 2]`` = ``cos``, ``[:, rotary_dim // 2:]`` = ``sin``.
    """
    if max_position_embeddings <= 0:
        raise ValueError(f"max_position_embeddings must be positive, got {max_position_embeddings}")
    if device is None:
        dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    else:
        dev = torch.device(device)

    with torch.no_grad():
        inv_freq = dsv41_build_rope_inv_freq(
            rotary_dim=rotary_dim,
            rope_theta=rope_theta,
            original_max_position_embeddings=original_max_position_embeddings,
            factor=factor,
            beta_fast=beta_fast,
            beta_slow=beta_slow,
        )
        positions = torch.arange(max_position_embeddings, device="cpu", dtype=torch.float32)
        freqs = positions[:, None] * inv_freq[None, :]
        cache_cpu = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
        if dtype != torch.float32:
            cache_cpu = cache_cpu.to(dtype)
        return cache_cpu.to(device=dev).contiguous()


def dsv41_build_dual_rope_caches(
    max_position_embeddings: int = DSV41_MAX_POSITION_EMBEDDINGS,
    rotary_dim: int = DSV41_ROPE_DIM,
    *,
    swa_rope_theta: float = DSV41_SWA_ROPE_THETA,
    compress_rope_theta: float = DSV41_COMPRESS_ROPE_THETA,
    original_max_position_embeddings: int = DSV41_YARN_ORIGINAL_MAX_POS,
    factor: float = DSV41_YARN_FACTOR,
    beta_fast: float = DSV41_YARN_BETA_FAST,
    beta_slow: float = DSV41_YARN_BETA_SLOW,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build DeepSeek-V4.1 dual RoPE tables ``(swa_cos_sin_cache, compress_cos_sin_cache)``.

    - ``swa_cos_sin_cache`` (layers 0-1): ``theta=10_000``, no YaRN.
    - ``compress_cos_sin_cache`` (layers 2-39): ``theta=160_000``, YaRN
      (``orig=65536, factor=16, beta_fast=32, beta_slow=1``).
    """
    swa_cache = dsv41_build_rope_cos_sin_cache(
        max_position_embeddings=max_position_embeddings,
        rotary_dim=rotary_dim,
        rope_theta=swa_rope_theta,
        original_max_position_embeddings=0,
        device=device,
        dtype=dtype,
    )
    compress_cache = dsv41_build_rope_cos_sin_cache(
        max_position_embeddings=max_position_embeddings,
        rotary_dim=rotary_dim,
        rope_theta=compress_rope_theta,
        original_max_position_embeddings=original_max_position_embeddings,
        factor=factor,
        beta_fast=beta_fast,
        beta_slow=beta_slow,
        device=device,
        dtype=dtype,
    )
    return swa_cache, compress_cache


def _validate_interleaved_rope_inputs(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> tuple[torch.Tensor, bool, int, int, int]:
    if x.ndim not in (2, 3):
        raise ValueError(
            f"dsv41_interleaved_rope requires 2D [T, D] or 3D [T, H, D] input, got {tuple(x.shape)}"
        )
    if not x.is_cuda:
        raise ValueError("dsv41_interleaved_rope requires CUDA tensors")
    if x.dtype not in (torch.bfloat16, torch.float32, torch.float16):
        raise ValueError(f"unsupported RoPE input dtype: {x.dtype}")

    was_2d = x.ndim == 2
    x_3d = x.unsqueeze(1) if was_2d else x
    num_tokens, heads, dim = int(x_3d.shape[0]), int(x_3d.shape[1]), int(x_3d.shape[2])
    if dim <= 0 or dim % 2 != 0:
        raise ValueError(f"dsv41_interleaved_rope requires positive even dim, got {dim}")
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


def _is_row_contiguous_3d(
    t: torch.Tensor,
    num_tokens: int,
    heads: int,
    total_dim: int,
) -> bool:
    """Return True iff ``tok * t.stride(0) + head * t.stride(1) == (tok * heads + head) * total_dim``."""
    if t.stride(2) != 1:
        return False
    if heads > 1 and int(t.stride(1)) != total_dim:
        return False
    if num_tokens > 1 and int(t.stride(0)) != heads * total_dim:
        return False
    return True


def dsv41_interleaved_rope_forward(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    inverse: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply 0-ULP interleaved RoPE forward (``inverse=False``) or conjugate (``inverse=True``).

    Supports ``[T, H, D]`` and ``[T, D]`` CUDA tensors (including non-contiguous
    views such as ``q[..., -64:]`` with contiguous last dim), ``int64``/``int32``
    ``positions [T]``, and optional preallocated ``out`` buffer (safe for in-place
    ``out=x`` when ``x`` and ``out`` share the exact same layout).
    """
    x_3d, was_2d, num_tokens, heads, dim = _validate_interleaved_rope_inputs(
        x, positions, cos_sin_cache
    )
    if out is not None:
        if out.shape != x.shape or out.dtype != x.dtype or out.device != x.device:
            raise ValueError(
                f"dsv41_interleaved_rope out must match shape={tuple(x.shape)}, dtype={x.dtype}, "
                f"device={x.device}, got shape={tuple(out.shape)}, dtype={out.dtype}, device={out.device}"
            )
        if out.stride(-1) != 1:
            raise ValueError("dsv41_interleaved_rope out must be contiguous along the last dimension")
        out_3d = out.unsqueeze(1) if was_2d else out
    else:
        out_3d = torch.empty((num_tokens, heads, dim), device=x_3d.device, dtype=x_3d.dtype)

    total_rows = num_tokens * heads
    max_pos = int(cos_sin_cache.shape[0])
    if total_rows > 0:
        if (
            _HAS_SM100_CUTE
            and _arch_is_sm100(x_3d.device)
            and dim == 64
            and (heads == 1 or heads >= 8)
            and x_3d.dtype is torch.bfloat16
            and cos_sin_cache.dtype is torch.float32
            and (x_3d.data_ptr() & 15) == 0
            and (out_3d.data_ptr() & 15) == 0
            and ((int(x_3d.stride(0)) * 2) & 15) == 0
            and ((int(x_3d.stride(1)) * 2) & 15) == 0
            and ((int(out_3d.stride(0)) * 2) & 15) == 0
            and ((int(out_3d.stride(1)) * 2) & 15) == 0
            and (cos_sin_cache.data_ptr() & 15) == 0
            and ((int(cos_sin_cache.stride(0)) * 4) & 15) == 0
        ):
            pos_is_i64 = positions.dtype is torch.int64
            single_head = heads == 1
            fn = _get_interleaved_rope_d64_sm100(
                inverse=bool(inverse),
                pos_is_i64=pos_is_i64,
                single_head=single_head,
            )
            grid_x = ((num_tokens + 15) // 16) if single_head else num_tokens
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
                    grid_x,
                )
            return out_3d.squeeze(1) if was_2d else out_3d

        half_dim = dim // 2
        block_rows = 8 if dim <= 128 else 4
        grid = (triton.cdiv(total_rows, block_rows),)
        with torch.cuda.device(x_3d.device):
            if _is_power_of_two(dim):
                _dsv41_interleaved_rope_pow2_kernel[grid](
                    x_3d,
                    out_3d,
                    positions,
                    cos_sin_cache,
                    num_tokens,
                    heads,
                    max_pos,
                    x_3d.stride(0),
                    x_3d.stride(1),
                    out_3d.stride(0),
                    out_3d.stride(1),
                    positions.stride(0),
                    cos_sin_cache.stride(0),
                    NOPE_DIM=0,
                    ROTARY_DIM=dim,
                    HALF_DIM=half_dim,
                    COPY_BLOCK=16,
                    BLOCK_ROWS=block_rows,
                    INVERSE=bool(inverse),
                    CONTIGUOUS_X=_is_row_contiguous_3d(x_3d, num_tokens, heads, dim),
                    CONTIGUOUS_OUT=_is_row_contiguous_3d(out_3d, num_tokens, heads, dim),
                    num_warps=4,
                    num_stages=1,
                    enable_fp_fusion=False,
                )
            else:
                _dsv41_interleaved_rope_general_kernel[grid](
                    x_3d,
                    out_3d,
                    positions,
                    cos_sin_cache,
                    num_tokens,
                    max_pos,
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
                    INVERSE=bool(inverse),
                    num_warps=4,
                    num_stages=1,
                    enable_fp_fusion=False,
                )
    return out_3d.squeeze(1) if was_2d else out_3d


class _Dsv41InterleavedRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        x: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        inverse: bool,
    ) -> torch.Tensor:
        out = dsv41_interleaved_rope_forward(x, positions, cos_sin_cache, inverse=bool(inverse))
        ctx.inverse = bool(inverse)
        ctx.x_shape = x.shape
        ctx.save_for_backward(positions, cos_sin_cache)
        return out

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        positions, cos_sin_cache = ctx.saved_tensors
        if grad_output.is_cuda:
            torch.cuda.set_device(grad_output.device)
        dy = grad_output.reshape(ctx.x_shape)
        dx = dsv41_interleaved_rope_forward(dy, positions, cos_sin_cache, inverse=not ctx.inverse)
        return dx, None, None, None


def dsv41_interleaved_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    """Differentiable 0-ULP interleaved RoPE supporting both ``inverse=False`` and ``inverse=True``.

    Computes ``[x0, x1] -> [x0*cos - x1*sin, x1*cos + x0*sin]`` (or with ``-sin`` when
    ``inverse=True``) in exact non-FMA FP32 with single cast to ``x.dtype``.
    Autograd backward applies the exact orthogonal transpose ``inverse=not inverse``.
    """
    if torch.is_grad_enabled() and x.requires_grad:
        return _Dsv41InterleavedRopeFn.apply(x, positions, cos_sin_cache, bool(inverse))
    return dsv41_interleaved_rope_forward(x, positions, cos_sin_cache, inverse=bool(inverse))


def _dsv41_trailing_rope_forward(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    """Single-pass 0-ULP out-of-place NoPE copy + trailing interleaved RoPE."""
    if x.ndim not in (2, 3):
        raise ValueError(
            f"dsv41_apply_trailing_rope requires 2D [T, D] or 3D [T, H, D] input, got {tuple(x.shape)}"
        )
    if cos_sin_cache.ndim != 2:
        raise ValueError(
            f"cos_sin_cache must be 2D [max_pos, rotary_dim], got {tuple(cos_sin_cache.shape)}"
        )
    rotary_dim = int(cos_sin_cache.shape[1])
    if rotary_dim <= 0 or rotary_dim % 2 != 0:
        raise ValueError(f"rotary_dim must be a positive even integer, got {rotary_dim}")
    total_dim = int(x.shape[-1])
    nope_dim = total_dim - rotary_dim
    if nope_dim < 0:
        raise ValueError(f"input last dim {total_dim} < rotary_dim {rotary_dim}")
    if nope_dim == 0:
        return dsv41_interleaved_rope_forward(
            x, positions, cos_sin_cache, inverse=bool(inverse)
        )

    was_2d = x.ndim == 2
    x_3d = x.unsqueeze(1) if was_2d else x
    num_tokens, heads = int(x_3d.shape[0]), int(x_3d.shape[1])

    if not x_3d.is_cuda or not _is_power_of_two(rotary_dim) or rotary_dim > 256:
        nope = x[..., :nope_dim]
        rope = dsv41_interleaved_rope_forward(
            x[..., nope_dim:], positions, cos_sin_cache, inverse=bool(inverse)
        )
        return torch.cat((nope, rope), dim=-1)

    if x_3d.dtype not in (torch.bfloat16, torch.float32, torch.float16):
        raise ValueError(f"unsupported RoPE input dtype: {x_3d.dtype}")
    if positions.ndim != 1 or int(positions.shape[0]) != num_tokens:
        raise ValueError(f"positions must have shape [{num_tokens}], got {tuple(positions.shape)}")
    if positions.dtype not in (torch.int64, torch.int32):
        raise ValueError(f"positions must be int64 or int32, got {positions.dtype}")
    if positions.device != x_3d.device:
        raise ValueError("positions and x must be on the same device")
    if cos_sin_cache.device != x_3d.device or cos_sin_cache.stride(1) != 1:
        raise ValueError("cos_sin_cache must be a contiguous-last-dim 2D tensor on the same device as x")
    if x_3d.stride(-1) != 1:
        x_3d = x_3d.contiguous()

    out_3d = torch.empty((num_tokens, heads, total_dim), device=x_3d.device, dtype=x_3d.dtype)
    total_rows = num_tokens * heads
    if total_rows > 0:
        # 1 row/CTA for small-M decode (saturates SMs with minimal launch latency, beating
        # CuTe+torch.cat across all decode batch sizes); ~2048 elems/CTA for large training tensors.
        copy_block = min(512, max(16, triton.next_power_of_2(nope_dim)))
        if total_rows <= 2048:
            block_rows = 1
        elif total_dim <= 128:
            block_rows = 16
        elif total_dim <= 256:
            block_rows = 8
        else:
            block_rows = 4
        grid = (triton.cdiv(total_rows, block_rows),)
        with torch.cuda.device(x_3d.device):
            _dsv41_interleaved_rope_pow2_kernel[grid](
                x_3d,
                out_3d,
                positions,
                cos_sin_cache,
                num_tokens,
                heads,
                int(cos_sin_cache.shape[0]),
                x_3d.stride(0),
                x_3d.stride(1),
                out_3d.stride(0),
                out_3d.stride(1),
                positions.stride(0),
                cos_sin_cache.stride(0),
                NOPE_DIM=nope_dim,
                ROTARY_DIM=rotary_dim,
                HALF_DIM=rotary_dim // 2,
                COPY_BLOCK=copy_block,
                BLOCK_ROWS=block_rows,
                INVERSE=bool(inverse),
                CONTIGUOUS_X=_is_row_contiguous_3d(x_3d, num_tokens, heads, total_dim),
                CONTIGUOUS_OUT=True,
                num_warps=4,
                num_stages=1,
                enable_fp_fusion=False,
            )
    return out_3d.squeeze(1) if was_2d else out_3d


def dsv41_can_mutate_grad_inplace(grad_output: torch.Tensor) -> bool:
    """Return True only when ``grad_output`` is a contiguous, non-aliased, exclusively owned buffer.

    Must be called directly from ``autograd.Function.backward(ctx, grad_output)`` so
    Python frame refcount depth is fixed. Safely rejects:
    - Tensor subclasses / traced / functional tensors (e.g. ``FakeTensor`` under ``torch.compile``),
    - higher-order autograd tensors (``grad_output.requires_grad``),
    - non-contiguous / broadcast / stride-0 views (``not grad_output.is_contiguous()``),
    - shared C++ ``TensorImpl`` handles across autograd branches (``_use_count() != 1``),
    - user-held Python references to ``grad_output`` or its view ``_base``,
    - multi-view / ``CatBackward0`` shared storages (``_storage_Use_Count``).
    """
    if type(grad_output) is not torch.Tensor or torch._is_functional_tensor(grad_output):
        return False
    if grad_output.requires_grad or not grad_output.is_contiguous():
        return False
    if not hasattr(grad_output, "_use_count") or not hasattr(torch._C, "_storage_Use_Count"):
        return False
    if int(grad_output._use_count()) != 1:
        return False
    # Directly called from backward(ctx, grad_output): refs are caller local,
    # this parameter, getrefcount arg, and C++ autograd PyObject slot (<= 5).
    if sys.getrefcount(grad_output) > 5:
        return False
    storage = grad_output.untyped_storage()
    suc = int(torch._C._storage_Use_Count(storage._cdata))
    del storage
    if not grad_output._is_view():
        # Storage held solely by grad_output (+ temporary storage handle above).
        return suc == 2
    base = grad_output._base
    if base is None:
        return False
    if type(base) is not torch.Tensor or torch._is_functional_tensor(base):
        return False
    # Single-level view (e.g. ViewBackward0 on a fresh dQ or dX buffer):
    # storage held solely by grad_output, base, and temp storage (suc == 3),
    # base TensorImpl held solely by ViewMeta + base THPVariable (use_count == 2),
    # and zero external Python references to base (getrefcount(base) <= 3).
    return (
        int(base._use_count()) == 2
        and sys.getrefcount(base) <= 3
        and suc == 3
    )


def _dsv41_trailing_rope_backward(
    grad_output: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    inverse: bool,
    orig_shape: torch.Size,
    work_shape: torch.Size,
    can_inplace: bool,
) -> torch.Tensor:
    """Apply backward trailing RoPE, rotating only the trailing slice in-place when safe."""
    if grad_output.is_cuda:
        torch.cuda.set_device(grad_output.device)
    rotary_dim = int(cos_sin_cache.shape[1])
    total_dim = int(work_shape[-1])
    if (
        can_inplace
        and grad_output.is_cuda
        and 0 < rotary_dim < total_dim
        and grad_output.stride(-1) == 1
    ):
        dy_view = grad_output.view(work_shape)
        rope_slice = dy_view[..., -rotary_dim:]
        dsv41_interleaved_rope_forward(
            rope_slice, positions, cos_sin_cache, inverse=not inverse, out=rope_slice
        )
        return grad_output.view(orig_shape)
    dy = grad_output.reshape(work_shape)
    dx = _dsv41_trailing_rope_forward(dy, positions, cos_sin_cache, inverse=not inverse)
    return dx.reshape(orig_shape)


class _Dsv41TrailingRopeFn(torch.autograd.Function):
    """Single-pass 0-ULP trailing RoPE autograd (zero torch.cat, zero SliceBackward0/Fill/Add)."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        x: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        inverse: bool,
        head_dim: int | None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_in = x.reshape(int(x.shape[0]), int(x.shape[1]) // head_dim, head_dim) if head_dim is not None else x
        out = _dsv41_trailing_rope_forward(x_in, positions, cos_sin_cache, inverse=bool(inverse))
        ctx.inverse = bool(inverse)
        ctx.orig_shape = orig_shape
        ctx.work_shape = x_in.shape
        ctx.save_for_backward(positions, cos_sin_cache)
        return out.reshape(orig_shape) if head_dim is not None else out

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, None, None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        positions, cos_sin_cache = ctx.saved_tensors
        can_ip = dsv41_can_mutate_grad_inplace(grad_output)
        dx = _dsv41_trailing_rope_backward(
            grad_output,
            positions,
            cos_sin_cache,
            inverse=ctx.inverse,
            orig_shape=ctx.orig_shape,
            work_shape=ctx.work_shape,
            can_inplace=can_ip,
        )
        return dx, None, None, None, None


class _Dsv41TrailingRopeInplaceFn(torch.autograd.Function):
    """In-place trailing RoPE autograd for fresh non-leaf, non-view outputs (zero alloc, zero CopySlices)."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        x: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        inverse: bool,
        head_dim: int | None,
    ) -> torch.Tensor:
        rotary_dim = int(cos_sin_cache.shape[1])
        x_view = x.view(int(x.shape[0]), int(x.shape[1]) // head_dim, head_dim) if head_dim is not None else x
        rope_slice = x_view[..., -rotary_dim:]
        dsv41_interleaved_rope_forward(
            rope_slice, positions, cos_sin_cache, inverse=bool(inverse), out=rope_slice
        )
        ctx.mark_dirty(x)
        ctx.inverse = bool(inverse)
        ctx.orig_shape = x.shape
        ctx.work_shape = x_view.shape
        ctx.save_for_backward(positions, cos_sin_cache)
        return x

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, None, None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        positions, cos_sin_cache = ctx.saved_tensors
        can_ip = dsv41_can_mutate_grad_inplace(grad_output)
        dx = _dsv41_trailing_rope_backward(
            grad_output,
            positions,
            cos_sin_cache,
            inverse=ctx.inverse,
            orig_shape=ctx.orig_shape,
            work_shape=ctx.work_shape,
            can_inplace=can_ip,
        )
        return dx, None, None, None, None


def dsv41_apply_trailing_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    inverse: bool = False,
    inplace: bool = False,
    head_dim: int | None = None,
) -> torch.Tensor:
    """Rotate the trailing ``rotary_dim = cos_sin_cache.shape[1]`` channels of ``x``, preserving NoPE.

    Accepts ``[T, D_total]`` or ``[T, H, D_total]`` (with ``D_total >= rotary_dim``), or
    packed 2D ``[T, H * head_dim]`` when ``head_dim`` is provided (allowing zero-``CopySlices``
    in-place rotation on a fresh non-view linear output prior to reshaping).

    Autograd precondition for ``inplace=True``:
        When gradients are enabled, the producer of ``x`` must not save ``x`` (its own output)
        for backward via ``ctx.save_for_backward(...)``; otherwise PyTorch's version-counter
        check raises ``RuntimeError`` during backward. Safe producers include linear, RMSNorm,
        and compressor ops that save only inputs (e.g., ``wq_b``, ``kv_norm``, ``compressor``),
        whereas attention outputs saved by ``dsv41_sparse_mqa_autograd`` must keep
        ``inplace=False``. Leaf tensors and views automatically fall back to out-of-place.
    """
    if cos_sin_cache.ndim != 2:
        raise ValueError(
            f"cos_sin_cache must be 2D [max_pos, rotary_dim], got {tuple(cos_sin_cache.shape)}"
        )
    rotary_dim = int(cos_sin_cache.shape[1])
    if rotary_dim <= 0 or rotary_dim % 2 != 0:
        raise ValueError(f"rotary_dim must be a positive even integer, got {rotary_dim}")
    if head_dim is not None:
        hd = int(head_dim)
        if x.ndim != 2 or hd <= 0 or int(x.shape[1]) % hd != 0:
            raise ValueError(
                f"head_dim={hd} requires 2D [T, H * head_dim] tensor, got shape {tuple(x.shape)}"
            )
        total_dim = hd
    else:
        total_dim = int(x.shape[-1])
    if total_dim < rotary_dim:
        raise ValueError(f"input last dim {total_dim} < rotary_dim {rotary_dim}")

    grad_active = bool(torch.is_grad_enabled() and x.requires_grad)
    if total_dim == rotary_dim and head_dim is None:
        if inplace and not grad_active:
            return dsv41_interleaved_rope_forward(
                x, positions, cos_sin_cache, inverse=bool(inverse), out=x
            )
        return dsv41_interleaved_rope(x, positions, cos_sin_cache, inverse=bool(inverse))

    if not grad_active:
        if inplace and x.stride(-1) == 1 and (head_dim is None or x.is_contiguous()):
            x_view = (
                x.view(int(x.shape[0]), int(x.shape[1]) // int(head_dim), int(head_dim))
                if head_dim is not None
                else x
            )
            rope_slice = x_view[..., -rotary_dim:]
            dsv41_interleaved_rope_forward(
                rope_slice, positions, cos_sin_cache, inverse=bool(inverse), out=rope_slice
            )
            return x
        if head_dim is not None:
            x_in = x.reshape(int(x.shape[0]), int(x.shape[1]) // int(head_dim), int(head_dim))
            return _dsv41_trailing_rope_forward(
                x_in, positions, cos_sin_cache, inverse=bool(inverse)
            ).reshape(x.shape)
        return _dsv41_trailing_rope_forward(x, positions, cos_sin_cache, inverse=bool(inverse))

    can_inplace = (
        inplace
        and not x.is_leaf
        and not x._is_view()
        and x.stride(-1) == 1
        and (head_dim is None or x.is_contiguous())
    )
    if can_inplace:
        return _Dsv41TrailingRopeInplaceFn.apply(x, positions, cos_sin_cache, bool(inverse), head_dim)
    return _Dsv41TrailingRopeFn.apply(x, positions, cos_sin_cache, bool(inverse), head_dim)


# ============================================================================
# 2. 0-ULP Fixed-K Router Logits GEMM (CHUNK_K=640)
# ============================================================================


@triton.jit(do_not_specialize=["n_elem"])
def _dsv41_div_scalar_inplace_kernel(
    x_ptr,
    n_elem,
    denom,
    BLOCK: tl.constexpr,
) -> None:
    """Exact IEEE FP32 ``x /= denom`` (used only when ``gate_temp != 1.0``)."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    n_i64 = n_elem + tl.zeros((), dtype=tl.int64)
    mask = offs < n_i64
    val = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(x_ptr + offs, tl.div_rn(val, denom), mask=mask)


def dsv41_router_logits(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    gate_temp: float = DSV41_GATE_TEMP,
) -> torch.Tensor:
    """Compute 0-ULP batch-invariant FP32 router logits ``(hidden_states @ weight.T) / gate_temp``.

    Uses frozen ``CHUNK_K=640`` (8 splits for ``H=5120``) with strict ascending
    split folding across SM100 ``tcgen05`` (Modes 0/1) and Triton (Modes 0/1/2).
    """
    if hidden_states.ndim != 2 or weight.ndim != 2:
        raise ValueError(
            f"dsv41_router_logits requires 2D tensors, got {tuple(hidden_states.shape)} and {tuple(weight.shape)}"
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
            f"dsv41_router_logits requires BF16 or FP32 inputs, got {hidden_states.dtype} and {weight.dtype}"
        )
    temp = float(gate_temp)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"gate_temp must be finite and positive, got {gate_temp!r}")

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

    chunk_k = DSV41_ROUTER_CHUNK_K
    num_splits = triton.cdiv(k, chunk_k)

    with torch.cuda.device(x_buf.device):
        if gemm_mode == 2:
            bk = 32
            if num_splits > 1 and m <= 384:
                bm, bn = 64, 32
                partial = torch.empty((num_splits, m, n), device=x_buf.device, dtype=torch.float32)
                fp32_splitk_linear_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn), num_splits)](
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
                fp32_splitk_fold_splits_kernel[(triton.cdiv(m * n, block_elems),)](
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
                fp32_serial_linear_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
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
                    decompose_fp32_to_bf16x3_kernel[(triton.cdiv(n_elem, 1024),)](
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
                    fp32_splitk_fold_splits_kernel[(triton.cdiv(m * n, block_elems),)](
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
            elif num_splits > 1 and m <= 384:
                bm = 16 if m <= 64 else 32
                bn = min(32, max(16, triton.next_power_of_2(n)))
                if gemm_mode == 0 and m <= 32:
                    bk = 128
                    stages = 3
                else:
                    bk = 64
                    stages = 4 if (m <= 32 or (gemm_mode == 0 and m <= 64)) else 3
                partial = torch.empty((num_splits, m, n), device=x_buf.device, dtype=torch.float32)
                fp32_splitk_linear_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn), num_splits)](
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
                fp32_splitk_fold_splits_kernel[(triton.cdiv(m * n, block_elems),)](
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
                fp32_serial_linear_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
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

        if temp != 1.0:
            n_elem = m * n
            _dsv41_div_scalar_inplace_kernel[(triton.cdiv(n_elem, 1024),)](
                out,
                n_elem,
                temp,
                BLOCK=1024,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return out


# ============================================================================
# 3. 0-ULP VL-Aware sqrtsoftplus Top-K Routing + Exact Backward
# ============================================================================


@triton.jit
def _dsv41_tl_expf_clamped(z):
    """Exact libdevice-free Cody-Waite FP32 ``exp(z)`` for ``z <= 20.0`` (0-ULP vs CuTe)."""
    z_c = tl.maximum(tl.minimum(z, 20.0), -104.0)
    kf = (tl_mul_rn(z_c, 1.4426950408889634) + 12582912.0) - 12582912.0
    ki = kf.to(tl.int32)
    neg_kf = -kf
    r = tl_fma_rn(neg_kf, 1.428606765330187e-6, tl_fma_rn(neg_kf, 0.693145751953125, z_c))
    p = tl_fma_rn(1.0 / 5040.0, r, 1.0 / 720.0)
    p = tl_fma_rn(p, r, 1.0 / 120.0)
    p = tl_fma_rn(p, r, 1.0 / 24.0)
    p = tl_fma_rn(p, r, 1.0 / 6.0)
    p = tl_fma_rn(p, r, 0.5)
    p = tl_fma_rn(p, r, 1.0)
    p = tl_fma_rn(p, r, 1.0)
    k1 = ki >> 1
    k2 = ki - k1
    s1 = ((k1 + 127) << 23).to(tl.float32, bitcast=True)
    s2 = ((k2 + 127) << 23).to(tl.float32, bitcast=True)
    e = tl_mul_rn(tl_mul_rn(p, s1), s2)
    return tl.where(z < -104.0, 0.0, e)


@triton.jit
def _dsv41_tl_sqrtsoftplus(z):
    """Exact libdevice-free FP32 ``sqrt(softplus(z))`` (0-ULP vs CuTe)."""
    e = _dsv41_tl_expf_clamped(z)
    q = tl_fma_rn(1.0 / 7.0, e, -1.0 / 6.0)
    q = tl_fma_rn(q, e, 1.0 / 5.0)
    q = tl_fma_rn(q, e, -1.0 / 4.0)
    q = tl_fma_rn(q, e, 1.0 / 3.0)
    q = tl_fma_rn(q, e, -0.5)
    q = tl_fma_rn(q, e, 1.0)
    sp_small = tl_mul_rn(e, q)
    sp_mid = tl_nv_logf(1.0 + e)
    sp = tl.where(z > 20.0, z, tl.where(z <= -2.0, sp_small, sp_mid))
    return tl.sqrt_rn(sp)


@triton.jit
def _dsv41_tl_sigmoid(z):
    """Exact NaN-free FP32 ``sigmoid(z)`` using ``_dsv41_tl_expf_clamped`` (for backward)."""
    neg_abs = -tl.abs(z)
    e = _dsv41_tl_expf_clamped(neg_abs)
    pos_sig = tl.div_rn(1.0, 1.0 + e)
    neg_sig = tl.div_rn(e, 1.0 + e)
    return tl.where(z >= 0.0, pos_sig, neg_sig)


@triton.jit
def _dsv41_f32_to_desc_key_i64(val, idx_i64, valid):
    """Map FP32 ``val`` + ascending ``idx_i64`` to a strict total-order signed int64 key."""
    canon = tl.where(val == 0.0, 0.0, val)
    bits = canon.to(tl.int32, bitcast=True)
    key_i32 = tl.where(bits >= 0, bits ^ -1, bits ^ -2147483648)
    packed = (key_i32.to(tl.int64) << 32) | idx_i64
    return tl.where(valid, packed, _MAX_I64)


@triton.jit(do_not_specialize=["n_rows"])
def _dsv41_noaux_tc_routing_kernel(
    logits_ptr,
    bias_ptr,
    bias_vl_ptr,
    img_mask_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    n_rows,
    logits_row_stride,
    routed_scaling_factor,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_BIAS_VL: tl.constexpr,
    NORM_TOPK_PROB: tl.constexpr,
) -> None:
    """Fused 0-ULP VL-aware ``sqrtsoftplus`` routing + deterministic Top-K + fixed-order norm."""
    row = tl.program_id(0).to(tl.int64)
    n_rows_i64 = n_rows + tl.zeros((), dtype=tl.int64)
    if row >= n_rows_i64:
        return

    l_rs = logits_row_stride + tl.zeros((), dtype=tl.int64)
    eid = tl.arange(0, BLOCK_E)
    eid_i64 = eid.to(tl.int64)
    valid = eid < E

    logits = tl.load(logits_ptr + row * l_rs + eid_i64, mask=valid, other=0.0).to(tl.float32)
    scores = tl.where(valid, _dsv41_tl_sqrtsoftplus(logits), 0.0)

    if HAS_BIAS_VL:
        is_img = tl.load(img_mask_ptr + row).to(tl.int32) != 0
        if is_img:
            bias = tl.load(bias_vl_ptr + eid_i64, mask=valid, other=0.0).to(tl.float32)
            choice = scores + bias
        else:
            if HAS_BIAS:
                bias = tl.load(bias_ptr + eid_i64, mask=valid, other=0.0).to(tl.float32)
                choice = scores + bias
            else:
                choice = scores
    elif HAS_BIAS:
        bias = tl.load(bias_ptr + eid_i64, mask=valid, other=0.0).to(tl.float32)
        choice = scores + bias
    else:
        choice = scores

    packed = _dsv41_f32_to_desc_key_i64(choice, eid_i64, valid)

    k_offs = tl.arange(0, BLOCK_K)
    k_offs_i64 = k_offs.to(tl.int64)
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
    selected_w = tl_mul_rn(selected_w, routed_scaling_factor)

    k_mask = k_offs < TOP_K
    out_off = row * TOP_K + k_offs_i64
    tl.store(topk_ids_ptr + out_off, selected_id, mask=k_mask)
    tl.store(topk_weights_ptr + out_off, selected_w, mask=k_mask)


@triton.jit(do_not_specialize=["n_rows"])
def _dsv41_gather_fixed_topk_weights_kernel(
    logits_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    n_rows,
    logits_row_stride,
    routed_scaling_factor,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    NORM_TOPK_PROB: tl.constexpr,
) -> None:
    """Compute exact 0-ULP ``topk_weights`` for Pass-2 ``fixed_topk_indices`` in rank order."""
    row = tl.program_id(0).to(tl.int64)
    n_rows_i64 = n_rows + tl.zeros((), dtype=tl.int64)
    if row >= n_rows_i64:
        return
    l_rs = logits_row_stride + tl.zeros((), dtype=tl.int64)
    base = row * TOP_K

    denom = 0.0
    for k_i in tl.static_range(TOP_K):
        idx_k = tl.load(topk_ids_ptr + base + k_i).to(tl.int64)
        in_bounds = (idx_k >= 0) & (idx_k < E)
        tl.device_assert(in_bounds, "dsv41_gather_fixed_topk_weights: topk_ids out of bounds")
        z_k = tl.load(logits_ptr + row * l_rs + idx_k).to(tl.float32)
        s_k = _dsv41_tl_sqrtsoftplus(z_k)
        denom = denom + s_k
        tl.store(topk_weights_ptr + base + k_i, s_k)

    if NORM_TOPK_PROB:
        denom = denom + _NORM_TOPK_EPS
    for k_i in tl.static_range(TOP_K):
        w_k = tl.load(topk_weights_ptr + base + k_i).to(tl.float32)
        if NORM_TOPK_PROB:
            w_k = tl.div_rn(w_k, denom)
        w_k = tl_mul_rn(w_k, routed_scaling_factor)
        tl.store(topk_weights_ptr + base + k_i, w_k)


@triton.jit(do_not_specialize=["n_rows"])
def _dsv41_noaux_tc_routing_bwd_kernel(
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
    """Exact NaN-free backward from ``grad_topk_weights [T, K]`` into ``d_logits [T, E]``."""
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
        "dsv41_noaux_tc_routing_bwd: topk_ids out of bounds",
        mask=k_mask,
    )
    valid_mask = k_mask & id_in_bounds
    safe_ids = tl.where(valid_mask, ids, 0)
    gw = tl.load(grad_topk_w_ptr + rows[:, None] * TOP_K + k_offs[None, :], mask=valid_mask, other=0.0).to(tl.float32)
    z = tl.load(logits_ptr + rows[:, None] * l_rs + safe_ids, mask=valid_mask, other=0.0).to(tl.float32)
    s = tl.where(valid_mask, _dsv41_tl_sqrtsoftplus(z), 0.0)

    if NORM_TOPK_PROB:
        sum_s = tl.sum(s, axis=1) + _NORM_TOPK_EPS
        dot_gw_s = tl.sum(gw * s, axis=1)
        inv_s = tl.div_rn(1.0, sum_s)
        ds = routed_scaling_factor * (gw * inv_s[:, None] - (dot_gw_s * inv_s * inv_s)[:, None])
    else:
        ds = gw * routed_scaling_factor

    # d/dz sqrt(softplus(z)) = sigmoid(z) / (2 * sqrt(softplus(z))); guard s > 0 to avoid 0/0 NaN at z <= -104.
    sig = _dsv41_tl_sigmoid(z)
    two_s = 2.0 * s
    ds_dz = tl.where(s > 0.0, tl.div_rn(sig, tl.where(s > 0.0, two_s, 1.0)), 0.0)
    dz = ds * ds_dz

    dst_ptrs = d_logits_ptr + rows[:, None] * E + safe_ids
    out_ty = d_logits_ptr.dtype.element_ty
    if ADD_EXISTING:
        existing = tl.load(dst_ptrs, mask=valid_mask, other=0.0).to(tl.float32)
        tl.store(dst_ptrs, (existing + dz).to(out_ty), mask=valid_mask)
    else:
        tl.store(dst_ptrs, dz.to(out_ty), mask=valid_mask)


def dsv41_noaux_tc_routing(
    router_logits: torch.Tensor,
    bias: torch.Tensor | None = None,
    bias_vl: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
    *,
    top_k: int = DSV41_TOP_K,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = DSV41_ROUTED_SCALING_FACTOR,
) -> tuple[torch.Tensor, torch.Tensor]:
    """0-ULP deterministic VL-aware ``sqrtsoftplus`` Top-K routing on FP32 ``router_logits [T, E]``.

    Returns ``(topk_weights [T, top_k] FP32, topk_indices [T, top_k] int32)`` with
    deterministic ``(score desc, expert_id asc)`` tie-breaking, ``bias_vl`` selection
    where ``image_mask == True`` (and ``bias`` elsewhere), fixed-rank-order FP32
    normalization (``+ 1e-20``), and ``* routed_scaling_factor``.
    """
    if router_logits.ndim != 2:
        raise ValueError(f"router_logits must be 2D [T, E], got {tuple(router_logits.shape)}")
    if not router_logits.is_cuda:
        raise ValueError("dsv41_noaux_tc_routing requires CUDA tensors")
    if router_logits.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"unsupported router_logits dtype: {router_logits.dtype}")

    n_rows, num_experts = int(router_logits.shape[0]), int(router_logits.shape[1])
    if top_k <= 0 or top_k > num_experts:
        raise ValueError(f"top_k={top_k} must satisfy 1 <= top_k <= E={num_experts}")
    eff_norm = bool(norm_topk_prob and top_k > 1)

    has_bias = bias is not None
    if has_bias:
        if bias.ndim != 1 or int(bias.shape[0]) != num_experts or bias.device != router_logits.device:
            raise ValueError(f"bias must be 1D [{num_experts}] on {router_logits.device}")
        bias_buf = (
            bias.contiguous()
            if bias.dtype is torch.float32
            else bias.to(torch.float32).contiguous()
        )
    else:
        bias_buf = get_dummy_out_buf(router_logits.device, torch.float32)

    has_bias_vl = (bias_vl is not None) and (image_mask is not None)
    if has_bias_vl:
        assert bias_vl is not None and image_mask is not None
        if (
            bias_vl.ndim != 1
            or int(bias_vl.shape[0]) != num_experts
            or bias_vl.device != router_logits.device
        ):
            raise ValueError(f"bias_vl must be 1D [{num_experts}] on {router_logits.device}")
        img_flat = image_mask.reshape(-1)
        if int(img_flat.shape[0]) != n_rows or img_flat.device != router_logits.device:
            raise ValueError(
                f"image_mask must have {n_rows} elements on {router_logits.device}, got {tuple(image_mask.shape)}"
            )
        if img_flat.dtype not in (torch.bool, torch.uint8):
            raise ValueError(f"image_mask must be bool or uint8, got {img_flat.dtype}")
        bias_vl_buf = (
            bias_vl.contiguous()
            if bias_vl.dtype is torch.float32
            else bias_vl.to(torch.float32).contiguous()
        )
        img_mask_u8 = (img_flat.to(torch.uint8) if img_flat.dtype is not torch.uint8 else img_flat).contiguous()
    else:
        bias_vl_buf = bias_buf
        img_mask_u8 = None

    logits_buf = router_logits if router_logits.stride(1) == 1 else router_logits.contiguous()
    topk_weights = torch.empty((n_rows, top_k), device=logits_buf.device, dtype=torch.float32)
    topk_indices = torch.empty((n_rows, top_k), device=logits_buf.device, dtype=torch.int32)

    if n_rows > 0:
        if (
            _HAS_SM100_CUTE
            and _arch_is_sm100(logits_buf.device)
            and num_experts == 384
            and top_k <= 32
            and logits_buf.dtype is torch.float32
            and (logits_buf.data_ptr() & 15) == 0
            and ((int(logits_buf.stride(0)) * 4) & 15) == 0
            and (
                not has_bias
                or (bias_buf.dtype is torch.float32 and (bias_buf.data_ptr() & 15) == 0)
            )
            and (
                not has_bias_vl
                or (bias_vl_buf.dtype is torch.float32 and (bias_vl_buf.data_ptr() & 15) == 0)
            )
        ):
            warps_per_cta = 1 if n_rows < _arch_sm_count(logits_buf.device) * 4 else 4
            fn = _get_noaux_tc_routing_384_sm100(
                top_k=int(top_k),
                has_bias=bool(has_bias),
                has_bias_vl=bool(has_bias_vl),
                norm_topk_prob=eff_norm,
                warps_per_cta=warps_per_cta,
            )
            bias_1d = bias_buf if has_bias else get_dummy_out_buf(logits_buf.device, torch.float32)
            bias_vl_1d = bias_vl_buf if has_bias_vl else bias_1d
            mask_1d = (
                img_mask_u8
                if img_mask_u8 is not None
                else get_dummy_out_buf(logits_buf.device, torch.uint8)
            )
            grid_x = (n_rows + warps_per_cta - 1) // warps_per_cta
            with torch.cuda.device(logits_buf.device):
                fn(
                    logits_buf,
                    bias_1d,
                    bias_vl_1d,
                    mask_1d,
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
        num_warps = 2 if block_e <= 256 else 4
        mask_ptr = (
            img_mask_u8
            if img_mask_u8 is not None
            else get_dummy_out_buf(logits_buf.device, torch.uint8)
        )
        with torch.cuda.device(logits_buf.device):
            _dsv41_noaux_tc_routing_kernel[(n_rows,)](
                logits_buf,
                bias_buf,
                bias_vl_buf,
                mask_ptr,
                topk_weights,
                topk_indices,
                n_rows,
                logits_buf.stride(0),
                float(routed_scaling_factor),
                E=num_experts,
                BLOCK_E=block_e,
                TOP_K=top_k,
                BLOCK_K=block_k,
                HAS_BIAS=has_bias,
                HAS_BIAS_VL=has_bias_vl,
                NORM_TOPK_PROB=eff_norm,
                num_warps=num_warps,
                num_stages=1,
                enable_fp_fusion=False,
            )
    return topk_weights, topk_indices


def _compute_fixed_topk_weights(
    router_logits: torch.Tensor,
    fixed_topk_indices: torch.Tensor,
    *,
    top_k: int,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_rows, num_experts = int(router_logits.shape[0]), int(router_logits.shape[1])
    topk_indices = (
        fixed_topk_indices
        if (
            fixed_topk_indices.dtype is torch.int32
            and fixed_topk_indices.is_contiguous()
            and fixed_topk_indices.device == router_logits.device
        )
        else fixed_topk_indices.to(device=router_logits.device, dtype=torch.int32).contiguous()
    )
    if topk_indices.ndim != 2 or tuple(topk_indices.shape) != (n_rows, int(top_k)):
        raise ValueError(
            f"fixed_topk_indices must have shape {(n_rows, int(top_k))}, got {tuple(topk_indices.shape)}"
        )
    topk_weights = torch.empty((n_rows, int(top_k)), device=router_logits.device, dtype=torch.float32)
    if n_rows > 0:
        eff_norm = bool(norm_topk_prob and top_k > 1)
        with torch.cuda.device(router_logits.device):
            _dsv41_gather_fixed_topk_weights_kernel[(n_rows,)](
                router_logits,
                topk_indices,
                topk_weights,
                n_rows,
                router_logits.stride(0),
                float(routed_scaling_factor),
                E=num_experts,
                TOP_K=int(top_k),
                NORM_TOPK_PROB=eff_norm,
                num_warps=1,
                num_stages=1,
                enable_fp_fusion=False,
            )
    return topk_weights, topk_indices


class _Dsv41TopkRouterFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        bias_vl: torch.Tensor | None,
        image_mask: torch.Tensor | None,
        top_k: int,
        norm_topk_prob: bool,
        routed_scaling_factor: float,
        gate_temp: float,
        fixed_topk_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = hidden_states.shape
        x_2d = hidden_states.reshape(-1, int(hidden_states.shape[-1]))
        router_logits = dsv41_router_logits(x_2d, weight, gate_temp=gate_temp)
        if fixed_topk_indices is not None:
            topk_weights, topk_indices = _compute_fixed_topk_weights(
                router_logits,
                fixed_topk_indices,
                top_k=int(top_k),
                norm_topk_prob=bool(norm_topk_prob),
                routed_scaling_factor=float(routed_scaling_factor),
            )
        else:
            topk_weights, topk_indices = dsv41_noaux_tc_routing(
                router_logits,
                bias,
                bias_vl,
                image_mask,
                top_k=int(top_k),
                norm_topk_prob=bool(norm_topk_prob),
                routed_scaling_factor=float(routed_scaling_factor),
            )
        ctx.mark_non_differentiable(topk_indices)
        ctx.save_for_backward(x_2d, weight, router_logits, topk_indices)
        ctx.orig_shape = orig_shape
        ctx.top_k = int(top_k)
        ctx.norm_topk_prob = bool(norm_topk_prob and top_k > 1)
        ctx.routed_scaling_factor = float(routed_scaling_factor)
        ctx.gate_temp = float(gate_temp)
        return router_logits, topk_weights, topk_indices

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_router_logits: torch.Tensor | None,
        grad_topk_weights: torch.Tensor | None,
        grad_topk_indices: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    ]:
        del grad_topk_indices
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if not (need_dx or need_dw):
            return None, None, None, None, None, None, None, None, None, None

        x_2d, weight, router_logits, topk_indices = ctx.saved_tensors
        if x_2d.is_cuda:
            torch.cuda.set_device(x_2d.device)

        n_rows, num_experts = int(router_logits.shape[0]), int(router_logits.shape[1])
        if n_rows == 0:
            dx = torch.zeros(ctx.orig_shape, device=x_2d.device, dtype=x_2d.dtype) if need_dx else None
            dw = torch.zeros_like(weight) if need_dw else None
            return dx, dw, None, None, None, None, None, None, None, None

        add_existing = grad_router_logits is not None
        if add_existing:
            d_logits = grad_router_logits.reshape(n_rows, num_experts).to(torch.float32).contiguous().clone()
        else:
            d_logits = torch.zeros((n_rows, num_experts), device=x_2d.device, dtype=torch.float32)

        if grad_topk_weights is not None:
            gw_buf = grad_topk_weights.reshape(n_rows, ctx.top_k).contiguous()
            block_k = max(8, triton.next_power_of_2(ctx.top_k))
            block_r = 16 if (n_rows >= 32 and block_k <= 16) else 1
            num_warps = 2 if block_r >= 16 else 1
            with torch.cuda.device(x_2d.device):
                _dsv41_noaux_tc_routing_bwd_kernel[(triton.cdiv(n_rows, block_r),)](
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

        if ctx.gate_temp != 1.0:
            d_logits = d_logits / float(ctx.gate_temp)

        # Keep FP32 matmul when inputs/weights are FP32 (exact gradcheck), and use
        # SM100 BF16 Tensor Cores when x_2d is BF16 (accumulating directly to FP32).
        dx = None
        if need_dx:
            if x_2d.dtype is torch.float32 and weight.dtype is torch.float32:
                dx = torch.mm(d_logits, weight).reshape(ctx.orig_shape)
            else:
                d_logits_bf16 = d_logits.to(torch.bfloat16)
                w_bf16 = weight if weight.dtype is torch.bfloat16 else weight.to(torch.bfloat16)
                if x_2d.dtype is torch.bfloat16:
                    dx = torch.mm(d_logits_bf16, w_bf16).reshape(ctx.orig_shape)
                else:
                    dx = torch.mm(d_logits_bf16, w_bf16, out_dtype=torch.float32).to(x_2d.dtype).reshape(
                        ctx.orig_shape
                    )
        dw = None
        if need_dw:
            if x_2d.dtype is torch.float32 and weight.dtype is torch.float32:
                dw = torch.mm(d_logits.transpose(0, 1), x_2d)
            else:
                d_logits_bf16 = d_logits.to(torch.bfloat16)
                x_bf16 = x_2d if x_2d.dtype is torch.bfloat16 else x_2d.to(torch.bfloat16)
                if weight.dtype is torch.float32:
                    dw = torch.mm(d_logits_bf16.transpose(0, 1), x_bf16, out_dtype=torch.float32)
                else:
                    dw = torch.mm(d_logits_bf16.transpose(0, 1), x_bf16).to(weight.dtype)
        return dx, dw, None, None, None, None, None, None, None, None


def dsv41_topk_router(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    bias_vl: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
    *,
    top_k: int = DSV41_TOP_K,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = DSV41_ROUTED_SCALING_FACTOR,
    gate_temp: float = DSV41_GATE_TEMP,
    fixed_topk_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """0-ULP DeepSeek-V4.1 VL-aware ``sqrtsoftplus`` Top-6 MoE router with autograd backward.

    Accepts ``hidden_states`` of shape ``[T, H]`` or ``[B, S, H]`` (``H=5120``),
    ``weight`` of shape ``[E, H]`` (``E=384``), optional ``bias [E]``, optional
    ``bias_vl [E]``, and optional ``image_mask [T]`` / ``[B, S]`` bool.
    Returns ``(router_logits [T, E] FP32, topk_weights [T, top_k] FP32,
    topk_indices [T, top_k] int32)``.
    When ``fixed_topk_indices`` is supplied (Pass-2 activation-checkpoint recompute),
    preserves exact ``topk_indices`` and recomputes bit-identical ``0-ULP``
    ``topk_weights`` in exact rank order.
    """
    if hidden_states.ndim not in (2, 3):
        raise ValueError(
            f"dsv41_topk_router requires 2D [T, H] or 3D [B, S, H] hidden_states, got {tuple(hidden_states.shape)}"
        )
    needs_grad = torch.is_grad_enabled() and (hidden_states.requires_grad or weight.requires_grad)
    if needs_grad:
        return _Dsv41TopkRouterFn.apply(
            hidden_states,
            weight,
            bias,
            bias_vl,
            image_mask,
            int(top_k),
            bool(norm_topk_prob),
            float(routed_scaling_factor),
            float(gate_temp),
            fixed_topk_indices,
        )
    x_2d = hidden_states.reshape(-1, int(hidden_states.shape[-1]))
    router_logits = dsv41_router_logits(x_2d, weight, gate_temp=gate_temp)
    if fixed_topk_indices is not None:
        topk_weights, topk_indices = _compute_fixed_topk_weights(
            router_logits,
            fixed_topk_indices,
            top_k=int(top_k),
            norm_topk_prob=bool(norm_topk_prob),
            routed_scaling_factor=float(routed_scaling_factor),
        )
        return router_logits, topk_weights, topk_indices
    topk_weights, topk_indices = dsv41_noaux_tc_routing(
        router_logits,
        bias,
        bias_vl,
        image_mask,
        top_k=int(top_k),
        norm_topk_prob=bool(norm_topk_prob),
        routed_scaling_factor=float(routed_scaling_factor),
    )
    return router_logits, topk_weights, topk_indices


# ============================================================================
# 4. Pass-1 Activation-Checkpoint Router topk_ids Cache (Weak-Keyed, uint16)
# ============================================================================

_CHECKPOINT_ROUTER_TOPK_LOCK = threading.Lock()
_CHECKPOINT_ROUTER_TOPK_CACHE: weakref.WeakKeyDictionary[Any, dict[int, list[torch.Tensor]]] = (
    weakref.WeakKeyDictionary()
)
_CHECKPOINT_ROUTER_RECOMP_CURSOR: weakref.WeakKeyDictionary[Any, dict[tuple[int, int], int]] = (
    weakref.WeakKeyDictionary()
)


dsv41_active_checkpoint_frame = active_checkpoint_frame


def dsv41_store_checkpoint_router_topk(
    frame: Any,
    gate_id: int,
    topk_indices: torch.Tensor,
    *,
    num_experts: int = DSV41_NUM_EXPERTS,
) -> None:
    """Cache Pass-1 ``topk_indices`` under weak-keyed ``frame`` (``uint16`` for ``E=384``)."""
    n_exp = int(num_experts)
    if n_exp <= 256:
        packed = topk_indices.detach().to(dtype=torch.uint8).contiguous()
    elif n_exp <= 65535:
        packed = topk_indices.detach().to(dtype=torch.uint16).contiguous()
    else:
        packed = topk_indices.detach().to(dtype=torch.int32).contiguous()
    with _CHECKPOINT_ROUTER_TOPK_LOCK:
        per_mod = _CHECKPOINT_ROUTER_TOPK_CACHE.get(frame)
        if per_mod is None:
            per_mod = {}
            _CHECKPOINT_ROUTER_TOPK_CACHE[frame] = per_mod
        entries = per_mod.get(gate_id)
        if entries is None:
            per_mod[gate_id] = [packed]
        else:
            entries.append(packed)


def dsv41_lookup_checkpoint_router_topk(frame: Any, gate_id: int) -> torch.Tensor | None:
    """Retrieve cached Pass-1 ``topk_indices`` during Pass-2 recompute (auto-freed with ``frame``)."""
    with _CHECKPOINT_ROUTER_TOPK_LOCK:
        per_mod = _CHECKPOINT_ROUTER_TOPK_CACHE.get(frame)
        if per_mod is None:
            return None
        entries = per_mod.get(gate_id)
        if not entries:
            return None
        if len(entries) == 1:
            return entries[0]
        try:
            gid = int(torch._C._current_graph_task_id())
        except Exception:
            gid = -1
        cursors = _CHECKPOINT_ROUTER_RECOMP_CURSOR.get(frame)
        if cursors is None:
            cursors = {}
            _CHECKPOINT_ROUTER_RECOMP_CURSOR[frame] = cursors
        key = (gate_id, gid)
        idx = cursors.get(key, 0)
        if idx >= len(entries):
            return None
        cursors[key] = idx + 1
        return entries[idx]


__all__ = [
    "DSV41_COMPRESS_ROPE_THETA",
    "DSV41_GATE_TEMP",
    "DSV41_HIDDEN_SIZE",
    "DSV41_MAX_POSITION_EMBEDDINGS",
    "DSV41_NORM_TOPK_EPS",
    "DSV41_NUM_EXPERTS",
    "DSV41_ROPE_DIM",
    "DSV41_ROUTED_SCALING_FACTOR",
    "DSV41_ROUTER_CHUNK_K",
    "DSV41_SWA_ROPE_THETA",
    "DSV41_TOP_K",
    "DSV41_YARN_BETA_FAST",
    "DSV41_YARN_BETA_SLOW",
    "DSV41_YARN_FACTOR",
    "DSV41_YARN_ORIGINAL_MAX_POS",
    "dsv41_active_checkpoint_frame",
    "dsv41_apply_trailing_rope",
    "dsv41_build_dual_rope_caches",
    "dsv41_build_rope_cos_sin_cache",
    "dsv41_build_rope_inv_freq",
    "dsv41_can_mutate_grad_inplace",
    "dsv41_interleaved_rope",
    "dsv41_interleaved_rope_forward",
    "dsv41_lookup_checkpoint_router_topk",
    "dsv41_noaux_tc_routing",
    "dsv41_router_logits",
    "dsv41_store_checkpoint_router_topk",
    "dsv41_topk_router",
]
