# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 Blackwell 2-CTA warp-specialized persistent Sliding-Window Attention kernel.

Maintains bitwise 0-ULP parity on both output ``O`` and ``LSE`` with the canonical
Gemma 4 R128 / KV32 sliding-window attention operator across both contiguous (BNSD /
BHND-view) training inputs and page-16 varlen paged rollout inputs.

Architecture (512 threads / 16 warps per CTA, ``CtaGroup.TWO`` cluster ``(2, 1, 1)``,
up to 74 clusters / 148 SMs):
  - Warps 0..3  (128 threads, ``reg_sm=88``): Softmax WG — reads TMEM ``S`` (Cols 64..127),
    releases ``pipeline_s`` immediately after ``LDTM`` before ``exp2``/reduction, computes
    exact R128/KV32 online softmax with zero-temp ``fmax`` and packed ``FADD2`` binary sum
    tree, and writes disjoint 2-stage TMEM ``P0`` (Cols 0..31) / ``P1`` (Cols 32..63) +
    ``sAlpha``/``sStats``.
  - Warps 4..7  (128 threads, ``reg_corr=200``): Correction WG0 (``O_lo``: ``D[0..63, 128..191]``
    in Cols 128..255, ``G_lo`` in Cols 384..447 + 64 registers ``g_hi`` with zero SMEM spill
    during mainloop; independent 256-thread ``pipeline_o_lo`` cluster barrier; 2-pass coalesced
    BF16 O + exact ``mul.rn.f32`` LSE epilogue).
  - Warps 8..11 (128 threads, ``reg_corr=200``): Correction WG1 (``O_hi``: ``D[64..127, 192..255]``
    in Cols 256..383, ``G_hi`` in Cols 448..511 + 64 registers ``g_hi`` with zero SMEM spill;
    independent 256-thread ``pipeline_o_hi`` cluster barrier; 2-pass coalesced BF16 O epilogue).
  - Warp 12     (32 threads, leader CTA, ``reg_other=24``): MMA Warp — Split-D ``PV_lo`` /
    ``PV_hi`` (``(256, 128, 64)`` ``CtaGroup.TWO``) with ``QK(t+2)`` + ``s_prod.commit()``
    scheduled between ``PV_hi(0)`` and ``PV_lo(1)`` to overlap ``alpha1`` rescaling and give
    Softmax a full tile of slack, plus NaN-tail SMEM V row clearing via ``mapa.shared::cluster``.
  - Warp 13     (32 threads, ``reg_other=24``): TMA Load Warp — loads Q (``EVICT_FIRST``) and
    7-stage unified ``sKV`` ring (112 KB/CTA; single 3D TMA copy per page for paged K/V).
  - Warps 14..15 (64 threads, ``reg_other=24``): Idle reg-deallocated warps for 128-thread
    warpgroup register-pool alignment.
"""

from __future__ import annotations

from functools import partial
import math
from typing import Optional

import torch

try:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64, const_expr
    import cutlass.cute.nvgpu.tcgen05 as tcgen05
    from cutlass.cute.nvgpu import cpasync
    import cutlass.utils.blackwell_helpers as sm100_utils_basic
    from cutlass._mlir import ir as _ir
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op
    from cutlass import pipeline
    from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
    from flash_attn.cute import blackwell_helpers as sm100_utils
    from flash_attn.cute import pipeline as pipeline_custom
    from flash_attn.cute.pack_gqa import pack_gqa_layout
    from flash_attn.cute.cute_dsl_utils import to_cute_tensor, assume_tensor_aligned

    _HAS_CUTE_SM100 = True
except Exception:
    _HAS_CUTE_SM100 = False


HQ = 16
HKV = 8
GQA = 2
HEAD_DIM = 256
PAGE_SIZE = 16
WINDOW_SIZE = 1024
REGION_SIZE = 128
KV_CHUNK = 32
KV_TILE = 64
Q_TILE_CTA = 64
Q_TILE_CLUSTER = 128
Q_TILE = 64

# PTX cache_policy encodings for Blackwell TMA G2S transfers (streaming Q vs normal LRU K/V).
TMA_EVICT_FIRST = 0x12F0000000000000
TMA_EVICT_NORMAL = 0x1000000000000000
TMA_EVICT_LAST = 0x14F0000000000000


def _compiled_cache() -> dict[tuple, object]:
    cache = getattr(_compiled_cache, "_store", None)
    if cache is None:
        cache = {}
        _compiled_cache._store = cache
    return cache


def _is_sm100(device: Optional[torch.device] = None) -> bool:
    if not _HAS_CUTE_SM100 or not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
        return False
    from ...common.arch import is_sm100

    return bool(is_sm100(device))


def _mp_count(device: torch.device) -> int:
    from ...common.arch import sm_count

    return sm_count(device)


def _can_use_output_lse(
    output: Optional[torch.Tensor],
    lse: Optional[torch.Tensor],
) -> bool:
    if output is not None:
        if output.dtype != torch.bfloat16 or output.stride(-1) != 1 or (output.data_ptr() % 16) != 0:
            return False
        if any((output.stride(i) % 8) != 0 for i in range(output.ndim - 1)):
            return False
    if lse is not None:
        if lse.dtype != torch.float32 or lse.stride(-1) != 1 or (lse.data_ptr() % 4) != 0:
            return False
    return True


def can_use_fa4_contig(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    output: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
) -> bool:
    if not _is_sm100(q.device) or scale is None or float(scale) != 1.0:
        return False
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        return False
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        return False
    b, hq, lq, d = q.shape
    if hq != HQ or k.shape[1] != HKV or v.shape[1] != HKV or d != HEAD_DIM or k.shape[3] != HEAD_DIM or v.shape[3] != HEAD_DIM:
        return False
    if b <= 0 or lq <= 0 or k.shape[0] != b or v.shape[0] != b or k.shape[2] != v.shape[2] or k.shape[2] < lq:
        return False
    for t in (q, k, v):
        if t.stride(-1) != 1 or (t.data_ptr() % 16) != 0:
            return False
        if (t.stride(0) % 8) != 0 or (t.stride(1) % 8) != 0 or (t.stride(2) % 8) != 0:
            return False
    return _can_use_output_lse(output, lse)


def can_use_fa4_paged(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    max_query_len: int,
    scale: float,
    output: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
) -> bool:
    if not _is_sm100(query.device) or scale is None or float(scale) != 1.0 or int(max_query_len) <= 1:
        return False
    if query.dtype != torch.bfloat16 or key_cache.dtype != torch.bfloat16 or value_cache.dtype != torch.bfloat16:
        return False
    if query.ndim != 3 or key_cache.ndim != 4 or value_cache.ndim != 4:
        return False
    if query.shape[1] != HQ or query.shape[2] != HEAD_DIM:
        return False
    if key_cache.shape[1:] != (PAGE_SIZE, HKV, HEAD_DIM) or value_cache.shape[1:] != (PAGE_SIZE, HKV, HEAD_DIM):
        return False
    if query.stride(-1) != 1 or (query.data_ptr() % 16) != 0 or (query.stride(0) % 8) != 0 or (query.stride(1) % 8) != 0:
        return False
    for c in (key_cache, value_cache):
        if c.stride(-1) != 1 or (c.data_ptr() % 16) != 0:
            return False
        if (c.stride(0) % 8) != 0 or (c.stride(1) % 8) != 0 or (c.stride(2) % 8) != 0:
            return False
    return _can_use_output_lse(output, lse)


def can_use_fa4_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_query_len: int,
    scale: float,
    output: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
) -> bool:
    if not _is_sm100(q.device) or scale is None or float(scale) != 1.0 or int(max_query_len) < 1:
        return False
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        return False
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        return False
    total_q = q.shape[0]
    if total_q < 1 or tuple(q.shape[1:]) != (HQ, HEAD_DIM):
        return False
    if k.shape != (total_q, HKV, HEAD_DIM) or v.shape != (total_q, HKV, HEAD_DIM):
        return False
    if (
        cu_seqlens.ndim != 1
        or cu_seqlens.shape[0] < 2
        or cu_seqlens.dtype != torch.int32
        or cu_seqlens.device != q.device
        or not cu_seqlens.is_contiguous()
    ):
        return False
    for t in (q, k, v):
        if t.device != q.device or t.stride(-1) != 1 or (t.data_ptr() % 16) != 0:
            return False
        if (t.stride(0) % 8) != 0 or (t.stride(1) % 8) != 0:
            return False
    return _can_use_output_lse(output, lse)


if _HAS_CUTE_SM100:
    from ...common import cute_ptx_math as _cute_ptx_math
    from ...common.cute_ptx_math import (
        _div_approx as _div_approx_f32,
        _fma_rn as _fma_rn_f32,
        _mul_rn as _mul_rn_f32,
    )

    @dsl_user_op
    def _rcp_approx_f32(a: Float32, *, loc=None, ip=None) -> Float32:
        """Hoisted non-FTZ FP32 approximate reciprocal (matches ``div.approx.f32`` 0-ULP in BF16)."""
        f32 = _ir.F32Type.get()
        return Float32(
            llvm.inline_asm(
                f32,
                [a.ir_value(loc=loc, ip=ip)],
                "rcp.approx.f32 $0, $1;",
                "=f,f",
                has_side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @cute.jit
    def _st_cluster_zero_128(local_smem_addr: Int32):
        """Zero 16 bytes in the peer CTA's SMEM (``cta_rank ^ 1``) via ``mapa.shared::cluster``."""
        llvm.inline_asm(
            None,
            [local_smem_addr.ir_value()],
            "{\n"
            "  .reg .u32 rem;\n"
            "  mapa.shared::cluster.u32 rem, $0, 1;\n"
            "  st.shared::cluster.v4.u32 [rem], {0, 0, 0, 0};\n"
            "}",
            "r",
            has_side_effects=True,
        )

    @cute.jit
    def _fence_cluster_async():
        llvm.inline_asm(
            None,
            [],
            "fence.proxy.async.shared::cluster;",
            "",
            has_side_effects=True,
        )

    @cute.jit
    def _fmax32(t: cute.Tensor, base: int) -> Float32:
        m0 = cute.arch.fmax(cute.arch.fmax(t[base + 0], t[base + 1]), cute.arch.fmax(t[base + 2], t[base + 3]))
        m1 = cute.arch.fmax(cute.arch.fmax(t[base + 4], t[base + 5]), cute.arch.fmax(t[base + 6], t[base + 7]))
        m2 = cute.arch.fmax(cute.arch.fmax(t[base + 8], t[base + 9]), cute.arch.fmax(t[base + 10], t[base + 11]))
        m3 = cute.arch.fmax(cute.arch.fmax(t[base + 12], t[base + 13]), cute.arch.fmax(t[base + 14], t[base + 15]))
        m4 = cute.arch.fmax(cute.arch.fmax(t[base + 16], t[base + 17]), cute.arch.fmax(t[base + 18], t[base + 19]))
        m5 = cute.arch.fmax(cute.arch.fmax(t[base + 20], t[base + 21]), cute.arch.fmax(t[base + 22], t[base + 23]))
        m6 = cute.arch.fmax(cute.arch.fmax(t[base + 24], t[base + 25]), cute.arch.fmax(t[base + 26], t[base + 27]))
        m7 = cute.arch.fmax(cute.arch.fmax(t[base + 28], t[base + 29]), cute.arch.fmax(t[base + 30], t[base + 31]))
        q0 = cute.arch.fmax(cute.arch.fmax(m0, m1), cute.arch.fmax(m2, m3))
        q1 = cute.arch.fmax(cute.arch.fmax(m4, m5), cute.arch.fmax(m6, m7))
        return cute.arch.fmax(q0, q1)

    @cute.jit
    def _sum_kv32_tree(t: cute.Tensor, base: int) -> Float32:
        """Exact binary sum tree matching Triton ``mma.sync [1,4]`` ``tl.sum(p, axis=1)`` via packed FADD2."""
        s0, s1 = cute.arch.add_packed_f32x2((t[base + 0], t[base + 2]), (t[base + 1], t[base + 3]))
        s2, s3 = cute.arch.add_packed_f32x2((t[base + 4], t[base + 6]), (t[base + 5], t[base + 7]))
        u0, u1 = cute.arch.add_packed_f32x2((s0, s1), (s2, s3))
        s4, s5 = cute.arch.add_packed_f32x2((t[base + 8], t[base + 10]), (t[base + 9], t[base + 11]))
        s6, s7 = cute.arch.add_packed_f32x2((t[base + 12], t[base + 14]), (t[base + 13], t[base + 15]))
        u2, u3 = cute.arch.add_packed_f32x2((s4, s5), (s6, s7))
        t0, t1 = cute.arch.add_packed_f32x2((u0, u2), (u1, u3))
        s8, s9 = cute.arch.add_packed_f32x2((t[base + 16], t[base + 18]), (t[base + 17], t[base + 19]))
        s10, s11 = cute.arch.add_packed_f32x2((t[base + 20], t[base + 22]), (t[base + 21], t[base + 23]))
        u4, u5 = cute.arch.add_packed_f32x2((s8, s9), (s10, s11))
        s12, s13 = cute.arch.add_packed_f32x2((t[base + 24], t[base + 26]), (t[base + 25], t[base + 27]))
        s14, s15 = cute.arch.add_packed_f32x2((t[base + 28], t[base + 30]), (t[base + 29], t[base + 31]))
        u6, u7 = cute.arch.add_packed_f32x2((s12, s13), (s14, s15))
        t2, t3 = cute.arch.add_packed_f32x2((u4, u6), (u5, u7))
        w0, w1 = cute.arch.add_packed_f32x2((t0, t1), (t2, t3))
        return w0 + w1

    class Gemma4SwaForwardSm100:
        """SM100 2-CTA warp-specialized persistent contiguous SWA kernel (Q_TILE=128, >128K)."""

        def __init__(
            self,
            kv_stage: int = 7,
            evict_kv: bool = False,
            group_m: int = 8,
            num_clusters_cap: int = 74,
            reg_sm: int = 88,
            reg_corr: int = 200,
            reg_other: int = 24,
        ):
            self.kv_stage = min(int(kv_stage), 7)
            self.evict_kv = evict_kv
            self.group_m = group_m
            self.num_clusters_cap = num_clusters_cap
            self.reg_sm = reg_sm
            self.reg_corr = reg_corr
            self.reg_other = reg_other
            self.mma_tiler_qk = (256, KV_TILE, HEAD_DIM)
            self.mma_tiler_pv_256 = (256, HEAD_DIM, KV_TILE)
            self.mma_tiler_pv_128 = (256, 128, KV_TILE)
            self.shared_storage = None

        @cute.jit
        def forward_contig(
            self,
            mQ: cute.Tensor,
            mK: cute.Tensor,
            mV: cute.Tensor,
            mO: cute.Tensor,
            mLSE: cute.Tensor,
            stream,
        ):
            mQ, mK, mV, mO = [assume_tensor_aligned(t) for t in (mQ, mK, mV, mO)]
            mQ_t = cute.make_tensor(mQ.iterator, cute.select(mQ.layout, mode=[2, 3, 1, 0]))
            mQ_p = pack_gqa_layout(mQ_t, GQA, HKV, head_idx=2)
            mK_t = cute.make_tensor(mK.iterator, cute.select(mK.layout, mode=[2, 3, 1, 0]))
            mV_t = cute.make_tensor(mV.iterator, cute.select(mV.layout, mode=[3, 2, 1, 0]))
            mO_t = cute.make_tensor(mO.iterator, cute.select(mO.layout, mode=[2, 3, 1, 0]))
            mO_p = pack_gqa_layout(mO_t, GQA, HKV, head_idx=2)
            mLSE_t = cute.make_tensor(mLSE.iterator, cute.select(mLSE.layout, mode=[2, 1, 0]))
            mLSE_p = pack_gqa_layout(mLSE_t, GQA, HKV, head_idx=1)

            cta_group = tcgen05.CtaGroup.TWO
            mma_qk = sm100_utils_basic.make_trivial_tiled_mma(
                cutlass.BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
                Float32,
                cta_group,
                (256, KV_TILE),
            )
            mma_pv256 = sm100_utils_basic.make_trivial_tiled_mma(
                cutlass.BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.MN,
                Float32,
                cta_group,
                (256, HEAD_DIM),
                tcgen05.OperandSource.TMEM,
            )
            mma_pv128 = sm100_utils_basic.make_trivial_tiled_mma(
                cutlass.BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.MN,
                Float32,
                cta_group,
                (256, 128),
                tcgen05.OperandSource.TMEM,
            )

            sQ_l = sm100_utils_basic.make_smem_layout_a(mma_qk, self.mma_tiler_qk, cutlass.BFloat16, 1)
            sK_l = sm100_utils_basic.make_smem_layout_b(mma_qk, self.mma_tiler_qk, cutlass.BFloat16, self.kv_stage)
            sV256_l = sm100_utils_basic.make_smem_layout_b(mma_pv256, self.mma_tiler_pv_256, cutlass.BFloat16, self.kv_stage)
            sV128_l = sm100_utils_basic.make_smem_layout_b(
                mma_pv128, self.mma_tiler_pv_128, cutlass.BFloat16, self.kv_stage * 2
            )
            tP_l_2 = sm100_utils_basic.make_smem_layout_a(mma_pv128, self.mma_tiler_pv_128, cutlass.BFloat16, 2)

            cta_layout_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (mma_qk.thr_id.shape,))
            tma_op = cpasync.CopyBulkTensorTileG2SOp(cta_group)
            tma_Q, gQ = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mQ_p, cute.select(sQ_l, mode=[0, 1, 2]), self.mma_tiler_qk, mma_qk, cta_layout_vmnk.shape
            )
            tma_K, gK = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mK_t, cute.select(sK_l, mode=[0, 1, 2]), self.mma_tiler_qk, mma_qk, cta_layout_vmnk.shape
            )
            tma_V, gV = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mV_t, cute.select(sV256_l, mode=[0, 1, 2]), self.mma_tiler_pv_256, mma_pv256, cta_layout_vmnk.shape
            )

            kv_stage = self.kv_stage

            @cute.struct
            class SharedStorage:
                mbar_q: cute.struct.MemRange[Int64, 2]
                mbar_kv: cute.struct.MemRange[Int64, kv_stage * 2]
                mbar_s: cute.struct.MemRange[Int64, 2]
                mbar_p: cute.struct.MemRange[Int64, 4]
                mbar_meta: cute.struct.MemRange[Int64, 4]
                mbar_o_lo: cute.struct.MemRange[Int64, 2]
                mbar_o_hi: cute.struct.MemRange[Int64, 2]
                tmem_dealloc_mbar: Int64
                tmem_holding: Int32
                sAlpha: cute.struct.Align[cute.struct.MemRange[Float32, 2 * 2 * 128], 16]
                sStats: cute.struct.Align[cute.struct.MemRange[Float32, 2 * 2 * 128], 16]
                sO_epilog: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, 2 * 128 * 72], 16]
                sQ: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sQ_l)], 1024]
                sKV: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sK_l)], 1024]

            self.shared_storage = SharedStorage
            max_q_len = mQ.shape[2]
            num_batches = mQ.shape[0]
            max_m_blocks_2cta = cute.ceil_div(max_q_len, Q_TILE_CLUSTER)
            total_clusters = num_batches * HKV * max_m_blocks_2cta
            num_clusters = cutlass.min(self.num_clusters_cap, total_clusters)

            self.kernel(
                mma_qk,
                mma_pv256,
                mma_pv128,
                tma_Q,
                gQ,
                tma_K,
                gK,
                tma_V,
                gV,
                mO_p,
                mLSE_p,
                max_q_len,
                num_batches,
                mK.shape[2],
                sQ_l,
                sK_l,
                sV256_l,
                sV128_l,
                tP_l_2,
            ).launch(
                grid=(num_clusters * 2, 1, 1),
                block=(512, 1, 1),
                cluster=(2, 1, 1),
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.jit
        def _corr_wg(
            self,
            wg_half: cutlass.Constexpr,
            local_c,
            cta_rank,
            cluster_id,
            num_clusters,
            padded_work,
            group_stride,
            unit_stride,
            num_groups,
            group_m_eff,
            max_q_len,
            contig_kv_len,
            mO_p,
            mLSE_p,
            thr_mma_pv,
            tOAcc_half,
            tGAcc_half,
            sAlpha,
            sStats,
            sO_wg,
            pipeline_meta,
            pipeline_o,
        ):
            tmem_load_64 = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(64)), Float32)
            tmem_store_64 = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(64)), Float32)
            chunk64 = cute.make_layout((128, 64))
            tOcO_64 = cute.composition(
                thr_mma_pv.partition_C(cute.make_identity_tensor((256, 128)))[(None, None), 0, 0], chunk64
            )
            tOtO_64 = cute.composition(tOAcc_half, chunk64)
            tGtG_64 = cute.composition(tGAcc_half, chunk64)
            thr_ld = tcgen05.make_tmem_copy(tmem_load_64, tOtO_64).get_slice(local_c)
            thr_st = tcgen05.make_tmem_copy(tmem_store_64, tOtO_64).get_slice(local_c)
            tOtO_t2r_0 = thr_ld.partition_S(tOtO_64)
            tOtO_t2r_1 = thr_ld.partition_S(cute.make_tensor(tOtO_64.iterator + 64, tOtO_64.layout))
            tOtO_r2t_0 = thr_st.partition_D(tOtO_64)
            tOtO_r2t_1 = thr_st.partition_D(cute.make_tensor(tOtO_64.iterator + 64, tOtO_64.layout))
            tGtG_t2r = thr_ld.partition_S(tGtG_64)
            tGtG_r2t = thr_st.partition_D(tGtG_64)
            o64_shape = thr_ld.partition_D(tOcO_64).shape

            copy_gO_128 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128)
            copy_sO_128 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128)
            tmp4 = cute.make_rmem_tensor((4,), Float32)
            o_bf8 = cute.make_tensor(cute.recast_ptr(tmp4.iterator, dtype=cutlass.BFloat16), (8,))

            g_hi = cute.make_rmem_tensor((64,), Float32)
            pbuf = cute.make_rmem_tensor((128,), Float32)
            pbuf_lo = cute.make_tensor(pbuf.iterator, o64_shape)
            pbuf_hi = cute.make_tensor(pbuf.iterator + 64, o64_shape)

            meta_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
            o_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

            work_id = cluster_id
            while work_id < padded_work:
                group_id = work_id // group_stride
                rem0 = work_id - group_id * group_stride
                batch_idx = rem0 // unit_stride
                rem1 = rem0 - batch_idx * unit_stride
                m_sub = rem1 // HKV
                kv_head = rem1 - m_sub * HKV
                m_block_2cta = (num_groups - 1 - group_id) * group_m_eff + (group_m_eff - 1 - m_sub)
                m_block = m_block_2cta * 2 + cta_rank
                req_q_len = max_q_len
                kv_len = contig_kv_len
                context_len = kv_len - req_q_len

                if m_block_2cta * Q_TILE_CLUSTER < req_q_len:
                    c_last_q = cutlass.min(req_q_len - 1, m_block_2cta * Q_TILE_CLUSTER + 127)
                    first_visible = cutlass.max(0, context_len + m_block_2cta * Q_TILE_CLUSTER - WINDOW_SIZE + 1)
                    last_visible = cutlass.min(kv_len - 1, context_len + c_last_q)

                    if first_visible <= last_visible:
                        first_kv64 = first_visible // KV_TILE
                        num_kv64 = (last_visible // KV_TILE) - first_kv64 + 1
                        merged_m = Float32(-Float32.inf)
                        merged_l = Float32(0.0)
                        r_idx = Int32(0)
                        g_hi.fill(Float32(0.0))

                        for t in cutlass.range(0, num_kv64, unroll=1):
                            kv64_idx = first_kv64 + t
                            is_r_start_0 = (t == 0) or ((kv64_idx & 1) == 0)
                            is_r_end_1 = (t == num_kv64 - 1) or ((kv64_idx & 1) == 1)

                            pipeline_meta.consumer_wait(meta_cons)
                            m_idx = meta_cons.index
                            alpha0 = sAlpha[m_idx, 0, local_c]
                            alpha1 = sAlpha[m_idx, 1, local_c]
                            r_m = Float32(-Float32.inf)
                            r_l = Float32(0.0)
                            if is_r_end_1:
                                r_m = sStats[m_idx, 0, local_c]
                                r_l = sStats[m_idx, 1, local_c]
                            pipeline_meta.consumer_release(meta_cons)
                            meta_cons.advance()

                            if not is_r_start_0:
                                pipeline_o.consumer_wait(o_cons)
                                if cute.arch.vote_any_sync(alpha0 != Float32(1.0)):
                                    a0p = (alpha0, alpha0)
                                    cute.copy(thr_ld, tOtO_t2r_0, pbuf_lo)
                                    cute.copy(thr_ld, tOtO_t2r_1, pbuf_hi)
                                    cute.arch.fence_view_async_tmem_load()
                                    for j in cutlass.range_constexpr(0, 128, 2):
                                        pbuf[j], pbuf[j + 1] = cute.arch.mul_packed_f32x2((pbuf[j], pbuf[j + 1]), a0p)
                                    cute.copy(thr_st, pbuf_lo, tOtO_r2t_0)
                                    cute.copy(thr_st, pbuf_hi, tOtO_r2t_1)
                                    cute.arch.fence_view_async_tmem_store()
                                pipeline_o.consumer_release(o_cons)
                                o_cons.advance()

                            pipeline_o.consumer_wait(o_cons)
                            if cute.arch.vote_any_sync(alpha1 != Float32(1.0)):
                                a1p = (alpha1, alpha1)
                                cute.copy(thr_ld, tOtO_t2r_0, pbuf_lo)
                                cute.copy(thr_ld, tOtO_t2r_1, pbuf_hi)
                                cute.arch.fence_view_async_tmem_load()
                                for j in cutlass.range_constexpr(0, 128, 2):
                                    pbuf[j], pbuf[j + 1] = cute.arch.mul_packed_f32x2((pbuf[j], pbuf[j + 1]), a1p)
                                cute.copy(thr_st, pbuf_lo, tOtO_r2t_0)
                                cute.copy(thr_st, pbuf_hi, tOtO_r2t_1)
                                cute.arch.fence_view_async_tmem_store()
                            pipeline_o.consumer_release(o_cons)
                            o_cons.advance()

                            if is_r_end_1:
                                m_next = cutlass.max(merged_m, r_m)
                                m_fin = m_next > Float32(-Float32.inf)
                                m_safe = m_next if m_fin else Float32(0.0)
                                m_a = (
                                    cute.math.exp2(merged_m - m_safe, fastmath=True)
                                    if (merged_m > Float32(-Float32.inf))
                                    else Float32(0.0)
                                )
                                m_b = (
                                    cute.math.exp2(r_m - m_safe, fastmath=True)
                                    if (r_m > Float32(-Float32.inf))
                                    else Float32(0.0)
                                )
                                merged_l = merged_l * m_a + r_l * m_b
                                ma_p = (m_a, m_a)
                                mb_p = (m_b, m_b)

                                pipeline_o.consumer_wait(o_cons)
                                cute.copy(thr_ld, tOtO_t2r_0, pbuf_lo)
                                cute.copy(thr_ld, tOtO_t2r_1, pbuf_hi)
                                cute.arch.fence_view_async_tmem_load()
                                pipeline_o.consumer_release(o_cons)
                                o_cons.advance()

                                if r_idx == 0:
                                    for j in cutlass.range_constexpr(0, 64, 2):
                                        g_hi[j], g_hi[j + 1] = cute.arch.mul_packed_f32x2(
                                            (pbuf[64 + j], pbuf[64 + j + 1]), mb_p
                                        )
                                    for j in cutlass.range_constexpr(0, 64, 2):
                                        pbuf[j], pbuf[j + 1] = cute.arch.mul_packed_f32x2((pbuf[j], pbuf[j + 1]), mb_p)
                                    cute.copy(thr_st, pbuf_lo, tGtG_r2t)
                                else:
                                    for j in cutlass.range_constexpr(0, 64, 2):
                                        x0, x1 = cute.arch.mul_packed_f32x2((pbuf[64 + j], pbuf[64 + j + 1]), mb_p)
                                        g_hi[j], g_hi[j + 1] = cute.arch.fma_packed_f32x2(
                                            (g_hi[j], g_hi[j + 1]), ma_p, (x0, x1)
                                        )
                                    cute.copy(thr_ld, tGtG_t2r, pbuf_hi)
                                    for j in cutlass.range_constexpr(0, 64, 2):
                                        pbuf[j], pbuf[j + 1] = cute.arch.mul_packed_f32x2((pbuf[j], pbuf[j + 1]), mb_p)
                                    cute.arch.fence_view_async_tmem_load()
                                    for j in cutlass.range_constexpr(0, 64, 2):
                                        pbuf[64 + j], pbuf[64 + j + 1] = cute.arch.fma_packed_f32x2(
                                            (pbuf[64 + j], pbuf[64 + j + 1]), ma_p, (pbuf[j], pbuf[j + 1])
                                        )
                                    cute.copy(thr_st, pbuf_hi, tGtG_r2t)
                                cute.arch.fence_view_async_tmem_store()
                                merged_m = m_next if m_fin else Float32(-Float32.inf)
                                r_idx += 1

                        q_pos = m_block * Q_TILE_CTA + local_c // 2
                        h_pair = local_c & 1
                        q_valid = q_pos < req_q_len
                        warp_has_valid_q = cute.arch.vote_any_sync(q_valid)
                        if warp_has_valid_q:
                            inv_l_rcp = _rcp_approx_f32(merged_l)
                            rcp_p = (inv_l_rcp, inv_l_rcp)
                            if const_expr(wg_half == 0):
                                if q_valid:
                                    LN2 = Float32(0.6931471805599453)
                                    lse_val = _mul_rn_f32(merged_m, LN2) + cute.math.log(merged_l, fastmath=False)
                                    mLSE_p[(h_pair, q_pos), kv_head, batch_idx] = lse_val
                            cute.copy(thr_ld, tGtG_t2r, pbuf_lo)
                            lane_w = local_c & 31
                            warp_base = (local_c >> 5) * 32
                            row_off4 = lane_w >> 3
                            d8 = lane_w & 7
                            for b in cutlass.range_constexpr(8):
                                for j in cutlass.range_constexpr(0, 8, 2):
                                    y0, y1 = cute.arch.mul_packed_f32x2(
                                        (g_hi[b * 8 + j], g_hi[b * 8 + j + 1]), rcp_p
                                    )
                                    o_bf8[j], o_bf8[j + 1] = cutlass.BFloat16(y0), cutlass.BFloat16(y1)
                                cute.copy(copy_sO_128, o_bf8, sO_wg[local_c, b, None])
                            cute.arch.sync_warp()
                            d_vec_hi = 16 + (8 if const_expr(wg_half == 1) else 0) + d8
                            for rr in cutlass.range_constexpr(0, 32, 4):
                                rlc = warp_base + rr + row_off4
                                q_r = m_block * Q_TILE_CTA + rlc // 2
                                hp_r = rlc & 1
                                if q_r < req_q_len:
                                    gO_v8 = cute.tiled_divide(mO_p[(hp_r, q_r), None, kv_head, batch_idx], (8,))
                                    cute.copy(copy_sO_128, sO_wg[rlc, d8, None], o_bf8)
                                    cute.copy(copy_gO_128, o_bf8, gO_v8[None, d_vec_hi])
                            cute.arch.sync_warp()

                            cute.arch.fence_view_async_tmem_load()
                            for b in cutlass.range_constexpr(8):
                                for j in cutlass.range_constexpr(0, 8, 2):
                                    y0, y1 = cute.arch.mul_packed_f32x2(
                                        (pbuf[b * 8 + j], pbuf[b * 8 + j + 1]), rcp_p
                                    )
                                    o_bf8[j], o_bf8[j + 1] = cutlass.BFloat16(y0), cutlass.BFloat16(y1)
                                cute.copy(copy_sO_128, o_bf8, sO_wg[local_c, b, None])
                            cute.arch.sync_warp()
                            d_vec_lo = (8 if const_expr(wg_half == 1) else 0) + d8
                            for rr in cutlass.range_constexpr(0, 32, 4):
                                rlc = warp_base + rr + row_off4
                                q_r = m_block * Q_TILE_CTA + rlc // 2
                                hp_r = rlc & 1
                                if q_r < req_q_len:
                                    gO_v8 = cute.tiled_divide(mO_p[(hp_r, q_r), None, kv_head, batch_idx], (8,))
                                    cute.copy(copy_sO_128, sO_wg[rlc, d8, None], o_bf8)
                                    cute.copy(copy_gO_128, o_bf8, gO_v8[None, d_vec_lo])
                            cute.arch.sync_warp()
                work_id += num_clusters

        @cute.kernel
        def kernel(
            self,
            tiled_mma_qk,
            tiled_mma_pv256,
            tiled_mma_pv,
            tma_Q,
            mQ_p,
            tma_K,
            mK_t,
            tma_V,
            mV_t,
            mO_p,
            mLSE_p,
            max_q_len,
            num_batches,
            contig_kv_len,
            sQ_l,
            sK_l,
            sV256_l,
            sV128_l,
            tP_l_2,
        ):
            tidx = cute.arch.thread_idx()[0]
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            bidx = cute.arch.block_idx()[0]
            num_ctas = cute.arch.grid_dim()[0]
            cluster_id = bidx >> 1
            num_clusters = num_ctas >> 1
            cta_rank = bidx & 1
            is_leader_cta = cta_rank == 0

            if warp_idx == 13:
                cpasync.prefetch_descriptor(tma_Q)
                cpasync.prefetch_descriptor(tma_K)
                cpasync.prefetch_descriptor(tma_V)

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            sQ = storage.sQ.get_tensor(sQ_l.outer, swizzle=sQ_l.inner)
            sK = storage.sKV.get_tensor(sK_l.outer, swizzle=sK_l.inner)
            sV = cute.make_tensor(cute.recast_ptr(sK.iterator, sV128_l.inner, dtype=cutlass.BFloat16), sV128_l.outer)
            sV256 = cute.make_tensor(cute.recast_ptr(sK.iterator, sV256_l.inner, dtype=cutlass.BFloat16), sV256_l.outer)
            sAlpha = storage.sAlpha.get_tensor(cute.make_layout((2, 2, 128), stride=(256, 128, 1)))
            sStats = storage.sStats.get_tensor(cute.make_layout((2, 2, 128), stride=(256, 128, 1)))
            sO_all = storage.sO_epilog.get_tensor(cute.make_layout((2, 128, 8, 8), stride=(128 * 72, 72, 8, 1)))

            cta_layout_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma_qk.thr_id.shape,))
            ThreadGrp = partial(pipeline.CooperativeGroup, pipeline.Agent.Thread)
            tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=416)
            tmem = cutlass.utils.TmemAllocator(
                storage.tmem_holding,
                barrier_for_retrieve=tmem_alloc_barrier,
                allocator_warp_id=12,
                is_two_cta=True,
                two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar,
            )
            pipeline_q = pipeline_custom.PipelineTmaUmma.create(
                barrier_storage=storage.mbar_q.data_ptr(),
                num_stages=1,
                producer_group=ThreadGrp(1),
                consumer_group=ThreadGrp(1),
                tx_count=2 * 128 * 256 * 2,
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
            pipeline_kv = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.mbar_kv.data_ptr(),
                num_stages=self.kv_stage,
                producer_group=ThreadGrp(1),
                consumer_group=ThreadGrp(1),
                tx_count=2 * 32 * 256 * 2,
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
            pipeline_s = pipeline_custom.PipelineUmmaAsync.create(
                barrier_storage=storage.mbar_s.data_ptr(),
                num_stages=1,
                producer_group=ThreadGrp(1),
                consumer_group=ThreadGrp(128 * 2),
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
            pipeline_p = pipeline_custom.PipelineAsyncUmma.create(
                barrier_storage=storage.mbar_p.data_ptr(),
                num_stages=2,
                producer_group=ThreadGrp(128 * 2),
                consumer_group=ThreadGrp(1),
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
            pipeline_meta = pipeline_custom.PipelineAsync.create(
                barrier_storage=storage.mbar_meta.data_ptr(),
                num_stages=2,
                producer_group=ThreadGrp(128),
                consumer_group=ThreadGrp(256),
                defer_sync=True,
            )
            pipeline_o_lo = pipeline_custom.PipelineUmmaAsync.create(
                barrier_storage=storage.mbar_o_lo.data_ptr(),
                num_stages=1,
                producer_group=ThreadGrp(1),
                consumer_group=ThreadGrp(128 * 2),
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
            pipeline_o_hi = pipeline_custom.PipelineUmmaAsync.create(
                barrier_storage=storage.mbar_o_hi.data_ptr(),
                num_stages=1,
                producer_group=ThreadGrp(1),
                consumer_group=ThreadGrp(128 * 2),
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
            pipeline_init_arrive(cluster_shape_mn=cta_layout_vmnk, is_relaxed=True)
            pipeline_init_wait(cluster_shape_mn=cta_layout_vmnk)

            thr_mma_qk = tiled_mma_qk.get_slice(cta_rank)
            thr_mma_pv256 = tiled_mma_pv256.get_slice(cta_rank)
            thr_mma_pv = tiled_mma_pv.get_slice(cta_rank)
            tStS_shape = thr_mma_qk.partition_shape_C((256, KV_TILE))
            tStS = thr_mma_qk.make_fragment_C(cute.append(tStS_shape, 2))
            tS_gemm = tStS[None, None, None, 1]

            tO_half_shape = thr_mma_pv.partition_shape_C((256, 128))
            tOtO_base = thr_mma_pv.make_fragment_C(cute.append(tO_half_shape, 1))
            tOtO_lo = cute.make_tensor(tOtO_base.iterator + 128, tOtO_base.layout)
            tOtO_hi = cute.make_tensor(tOtO_base.iterator + 256, tOtO_base.layout)
            tGtG_lo = cute.make_tensor(tOtO_base.iterator + 384, tOtO_base.layout)
            tGtG_hi = cute.make_tensor(tOtO_base.iterator + 448, tOtO_base.layout)
            tO_gemm_lo = tOtO_lo[None, None, None, 0]
            tO_gemm_hi = tOtO_hi[None, None, None, 0]

            tP_all = cute.make_tensor(cute.recast_ptr(tStS.iterator, dtype=cutlass.BFloat16), tP_l_2.outer)
            tOrP_all = thr_mma_pv.make_fragment_A(tP_all)
            tOrP_0 = tOrP_all[None, None, None, 0]
            tOrP_1 = tOrP_all[None, None, None, 1]
            tSrQ = thr_mma_qk.make_fragment_A(sQ)
            tSrK = thr_mma_qk.make_fragment_B(sK)
            tOrV = thr_mma_pv.make_fragment_B(sV)

            max_m_blocks_2cta = (max_q_len + Q_TILE_CLUSTER - 1) // Q_TILE_CLUSTER
            group_m_eff = cutlass.min(Int32(self.group_m), max_m_blocks_2cta)
            num_groups = (max_m_blocks_2cta + group_m_eff - 1) // group_m_eff
            unit_stride = HKV * group_m_eff
            group_stride = num_batches * unit_stride
            padded_work = num_groups * group_stride
            LOG2E = Float32(1.4426950408889634)

            if warp_idx < 4:
                if const_expr(self.reg_sm < 128):
                    cute.arch.setmaxregister_decrease(self.reg_sm)
                elif const_expr(self.reg_sm > 128):
                    cute.arch.setmaxregister_increase(self.reg_sm)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(Float32)
                local_c = tidx
                tSAcc_P = tStS[(None, None), 0, 0, 0]
                tSAcc_S = tStS[(None, None), 0, 0, 1]
                tS32_l = cute.composition(tSAcc_S.layout, cute.make_layout((128, 32)))
                tS_c = [cute.make_tensor(tSAcc_S.iterator + c * 32, tS32_l) for c in range(2)]
                tmem_load_s = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32)
                thr_load_s = tcgen05.make_tmem_copy(tmem_load_s, tS_c[0]).get_slice(local_c)
                tStS_t2r = [thr_load_s.partition_S(tS_c[c]) for c in range(2)]
                tScS32 = cute.composition(
                    thr_mma_qk.partition_C(cute.make_identity_tensor((256, KV_TILE)))[(None, None), 0, 0],
                    cute.make_layout((128, 32)),
                )
                s32_shape = thr_load_s.partition_D(tScS32).shape

                tStP0 = cute.make_tensor(tSAcc_P.iterator, cute.composition(tSAcc_P.layout, cute.make_layout((128, 32))))
                tStP1 = cute.make_tensor(tSAcc_P.iterator + 32, cute.composition(tSAcc_P.layout, cute.make_layout((128, 32))))
                tP16_l = cute.composition(tStP0.layout, cute.make_layout((128, 16)))
                tP0_c = [cute.make_tensor(tStP0.iterator + c * 16, tP16_l) for c in range(2)]
                tP1_c = [cute.make_tensor(tStP1.iterator + c * 16, tP16_l) for c in range(2)]
                tmem_store_p = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(16)), Float32)
                thr_store_p = tcgen05.make_tmem_copy(tmem_store_p, tP0_c[0]).get_slice(local_c)
                tStP_r2t_0 = [thr_store_p.partition_D(tP0_c[c]) for c in range(2)]
                tStP_r2t_1 = [thr_store_p.partition_D(tP1_c[c]) for c in range(2)]
                p16_shape = thr_store_p.partition_S(cute.make_identity_tensor((128, 16))).shape

                tSrS0 = cute.make_rmem_tensor(s32_shape, Float32)
                tSrS1 = cute.make_rmem_tensor(s32_shape, Float32)
                tSrP0_f32 = cute.make_tensor(tSrS0.iterator, p16_shape)
                tSrP1_f32 = cute.make_tensor(tSrS1.iterator, p16_shape)
                tSrP0_bf = cute.make_tensor(cute.recast_ptr(tSrS0.iterator, dtype=cutlass.BFloat16), (32,))
                tSrP1_bf = cute.make_tensor(cute.recast_ptr(tSrS1.iterator, dtype=cutlass.BFloat16), (32,))
                log2e_pair = (LOG2E, LOG2E)

                s_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                p_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
                meta_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)

                work_id = cluster_id
                while work_id < padded_work:
                    group_id = work_id // group_stride
                    rem0 = work_id - group_id * group_stride
                    batch_idx = rem0 // unit_stride
                    rem1 = rem0 - batch_idx * unit_stride
                    m_sub = rem1 // HKV
                    m_block_2cta = (num_groups - 1 - group_id) * group_m_eff + (group_m_eff - 1 - m_sub)
                    m_block = m_block_2cta * 2 + cta_rank
                    req_q_len = max_q_len
                    kv_len = contig_kv_len
                    context_len = kv_len - req_q_len
                    if m_block_2cta * Q_TILE_CLUSTER < req_q_len:
                        c_last_q = cutlass.min(req_q_len - 1, m_block_2cta * Q_TILE_CLUSTER + 127)
                        first_visible = cutlass.max(0, context_len + m_block_2cta * Q_TILE_CLUSTER - WINDOW_SIZE + 1)
                        last_visible = cutlass.min(kv_len - 1, context_len + c_last_q)
                        if first_visible <= last_visible:
                            first_kv64 = first_visible // KV_TILE
                            last_kv64 = last_visible // KV_TILE
                            num_kv64 = last_kv64 - first_kv64 + 1
                            q_pos = m_block * Q_TILE_CTA + local_c // 2
                            q_abs = context_len + q_pos
                            q_valid = q_pos < req_q_len
                            left_lim = q_abs - WINDOW_SIZE + 1
                            right_lim = cutlass.min(kv_len - 1, q_abs)
                            region_m = Float32(-Float32.inf)
                            region_l = Float32(0.0)
                            for t in cutlass.range(0, num_kv64, unroll=1):
                                kv64_idx = first_kv64 + t
                                kv_base = kv64_idx * KV_TILE
                                is_r_start_0 = (t == 0) or ((kv64_idx & 1) == 0)
                                is_r_end_1 = (t == num_kv64 - 1) or ((kv64_idx & 1) == 1)
                                if is_r_start_0:
                                    region_m = Float32(-Float32.inf)
                                    region_l = Float32(0.0)
                                need_mask = (kv_base < left_lim) or (kv_base + 63 > right_lim)

                                pipeline_s.consumer_wait(s_cons)
                                cute.copy(thr_load_s, tStS_t2r[0], tSrS0)
                                cute.copy(thr_load_s, tStS_t2r[1], tSrS1)
                                cute.arch.fence_view_async_tmem_load()
                                pipeline_s.consumer_release(s_cons)
                                s_cons.advance()

                                for c in cutlass.range_constexpr(0, 32, 2):
                                    tSrS0[c], tSrS0[c + 1] = cute.arch.mul_packed_f32x2((tSrS0[c], tSrS0[c + 1]), log2e_pair)
                                if need_mask:
                                    for c in cutlass.range_constexpr(32):
                                        kpos0 = kv_base + c
                                        if (not q_valid) or (kpos0 < left_lim) or (kpos0 > right_lim):
                                            tSrS0[c] = Float32(-Float32.inf)
                                tile_max0 = _fmax32(tSrS0, 0)
                                next_m0 = cute.arch.fmax(region_m, tile_max0)
                                fin0 = next_m0 > Float32(-Float32.inf)
                                safe_m0 = next_m0 if fin0 else Float32(0.0)
                                alpha0 = (
                                    cute.math.exp2(region_m - safe_m0, fastmath=True)
                                    if (region_m > Float32(-Float32.inf))
                                    else Float32(0.0)
                                )
                                m0_p = (-safe_m0, -safe_m0)
                                for c in cutlass.range_constexpr(0, 32, 2):
                                    x0, x1 = cute.arch.add_packed_f32x2((tSrS0[c], tSrS0[c + 1]), m0_p)
                                    tSrS0[c] = cute.math.exp2(x0, fastmath=True)
                                    tSrS0[c + 1] = cute.math.exp2(x1, fastmath=True)
                                region_l = _fma_rn_f32(region_l, alpha0, _sum_kv32_tree(tSrS0, 0))
                                region_m = next_m0 if fin0 else Float32(-Float32.inf)
                                for c in cutlass.range_constexpr(0, 32, 2):
                                    a0 = tSrS0[c]
                                    b0 = tSrS0[c + 1]
                                    tSrP0_bf[c] = cutlass.BFloat16(a0)
                                    tSrP0_bf[c + 1] = cutlass.BFloat16(b0)

                                pipeline_p.producer_acquire(p_prod)
                                p_idx = p_prod.index
                                if p_idx == 0:
                                    cute.copy(thr_store_p, tSrP0_f32, tStP_r2t_0[0])
                                else:
                                    cute.copy(thr_store_p, tSrP0_f32, tStP_r2t_1[0])

                                for c in cutlass.range_constexpr(0, 32, 2):
                                    tSrS1[c], tSrS1[c + 1] = cute.arch.mul_packed_f32x2((tSrS1[c], tSrS1[c + 1]), log2e_pair)
                                if need_mask:
                                    for c in cutlass.range_constexpr(32):
                                        kpos1 = kv_base + 32 + c
                                        if (not q_valid) or (kpos1 < left_lim) or (kpos1 > right_lim):
                                            tSrS1[c] = Float32(-Float32.inf)
                                tile_max1 = _fmax32(tSrS1, 0)
                                next_m1 = cute.arch.fmax(region_m, tile_max1)
                                fin1 = next_m1 > Float32(-Float32.inf)
                                safe_m1 = next_m1 if fin1 else Float32(0.0)
                                alpha1 = (
                                    cute.math.exp2(region_m - safe_m1, fastmath=True)
                                    if (region_m > Float32(-Float32.inf))
                                    else Float32(0.0)
                                )
                                m1_p = (-safe_m1, -safe_m1)
                                for c in cutlass.range_constexpr(0, 32, 2):
                                    x0, x1 = cute.arch.add_packed_f32x2((tSrS1[c], tSrS1[c + 1]), m1_p)
                                    tSrS1[c] = cute.math.exp2(x0, fastmath=True)
                                    tSrS1[c + 1] = cute.math.exp2(x1, fastmath=True)
                                region_l = _fma_rn_f32(region_l, alpha1, _sum_kv32_tree(tSrS1, 0))
                                region_m = next_m1 if fin1 else Float32(-Float32.inf)
                                for c in cutlass.range_constexpr(0, 32, 2):
                                    a1 = tSrS1[c]
                                    b1 = tSrS1[c + 1]
                                    tSrP1_bf[c] = cutlass.BFloat16(a1)
                                    tSrP1_bf[c + 1] = cutlass.BFloat16(b1)
                                if p_idx == 0:
                                    cute.copy(thr_store_p, tSrP1_f32, tStP_r2t_0[1])
                                else:
                                    cute.copy(thr_store_p, tSrP1_f32, tStP_r2t_1[1])

                                pipeline_meta.producer_acquire(meta_prod)
                                m_idx = meta_prod.index
                                sAlpha[m_idx, 0, local_c] = alpha0
                                sAlpha[m_idx, 1, local_c] = alpha1
                                if is_r_end_1:
                                    sStats[m_idx, 0, local_c] = region_m
                                    sStats[m_idx, 1, local_c] = region_l
                                cute.arch.fence_view_async_tmem_store()
                                cute.arch.fence_view_async_shared()
                                pipeline_p.producer_commit(p_prod)
                                pipeline_meta.producer_commit(meta_prod)
                                p_prod.advance()
                                meta_prod.advance()
                    work_id += num_clusters
                tmem_alloc_barrier.arrive_and_wait()

            elif warp_idx < 8:
                cute.arch.setmaxregister_increase(self.reg_corr)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(Float32)
                self._corr_wg(
                    0,
                    tidx - 128,
                    cta_rank,
                    cluster_id,
                    num_clusters,
                    padded_work,
                    group_stride,
                    unit_stride,
                    num_groups,
                    group_m_eff,
                    max_q_len,
                    contig_kv_len,
                    mO_p,
                    mLSE_p,
                    thr_mma_pv,
                    tOtO_lo[(None, None), 0, 0, 0],
                    tGtG_lo[(None, None), 0, 0, 0],
                    sAlpha,
                    sStats,
                    sO_all[0, None, None, None],
                    pipeline_meta,
                    pipeline_o_lo,
                )
                tmem_alloc_barrier.arrive_and_wait()

            elif warp_idx < 12:
                cute.arch.setmaxregister_increase(self.reg_corr)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(Float32)
                self._corr_wg(
                    1,
                    tidx - 256,
                    cta_rank,
                    cluster_id,
                    num_clusters,
                    padded_work,
                    group_stride,
                    unit_stride,
                    num_groups,
                    group_m_eff,
                    max_q_len,
                    contig_kv_len,
                    mO_p,
                    mLSE_p,
                    thr_mma_pv,
                    tOtO_hi[(None, None), 0, 0, 0],
                    tGtG_hi[(None, None), 0, 0, 0],
                    sAlpha,
                    sStats,
                    sO_all[1, None, None, None],
                    pipeline_meta,
                    pipeline_o_hi,
                )
                tmem_alloc_barrier.arrive_and_wait()

            elif warp_idx == 12:
                cute.arch.setmaxregister_decrease(self.reg_other)
                tmem.allocate(512)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(Float32)
                if is_leader_cta:
                    lane = tidx & 31
                    peer_cta = lane >> 4
                    slab_w = (lane >> 3) & 1
                    vec_w = lane & 7
                    copy_s_128 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128)
                    zero_s_vec = cute.make_rmem_tensor((8,), cutlass.BFloat16)
                    zero_s_vec.fill(cutlass.BFloat16(0.0))
                    sV_row_view = cute.make_tensor(
                        sV.iterator,
                        cute.make_layout((self.kv_stage, 2, 4, 16, 8, 8), stride=(8192, 4096, 1024, 64, 8, 1)),
                    )
                    q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    kv_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.kv_stage)
                    s_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    p_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
                    o_lo_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    o_hi_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)

                    work_id = cluster_id
                    while work_id < padded_work:
                        group_id = work_id // group_stride
                        rem0 = work_id - group_id * group_stride
                        batch_idx = rem0 // unit_stride
                        rem1 = rem0 - batch_idx * unit_stride
                        m_sub = rem1 // HKV
                        m_block_2cta = (num_groups - 1 - group_id) * group_m_eff + (group_m_eff - 1 - m_sub)
                        req_q_len = max_q_len
                        kv_len = contig_kv_len
                        context_len = kv_len - req_q_len
                        if m_block_2cta * Q_TILE_CLUSTER < req_q_len:
                            c_last_q = cutlass.min(req_q_len - 1, m_block_2cta * Q_TILE_CLUSTER + 127)
                            first_visible = cutlass.max(0, context_len + m_block_2cta * Q_TILE_CLUSTER - WINDOW_SIZE + 1)
                            last_visible = cutlass.min(kv_len - 1, context_len + c_last_q)
                            if first_visible <= last_visible:
                                first_kv64 = first_visible // KV_TILE
                                last_kv64 = last_visible // KV_TILE
                                num_kv64 = last_kv64 - first_kv64 + 1

                                pipeline_q.consumer_wait(q_cons)
                                pipeline_s.producer_acquire(s_prod)
                                pipeline_kv.consumer_wait(kv_cons)
                                sm100_utils.gemm(
                                    tiled_mma_qk,
                                    tS_gemm,
                                    tCrA=tSrQ[None, None, None, 0],
                                    tCrB=tSrK[None, None, None, kv_cons.index],
                                    zero_init=True,
                                )
                                if num_kv64 == 1:
                                    pipeline_q.consumer_release(q_cons)
                                pipeline_s.producer_commit(s_prod)
                                s_prod.advance()
                                pipeline_kv.consumer_release(kv_cons)
                                kv_cons.advance()

                                if num_kv64 >= 2:
                                    pipeline_s.producer_acquire(s_prod)
                                    pipeline_kv.consumer_wait(kv_cons)
                                    sm100_utils.gemm(
                                        tiled_mma_qk,
                                        tS_gemm,
                                        tCrA=tSrQ[None, None, None, 0],
                                        tCrB=tSrK[None, None, None, kv_cons.index],
                                        zero_init=True,
                                    )
                                    if num_kv64 == 2:
                                        pipeline_q.consumer_release(q_cons)
                                    pipeline_s.producer_commit(s_prod)
                                    s_prod.advance()
                                    pipeline_kv.consumer_release(kv_cons)
                                    kv_cons.advance()

                                for t in cutlass.range(0, num_kv64, unroll=1):
                                    kv64_idx = first_kv64 + t
                                    is_r_start_0 = (t == 0) or ((kv64_idx & 1) == 0)
                                    kv_base = kv64_idx * KV_TILE

                                    pipeline_p.consumer_wait(p_cons)
                                    p_idx = p_cons.index
                                    pipeline_kv.consumer_wait(kv_cons)
                                    v_state = kv_cons.clone()
                                    vi = v_state.index
                                    kv_cons.advance()

                                    if kv_base + KV_TILE > kv_len:
                                        rem_v = cutlass.max(0, kv_len - kv_base)
                                        for r in cutlass.range(rem_v, KV_TILE, unroll=1):
                                            dst_t = sV_row_view[vi, slab_w, r >> 4, r & 15, vec_w, None]
                                            if peer_cta == 0:
                                                cute.copy(copy_s_128, zero_s_vec, dst_t)
                                            else:
                                                _st_cluster_zero_128(Int32(dst_t.iterator.toint()))
                                        cute.arch.sync_warp()
                                        cute.arch.fence_view_async_shared()
                                        _fence_cluster_async()

                                    tOrPi = tOrP_0 if p_idx == 0 else tOrP_1
                                    vi_lo = vi * 2
                                    vi_hi = vi * 2 + 1

                                    pipeline_o_lo.producer_acquire(o_lo_prod)
                                    tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, not is_r_start_0)
                                    cute.gemm(tiled_mma_pv, tO_gemm_lo, tOrPi[None, None, 0], tOrV[None, None, 0, vi_lo], tO_gemm_lo)
                                    tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                                    cute.gemm(tiled_mma_pv, tO_gemm_lo, tOrPi[None, None, 1], tOrV[None, None, 1, vi_lo], tO_gemm_lo)
                                    pipeline_o_lo.producer_commit(o_lo_prod)
                                    o_lo_prod.advance()

                                    pipeline_o_hi.producer_acquire(o_hi_prod)
                                    tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, not is_r_start_0)
                                    cute.gemm(tiled_mma_pv, tO_gemm_hi, tOrPi[None, None, 0], tOrV[None, None, 0, vi_hi], tO_gemm_hi)
                                    tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                                    cute.gemm(tiled_mma_pv, tO_gemm_hi, tOrPi[None, None, 1], tOrV[None, None, 1, vi_hi], tO_gemm_hi)
                                    pipeline_o_hi.producer_commit(o_hi_prod)
                                    o_hi_prod.advance()

                                    if t + 2 < num_kv64:
                                        pipeline_s.producer_acquire(s_prod)
                                        pipeline_kv.consumer_wait(kv_cons)
                                        sm100_utils.gemm(
                                            tiled_mma_qk,
                                            tS_gemm,
                                            tCrA=tSrQ[None, None, None, 0],
                                            tCrB=tSrK[None, None, None, kv_cons.index],
                                            zero_init=True,
                                        )
                                        if t + 2 == num_kv64 - 1:
                                            pipeline_q.consumer_release(q_cons)
                                        pipeline_s.producer_commit(s_prod)
                                        s_prod.advance()
                                        pipeline_kv.consumer_release(kv_cons)
                                        kv_cons.advance()

                                    pipeline_o_lo.producer_acquire(o_lo_prod)
                                    tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                                    cute.gemm(tiled_mma_pv, tO_gemm_lo, tOrPi[None, None, 2], tOrV[None, None, 2, vi_lo], tO_gemm_lo)
                                    cute.gemm(tiled_mma_pv, tO_gemm_lo, tOrPi[None, None, 3], tOrV[None, None, 3, vi_lo], tO_gemm_lo)
                                    pipeline_o_lo.producer_commit(o_lo_prod)
                                    o_lo_prod.advance()

                                    pipeline_o_hi.producer_acquire(o_hi_prod)
                                    tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                                    cute.gemm(tiled_mma_pv, tO_gemm_hi, tOrPi[None, None, 2], tOrV[None, None, 2, vi_hi], tO_gemm_hi)
                                    cute.gemm(tiled_mma_pv, tO_gemm_hi, tOrPi[None, None, 3], tOrV[None, None, 3, vi_hi], tO_gemm_hi)
                                    pipeline_o_hi.producer_commit(o_hi_prod)
                                    o_hi_prod.advance()

                                    pipeline_kv.consumer_release(v_state)
                                    pipeline_p.consumer_release(p_cons)
                                    p_cons.advance()
                                q_cons.advance()
                        work_id += num_clusters
                tmem.relinquish_alloc_permit()
                tmem_alloc_barrier.arrive_and_wait()
                tmem.free(tmem_ptr)

            elif warp_idx == 13:
                cute.arch.setmaxregister_decrease(self.reg_other)
                q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                kv_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.kv_stage)
                sQ_g = cute.group_modes(sQ[None, None, None, 0], 0, 3)
                cp_q = Int64(TMA_EVICT_FIRST)
                cp_kv = Int64(TMA_EVICT_LAST if self.evict_kv else TMA_EVICT_NORMAL)
                work_id = cluster_id
                while work_id < padded_work:
                    group_id = work_id // group_stride
                    rem0 = work_id - group_id * group_stride
                    batch_idx = rem0 // unit_stride
                    rem1 = rem0 - batch_idx * unit_stride
                    m_sub = rem1 // HKV
                    kv_head = rem1 - m_sub * HKV
                    m_block_2cta = (num_groups - 1 - group_id) * group_m_eff + (group_m_eff - 1 - m_sub)
                    req_q_len = max_q_len
                    kv_len = contig_kv_len
                    context_len = kv_len - req_q_len
                    if m_block_2cta * Q_TILE_CLUSTER < req_q_len:
                        c_last_q = cutlass.min(req_q_len - 1, m_block_2cta * Q_TILE_CLUSTER + 127)
                        first_visible = cutlass.max(0, context_len + m_block_2cta * Q_TILE_CLUSTER - WINDOW_SIZE + 1)
                        last_visible = cutlass.min(kv_len - 1, context_len + c_last_q)
                        if first_visible <= last_visible:
                            first_kv64 = first_visible // KV_TILE
                            last_kv64 = last_visible // KV_TILE
                            num_kv64 = last_kv64 - first_kv64 + 1
                            gQ_tile = cute.local_tile(mQ_p[None, None, kv_head, batch_idx], (256, 256), (m_block_2cta, 0))
                            tSgQ = thr_mma_qk.partition_A(gQ_tile)
                            tQsQ, tQgQ = cpasync.tma_partition(tma_Q, 0, cute.make_layout(1), sQ_g, cute.group_modes(tSgQ, 0, 3))
                            pipeline_q.producer_acquire(q_prod)
                            cute.copy(tma_Q, tQgQ, tQsQ, tma_bar_ptr=pipeline_q.producer_get_barrier(q_prod), cache_policy=cp_q)
                            q_prod.advance()

                            gK_all = cute.local_tile(mK_t[None, None, kv_head, batch_idx], (KV_TILE, 256), (None, 0))
                            tKsK, tKgK = cpasync.tma_partition(
                                tma_K,
                                0,
                                cute.make_layout(1),
                                cute.group_modes(sK, 0, 3),
                                cute.group_modes(thr_mma_qk.partition_B(gK_all), 0, 3),
                            )
                            gV_all = cute.local_tile(mV_t[None, None, kv_head, batch_idx], (256, KV_TILE), (0, None))
                            tVsV, tVgV = cpasync.tma_partition(
                                tma_V,
                                0,
                                cute.make_layout(1),
                                cute.group_modes(sV256, 0, 3),
                                cute.group_modes(thr_mma_pv256.partition_B(gV_all), 0, 3),
                            )
                            pipeline_kv.producer_acquire(kv_prod)
                            cute.copy(
                                tma_K,
                                tKgK[None, first_kv64],
                                tKsK[None, kv_prod.index],
                                tma_bar_ptr=pipeline_kv.producer_get_barrier(kv_prod),
                                cache_policy=cp_kv,
                            )
                            kv_prod.advance()
                            if num_kv64 >= 2:
                                pipeline_kv.producer_acquire(kv_prod)
                                cute.copy(
                                    tma_K,
                                    tKgK[None, first_kv64 + 1],
                                    tKsK[None, kv_prod.index],
                                    tma_bar_ptr=pipeline_kv.producer_get_barrier(kv_prod),
                                    cache_policy=cp_kv,
                                )
                                kv_prod.advance()
                            for t in cutlass.range(0, num_kv64, unroll=1):
                                pipeline_kv.producer_acquire(kv_prod)
                                cute.copy(
                                    tma_V,
                                    tVgV[None, first_kv64 + t],
                                    tVsV[None, kv_prod.index],
                                    tma_bar_ptr=pipeline_kv.producer_get_barrier(kv_prod),
                                    cache_policy=cp_kv,
                                )
                                kv_prod.advance()
                                if t + 2 < num_kv64:
                                    pipeline_kv.producer_acquire(kv_prod)
                                    cute.copy(
                                        tma_K,
                                        tKgK[None, first_kv64 + t + 2],
                                        tKsK[None, kv_prod.index],
                                        tma_bar_ptr=pipeline_kv.producer_get_barrier(kv_prod),
                                        cache_policy=cp_kv,
                                    )
                                    kv_prod.advance()
                    work_id += num_clusters
            else:
                cute.arch.setmaxregister_decrease(self.reg_other)

    class Gemma4SwaForward1CtaSm100:
        """SM100 1-CTA warp-specialized persistent SWA kernel (Q_TILE=64, 0-ULP, contig + paged)."""

        def __init__(
            self,
            is_paged: bool = False,
            is_varlen: bool = False,
            coalesce_pages: bool = False,
            kv_stage: int = 4,
            g_reg_len: int = 64,
            evict_kv: bool = False,
            group_m: int = 1,
            num_ctas_cap: int | None = None,
            reg_sm: int = 88,
            reg_corr: int = 200,
            reg_other: int = 24,
        ):
            from ...common.arch import sm_count

            self.is_paged = bool(is_paged)
            self.is_varlen = bool(is_varlen) and not self.is_paged
            self.is_ragged_q = self.is_paged or self.is_varlen
            self.coalesce_pages = bool(coalesce_pages) and bool(is_paged)
            self.kv_stage = min(int(kv_stage), 4)
            self.g_reg_len = g_reg_len
            self.evict_kv = evict_kv
            self.group_m = group_m
            self.num_ctas_cap = max(1, sm_count()) if num_ctas_cap is None else int(num_ctas_cap)
            self.reg_sm = reg_sm
            self.reg_corr = reg_corr
            self.reg_other = reg_other
            self.mma_tiler_qk = (128, KV_TILE, HEAD_DIM)
            self.mma_tiler_pv_256 = (128, HEAD_DIM, KV_TILE)
            self.mma_tiler_pv_128 = (128, 128, KV_TILE)
            self.shared_storage = None
            self.sO_row_bf16 = 40

        @cute.jit
        def forward_contig(
            self,
            mQ: cute.Tensor,
            mK: cute.Tensor,
            mV: cute.Tensor,
            mO: cute.Tensor,
            mLSE: cute.Tensor,
            stream,
        ):
            mQ, mK, mV, mO = [assume_tensor_aligned(t) for t in (mQ, mK, mV, mO)]
            mQ_t = cute.make_tensor(mQ.iterator, cute.select(mQ.layout, mode=[2, 3, 1, 0]))
            mQ_p = pack_gqa_layout(mQ_t, GQA, HKV, head_idx=2)
            mK_t = cute.make_tensor(mK.iterator, cute.select(mK.layout, mode=[2, 3, 1, 0]))
            mV_t = cute.make_tensor(mV.iterator, cute.select(mV.layout, mode=[3, 2, 1, 0]))
            mO_t = cute.make_tensor(mO.iterator, cute.select(mO.layout, mode=[2, 3, 1, 0]))
            mO_p = pack_gqa_layout(mO_t, GQA, HKV, head_idx=2)
            mLSE_t = cute.make_tensor(mLSE.iterator, cute.select(mLSE.layout, mode=[2, 1, 0]))
            mLSE_p = pack_gqa_layout(mLSE_t, GQA, HKV, head_idx=1)

            cta_group = tcgen05.CtaGroup.ONE
            mma_qk = sm100_utils_basic.make_trivial_tiled_mma(
                cutlass.BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
                Float32,
                cta_group,
                (128, KV_TILE),
            )
            mma_pv256 = sm100_utils_basic.make_trivial_tiled_mma(
                cutlass.BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.MN,
                Float32,
                cta_group,
                (128, HEAD_DIM),
                tcgen05.OperandSource.TMEM,
            )
            mma_pv128 = sm100_utils_basic.make_trivial_tiled_mma(
                cutlass.BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.MN,
                Float32,
                cta_group,
                (128, 128),
                tcgen05.OperandSource.TMEM,
            )

            sQ_l = sm100_utils_basic.make_smem_layout_a(mma_qk, self.mma_tiler_qk, cutlass.BFloat16, 1)
            sK_l = sm100_utils_basic.make_smem_layout_b(mma_qk, self.mma_tiler_qk, cutlass.BFloat16, self.kv_stage)
            sV256_l = sm100_utils_basic.make_smem_layout_b(mma_pv256, self.mma_tiler_pv_256, cutlass.BFloat16, self.kv_stage)
            sV128_l = sm100_utils_basic.make_smem_layout_b(
                mma_pv128, self.mma_tiler_pv_128, cutlass.BFloat16, self.kv_stage * 2
            )
            tP_l_2 = sm100_utils_basic.make_smem_layout_a(mma_pv128, self.mma_tiler_pv_128, cutlass.BFloat16, 2)

            cta_layout_vmnk = cute.make_layout((1, 1, 1, 1))
            tma_op = cpasync.CopyBulkTensorTileG2SOp(cta_group)
            tma_Q, gQ = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mQ_p, cute.select(sQ_l, mode=[0, 1, 2]), self.mma_tiler_qk, mma_qk, cta_layout_vmnk.shape
            )
            tma_K, gK = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mK_t, cute.select(sK_l, mode=[0, 1, 2]), self.mma_tiler_qk, mma_qk, cta_layout_vmnk.shape
            )
            tma_V, gV = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mV_t, cute.select(sV256_l, mode=[0, 1, 2]), self.mma_tiler_pv_256, mma_pv256, cta_layout_vmnk.shape
            )

            kv_stage = self.kv_stage
            sO_row_bf16 = self.sO_row_bf16

            @cute.struct
            class SharedStorage:
                sQ: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sQ_l)], 1024]
                sKV: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sK_l)], 1024]
                sO_epilog: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, 2 * 128 * sO_row_bf16], 16]
                sAlpha: cute.struct.Align[cute.struct.MemRange[Float32, 2 * 2 * 128], 16]
                sStats: cute.struct.Align[cute.struct.MemRange[Float32, 2 * 2 * 128], 16]
                mbar_q: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mbar_kv: cute.struct.Align[cute.struct.MemRange[Int64, kv_stage * 2], 8]
                mbar_s: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mbar_p: cute.struct.Align[cute.struct.MemRange[Int64, 4], 8]
                mbar_meta: cute.struct.Align[cute.struct.MemRange[Int64, 4], 8]
                mbar_o_lo: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mbar_o_hi: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                tmem_holding: Int32

            self.shared_storage = SharedStorage
            max_q_len = mQ.shape[2]
            num_batches = mQ.shape[0]
            max_m_blocks = cute.ceil_div(max_q_len, Q_TILE_CTA)
            num_ctas = cutlass.min(self.num_ctas_cap, num_batches * HKV * max_m_blocks)

            self.kernel(
                mma_qk,
                mma_pv256,
                mma_pv128,
                tma_Q,
                gQ,
                tma_K,
                gK,
                tma_V,
                gV,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                mO_p,
                mLSE_p,
                max_q_len,
                num_batches,
                mK.shape[2],
                sQ_l,
                sK_l,
                sV256_l,
                sV128_l,
                tP_l_2,
            ).launch(
                grid=(num_ctas, 1, 1),
                block=(512, 1, 1),
                smem=SharedStorage.size_in_bytes(),
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.jit
        def forward_paged(
            self,
            mQ: cute.Tensor,
            mKp: cute.Tensor,
            mVp: cute.Tensor,
            mQSL: cute.Tensor,
            mSL: cute.Tensor,
            mBT: cute.Tensor,
            mO: cute.Tensor,
            mLSE: cute.Tensor,
            max_q_len: Int32,
            stream,
        ):
            mQ, mKp, mVp, mO = [assume_tensor_aligned(t) for t in (mQ, mKp, mVp, mO)]
            mQ_t = cute.make_tensor(mQ.iterator, cute.select(mQ.layout, mode=[0, 2, 1]))
            mQ_p = pack_gqa_layout(mQ_t, GQA, HKV, head_idx=2)
            mO_t = cute.make_tensor(mO.iterator, cute.select(mO.layout, mode=[0, 2, 1]))
            mO_p = pack_gqa_layout(mO_t, GQA, HKV, head_idx=2)
            mLSE_t = cute.make_tensor(mLSE.iterator, cute.select(mLSE.layout, mode=[0, 1]))
            mLSE_p = pack_gqa_layout(mLSE_t, GQA, HKV, head_idx=1)

            cta_group = tcgen05.CtaGroup.ONE
            mma_qk = sm100_utils_basic.make_trivial_tiled_mma(
                cutlass.BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
                Float32,
                cta_group,
                (128, KV_TILE),
            )
            mma_pv256 = sm100_utils_basic.make_trivial_tiled_mma(
                cutlass.BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.MN,
                Float32,
                cta_group,
                (128, HEAD_DIM),
                tcgen05.OperandSource.TMEM,
            )
            mma_pv128 = sm100_utils_basic.make_trivial_tiled_mma(
                cutlass.BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.MN,
                Float32,
                cta_group,
                (128, 128),
                tcgen05.OperandSource.TMEM,
            )

            sQ_l = sm100_utils_basic.make_smem_layout_a(mma_qk, self.mma_tiler_qk, cutlass.BFloat16, 1)
            sK_l = sm100_utils_basic.make_smem_layout_b(mma_qk, self.mma_tiler_qk, cutlass.BFloat16, self.kv_stage)
            sV256_l = sm100_utils_basic.make_smem_layout_b(mma_pv256, self.mma_tiler_pv_256, cutlass.BFloat16, self.kv_stage)
            sV128_l = sm100_utils_basic.make_smem_layout_b(
                mma_pv128, self.mma_tiler_pv_128, cutlass.BFloat16, self.kv_stage * 2
            )
            tP_l_2 = sm100_utils_basic.make_smem_layout_a(mma_pv128, self.mma_tiler_pv_128, cutlass.BFloat16, 2)

            cta_layout_vmnk = cute.make_layout((1, 1, 1, 1))
            tma_op = cpasync.CopyBulkTensorTileG2SOp(cta_group)
            tma_Q, gQ = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mQ_p, cute.select(sQ_l, mode=[0, 1, 2]), self.mma_tiler_qk, mma_qk, cta_layout_vmnk.shape
            )
            mKp_3d = cute.make_tensor(
                mKp.iterator,
                cute.make_layout(
                    (PAGE_SIZE, 64, 4, HKV, mKp.shape[0]),
                    stride=(mKp.stride[1], 1, 64, mKp.stride[2], mKp.stride[0]),
                ),
            )
            mVp_3d = cute.make_tensor(
                mVp.iterator,
                cute.make_layout(
                    (64, PAGE_SIZE, 4, HKV, mVp.shape[0]),
                    stride=(1, mVp.stride[1], 64, mVp.stride[2], mVp.stride[0]),
                ),
            )
            sK_page_l = cute.make_composed_layout(sK_l.inner, 0, cute.make_layout((PAGE_SIZE, 64, 4), stride=(64, 1, 4096)))
            sV_page_l = cute.make_composed_layout(sV128_l.inner, 0, cute.make_layout((64, PAGE_SIZE, 4), stride=(1, 64, 4096)))
            tma_Kp, gKp = cpasync.make_tiled_tma_atom(tma_op, mKp_3d, sK_page_l, (PAGE_SIZE, 64, 4))
            tma_Vp, gVp = cpasync.make_tiled_tma_atom(tma_op, mVp_3d, sV_page_l, (64, PAGE_SIZE, 4))

            tma_Kc = None
            gKc = None
            tma_Vc = None
            gVc = None
            if const_expr(self.coalesce_pages):
                total_kv_toks = mKp.shape[0] * PAGE_SIZE
                mKc_3d = cute.make_tensor(
                    mKp.iterator,
                    cute.make_layout((total_kv_toks, 64, 4, HKV), stride=(mKp.stride[1], 1, 64, mKp.stride[2])),
                )
                mVc_3d = cute.make_tensor(
                    mVp.iterator,
                    cute.make_layout((64, total_kv_toks, 4, HKV), stride=(1, mVp.stride[1], 64, mVp.stride[2])),
                )
                sK_full_l = cute.make_composed_layout(sK_l.inner, 0, cute.make_layout((KV_TILE, 64, 4), stride=(64, 1, 4096)))
                sV_full_l = cute.make_composed_layout(sV128_l.inner, 0, cute.make_layout((64, KV_TILE, 4), stride=(1, 64, 4096)))
                tma_Kc, gKc = cpasync.make_tiled_tma_atom(tma_op, mKc_3d, sK_full_l, (KV_TILE, 64, 4))
                tma_Vc, gVc = cpasync.make_tiled_tma_atom(tma_op, mVc_3d, sV_full_l, (64, KV_TILE, 4))

            kv_stage = self.kv_stage
            sO_row_bf16 = self.sO_row_bf16

            @cute.struct
            class SharedStorage:
                sQ: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sQ_l)], 1024]
                sKV: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sK_l)], 1024]
                sO_epilog: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, 2 * 128 * sO_row_bf16], 16]
                sAlpha: cute.struct.Align[cute.struct.MemRange[Float32, 2 * 2 * 128], 16]
                sStats: cute.struct.Align[cute.struct.MemRange[Float32, 2 * 2 * 128], 16]
                mbar_q: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mbar_kv: cute.struct.Align[cute.struct.MemRange[Int64, kv_stage * 2], 8]
                mbar_s: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mbar_p: cute.struct.Align[cute.struct.MemRange[Int64, 4], 8]
                mbar_meta: cute.struct.Align[cute.struct.MemRange[Int64, 4], 8]
                mbar_o_lo: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mbar_o_hi: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                tmem_holding: Int32

            self.shared_storage = SharedStorage
            num_batches = mSL.shape[0]
            max_m_blocks = cute.ceil_div(max_q_len, Q_TILE_CTA)
            num_ctas = cutlass.min(self.num_ctas_cap, num_batches * HKV * max_m_blocks)

            self.kernel(
                mma_qk,
                mma_pv256,
                mma_pv128,
                tma_Q,
                gQ,
                None,
                None,
                None,
                None,
                tma_Kp,
                gKp,
                tma_Vp,
                gVp,
                tma_Kc,
                gKc,
                tma_Vc,
                gVc,
                mQSL,
                mSL,
                mBT,
                mO_p,
                mLSE_p,
                max_q_len,
                num_batches,
                Int32(0),
                sQ_l,
                sK_l,
                sV256_l,
                sV128_l,
                tP_l_2,
            ).launch(
                grid=(num_ctas, 1, 1),
                block=(512, 1, 1),
                smem=SharedStorage.size_in_bytes(),
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.jit
        def forward_varlen(
            self,
            mQ: cute.Tensor,
            mK: cute.Tensor,
            mV: cute.Tensor,
            mCuSeqlens: cute.Tensor,
            mO: cute.Tensor,
            mLSE: cute.Tensor,
            max_q_len: Int32,
            stream,
        ):
            mQ, mK, mV, mO = [assume_tensor_aligned(t) for t in (mQ, mK, mV, mO)]
            mQ_t = cute.make_tensor(mQ.iterator, cute.select(mQ.layout, mode=[0, 2, 1]))
            mQ_p = pack_gqa_layout(mQ_t, GQA, HKV, head_idx=2)
            mK_t = cute.make_tensor(mK.iterator, cute.select(mK.layout, mode=[0, 2, 1]))
            mV_t = cute.make_tensor(mV.iterator, cute.select(mV.layout, mode=[2, 0, 1]))
            mO_t = cute.make_tensor(mO.iterator, cute.select(mO.layout, mode=[0, 2, 1]))
            mO_p = pack_gqa_layout(mO_t, GQA, HKV, head_idx=2)
            mLSE_t = cute.make_tensor(mLSE.iterator, cute.select(mLSE.layout, mode=[0, 1]))
            mLSE_p = pack_gqa_layout(mLSE_t, GQA, HKV, head_idx=1)

            cta_group = tcgen05.CtaGroup.ONE
            mma_qk = sm100_utils_basic.make_trivial_tiled_mma(
                cutlass.BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
                Float32,
                cta_group,
                (128, KV_TILE),
            )
            mma_pv256 = sm100_utils_basic.make_trivial_tiled_mma(
                cutlass.BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.MN,
                Float32,
                cta_group,
                (128, HEAD_DIM),
                tcgen05.OperandSource.TMEM,
            )
            mma_pv128 = sm100_utils_basic.make_trivial_tiled_mma(
                cutlass.BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.MN,
                Float32,
                cta_group,
                (128, 128),
                tcgen05.OperandSource.TMEM,
            )

            sQ_l = sm100_utils_basic.make_smem_layout_a(mma_qk, self.mma_tiler_qk, cutlass.BFloat16, 1)
            sK_l = sm100_utils_basic.make_smem_layout_b(mma_qk, self.mma_tiler_qk, cutlass.BFloat16, self.kv_stage)
            sV256_l = sm100_utils_basic.make_smem_layout_b(mma_pv256, self.mma_tiler_pv_256, cutlass.BFloat16, self.kv_stage)
            sV128_l = sm100_utils_basic.make_smem_layout_b(
                mma_pv128, self.mma_tiler_pv_128, cutlass.BFloat16, self.kv_stage * 2
            )
            tP_l_2 = sm100_utils_basic.make_smem_layout_a(mma_pv128, self.mma_tiler_pv_128, cutlass.BFloat16, 2)

            cta_layout_vmnk = cute.make_layout((1, 1, 1, 1))
            tma_op = cpasync.CopyBulkTensorTileG2SOp(cta_group)
            tma_Q, gQ = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mQ_p, cute.select(sQ_l, mode=[0, 1, 2]), self.mma_tiler_qk, mma_qk, cta_layout_vmnk.shape
            )
            tma_K, gK = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mK_t, cute.select(sK_l, mode=[0, 1, 2]), self.mma_tiler_qk, mma_qk, cta_layout_vmnk.shape
            )
            tma_V, gV = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mV_t, cute.select(sV256_l, mode=[0, 1, 2]), self.mma_tiler_pv_256, mma_pv256, cta_layout_vmnk.shape
            )

            kv_stage = self.kv_stage
            sO_row_bf16 = self.sO_row_bf16

            @cute.struct
            class SharedStorage:
                sQ: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sQ_l)], 1024]
                sKV: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sK_l)], 1024]
                sO_epilog: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, 2 * 128 * sO_row_bf16], 16]
                sAlpha: cute.struct.Align[cute.struct.MemRange[Float32, 2 * 2 * 128], 16]
                sStats: cute.struct.Align[cute.struct.MemRange[Float32, 2 * 2 * 128], 16]
                mbar_q: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mbar_kv: cute.struct.Align[cute.struct.MemRange[Int64, kv_stage * 2], 8]
                mbar_s: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mbar_p: cute.struct.Align[cute.struct.MemRange[Int64, 4], 8]
                mbar_meta: cute.struct.Align[cute.struct.MemRange[Int64, 4], 8]
                mbar_o_lo: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mbar_o_hi: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                tmem_holding: Int32

            self.shared_storage = SharedStorage
            num_batches = mCuSeqlens.shape[0] - 1
            max_m_blocks = cute.ceil_div(max_q_len, Q_TILE_CTA)
            num_ctas = cutlass.min(self.num_ctas_cap, num_batches * HKV * max_m_blocks)

            self.kernel(
                mma_qk,
                mma_pv256,
                mma_pv128,
                tma_Q,
                gQ,
                tma_K,
                gK,
                tma_V,
                gV,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                mCuSeqlens,
                None,
                None,
                mO_p,
                mLSE_p,
                max_q_len,
                num_batches,
                Int32(0),
                sQ_l,
                sK_l,
                sV256_l,
                sV128_l,
                tP_l_2,
            ).launch(
                grid=(num_ctas, 1, 1),
                block=(512, 1, 1),
                smem=SharedStorage.size_in_bytes(),
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.jit
        def _corr_wg(
            self,
            wg_half: cutlass.Constexpr,
            local_c,
            bidx,
            num_ctas,
            padded_work,
            group_stride,
            unit_stride,
            num_groups,
            group_m_eff,
            max_q_len,
            contig_kv_len,
            mQSL,
            mSL,
            mO_p,
            mLSE_p,
            thr_mma_pv,
            tOAcc_half,
            tGAcc_half,
            sAlpha,
            sStats,
            sO_wg,
            pipeline_meta,
            pipeline_o,
        ):
            tmem_load_64 = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(64)), Float32)
            tmem_store_64 = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(64)), Float32)
            chunk64 = cute.make_layout((128, 64))
            tOcO_64 = cute.composition(
                thr_mma_pv.partition_C(cute.make_identity_tensor((128, 128)))[(None, None), 0, 0], chunk64
            )
            tOtO_64 = cute.composition(tOAcc_half, chunk64)
            tGtG_64 = cute.composition(tGAcc_half, chunk64)
            thr_ld = tcgen05.make_tmem_copy(tmem_load_64, tOtO_64).get_slice(local_c)
            thr_st = tcgen05.make_tmem_copy(tmem_store_64, tOtO_64).get_slice(local_c)
            tOtO_t2r_0 = thr_ld.partition_S(tOtO_64)
            tOtO_t2r_1 = thr_ld.partition_S(cute.make_tensor(tOtO_64.iterator + 64, tOtO_64.layout))
            tOtO_r2t_0 = thr_st.partition_D(tOtO_64)
            tOtO_r2t_1 = thr_st.partition_D(cute.make_tensor(tOtO_64.iterator + 64, tOtO_64.layout))
            tGtG_t2r = thr_ld.partition_S(tGtG_64)
            tGtG_r2t = thr_st.partition_D(tGtG_64)
            o64_shape = thr_ld.partition_D(tOcO_64).shape

            copy_gO_128 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128)
            copy_sO_128 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128)
            tmp4 = cute.make_rmem_tensor((4,), Float32)
            o_bf8 = cute.make_tensor(cute.recast_ptr(tmp4.iterator, dtype=cutlass.BFloat16), (8,))

            g_hi = cute.make_rmem_tensor((64,), Float32)
            pbuf = cute.make_rmem_tensor((128,), Float32)
            pbuf_lo = cute.make_tensor(pbuf.iterator, o64_shape)
            pbuf_hi = cute.make_tensor(pbuf.iterator + 64, o64_shape)

            meta_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
            o_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

            work_id = bidx
            while work_id < padded_work:
                group_id = work_id // group_stride
                rem0 = work_id - group_id * group_stride
                batch_idx = rem0 // unit_stride
                rem1 = rem0 - batch_idx * unit_stride
                m_sub = rem1 // HKV
                kv_head = rem1 - m_sub * HKV
                m_block = (num_groups - 1 - group_id) * group_m_eff + (group_m_eff - 1 - m_sub)
                q_start = mQSL[batch_idx] if const_expr(self.is_ragged_q) else Int32(0)
                req_q_len = (mQSL[batch_idx + 1] - q_start) if const_expr(self.is_ragged_q) else max_q_len
                kv_len = (
                    mSL[batch_idx]
                    if const_expr(self.is_paged)
                    else (req_q_len if const_expr(self.is_varlen) else contig_kv_len)
                )
                context_len = kv_len - req_q_len

                if m_block * Q_TILE_CTA < req_q_len:
                    c_last_q = cutlass.min(req_q_len - 1, m_block * Q_TILE_CTA + 63)
                    first_visible = cutlass.max(0, context_len + m_block * Q_TILE_CTA - WINDOW_SIZE + 1)
                    last_visible = cutlass.min(kv_len - 1, context_len + c_last_q)

                    if first_visible <= last_visible:
                        first_kv64 = first_visible // KV_TILE
                        num_kv64 = (last_visible // KV_TILE) - first_kv64 + 1
                        merged_m = Float32(-Float32.inf)
                        merged_l = Float32(0.0)
                        r_idx = Int32(0)
                        g_hi.fill(Float32(0.0))

                        for t in cutlass.range(0, num_kv64, unroll=1):
                            kv64_idx = first_kv64 + t
                            is_r_start_0 = (t == 0) or ((kv64_idx & 1) == 0)
                            is_r_end_1 = (t == num_kv64 - 1) or ((kv64_idx & 1) == 1)

                            pipeline_meta.consumer_wait(meta_cons)
                            m_idx = meta_cons.index
                            alpha0 = sAlpha[m_idx, 0, local_c]
                            alpha1 = sAlpha[m_idx, 1, local_c]
                            r_m = Float32(-Float32.inf)
                            r_l = Float32(0.0)
                            if is_r_end_1:
                                r_m = sStats[m_idx, 0, local_c]
                                r_l = sStats[m_idx, 1, local_c]
                            pipeline_meta.consumer_release(meta_cons)
                            meta_cons.advance()

                            if not is_r_start_0:
                                pipeline_o.consumer_wait(o_cons)
                                if cute.arch.vote_any_sync(alpha0 != Float32(1.0)):
                                    a0p = (alpha0, alpha0)
                                    cute.copy(thr_ld, tOtO_t2r_0, pbuf_lo)
                                    cute.copy(thr_ld, tOtO_t2r_1, pbuf_hi)
                                    cute.arch.fence_view_async_tmem_load()
                                    for j in cutlass.range_constexpr(0, 128, 2):
                                        pbuf[j], pbuf[j + 1] = cute.arch.mul_packed_f32x2((pbuf[j], pbuf[j + 1]), a0p)
                                    cute.copy(thr_st, pbuf_lo, tOtO_r2t_0)
                                    cute.copy(thr_st, pbuf_hi, tOtO_r2t_1)
                                    cute.arch.fence_view_async_tmem_store()
                                pipeline_o.consumer_release(o_cons)
                                o_cons.advance()

                            pipeline_o.consumer_wait(o_cons)
                            if cute.arch.vote_any_sync(alpha1 != Float32(1.0)):
                                a1p = (alpha1, alpha1)
                                cute.copy(thr_ld, tOtO_t2r_0, pbuf_lo)
                                cute.copy(thr_ld, tOtO_t2r_1, pbuf_hi)
                                cute.arch.fence_view_async_tmem_load()
                                for j in cutlass.range_constexpr(0, 128, 2):
                                    pbuf[j], pbuf[j + 1] = cute.arch.mul_packed_f32x2((pbuf[j], pbuf[j + 1]), a1p)
                                cute.copy(thr_st, pbuf_lo, tOtO_r2t_0)
                                cute.copy(thr_st, pbuf_hi, tOtO_r2t_1)
                                cute.arch.fence_view_async_tmem_store()
                            pipeline_o.consumer_release(o_cons)
                            o_cons.advance()

                            if is_r_end_1:
                                m_next = cutlass.max(merged_m, r_m)
                                m_fin = m_next > Float32(-Float32.inf)
                                m_safe = m_next if m_fin else Float32(0.0)
                                m_a = (
                                    cute.math.exp2(merged_m - m_safe, fastmath=True)
                                    if (merged_m > Float32(-Float32.inf))
                                    else Float32(0.0)
                                )
                                m_b = (
                                    cute.math.exp2(r_m - m_safe, fastmath=True)
                                    if (r_m > Float32(-Float32.inf))
                                    else Float32(0.0)
                                )
                                merged_l = merged_l * m_a + r_l * m_b
                                ma_p = (m_a, m_a)
                                mb_p = (m_b, m_b)

                                pipeline_o.consumer_wait(o_cons)
                                cute.copy(thr_ld, tOtO_t2r_0, pbuf_lo)
                                cute.copy(thr_ld, tOtO_t2r_1, pbuf_hi)
                                cute.arch.fence_view_async_tmem_load()
                                pipeline_o.consumer_release(o_cons)
                                o_cons.advance()

                                if r_idx == 0:
                                    for j in cutlass.range_constexpr(0, 64, 2):
                                        g_hi[j], g_hi[j + 1] = cute.arch.mul_packed_f32x2(
                                            (pbuf[64 + j], pbuf[64 + j + 1]), mb_p
                                        )
                                    for j in cutlass.range_constexpr(0, 64, 2):
                                        pbuf[j], pbuf[j + 1] = cute.arch.mul_packed_f32x2((pbuf[j], pbuf[j + 1]), mb_p)
                                    cute.copy(thr_st, pbuf_lo, tGtG_r2t)
                                else:
                                    for j in cutlass.range_constexpr(0, 64, 2):
                                        x0, x1 = cute.arch.mul_packed_f32x2((pbuf[64 + j], pbuf[64 + j + 1]), mb_p)
                                        g_hi[j], g_hi[j + 1] = cute.arch.fma_packed_f32x2(
                                            (g_hi[j], g_hi[j + 1]), ma_p, (x0, x1)
                                        )
                                    cute.copy(thr_ld, tGtG_t2r, pbuf_hi)
                                    for j in cutlass.range_constexpr(0, 64, 2):
                                        pbuf[j], pbuf[j + 1] = cute.arch.mul_packed_f32x2((pbuf[j], pbuf[j + 1]), mb_p)
                                    cute.arch.fence_view_async_tmem_load()
                                    for j in cutlass.range_constexpr(0, 64, 2):
                                        pbuf[64 + j], pbuf[64 + j + 1] = cute.arch.fma_packed_f32x2(
                                            (pbuf[64 + j], pbuf[64 + j + 1]), ma_p, (pbuf[j], pbuf[j + 1])
                                        )
                                    cute.copy(thr_st, pbuf_hi, tGtG_r2t)
                                cute.arch.fence_view_async_tmem_store()
                                merged_m = m_next if m_fin else Float32(-Float32.inf)
                                r_idx += 1

                        q_pos = m_block * Q_TILE_CTA + local_c // 2
                        h_pair = local_c & 1
                        q_valid = q_pos < req_q_len
                        warp_has_valid_q = cute.arch.vote_any_sync(q_valid)
                        if warp_has_valid_q:
                            inv_l_rcp = _rcp_approx_f32(merged_l)
                            rcp_p = (inv_l_rcp, inv_l_rcp)
                            if const_expr(wg_half == 0):
                                if q_valid:
                                    LN2 = Float32(0.6931471805599453)
                                    lse_val = _mul_rn_f32(merged_m, LN2) + cute.math.log(merged_l, fastmath=False)
                                    if const_expr(self.is_ragged_q):
                                        mLSE_p[(h_pair, q_start + q_pos), kv_head] = lse_val
                                    else:
                                        mLSE_p[(h_pair, q_pos), kv_head, batch_idx] = lse_val

                            cute.copy(thr_ld, tGtG_t2r, pbuf_lo)

                            lane_w = local_c & 31
                            warp_base = (local_c >> 5) * 32
                            row_off8 = lane_w >> 2
                            d4 = lane_w & 3
                            base_d_wg = 16 if const_expr(wg_half == 1) else 0

                            # Pass 0: g_hi[0..31] -> D[base+64..95]
                            for b in cutlass.range_constexpr(4):
                                for j in cutlass.range_constexpr(0, 8, 2):
                                    y0, y1 = cute.arch.mul_packed_f32x2(
                                        (g_hi[b * 8 + j], g_hi[b * 8 + j + 1]), rcp_p
                                    )
                                    o_bf8[j], o_bf8[j + 1] = cutlass.BFloat16(y0), cutlass.BFloat16(y1)
                                cute.copy(copy_sO_128, o_bf8, sO_wg[local_c, b, None])
                            cute.arch.sync_warp()
                            for rr in cutlass.range_constexpr(0, 32, 8):
                                rlc = warp_base + rr + row_off8
                                q_r = m_block * Q_TILE_CTA + rlc // 2
                                hp_r = rlc & 1
                                if q_r < req_q_len:
                                    gO_r = (
                                        mO_p[(hp_r, q_start + q_r), None, kv_head]
                                        if const_expr(self.is_ragged_q)
                                        else mO_p[(hp_r, q_r), None, kv_head, batch_idx]
                                    )
                                    gO_v8 = cute.tiled_divide(gO_r, (8,))
                                    cute.copy(copy_sO_128, sO_wg[rlc, d4, None], o_bf8)
                                    cute.copy(copy_gO_128, o_bf8, gO_v8[None, base_d_wg + 8 + d4])
                            cute.arch.sync_warp()

                            # Pass 1: g_hi[32..63] -> D[base+96..127]
                            for b in cutlass.range_constexpr(4):
                                for j in cutlass.range_constexpr(0, 8, 2):
                                    y0, y1 = cute.arch.mul_packed_f32x2(
                                        (g_hi[32 + b * 8 + j], g_hi[32 + b * 8 + j + 1]), rcp_p
                                    )
                                    o_bf8[j], o_bf8[j + 1] = cutlass.BFloat16(y0), cutlass.BFloat16(y1)
                                cute.copy(copy_sO_128, o_bf8, sO_wg[local_c, b, None])
                            cute.arch.sync_warp()
                            for rr in cutlass.range_constexpr(0, 32, 8):
                                rlc = warp_base + rr + row_off8
                                q_r = m_block * Q_TILE_CTA + rlc // 2
                                hp_r = rlc & 1
                                if q_r < req_q_len:
                                    gO_r = (
                                        mO_p[(hp_r, q_start + q_r), None, kv_head]
                                        if const_expr(self.is_ragged_q)
                                        else mO_p[(hp_r, q_r), None, kv_head, batch_idx]
                                    )
                                    gO_v8 = cute.tiled_divide(gO_r, (8,))
                                    cute.copy(copy_sO_128, sO_wg[rlc, d4, None], o_bf8)
                                    cute.copy(copy_gO_128, o_bf8, gO_v8[None, base_d_wg + 12 + d4])
                            cute.arch.sync_warp()

                            # Pass 2: pbuf[0..31] -> D[base+0..31]
                            cute.arch.fence_view_async_tmem_load()
                            for b in cutlass.range_constexpr(4):
                                for j in cutlass.range_constexpr(0, 8, 2):
                                    y0, y1 = cute.arch.mul_packed_f32x2(
                                        (pbuf[b * 8 + j], pbuf[b * 8 + j + 1]), rcp_p
                                    )
                                    o_bf8[j], o_bf8[j + 1] = cutlass.BFloat16(y0), cutlass.BFloat16(y1)
                                cute.copy(copy_sO_128, o_bf8, sO_wg[local_c, b, None])
                            cute.arch.sync_warp()
                            for rr in cutlass.range_constexpr(0, 32, 8):
                                rlc = warp_base + rr + row_off8
                                q_r = m_block * Q_TILE_CTA + rlc // 2
                                hp_r = rlc & 1
                                if q_r < req_q_len:
                                    gO_r = (
                                        mO_p[(hp_r, q_start + q_r), None, kv_head]
                                        if const_expr(self.is_ragged_q)
                                        else mO_p[(hp_r, q_r), None, kv_head, batch_idx]
                                    )
                                    gO_v8 = cute.tiled_divide(gO_r, (8,))
                                    cute.copy(copy_sO_128, sO_wg[rlc, d4, None], o_bf8)
                                    cute.copy(copy_gO_128, o_bf8, gO_v8[None, base_d_wg + d4])
                            cute.arch.sync_warp()

                            # Pass 3: pbuf[32..63] -> D[base+32..63]
                            for b in cutlass.range_constexpr(4):
                                for j in cutlass.range_constexpr(0, 8, 2):
                                    y0, y1 = cute.arch.mul_packed_f32x2(
                                        (pbuf[32 + b * 8 + j], pbuf[32 + b * 8 + j + 1]), rcp_p
                                    )
                                    o_bf8[j], o_bf8[j + 1] = cutlass.BFloat16(y0), cutlass.BFloat16(y1)
                                cute.copy(copy_sO_128, o_bf8, sO_wg[local_c, b, None])
                            cute.arch.sync_warp()
                            for rr in cutlass.range_constexpr(0, 32, 8):
                                rlc = warp_base + rr + row_off8
                                q_r = m_block * Q_TILE_CTA + rlc // 2
                                hp_r = rlc & 1
                                if q_r < req_q_len:
                                    gO_r = (
                                        mO_p[(hp_r, q_start + q_r), None, kv_head]
                                        if const_expr(self.is_ragged_q)
                                        else mO_p[(hp_r, q_r), None, kv_head, batch_idx]
                                    )
                                    gO_v8 = cute.tiled_divide(gO_r, (8,))
                                    cute.copy(copy_sO_128, sO_wg[rlc, d4, None], o_bf8)
                                    cute.copy(copy_gO_128, o_bf8, gO_v8[None, base_d_wg + 4 + d4])
                            cute.arch.sync_warp()

                work_id += num_ctas

        @cute.kernel
        def kernel(
            self,
            tiled_mma_qk,
            tiled_mma_pv256,
            tiled_mma_pv,
            tma_Q,
            mQ_p,
            tma_K: Optional[cute.CopyAtom],
            mK_t: Optional[cute.Tensor],
            tma_V: Optional[cute.CopyAtom],
            mV_t: Optional[cute.Tensor],
            tma_Kp: Optional[cute.CopyAtom],
            gKp_tma: Optional[cute.Tensor],
            tma_Vp: Optional[cute.CopyAtom],
            gVp_tma: Optional[cute.Tensor],
            tma_Kc: Optional[cute.CopyAtom],
            gKc_tma: Optional[cute.Tensor],
            tma_Vc: Optional[cute.CopyAtom],
            gVc_tma: Optional[cute.Tensor],
            mQSL: Optional[cute.Tensor],
            mSL: Optional[cute.Tensor],
            mBT: Optional[cute.Tensor],
            mO_p,
            mLSE_p,
            max_q_len,
            num_batches,
            contig_kv_len,
            sQ_l,
            sK_l,
            sV256_l,
            sV128_l,
            tP_l_2,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            num_ctas, _, _ = cute.arch.grid_dim()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

            if warp_idx == 13:
                cpasync.prefetch_descriptor(tma_Q)
                if const_expr(self.is_paged):
                    cpasync.prefetch_descriptor(tma_Kp)
                    cpasync.prefetch_descriptor(tma_Vp)
                    if const_expr(self.coalesce_pages):
                        cpasync.prefetch_descriptor(tma_Kc)
                        cpasync.prefetch_descriptor(tma_Vc)
                else:
                    cpasync.prefetch_descriptor(tma_K)
                    cpasync.prefetch_descriptor(tma_V)

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            sQ = storage.sQ.get_tensor(sQ_l.outer, swizzle=sQ_l.inner)
            sK = storage.sKV.get_tensor(sK_l.outer, swizzle=sK_l.inner)
            sV256 = cute.make_tensor(cute.recast_ptr(sK.iterator, sV256_l.inner, dtype=cutlass.BFloat16), sV256_l.outer)
            sV = cute.make_tensor(cute.recast_ptr(sK.iterator, sV128_l.inner, dtype=cutlass.BFloat16), sV128_l.outer)
            sAlpha = storage.sAlpha.get_tensor(cute.make_layout((2, 2, 128), stride=(256, 128, 1)))
            sStats = storage.sStats.get_tensor(cute.make_layout((2, 2, 128), stride=(256, 128, 1)))
            sO_all = storage.sO_epilog.get_tensor(
                cute.make_layout((2, 128, 4, 8), stride=(128 * self.sO_row_bf16, self.sO_row_bf16, 8, 1))
            )

            cta_layout_vmnk = cute.make_layout((1, 1, 1, 1))
            ThreadGrp = partial(pipeline.CooperativeGroup, pipeline.Agent.Thread)
            tma_q_bytes = cute.size_in_bytes(cutlass.BFloat16, cute.select(sQ_l, mode=[0, 1, 2]))
            tma_kv_bytes = cute.size_in_bytes(cutlass.BFloat16, cute.select(sK_l, mode=[0, 1, 2]))

            pipeline_q = pipeline_custom.PipelineTmaUmma.create(
                barrier_storage=storage.mbar_q.data_ptr(),
                num_stages=1,
                producer_group=ThreadGrp(1),
                consumer_group=ThreadGrp(1),
                tx_count=tma_q_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
            pipeline_kv = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.mbar_kv.data_ptr(),
                num_stages=self.kv_stage,
                producer_group=ThreadGrp(1),
                consumer_group=ThreadGrp(1),
                tx_count=tma_kv_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
            pipeline_s = pipeline_custom.PipelineUmmaAsync.create(
                barrier_storage=storage.mbar_s.data_ptr(),
                num_stages=1,
                producer_group=ThreadGrp(1),
                consumer_group=ThreadGrp(128),
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
            pipeline_p = pipeline_custom.PipelineAsyncUmma.create(
                barrier_storage=storage.mbar_p.data_ptr(),
                num_stages=2,
                producer_group=ThreadGrp(128),
                consumer_group=ThreadGrp(1),
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
            pipeline_meta = pipeline_custom.PipelineAsync.create(
                barrier_storage=storage.mbar_meta.data_ptr(),
                num_stages=2,
                producer_group=ThreadGrp(128),
                consumer_group=ThreadGrp(256),
                defer_sync=True,
            )
            pipeline_o_lo = pipeline_custom.PipelineUmmaAsync.create(
                barrier_storage=storage.mbar_o_lo.data_ptr(),
                num_stages=1,
                producer_group=ThreadGrp(1),
                consumer_group=ThreadGrp(128),
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
            pipeline_o_hi = pipeline_custom.PipelineUmmaAsync.create(
                barrier_storage=storage.mbar_o_hi.data_ptr(),
                num_stages=1,
                producer_group=ThreadGrp(1),
                consumer_group=ThreadGrp(128),
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
            tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=416)
            tmem = cutlass.utils.TmemAllocator(
                storage.tmem_holding,
                barrier_for_retrieve=tmem_alloc_barrier,
                allocator_warp_id=12,
                is_two_cta=False,
            )
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()

            thr_mma_qk = tiled_mma_qk.get_slice(0)
            thr_mma_pv256 = tiled_mma_pv256.get_slice(0)
            thr_mma_pv = tiled_mma_pv.get_slice(0)
            tStS_shape = thr_mma_qk.partition_shape_C((128, KV_TILE))
            tStS = thr_mma_qk.make_fragment_C(cute.append(tStS_shape, 2))
            tS_gemm = tStS[None, None, None, 1]

            tO_half_shape = thr_mma_pv.partition_shape_C((128, 128))
            tOtO_base = thr_mma_pv.make_fragment_C(cute.append(tO_half_shape, 1))
            tOtO_lo = cute.make_tensor(tOtO_base.iterator + 128, tOtO_base.layout)
            tOtO_hi = cute.make_tensor(tOtO_base.iterator + 256, tOtO_base.layout)
            tGtG_lo = cute.make_tensor(tOtO_base.iterator + 384, tOtO_base.layout)
            tGtG_hi = cute.make_tensor(tOtO_base.iterator + 448, tOtO_base.layout)
            tO_gemm_lo = tOtO_lo[None, None, None, 0]
            tO_gemm_hi = tOtO_hi[None, None, None, 0]

            tP_all = cute.make_tensor(cute.recast_ptr(tStS.iterator, dtype=cutlass.BFloat16), tP_l_2.outer)
            tOrP_all = thr_mma_pv.make_fragment_A(tP_all)
            tOrP_0 = tOrP_all[None, None, None, 0]
            tOrP_1 = tOrP_all[None, None, None, 1]
            tSrQ = thr_mma_qk.make_fragment_A(sQ)
            tSrK = thr_mma_qk.make_fragment_B(sK)
            tOrV = thr_mma_pv.make_fragment_B(sV)

            max_m_blocks = (max_q_len + Q_TILE_CTA - 1) // Q_TILE_CTA
            group_m_eff = cutlass.min(Int32(self.group_m), max_m_blocks)
            num_groups = (max_m_blocks + group_m_eff - 1) // group_m_eff
            unit_stride = HKV * group_m_eff
            group_stride = num_batches * unit_stride
            padded_work = num_groups * group_stride
            LOG2E = Float32(1.4426950408889634)

            if warp_idx < 4:
                cute.arch.setmaxregister_decrease(self.reg_sm)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(Float32)
                local_c = tidx
                tSAcc_P = tStS[(None, None), 0, 0, 0]
                tSAcc_S = tStS[(None, None), 0, 0, 1]
                tS32_l = cute.composition(tSAcc_S.layout, cute.make_layout((128, 32)))
                tS_c = [cute.make_tensor(tSAcc_S.iterator + c * 32, tS32_l) for c in range(2)]
                tmem_load_s = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32)
                thr_load_s = tcgen05.make_tmem_copy(tmem_load_s, tS_c[0]).get_slice(local_c)
                tStS_t2r = [thr_load_s.partition_S(tS_c[c]) for c in range(2)]
                tScS32 = cute.composition(
                    thr_mma_qk.partition_C(cute.make_identity_tensor((128, KV_TILE)))[(None, None), 0, 0],
                    cute.make_layout((128, 32)),
                )
                s32_shape = thr_load_s.partition_D(tScS32).shape

                tStP0 = cute.make_tensor(tSAcc_P.iterator, cute.composition(tSAcc_P.layout, cute.make_layout((128, 32))))
                tStP1 = cute.make_tensor(tSAcc_P.iterator + 32, cute.composition(tSAcc_P.layout, cute.make_layout((128, 32))))
                tP16_l = cute.composition(tStP0.layout, cute.make_layout((128, 16)))
                tP0_c = [cute.make_tensor(tStP0.iterator + c * 16, tP16_l) for c in range(2)]
                tP1_c = [cute.make_tensor(tStP1.iterator + c * 16, tP16_l) for c in range(2)]
                tmem_store_p = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(16)), Float32)
                thr_store_p = tcgen05.make_tmem_copy(tmem_store_p, tP0_c[0]).get_slice(local_c)
                tStP_r2t_0 = [thr_store_p.partition_D(tP0_c[c]) for c in range(2)]
                tStP_r2t_1 = [thr_store_p.partition_D(tP1_c[c]) for c in range(2)]
                p16_shape = thr_store_p.partition_S(cute.make_identity_tensor((128, 16))).shape

                tSrS0 = cute.make_rmem_tensor(s32_shape, Float32)
                tSrS1 = cute.make_rmem_tensor(s32_shape, Float32)
                tSrP0_f32 = cute.make_tensor(tSrS0.iterator, p16_shape)
                tSrP1_f32 = cute.make_tensor(tSrS1.iterator, p16_shape)
                tSrP0_bf = cute.make_tensor(cute.recast_ptr(tSrS0.iterator, dtype=cutlass.BFloat16), (32,))
                tSrP1_bf = cute.make_tensor(cute.recast_ptr(tSrS1.iterator, dtype=cutlass.BFloat16), (32,))
                log2e_pair = (LOG2E, LOG2E)

                s_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                p_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
                meta_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)

                work_id = bidx
                while work_id < padded_work:
                    group_id = work_id // group_stride
                    rem0 = work_id - group_id * group_stride
                    batch_idx = rem0 // unit_stride
                    rem1 = rem0 - batch_idx * unit_stride
                    m_sub = rem1 // HKV
                    m_block = (num_groups - 1 - group_id) * group_m_eff + (group_m_eff - 1 - m_sub)
                    q_start = mQSL[batch_idx] if const_expr(self.is_ragged_q) else Int32(0)
                    req_q_len = (mQSL[batch_idx + 1] - q_start) if const_expr(self.is_ragged_q) else max_q_len
                    kv_len = (
                        mSL[batch_idx]
                        if const_expr(self.is_paged)
                        else (req_q_len if const_expr(self.is_varlen) else contig_kv_len)
                    )
                    context_len = kv_len - req_q_len
                    if m_block * Q_TILE_CTA < req_q_len:
                        c_last_q = cutlass.min(req_q_len - 1, m_block * Q_TILE_CTA + 63)
                        first_visible = cutlass.max(0, context_len + m_block * Q_TILE_CTA - WINDOW_SIZE + 1)
                        last_visible = cutlass.min(kv_len - 1, context_len + c_last_q)
                        if first_visible <= last_visible:
                            first_kv64 = first_visible // KV_TILE
                            num_kv64 = (last_visible // KV_TILE) - first_kv64 + 1
                            q_pos = m_block * Q_TILE_CTA + local_c // 2
                            q_abs = context_len + q_pos
                            q_valid = q_pos < req_q_len
                            left_lim = q_abs - WINDOW_SIZE + 1
                            right_lim = cutlass.min(kv_len - 1, q_abs)
                            region_m = Float32(-Float32.inf)
                            region_l = Float32(0.0)
                            for t in cutlass.range(0, num_kv64, unroll=1):
                                kv64_idx = first_kv64 + t
                                kv_base = kv64_idx * KV_TILE
                                is_r_start_0 = (t == 0) or ((kv64_idx & 1) == 0)
                                is_r_end_1 = (t == num_kv64 - 1) or ((kv64_idx & 1) == 1)
                                if is_r_start_0:
                                    region_m = Float32(-Float32.inf)
                                    region_l = Float32(0.0)
                                need_mask = (kv_base < left_lim) or (kv_base + 63 > right_lim)

                                pipeline_s.consumer_wait(s_cons)
                                cute.copy(thr_load_s, tStS_t2r[0], tSrS0)
                                cute.copy(thr_load_s, tStS_t2r[1], tSrS1)
                                cute.arch.fence_view_async_tmem_load()
                                pipeline_s.consumer_release(s_cons)
                                s_cons.advance()

                                for c in cutlass.range_constexpr(0, 32, 2):
                                    tSrS0[c], tSrS0[c + 1] = cute.arch.mul_packed_f32x2((tSrS0[c], tSrS0[c + 1]), log2e_pair)
                                if need_mask:
                                    for c in cutlass.range_constexpr(32):
                                        kpos0 = kv_base + c
                                        if (not q_valid) or (kpos0 < left_lim) or (kpos0 > right_lim):
                                            tSrS0[c] = Float32(-Float32.inf)
                                tile_max0 = _fmax32(tSrS0, 0)
                                next_m0 = cute.arch.fmax(region_m, tile_max0)
                                fin0 = next_m0 > Float32(-Float32.inf)
                                safe_m0 = next_m0 if fin0 else Float32(0.0)
                                alpha0 = (
                                    cute.math.exp2(region_m - safe_m0, fastmath=True)
                                    if (region_m > Float32(-Float32.inf))
                                    else Float32(0.0)
                                )
                                m0_p = (-safe_m0, -safe_m0)
                                for c in cutlass.range_constexpr(0, 32, 2):
                                    x0, x1 = cute.arch.add_packed_f32x2((tSrS0[c], tSrS0[c + 1]), m0_p)
                                    tSrS0[c] = cute.math.exp2(x0, fastmath=True)
                                    tSrS0[c + 1] = cute.math.exp2(x1, fastmath=True)
                                region_l = _fma_rn_f32(region_l, alpha0, _sum_kv32_tree(tSrS0, 0))
                                region_m = next_m0 if fin0 else Float32(-Float32.inf)
                                for c in cutlass.range_constexpr(0, 32, 2):
                                    a0 = tSrS0[c]
                                    b0 = tSrS0[c + 1]
                                    tSrP0_bf[c] = cutlass.BFloat16(a0)
                                    tSrP0_bf[c + 1] = cutlass.BFloat16(b0)

                                pipeline_p.producer_acquire(p_prod)
                                p_idx = p_prod.index
                                if p_idx == 0:
                                    cute.copy(thr_store_p, tSrP0_f32, tStP_r2t_0[0])
                                else:
                                    cute.copy(thr_store_p, tSrP0_f32, tStP_r2t_1[0])

                                for c in cutlass.range_constexpr(0, 32, 2):
                                    tSrS1[c], tSrS1[c + 1] = cute.arch.mul_packed_f32x2((tSrS1[c], tSrS1[c + 1]), log2e_pair)
                                if need_mask:
                                    for c in cutlass.range_constexpr(32):
                                        kpos1 = kv_base + 32 + c
                                        if (not q_valid) or (kpos1 < left_lim) or (kpos1 > right_lim):
                                            tSrS1[c] = Float32(-Float32.inf)
                                tile_max1 = _fmax32(tSrS1, 0)
                                next_m1 = cute.arch.fmax(region_m, tile_max1)
                                fin1 = next_m1 > Float32(-Float32.inf)
                                safe_m1 = next_m1 if fin1 else Float32(0.0)
                                alpha1 = (
                                    cute.math.exp2(region_m - safe_m1, fastmath=True)
                                    if (region_m > Float32(-Float32.inf))
                                    else Float32(0.0)
                                )
                                m1_p = (-safe_m1, -safe_m1)
                                for c in cutlass.range_constexpr(0, 32, 2):
                                    x0, x1 = cute.arch.add_packed_f32x2((tSrS1[c], tSrS1[c + 1]), m1_p)
                                    tSrS1[c] = cute.math.exp2(x0, fastmath=True)
                                    tSrS1[c + 1] = cute.math.exp2(x1, fastmath=True)
                                region_l = _fma_rn_f32(region_l, alpha1, _sum_kv32_tree(tSrS1, 0))
                                region_m = next_m1 if fin1 else Float32(-Float32.inf)
                                for c in cutlass.range_constexpr(0, 32, 2):
                                    a1 = tSrS1[c]
                                    b1 = tSrS1[c + 1]
                                    tSrP1_bf[c] = cutlass.BFloat16(a1)
                                    tSrP1_bf[c + 1] = cutlass.BFloat16(b1)
                                if p_idx == 0:
                                    cute.copy(thr_store_p, tSrP1_f32, tStP_r2t_0[1])
                                else:
                                    cute.copy(thr_store_p, tSrP1_f32, tStP_r2t_1[1])

                                pipeline_meta.producer_acquire(meta_prod)
                                m_idx = meta_prod.index
                                sAlpha[m_idx, 0, local_c] = alpha0
                                sAlpha[m_idx, 1, local_c] = alpha1
                                if is_r_end_1:
                                    sStats[m_idx, 0, local_c] = region_m
                                    sStats[m_idx, 1, local_c] = region_l
                                cute.arch.fence_view_async_tmem_store()
                                cute.arch.fence_view_async_shared()
                                pipeline_p.producer_commit(p_prod)
                                pipeline_meta.producer_commit(meta_prod)
                                p_prod.advance()
                                meta_prod.advance()
                    work_id += num_ctas
                tmem_alloc_barrier.arrive_and_wait()

            elif warp_idx < 8:
                cute.arch.setmaxregister_increase(self.reg_corr)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(Float32)
                self._corr_wg(
                    0,
                    tidx - 128,
                    bidx,
                    num_ctas,
                    padded_work,
                    group_stride,
                    unit_stride,
                    num_groups,
                    group_m_eff,
                    max_q_len,
                    contig_kv_len,
                    mQSL,
                    mSL,
                    mO_p,
                    mLSE_p,
                    thr_mma_pv,
                    tOtO_lo[(None, None), 0, 0, 0],
                    tGtG_lo[(None, None), 0, 0, 0],
                    sAlpha,
                    sStats,
                    sO_all[0, None, None, None],
                    pipeline_meta,
                    pipeline_o_lo,
                )
                tmem_alloc_barrier.arrive_and_wait()

            elif warp_idx < 12:
                cute.arch.setmaxregister_increase(self.reg_corr)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(Float32)
                self._corr_wg(
                    1,
                    tidx - 256,
                    bidx,
                    num_ctas,
                    padded_work,
                    group_stride,
                    unit_stride,
                    num_groups,
                    group_m_eff,
                    max_q_len,
                    contig_kv_len,
                    mQSL,
                    mSL,
                    mO_p,
                    mLSE_p,
                    thr_mma_pv,
                    tOtO_hi[(None, None), 0, 0, 0],
                    tGtG_hi[(None, None), 0, 0, 0],
                    sAlpha,
                    sStats,
                    sO_all[1, None, None, None],
                    pipeline_meta,
                    pipeline_o_hi,
                )
                tmem_alloc_barrier.arrive_and_wait()

            elif warp_idx == 12:
                cute.arch.setmaxregister_decrease(self.reg_other)
                tmem.allocate(512)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(Float32)
                lane = tidx & 31
                slab_w = lane >> 3
                vec_w = lane & 7
                copy_s_128 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128)
                zero_s_vec = cute.make_rmem_tensor((8,), cutlass.BFloat16)
                zero_s_vec.fill(cutlass.BFloat16(0.0))
                sV_row_view = cute.make_tensor(
                    sV.iterator,
                    cute.make_layout((self.kv_stage, 4, 4, 16, 8, 8), stride=(16384, 4096, 1024, 64, 8, 1)),
                )
                q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                kv_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.kv_stage)
                s_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                p_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
                o_lo_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                o_hi_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)

                work_id = bidx
                while work_id < padded_work:
                    group_id = work_id // group_stride
                    rem0 = work_id - group_id * group_stride
                    batch_idx = rem0 // unit_stride
                    rem1 = rem0 - batch_idx * unit_stride
                    m_sub = rem1 // HKV
                    m_block = (num_groups - 1 - group_id) * group_m_eff + (group_m_eff - 1 - m_sub)
                    q_start = mQSL[batch_idx] if const_expr(self.is_ragged_q) else Int32(0)
                    req_q_len = (mQSL[batch_idx + 1] - q_start) if const_expr(self.is_ragged_q) else max_q_len
                    kv_len = (
                        mSL[batch_idx]
                        if const_expr(self.is_paged)
                        else (req_q_len if const_expr(self.is_varlen) else contig_kv_len)
                    )
                    context_len = kv_len - req_q_len
                    if m_block * Q_TILE_CTA < req_q_len:
                        c_last_q = cutlass.min(req_q_len - 1, m_block * Q_TILE_CTA + 63)
                        first_visible = cutlass.max(0, context_len + m_block * Q_TILE_CTA - WINDOW_SIZE + 1)
                        last_visible = cutlass.min(kv_len - 1, context_len + c_last_q)
                        if first_visible <= last_visible:
                            first_kv64 = first_visible // KV_TILE
                            num_kv64 = (last_visible // KV_TILE) - first_kv64 + 1

                            pipeline_q.consumer_wait(q_cons)
                            pipeline_s.producer_acquire(s_prod)
                            pipeline_kv.consumer_wait(kv_cons)
                            sm100_utils.gemm(
                                tiled_mma_qk,
                                tS_gemm,
                                tCrA=tSrQ[None, None, None, 0],
                                tCrB=tSrK[None, None, None, kv_cons.index],
                                zero_init=True,
                            )
                            if num_kv64 == 1:
                                pipeline_q.consumer_release(q_cons)
                            pipeline_s.producer_commit(s_prod)
                            s_prod.advance()
                            pipeline_kv.consumer_release(kv_cons)
                            kv_cons.advance()

                            if num_kv64 >= 2:
                                pipeline_s.producer_acquire(s_prod)
                                pipeline_kv.consumer_wait(kv_cons)
                                sm100_utils.gemm(
                                    tiled_mma_qk,
                                    tS_gemm,
                                    tCrA=tSrQ[None, None, None, 0],
                                    tCrB=tSrK[None, None, None, kv_cons.index],
                                    zero_init=True,
                                )
                                if num_kv64 == 2:
                                    pipeline_q.consumer_release(q_cons)
                                pipeline_s.producer_commit(s_prod)
                                s_prod.advance()
                                pipeline_kv.consumer_release(kv_cons)
                                kv_cons.advance()

                            for t in cutlass.range(0, num_kv64, unroll=1):
                                kv64_idx = first_kv64 + t
                                is_r_start_0 = (t == 0) or ((kv64_idx & 1) == 0)
                                kv_base = kv64_idx * KV_TILE

                                pipeline_p.consumer_wait(p_cons)
                                p_idx = p_cons.index
                                pipeline_kv.consumer_wait(kv_cons)
                                v_state = kv_cons.clone()
                                vi = v_state.index
                                kv_cons.advance()

                                if kv_base + KV_TILE > kv_len:
                                    rem_v = cutlass.max(0, kv_len - kv_base)
                                    for r in cutlass.range(rem_v, KV_TILE, unroll=1):
                                        cute.copy(
                                            copy_s_128,
                                            zero_s_vec,
                                            sV_row_view[vi, slab_w, r >> 4, r & 15, vec_w, None],
                                        )
                                    cute.arch.sync_warp()
                                    cute.arch.fence_view_async_shared()

                                tOrPi = tOrP_0 if p_idx == 0 else tOrP_1
                                vi_lo = vi * 2
                                vi_hi = vi * 2 + 1

                                pipeline_o_lo.producer_acquire(o_lo_prod)
                                tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, not is_r_start_0)
                                cute.gemm(tiled_mma_pv, tO_gemm_lo, tOrPi[None, None, 0], tOrV[None, None, 0, vi_lo], tO_gemm_lo)
                                tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(tiled_mma_pv, tO_gemm_lo, tOrPi[None, None, 1], tOrV[None, None, 1, vi_lo], tO_gemm_lo)
                                pipeline_o_lo.producer_commit(o_lo_prod)
                                o_lo_prod.advance()

                                pipeline_o_hi.producer_acquire(o_hi_prod)
                                tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, not is_r_start_0)
                                cute.gemm(tiled_mma_pv, tO_gemm_hi, tOrPi[None, None, 0], tOrV[None, None, 0, vi_hi], tO_gemm_hi)
                                tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(tiled_mma_pv, tO_gemm_hi, tOrPi[None, None, 1], tOrV[None, None, 1, vi_hi], tO_gemm_hi)
                                pipeline_o_hi.producer_commit(o_hi_prod)
                                o_hi_prod.advance()

                                if t + 2 < num_kv64:
                                    pipeline_s.producer_acquire(s_prod)
                                    pipeline_kv.consumer_wait(kv_cons)
                                    sm100_utils.gemm(
                                        tiled_mma_qk,
                                        tS_gemm,
                                        tCrA=tSrQ[None, None, None, 0],
                                        tCrB=tSrK[None, None, None, kv_cons.index],
                                        zero_init=True,
                                    )
                                    if t + 2 == num_kv64 - 1:
                                        pipeline_q.consumer_release(q_cons)
                                    pipeline_s.producer_commit(s_prod)
                                    s_prod.advance()
                                    pipeline_kv.consumer_release(kv_cons)
                                    kv_cons.advance()

                                pipeline_o_lo.producer_acquire(o_lo_prod)
                                tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(tiled_mma_pv, tO_gemm_lo, tOrPi[None, None, 2], tOrV[None, None, 2, vi_lo], tO_gemm_lo)
                                cute.gemm(tiled_mma_pv, tO_gemm_lo, tOrPi[None, None, 3], tOrV[None, None, 3, vi_lo], tO_gemm_lo)
                                pipeline_o_lo.producer_commit(o_lo_prod)
                                o_lo_prod.advance()

                                pipeline_o_hi.producer_acquire(o_hi_prod)
                                tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(tiled_mma_pv, tO_gemm_hi, tOrPi[None, None, 2], tOrV[None, None, 2, vi_hi], tO_gemm_hi)
                                cute.gemm(tiled_mma_pv, tO_gemm_hi, tOrPi[None, None, 3], tOrV[None, None, 3, vi_hi], tO_gemm_hi)
                                pipeline_o_hi.producer_commit(o_hi_prod)
                                o_hi_prod.advance()

                                pipeline_kv.consumer_release(v_state)
                                pipeline_p.consumer_release(p_cons)
                                p_cons.advance()
                            q_cons.advance()
                    work_id += num_ctas
                tmem.relinquish_alloc_permit()
                tmem_alloc_barrier.arrive_and_wait()
                tmem.free(tmem_ptr)

            elif warp_idx == 13:
                cute.arch.setmaxregister_decrease(self.reg_other)
                q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                kv_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.kv_stage)
                if const_expr(self.is_paged):
                    sK_paged = storage.sKV.get_tensor(
                        cute.make_layout((PAGE_SIZE, 64, 4, 4, self.kv_stage), stride=(64, 1, 4096, 1024, 16384)),
                        swizzle=sK_l.inner,
                    )
                    sV_paged = storage.sKV.get_tensor(
                        cute.make_layout((64, PAGE_SIZE, 4, 4, self.kv_stage), stride=(1, 64, 4096, 1024, 16384)),
                        swizzle=sV128_l.inner,
                    )
                    tKsKp_all, tKgKp = cpasync.tma_partition(
                        tma_Kp,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sK_paged, 0, 3),
                        cute.zipped_divide(gKp_tma, (PAGE_SIZE, 64, 4)),
                    )
                    tVsVp_all, tVgVp = cpasync.tma_partition(
                        tma_Vp,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sV_paged, 0, 3),
                        cute.zipped_divide(gVp_tma, (64, PAGE_SIZE, 4)),
                    )
                    if const_expr(self.coalesce_pages):
                        sK_full = storage.sKV.get_tensor(
                            cute.make_layout((KV_TILE, 64, 4, self.kv_stage), stride=(64, 1, 4096, 16384)),
                            swizzle=sK_l.inner,
                        )
                        sV_full = storage.sKV.get_tensor(
                            cute.make_layout((64, KV_TILE, 4, self.kv_stage), stride=(1, 64, 4096, 16384)),
                            swizzle=sV128_l.inner,
                        )
                        tKsKc, tKgKc = cpasync.tma_partition(
                            tma_Kc,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(sK_full, 0, 3),
                            cute.zipped_divide(gKc_tma, (KV_TILE, 64, 4)),
                        )
                        tVsVc, tVgVc = cpasync.tma_partition(
                            tma_Vc,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(sV_full, 0, 3),
                            cute.zipped_divide(gVc_tma, (64, KV_TILE, 4)),
                        )
                sQ_g = cute.group_modes(sQ[None, None, None, 0], 0, 3)
                cp_q = Int64(TMA_EVICT_FIRST)
                cp_kv = Int64(TMA_EVICT_LAST if self.evict_kv else TMA_EVICT_NORMAL)
                work_id = bidx
                while work_id < padded_work:
                    group_id = work_id // group_stride
                    rem0 = work_id - group_id * group_stride
                    batch_idx = rem0 // unit_stride
                    rem1 = rem0 - batch_idx * unit_stride
                    m_sub = rem1 // HKV
                    kv_head = rem1 - m_sub * HKV
                    m_block = (num_groups - 1 - group_id) * group_m_eff + (group_m_eff - 1 - m_sub)
                    q_start = mQSL[batch_idx] if const_expr(self.is_ragged_q) else Int32(0)
                    req_q_len = (mQSL[batch_idx + 1] - q_start) if const_expr(self.is_ragged_q) else max_q_len
                    kv_len = (
                        mSL[batch_idx]
                        if const_expr(self.is_paged)
                        else (req_q_len if const_expr(self.is_varlen) else contig_kv_len)
                    )
                    context_len = kv_len - req_q_len
                    if m_block * Q_TILE_CTA < req_q_len:
                        c_last_q = cutlass.min(req_q_len - 1, m_block * Q_TILE_CTA + 63)
                        first_visible = cutlass.max(0, context_len + m_block * Q_TILE_CTA - WINDOW_SIZE + 1)
                        last_visible = cutlass.min(kv_len - 1, context_len + c_last_q)
                        if first_visible <= last_visible:
                            first_kv64 = first_visible // KV_TILE
                            num_kv64 = (last_visible // KV_TILE) - first_kv64 + 1
                            if const_expr(self.is_ragged_q):
                                mQ_off = cute.domain_offset(((0, q_start), 0, 0), mQ_p)
                                gQ_tile = cute.local_tile(mQ_off[None, None, kv_head], (128, 256), (m_block, 0))
                            else:
                                gQ_tile = cute.local_tile(mQ_p[None, None, kv_head, batch_idx], (128, 256), (m_block, 0))
                            tSgQ = thr_mma_qk.partition_A(gQ_tile)
                            tQsQ, tQgQ = cpasync.tma_partition(tma_Q, 0, cute.make_layout(1), sQ_g, cute.group_modes(tSgQ, 0, 3))
                            pipeline_q.producer_acquire(q_prod)
                            cute.copy(tma_Q, tQgQ, tQsQ, tma_bar_ptr=pipeline_q.producer_get_barrier(q_prod), cache_policy=cp_q)
                            q_prod.advance()

                            if const_expr(not self.is_paged):
                                if const_expr(self.is_varlen):
                                    mK_off = cute.domain_offset((q_start, 0, 0), mK_t)
                                    gK_all = cute.local_tile(mK_off[None, None, kv_head], (KV_TILE, 256), (None, 0))
                                    mV_off = cute.domain_offset((0, q_start, 0), mV_t)
                                    gV_all = cute.local_tile(mV_off[None, None, kv_head], (256, KV_TILE), (0, None))
                                else:
                                    gK_all = cute.local_tile(mK_t[None, None, kv_head, batch_idx], (KV_TILE, 256), (None, 0))
                                    gV_all = cute.local_tile(mV_t[None, None, kv_head, batch_idx], (256, KV_TILE), (0, None))
                                tKsK, tKgK = cpasync.tma_partition(
                                    tma_K,
                                    0,
                                    cute.make_layout(1),
                                    cute.group_modes(sK, 0, 3),
                                    cute.group_modes(thr_mma_qk.partition_B(gK_all), 0, 3),
                                )
                                tVsV, tVgV = cpasync.tma_partition(
                                    tma_V,
                                    0,
                                    cute.make_layout(1),
                                    cute.group_modes(sV256, 0, 3),
                                    cute.group_modes(thr_mma_pv256.partition_B(gV_all), 0, 3),
                                )
                                pipeline_kv.producer_acquire(kv_prod)
                                cute.copy(
                                    tma_K,
                                    tKgK[None, first_kv64],
                                    tKsK[None, kv_prod.index],
                                    tma_bar_ptr=pipeline_kv.producer_get_barrier(kv_prod),
                                    cache_policy=cp_kv,
                                )
                                kv_prod.advance()
                                if num_kv64 >= 2:
                                    pipeline_kv.producer_acquire(kv_prod)
                                    cute.copy(
                                        tma_K,
                                        tKgK[None, first_kv64 + 1],
                                        tKsK[None, kv_prod.index],
                                        tma_bar_ptr=pipeline_kv.producer_get_barrier(kv_prod),
                                        cache_policy=cp_kv,
                                    )
                                    kv_prod.advance()
                                for t in cutlass.range(0, num_kv64, unroll=1):
                                    pipeline_kv.producer_acquire(kv_prod)
                                    cute.copy(
                                        tma_V,
                                        tVgV[None, first_kv64 + t],
                                        tVsV[None, kv_prod.index],
                                        tma_bar_ptr=pipeline_kv.producer_get_barrier(kv_prod),
                                        cache_policy=cp_kv,
                                    )
                                    kv_prod.advance()
                                    if t + 2 < num_kv64:
                                        pipeline_kv.producer_acquire(kv_prod)
                                        cute.copy(
                                            tma_K,
                                            tKgK[None, first_kv64 + t + 2],
                                            tKsK[None, kv_prod.index],
                                            tma_bar_ptr=pipeline_kv.producer_get_barrier(kv_prod),
                                            cache_policy=cp_kv,
                                        )
                                        kv_prod.advance()
                            else:
                                for init_i in cutlass.range_constexpr(2):
                                    if num_kv64 > init_i:
                                        k_base = (first_kv64 + init_i) * KV_TILE
                                        lp = (first_kv64 + init_i) * 4
                                        n_pg = cutlass.min(4, (kv_len - k_base + 15) // 16)
                                        done_c = False
                                        if const_expr(self.coalesce_pages):
                                            if n_pg == 4:
                                                p0 = mBT[batch_idx, lp]
                                                if (
                                                    ((p0 & 3) == 0)
                                                    and (mBT[batch_idx, lp + 1] == p0 + 1)
                                                    and (mBT[batch_idx, lp + 2] == p0 + 2)
                                                    and (mBT[batch_idx, lp + 3] == p0 + 3)
                                                ):
                                                    pipeline_kv.producer_acquire(kv_prod)
                                                    cute.copy(
                                                        tma_Kc,
                                                        tKgKc[None, (p0 >> 2, 0, 0, kv_head)],
                                                        tKsKc[None, kv_prod.index],
                                                        tma_bar_ptr=pipeline_kv.producer_get_barrier(kv_prod),
                                                        cache_policy=cp_kv,
                                                    )
                                                    done_c = True
                                        if not done_c:
                                            pipeline_kv.producer_acquire(kv_prod, expected_tx=Int32(n_pg * 8192))
                                            mb = pipeline_kv.producer_get_barrier(kv_prod)
                                            for pg in cutlass.range(0, n_pg, unroll=1):
                                                cute.copy(
                                                    tma_Kp,
                                                    tKgKp[None, (0, 0, 0, kv_head, mBT[batch_idx, lp + pg])],
                                                    tKsKp_all[None, pg, kv_prod.index],
                                                    tma_bar_ptr=mb,
                                                    cache_policy=cp_kv,
                                                )
                                        kv_prod.advance()

                                for t in cutlass.range(0, num_kv64, unroll=1):
                                    tv = first_kv64 + t
                                    v_base = tv * KV_TILE
                                    lpv = tv * 4
                                    n_pgv = cutlass.min(4, (kv_len - v_base + 15) // 16)
                                    done_cv = False
                                    if const_expr(self.coalesce_pages):
                                        if n_pgv == 4:
                                            vp0 = mBT[batch_idx, lpv]
                                            if (
                                                ((vp0 & 3) == 0)
                                                and (mBT[batch_idx, lpv + 1] == vp0 + 1)
                                                and (mBT[batch_idx, lpv + 2] == vp0 + 2)
                                                and (mBT[batch_idx, lpv + 3] == vp0 + 3)
                                            ):
                                                pipeline_kv.producer_acquire(kv_prod)
                                                cute.copy(
                                                    tma_Vc,
                                                    tVgVc[None, (0, vp0 >> 2, 0, kv_head)],
                                                    tVsVc[None, kv_prod.index],
                                                    tma_bar_ptr=pipeline_kv.producer_get_barrier(kv_prod),
                                                    cache_policy=cp_kv,
                                                )
                                                done_cv = True
                                    if not done_cv:
                                        pipeline_kv.producer_acquire(kv_prod, expected_tx=Int32(n_pgv * 8192))
                                        mbv = pipeline_kv.producer_get_barrier(kv_prod)
                                        for pg in cutlass.range(0, n_pgv, unroll=1):
                                            cute.copy(
                                                tma_Vp,
                                                tVgVp[None, (0, 0, 0, kv_head, mBT[batch_idx, lpv + pg])],
                                                tVsVp_all[None, pg, kv_prod.index],
                                                tma_bar_ptr=mbv,
                                                cache_policy=cp_kv,
                                            )
                                    kv_prod.advance()

                                    if t + 2 < num_kv64:
                                        tk = first_kv64 + t + 2
                                        k_base = tk * KV_TILE
                                        lpk = tk * 4
                                        n_pgk = cutlass.min(4, (kv_len - k_base + 15) // 16)
                                        done_ck = False
                                        if const_expr(self.coalesce_pages):
                                            if n_pgk == 4:
                                                kp0 = mBT[batch_idx, lpk]
                                                if (
                                                    ((kp0 & 3) == 0)
                                                    and (mBT[batch_idx, lpk + 1] == kp0 + 1)
                                                    and (mBT[batch_idx, lpk + 2] == kp0 + 2)
                                                    and (mBT[batch_idx, lpk + 3] == kp0 + 3)
                                                ):
                                                    pipeline_kv.producer_acquire(kv_prod)
                                                    cute.copy(
                                                        tma_Kc,
                                                        tKgKc[None, (kp0 >> 2, 0, 0, kv_head)],
                                                        tKsKc[None, kv_prod.index],
                                                        tma_bar_ptr=pipeline_kv.producer_get_barrier(kv_prod),
                                                        cache_policy=cp_kv,
                                                    )
                                                    done_ck = True
                                        if not done_ck:
                                            pipeline_kv.producer_acquire(kv_prod, expected_tx=Int32(n_pgk * 8192))
                                            mbk = pipeline_kv.producer_get_barrier(kv_prod)
                                            for pg in cutlass.range(0, n_pgk, unroll=1):
                                                cute.copy(
                                                    tma_Kp,
                                                    tKgKp[None, (0, 0, 0, kv_head, mBT[batch_idx, lpk + pg])],
                                                    tKsKp_all[None, pg, kv_prod.index],
                                                    tma_bar_ptr=mbk,
                                                    cache_policy=cp_kv,
                                                )
                                        kv_prod.advance()
                    work_id += num_ctas
            else:
                cute.arch.setmaxregister_decrease(self.reg_other)


def _fa4_aot_source_files():
    from pathlib import Path

    return (
        Path(__file__),
        Path(_cute_ptx_math.__file__),
        Path(_cute_ptx_math.__file__).with_name("fa4") / "fa4-helper-sha256.json",
    )


def _contig_layout_sig(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor, lse: torch.Tensor
) -> tuple:
    return (
        q.shape[0] == 1,
        q.shape[2] == 1,
        k.shape[2] == 1,
        q.stride(1) < q.stride(2),
        k.stride(1) < k.stride(2),
        v.stride(1) < v.stride(2),
        o.stride(1) < o.stride(2),
        tuple(s == 0 for s in q.stride()),
        tuple(s == 0 for s in k.stride()),
        tuple(s == 0 for s in v.stride()),
        tuple(s == 0 for s in o.stride()),
        tuple(s == 0 for s in lse.stride()),
    )


def _make_contig_dummies(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor, lse: torch.Tensor
):
    dev = q.device
    b_d = 1 if q.shape[0] == 1 else 2
    lq_d = 1 if q.shape[2] == 1 else 2
    lk_d = 1 if k.shape[2] == 1 else 2

    def _dummy_4d(ref: torch.Tensor, heads: int, seq_len: int) -> torch.Tensor:
        if ref.stride(1) < ref.stride(2):
            base = torch.empty((b_d, seq_len, heads, HEAD_DIM), dtype=ref.dtype, device=dev).transpose(1, 2)
        else:
            base = torch.empty((b_d, heads, seq_len, HEAD_DIM), dtype=ref.dtype, device=dev)
        if any(s == 0 and n > 1 for s, n in zip(ref.stride(), base.shape)):
            new_strides = tuple(0 if r_s == 0 else b_s for r_s, b_s in zip(ref.stride(), base.stride()))
            base = torch.as_strided(base, base.shape, new_strides)
        return base

    dlse = torch.empty((b_d, HQ, lq_d), dtype=torch.float32, device=dev)
    if any(s == 0 and n > 1 for s, n in zip(lse.stride(), dlse.shape)):
        dlse = torch.as_strided(
            dlse,
            dlse.shape,
            tuple(0 if r_s == 0 else b_s for r_s, b_s in zip(lse.stride(), dlse.stride())),
        )
    return _dummy_4d(q, HQ, lq_d), _dummy_4d(k, HKV, lk_d), _dummy_4d(v, HKV, lk_d), _dummy_4d(o, HQ, lq_d), dlse


def _get_compiled_contig_1cta(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
):
    kv_stage_eff = 4
    num_ctas_cap = max(1, _mp_count(q.device))
    key = ("contig1cta_v3", q.device.index, kv_stage_eff, 64, num_ctas_cap, *_contig_layout_sig(q, k, v, o, lse))
    cache = _compiled_cache()
    fn = cache.get(key)
    if fn is None:
        from ...common.cute_aot_cache import load_or_compile_cute_aot

        def _build_contig_1cta():
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            dq, dk, dv, do, dlse = _make_contig_dummies(q, k, v, o, lse)
            op = Gemma4SwaForward1CtaSm100(
                is_paged=False,
                coalesce_pages=False,
                kv_stage=kv_stage_eff,
                evict_kv=False,
                group_m=1,
                num_ctas_cap=num_ctas_cap,
            )
            return cute.compile(
                op.forward_contig,
                to_cute_tensor(dq, assumed_align=16),
                to_cute_tensor(dk, assumed_align=16),
                to_cute_tensor(dv, assumed_align=16),
                to_cute_tensor(do, assumed_align=16),
                to_cute_tensor(dlse, assumed_align=4),
                stream,
                options="--enable-tvm-ffi",
            )

        fn = load_or_compile_cute_aot(
            key_parts=("gemma4_swa_fa4_contig1cta_v3", key[2:]),
            source_files=_fa4_aot_source_files(),
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build_contig_1cta,
        )
        cache[key] = fn
    return fn


def _get_compiled_paged_1cta(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    output: torch.Tensor,
    lse: torch.Tensor,
    max_query_len: int,
):
    del query_start_loc, output, lse, max_query_len
    kv_stage_eff = 4
    num_ctas_cap = max(1, _mp_count(query.device))
    can_coalesce = (
        key_cache.shape[0] >= 4
        and key_cache.stride(0) == PAGE_SIZE * key_cache.stride(1)
        and value_cache.stride(0) == PAGE_SIZE * value_cache.stride(1)
    )
    key = (
        "paged1cta_v1",
        query.device.index,
        kv_stage_eff,
        64,
        num_ctas_cap,
        can_coalesce,
        query.shape[0] == 1,
        key_cache.shape[0] == 1,
        seq_lens.shape[0] == 1,
        block_table.shape[1] == 1,
    )
    cache = _compiled_cache()
    fn = cache.get(key)
    if fn is None:
        from ...common.cute_aot_cache import load_or_compile_cute_aot

        dev = query.device
        q_rows = 1 if query.shape[0] == 1 else 2
        n_blocks = 1 if key_cache.shape[0] == 1 else (4 if can_coalesce else 2)
        n_seqs = 1 if seq_lens.shape[0] == 1 else 2
        n_cols = 1 if block_table.shape[1] == 1 else 2

        def _build_paged_1cta():
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            dq = torch.empty((q_rows, HQ, HEAD_DIM), dtype=torch.bfloat16, device=dev)
            dkc = torch.empty((n_blocks, PAGE_SIZE, HKV, HEAD_DIM), dtype=torch.bfloat16, device=dev)
            dvc = torch.empty((n_blocks, PAGE_SIZE, HKV, HEAD_DIM), dtype=torch.bfloat16, device=dev)
            dqsl = torch.empty((n_seqs + 1,), dtype=torch.int32, device=dev)
            dsl = torch.empty((n_seqs,), dtype=torch.int32, device=dev)
            dbt = torch.empty((n_seqs, n_cols), dtype=torch.int32, device=dev)
            dout = torch.empty((q_rows, HQ, HEAD_DIM), dtype=torch.bfloat16, device=dev)
            dlse = torch.empty((q_rows, HQ), dtype=torch.float32, device=dev)
            op = Gemma4SwaForward1CtaSm100(
                is_paged=True,
                coalesce_pages=can_coalesce,
                kv_stage=kv_stage_eff,
                evict_kv=False,
                group_m=1,
                num_ctas_cap=num_ctas_cap,
            )
            return cute.compile(
                op.forward_paged,
                to_cute_tensor(dq, assumed_align=16),
                to_cute_tensor(dkc, assumed_align=16),
                to_cute_tensor(dvc, assumed_align=16),
                to_cute_tensor(dqsl, assumed_align=4),
                to_cute_tensor(dsl, assumed_align=4),
                to_cute_tensor(dbt, assumed_align=4),
                to_cute_tensor(dout, assumed_align=16),
                to_cute_tensor(dlse, assumed_align=4),
                Int32(0),
                stream,
                options="--enable-tvm-ffi",
            )

        fn = load_or_compile_cute_aot(
            key_parts=("gemma4_swa_fa4_paged1cta_v1", key[2:]),
            source_files=_fa4_aot_source_files(),
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build_paged_1cta,
        )
        cache[key] = fn
    return fn


def _get_compiled_contig(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor, lse: torch.Tensor, kv_stage: int = 7):
    kv_stage_eff = min(int(kv_stage), 7)
    num_clusters_cap = max(1, _mp_count(q.device) // 2)
    key = ("contig_v6", q.device.index, kv_stage_eff, 16, 64, num_clusters_cap, *_contig_layout_sig(q, k, v, o, lse))
    cache = _compiled_cache()
    fn = cache.get(key)
    if fn is None:
        from ...common.cute_aot_cache import load_or_compile_cute_aot

        def _build_contig():
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            dq, dk, dv, do, dlse = _make_contig_dummies(q, k, v, o, lse)
            op = Gemma4SwaForwardSm100(
                kv_stage=kv_stage_eff,
                evict_kv=False,
                num_clusters_cap=num_clusters_cap,
            )
            return cute.compile(
                op.forward_contig,
                to_cute_tensor(dq, assumed_align=16),
                to_cute_tensor(dk, assumed_align=16),
                to_cute_tensor(dv, assumed_align=16),
                to_cute_tensor(do, assumed_align=16),
                to_cute_tensor(dlse, assumed_align=4),
                stream,
                options="--enable-tvm-ffi",
            )

        fn = load_or_compile_cute_aot(
            key_parts=("gemma4_swa_fa4_contig_v6", key[2:]),
            source_files=_fa4_aot_source_files(),
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build_contig,
        )
        cache[key] = fn
    return fn


def gemma4_swa_fa4_contiguous_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    output: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    kv_stage: int = 7,
):
    if output is None:
        output = torch.empty_like(q)
    if lse is None:
        lse = torch.empty(q.shape[:3], device=q.device, dtype=torch.float32)
    if q.numel() == 0:
        return output, lse
    torch.cuda.set_device(q.device)
    if int(kv_stage) == 7 and q.shape[2] <= 131072:
        fn = _get_compiled_contig_1cta(q, k, v, output, lse)
    else:
        fn = _get_compiled_contig(q, k, v, output, lse, kv_stage=kv_stage)
    fn(q, k, v, output, lse)
    return output, lse


def gemma4_swa_fa4_paged_forward(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    *,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_query_len: int,
    output: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    kv_stage: int = 7,
):
    del kv_stage
    if output is None:
        output = torch.empty_like(query)
    if lse is None:
        lse = torch.empty(query.shape[:2], device=query.device, dtype=torch.float32)
    if query.numel() == 0 or int(max_query_len) <= 0 or seq_lens.shape[0] <= 0:
        return output, lse
    torch.cuda.set_device(query.device)
    fn = _get_compiled_paged_1cta(
        query, key_cache, value_cache, query_start_loc, seq_lens, block_table, output, lse, max_query_len
    )
    fn(query, key_cache, value_cache, query_start_loc, seq_lens, block_table, output, lse, int(max_query_len))
    return output, lse


def _get_compiled_varlen_1cta(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens: torch.Tensor,
    output: torch.Tensor,
    lse: torch.Tensor,
):
    del key, value, cu_seqlens, output, lse
    kv_stage_eff = 4
    num_ctas_cap = max(1, _mp_count(query.device))
    total_is_1 = query.shape[0] == 1
    key = (
        "varlen1cta_v1",
        query.device.index,
        kv_stage_eff,
        64,
        num_ctas_cap,
        total_is_1,
    )
    cache = _compiled_cache()
    fn = cache.get(key)
    if fn is None:
        from ...common.cute_aot_cache import load_or_compile_cute_aot

        dev = query.device
        q_rows = 1 if total_is_1 else 2

        def _build_varlen_1cta():
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            dq = torch.empty((q_rows, HQ, HEAD_DIM), dtype=torch.bfloat16, device=dev)
            dk = torch.empty((q_rows, HKV, HEAD_DIM), dtype=torch.bfloat16, device=dev)
            dv = torch.empty((q_rows, HKV, HEAD_DIM), dtype=torch.bfloat16, device=dev)
            dcu = torch.empty((3,), dtype=torch.int32, device=dev)
            dout = torch.empty((q_rows, HQ, HEAD_DIM), dtype=torch.bfloat16, device=dev)
            dlse = torch.empty((q_rows, HQ), dtype=torch.float32, device=dev)
            op = Gemma4SwaForward1CtaSm100(
                is_paged=False,
                is_varlen=True,
                coalesce_pages=False,
                kv_stage=kv_stage_eff,
                evict_kv=False,
                group_m=1,
                num_ctas_cap=num_ctas_cap,
            )
            return cute.compile(
                op.forward_varlen,
                to_cute_tensor(dq, assumed_align=16),
                to_cute_tensor(dk, assumed_align=16),
                to_cute_tensor(dv, assumed_align=16),
                to_cute_tensor(dcu, assumed_align=4, leading_dim=0),
                to_cute_tensor(dout, assumed_align=16),
                to_cute_tensor(dlse, assumed_align=4),
                Int32(0),
                stream,
                options="--enable-tvm-ffi",
            )

        fn = load_or_compile_cute_aot(
            key_parts=("gemma4_swa_fa4_varlen1cta_v1", key[2:]),
            source_files=_fa4_aot_source_files(),
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build_varlen_1cta,
        )
        cache[key] = fn
    return fn


def gemma4_swa_fa4_varlen_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor,
    max_query_len: int,
    output: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
):
    if output is None:
        output = torch.empty_like(query)
    if lse is None:
        lse = torch.empty(query.shape[:2], device=query.device, dtype=torch.float32)
    if query.numel() == 0 or int(max_query_len) <= 0 or cu_seqlens.shape[0] < 2:
        return output, lse
    torch.cuda.set_device(query.device)
    q_c = query if query.is_contiguous() else query.contiguous()
    k_c = key if key.is_contiguous() else key.contiguous()
    v_c = value if value.is_contiguous() else value.contiguous()
    cu_c = cu_seqlens if cu_seqlens.is_contiguous() else cu_seqlens.contiguous()
    direct_out = output.is_contiguous() and (output.data_ptr() % 16) == 0
    out_c = output if direct_out else torch.empty_like(q_c)
    direct_lse = lse.is_contiguous() and (lse.data_ptr() % 4) == 0
    lse_c = lse if direct_lse else torch.empty(q_c.shape[:2], device=q_c.device, dtype=torch.float32)
    fn = _get_compiled_varlen_1cta(q_c, k_c, v_c, cu_c, out_c, lse_c)
    fn(q_c, k_c, v_c, cu_c, out_c, lse_c, int(max_query_len))
    if not direct_out:
        output.copy_(out_c)
    if not direct_lse:
        lse.copy_(lse_c)
    return output, lse
