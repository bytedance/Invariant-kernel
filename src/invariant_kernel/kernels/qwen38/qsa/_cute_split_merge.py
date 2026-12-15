# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 (B200) CuTe QSA split-compaction and sequential 8-split reduction kernels."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass.cute.typing import Float32, Int32, Int64, Uint32
import cutlass.utils as utils

from ...common.cute_ptx_math import (
    _atomic_add_i32,
    _f32_add,
    _f32_fma_uncontracted,
    _f32_mul,
)
from ._cute_common import (
    QWEN38_QSA_FWD_BLOCK_N,
    QWEN38_QSA_FWD_NUM_SPLITS,
    QWEN38_QSA_FWD_NUM_TILES,
    QWEN38_QSA_FWD_TOPK,
    resolve_qsa_num_kv_heads,
)


class QsaCompactSplitsSm100:
    """High-occupancy 256-thread SM100 split compaction kernel (zero-spill, 1 HBM burst, PDL).

    Scans mRoutes across all (q_block, head_group, split) work items at 100% occupancy (8 CTAs/SM):
    - Empty splits immediately write -inf to mPartLSE and are skipped completely by QsaForwardSm100D256.
    - Non-empty splits append packed (split << 16 | eff_qb) into mActiveList and increment mWorkCounters[hg*4 + 2].
    """

    NUM_SPLITS = QWEN38_QSA_FWD_NUM_SPLITS
    NUM_TILES = QWEN38_QSA_FWD_NUM_TILES
    N_MMA = QWEN38_QSA_FWD_BLOCK_N
    TOPK = QWEN38_QSA_FWD_TOPK

    def __init__(self, group_size: int, r_q: int, *, num_kv_heads: int | None = None):
        assert group_size in (6, 8, 12)
        assert r_q in (8, 12, 14, 16, 20)
        self.group_size = int(group_size)
        self.r_q = int(r_q)
        self.num_kv_heads = resolve_qsa_num_kv_heads(self.group_size, num_kv_heads)
        assert self.num_kv_heads in (1, 2)
        self.num_head_groups = self.num_kv_heads
        self.num_query_heads = self.num_kv_heads * self.group_size

    @cute.jit
    def __call__(
        self,
        num_rows: Int32,
        has_valid_count: Int32,
        mRoutes: cute.Tensor,
        mPartLSE: cute.Tensor,
        mWorkCounters: cute.Tensor,
        mActiveList: cute.Tensor,
        stream,
    ):
        @cute.struct
        class SharedStorage:
            sHit: cute.struct.Align[cute.struct.MemRange[Uint32, 1], 16]

        self.shared_storage = SharedStorage
        q_blocks = cute.ceil_div(num_rows, self.r_q)
        self.kernel(num_rows, q_blocks, has_valid_count, mRoutes, mPartLSE, mWorkCounters, mActiveList).launch(
            grid=(q_blocks, self.num_head_groups, self.NUM_SPLITS),
            block=(256, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        num_rows: Int32,
        total_q_blocks: Int32,
        has_valid_count: Int32,
        mRoutes: cute.Tensor,
        mPartLSE: cute.Tensor,
        mWorkCounters: cute.Tensor,
        mActiveList: cute.Tensor,
    ):
        qb, head_group, sp = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp_id = tidx >> Int32(5)
        lane = tidx & Int32(31)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sHit = storage.sHit.get_tensor(cute.make_layout((1,)))
        if tidx == Int32(0):
            sHit[0] = Uint32(0)
        cute.arch.barrier()
        cute.arch.griddepcontrol_wait()

        eff_qb = total_q_blocks - Int32(1) - qb
        q_base = eff_qb * Int32(self.r_q)
        active_q = num_rows - q_base
        if active_q > Int32(self.r_q):
            active_q = Int32(self.r_q)

        t_start = (sp * Int32(self.NUM_TILES)) // Int32(self.NUM_SPLITS)
        col_lo = t_start * Int32(self.N_MMA)

        if has_valid_count != Int32(0):
            if warp_id == Int32(0):
                vc_row = mRoutes[Int64(q_base + lane), Int32(self.TOPK)] if lane < active_q else Int32(0)
                if cute.arch.vote_any_sync(vc_row > col_lo) and lane == Int32(0):
                    sHit[0] = Uint32(1)
        else:
            rows_per_warp: cutlass.Constexpr[int] = self.r_q // 8
            rScan = cute.make_rmem_tensor((rows_per_warp * 8,), Int32)
            for k in cutlass.range_constexpr(rows_per_warp):
                rq = warp_id * Int32(rows_per_warp) + Int32(k)
                row_ok = rq < active_q
                row_g64 = Int64(q_base + rq)
                for blk in cutlass.range_constexpr(8):
                    cc = col_lo + Int32(blk * 32) + lane
                    rScan[k * 8 + blk] = mRoutes[row_g64, cc] if row_ok else Int32(-1)

            all_neg = rScan[0]
            for j in cutlass.range_constexpr(1, rows_per_warp * 8):
                all_neg = all_neg & rScan[j]

            if sp == Int32(self.NUM_SPLITS - 1) and lane < Int32(3):
                cc_tail = Int32(2048) + lane
                for k in cutlass.range_constexpr(rows_per_warp):
                    rq = warp_id * Int32(rows_per_warp) + Int32(k)
                    if rq < active_q:
                        all_neg = all_neg & mRoutes[Int64(q_base + rq), cc_tail]

            if cute.arch.vote_any_sync(all_neg >= Int32(0)) and lane == Int32(0):
                sHit[0] = Uint32(1)
        cute.arch.barrier()

        if sHit[0] != Uint32(0):
            if tidx == Int32(0):
                slot = _atomic_add_i32(mWorkCounters.iterator + head_group * Int32(4) + Int32(2), Int32(1))
                mActiveList[head_group * Int32(4096) + slot] = (sp << Int32(16)) | eff_qb
        else:
            active_m = active_q * Int32(self.group_size)
            if tidx < active_m:
                rq_z = tidx // Int32(self.group_size)
                hq_z = head_group * Int32(self.group_size) + (tidx - rq_z * Int32(self.group_size))
                mPartLSE[sp, Int64(q_base + rq_z), hq_z] = Float32(-float("inf"))

        cute.arch.griddepcontrol_launch_dependents()


class QsaMergeSplitsSm100:
    """Parallel sequential 0..7 reducer (32x8 or 32x6 CTA, 4 cols/thr) with -inf skip, PDL, and optional 0-ULP fused gate."""

    def __init__(
        self,
        num_heads: int,
        *,
        write_lse: bool,
        fused_gate: bool = False,
        write_ungated: bool = True,
    ):
        self.num_heads = int(num_heads)
        if self.num_heads % 8 == 0:
            self.heads_per_cta = 8
        elif self.num_heads % 6 == 0:
            self.heads_per_cta = 6
        else:
            raise ValueError(
                f"QsaMergeSplitsSm100 requires num_heads divisible by 8 or 6, got {num_heads}"
            )
        self.element_dtype = cutlass.BFloat16
        self.write_lse = bool(write_lse)
        self.fused_gate = bool(fused_gate)
        self.write_ungated = bool(write_ungated)

    @cute.jit
    def __call__(
        self,
        num_rows: Int32,
        mPartOut: cute.Tensor,
        mPartLSE: cute.Tensor,
        mOut: cute.Tensor,
        mGate: cute.Tensor,
        mGatedOut: cute.Tensor,
        mLSE: cute.Tensor,
        stream,
    ):
        self.kernel(num_rows, mPartOut, mPartLSE, mOut, mGate, mGatedOut, mLSE).launch(
            grid=(num_rows, self.num_heads // self.heads_per_cta, 1),
            block=(32, self.heads_per_cta, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        num_rows: Int32,
        mPartOut: cute.Tensor,
        mPartLSE: cute.Tensor,
        mOut: cute.Tensor,
        mGate: cute.Tensor,
        mGatedOut: cute.Tensor,
        mLSE: cute.Tensor,
    ):
        row, h_grp, _ = cute.arch.block_idx()
        c_tid, h_sub, _ = cute.arch.thread_idx()
        if row >= num_rows:
            cute.arch.nvvm.exit()

        row64 = Int64(row)
        head = h_grp * Int32(self.heads_per_cta) + h_sub
        lane = c_tid

        cute.arch.griddepcontrol_wait()

        neg_inf = Float32(-float("inf"))
        # 192-thr CTA (32x6 = 1 warp/head, 10 CTAs/SM -> 1,480 CTAs in 1 wave at L=1024!)
        # with 100% coalesced 128-bit LDG.E.128 (2x float4/lane) and 64-bit STG.E.64!
        rLse = cute.make_rmem_tensor((QWEN38_QSA_FWD_NUM_SPLITS,), Float32)
        for s in cutlass.range_constexpr(QWEN38_QSA_FWD_NUM_SPLITS):
            rLse[s] = mPartLSE[s, row64, head]

        rP0 = cute.make_rmem_tensor((4,), Float32)
        rP1 = cute.make_rmem_tensor((4,), Float32)
        rAcc0 = cute.make_rmem_tensor((4,), Float32)
        rAcc1 = cute.make_rmem_tensor((4,), Float32)
        rOut0 = cute.make_rmem_tensor((4,), self.element_dtype)
        rOut1 = cute.make_rmem_tensor((4,), self.element_dtype)
        rGate0 = cute.make_rmem_tensor((4,), self.element_dtype)
        rGate1 = cute.make_rmem_tensor((4,), self.element_dtype)

        total_max = neg_inf
        total_norm = Float32(0.0)
        for k in cutlass.range_constexpr(4):
            rAcc0[k] = Float32(0.0)
            rAcc1[k] = Float32(0.0)

        for s in cutlass.range_constexpr(QWEN38_QSA_FWD_NUM_SPLITS):
            part_lse = rLse[s]
            if part_lse > neg_inf:
                g_p4 = cute.flat_divide(mPartOut[s, row64, head, None], (4,))
                cute.autovec_copy(g_p4[None, lane], rP0)
                cute.autovec_copy(g_p4[None, lane + Int32(32)], rP1)
                next_tot_max = cute.arch.fmax(total_max, part_lse)
                tot_a = cute.math.exp2(_f32_add(total_max, -next_tot_max), fastmath=True) if (total_max > neg_inf) else Float32(0.0)
                part_b = cute.math.exp2(_f32_add(part_lse, -next_tot_max), fastmath=True)
                total_norm = _f32_fma_uncontracted(total_norm, tot_a, part_b)
                ta_p = (tot_a, tot_a)
                pb_p = (part_b, part_b)
                for k in cutlass.range_constexpr(0, 4, 2):
                    m0, m1 = cute.arch.mul_packed_f32x2((rP0[k], rP0[k + 1]), pb_p)
                    rAcc0[k], rAcc0[k + 1] = cute.arch.fma_packed_f32x2((rAcc0[k], rAcc0[k + 1]), ta_p, (m0, m1))
                    n0, n1 = cute.arch.mul_packed_f32x2((rP1[k], rP1[k + 1]), pb_p)
                    rAcc1[k], rAcc1[k + 1] = cute.arch.fma_packed_f32x2((rAcc1[k], rAcc1[k + 1]), ta_p, (n0, n1))
                total_max = next_tot_max

        has_tot = total_norm > Float32(0.0)
        inv_tot = (Float32(1.0) / total_norm) if has_tot else Float32(0.0)
        it_p = (inv_tot, inv_tot)
        for k in cutlass.range_constexpr(0, 4, 2):
            y0, y1 = cute.arch.mul_packed_f32x2((rAcc0[k], rAcc0[k + 1]), it_p)
            rOut0[k], rOut0[k + 1] = self.element_dtype(y0), self.element_dtype(y1)
            z0, z1 = cute.arch.mul_packed_f32x2((rAcc1[k], rAcc1[k + 1]), it_p)
            rOut1[k], rOut1[k + 1] = self.element_dtype(z0), self.element_dtype(z1)

        if cutlass.const_expr(self.write_ungated):
            g_o4 = cute.flat_divide(mOut[row64, head, None], (4,))
            cute.autovec_copy(rOut0, g_o4[None, lane])
            cute.autovec_copy(rOut1, g_o4[None, lane + Int32(32)])
        if cutlass.const_expr(self.fused_gate):
            log2_e = Float32(1.4426950408889634)
            g_g4 = cute.flat_divide(mGate[row64, head, None], (4,))
            cute.autovec_copy(g_g4[None, lane], rGate0)
            cute.autovec_copy(g_g4[None, lane + Int32(32)], rGate1)
            for k in cutlass.range_constexpr(4):
                g0 = Float32(rGate0[k])
                s0 = self.element_dtype(Float32(1.0) / (Float32(1.0) + cute.math.exp2(_f32_mul(-g0, log2_e), fastmath=True)))
                rOut0[k] = self.element_dtype(_f32_mul(Float32(rOut0[k]), Float32(s0)))
                g1 = Float32(rGate1[k])
                s1 = self.element_dtype(Float32(1.0) / (Float32(1.0) + cute.math.exp2(_f32_mul(-g1, log2_e), fastmath=True)))
                rOut1[k] = self.element_dtype(_f32_mul(Float32(rOut1[k]), Float32(s1)))
            g_go4 = cute.flat_divide(mGatedOut[row64, head, None], (4,))
            cute.autovec_copy(rOut0, g_go4[None, lane])
            cute.autovec_copy(rOut1, g_go4[None, lane + Int32(32)])

        if cutlass.const_expr(self.write_lse):
            if c_tid == Int32(0):
                ln2 = Float32(0.6931471805599453)
                lse_out = _f32_mul(
                    _f32_add(total_max, cute.math.log2(cute.arch.fmax(total_norm, Float32(1.0e-20)), fastmath=True)),
                    ln2,
                ) if has_tot else neg_inf
                mLSE[row64, head] = lse_out

__all__ = [
    "QsaCompactSplitsSm100",
    "QsaMergeSplitsSm100",
]
