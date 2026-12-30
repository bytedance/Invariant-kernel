# Copyright (c) 2022, the respective contributors, as shown by the flash-attention AUTHORS file
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: BSD-3-Clause
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-11-26.
#
# Original file was released under the BSD 3-Clause License, with the full
# license text available at src/invariant_kernel/kernels/common/fa4/LICENSE.flash-attention.
#
# This modified file is released under the same license.

"""Shared SM100 tcgen05 warp-specialized paged decode attention core.

Parameterizes Gemma 4 (QK512/PV256/KV32, page32, ungated) and Qwen 3.5
(D=256/KV64, page64|128, optional output gate) over a single warp-specialized
CuTe DSL base while preserving exact 0-ULP arithmetic and barrier schedules.
One CTA owns one KV head and its query heads (``kv_heads`` x ``qheads_per_kvhead``,
2 x 8 by default). The MMA tile is always eight query rows: with fewer query heads the
Q TMA zero-fills the rest of the tile, and those rows are never folded or stored.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from cuda.bindings import driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync, tcgen05
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as bh
from flash_attn.cute import blackwell_helpers as fbh
from flash_attn.cute.cute_dsl_utils import to_cute_tensor

from .. import cute_ptx_math as _cute_ptx_math
from ..cute_aot_cache import load_or_compile_cute_aot
from ..cute_ptx_math import (
    _add_rn,
    _cvt_bf16_rn,
    _ex2_ftz,
    _ex2_noftz,
    _fma_rn,
    _lg2_ftz,
    _mul_rn,
    _nv_log2f,
    _rcp_rn,
    _sub_rn,
)


_EVICT_FIRST = 0x12F0000000000000
_EVICT_LAST = 0x14F0000000000000
_LOG2_E = 1.4426950408889634
_LN2 = 0.6931471805599453


class DecodeSm100WarpBase:
    """Shared WG0 softmax/rescale/fold/store and Warp-5 PV MMA building blocks."""

    kv_heads: int = 2
    qheads_per_kvhead: int = 8
    _o_md_count: int
    _softmax_vals_per_thread: int
    _softmax_sync_on_first: bool
    v_gran: int
    wg0_pre: bool
    has_gate: bool

    @cute.jit
    def _softmax_step(
        self,
        is_first: cutlass.Constexpr[bool],
        row_base, tidx, warp_idx, sm_h, sm_c, scale_qk, rState, sS, sP, sAlpha, sDoRescale,
        rO, tOgO_s, tOdO_d, thr_ld_o, thr_st_o, wg0_bar,
        pipe_p, st_p_p, pipe_pv, st_pv_c, pipe_res, st_res_p,
    ):
        p_slot = st_p_p.index
        n_vals: cutlass.Constexpr[int] = self._softmax_vals_per_thread
        sync_bar: cutlass.Constexpr[bool] = self._softmax_sync_on_first or (not is_first)
        if tidx < 64:
            pipe_p.producer_acquire(st_p_p)
            vals = cute.make_rmem_tensor((n_vals,), cutlass.Float32)
            m_val = cutlass.Float32(-float("inf")) if is_first else rState[0]
            for j in cutlass.range_constexpr(n_vals):
                v = sS[row_base + sm_c + j * 8, sm_h]
                vals[j] = v
                m_val = cute.arch.fmax(m_val, v)
            m_val = cute.arch.fmax(m_val, cute.arch.shuffle_sync_bfly(m_val, offset=4, mask=-1, mask_and_clamp=31))
            m_val = cute.arch.fmax(m_val, cute.arch.shuffle_sync_bfly(m_val, offset=2, mask=-1, mask_and_clamp=31))
            m_val = cute.arch.fmax(m_val, cute.arch.shuffle_sync_bfly(m_val, offset=1, mask=-1, mask_and_clamp=31))
            safe = cutlass.Float32(0.0) if m_val == cutlass.Float32(-float("inf")) else m_val
            a = cutlass.Float32(0.0)
            if not is_first:
                change = _mul_rn(_sub_rn(rState[0], safe), scale_qk)
                a = _ex2_ftz(change)
                if change >= cutlass.Float32(-8.0):
                    m_val = rState[0]
                    safe = m_val
                    a = cutlass.Float32(1.0)
            bias = _sub_rn(cutlass.Float32(0.0), _mul_rn(safe, scale_qk))
            for j in cutlass.range_constexpr(n_vals):
                vj = _ex2_ftz(_fma_rn(vals[j], scale_qk, bias))
                vals[j] = vj
                col = sm_c + j * 8
                sP[((sm_h, col & 15), 0, col >> 4, p_slot)] = _cvt_bf16_rn(vj)
            s_val = vals[0]
            if not is_first:
                s_add = _mul_rn(rState[1], a) if sm_c == 0 else cutlass.Float32(0.0)
                s_val = _add_rn(s_add, s_val)
            for j in cutlass.range_constexpr(1, n_vals):
                s_val = _add_rn(s_val, vals[j])
            s_val = _add_rn(s_val, cute.arch.shuffle_sync_bfly(s_val, offset=2, mask=-1, mask_and_clamp=31))
            s_val = _add_rn(s_val, cute.arch.shuffle_sync_bfly(s_val, offset=4, mask=-1, mask_and_clamp=31))
            s_val = _add_rn(s_val, cute.arch.shuffle_sync_bfly(s_val, offset=1, mask=-1, mask_and_clamp=31))
            rState[0] = m_val
            rState[1] = s_val
            if not is_first:
                if sm_c == 0:
                    sAlpha[p_slot, sm_h] = a
                need_res = a != cutlass.Float32(1.0)
                any_res = cute.arch.vote_any_sync(need_res)
                if (tidx & 31) == 0:
                    sDoRescale[p_slot, warp_idx] = 1 if any_res else 0
            cute.arch.fence_proxy("async.shared", space="cta")
            pipe_p.producer_commit(st_p_p)
            st_p_p.advance()
            if sync_bar:
                wg0_bar.arrive_and_wait()
        else:
            st_p_p.advance()
            if sync_bar:
                wg0_bar.arrive_and_wait()
        if not is_first:
            if (sDoRescale[p_slot, 0] + sDoRescale[p_slot, 1]) != 0:
                pipe_pv.consumer_wait(st_pv_c)
                cute.arch.fence_view_async_tmem_load()
                pipe_pv.consumer_release(st_pv_c)
                st_pv_c.advance()
                cute.copy(thr_ld_o, tOgO_s, rO)
                for md_idx in cutlass.range_constexpr(self._o_md_count):
                    for h in cutlass.range_constexpr(self.qheads_per_kvhead):
                        rO[md_idx * 8 + h] = _mul_rn(rO[md_idx * 8 + h], sAlpha[p_slot, h])
                cute.copy(thr_st_o, rO, tOdO_d)
                cute.arch.fence_view_async_tmem_store()
                pipe_res.producer_acquire(st_res_p)
                pipe_res.producer_commit(st_res_p)
                st_res_p.advance()
        return st_p_p, st_pv_c, st_res_p

    @cute.jit
    def _pv_step(
        self,
        is_first_pv: cutlass.Constexpr[bool],
        mma_pv, tmem_ptr, tOtO_l, tOrV, tOrP, sDoRescale,
        pipe_v, st_v_c, pipe_p, st_p_c, pipe_pv, st_pv_p, pipe_res, st_res_c,
    ):
        pipe_p.consumer_wait(st_p_c)
        p_slot = st_p_c.index
        if not is_first_pv:
            if (sDoRescale[p_slot, 0] + sDoRescale[p_slot, 1]) != 0:
                pipe_pv.producer_acquire(st_pv_p)
                pipe_pv.producer_commit(st_pv_p)
                st_pv_p.advance()
                pipe_res.consumer_wait(st_res_c)
                pipe_res.consumer_release(st_res_c)
                st_res_c.advance()
        num_grp: cutlass.Constexpr[int] = self._o_md_count // self.v_gran
        for g in cutlass.range_constexpr(num_grp):
            pipe_v.consumer_wait(st_v_c)
            base_s = st_v_c.index * self.v_gran
            for sub in cutlass.range_constexpr(self.v_gran):
                md = g * self.v_gran + sub
                tOm = cute.make_tensor(tmem_ptr + 16 + md * 8, tOtO_l)
                fbh.gemm(
                    mma_pv, tOm, tOrV[None, None, None, base_s + sub],
                    tOrP[None, None, None, p_slot], zero_init=is_first_pv,
                )
            pipe_v.consumer_release(st_v_c)
            st_v_c.advance()
        pipe_p.consumer_release(st_p_c)
        st_p_c.advance()
        return st_v_c, st_p_c, st_pv_p, st_res_c

    @cute.jit
    def _fold_split_step(
        self, tidx, sm_h, sm_c, scale_qk, log2_e, ln2, rState, sInv, sLse,
        rO, tOgO_s, thr_ld_o, wg0_bar, ppv, spvc, rAcc, rAccMax, rAccDen,
    ):
        if tidx < 64 and sm_c == 0 and sm_h < self.qheads_per_kvhead:
            sInv[sm_h] = cute.arch.rcp_approx(rState[1])
            sLse[sm_h] = _mul_rn(_fma_rn(rState[0], scale_qk, _lg2_ftz(rState[1])), ln2)
        if cutlass.const_expr(self.wg0_pre):
            wg0_bar.arrive_and_wait()
        ppv.consumer_wait(spvc)
        cute.arch.fence_view_async_tmem_load()
        cute.copy(thr_ld_o, tOgO_s, rO)
        ppv.consumer_release(spvc)
        spvc.advance()
        if cutlass.const_expr(not self.wg0_pre):
            wg0_bar.arrive_and_wait()
        for h in cutlass.range_constexpr(self.qheads_per_kvhead):
            local_lse, inv_s, m_old = sLse[h], sInv[h], rAccMax[h]
            new_max = cute.arch.fmax(m_old, local_lse)
            old_scale = cutlass.Float32(1.0) if new_max == m_old else _ex2_noftz(_mul_rn(_sub_rn(m_old, new_max), log2_e))
            new_scale = cutlass.Float32(1.0) if local_lse == new_max else _ex2_noftz(_mul_rn(_sub_rn(local_lse, new_max), log2_e))
            for md in cutlass.range_constexpr(self._o_md_count):
                p = _mul_rn(rO[md * 8 + h], inv_s)
                rAcc[md * 8 + h] = _fma_rn(rAcc[md * 8 + h], old_scale, _mul_rn(p, new_scale))
            rAccDen[h] = _fma_rn(rAccDen[h], old_scale, new_scale)
            rAccMax[h] = new_max
        return spvc

    @cute.jit
    def _store_partial_step(
        self, tidx, sm_h, sm_c, row_base, sp, scale_qk, ln2, rState, sInv, mL0, mP0,
        rO, tOgO_s, thr_ld_o, wg0_bar, ppv, spvc,
    ):
        sp64 = cutlass.Int64(sp)
        if tidx < 64 and sm_c == 0 and sm_h < self.qheads_per_kvhead:
            sInv[sm_h] = cute.arch.rcp_approx(rState[1])
            mL0[row_base + cutlass.Int64(sm_h), sp64] = _mul_rn(_fma_rn(rState[0], scale_qk, _lg2_ftz(rState[1])), ln2)
        if cutlass.const_expr(self.wg0_pre):
            wg0_bar.arrive_and_wait()
        ppv.consumer_wait(spvc)
        cute.arch.fence_view_async_tmem_load()
        cute.copy(thr_ld_o, tOgO_s, rO)
        ppv.consumer_release(spvc)
        spvc.advance()
        if cutlass.const_expr(not self.wg0_pre):
            wg0_bar.arrive_and_wait()
        for md in cutlass.range_constexpr(self._o_md_count):
            d_coord = cutlass.Int64(md * 128 + tidx)
            for h in cutlass.range_constexpr(self.qheads_per_kvhead):
                mP0[row_base + cutlass.Int64(h), sp64, d_coord] = _mul_rn(rO[md * 8 + h], sInv[h])
        return spvc

    @cute.jit
    def _emit_out(self, b, kh, h, d_coord, x_bf, mGate, mOut):
        if cutlass.const_expr(self.has_gate):
            g_f = mGate[b, kh * self.qheads_per_kvhead + h, d_coord].to(cutlass.Float32)
            sig = (cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.math.exp(-g_f))).to(cutlass.BFloat16)
            mOut[b, kh * self.qheads_per_kvhead + h, d_coord] = (x_bf.to(cutlass.Float32) * sig.to(cutlass.Float32)).to(cutlass.BFloat16)
        else:
            mOut[b, kh * self.qheads_per_kvhead + h, d_coord] = x_bf

    @cute.jit
    def _qk_mma_step(self, mma_qk, tStS_0, tStS_1, tSrK, tSrQ, pk, skc, pqk, sqkp):
        pk.consumer_wait(skc)
        pqk.producer_acquire(sqkp)
        if sqkp.index == 0:
            fbh.gemm(mma_qk, tStS_0, tSrK[None, None, None, skc.index], tSrQ, zero_init=True)
        else:
            fbh.gemm(mma_qk, tStS_1, tSrK[None, None, None, skc.index], tSrQ, zero_init=True)
        pk.consumer_release(skc)
        skc.advance()
        pqk.producer_commit(sqkp)
        sqkp.advance()
        return skc, sqkp


class DecodeSm100Base(DecodeSm100WarpBase):
    """Parameterized SM100 warp-specialized tcgen05 decode kernel.

    Variants:
      0: Single-split (splits == 1) writing direct output & LSE.
      3: Persistent multi-split worker (grid_z = nc) writing (rows, splits, D) partials + PDL signal.
      4: Single-CTA online split reduction writing direct output & LSE (no workspace / merge launch).
    """

    def __init__(
        self, *, head_dim: int, kv_tile: int, scale_qk_log2: float, variant: int = 0,
        region_size: int = 512, page_size: int = 32, k_stages: int = 2, p_stages: int = 3,
        sV_slots: int = 8, v_gran: int = 2, maxreg_w45: int = 0, evict_kv: bool = True,
        pdl_signal: bool = False, has_uk: bool = True, has_uq: bool = False, has_gate: bool = False,
        wg0_pre: bool = False, fold_prefix: bool = False, maxreg_wg0: int = 0,
        kv_heads: int = 2, qheads_per_kvhead: int = 8,
    ):
        assert head_dim in (256, 512) and kv_tile in (32, 64) and variant in (0, 3, 4)
        assert not fold_prefix or variant == 3
        assert region_size >= 64 and region_size % 64 == 0
        assert (page_size == 32 and region_size == 512) if kv_tile == 32 else (page_size in (64, 128))
        assert kv_heads >= 1 and 1 <= qheads_per_kvhead <= 8
        o_md_count = head_dim // 128
        assert sV_slots % v_gran == 0 and o_md_count % v_gran == 0
        self.kv_heads = kv_heads
        self.qheads_per_kvhead = qheads_per_kvhead
        self.head_dim = head_dim
        self.kv_tile = kv_tile
        self.qk_pair_mode = kv_tile == 32
        self._o_md_count = o_md_count
        self.o_cols = o_md_count * 8
        self.tmem_cols = 64 if o_md_count == 4 else 32
        self._softmax_vals_per_thread = kv_tile // 8
        self._softmax_sync_on_first = kv_tile == 64
        self.scale_qk_log2 = scale_qk_log2
        self.variant = variant
        self.region_size = region_size
        self.page_size = page_size
        self.k_stages = k_stages
        self.p_stages = p_stages
        self.sV_slots = sV_slots
        self.v_stages = sV_slots // v_gran
        self.v_gran = v_gran
        self.maxreg_w45 = maxreg_w45
        self.evict_kv = evict_kv
        self.pdl_signal = pdl_signal
        self.has_uk = has_uk
        self.has_uq = has_uq
        self.has_gate = has_gate
        self.wg0_pre = wg0_pre
        self.fold_prefix = fold_prefix
        self.maxreg_wg0 = maxreg_wg0

    @cute.jit
    def _launch_decode(
        self, mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mGate: cute.Tensor,
        mOut: cute.Tensor, mLse: cute.Tensor, mP0: cute.Tensor, mL0: cute.Tensor,
        mTable: cute.Tensor, mUsedK: cute.Tensor, mUsedQ: cute.Tensor,
        B: cutlass.Int32, nc: cutlass.Int32, splits: cutlass.Int32,
        fold_k0: cutlass.Int32, capacity: cutlass.Int32, stream: cuda.CUstream,
    ):
        mma_qk = bh.make_trivial_tiled_mma(
            cutlass.BFloat16, cutlass.BFloat16,
            cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,
            cutlass.Float32, tcgen05.CtaGroup.ONE, (64, 8),
        )
        mma_pv = bh.make_trivial_tiled_mma(
            cutlass.BFloat16, cutlass.BFloat16,
            cute.nvgpu.OperandMajorMode.MN, cute.nvgpu.OperandMajorMode.K,
            cutlass.Float32, tcgen05.CtaGroup.ONE, (128, 8),
        )
        mma_pv_o = bh.make_trivial_tiled_mma(
            cutlass.BFloat16, cutlass.BFloat16,
            cute.nvgpu.OperandMajorMode.MN, cute.nvgpu.OperandMajorMode.K,
            cutlass.Float32, tcgen05.CtaGroup.ONE, (128, self.o_cols),
        )
        tiler_qk = (64, 8, self.head_dim)
        tiler_pv = (128, 8, self.kv_tile)
        sQ_layout = bh.make_smem_layout_b(mma_qk, tiler_qk, cutlass.BFloat16, 1)
        sV_layout = bh.make_smem_layout_a(mma_pv, tiler_pv, cutlass.BFloat16, self.sV_slots)
        sP_layout = bh.make_smem_layout_b(mma_pv, tiler_pv, cutlass.BFloat16, self.p_stages)

        tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        if cutlass.const_expr(self.qk_pair_mode):
            mma_qk32 = bh.make_trivial_tiled_mma(
                cutlass.BFloat16, cutlass.BFloat16,
                cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,
                cutlass.Float32, tcgen05.CtaGroup.ONE, (64, 32),
            )
            atom_k = bh.make_smem_layout_atom(
                bh.get_smem_layout_atom_ab(cute.nvgpu.OperandMajorMode.K, cutlass.BFloat16, (64, self.head_dim)),
                cutlass.BFloat16,
            )
            sK_layout = bh.tile_to_mma_shape(
                atom_k, cute.append(mma_qk.partition_shape_A(cute.dice(tiler_qk, (1, None, 1))), self.k_stages), order=(2, 1, 3),
            )
            sK32_layout = bh.tile_to_mma_shape(
                atom_k, cute.append(mma_qk32.partition_shape_B(cute.dice((64, 32, self.head_dim), (None, 1, 1))), 1), order=(2, 1, 3),
            )
            tma_K, mK_tma = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mK, cute.select(sK32_layout, mode=[0, 1, 2]), (64, 32, self.head_dim), mma_qk32, (1, 1, 1, 1),
            )
            tx_k = cute.size_in_bytes(cutlass.BFloat16, cute.select(sK32_layout, mode=[0, 1, 2])) * 2
        else:
            mma_qk32 = mma_qk
            sK_layout = bh.make_smem_layout_a(mma_qk, tiler_qk, cutlass.BFloat16, self.k_stages)
            sK32_layout = sK_layout
            tma_K, mK_tma = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mK, cute.select(sK_layout, mode=[0, 1, 2]), tiler_qk, mma_qk, (1, 1, 1, 1),
            )
            tx_k = cute.size_in_bytes(cutlass.BFloat16, cute.select(sK_layout, mode=[0, 1, 2]))

        tma_Q, mQ_tma = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op, mQ, cute.select(sQ_layout, mode=[0, 1, 2]), tiler_qk, mma_qk, (1, 1, 1, 1),
        )
        tma_V, mV_tma = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op, mV, cute.select(sV_layout, mode=[0, 1, 2]), tiler_pv, mma_pv, (1, 1, 1, 1),
        )
        tx_q = cute.size_in_bytes(cutlass.BFloat16, cute.select(sQ_layout, mode=[0, 1, 2]))
        tx_v = cute.size_in_bytes(cutlass.BFloat16, cute.select(sV_layout, mode=[0, 1, 2])) * self.v_gran

        @cute.struct
        class SS:
            mk: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.k_stages * 2], 8]
            mq: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]
            mv: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.v_stages * 2], 8]
            mqk: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 4], 8]
            mp: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.p_stages * 2], 8]
            mpv: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]
            mres: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]
            ta: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 1], 16]
            sDoRescale: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, self.p_stages * 2], 16]
            sAlpha: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, self.p_stages * 8], 16]
            sInv: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 8], 16]
            sLse: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 8], 16]
            sS: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 64 * 10], 16]
            sK: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sK_layout)], 1024]
            sQ: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sQ_layout)], 1024]
            sV: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sV_layout)], 1024]
            sP: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sP_layout)], 1024]

        self.ss = SS
        grid_z = 1 if self.variant in (0, 4) else nc
        self.kernel(
            mK_tma, mQ_tma, mV_tma, mGate, mOut, mLse, mP0, mL0, mTable, mUsedK, mUsedQ,
            tma_K, tma_Q, tma_V, mma_qk, mma_qk32, mma_pv, mma_pv_o,
            sK_layout, sK32_layout, sQ_layout, sV_layout, sP_layout,
            tx_k, tx_q, tx_v, B, nc, splits, fold_k0, capacity,
        ).launch(grid=(self.kv_heads, B, grid_z), block=(224, 1, 1), smem=SS.size_in_bytes(), stream=stream)

    @cute.kernel
    def kernel(
        self, mK, mQ, mV, mGate, mOut, mLse, mP0, mL0, mTable, mUsedK, mUsedQ,
        tma_K, tma_Q, tma_V, mma_qk, mma_qk32, mma_pv, mma_pv_o,
        sK_layout, sK32_layout, sQ_layout, sV_layout, sP_layout,
        tx_k: cutlass.Constexpr[int], tx_q: cutlass.Constexpr[int], tx_v: cutlass.Constexpr[int],
        B: cutlass.Int32, nc: cutlass.Int32, splits: cutlass.Int32,
        fold_k0: cutlass.Int32, capacity: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        kh, b, c = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.ss)
        sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
        sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
        sV = storage.sV.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
        sP = storage.sP.get_tensor(sP_layout.outer, swizzle=sP_layout.inner)
        sS = storage.sS.get_tensor(cute.make_layout((64, 10), stride=(10, 1)))
        sAlpha = storage.sAlpha.get_tensor(cute.make_layout((self.p_stages, 8), stride=(8, 1)))
        sDoRescale = storage.sDoRescale.get_tensor(cute.make_layout((self.p_stages, 2), stride=(2, 1)))
        sInv = storage.sInv.get_tensor(cute.make_layout(8))
        sLse = storage.sLse.get_tensor(cute.make_layout(8))

        nk = mUsedK[b] if cutlass.const_expr(self.has_uk) else capacity
        if cutlass.const_expr(self.has_uq):
            if mUsedQ[b] <= cutlass.Int32(0):
                nk = cutlass.Int32(0)

        cv = cute.make_layout((1, 1, 1, 1))
        t1 = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        tw5 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 32)
        tw64 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 64)
        twg0 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
        pk = pipeline.PipelineTmaUmma.create(
            num_stages=self.k_stages, producer_group=t1, consumer_group=t1,
            tx_count=tx_k, barrier_storage=storage.mk.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
        )
        pq = pipeline.PipelineTmaUmma.create(
            num_stages=1, producer_group=t1, consumer_group=t1,
            tx_count=tx_q, barrier_storage=storage.mq.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
        )
        pv = pipeline.PipelineTmaUmma.create(
            num_stages=self.v_stages, producer_group=t1, consumer_group=t1,
            tx_count=tx_v, barrier_storage=storage.mv.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
        )
        pqk = pipeline.PipelineUmmaAsync.create(
            num_stages=2, producer_group=t1, consumer_group=twg0,
            barrier_storage=storage.mqk.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
        )
        pp = pipeline.PipelineAsync.create(
            num_stages=self.p_stages, producer_group=tw64, consumer_group=tw5,
            barrier_storage=storage.mp.data_ptr(), defer_sync=True,
        )
        ppv = pipeline.PipelineUmmaAsync.create(
            num_stages=1, producer_group=t1, consumer_group=twg0,
            barrier_storage=storage.mpv.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
        )
        pres = pipeline.PipelineAsync.create(
            num_stages=1, producer_group=twg0, consumer_group=tw5,
            barrier_storage=storage.mres.data_ptr(), defer_sync=True,
        )
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        thr_qk = mma_qk.get_slice(0)
        thr_pv = mma_pv.get_slice(0)
        tm = utils.TmemAllocator(storage.ta.data_ptr(), barrier_for_retrieve=pipeline.NamedBarrier(1, 160))
        tm.allocate(self.tmem_cols)
        if warp_idx < 4 or warp_idx == 5:
            tm.wait_for_alloc()
        tmem_ptr = tm.retrieve_ptr(cutlass.Float32)
        tStS_l = thr_qk.make_fragment_C(thr_qk.partition_shape_C((64, 8))).layout
        tOtO_l = thr_pv.make_fragment_C(thr_pv.partition_shape_C((128, 8))).layout
        tSrK = thr_qk.make_fragment_A(sK)
        tSrQ = thr_qk.make_fragment_B(sQ)[None, None, None, 0]
        tOrV = thr_pv.make_fragment_A(sV)
        tOrP = thr_pv.make_fragment_B(sP)

        if cutlass.const_expr(self.variant == 0):
            sp_start, sp_end, sp_step = cutlass.Int32(0), cutlass.Int32(1), cutlass.Int32(1)
        elif cutlass.const_expr(self.variant == 4):
            sp_start, sp_end, sp_step = cutlass.Int32(0), splits, cutlass.Int32(1)
        elif cutlass.const_expr(self.fold_prefix):
            n_rem = nc - cutlass.Int32(1)
            chunk = (splits - fold_k0 + n_rem - cutlass.Int32(1)) // n_rem
            c_start = fold_k0 + (c - cutlass.Int32(1)) * chunk
            c_end = splits if (c_start + chunk) >= splits else (c_start + chunk)
            sp_start = cutlass.Int32(0) if c == cutlass.Int32(0) else c_start
            sp_end = fold_k0 if c == cutlass.Int32(0) else c_end
            sp_step = cutlass.Int32(1)
        else:
            sp_start, sp_end, sp_step = c, splits, nc
        cp_kw = dict(cache_policy=cutlass.Int64(_EVICT_FIRST)) if self.evict_kv else {}
        num_grp: cutlass.Constexpr[int] = self._o_md_count // self.v_gran
        region_sz = cutlass.Int32(self.region_size)

        if warp_idx == 4:
            if cutlass.const_expr(self.maxreg_w45 > 0):
                cute.arch.setmaxregister_decrease(self.maxreg_w45)
            gQ = cute.local_tile(mQ[None, None, kh, b], (8, self.head_dim), (None, 0))
            tQsQ, tQgQ = cpasync.tma_partition(
                tma_Q, 0, cute.make_layout(1),
                cute.group_modes(sQ, 0, 3), cute.group_modes(thr_qk.partition_B(gQ), 0, 3),
            )
            sqp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            skp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.k_stages)
            pq.producer_acquire(sqp)
            cute.copy(
                tma_Q, tQgQ[None, 0], tQsQ[None, 0],
                tma_bar_ptr=pq.producer_get_barrier(sqp), cache_policy=cutlass.Int64(_EVICT_LAST),
            )
            if cutlass.const_expr(self.qk_pair_mode):
                thr_qk32 = mma_qk32.get_slice(0)
                gK = cute.local_tile(mK[None, None, kh, None], (32, self.head_dim, 1), (None, 0, None))
                sKc0_0 = cute.make_tensor(cute.recast_ptr(storage.sK.data_ptr(), sK32_layout.inner, dtype=cutlass.BFloat16), sK32_layout.outer)
                sKc1_0 = cute.make_tensor(cute.recast_ptr(storage.sK.data_ptr() + 16384, sK32_layout.inner, dtype=cutlass.BFloat16), sK32_layout.outer)
                tKs0_0, tKg = cpasync.tma_partition(tma_K, 0, cute.make_layout(1), cute.group_modes(sKc0_0, 0, 3), cute.group_modes(thr_qk32.partition_B(gK), 0, 3))
                tKs1_0, _ = cpasync.tma_partition(tma_K, 0, cute.make_layout(1), cute.group_modes(sKc1_0, 0, 3), cute.group_modes(thr_qk32.partition_B(gK), 0, 3))
                if cutlass.const_expr(self.k_stages == 2):
                    sKc0_1 = cute.make_tensor(cute.recast_ptr(storage.sK.data_ptr() + 32768, sK32_layout.inner, dtype=cutlass.BFloat16), sK32_layout.outer)
                    sKc1_1 = cute.make_tensor(cute.recast_ptr(storage.sK.data_ptr() + 49152, sK32_layout.inner, dtype=cutlass.BFloat16), sK32_layout.outer)
                    tKs0_1, _ = cpasync.tma_partition(tma_K, 0, cute.make_layout(1), cute.group_modes(sKc0_1, 0, 3), cute.group_modes(thr_qk32.partition_B(gK), 0, 3))
                    tKs1_1, _ = cpasync.tma_partition(tma_K, 0, cute.make_layout(1), cute.group_modes(sKc1_1, 0, 3), cute.group_modes(thr_qk32.partition_B(gK), 0, 3))
                for sp in cutlass.range(sp_start, sp_end, sp_step, unroll=1):
                    begin = sp * region_sz
                    if begin < nk:
                        end = nk if nk < begin + region_sz else begin + region_sz
                        first_pair = begin >> cutlass.Int32(6)
                        last_tile = (end - cutlass.Int32(1)) >> cutlass.Int32(5)
                        start_pair = last_tile >> cutlass.Int32(1)
                        n_pairs = start_pair - first_pair + cutlass.Int32(1)
                        has_hi_first = (last_tile & cutlass.Int32(1)) == cutlass.Int32(1)
                        for p_rev in cutlass.range(0, n_pairs, unroll=1):
                            pair = start_pair - p_rev
                            p_lo = mTable[b, pair * 2]
                            p_hi = mTable[b, pair * 2 + 1] if (p_rev > cutlass.Int32(0) or has_hi_first) else p_lo
                            pk.producer_acquire(skp)
                            bk = pk.producer_get_barrier(skp)
                            if cutlass.const_expr(self.k_stages == 2):
                                if skp.index == 0:
                                    cute.copy(tma_K, tKg[None, 0, 0, p_lo], tKs0_0[None, 0], tma_bar_ptr=bk, **cp_kw)
                                    cute.copy(tma_K, tKg[None, 0, 0, p_hi], tKs1_0[None, 0], tma_bar_ptr=bk, **cp_kw)
                                else:
                                    cute.copy(tma_K, tKg[None, 0, 0, p_lo], tKs0_1[None, 0], tma_bar_ptr=bk, **cp_kw)
                                    cute.copy(tma_K, tKg[None, 0, 0, p_hi], tKs1_1[None, 0], tma_bar_ptr=bk, **cp_kw)
                            else:
                                cute.copy(tma_K, tKg[None, 0, 0, p_lo], tKs0_0[None, 0], tma_bar_ptr=bk, **cp_kw)
                                cute.copy(tma_K, tKg[None, 0, 0, p_hi], tKs1_0[None, 0], tma_bar_ptr=bk, **cp_kw)
                            skp.advance()
            else:
                gK = cute.local_tile(mK[None, None, kh, None], (64, self.head_dim, 1), (None, 0, None))
                tKs, tKg = cpasync.tma_partition(
                    tma_K, 0, cute.make_layout(1),
                    cute.group_modes(sK, 0, 3), cute.group_modes(thr_qk.partition_A(gK), 0, 3),
                )
                for sp in cutlass.range(sp_start, sp_end, sp_step, unroll=1):
                    begin = sp * region_sz
                    if begin < nk:
                        end = nk if nk < begin + region_sz else begin + region_sz
                        first_tile = begin >> cutlass.Int32(6)
                        last_tile = (end - cutlass.Int32(1)) >> cutlass.Int32(6)
                        n_tiles = last_tile - first_tile + cutlass.Int32(1)
                        for t_rev in cutlass.range(0, n_tiles, unroll=1):
                            tile = last_tile - t_rev
                            if cutlass.const_expr(self.page_size == 64):
                                p_id, t_sub = mTable[b, tile], 0
                            else:
                                p_id, t_sub = mTable[b, tile >> cutlass.Int32(1)], tile & cutlass.Int32(1)
                            pk.producer_acquire(skp)
                            bk = pk.producer_get_barrier(skp)
                            cute.copy(tma_K, tKg[None, 0, t_sub, p_id], tKs[None, skp.index], tma_bar_ptr=bk, **cp_kw)
                            skp.advance()

        elif warp_idx == 6:
            if cutlass.const_expr(self.maxreg_w45 > 0):
                cute.arch.setmaxregister_decrease(self.maxreg_w45)
            svp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.v_stages)
            tile_shift = cutlass.Int32(5 if self.qk_pair_mode else 6)
            if cutlass.const_expr(self.qk_pair_mode):
                gV = cute.local_tile(mV[None, None, kh, None], (128, 32, 1), (None, 0, None))
            else:
                gV = cute.local_tile(mV[None, None, kh, None], (128, 64, 1), (None, None, None))
            tVs, tVg = cpasync.tma_partition(
                tma_V, 0, cute.make_layout(1),
                cute.group_modes(sV, 0, 3), cute.group_modes(thr_pv.partition_A(gV), 0, 3),
            )
            for sp in cutlass.range(sp_start, sp_end, sp_step, unroll=1):
                begin = sp * region_sz
                if begin < nk:
                    end = nk if nk < begin + region_sz else begin + region_sz
                    first_tile = begin >> tile_shift
                    last_tile = (end - cutlass.Int32(1)) >> tile_shift
                    n_tiles = last_tile - first_tile + cutlass.Int32(1)
                    for t_rev in cutlass.range(0, n_tiles, unroll=1):
                        tile = last_tile - t_rev
                        if cutlass.const_expr(self.qk_pair_mode or self.page_size == 64):
                            p_id, t_sub = mTable[b, tile], 0
                        else:
                            p_id, t_sub = mTable[b, tile >> cutlass.Int32(1)], tile & cutlass.Int32(1)
                        for g in cutlass.range_constexpr(num_grp):
                            pv.producer_acquire(svp)
                            bv = pv.producer_get_barrier(svp)
                            base_s = svp.index * self.v_gran
                            for sub in cutlass.range_constexpr(self.v_gran):
                                if cutlass.const_expr(self.qk_pair_mode):
                                    cute.copy(tma_V, tVg[None, 0, g * self.v_gran + sub, p_id], tVs[None, base_s + sub], tma_bar_ptr=bv, **cp_kw)
                                else:
                                    cute.copy(tma_V, tVg[None, 0, g * self.v_gran + sub, t_sub, p_id], tVs[None, base_s + sub], tma_bar_ptr=bv, **cp_kw)
                            svp.advance()

        elif warp_idx == 5:
            if cutlass.const_expr(self.maxreg_w45 > 0):
                cute.arch.setmaxregister_decrease(self.maxreg_w45)
            sqc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            skc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.k_stages)
            svc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.v_stages)
            sqkp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
            spc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.p_stages)
            spvp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            sresc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            tStS_0 = cute.make_tensor(tmem_ptr, tStS_l)
            tStS_1 = cute.make_tensor(tmem_ptr + 8, tStS_l)
            pq.consumer_wait(sqc)
            for sp in cutlass.range(sp_start, sp_end, sp_step, unroll=1):
                begin = sp * region_sz
                if begin < nk:
                    end = nk if nk < begin + region_sz else begin + region_sz
                    if cutlass.const_expr(self.qk_pair_mode):
                        first_pair = begin >> cutlass.Int32(6)
                        last_tile = (end - cutlass.Int32(1)) >> cutlass.Int32(5)
                        start_pair = last_tile >> cutlass.Int32(1)
                        n_pairs = start_pair - first_pair + cutlass.Int32(1)
                        has_hi_first = (last_tile & cutlass.Int32(1)) == cutlass.Int32(1)
                        skc, sqkp = self._qk_mma_step(mma_qk, tStS_0, tStS_1, tSrK, tSrQ, pk, skc, pqk, sqkp)
                        if has_hi_first:
                            svc, spc, spvp, sresc = self._pv_step(True, mma_pv, tmem_ptr, tOtO_l, tOrV, tOrP, sDoRescale, pv, svc, pp, spc, ppv, spvp, pres, sresc)
                        if cutlass.Int32(1) < n_pairs:
                            skc, sqkp = self._qk_mma_step(mma_qk, tStS_0, tStS_1, tSrK, tSrQ, pk, skc, pqk, sqkp)
                        svc, spc, spvp, sresc = self._pv_step(False if has_hi_first else True, mma_pv, tmem_ptr, tOtO_l, tOrV, tOrP, sDoRescale, pv, svc, pp, spc, ppv, spvp, pres, sresc)
                        for p_rev in cutlass.range(1, n_pairs, unroll=1):
                            svc, spc, spvp, sresc = self._pv_step(False, mma_pv, tmem_ptr, tOtO_l, tOrV, tOrP, sDoRescale, pv, svc, pp, spc, ppv, spvp, pres, sresc)
                            if p_rev + 1 < n_pairs:
                                skc, sqkp = self._qk_mma_step(mma_qk, tStS_0, tStS_1, tSrK, tSrQ, pk, skc, pqk, sqkp)
                            svc, spc, spvp, sresc = self._pv_step(False, mma_pv, tmem_ptr, tOtO_l, tOrV, tOrP, sDoRescale, pv, svc, pp, spc, ppv, spvp, pres, sresc)
                    else:
                        first_tile = begin >> cutlass.Int32(6)
                        last_tile = (end - cutlass.Int32(1)) >> cutlass.Int32(6)
                        n_tiles = last_tile - first_tile + cutlass.Int32(1)
                        skc, sqkp = self._qk_mma_step(mma_qk, tStS_0, tStS_1, tSrK, tSrQ, pk, skc, pqk, sqkp)
                        if cutlass.Int32(1) < n_tiles:
                            skc, sqkp = self._qk_mma_step(mma_qk, tStS_0, tStS_1, tSrK, tSrQ, pk, skc, pqk, sqkp)
                        svc, spc, spvp, sresc = self._pv_step(True, mma_pv, tmem_ptr, tOtO_l, tOrV, tOrP, sDoRescale, pv, svc, pp, spc, ppv, spvp, pres, sresc)
                        for t_rev in cutlass.range(1, n_tiles, unroll=1):
                            if t_rev + 1 < n_tiles:
                                skc, sqkp = self._qk_mma_step(mma_qk, tStS_0, tStS_1, tSrK, tSrQ, pk, skc, pqk, sqkp)
                            svc, spc, spvp, sresc = self._pv_step(False, mma_pv, tmem_ptr, tOtO_l, tOrV, tOrP, sDoRescale, pv, svc, pp, spc, ppv, spvp, pres, sresc)
                    ppv.producer_acquire(spvp)
                    ppv.producer_commit(spvp)
                    spvp.advance()

        elif warp_idx < 4:
            if cutlass.const_expr(self.maxreg_wg0 > 0):
                cute.arch.setmaxregister_increase(self.maxreg_wg0)
            wg0_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=128)
            sqkc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
            spp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.p_stages)
            spvc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            sresp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            tS_sub_0 = cute.make_tensor(tmem_ptr, tStS_l)[(None, None), 0, 0]
            tS_sub_1 = cute.make_tensor(tmem_ptr + 8, tStS_l)[(None, None), 0, 0]
            ld_atom_s = cute.make_copy_atom(tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(1)), cutlass.Float32)
            thr_ld_0 = tcgen05.make_tmem_copy(ld_atom_s, tS_sub_0).get_slice(tidx)
            thr_ld_1 = tcgen05.make_tmem_copy(ld_atom_s, tS_sub_1).get_slice(tidx)
            tScS_r = thr_ld_0.partition_D(thr_qk.partition_C(cute.make_identity_tensor((64, 8)))[(None, None), 0, 0])
            rS = cute.make_rmem_tensor(tScS_r.shape, cutlass.Float32)
            thr_pv_o = mma_pv_o.get_slice(0)
            tO_layout = thr_pv_o.make_fragment_C(thr_pv_o.partition_shape_C((128, self.o_cols))).layout
            tO_all = cute.make_tensor(tmem_ptr + 16, tO_layout)[(None, None), 0, 0]
            ld_atom_o = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(self.o_cols)), cutlass.Float32)
            st_atom_o = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(self.o_cols)), cutlass.Float32)
            thr_ld_o = tcgen05.make_tmem_copy(ld_atom_o, tO_all).get_slice(tidx)
            thr_st_o = tcgen05.make_tmem_copy(st_atom_o, tO_all).get_slice(tidx)
            rO = cute.make_rmem_tensor(
                thr_ld_o.partition_D(thr_pv_o.partition_C(cute.make_identity_tensor((128, self.o_cols)))[(None, None), 0, 0]).shape,
                cutlass.Float32,
            )
            tOgO_s = thr_ld_o.partition_S(tO_all)
            tOdO_d = thr_st_o.partition_D(tO_all)
            rState = cute.make_rmem_tensor((2,), cutlass.Float32)
            rAcc = cute.make_rmem_tensor((self.o_cols,), cutlass.Float32)
            rAccMax = cute.make_rmem_tensor((8,), cutlass.Float32)
            rAccDen = cute.make_rmem_tensor((8,), cutlass.Float32)
            if cutlass.const_expr(self.variant == 4 or self.fold_prefix):
                if cutlass.const_expr(self.variant == 4) or c == cutlass.Int32(0):
                    for h in cutlass.range_constexpr(self.qheads_per_kvhead):
                        rAccMax[h] = cutlass.Float32(-float("inf"))
                        rAccDen[h] = cutlass.Float32(0.0)
                    for i in cutlass.range_constexpr(self.o_cols):
                        rAcc[i] = cutlass.Float32(0.0)
            scale_qk = cutlass.Float32(self.scale_qk_log2)
            log2_e = cutlass.Float32(_LOG2_E)
            ln2 = cutlass.Float32(_LN2)
            sm_h = tidx >> 3
            sm_c = tidx & 7
            row_base = (cutlass.Int64(b) * cutlass.Int64(self.kv_heads) + cutlass.Int64(kh)) * cutlass.Int64(self.qheads_per_kvhead)

            for sp in cutlass.range(sp_start, sp_end, sp_step, unroll=1):
                begin = sp * region_sz
                if begin < nk:
                    end = nk if nk < begin + region_sz else begin + region_sz
                    rState[0] = cutlass.Float32(-float("inf"))
                    rState[1] = cutlass.Float32(0.0)
                    if cutlass.const_expr(self.qk_pair_mode):
                        first_pair = begin >> cutlass.Int32(6)
                        last_tile = (end - cutlass.Int32(1)) >> cutlass.Int32(5)
                        start_pair = last_tile >> cutlass.Int32(1)
                        n_pairs = start_pair - first_pair + cutlass.Int32(1)
                        has_hi_first = (last_tile & cutlass.Int32(1)) == cutlass.Int32(1)
                        kv_base = start_pair * cutlass.Int32(64)
                    else:
                        first_tile = begin >> cutlass.Int32(6)
                        last_tile = (end - cutlass.Int32(1)) >> cutlass.Int32(6)
                        n_pairs = last_tile - first_tile + cutlass.Int32(1)
                        has_hi_first = False
                        kv_base = last_tile * cutlass.Int32(64)

                    pqk.consumer_wait(sqkc)
                    cute.arch.fence_view_async_tmem_load()
                    if sqkc.index == 0:
                        cute.copy(thr_ld_0, thr_ld_0.partition_S(tS_sub_0), rS)
                    else:
                        cute.copy(thr_ld_1, thr_ld_1.partition_S(tS_sub_1), rS)
                    pqk.consumer_release(sqkc)
                    sqkc.advance()
                    for i in cutlass.range_constexpr(cute.size(rS)):
                        coord = tScS_r[i]
                        k_global = kv_base + coord[0]
                        sS[coord[0], coord[1]] = rS[i] if k_global < end else cutlass.Float32(-float("inf"))
                    wg0_bar.arrive_and_wait()
                    if cutlass.const_expr(self.qk_pair_mode):
                        if has_hi_first:
                            spp, spvc, sresp = self._softmax_step(True, 32, tidx, warp_idx, sm_h, sm_c, scale_qk, rState, sS, sP, sAlpha, sDoRescale, rO, tOgO_s, tOdO_d, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp)
                            spp, spvc, sresp = self._softmax_step(False, 0, tidx, warp_idx, sm_h, sm_c, scale_qk, rState, sS, sP, sAlpha, sDoRescale, rO, tOgO_s, tOdO_d, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp)
                        else:
                            spp, spvc, sresp = self._softmax_step(True, 0, tidx, warp_idx, sm_h, sm_c, scale_qk, rState, sS, sP, sAlpha, sDoRescale, rO, tOgO_s, tOdO_d, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp)
                    else:
                        spp, spvc, sresp = self._softmax_step(True, 0, tidx, warp_idx, sm_h, sm_c, scale_qk, rState, sS, sP, sAlpha, sDoRescale, rO, tOgO_s, tOdO_d, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp)
                    for _rev in cutlass.range(1, n_pairs, unroll=1):
                        pqk.consumer_wait(sqkc)
                        cute.arch.fence_view_async_tmem_load()
                        if sqkc.index == 0:
                            cute.copy(thr_ld_0, thr_ld_0.partition_S(tS_sub_0), rS)
                        else:
                            cute.copy(thr_ld_1, thr_ld_1.partition_S(tS_sub_1), rS)
                        pqk.consumer_release(sqkc)
                        sqkc.advance()
                        for i in cutlass.range_constexpr(cute.size(rS)):
                            coord = tScS_r[i]
                            sS[coord[0], coord[1]] = rS[i]
                        wg0_bar.arrive_and_wait()
                        if cutlass.const_expr(self.qk_pair_mode):
                            spp, spvc, sresp = self._softmax_step(False, 32, tidx, warp_idx, sm_h, sm_c, scale_qk, rState, sS, sP, sAlpha, sDoRescale, rO, tOgO_s, tOdO_d, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp)
                        spp, spvc, sresp = self._softmax_step(False, 0, tidx, warp_idx, sm_h, sm_c, scale_qk, rState, sS, sP, sAlpha, sDoRescale, rO, tOgO_s, tOdO_d, thr_ld_o, thr_st_o, wg0_bar, pp, spp, ppv, spvc, pres, sresp)

                    if cutlass.const_expr(self.variant == 0):
                        if tidx < 64 and sm_c == 0 and sm_h < self.qheads_per_kvhead:
                            sInv[sm_h] = cute.arch.rcp_approx(rState[1])
                            mLse[b, kh * self.qheads_per_kvhead + sm_h] = _mul_rn(_fma_rn(rState[0], scale_qk, _lg2_ftz(rState[1])), ln2)
                        if cutlass.const_expr(self.wg0_pre):
                            wg0_bar.arrive_and_wait()
                        ppv.consumer_wait(spvc)
                        cute.arch.fence_view_async_tmem_load()
                        cute.copy(thr_ld_o, tOgO_s, rO)
                        ppv.consumer_release(spvc)
                        spvc.advance()
                        if cutlass.const_expr(not self.wg0_pre):
                            wg0_bar.arrive_and_wait()
                        for md in cutlass.range_constexpr(self._o_md_count):
                            d_coord = md * 128 + tidx
                            for h in cutlass.range_constexpr(self.qheads_per_kvhead):
                                x_bf = _cvt_bf16_rn(_mul_rn(rO[md * 8 + h], sInv[h]))
                                self._emit_out(b, kh, h, d_coord, x_bf, mGate, mOut)
                    elif cutlass.const_expr(self.variant == 4):
                        spvc = self._fold_split_step(tidx, sm_h, sm_c, scale_qk, log2_e, ln2, rState, sInv, sLse, rO, tOgO_s, thr_ld_o, wg0_bar, ppv, spvc, rAcc, rAccMax, rAccDen)
                    elif cutlass.const_expr(self.fold_prefix):
                        if c == cutlass.Int32(0):
                            spvc = self._fold_split_step(tidx, sm_h, sm_c, scale_qk, log2_e, ln2, rState, sInv, sLse, rO, tOgO_s, thr_ld_o, wg0_bar, ppv, spvc, rAcc, rAccMax, rAccDen)
                        else:
                            spvc = self._store_partial_step(tidx, sm_h, sm_c, row_base, sp, scale_qk, ln2, rState, sInv, mL0, mP0, rO, tOgO_s, thr_ld_o, wg0_bar, ppv, spvc)
                    else:
                        spvc = self._store_partial_step(tidx, sm_h, sm_c, row_base, sp, scale_qk, ln2, rState, sInv, mL0, mP0, rO, tOgO_s, thr_ld_o, wg0_bar, ppv, spvc)
                elif cutlass.const_expr(self.variant == 0):
                    for md in cutlass.range_constexpr(self._o_md_count):
                        d_coord = md * 128 + tidx
                        for h in cutlass.range_constexpr(self.qheads_per_kvhead):
                            self._emit_out(b, kh, h, d_coord, cutlass.BFloat16(0.0), mGate, mOut)
                    if tidx < self.qheads_per_kvhead:
                        mLse[b, kh * self.qheads_per_kvhead + tidx] = cutlass.Float32(-float("inf"))
                elif cutlass.const_expr(self.variant == 3):
                    if cutlass.const_expr(not self.fold_prefix) or c != cutlass.Int32(0):
                        if tidx < self.qheads_per_kvhead:
                            mL0[row_base + cutlass.Int64(tidx), cutlass.Int64(sp)] = cutlass.Float32(-float("inf"))

            if cutlass.const_expr(self.variant == 4):
                for h in cutlass.range_constexpr(self.qheads_per_kvhead):
                    den = rAccDen[h]
                    inv_f = _rcp_rn(den) if den > cutlass.Float32(0.0) else cutlass.Float32(0.0)
                    for md in cutlass.range_constexpr(self._o_md_count):
                        d_coord = md * 128 + tidx
                        x_bf = _cvt_bf16_rn(_mul_rn(rAcc[md * 8 + h], inv_f))
                        self._emit_out(b, kh, h, d_coord, x_bf, mGate, mOut)
                if tidx < self.qheads_per_kvhead:
                    den = rAccDen[tidx]
                    mLse[b, kh * self.qheads_per_kvhead + tidx] = (
                        _add_rn(rAccMax[tidx], _mul_rn(_nv_log2f(den), ln2))
                        if den > cutlass.Float32(0.0)
                        else cutlass.Float32(-float("inf"))
                    )
            elif cutlass.const_expr(self.fold_prefix):
                if c == cutlass.Int32(0):
                    for md in cutlass.range_constexpr(self._o_md_count):
                        d_coord = cutlass.Int64(md * 128 + tidx)
                        for h in cutlass.range_constexpr(self.qheads_per_kvhead):
                            mP0[row_base + cutlass.Int64(h), cutlass.Int64(0), d_coord] = rAcc[md * 8 + h]
                    if tidx < self.qheads_per_kvhead:
                        mL0[row_base + cutlass.Int64(tidx), cutlass.Int64(0)] = rAccMax[tidx]
                        mL0[row_base + cutlass.Int64(tidx), cutlass.Int64(1)] = rAccDen[tidx]

        cute.arch.barrier()
        if cutlass.const_expr(self.pdl_signal):
            cute.arch.griddepcontrol_launch_dependents()
        tm.relinquish_alloc_permit()
        tm.free(tmem_ptr)


def compile_sm100_decode_kernel(
    *, mod: Any, head_dim: int, page_size: int, with_gate: bool, capacity_sample: int,
    key_parts: tuple[Any, ...], source_files: Sequence[Path], device_index: int,
):
    """Compile or load AOT-cached SM100 decode CuTe kernel with dynamic K/V page strides."""
    torch.cuda.set_device(device_index)

    def _build():
        device = torch.device("cuda", device_index)
        cu_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        kv_heads, query_heads = mod.kv_heads, mod.kv_heads * mod.qheads_per_kvhead
        cq = torch.empty((2, kv_heads, mod.qheads_per_kvhead, head_dim), dtype=torch.bfloat16, device=device).permute(2, 3, 1, 0)
        # Construct non-unit-page-stride views matching both contiguous and interleaved K+V caches.
        kv_buf = torch.empty((2, kv_heads, page_size, head_dim * 2), dtype=torch.bfloat16, device=device)
        ck_raw, cv_raw = kv_buf.transpose(1, 2).split(head_dim, dim=-1)
        ck, cv = ck_raw.permute(1, 3, 2, 0), cv_raw.permute(3, 1, 2, 0)
        cout = torch.empty((2, query_heads, head_dim), dtype=torch.bfloat16, device=device)
        clse = torch.empty((2, query_heads), dtype=torch.float32, device=device)
        cp0 = torch.empty((32, 4, head_dim), dtype=torch.float32, device=device)
        cl0 = torch.empty((32, 4), dtype=torch.float32, device=device)
        ctab = torch.empty((2, 4), dtype=torch.int32, device=device)
        cuk = torch.empty((2,), dtype=torch.int32, device=device)
        cuq = torch.empty((2,), dtype=torch.int32, device=device)
        args = [
            to_cute_tensor(cq, assumed_align=16, leading_dim=1),
            to_cute_tensor(ck, assumed_align=16, leading_dim=1),
            to_cute_tensor(cv, assumed_align=16, leading_dim=0),
        ]
        if with_gate:
            cgate = torch.empty((2, query_heads, head_dim), dtype=torch.bfloat16, device=device)
            args.append(to_cute_tensor(cgate, assumed_align=16))
        args.extend([
            to_cute_tensor(cout, assumed_align=16), to_cute_tensor(clse, assumed_align=4),
            to_cute_tensor(cp0, assumed_align=16), to_cute_tensor(cl0, assumed_align=4),
            to_cute_tensor(ctab, assumed_align=4), to_cute_tensor(cuk, assumed_align=4),
            to_cute_tensor(cuq, assumed_align=4), 2, 1, 1, 0, capacity_sample, cu_stream,
        ])
        return cute.compile(mod, *args, options="--enable-tvm-ffi")

    return load_or_compile_cute_aot(
        key_parts=key_parts,
        source_files=(*source_files, Path(__file__), Path(_cute_ptx_math.__file__), Path(__file__).with_name("fa4-helper-sha256.json")),
        compile_options="--enable-tvm-ffi", cuda_arch="sm_100a", enable_tvm_ffi=True, build_fn=_build,
    )


__all__ = [
    "DecodeSm100Base",
    "DecodeSm100WarpBase",
    "_EVICT_FIRST",
    "_EVICT_LAST",
    "_LN2",
    "_LOG2_E",
    "compile_sm100_decode_kernel",
]
