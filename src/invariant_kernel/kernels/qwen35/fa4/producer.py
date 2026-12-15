# Copyright (c) 2022, the respective contributors, as shown by the flash-attention AUTHORS file
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: BSD-3-Clause
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-11-24.
#
# Original file was released under the BSD 3-Clause License, with the full
# license text available at src/invariant_kernel/kernels/qwen35/fa4/LICENSE.flash-attention.
#
# This modified file is released under the same license.

"""Qwen3.5 SM100 FA4 fixed-region virtual-split producer (D=256, KV64)."""

from typing import Literal, Optional

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass import Float32, Int32, const_expr
from flash_attn.cute.paged_kv import PagedKVManager

from ...common.fa4.producer import (
    DescaleTensors,
    FixedRegionForwardSm100Base,
)


class FixedRegionForwardSm100(FixedRegionForwardSm100Base):
    """Qwen3.5 D=256/KV64 specialization of the shared SM100 FA4 producer."""

    _ALLOW_CROSS_REGION_QK = True
    _DEFAULT_PAGED_K_SINGLE_TILE = False
    _DEFAULT_SEPARATE_KV_SMEM = False
    # 32-column LDTM.x32 single-buffered virtual fold halves TMEM load count
    # under the 184-register dual-correction budget.
    _VIRTUAL_CHUNK = 32

    def __init__(self, *args, static_page_tiles: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self._static_page_tiles = static_page_tiles

    def _validate_model_geometry(
        self,
        *,
        head_dim: int,
        head_dim_v: Optional[int],
        is_causal: bool,
        is_local: bool,
        is_split_kv: bool,
        use_2cta_instrs: bool,
        s_double_buffer: bool,
        n_block_size: int,
        qk_n_factor: int,
    ) -> None:
        assert head_dim == 256 and head_dim_v in (None, 256)
        assert is_split_kv and is_causal and not is_local
        assert qk_n_factor == 1 or (
            use_2cta_instrs and s_double_buffer and n_block_size == 64 and head_dim == 256
        )

    @cute.jit
    def _page_idx(self, mPageTable, mK, batch_idx, n_block):
        if const_expr(mPageTable is None):
            return None
        if const_expr(self._static_page_tiles == 1):
            return mPageTable[batch_idx, n_block]
        if const_expr(self._static_page_tiles == 2):
            return mPageTable[batch_idx, n_block >> Int32(1)]
        return FixedRegionForwardSm100Base._page_idx(self, mPageTable, mK, batch_idx, n_block)

    @cute.jit
    def load_KV(
        self,
        tma_atom: Optional[cute.CopyAtom],
        tXgX: Optional[cute.Tensor],
        tXsX: Optional[cute.Tensor],
        paged_kv_manager: Optional[PagedKVManager],
        sX: cute.Tensor,
        block: Int32,
        pipeline_kv: pipeline.PipelineAsync,
        producer_state: pipeline.PipelineState,
        K_or_V: Literal["K", "V"],
        page_idx: Optional[Int32] = None,
        extra_tx_count: Optional[Int32] = None,
    ):
        if const_expr(
            self.use_tma_KV
            and self.separate_kv_smem
            and not self.uneven_kv_smem
            and self.k_evict == 0
            and self.v_evict == 0
            and page_idx is not None
            and self._static_page_tiles in (1, 2)
        ):
            # Eliminate runtime integer modulo on static 1- or 2-tile KV pages.
            tx_extra = extra_tx_count if extra_tx_count is not None else 0
            pipeline_kv.producer_acquire(producer_state, extra_tx_count=tx_extra)
            tile_in_page = Int32(0) if const_expr(self._static_page_tiles == 1) else (block & Int32(1))
            cute.copy(
                tma_atom,
                tXgX[None, tile_in_page, page_idx],
                tXsX[None, producer_state.index],
                tma_bar_ptr=pipeline_kv.producer_get_barrier(producer_state),
            )
        else:
            FixedRegionForwardSm100Base.load_KV(
                self,
                tma_atom,
                tXgX,
                tXsX,
                paged_kv_manager,
                sX,
                block,
                pipeline_kv,
                producer_state,
                K_or_V,
                page_idx=page_idx,
                extra_tx_count=extra_tx_count,
            )

    @cute.jit
    def virtual_fold(
        self, fold, scale: Float32, local_lse: Float32, g_max: Float32, g_den: Float32,
        split_idx: Int32, batch_idx: Int32, head_idx: Int32, m_block: Int32, seqlen, mO,
        v_partial, v_partial_lse, v_prefix,
        corr_half: cutlass.Constexpr[int] = 0,
        pipeline_s_p_o: Optional[pipeline.PipelineAsync] = None,
        release_slot: Int32 = Int32(0),
    ):
        if const_expr(
            self.dual_correction
            and pipeline_s_p_o is not None
            and v_partial is None
            and v_partial_lse is None
            and v_prefix is None
        ):
            thr_load, _, tOtO_t2r, _, _, frg_shape, g_reg, _, _ = fold
            cts = self._VIRTUAL_CHUNK
            wg_cols = self.head_dim_v_padded // 2
            col_base = corr_half * wg_cols
            num_chunks = wg_cols // cts
            do_update = local_lse != -Float32.inf
            new_maximum = cutlass.max(g_max, local_lse)
            old_scale = cute.math.exp2((g_max - new_maximum) * Float32(1.4426950408889634))
            new_scale = cute.math.exp2((local_lse - new_maximum) * Float32(1.4426950408889634))
            p0 = cute.make_rmem_tensor(frg_shape, Float32)
            for i in cutlass.range_constexpr(num_chunks):
                cute.copy(
                    thr_load,
                    cute.make_tensor(tOtO_t2r.iterator + (col_base + i * cts), tOtO_t2r.layout),
                    p0,
                )
                if const_expr(i == num_chunks - 1):
                    cute.arch.fence_view_async_tmem_load()
                    pipeline_s_p_o.consumer_release_w_index(release_slot)
                for j in cutlass.range(0, cts, 2, unroll_full=True):
                    p0[j], p0[j + 1] = cute.arch.mul_packed_f32x2((p0[j], p0[j + 1]), (scale, scale))
                accum = g_reg[None, i]
                if do_update:
                    for j in cutlass.range(0, cts, 2, unroll_full=True):
                        scaled = cute.arch.mul_packed_f32x2((p0[j], p0[j + 1]), (new_scale, new_scale))
                        accum[j], accum[j + 1] = cute.arch.fma_packed_f32x2(
                            (accum[j], accum[j + 1]), (old_scale, old_scale), scaled
                        )
            if do_update:
                g_den = g_den * old_scale + new_scale
                g_max = new_maximum
            return g_max, g_den
        return FixedRegionForwardSm100Base.virtual_fold(
            self, fold, scale, local_lse, g_max, g_den,
            split_idx, batch_idx, head_idx, m_block, seqlen, mO,
            v_partial, v_partial_lse, v_prefix,
            corr_half=corr_half, pipeline_s_p_o=pipeline_s_p_o, release_slot=release_slot,
        )


__all__ = ["DescaleTensors", "FixedRegionForwardSm100"]
