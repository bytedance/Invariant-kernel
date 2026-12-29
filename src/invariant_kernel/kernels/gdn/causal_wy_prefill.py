# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 CuTe DSL Causal-WY (C=64) Prefill & Training Forward.

Implements the 3-stage 0-ULP Causal-WY chunked GDN forward on NVIDIA B200 (SM100):
  1. ``CausalWyStage1Sm100``: persistent 4-CTA/SM fused K-L2Norm + ``G^(KK)``
     (``tcgen05`` 64x64) + causal gate/beta/cumsum + Causal Block-16 Schur inverse
     (4x16x16 FP32 ``shuffle_sync`` + ``mma.sync.m16n8k16`` L1/L2) + ``W_c``, ``U_c``,
     plus optional direct multi-sequence compact open-tail writeback into
     :class:`CausalWyDecodeState`.
  2. ``CausalWyStage2Sm100``: zero-spill 3-WG warp-specialized ``tcgen05`` inter-chunk
     FP32 state scan (``E_{c+1} = exp(g_end) * E_c + D_tilde^T @ K_n``), supporting
     packed varlen ``cu_seqlens``, arbitrary pitched ``entry_state`` pages, per-sequence
     ``has_initial_state`` masks, and direct ``H_pool`` + ``d_buf`` open-tail writeback.
  3. ``CausalWyStage3Sm100``: persistent 3-CTA/SM fused Q-L2Norm + ``G^(QK)`` + causal
     ``M_hat`` + ``O = BF16(fma(exp(g), Q_n @ H_c^T, M_hat @ D_hat))``.

All intermediate chunk tensors (``K_n, W, U, D, g_cs``) are stored in 64-row chunk-aligned
layout ``(n_chunks * 64, ...)``, enabling 100% TMA loads/stores across Stage 1/2/3 even for
ragged varlen batches and ``+1`` non-aligned sequence lengths, while all input/output token
accesses use 64-bit (``Int64``) row offsets up to ``524K+`` tokens.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.cpasync as cpasync
import cutlass.cute.nvgpu.tcgen05 as tcgen05
import cutlass.cute.nvgpu.warp as warp
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as bh
import torch
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cute.typing import BFloat16, Float32, Int32, Int64, Uint32

from ..common import cute_ptx_math as _ptx_math_mod
from ..common import cute_ptx_mem as _ptx_mem_mod
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from ..common import arch as _arch_mod
from ..common.arch import is_sm100, sm_count
from ..common.cute_aot_cache import load_or_compile_cute_aot
from ..common.cute_ptx_math import (
    _add_rn,
    _cvt_bf16_rn,
    _fma_rn,
    _mul_rn,
    _sub_rn,
    _unpack_bf16x2,
    ldmatrix_x2_trans_sync as _ldmatrix_x2_trans,
    ldmatrix_x4_sync as _ldmatrix_x4,
    mma_m16n8k16_bf16 as _mma_m16n8k16_bf16,
    pack_bf16x2 as _pack_bf16x2,
    stmatrix_x2 as _stmatrix_x2,
    stmatrix_x4 as _stmatrix_x4,
)
from ..common.cute_ptx_mem import (
    cp_async_commit as _cp_async_commit,
    cp_async_wait_group as _cp_async_wait_group,
    ld_global_cs_v4_u32 as _ld_global_cs_v4_u32,
    ld_shared_v4_u32 as _ld_shared_v4_u32,
    st_shared_u32 as _st_shared_u32,
)
from . import causal_wy_common as _cwy_common_mod
from .causal_wy_common import (
    CAUSAL_WY_CHUNK,
    CAUSAL_WY_HEAD_DIM,
    _DESC_MN_32_SW64,
    _IDESC_KK_64x32,
    _IDESC_MN_128x32,
    _IDESC_MN_128x64,
    _INV_SQRT_128,
    _OFFS_K64,
    _OFFS_K128_32,
    _OFFS_K128_64,
    _OFFS_K128_128,
    _OFFS_MN64,
    _OFFS_MN64_SW64,
    _ld_global_cs_v2_f32,
    _make_pitched_e_fake,
    _make_sw64_2d,
    _make_sw64_3d,
    _neg_f32,
    _st_shared_v4_u32,
    _store_sH_transposed_sw128,
    _sw128_8x128,
    _tma_g2s_3d_at_row_col,
    _tma_s2g_3d_at_row_col,
    _tma_s2g_h_tile_v,
    canonicalize_f32,
    compute_gate_and_beta,
    exp_decay,
    l2norm_warp_128_4elem,
    mark_compact_1d,
    mark_compact_2d,
    mark_compact_3d,
    mark_compact_4d,
    mark_compact_5d,
)
from .cute_bwd import common as _bwd_common_mod
from .cute_bwd.common import (
    _DESC_K,
    _EVICT_FIRST,
    _gdn_compile_opts,
    _DESC_MN_64,
    _DESC_MN_128_R64,
    _IDESC_KK_64x64,
    _IDESC_KK_64x128,
    _IDESC_KMN_64x128,
    _IDESC_MN_64x64,
    _IDESC_MN_128x128,
    _make_sw128_2d,
    _make_sw128_3d,
    _mark_1d,
    _mark_2d,
    _mark_3d_flat,
    _mark_3d_tma,
    _mark_4d_h_tma,
    _store_s128_from_regs,
    _tcgen05_mma_commit_ptx,
    _tma_g2s_3d_at_row,
    _tma_g2s_h_tile,
    _tma_s2g_3d_at_row,
    _tma_s2g_h_tile,
)
from .cute_bwd import kkt_solve as _kkt_solve_mod
from .cute_bwd.kkt_solve import _sw128_addr_64


@cute.jit
def _tma_g2s_h_half(
    tma_atom,
    m_tma,
    s_tile_2d,
    row_start: Int32,
    chunk_idx: Int32,
    head_idx: Int32,
    mbar_ptr,
):
    """TMA G2S load of a (64, 128) BF16 half-tile from ``h[chunk_idx, head_idx, row_start:+64, :]``."""
    g_slice = m_tma[None, None, head_idx, chunk_idx]
    g_shifted = cute.domain_offset((row_start, Int32(0)), g_slice)
    g_tile = cute.local_tile(g_shifted, (64, 128), (0, 0))
    tQs, tQg = cpasync.tma_partition(
        tma_atom,
        0,
        cute.make_layout(1),
        cute.group_modes(s_tile_2d, 0, 2),
        cute.group_modes(g_tile, 0, 2),
    )
    cute.copy(tma_atom, tQg, tQs, tma_bar_ptr=mbar_ptr, cache_policy=Int64(_EVICT_FIRST))

_C = CAUSAL_WY_CHUNK
_D = CAUSAL_WY_HEAD_DIM
_DEFAULT_SLAB_L = 32768
_IDESC_KMN_64x64 = 0x04110490  # A=K-major (M=64), B=MN-major (N=64), BF16->FP32

_AOT_SOURCES = (
    __file__,
    _cwy_common_mod.__file__,
    _bwd_common_mod.__file__,
    _kkt_solve_mod.__file__,
    _arch_mod.__file__,
    _ptx_math_mod.__file__,
    _ptx_mem_mod.__file__,
)


# ============================================================================

@dsl_user_op
def _ld_global_nc_v2_u32(gmem_addr: Int64, *, loc=None, ip=None):
    st = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [gmem_addr.ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v2.u32 {$0,$1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), st, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), st, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_global_v2_u32(gmem_addr: Int64, v0: Uint32, v1: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [gmem_addr.ir_value(loc=loc, ip=ip), v0.ir_value(loc=loc, ip=ip), v1.ir_value(loc=loc, ip=ip)],
        "st.global.v2.u32 [$0], {$1,$2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


from .causal_wy_common import _cp_async_cg_16_pred


@dsl_user_op
def _st_shared_v2_u32(saddr: Int32, v0: Uint32, v1: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [saddr.ir_value(loc=loc, ip=ip), v0.ir_value(loc=loc, ip=ip), v1.ir_value(loc=loc, ip=ip)],
        "st.shared.v2.u32 [$0], {$1,$2};",
        "r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _sw128_64x128_addr_el4(base: Int32, row: Int32, d0: Int32) -> Int32:
    col8 = d0 >> Int32(3)
    return (
        base
        + ((col8 >> Int32(3)) << Int32(13))
        + (row << Int32(7))
        + (((col8 & Int32(7)) ^ (row & Int32(7))) << Int32(4))
        + ((d0 & Int32(4)) << Int32(1))
    )


# ============================================================================
# Stage 1: Persistent 4-CTA/SM Fused K-L2Norm + G^(KK) + Block-16 Schur + W_c, U_c
# ============================================================================
class CausalWyStage1Sm100:
    """Persistent SM100 Stage 1 with varlen cu_seqlens, split/fused QKV, and compact open-tail output."""

    def __init__(
        self,
        Hk: int,
        Hv: int,
        *,
        split_qkv: bool = False,
        save_open_tail: bool = False,
    ):
        self.Hk = int(Hk)
        self.Hv = int(Hv)
        self.rep = self.Hv // self.Hk
        self.split_qkv = bool(split_qkv)
        self.save_open_tail = bool(save_open_tail)

    @cute.jit
    def __call__(
        self,
        n_chunks: Int32,
        grid_x: Int32,
        mCuSeqlens: cute.Tensor,  # [N + 1] int32
        mChunkIdx: cute.Tensor,   # [n_chunks, 2] int32 (seq_id, local_chunk_id)
        mTailRows: cute.Tensor,   # [N] int64 (<= 0 means skip open-tail write)
        mY: cute.Tensor,          # [T, 2*Hk*128 + Hv*128] BF16 (when split_qkv=False)
        mK_in: cute.Tensor,       # [T, Hk, 128] BF16 (when split_qkv=True)
        mV_in: cute.Tensor,       # [T, Hv, 128] BF16 (when split_qkv=True)
        mA: cute.Tensor,          # [T, Hv] BF16
        mB: cute.Tensor,          # [T, Hv] BF16
        mAlog: cute.Tensor,       # [Hv] FP32 or BF16
        mDtb: cute.Tensor,        # [Hv] FP32 or BF16
        mKn_flat: cute.Tensor,    # [n_chunks * 64, Hk, 128] BF16
        mGcs: cute.Tensor,        # [n_chunks * Hv, 64] FP32 (coalesced stride-1 per chunk/head)
        mW_tma_in: cute.Tensor,   # [n_chunks * 64, 128, Hv] BF16
        mU_tma_in: cute.Tensor,   # [n_chunks * 64, 128, Hv] BF16
        # Compact open-tail decode state buffers (used only when save_open_tail=True)
        mTailK: cute.Tensor,      # [S, Hk, 64, 128] BF16
        mTailVb: cute.Tensor,     # [S, Hv, 64, 128] BF16
        mTailTdiag: cute.Tensor,  # [S, Hv, 16, 16] FP32
        mTailTtop32: cute.Tensor, # [S, Hv, 32, 32] BF16
        mTailNLbot: cute.Tensor,  # [S, Hv, 32, 32] BF16
        mTailSch16: cute.Tensor,  # [S, Hv, 3, 16, 16] BF16
        mTailG: cute.Tensor,      # [S, Hv, 64] FP32
        mTailB: cute.Tensor,      # [S, Hv, 64] FP32
        stream,
    ):
        mma_kk_64 = bh.make_trivial_tiled_mma(
            BFloat16, BFloat16, OperandMajorMode.K, OperandMajorMode.K,
            Float32, tcgen05.CtaGroup.ONE, (64, 64),
        )
        mma_kmn_128 = bh.make_trivial_tiled_mma(
            BFloat16, BFloat16, OperandMajorMode.K, OperandMajorMode.MN,
            Float32, tcgen05.CtaGroup.ONE, (64, 128),
        )
        s64x128 = _make_sw128_2d(64, 128)
        s64x64 = _make_sw128_2d(64, 64)

        tma_s2g = cpasync.CopyBulkTensorTileS2GOp()
        tma_W, mW_tma = cpasync.make_tiled_tma_atom(tma_s2g, mW_tma_in, s64x128, (64, 128))
        tma_U, mU_tma = cpasync.make_tiled_tma_atom(tma_s2g, mU_tma_in, s64x128, (64, 128))

        @cute.struct
        class SharedStorage:
            mbar_tc: cute.struct.Align[cute.struct.MemRange[Int64, 1], 8]
            tmem_addr: cute.struct.Align[cute.struct.MemRange[Int32, 1], 16]
            sZero: cute.struct.Align[cute.struct.MemRange[Int32, 1], 16]
            sGamma: cute.struct.Align[cute.struct.MemRange[Float32, self.rep * 64], 16]
            sBeta: cute.struct.Align[cute.struct.MemRange[Float32, self.rep * 64], 16]
            sK: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(s64x128)], 1024]
            sWork: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(s64x128)], 1024]
            sTbf: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(s64x64)], 1024]
            sVpart: cute.struct.Align[cute.struct.MemRange[BFloat16, 6 * 8 * 128], 128]

        assert SharedStorage.size_in_bytes() <= 58112, (
            f"Stage1 SMEM {SharedStorage.size_in_bytes()} B exceeds 58112 B (4 CTAs/SM budget)"
        )
        self.shared_storage = SharedStorage

        self.kernel(
            n_chunks, grid_x,
            mCuSeqlens, mChunkIdx, mTailRows,
            mY, mK_in, mV_in, mA, mB, mAlog, mDtb,
            mKn_flat, mGcs, mW_tma, mU_tma,
            mTailK, mTailVb, mTailTdiag, mTailTtop32, mTailNLbot, mTailSch16, mTailG, mTailB,
            tma_W, tma_U, mma_kk_64, mma_kmn_128, s64x128, s64x64,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(128, 1, 1),
            cluster=(1, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=4,
        )

    @cute.kernel
    def kernel(
        self,
        n_chunks: Int32,
        grid_x: Int32,
        mCuSeqlens: cute.Tensor,
        mChunkIdx: cute.Tensor,
        mTailRows: cute.Tensor,
        mY: cute.Tensor,
        mK_in: cute.Tensor,
        mV_in: cute.Tensor,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mAlog: cute.Tensor,
        mDtb: cute.Tensor,
        mKn_flat: cute.Tensor,
        mGcs: cute.Tensor,
        mW_tma: cute.Tensor,
        mU_tma: cute.Tensor,
        mTailK: cute.Tensor,
        mTailVb: cute.Tensor,
        mTailTdiag: cute.Tensor,
        mTailTtop32: cute.Tensor,
        mTailNLbot: cute.Tensor,
        mTailSch16: cute.Tensor,
        mTailG: cute.Tensor,
        mTailB: cute.Tensor,
        tma_W,
        tma_U,
        mma_kk_64: cute.TiledMma,
        mma_kmn_128: cute.TiledMma,
        s64x128: cute.ComposedLayout,
        s64x64: cute.ComposedLayout,
    ):
        bid, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = tidx & Int32(31)

        Hk_c: cutlass.Constexpr[int] = self.Hk
        rep_c: cutlass.Constexpr[int] = self.rep
        kd_off: cutlass.Constexpr[int] = Hk_c * 128
        vd_off: cutlass.Constexpr[int] = 2 * Hk_c * 128

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        mb_tc = storage.mbar_tc.data_ptr()
        if tidx == Int32(0):
            cute.arch.mbarrier_init(mb_tc, 1)
            storage.sZero.get_tensor(cute.make_layout((1,)))[Int32(0)] = Int32(0)

        tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=128)
        tmem = utils.TmemAllocator(
            storage.tmem_addr.data_ptr(),
            barrier_for_retrieve=tmem_bar,
            allocator_warp_id=0,
        )
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        tmem.allocate(128)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)
        tmem.relinquish_alloc_permit()

        sGammaAll = storage.sGamma.get_tensor(cute.make_layout((rep_c, 64), stride=(64, 1)))
        sBetaAll = storage.sBeta.get_tensor(cute.make_layout((rep_c, 64), stride=(64, 1)))
        sK = storage.sK.get_tensor(s64x128.outer, swizzle=s64x128.inner)
        sWork = storage.sWork.get_tensor(s64x128.outer, swizzle=s64x128.inner)
        sTbf = storage.sTbf.get_tensor(s64x64.outer, swizzle=s64x64.inner)

        f_base = cute.recast_ptr(storage.sWork.data_ptr(), dtype=Float32)
        sA16 = cute.make_tensor(f_base, cute.make_layout((4, 16, 17), stride=(272, 17, 1)))

        tmem_base = storage.tmem_addr.get_tensor(cute.make_layout((1,)))[Int32(0)]
        p_K = storage.sK.data_ptr().toint()
        p_Work = storage.sWork.data_ptr().toint()
        p_schur = p_Work + Int32(5120)
        p_Tbf = storage.sTbf.data_ptr().toint()
        p_Vpart = storage.sVpart.data_ptr().toint()
        p_tc = mb_tc.toint()
        p_z = storage.sZero.data_ptr().toint()

        # Zero sTbf ONCE before persistent loop (upper triangle stays +0.0 forever).
        for z_i in cutlass.range_constexpr(16):
            _st_shared_u32(p_Tbf + (tidx * Int32(64) + Int32(z_i * 4)), Int32(0))
        r_z8 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), BFloat16)
        r_z8.fill(BFloat16(0.0))
        r_ld8 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), BFloat16)
        row_t = tidx >> Int32(4)   # 0..7
        col8_t = tidx & Int32(15)  # 0..15
        cute.arch.barrier()

        thr_64 = mma_kk_64.get_slice(0)
        t64_lay = thr_64.make_fragment_C(thr_64.partition_shape_C((64, 64))).layout
        t64_sub = cute.make_tensor(tmem_ptr, t64_lay)[(None, None), 0, 0]
        t64_sub1 = cute.make_tensor(tmem_ptr + 64, t64_lay)[(None, None), 0, 0]
        ld64_atom = cute.make_copy_atom(tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(8)), Float32)
        tiled_ld64 = tcgen05.make_tmem_copy(ld64_atom, t64_sub)
        thr_ld64 = tiled_ld64.get_slice(tidx)
        c64_id = thr_64.partition_C(cute.make_identity_tensor((64, 64)))[(None, None), 0, 0]
        rG_kk = cute.make_rmem_tensor(thr_ld64.partition_D(c64_id).shape, Float32)
        rCol = cute.make_rmem_tensor((16,), Float32)

        # Two 64x64 half-tile TMEM loads avoid 96-reg r128+r128_bf spills at 128-reg 4-CTA/SM cap.
        r64 = cute.make_rmem_tensor(rG_kk.shape, Float32)
        r64_bf = cute.make_rmem_tensor(rG_kk.shape, BFloat16)
        t64s0 = thr_ld64.partition_S(t64_sub)
        t64s1 = thr_ld64.partition_S(t64_sub1)

        st_mat_atom = cute.make_copy_atom(warp.StMatrix8x8x16bOp(False, 4), BFloat16)
        tiled_st64 = cute.make_tiled_copy_D(st_mat_atom, tiled_ld64)
        thr_st64 = tiled_st64.get_slice(tidx)
        tDsW0 = thr_st64.partition_D(cute.local_tile(sWork, (64, 64), (0, 0)))
        tDsW1 = thr_st64.partition_D(cute.local_tile(sWork, (64, 64), (0, 1)))
        r64_bf_view = thr_st64.retile(r64_bf)

        gid = lane_idx >> Int32(2)
        c_base = (lane_idx & Int32(3)) * Int32(2)
        row0 = warp_idx * Int32(16) + gid
        row1 = row0 + Int32(8)
        row0_loc = gid
        row1_loc = gid + Int32(8)
        j16 = lane_idx & Int32(15)
        w16 = warp_idx * Int32(16)

        wr = warp_idx >> Int32(1)
        wc = warp_idx & Int32(1)
        nh = wc * Int32(8)
        r0_4 = wr * Int32(16)
        c0_4 = wc * Int32(16)
        c1_4 = c0_4 + Int32(8)
        q_off = wr * Int32(32)

        sub4 = lane_idx >> Int32(3)
        ld4_dr = (lane_idx & Int32(7)) + ((sub4 & Int32(1)) << Int32(3))
        ld4_dc = (sub4 >> Int32(1)) << Int32(3)
        ld2_dr = lane_idx & Int32(15)

        # Recompute Schur smem addresses inline to save ~20 live regs.

        d0 = lane_idx * Int32(4)
        total_jobs = n_chunks * Int32(Hk_c)
        ph_tc = Int32(0)
        tma_pending = Int32(0)

        job = bid
        while job < total_jobs:
            i_hk = job % Int32(Hk_c)
            ch_global = job // Int32(Hk_c)
            i_seq = Int32(mChunkIdx[ch_global, Int32(0)])
            i_c = Int32(mChunkIdx[ch_global, Int32(1)])

            bos = Int64(mCuSeqlens[i_seq])
            eos = Int64(mCuSeqlens[i_seq + Int32(1)])
            tok_base = bos + Int64(i_c) * Int64(64)
            rem = eos - tok_base
            c_len = Int32(64) if rem >= Int64(64) else Int32(rem)
            ch_row = Int64(ch_global) * Int64(64)
            tma_row = ch_global * Int32(64)

            tail_row = Int64(mTailRows[i_seq]) if cutlass.const_expr(self.save_open_tail) else Int64(0)
            write_tail = (c_len < Int32(64)) and (tail_row > Int64(0)) if cutlass.const_expr(self.save_open_tail) else False

            # 1. Load & L2Norm K [0..c_len-1] once per K-head (zero-padded in chunk-aligned mKn_flat)
            k_col_base = Int32(kd_off) + i_hk * Int32(128) + d0
            k_stride_bytes = Int64(Hk_c * 256) if cutlass.const_expr(self.split_qkv) else Int64((2 * Hk_c * 128 + self.Hv * 128) * 2)
            k_src_base = (
                mK_in.iterator.toint() + Int64(i_hk) * Int64(256) + Int64(d0) * Int64(2)
                if cutlass.const_expr(self.split_qkv)
                else mY.iterator.toint() + Int64(k_col_base) * Int64(2)
            )
            kn_base_ptr = mKn_flat.iterator.toint() + Int64(i_hk) * Int64(256) + Int64(d0) * Int64(2)
            for step in cutlass.range_constexpr(16):
                r = warp_idx + Int32(step * 4)
                kn_row = ch_row + Int64(r)
                sk_addr = _sw128_64x128_addr_el4(p_K, r, d0)
                kn_addr = kn_base_ptr + kn_row * Int64(Hk_c * 256)
                if r < c_len:
                    tok = tok_base + Int64(r)
                    ku0, ku1 = _ld_global_nc_v2_u32(k_src_base + tok * k_stride_bytes)
                    x0, x1 = _unpack_bf16x2(ku0)
                    x2, x3 = _unpack_bf16x2(ku1)
                    y0, y1, y2, y3 = l2norm_warp_128_4elem(x0, x1, x2, x3, Float32(1.0))
                    pk0 = _pack_bf16x2(Float32(y0), Float32(y1))
                    pk1 = _pack_bf16x2(Float32(y2), Float32(y3))
                    _st_shared_v2_u32(sk_addr, pk0, pk1)
                    _st_global_v2_u32(kn_addr, pk0, pk1)
                    if cutlass.const_expr(self.save_open_tail):
                        if write_tail:
                            mTailK[tail_row, Int64(i_hk), Int64(r), d0 + Int32(0)] = y0
                            mTailK[tail_row, Int64(i_hk), Int64(r), d0 + Int32(1)] = y1
                            mTailK[tail_row, Int64(i_hk), Int64(r), d0 + Int32(2)] = y2
                            mTailK[tail_row, Int64(i_hk), Int64(r), d0 + Int32(3)] = y3
                else:
                    _st_shared_v2_u32(sk_addr, Uint32(0), Uint32(0))
                    _st_global_v2_u32(kn_addr, Uint32(0), Uint32(0))

            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier()

            # 2. Kick off G^(KK) = K @ K^T [64, 64] ONCE per K-head and overlap with all rep_c gate/beta loads + parallel prefix sums
            if warp_idx == Int32(0):
                _tcgen05_mma_commit_ptx(
                    tmem_base, p_K, p_K, p_tc, p_z,
                    _IDESC_KK_64x64, _DESC_K, _DESC_K,
                    _OFFS_K128_64, _OFFS_K128_64, True,
                )

            # Split mA/mB + compute_gate_and_beta across all 4 warps (rr even/odd).
            t_col = tidx & Int32(63)
            rr_par = tidx >> Int32(6)
            for rr_base in cutlass.range_constexpr(0, rep_c, 2):
                rr = rr_base + rr_par
                if rr < Int32(rep_c):
                    hv_r = i_hk * Int32(rep_c) + rr
                    al_r = Float32(mAlog[hv_r])
                    db_r = Float32(mDtb[hv_r])
                    if t_col < c_len:
                        tok_g = tok_base + Int64(t_col)
                        gv, bv = compute_gate_and_beta(
                            mA[tok_g, Int64(hv_r)], mB[tok_g, Int64(hv_r)], al_r, db_r
                        )
                        sGammaAll[rr, t_col] = gv
                        sBetaAll[rr, t_col] = bv
                        if cutlass.const_expr(self.save_open_tail):
                            if write_tail:
                                mTailB[tail_row, Int64(hv_r), Int64(t_col)] = bv
                    else:
                        sGammaAll[rr, t_col] = Float32(0.0)
                        sBetaAll[rr, t_col] = Float32(0.0)
                        if cutlass.const_expr(self.save_open_tail):
                            if write_tail:
                                mTailB[tail_row, Int64(hv_r), Int64(t_col)] = Float32(0.0)
            cute.arch.barrier()

            # Parallel exact 0-ULP sequential FP32 prefix sum (one warp per r_rep)
            if lane_idx == Int32(0):
                rr_s = warp_idx
                while rr_s < Int32(rep_c):
                    acc_g = Float32(0.0)
                    for j_g in cutlass.range(0, 64, unroll=1):
                        if j_g < c_len:
                            acc_g = _add_rn(acc_g, sGammaAll[rr_s, j_g])
                            sGammaAll[rr_s, j_g] = acc_g
                    rr_s = rr_s + Int32(4)

            cute.arch.mbarrier_wait(mb_tc, ph_tc)
            ph_tc = ph_tc ^ Int32(1)
            cute.arch.barrier()

            # Coalesced stride-1 mGcs writes across tidx < 64
            if tidx < Int32(64):
                for rr in cutlass.range_constexpr(rep_c):
                    hv_r = i_hk * Int32(rep_c) + Int32(rr)
                    gcs_row = Int64(ch_global) * Int64(self.Hv) + Int64(hv_r)
                    gv_out = sGammaAll[Int32(rr), tidx] if tidx < c_len else Float32(0.0)
                    mGcs[gcs_row, tidx] = gv_out
                    if cutlass.const_expr(self.save_open_tail):
                        if write_tail:
                            mTailG[tail_row, Int64(hv_r), Int64(tidx)] = gv_out

            cute.copy(thr_ld64, thr_ld64.partition_S(t64_sub), rG_kk)
            cute.arch.fence_view_async_tmem_load()
            for rep in cutlass.range_constexpr(8):
                rG_kk[((0, 0, rep), 0), 0, 0] = canonicalize_f32(rG_kk[((0, 0, rep), 0), 0, 0])
                rG_kk[((1, 0, rep), 0), 0, 0] = canonicalize_f32(rG_kk[((1, 0, rep), 0), 0, 0])
                rG_kk[((0, 1, rep), 0), 0, 0] = canonicalize_f32(rG_kk[((0, 1, rep), 0), 0, 0])
                rG_kk[((1, 1, rep), 0), 0, 0] = canonicalize_f32(rG_kk[((1, 1, rep), 0), 0, 0])

            # 3. Loop over GQA value heads r_rep = 0 .. rep - 1
            for r_rep in cutlass.range(0, rep_c, unroll=1):
                i_hv = i_hk * Int32(rep_c) + r_rep
                sGamma = sGammaAll[r_rep, None]
                sBeta = sBetaAll[r_rep, None]

                if tma_pending != Int32(0):
                    if warp_idx == Int32(0):
                        with cute.arch.elect_one():
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                    tma_pending = Int32(0)
                cute.arch.barrier()

                # Overlap first 48 V rows (12 KB cp.async.cg.16) with Schur inversion to cut S1 spills/latency.
                v_col_base = Int32(vd_off) + i_hv * Int32(128) + col8_t * Int32(8)
                v_base_ptr = (
                    (mV_in.iterator.toint() + (tok_base * Int64(self.Hv) + Int64(i_hv)) * Int64(256) + Int64(col8_t) * Int64(16))
                    if cutlass.const_expr(self.split_qkv)
                    else (mY.iterator.toint() + tok_base * Int64(2 * Hk_c * 128 + self.Hv * 128) * Int64(2) + Int64(v_col_base) * Int64(2))
                )
                v_row_bytes = (
                    Int64(self.Hv * 256)
                    if cutlass.const_expr(self.split_qkv)
                    else Int64((2 * Hk_c * 128 + self.Hv * 128) * 2)
                )
                for it_v in cutlass.range_constexpr(6):
                    rv_e = Int32(it_v * 8) + row_t
                    sv_dst = p_Vpart + (rv_e * Int32(16) + col8_t) * Int32(16)
                    _cp_async_cg_16_pred(sv_dst, v_base_ptr + Int64(rv_e) * v_row_bytes, Int32(16) if rv_e < c_len else Int32(0))
                _cp_async_commit()

                # Step 1b: Scatter causal L -> sA16 [4, 16, 17] (diag) & -L_bf16 -> sSchur (off-diag)
                b0 = sBeta[row0]
                b1 = sBeta[row1]
                g0 = sGamma[row0]
                g1 = sGamma[row1]
                for rep in cutlass.range_constexpr(8):
                    col_blk = rep >> 1
                    col_ok = (
                        (warp_idx == Int32(3))
                        if cutlass.const_expr(col_blk == 3)
                        else (warp_idx >= Int32(col_blk))
                    )
                    if col_ok:
                        col0 = c_base + Int32(rep * 8)
                        col1 = col0 + Int32(1)
                        col_loc0 = col0 & Int32(15)
                        col_loc1 = col_loc0 + Int32(1)
                        gc0 = sGamma[col0]
                        gc1 = sGamma[col1]

                        l00 = (
                            _mul_rn(_mul_rn(b0, exp_decay(_sub_rn(g0, gc0))), rG_kk[((0, 0, rep), 0), 0, 0])
                            if (row0 > col0 and row0 < c_len)
                            else Float32(0.0)
                        )
                        l01 = (
                            _mul_rn(_mul_rn(b0, exp_decay(_sub_rn(g0, gc1))), rG_kk[((1, 0, rep), 0), 0, 0])
                            if (row0 > col1 and row0 < c_len)
                            else Float32(0.0)
                        )
                        l10 = (
                            _mul_rn(_mul_rn(b1, exp_decay(_sub_rn(g1, gc0))), rG_kk[((0, 1, rep), 0), 0, 0])
                            if (row1 > col0 and row1 < c_len)
                            else Float32(0.0)
                        )
                        l11 = (
                            _mul_rn(_mul_rn(b1, exp_decay(_sub_rn(g1, gc1))), rG_kk[((1, 1, rep), 0), 0, 0])
                            if (row1 > col1 and row1 < c_len)
                            else Float32(0.0)
                        )

                        if warp_idx == Int32(col_blk):
                            sA16[warp_idx, row0_loc, col_loc0] = (
                                l00 if (row0 > col0) else (Float32(1.0) if (row0 == col0 and row0 < c_len) else Float32(0.0))
                            )
                            sA16[warp_idx, row0_loc, col_loc1] = (
                                l01 if (row0 > col1) else (Float32(1.0) if (row0 == col1 and row0 < c_len) else Float32(0.0))
                            )
                            sA16[warp_idx, row1_loc, col_loc0] = (
                                l10 if (row1 > col0) else (Float32(1.0) if (row1 == col0 and row1 < c_len) else Float32(0.0))
                            )
                            sA16[warp_idx, row1_loc, col_loc1] = (
                                l11 if (row1 > col1) else (Float32(1.0) if (row1 == col1 and row1 < c_len) else Float32(0.0))
                            )
                        elif cutlass.const_expr(col_blk == 0):
                            p0 = _pack_bf16x2(_neg_f32(l00), _neg_f32(l01))
                            p1 = _pack_bf16x2(_neg_f32(l10), _neg_f32(l11))
                            if warp_idx == Int32(1):
                                _st_shared_u32(_sw128_addr_64(p_schur, row0_loc, Int32(32) + col_loc0), p0)
                                _st_shared_u32(_sw128_addr_64(p_schur, row1_loc, Int32(32) + col_loc0), p1)
                                if cutlass.const_expr(self.save_open_tail):
                                    if write_tail:
                                        mTailSch16[tail_row, Int64(i_hv), Int32(1), row0_loc, col_loc0] = _cvt_bf16_rn(_neg_f32(l00))
                                        mTailSch16[tail_row, Int64(i_hv), Int32(1), row0_loc, col_loc1] = _cvt_bf16_rn(_neg_f32(l01))
                                        mTailSch16[tail_row, Int64(i_hv), Int32(1), row1_loc, col_loc0] = _cvt_bf16_rn(_neg_f32(l10))
                                        mTailSch16[tail_row, Int64(i_hv), Int32(1), row1_loc, col_loc1] = _cvt_bf16_rn(_neg_f32(l11))
                            else:
                                _st_shared_u32(_sw128_addr_64(p_schur, row0 - Int32(32), col0), p0)
                                _st_shared_u32(_sw128_addr_64(p_schur, row1 - Int32(32), col0), p1)
                                if cutlass.const_expr(self.save_open_tail):
                                    if write_tail:
                                        mTailNLbot[tail_row, Int64(i_hv), row0 - Int32(32), col0] = _cvt_bf16_rn(_neg_f32(l00))
                                        mTailNLbot[tail_row, Int64(i_hv), row0 - Int32(32), col1] = _cvt_bf16_rn(_neg_f32(l01))
                                        mTailNLbot[tail_row, Int64(i_hv), row1 - Int32(32), col0] = _cvt_bf16_rn(_neg_f32(l10))
                                        mTailNLbot[tail_row, Int64(i_hv), row1 - Int32(32), col1] = _cvt_bf16_rn(_neg_f32(l11))
                        elif cutlass.const_expr(col_blk == 1):
                            if warp_idx >= Int32(2):
                                _st_shared_u32(_sw128_addr_64(p_schur, row0 - Int32(32), col0), _pack_bf16x2(_neg_f32(l00), _neg_f32(l01)))
                                _st_shared_u32(_sw128_addr_64(p_schur, row1 - Int32(32), col0), _pack_bf16x2(_neg_f32(l10), _neg_f32(l11)))
                                if cutlass.const_expr(self.save_open_tail):
                                    if write_tail:
                                        mTailNLbot[tail_row, Int64(i_hv), row0 - Int32(32), col0] = _cvt_bf16_rn(_neg_f32(l00))
                                        mTailNLbot[tail_row, Int64(i_hv), row0 - Int32(32), col1] = _cvt_bf16_rn(_neg_f32(l01))
                                        mTailNLbot[tail_row, Int64(i_hv), row1 - Int32(32), col0] = _cvt_bf16_rn(_neg_f32(l10))
                                        mTailNLbot[tail_row, Int64(i_hv), row1 - Int32(32), col1] = _cvt_bf16_rn(_neg_f32(l11))
                        elif cutlass.const_expr(col_blk == 2):
                            if warp_idx == Int32(3):
                                _st_shared_u32(_sw128_addr_64(p_schur, Int32(16) + row0_loc, Int32(32) + col_loc0), _pack_bf16x2(_neg_f32(l00), _neg_f32(l01)))
                                _st_shared_u32(_sw128_addr_64(p_schur, Int32(16) + row1_loc, Int32(32) + col_loc0), _pack_bf16x2(_neg_f32(l10), _neg_f32(l11)))
                                if cutlass.const_expr(self.save_open_tail):
                                    if write_tail:
                                        mTailSch16[tail_row, Int64(i_hv), Int32(2), row0_loc, col_loc0] = _cvt_bf16_rn(_neg_f32(l00))
                                        mTailSch16[tail_row, Int64(i_hv), Int32(2), row0_loc, col_loc1] = _cvt_bf16_rn(_neg_f32(l01))
                                        mTailSch16[tail_row, Int64(i_hv), Int32(2), row1_loc, col_loc0] = _cvt_bf16_rn(_neg_f32(l10))
                                        mTailSch16[tail_row, Int64(i_hv), Int32(2), row1_loc, col_loc1] = _cvt_bf16_rn(_neg_f32(l11))
                cute.arch.barrier()

                # Step 2a: Invert 4 diagonal 16x16 blocks in exact FP32 (0-LDS shuffle_sync)
                for i in cutlass.range_constexpr(16):
                    rCol[i] = sA16[warp_idx, i, j16]
                for i in cutlass.range_constexpr(1, 16):
                    orig_i = rCol[i]
                    acc = _neg_f32(orig_i)
                    for m in cutlass.range_constexpr(1, i):
                        l_im = cute.arch.shuffle_sync(orig_i, Int32(m))
                        if Int32(m) > j16:
                            acc = _fma_rn(_neg_f32(l_im), rCol[m], acc)
                    if j16 < Int32(i):
                        rCol[i] = acc

                if cutlass.const_expr(self.save_open_tail):
                    if write_tail:
                        tail_blk = (c_len - Int32(1)) >> Int32(4)
                        if warp_idx == tail_blk and lane_idx < Int32(16):
                            for i in cutlass.range_constexpr(16):
                                mTailTdiag[tail_row, Int64(i_hv), Int32(i), j16] = rCol[i]

                # Write diagonal 16x16 BF16 directly into sTbf
                is_even_lane = (lane_idx & Int32(1)) == Int32(0)
                if lane_idx < Int32(16):
                    for i in cutlass.range_constexpr(8):
                        v_lo = rCol[i]
                        v_hi = cute.arch.shuffle_sync_bfly(v_lo, offset=1)
                        if is_even_lane:
                            _st_shared_u32(_sw128_addr_64(p_Tbf, w16 + Int32(i), w16 + j16), _pack_bf16x2(v_lo, v_hi))
                else:
                    for i in cutlass.range_constexpr(8, 16):
                        v_lo = rCol[i]
                        v_hi = cute.arch.shuffle_sync_bfly(v_lo, offset=1)
                        if is_even_lane:
                            _st_shared_u32(_sw128_addr_64(p_Tbf, w16 + Int32(i), w16 + j16), _pack_bf16x2(v_lo, v_hi))
                cute.arch.barrier()

                # Step 2b: Level-1 Schur
                a0, a1, a2, a3 = _ldmatrix_x4(_sw128_addr_64(p_Tbf, q_off + Int32(16) + ld4_dr, q_off + Int32(16) + ld4_dc))
                b0m, b1m = _ldmatrix_x2_trans(_sw128_addr_64(p_schur, r0_4 + ld2_dr, Int32(32) + nh))
                d0m, d1m, d2m, d3m = _mma_m16n8k16_bf16(
                    a0, a1, a2, a3, b0m, b1m,
                    Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0),
                )
                _stmatrix_x2(
                    _sw128_addr_64(p_schur, Int32(32) + r0_4 + ld2_dr, nh),
                    _pack_bf16x2(canonicalize_f32(d0m), canonicalize_f32(d1m)),
                    _pack_bf16x2(canonicalize_f32(d2m), canonicalize_f32(d3m)),
                )
                cute.arch.barrier()

                a0, a1, a2, a3 = _ldmatrix_x4(_sw128_addr_64(p_schur, Int32(32) + r0_4 + ld4_dr, ld4_dc))
                b0m, b1m = _ldmatrix_x2_trans(_sw128_addr_64(p_Tbf, q_off + ld2_dr, q_off + nh))
                d0m, d1m, d2m, d3m = _mma_m16n8k16_bf16(
                    a0, a1, a2, a3, b0m, b1m,
                    Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0),
                )
                _stmatrix_x2(
                    _sw128_addr_64(p_Tbf, q_off + Int32(16) + ld2_dr, q_off + nh),
                    _pack_bf16x2(canonicalize_f32(d0m), canonicalize_f32(d1m)),
                    _pack_bf16x2(canonicalize_f32(d2m), canonicalize_f32(d3m)),
                )
                cute.arch.barrier()

                # Step 2c: Level-2 Schur
                d00 = Float32(0.0); d01 = Float32(0.0); d02 = Float32(0.0); d03 = Float32(0.0)
                d10 = Float32(0.0); d11 = Float32(0.0); d12 = Float32(0.0); d13 = Float32(0.0)
                if wr == Int32(0):
                    a0, a1, a2, a3 = _ldmatrix_x4(_sw128_addr_64(p_Tbf, Int32(32) + ld4_dr, Int32(32) + ld4_dc))
                    b0m, b1m = _ldmatrix_x2_trans(_sw128_addr_64(p_schur, ld2_dr, c0_4))
                    d00, d01, d02, d03 = _mma_m16n8k16_bf16(a0, a1, a2, a3, b0m, b1m, d00, d01, d02, d03)
                    b0m, b1m = _ldmatrix_x2_trans(_sw128_addr_64(p_schur, ld2_dr, c1_4))
                    d10, d11, d12, d13 = _mma_m16n8k16_bf16(a0, a1, a2, a3, b0m, b1m, d10, d11, d12, d13)
                else:
                    a0, a1, a2, a3 = _ldmatrix_x4(_sw128_addr_64(p_Tbf, Int32(48) + ld4_dr, Int32(32) + ld4_dc))
                    b0m, b1m = _ldmatrix_x2_trans(_sw128_addr_64(p_schur, ld2_dr, c0_4))
                    d00, d01, d02, d03 = _mma_m16n8k16_bf16(a0, a1, a2, a3, b0m, b1m, d00, d01, d02, d03)
                    b0m, b1m = _ldmatrix_x2_trans(_sw128_addr_64(p_schur, ld2_dr, c1_4))
                    d10, d11, d12, d13 = _mma_m16n8k16_bf16(a0, a1, a2, a3, b0m, b1m, d10, d11, d12, d13)
                    a0, a1, a2, a3 = _ldmatrix_x4(_sw128_addr_64(p_Tbf, Int32(48) + ld4_dr, Int32(48) + ld4_dc))
                    b0m, b1m = _ldmatrix_x2_trans(_sw128_addr_64(p_schur, Int32(16) + ld2_dr, c0_4))
                    d00, d01, d02, d03 = _mma_m16n8k16_bf16(a0, a1, a2, a3, b0m, b1m, d00, d01, d02, d03)
                    b0m, b1m = _ldmatrix_x2_trans(_sw128_addr_64(p_schur, Int32(16) + ld2_dr, c1_4))
                    d10, d11, d12, d13 = _mma_m16n8k16_bf16(a0, a1, a2, a3, b0m, b1m, d10, d11, d12, d13)
                _stmatrix_x4(
                    _sw128_addr_64(p_schur, Int32(32) + r0_4 + ld4_dr, c0_4 + ld4_dc),
                    _pack_bf16x2(canonicalize_f32(d00), canonicalize_f32(d01)),
                    _pack_bf16x2(canonicalize_f32(d02), canonicalize_f32(d03)),
                    _pack_bf16x2(canonicalize_f32(d10), canonicalize_f32(d11)),
                    _pack_bf16x2(canonicalize_f32(d12), canonicalize_f32(d13)),
                )
                cute.arch.barrier()

                d00 = Float32(0.0); d01 = Float32(0.0); d02 = Float32(0.0); d03 = Float32(0.0)
                d10 = Float32(0.0); d11 = Float32(0.0); d12 = Float32(0.0); d13 = Float32(0.0)
                if wc == Int32(0):
                    a0, a1, a2, a3 = _ldmatrix_x4(_sw128_addr_64(p_schur, Int32(32) + r0_4 + ld4_dr, ld4_dc))
                    b0m, b1m = _ldmatrix_x2_trans(_sw128_addr_64(p_Tbf, ld2_dr, Int32(0)))
                    d00, d01, d02, d03 = _mma_m16n8k16_bf16(a0, a1, a2, a3, b0m, b1m, d00, d01, d02, d03)
                    b0m, b1m = _ldmatrix_x2_trans(_sw128_addr_64(p_Tbf, ld2_dr, Int32(8)))
                    d10, d11, d12, d13 = _mma_m16n8k16_bf16(a0, a1, a2, a3, b0m, b1m, d10, d11, d12, d13)
                    a0, a1, a2, a3 = _ldmatrix_x4(_sw128_addr_64(p_schur, Int32(32) + r0_4 + ld4_dr, Int32(16) + ld4_dc))
                    b0m, b1m = _ldmatrix_x2_trans(_sw128_addr_64(p_Tbf, Int32(16) + ld2_dr, Int32(0)))
                    d00, d01, d02, d03 = _mma_m16n8k16_bf16(a0, a1, a2, a3, b0m, b1m, d00, d01, d02, d03)
                    b0m, b1m = _ldmatrix_x2_trans(_sw128_addr_64(p_Tbf, Int32(16) + ld2_dr, Int32(8)))
                    d10, d11, d12, d13 = _mma_m16n8k16_bf16(a0, a1, a2, a3, b0m, b1m, d10, d11, d12, d13)
                else:
                    a0, a1, a2, a3 = _ldmatrix_x4(_sw128_addr_64(p_schur, Int32(32) + r0_4 + ld4_dr, Int32(16) + ld4_dc))
                    b0m, b1m = _ldmatrix_x2_trans(_sw128_addr_64(p_Tbf, Int32(16) + ld2_dr, Int32(16)))
                    d00, d01, d02, d03 = _mma_m16n8k16_bf16(a0, a1, a2, a3, b0m, b1m, d00, d01, d02, d03)
                    b0m, b1m = _ldmatrix_x2_trans(_sw128_addr_64(p_Tbf, Int32(16) + ld2_dr, Int32(24)))
                    d10, d11, d12, d13 = _mma_m16n8k16_bf16(a0, a1, a2, a3, b0m, b1m, d10, d11, d12, d13)
                _stmatrix_x4(
                    _sw128_addr_64(p_Tbf, Int32(32) + r0_4 + ld4_dr, c0_4 + ld4_dc),
                    _pack_bf16x2(canonicalize_f32(d00), canonicalize_f32(d01)),
                    _pack_bf16x2(canonicalize_f32(d02), canonicalize_f32(d03)),
                    _pack_bf16x2(canonicalize_f32(d10), canonicalize_f32(d11)),
                    _pack_bf16x2(canonicalize_f32(d12), canonicalize_f32(d13)),
                )
                # Hoist sBeta[r]*exp_decay(sGamma[r]) once per row (sGamma dead after Step 2a).
                if tidx < Int32(64):
                    sGamma[tidx] = _mul_rn(sBeta[tidx], exp_decay(sGamma[tidx])) if tidx < c_len else Float32(0.0)
                cute.arch.barrier()

                # Direct compact Schur open-tail writeback: T_top32 [32,32] and sch16[0] = T[32:48,32:48]
                if cutlass.const_expr(self.save_open_tail):
                    if write_tail:
                        for it in cutlass.range_constexpr(8):
                            r_t = Int32(it * 4) + (tidx >> Int32(5))
                            c_t = tidx & Int32(31)
                            mTailTtop32[tail_row, Int64(i_hv), r_t, c_t] = sTbf[r_t, c_t]
                        for it in cutlass.range_constexpr(2):
                            r_t = Int32(it * 8) + (tidx >> Int32(4))
                            c_t = tidx & Int32(15)
                            mTailSch16[tail_row, Int64(i_hv), Int32(0), r_t, c_t] = sTbf[Int32(32) + r_t, Int32(32) + c_t]

                # Step 3a: Build sKb in sWork -> MMA W_c = sTbf @ sKb -> 100% TMA S2G
                for it in cutlass.range_constexpr(8):
                    r = Int32(it * 8) + row_t
                    dst_w = cute.local_tile(sWork, (1, 8), (r, col8_t))
                    if r < c_len:
                        sc = sGamma[r]
                        cute.autovec_copy(cute.local_tile(sK, (1, 8), (r, col8_t)), r_ld8)
                        for e in cutlass.range_constexpr(8):
                            r_ld8[e] = _cvt_bf16_rn(_mul_rn(sc, Float32(r_ld8[e])))
                        cute.autovec_copy(r_ld8, dst_w)
                    else:
                        cute.autovec_copy(r_z8, dst_w)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.barrier()

                if warp_idx == Int32(0):
                    _tcgen05_mma_commit_ptx(
                        tmem_base, p_Tbf, p_Work, p_tc, p_z,
                        _IDESC_KMN_64x128, _DESC_K, _DESC_MN_128_R64,
                        _OFFS_K64, _OFFS_MN64, True,
                    )
                cute.arch.mbarrier_wait(mb_tc, ph_tc)
                ph_tc = ph_tc ^ Int32(1)

                for half in cutlass.range_constexpr(2):
                    cute.copy(tiled_ld64, t64s0 if half == 0 else t64s1, r64)
                    cute.arch.fence_view_async_tmem_load()
                    for rep in cutlass.range_constexpr(8):
                        r64_bf[((0, 0, rep), 0), 0, 0] = _cvt_bf16_rn(canonicalize_f32(r64[((0, 0, rep), 0), 0, 0]))
                        r64_bf[((1, 0, rep), 0), 0, 0] = _cvt_bf16_rn(canonicalize_f32(r64[((1, 0, rep), 0), 0, 0]))
                        r64_bf[((0, 1, rep), 0), 0, 0] = _cvt_bf16_rn(canonicalize_f32(r64[((0, 1, rep), 0), 0, 0]))
                        r64_bf[((1, 1, rep), 0), 0, 0] = _cvt_bf16_rn(canonicalize_f32(r64[((1, 1, rep), 0), 0, 0]))
                    cute.copy(tiled_st64, r64_bf_view, tDsW0 if half == 0 else tDsW1)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.barrier()

                if warp_idx == Int32(0):
                    _tma_s2g_3d_at_row(tma_W, mW_tma, sWork, tma_row, i_hv)
                    with cute.arch.elect_one():
                        cute.arch.cp_async_bulk_commit_group()

                # Step 3b: Prefetch remaining 16 V rows (48..63) via ld.global.cs.v4.u32 while tma_W S2G runs.
                p0_arr = cute.make_rmem_tensor((2,), Uint32)
                p1_arr = cute.make_rmem_tensor((2,), Uint32)
                p2_arr = cute.make_rmem_tensor((2,), Uint32)
                p3_arr = cute.make_rmem_tensor((2,), Uint32)
                for it in cutlass.range_constexpr(2):
                    r = Int32((it + 6) * 8) + row_t
                    if r < c_len:
                        w0, w1, w2, w3 = _ld_global_cs_v4_u32(v_base_ptr + Int64(r) * v_row_bytes)
                        p0_arr[it] = w0
                        p1_arr[it] = w1
                        p2_arr[it] = w2
                        p3_arr[it] = w3
                    else:
                        p0_arr[it] = Uint32(0)
                        p1_arr[it] = Uint32(0)
                        p2_arr[it] = Uint32(0)
                        p3_arr[it] = Uint32(0)

                if warp_idx == Int32(0):
                    with cute.arch.elect_one():
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                _cp_async_wait_group(0)
                cute.arch.barrier()

                for it in cutlass.range_constexpr(8):
                    r = Int32(it * 8) + row_t
                    sw_addr = p_Work + ((col8_t >> Int32(3)) << Int32(13)) + (r << Int32(7)) + (((col8_t & Int32(7)) ^ (r & Int32(7))) << Int32(4))
                    if r < c_len:
                        bv_r = sBeta[r]
                        if cutlass.const_expr(it < 6):
                            sv_src = p_Vpart + (r * Int32(16) + col8_t) * Int32(16)
                            w0, w1, w2, w3 = _ld_shared_v4_u32(sv_src)
                            f0, f1 = _unpack_bf16x2(w0)
                            f2, f3 = _unpack_bf16x2(w1)
                            f4, f5 = _unpack_bf16x2(w2)
                            f6, f7 = _unpack_bf16x2(w3)
                        else:
                            f0, f1 = _unpack_bf16x2(p0_arr[it - 6])
                            f2, f3 = _unpack_bf16x2(p1_arr[it - 6])
                            f4, f5 = _unpack_bf16x2(p2_arr[it - 6])
                            f6, f7 = _unpack_bf16x2(p3_arr[it - 6])
                        u0 = _pack_bf16x2(_mul_rn(bv_r, f0), _mul_rn(bv_r, f1))
                        u1 = _pack_bf16x2(_mul_rn(bv_r, f2), _mul_rn(bv_r, f3))
                        u2 = _pack_bf16x2(_mul_rn(bv_r, f4), _mul_rn(bv_r, f5))
                        u3 = _pack_bf16x2(_mul_rn(bv_r, f6), _mul_rn(bv_r, f7))
                        _st_shared_v4_u32(sw_addr, u0, u1, u2, u3)
                        if cutlass.const_expr(self.save_open_tail):
                            if write_tail:
                                mTailVb[tail_row, Int64(i_hv), Int64(r), col8_t * Int32(8) + Int32(0)] = _cvt_bf16_rn(_mul_rn(bv_r, f0))
                                mTailVb[tail_row, Int64(i_hv), Int64(r), col8_t * Int32(8) + Int32(1)] = _cvt_bf16_rn(_mul_rn(bv_r, f1))
                                mTailVb[tail_row, Int64(i_hv), Int64(r), col8_t * Int32(8) + Int32(2)] = _cvt_bf16_rn(_mul_rn(bv_r, f2))
                                mTailVb[tail_row, Int64(i_hv), Int64(r), col8_t * Int32(8) + Int32(3)] = _cvt_bf16_rn(_mul_rn(bv_r, f3))
                                mTailVb[tail_row, Int64(i_hv), Int64(r), col8_t * Int32(8) + Int32(4)] = _cvt_bf16_rn(_mul_rn(bv_r, f4))
                                mTailVb[tail_row, Int64(i_hv), Int64(r), col8_t * Int32(8) + Int32(5)] = _cvt_bf16_rn(_mul_rn(bv_r, f5))
                                mTailVb[tail_row, Int64(i_hv), Int64(r), col8_t * Int32(8) + Int32(6)] = _cvt_bf16_rn(_mul_rn(bv_r, f6))
                                mTailVb[tail_row, Int64(i_hv), Int64(r), col8_t * Int32(8) + Int32(7)] = _cvt_bf16_rn(_mul_rn(bv_r, f7))
                    else:
                        _st_shared_v4_u32(sw_addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.barrier()

                if warp_idx == Int32(0):
                    _tcgen05_mma_commit_ptx(
                        tmem_base, p_Tbf, p_Work, p_tc, p_z,
                        _IDESC_KMN_64x128, _DESC_K, _DESC_MN_128_R64,
                        _OFFS_K64, _OFFS_MN64, True,
                    )
                cute.arch.mbarrier_wait(mb_tc, ph_tc)
                ph_tc = ph_tc ^ Int32(1)

                for half in cutlass.range_constexpr(2):
                    cute.copy(tiled_ld64, t64s0 if half == 0 else t64s1, r64)
                    cute.arch.fence_view_async_tmem_load()
                    for rep in cutlass.range_constexpr(8):
                        r64_bf[((0, 0, rep), 0), 0, 0] = _cvt_bf16_rn(canonicalize_f32(r64[((0, 0, rep), 0), 0, 0]))
                        r64_bf[((1, 0, rep), 0), 0, 0] = _cvt_bf16_rn(canonicalize_f32(r64[((1, 0, rep), 0), 0, 0]))
                        r64_bf[((0, 1, rep), 0), 0, 0] = _cvt_bf16_rn(canonicalize_f32(r64[((0, 1, rep), 0), 0, 0]))
                        r64_bf[((1, 1, rep), 0), 0, 0] = _cvt_bf16_rn(canonicalize_f32(r64[((1, 1, rep), 0), 0, 0]))
                    cute.copy(tiled_st64, r64_bf_view, tDsW0 if half == 0 else tDsW1)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.barrier()

                if warp_idx == Int32(0):
                    _tma_s2g_3d_at_row(tma_U, mU_tma, sWork, tma_row, i_hv)
                    with cute.arch.elect_one():
                        cute.arch.cp_async_bulk_commit_group()
                tma_pending = Int32(1)

            job = job + grid_x

        if tma_pending != Int32(0):
            if warp_idx == Int32(0):
                with cute.arch.elect_one():
                    cute.arch.cp_async_bulk_wait_group(0)

        cute.arch.barrier()
        tmem.free(tmem_ptr)


# ============================================================================
# Stage 2: Zero-Spill 3-WG Warp-Specialized Inter-Chunk FP32 State Scan
# ============================================================================
class CausalWyStage2Sm100:
    """Zero-spill 3-WG SM100 inter-chunk state scan with V-split (BV=32/64/128), 100% TMA, varlen, and open-tail."""

    def __init__(
        self,
        Hk: int,
        Hv: int,
        *,
        has_e0: bool = False,
        save_open_tail: bool = False,
        bv: int = 128,
    ):
        if int(bv) not in (32, 64, 128):
            raise ValueError(f"Unsupported Stage 2 V-split BV={bv}; expected 32, 64, or 128")
        self.Hk = int(Hk)
        self.Hv = int(Hv)
        self.rep = self.Hv // self.Hk
        self.has_e0 = bool(has_e0)
        self.save_open_tail = bool(save_open_tail)
        self.BV = int(bv)
        self.n_v = _D // self.BV
        self.num_stages = 2 if self.BV in (32, 128) else 4
        self.tmem_cols = 2 * self.BV
        # BV=32 with ns=2 fits 2 CTAs/SM (104 KB SMEM, 0 spills, reg sum 240 <= 256 at 384 thr/CTA).
        self.reg_wg0 = 232 if self.BV == 128 else (208 if self.BV == 64 else 104)
        self.reg_wg1 = 192 if self.BV == 128 else (176 if self.BV == 64 else 96)
        self.reg_wg2 = 40 if self.BV == 128 else (48 if self.BV == 64 else 40)

    @cute.jit
    def __call__(
        self,
        N: Int32,
        mCuSeqlens: cute.Tensor,  # [N + 1] int32
        mChunkOffs: cute.Tensor,  # [N + 1] int32
        mStateRows: cute.Tensor,  # [N] int64 (index into mE0 / mEout; < 0 skips store)
        mTailRows: cute.Tensor,   # [N] int64 (index into mHpool / mDbuf; <= 0 skips store)
        mHasInit: cute.Tensor,    # [N] int32 (non-zero => load mE0[state_row])
        mK_tma_in: cute.Tensor,   # [n_chunks * 64, 128, Hk] BF16
        mW_tma_in: cute.Tensor,   # [n_chunks * 64, 128, Hv] BF16
        mU_tma_in: cute.Tensor,   # [n_chunks * 64, 128, Hv] BF16
        mH_tma_in: cute.Tensor,   # [128, 128, Hv, n_chunks] BF16
        mD_tma_in: cute.Tensor,   # [n_chunks * 64, 128, Hv] BF16
        mGcs: cute.Tensor,        # [n_chunks * Hv, 64] FP32 (coalesced stride-1 per chunk/head)
        mE0: cute.Tensor,         # [S_e, Hv, 128, 128] FP32 (possibly pitched dim 0)
        mEout: cute.Tensor,       # [S_e, Hv, 128, 128] FP32 (possibly pitched dim 0)
        mHpool: cute.Tensor,      # [S_t, Hv, 128, 128] BF16 (used if save_open_tail)
        mDbuf: cute.Tensor,       # [S_t, Hv, 64, 128] BF16 (used if save_open_tail)
        stream,
    ):
        BV: cutlass.Constexpr[int] = self.BV
        ns: cutlass.Constexpr[int] = self.num_stages

        mma_pw = bh.make_trivial_tiled_mma(
            BFloat16, BFloat16, OperandMajorMode.K, OperandMajorMode.K,
            Float32, tcgen05.CtaGroup.ONE, (64, BV),
        )
        mma_de = bh.make_trivial_tiled_mma(
            BFloat16, BFloat16, OperandMajorMode.MN, OperandMajorMode.MN,
            Float32, tcgen05.CtaGroup.ONE, (128, BV),
        )

        s64x128 = _make_sw128_2d(64, 128)
        sH_2d = _make_sw128_2d(BV, 128)
        if cutlass.const_expr(BV == 32):
            s64xBV = _make_sw64_2d(64, 32)
            sU_lay = _make_sw64_3d(64, 32, ns)
            sDout_lay = _make_sw64_3d(64, 32, 2)
        else:
            s64xBV = _make_sw128_2d(64, BV)
            sU_lay = _make_sw128_3d(64, BV, ns)
            sDout_lay = _make_sw128_3d(64, BV, 2)

        sK_lay = _make_sw128_3d(64, 128, ns)
        sW_lay = _make_sw128_3d(64, 128, ns)
        sH_lay = _make_sw128_3d(BV, 128, 2)

        tma_g2s = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_s2g = cpasync.CopyBulkTensorTileS2GOp()
        tma_K, mK_tma = cpasync.make_tiled_tma_atom(tma_g2s, mK_tma_in, s64x128, (64, 128))
        tma_W, mW_tma = cpasync.make_tiled_tma_atom(tma_g2s, mW_tma_in, s64x128, (64, 128))
        tma_U, mU_tma = cpasync.make_tiled_tma_atom(tma_g2s, mU_tma_in, s64xBV, (64, BV))
        tma_D, mD_tma = cpasync.make_tiled_tma_atom(tma_s2g, mD_tma_in, s64xBV, (64, BV))
        tma_H, mH_tma = cpasync.make_tiled_tma_atom(tma_s2g, mH_tma_in, sH_2d, (BV, 128))
        tx_kwu = (
            2 * cute.size_in_bytes(BFloat16, s64x128)
            + cute.size_in_bytes(BFloat16, s64xBV)
        )

        @cute.struct
        class SharedStorage:
            mbar_data_ready: cute.struct.Align[cute.struct.MemRange[Int64, ns], 8]
            mbar_data_free: cute.struct.Align[cute.struct.MemRange[Int64, ns], 8]
            mbar_h_ready: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
            mbar_h_free: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
            mbar_dt_ready: cute.struct.Align[cute.struct.MemRange[Int64, 1], 8]
            mbar_d_out_ready: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
            mbar_d_out_free: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
            mbar_tc_pw: cute.struct.Align[cute.struct.MemRange[Int64, 1], 8]
            mbar_tc_de: cute.struct.Align[cute.struct.MemRange[Int64, 1], 8]
            mbar_pw_free: cute.struct.Align[cute.struct.MemRange[Int64, 1], 8]
            mbar_de_free: cute.struct.Align[cute.struct.MemRange[Int64, 1], 8]
            tmem_addr: cute.struct.Align[cute.struct.MemRange[Int32, 1], 16]
            sZero: cute.struct.Align[cute.struct.MemRange[Int32, 1], 16]
            sG: cute.struct.Align[cute.struct.MemRange[Float32, ns * 64], 16]
            sK: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sK_lay)], 1024]
            sW: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sW_lay)], 1024]
            sU: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sU_lay)], 1024]
            sH: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sH_lay)], 1024]
            sDt: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(s64xBV)], 1024]
            sDout: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sDout_lay)], 1024]

        assert SharedStorage.size_in_bytes() <= 227 * 1024, (
            f"Stage2 BV={self.BV} SMEM {SharedStorage.size_in_bytes()} B exceeds 227 KB"
        )
        self.shared_storage = SharedStorage

        self.kernel(
            mCuSeqlens, mChunkOffs, mStateRows, mTailRows, mHasInit,
            mK_tma, mW_tma, mU_tma, mH_tma, mD_tma,
            mGcs, mE0, mEout, mHpool, mDbuf,
            tma_K, tma_W, tma_U, tma_H, tma_D,
            mma_pw, mma_de,
            sK_lay, sW_lay, sU_lay, sH_lay, s64xBV, sDout_lay, tx_kwu,
        ).launch(
            grid=(N * Int32(self.Hv * self.n_v), 1, 1),
            block=(384, 1, 1),
            cluster=(1, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=2 if self.BV == 32 else 1,
        )

    @cute.kernel
    def kernel(
        self,
        mCuSeqlens: cute.Tensor,
        mChunkOffs: cute.Tensor,
        mStateRows: cute.Tensor,
        mTailRows: cute.Tensor,
        mHasInit: cute.Tensor,
        mK_tma: cute.Tensor,
        mW_tma: cute.Tensor,
        mU_tma: cute.Tensor,
        mH_tma: cute.Tensor,
        mD_tma: cute.Tensor,
        mGcs: cute.Tensor,
        mE0: cute.Tensor,
        mEout: cute.Tensor,
        mHpool: cute.Tensor,
        mDbuf: cute.Tensor,
        tma_K,
        tma_W,
        tma_U,
        tma_H,
        tma_D,
        mma_pw: cute.TiledMma,
        mma_de: cute.TiledMma,
        sK_lay: cute.ComposedLayout,
        sW_lay: cute.ComposedLayout,
        sU_lay: cute.ComposedLayout,
        sH_lay: cute.ComposedLayout,
        s64xBV: cute.ComposedLayout,
        sDout_lay: cute.ComposedLayout,
        tx_kwu: cutlass.Constexpr[int],
    ):
        job, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = tidx & Int32(31)

        BV: cutlass.Constexpr[int] = self.BV
        ns: cutlass.Constexpr[int] = self.num_stages
        tmem_cols: cutlass.Constexpr[int] = self.tmem_cols

        i_seq = Int32(0)
        if cutlass.const_expr(BV == 128):
            i_seq = job // Int32(self.Hv)
            i_hv = job - i_seq * Int32(self.Hv)
            v_off = Int32(0)
        else:
            iv = job % Int32(self.n_v)
            head_seq = job // Int32(self.n_v)
            i_seq_r = head_seq // Int32(self.Hv)
            i_hv = head_seq - i_seq_r * Int32(self.Hv)
            # True LPT for N==2: schedule the longer sequence first so the shorter yields its SM early.
            i_seq = i_seq_r
            n_seqs_c = Int32(cute.size(mCuSeqlens, mode=[0])) - Int32(1)
            if n_seqs_c == Int32(2):
                c0_len = Int32(mChunkOffs[Int32(1)]) - Int32(mChunkOffs[Int32(0)])
                c1_len = Int32(mChunkOffs[Int32(2)]) - Int32(mChunkOffs[Int32(1)])
                if c1_len > c0_len:
                    i_seq = Int32(1) - i_seq_r
            v_off = iv * Int32(BV)
        i_hk = i_hv // Int32(self.rep)

        bos = Int64(mCuSeqlens[i_seq])
        eos = Int64(mCuSeqlens[i_seq + Int32(1)])
        seq_len = eos - bos
        ch_base = Int32(mChunkOffs[i_seq])
        nt_seq = Int32(mChunkOffs[i_seq + Int32(1)]) - ch_base
        state_row = Int64(mStateRows[i_seq])
        tail_row = Int64(mTailRows[i_seq]) if cutlass.const_expr(self.save_open_tail) else Int64(0)
        load_e0 = (Int32(mHasInit[i_seq]) != Int32(0)) and (state_row >= Int64(0)) if cutlass.const_expr(self.has_e0) else False

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        if tidx == Int32(0):
            for st in cutlass.range_constexpr(ns):
                cute.arch.mbarrier_init(storage.mbar_data_ready.data_ptr() + st, 2)
                cute.arch.mbarrier_init(storage.mbar_data_free.data_ptr() + st, 256)
            for hst in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(storage.mbar_h_ready.data_ptr() + hst, 128)
                cute.arch.mbarrier_init(storage.mbar_h_free.data_ptr() + hst, 2)
                cute.arch.mbarrier_init(storage.mbar_d_out_ready.data_ptr() + hst, 128)
                cute.arch.mbarrier_init(storage.mbar_d_out_free.data_ptr() + hst, 1)
            cute.arch.mbarrier_init(storage.mbar_dt_ready.data_ptr(), 128)
            cute.arch.mbarrier_init(storage.mbar_tc_pw.data_ptr(), 1)
            cute.arch.mbarrier_init(storage.mbar_tc_de.data_ptr(), 1)
            cute.arch.mbarrier_init(storage.mbar_pw_free.data_ptr(), 128)
            cute.arch.mbarrier_init(storage.mbar_de_free.data_ptr(), 128)
            storage.sZero.get_tensor(cute.make_layout((1,)))[Int32(0)] = Int32(0)

        tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=384)
        tmem = utils.TmemAllocator(
            storage.tmem_addr.data_ptr(),
            barrier_for_retrieve=tmem_bar,
            allocator_warp_id=0,
        )
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        tmem.allocate(tmem_cols)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)
        tmem.relinquish_alloc_permit()

        sG = storage.sG.get_tensor(cute.make_layout((ns, 64), stride=(64, 1)))
        sK = storage.sK.get_tensor(sK_lay.outer, swizzle=sK_lay.inner)
        sW = storage.sW.get_tensor(sW_lay.outer, swizzle=sW_lay.inner)
        sU = storage.sU.get_tensor(sU_lay.outer, swizzle=sU_lay.inner)
        sH = storage.sH.get_tensor(sH_lay.outer, swizzle=sH_lay.inner)
        sDt = storage.sDt.get_tensor(s64xBV.outer, swizzle=s64xBV.inner)
        sDout = storage.sDout.get_tensor(sDout_lay.outer, swizzle=sDout_lay.inner)

        thr_pw = mma_pw.get_slice(0)
        thr_de = mma_de.get_slice(0)
        tDE_lay = thr_de.make_fragment_C(thr_de.partition_shape_C((128, BV))).layout
        tPW_lay = thr_pw.make_fragment_C(thr_pw.partition_shape_C((64, BV))).layout
        tDE_acc = cute.make_tensor(tmem_ptr, tDE_lay)
        tPW_acc = cute.make_tensor(tmem_ptr + BV, tPW_lay)

        mbar_dr = storage.mbar_data_ready.data_ptr()
        mbar_df = storage.mbar_data_free.data_ptr()
        mbar_hr = storage.mbar_h_ready.data_ptr()
        mbar_hf = storage.mbar_h_free.data_ptr()
        mbar_dtr = storage.mbar_dt_ready.data_ptr()
        mbar_dor = storage.mbar_d_out_ready.data_ptr()
        mbar_dof = storage.mbar_d_out_free.data_ptr()
        mbar_tcpw = storage.mbar_tc_pw.data_ptr()
        mbar_tcde = storage.mbar_tc_de.data_ptr()
        mbar_pwf = storage.mbar_pw_free.data_ptr()
        mbar_def = storage.mbar_de_free.data_ptr()

        # ====================================================================
        # WG 0 (warps 0..3): Consumer_S — 0-spill packed FMA2 + Ld32x32b(32)
        # ====================================================================
        if warp_idx < Int32(4):
            cute.arch.setmaxregister_increase(self.reg_wg0)
            tDE_sub = tDE_acc[(None, None), 0, 0]
            ld_s32 = cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32
            )
            tiled_ld_de = tcgen05.make_tmem_copy(ld_s32, tDE_sub)
            thr_ld_de = tiled_ld_de.get_slice(tidx)
            tDEs = thr_ld_de.partition_S(tDE_sub)
            c_id_de = thr_de.partition_C(cute.make_identity_tensor((128, BV)))[(None, None), 0, 0]
            tDEd_shape = thr_ld_de.partition_D(c_id_de).shape
            rDE32 = cute.make_rmem_tensor((tDEd_shape[0], tDEd_shape[1]), Float32)

            z2 = (Float32(0.0), Float32(0.0))
            if cutlass.const_expr(BV == 128):
                rS_L = cute.make_rmem_tensor((64,), Float32)
                rS_R = cute.make_rmem_tensor((64,), Float32)
                rS_bf = cute.make_rmem_tensor((8,), BFloat16)

                if cutlass.const_expr(self.has_e0):
                    if load_e0:
                        for c in cutlass.range_constexpr(64):
                            rS_L[c] = mE0[state_row, Int64(i_hv), Int64(tidx), Int64(c)]
                        for c in cutlass.range_constexpr(64):
                            rS_R[c] = mE0[state_row, Int64(i_hv), Int64(tidx), Int64(64 + c)]
                    else:
                        rS_L.fill(Float32(0.0))
                        rS_R.fill(Float32(0.0))
                else:
                    rS_L.fill(Float32(0.0))
                    rS_R.fill(Float32(0.0))

                for ci in cutlass.range(0, nt_seq, unroll=1):
                    st = ci % Int32(ns)
                    st_ph = (ci // Int32(ns)) & Int32(1)
                    hst = ci & Int32(1)
                    h_ph = (ci >> Int32(1)) & Int32(1)
                    ci_ph = ci & Int32(1)
                    is_full_chunk = (Int64(ci) * Int64(64) + Int64(64)) <= seq_len

                    cute.arch.mbarrier_wait(mbar_hf + hst, h_ph ^ Int32(1))
                    _store_s128_from_regs(rS_L, rS_R, rS_bf, sH[None, None, hst], tidx)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.mbarrier_arrive(mbar_hr + hst)

                    cute.arch.mbarrier_wait(mbar_dr + st, st_ph)
                    if is_full_chunk:
                        g_last = exp_decay(sG[st, Int32(63)])
                        gl2 = (g_last, g_last)
                        cute.arch.mbarrier_wait(mbar_tcde, ci_ph)
                        for blk in cutlass.range_constexpr(2):
                            cute.copy(tiled_ld_de, tDEs[None, None, blk], rDE32)
                            cute.arch.fence_view_async_tmem_load()
                            for q in cutlass.range_constexpr(0, 32, 2):
                                idx_c = blk * 32 + q
                                d0, d1 = cute.arch.add_packed_f32x2((rDE32[q, 0], rDE32[q + 1, 0]), z2)
                                s0, s1 = cute.arch.fma_packed_f32x2(gl2, (rS_L[idx_c], rS_L[idx_c + 1]), (d0, d1))
                                rS_L[idx_c] = s0
                                rS_L[idx_c + 1] = s1
                        for blk in cutlass.range_constexpr(2):
                            cute.copy(tiled_ld_de, tDEs[None, None, 2 + blk], rDE32)
                            cute.arch.fence_view_async_tmem_load()
                            for q in cutlass.range_constexpr(0, 32, 2):
                                idx_c = blk * 32 + q
                                d0, d1 = cute.arch.add_packed_f32x2((rDE32[q, 0], rDE32[q + 1, 0]), z2)
                                s0, s1 = cute.arch.fma_packed_f32x2(gl2, (rS_R[idx_c], rS_R[idx_c + 1]), (d0, d1))
                                rS_R[idx_c] = s0
                                rS_R[idx_c + 1] = s1
                        cute.arch.mbarrier_arrive(mbar_def)
                    cute.arch.mbarrier_arrive(mbar_df + st)

                if state_row >= Int64(0):
                    for c in cutlass.range_constexpr(64):
                        mEout[state_row, Int64(i_hv), Int64(tidx), Int64(c)] = rS_L[c]
                    for c in cutlass.range_constexpr(64):
                        mEout[state_row, Int64(i_hv), Int64(tidx), Int64(64 + c)] = rS_R[c]
                if cutlass.const_expr(self.save_open_tail):
                    if tail_row > Int64(0):
                        for c in cutlass.range_constexpr(64):
                            mHpool[tail_row, Int64(i_hv), Int64(tidx), Int64(c)] = _cvt_bf16_rn(rS_L[c])
                        for c in cutlass.range_constexpr(64):
                            mHpool[tail_row, Int64(i_hv), Int64(tidx), Int64(64 + c)] = _cvt_bf16_rn(rS_R[c])
            else:
                # V-split (BV=64 or BV=32): transposed DE^T = K^T @ D_tilde (128xBV).
                # Thread tidx owns row k=tidx and holds rS[0..BV-1] -> 100% coalesced mE0/mEout/mHpool.
                p_H0 = storage.sH.data_ptr().toint()
                rS = cute.make_rmem_tensor((BV,), Float32)
                if cutlass.const_expr(self.has_e0):
                    if load_e0:
                        for v in cutlass.range_constexpr(BV):
                            rS[v] = mE0[state_row, Int64(i_hv), Int64(v_off + Int32(v)), Int64(tidx)]
                    else:
                        rS.fill(Float32(0.0))
                else:
                    rS.fill(Float32(0.0))

                n_blks: cutlass.Constexpr[int] = BV // 32
                for ci in cutlass.range(0, nt_seq, unroll=1):
                    st = ci % Int32(ns)
                    st_ph = (ci // Int32(ns)) & Int32(1)
                    hst = ci & Int32(1)
                    h_ph = (ci >> Int32(1)) & Int32(1)
                    ci_ph = ci & Int32(1)
                    is_full_chunk = (Int64(ci) * Int64(64) + Int64(64)) <= seq_len

                    cute.arch.mbarrier_wait(mbar_hf + hst, h_ph ^ Int32(1))
                    _store_sH_transposed_sw128(rS, p_H0 + hst * Int32(BV * 256), tidx, BV)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.mbarrier_arrive(mbar_hr + hst)

                    cute.arch.mbarrier_wait(mbar_dr + st, st_ph)
                    if is_full_chunk:
                        g_last = exp_decay(sG[st, Int32(63)])
                        gl2 = (g_last, g_last)
                        cute.arch.mbarrier_wait(mbar_tcde, ci_ph)
                        for blk in cutlass.range_constexpr(n_blks):
                            cute.copy(tiled_ld_de, tDEs[None, None, blk], rDE32)
                            cute.arch.fence_view_async_tmem_load()
                            for q in cutlass.range_constexpr(0, 32, 2):
                                idx_v = blk * 32 + q
                                d0, d1 = cute.arch.add_packed_f32x2((rDE32[q, 0], rDE32[q + 1, 0]), z2)
                                s0, s1 = cute.arch.fma_packed_f32x2(gl2, (rS[idx_v], rS[idx_v + 1]), (d0, d1))
                                rS[idx_v] = s0
                                rS[idx_v + 1] = s1
                        cute.arch.mbarrier_arrive(mbar_def)
                    cute.arch.mbarrier_arrive(mbar_df + st)

                if state_row >= Int64(0):
                    for v in cutlass.range_constexpr(BV):
                        mEout[state_row, Int64(i_hv), Int64(v_off + Int32(v)), Int64(tidx)] = rS[v]
                if cutlass.const_expr(self.save_open_tail):
                    if tail_row > Int64(0):
                        for v in cutlass.range_constexpr(BV):
                            mHpool[tail_row, Int64(i_hv), Int64(v_off + Int32(v)), Int64(tidx)] = _cvt_bf16_rn(rS[v])

        # ====================================================================
        # WG 1 (warps 4..7): Consumer_D — packed FSUB2/FMUL2 + double-buf sDout
        # ====================================================================
        elif warp_idx < Int32(8):
            cute.arch.setmaxregister_increase(self.reg_wg1)
            tidx_wg = tidx - Int32(128)
            w_local = warp_idx - Int32(4)
            gid = lane_idx >> Int32(2)
            row0 = w_local * Int32(16) + gid
            row1 = row0 + Int32(8)

            n_reps: cutlass.Constexpr[int] = BV // 8
            tPW_sub = tPW_acc[(None, None), 0, 0]
            ld_pw_atom = cute.make_copy_atom(
                tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(n_reps)), Float32
            )
            tiled_ld_pw = tcgen05.make_tmem_copy(ld_pw_atom, tPW_sub)
            thr_ld_pw = tiled_ld_pw.get_slice(tidx_wg)
            tPWs = thr_ld_pw.partition_S(tPW_sub)
            c_id_pw = thr_pw.partition_C(cute.make_identity_tensor((64, BV)))[(None, None), 0, 0]
            rPW = cute.make_rmem_tensor(thr_ld_pw.partition_D(c_id_pw).shape, Float32)
            rD_bf = cute.make_rmem_tensor(rPW.shape, BFloat16)
            rDt_bf = cute.make_rmem_tensor(rPW.shape, BFloat16)

            st_mat_atom = cute.make_copy_atom(warp.StMatrix8x8x16bOp(False, 4), BFloat16)
            tiled_st_d = cute.make_tiled_copy_D(st_mat_atom, tiled_ld_pw)
            thr_st_d = tiled_st_d.get_slice(tidx_wg)
            tDsDt = thr_st_d.partition_D(sDt)
            rD_view = thr_st_d.retile(rD_bf)
            rDt_view = thr_st_d.retile(rDt_bf)

            ld_mat_atom = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), BFloat16)
            tiled_ld_u = cute.make_tiled_copy_D(ld_mat_atom, tiled_ld_pw)
            thr_ld_u = tiled_ld_u.get_slice(tidx_wg)
            rU_view = thr_ld_u.retile(rD_bf)

            z2 = (Float32(0.0), Float32(0.0))
            for ci in cutlass.range(0, nt_seq, unroll=1):
                st = ci % Int32(ns)
                st_ph = (ci // Int32(ns)) & Int32(1)
                dst = ci & Int32(1)
                d_ph = (ci >> Int32(1)) & Int32(1)
                ci_ph = ci & Int32(1)
                rem = seq_len - Int64(ci) * Int64(64)
                c_len = Int32(64) if rem >= Int64(64) else Int32(rem)
                is_full_chunk = c_len == Int32(64)

                cute.arch.mbarrier_wait(mbar_dr + st, st_ph)
                cute.copy(tiled_ld_u, thr_ld_u.partition_S(sU[None, None, st]), rU_view)

                g_end = sG[st, Int32(63)]
                gr0 = exp_decay(_sub_rn(g_end, sG[st, row0])) if row0 < c_len else Float32(0.0)
                gr1 = exp_decay(_sub_rn(g_end, sG[st, row1])) if row1 < c_len else Float32(0.0)
                gr0_2 = (gr0, gr0)
                gr1_2 = (gr1, gr1)

                cute.arch.mbarrier_wait(mbar_tcpw, ci_ph)
                cute.copy(tiled_ld_pw, tPWs, rPW)
                cute.arch.fence_view_async_tmem_load()
                cute.arch.mbarrier_arrive(mbar_pwf)

                if ci > Int32(0):
                    cute.arch.mbarrier_wait(mbar_tcde, ci_ph ^ Int32(1))

                for rep in cutlass.range_constexpr(n_reps):
                    p00, p01 = cute.arch.add_packed_f32x2((rPW[((0, 0, rep), 0), 0, 0], rPW[((1, 0, rep), 0), 0, 0]), z2)
                    p10, p11 = cute.arch.add_packed_f32x2((rPW[((0, 1, rep), 0), 0, 0], rPW[((1, 1, rep), 0), 0, 0]), z2)
                    u00 = Float32(rD_bf[((0, 0, rep), 0), 0, 0])
                    u01 = Float32(rD_bf[((1, 0, rep), 0), 0, 0])
                    u10 = Float32(rD_bf[((0, 1, rep), 0), 0, 0])
                    u11 = Float32(rD_bf[((1, 1, rep), 0), 0, 0])
                    df00, df01 = cute.arch.sub_packed_f32x2((u00, u01), (p00, p01))
                    df10, df11 = cute.arch.sub_packed_f32x2((u10, u11), (p10, p11))
                    d00 = _cvt_bf16_rn(df00); d01 = _cvt_bf16_rn(df01)
                    d10 = _cvt_bf16_rn(df10); d11 = _cvt_bf16_rn(df11)
                    rD_bf[((0, 0, rep), 0), 0, 0] = d00
                    rD_bf[((1, 0, rep), 0), 0, 0] = d01
                    rD_bf[((0, 1, rep), 0), 0, 0] = d10
                    rD_bf[((1, 1, rep), 0), 0, 0] = d11
                    t00, t01 = cute.arch.mul_packed_f32x2(gr0_2, (Float32(d00), Float32(d01)))
                    t10, t11 = cute.arch.mul_packed_f32x2(gr1_2, (Float32(d10), Float32(d11)))
                    rDt_bf[((0, 0, rep), 0), 0, 0] = _cvt_bf16_rn(t00)
                    rDt_bf[((1, 0, rep), 0), 0, 0] = _cvt_bf16_rn(t01)
                    rDt_bf[((0, 1, rep), 0), 0, 0] = _cvt_bf16_rn(t10)
                    rDt_bf[((1, 1, rep), 0), 0, 0] = _cvt_bf16_rn(t11)

                if is_full_chunk:
                    cute.copy(tiled_st_d, rDt_view, tDsDt)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.mbarrier_arrive(mbar_dtr)

                cute.arch.mbarrier_wait(mbar_dof + dst, d_ph ^ Int32(1))
                cute.copy(tiled_st_d, rD_view, thr_st_d.partition_D(sDout[None, None, dst]))
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.mbarrier_arrive(mbar_dor + dst)
                cute.arch.mbarrier_arrive(mbar_df + st)

        # ====================================================================
        # WG 2 (warps 8..11): Producer (100% TMA on chunk-aligned buffers)
        # ====================================================================
        else:
            cute.arch.setmaxregister_decrease(self.reg_wg2)
            if warp_idx == Int32(8):
                tmem_base = storage.tmem_addr.get_tensor(cute.make_layout((1,)))[Int32(0)]
                tm_de = tmem_base
                tm_pw = tmem_base + Int32(BV)
                p_K0 = storage.sK.data_ptr().toint()
                p_W0 = storage.sW.data_ptr().toint()
                p_H0 = storage.sH.data_ptr().toint()
                p_Dt = storage.sDt.data_ptr().toint()
                p_tcpw = mbar_tcpw.toint()
                p_tcde = mbar_tcde.toint()
                p_z = storage.sZero.data_ptr().toint()

                for ci in cutlass.range(0, nt_seq, unroll=1):
                    st = ci % Int32(ns)
                    st_ph = (ci // Int32(ns)) & Int32(1)
                    hst = ci & Int32(1)
                    h_ph = (ci >> Int32(1)) & Int32(1)
                    ci_ph = ci & Int32(1)
                    is_full_chunk = (Int64(ci) * Int64(64) + Int64(64)) <= seq_len

                    p_K = p_K0 + st * Int32(16384)
                    p_W = p_W0 + st * Int32(16384)
                    p_H = p_H0 + hst * Int32(BV * 256)

                    cute.arch.mbarrier_wait(mbar_dr + st, st_ph)
                    cute.arch.mbarrier_wait(mbar_hr + hst, h_ph)
                    cute.arch.mbarrier_wait(mbar_pwf, ci_ph ^ Int32(1))
                    if cutlass.const_expr(BV == 128):
                        _tcgen05_mma_commit_ptx(
                            tm_pw, p_W, p_H, p_tcpw, p_z,
                            _IDESC_KK_64x128, _DESC_K, _DESC_K,
                            _OFFS_K128_64, _OFFS_K128_128, True,
                        )
                    elif cutlass.const_expr(BV == 64):
                        _tcgen05_mma_commit_ptx(
                            tm_pw, p_W, p_H, p_tcpw, p_z,
                            _IDESC_KK_64x64, _DESC_K, _DESC_K,
                            _OFFS_K128_64, _OFFS_K128_64, True,
                        )
                    else:
                        _tcgen05_mma_commit_ptx(
                            tm_pw, p_W, p_H, p_tcpw, p_z,
                            _IDESC_KK_64x32, _DESC_K, _DESC_K,
                            _OFFS_K128_64, _OFFS_K128_32, True,
                        )
                    if is_full_chunk:
                        cute.arch.mbarrier_wait(mbar_dtr, ci_ph)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(mbar_hf + hst)
                        cute.arch.mbarrier_wait(mbar_def, ci_ph ^ Int32(1))
                        if cutlass.const_expr(BV == 128):
                            _tcgen05_mma_commit_ptx(
                                tm_de, p_Dt, p_K, p_tcde, p_z,
                                _IDESC_MN_128x128, _DESC_MN_128_R64, _DESC_MN_128_R64,
                                _OFFS_MN64, _OFFS_MN64, True,
                            )
                        elif cutlass.const_expr(BV == 64):
                            _tcgen05_mma_commit_ptx(
                                tm_de, p_K, p_Dt, p_tcde, p_z,
                                _IDESC_MN_128x64, _DESC_MN_128_R64, _DESC_MN_64,
                                _OFFS_MN64, _OFFS_MN64, True,
                            )
                        else:
                            _tcgen05_mma_commit_ptx(
                                tm_de, p_K, p_Dt, p_tcde, p_z,
                                _IDESC_MN_128x32, _DESC_MN_128_R64, _DESC_MN_32_SW64,
                                _OFFS_MN64, _OFFS_MN64_SW64, True,
                            )
                    else:
                        cute.arch.mbarrier_wait(mbar_tcpw, ci_ph)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(mbar_hf + hst)

            elif warp_idx == Int32(9):
                for ci in cutlass.range(0, nt_seq, unroll=1):
                    st = ci % Int32(ns)
                    st_ph = (ci // Int32(ns)) & Int32(1)
                    tma_row = (ch_base + ci) * Int32(64)

                    cute.arch.mbarrier_wait(mbar_df + st, st_ph ^ Int32(1))
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mbar_dr + st, tx_kwu)
                    _tma_g2s_3d_at_row(tma_K, mK_tma, sK[None, None, st], tma_row, i_hk, mbar_dr + st, False)
                    # W is dead after Stage 2; evict_first preserves Stage 3's H/D in 126MB L2.
                    _tma_g2s_3d_at_row(tma_W, mW_tma, sW[None, None, st], tma_row, i_hv, mbar_dr + st, True)
                    if cutlass.const_expr(BV == 128):
                        _tma_g2s_3d_at_row(tma_U, mU_tma, sU[None, None, st], tma_row, i_hv, mbar_dr + st, True)
                    else:
                        _tma_g2s_3d_at_row_col(
                            tma_U, mU_tma, sU[None, None, st], tma_row, v_off, i_hv, mbar_dr + st, True
                        )

            elif warp_idx == Int32(10):
                for ci in cutlass.range(0, nt_seq, unroll=1):
                    st = ci % Int32(ns)
                    st_ph = (ci // Int32(ns)) & Int32(1)
                    gcs_row = Int64(ch_base + ci) * Int64(self.Hv) + Int64(i_hv)

                    cute.arch.mbarrier_wait(mbar_df + st, st_ph ^ Int32(1))
                    r0 = lane_idx * Int32(2)
                    g_ptr = mGcs.iterator.toint() + gcs_row * Int64(256) + Int64(r0) * Int64(4)
                    g0, g1 = _ld_global_cs_v2_f32(g_ptr)
                    sG[st, r0] = g0
                    sG[st, r0 + Int32(1)] = g1
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(mbar_dr + st)

            else:
                for ci in cutlass.range(0, nt_seq, unroll=1):
                    hst = ci & Int32(1)
                    h_ph = (ci >> Int32(1)) & Int32(1)
                    cf = ch_base + ci
                    tma_row = cf * Int32(64)
                    rem = seq_len - Int64(ci) * Int64(64)
                    c_len = Int32(64) if rem >= Int64(64) else Int32(rem)

                    cute.arch.mbarrier_wait(mbar_hr + hst, h_ph)
                    if cutlass.const_expr(BV == 128):
                        _tma_s2g_h_tile(tma_H, mH_tma, sH[None, None, hst], cf, i_hv, evict_first=False)
                    else:
                        _tma_s2g_h_tile_v(tma_H, mH_tma, sH[None, None, hst], cf, i_hv, v_off, evict_first=False)
                    with cute.arch.elect_one():
                        cute.arch.cp_async_bulk_commit_group()

                    cute.arch.mbarrier_wait(mbar_dor + hst, h_ph)
                    if cutlass.const_expr(BV == 128):
                        _tma_s2g_3d_at_row(tma_D, mD_tma, sDout[None, None, hst], tma_row, i_hv, evict_first=False)
                    else:
                        _tma_s2g_3d_at_row_col(tma_D, mD_tma, sDout[None, None, hst], tma_row, v_off, i_hv, evict_first=False)
                    with cute.arch.elect_one():
                        cute.arch.cp_async_bulk_commit_group()
                    if cutlass.const_expr(self.save_open_tail):
                        if (c_len < Int32(64)) and (tail_row > Int64(0)):
                            sD_cur = sDout[None, None, hst]
                            for r in cutlass.range(0, c_len, unroll=1):
                                for step in cutlass.range_constexpr(BV // 32):
                                    col = lane_idx + Int32(step * 32)
                                    mDbuf[tail_row, Int64(i_hv), Int64(r), Int64(v_off + col)] = sD_cur[r, col]
                            cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.cp_async_bulk_wait_group(1, read=True)
                        cute.arch.mbarrier_arrive(mbar_hf + hst)
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                        cute.arch.mbarrier_arrive(mbar_dof + hst)

        cute.arch.barrier()
        tmem.free(tmem_ptr)


# ============================================================================
# Stage 3: Persistent 3-CTA/SM Fused Q-L2Norm + G^(QK) + M_hat + O Output
# ============================================================================
class CausalWyStage3Sm100:
    """Persistent 3-CTA/SM Stage 3 supporting varlen cu_seqlens and split/fused Q."""

    def __init__(self, Hk: int, Hv: int, *, split_qkv: bool = False):
        self.Hk = int(Hk)
        self.Hv = int(Hv)
        self.rep = self.Hv // self.Hk
        self.split_qkv = bool(split_qkv)

    @cute.jit
    def __call__(
        self,
        n_chunks: Int32,
        grid_x: Int32,
        mCuSeqlens: cute.Tensor,  # [N + 1] int32
        mChunkIdx: cute.Tensor,   # [n_chunks, 2] int32
        mY: cute.Tensor,          # [T, 2*Hk*128 + Hv*128] BF16 (when split_qkv=False)
        mQ_in: cute.Tensor,       # [T, Hk, 128] BF16 (when split_qkv=True)
        mK_tma_in: cute.Tensor,   # [n_chunks * 64, 128, Hk] BF16
        mD_tma_in: cute.Tensor,   # [n_chunks * 64, 128, Hv] BF16
        mH_tma_in: cute.Tensor,   # [128, 128, Hv, n_chunks] BF16
        mO_tma_in: cute.Tensor,   # [T, 128, Hv] BF16
        mO_flat: cute.Tensor,     # [T, Hv, 128] BF16
        mGcs: cute.Tensor,        # [n_chunks * Hv, 64] FP32 (coalesced stride-1 per chunk/head)
        stream,
    ):
        mma_kk_64 = bh.make_trivial_tiled_mma(
            BFloat16, BFloat16, OperandMajorMode.K, OperandMajorMode.K,
            Float32, tcgen05.CtaGroup.ONE, (64, 64),
        )
        mma_kmn_128 = bh.make_trivial_tiled_mma(
            BFloat16, BFloat16, OperandMajorMode.K, OperandMajorMode.MN,
            Float32, tcgen05.CtaGroup.ONE, (64, 128),
        )
        s64x128 = _make_sw128_2d(64, 128)
        s64x64 = _make_sw128_2d(64, 64)
        s128x128 = _make_sw128_2d(128, 128)

        tma_g2s = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_s2g = cpasync.CopyBulkTensorTileS2GOp()
        tma_K, mK_tma = cpasync.make_tiled_tma_atom(tma_g2s, mK_tma_in, s64x128, (64, 128))
        tma_D, mD_tma = cpasync.make_tiled_tma_atom(tma_g2s, mD_tma_in, s64x128, (64, 128))
        tma_O, mO_tma = cpasync.make_tiled_tma_atom(tma_s2g, mO_tma_in, s64x128, (64, 128))
        tma_H, mH_tma = cpasync.make_tiled_tma_atom(tma_g2s, mH_tma_in, s64x128, (64, 128))
        tx_kd = cute.size_in_bytes(BFloat16, s64x128)
        tx_h = cute.size_in_bytes(BFloat16, s64x128)

        @cute.struct
        class SharedStorage:
            mbar_kd: cute.struct.Align[cute.struct.MemRange[Int64, 1], 8]
            mbar_h0: cute.struct.Align[cute.struct.MemRange[Int64, 1], 8]
            mbar_h1: cute.struct.Align[cute.struct.MemRange[Int64, 1], 8]
            mbar_tc: cute.struct.Align[cute.struct.MemRange[Int64, 1], 8]
            mbar_tc2: cute.struct.Align[cute.struct.MemRange[Int64, 1], 8]
            tmem_addr: cute.struct.Align[cute.struct.MemRange[Int32, 1], 16]
            sZero: cute.struct.Align[cute.struct.MemRange[Int32, 1], 16]
            sGamma: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
            sQ: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(s64x128)], 1024]
            sKD: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(s64x128)], 1024]
            sH0: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(s64x128)], 1024]
            sH1: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(s64x128)], 1024]
            sM: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(s64x64)], 1024]

        assert SharedStorage.size_in_bytes() <= 75 * 1024
        self.shared_storage = SharedStorage

        self.kernel(
            n_chunks, grid_x,
            mCuSeqlens, mChunkIdx, mY, mQ_in,
            mK_tma, mD_tma, mH_tma, mO_tma, mO_flat, mGcs,
            tma_K, tma_D, tma_H, tma_O, mma_kk_64, mma_kmn_128,
            s64x128, s64x64, s128x128, tx_kd, tx_h,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(128, 1, 1),
            cluster=(1, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=3,
        )

    @cute.kernel
    def kernel(
        self,
        n_chunks: Int32,
        grid_x: Int32,
        mCuSeqlens: cute.Tensor,
        mChunkIdx: cute.Tensor,
        mY: cute.Tensor,
        mQ_in: cute.Tensor,
        mK_tma: cute.Tensor,
        mD_tma: cute.Tensor,
        mH_tma: cute.Tensor,
        mO_tma: cute.Tensor,
        mO_flat: cute.Tensor,
        mGcs: cute.Tensor,
        tma_K,
        tma_D,
        tma_H,
        tma_O,
        mma_kk_64: cute.TiledMma,
        mma_kmn_128: cute.TiledMma,
        s64x128: cute.ComposedLayout,
        s64x64: cute.ComposedLayout,
        s128x128: cute.ComposedLayout,
        tx_kd: cutlass.Constexpr[int],
        tx_h: cutlass.Constexpr[int],
    ):
        bid, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = tidx & Int32(31)

        Hk_c: cutlass.Constexpr[int] = self.Hk
        rep_c: cutlass.Constexpr[int] = self.rep

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        mb_kd = storage.mbar_kd.data_ptr()
        mb_h0 = storage.mbar_h0.data_ptr()
        mb_h1 = storage.mbar_h1.data_ptr()
        mb_tc = storage.mbar_tc.data_ptr()
        mb_tc2 = storage.mbar_tc2.data_ptr()
        if tidx == Int32(0):
            cute.arch.mbarrier_init(mb_kd, 1)
            cute.arch.mbarrier_init(mb_h0, 1)
            cute.arch.mbarrier_init(mb_h1, 1)
            cute.arch.mbarrier_init(mb_tc, 1)
            cute.arch.mbarrier_init(mb_tc2, 1)
            storage.sZero.get_tensor(cute.make_layout((1,)))[Int32(0)] = Int32(0)

        tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=128)
        tmem = utils.TmemAllocator(
            storage.tmem_addr.data_ptr(),
            barrier_for_retrieve=tmem_bar,
            allocator_warp_id=0,
        )
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        tmem.allocate(128)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)
        tmem.relinquish_alloc_permit()

        sGamma = storage.sGamma.get_tensor(cute.make_layout((64,)))
        sQ = storage.sQ.get_tensor(s64x128.outer, swizzle=s64x128.inner)
        sKD = storage.sKD.get_tensor(s64x128.outer, swizzle=s64x128.inner)
        sH0 = storage.sH0.get_tensor(s64x128.outer, swizzle=s64x128.inner)
        sH1 = storage.sH1.get_tensor(s64x128.outer, swizzle=s64x128.inner)
        sM = storage.sM.get_tensor(s64x64.outer, swizzle=s64x64.inner)

        tmem_base = storage.tmem_addr.get_tensor(cute.make_layout((1,)))[Int32(0)]
        p_Q = storage.sQ.data_ptr().toint()
        p_KD = storage.sKD.data_ptr().toint()
        p_H0 = storage.sH0.data_ptr().toint()
        p_H1 = storage.sH1.data_ptr().toint()
        p_M = storage.sM.data_ptr().toint()
        p_tc = mb_tc.toint()
        p_tc2 = mb_tc2.toint()
        p_z = storage.sZero.data_ptr().toint()

        row_t = tidx >> Int32(4)
        col8_t = tidx & Int32(15)
        r_ld8 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), BFloat16)

        thr_64 = mma_kk_64.get_slice(0)
        t64_lay = thr_64.make_fragment_C(thr_64.partition_shape_C((64, 64))).layout
        t64_sub = cute.make_tensor(tmem_ptr, t64_lay)[(None, None), 0, 0]
        t64_sub1 = cute.make_tensor(tmem_ptr + 64, t64_lay)[(None, None), 0, 0]
        ld64_atom = cute.make_copy_atom(tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(8)), Float32)
        tiled_ld64 = tcgen05.make_tmem_copy(ld64_atom, t64_sub)
        thr_ld64 = tiled_ld64.get_slice(tidx)
        t64s0 = thr_ld64.partition_S(t64_sub)
        t64s1 = thr_ld64.partition_S(t64_sub1)
        c64_id = thr_64.partition_C(cute.make_identity_tensor((64, 64)))[(None, None), 0, 0]
        rG_qk = cute.make_rmem_tensor(thr_ld64.partition_D(c64_id).shape, Float32)
        rM_bf = cute.make_rmem_tensor(rG_qk.shape, BFloat16)

        st_mat_atom = cute.make_copy_atom(warp.StMatrix8x8x16bOp(False, 4), BFloat16)
        tiled_st64 = cute.make_tiled_copy_D(st_mat_atom, tiled_ld64)
        thr_st64 = tiled_st64.get_slice(tidx)
        tDsM = thr_st64.partition_D(sM)
        rM_view = thr_st64.retile(rM_bf)

        # Dual 64x64 half-tile pipeline keeps peak regs well below 168 (zero spills) & overlaps tma_H0(next).
        rO_0 = cute.make_rmem_tensor(rG_qk.shape, Float32)
        rO_1 = cute.make_rmem_tensor(rG_qk.shape, Float32)
        tDsO0 = thr_st64.partition_D(cute.local_tile(sKD, (64, 64), (0, 0)))
        tDsO1 = thr_st64.partition_D(cute.local_tile(sKD, (64, 64), (0, 1)))
        rO_view0 = rM_view

        gid = lane_idx >> Int32(2)
        c_base = (lane_idx & Int32(3)) * Int32(2)
        row0 = warp_idx * Int32(16) + gid
        row1 = row0 + Int32(8)
        d0 = lane_idx * Int32(4)

        ph_kd = Int32(0)
        ph_h0 = Int32(0)
        ph_h1 = Int32(0)
        ph_tc = Int32(0)
        ph_tc2 = Int32(0)
        tma_o_pending = Int32(0)
        z2 = (Float32(0.0), Float32(0.0))

        total_jobs = n_chunks * Int32(Hk_c)
        job = bid
        while job < total_jobs:
            i_hk = job % Int32(Hk_c)
            ch_global = job // Int32(Hk_c)
            i_seq = Int32(mChunkIdx[ch_global, Int32(0)])
            i_c = Int32(mChunkIdx[ch_global, Int32(1)])

            bos = Int64(mCuSeqlens[i_seq])
            eos = Int64(mCuSeqlens[i_seq + Int32(1)])
            tok_base = bos + Int64(i_c) * Int64(64)
            rem = eos - tok_base
            c_len = Int32(64) if rem >= Int64(64) else Int32(rem)
            is_full = c_len == Int32(64)
            ch_row = Int64(ch_global) * Int64(64)
            tma_row = ch_global * Int32(64)

            if tma_o_pending != Int32(0):
                if warp_idx == Int32(0):
                    with cute.arch.elect_one():
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                tma_o_pending = Int32(0)
            cute.arch.barrier()

            # 1. Start 100% TMA G2S of K_n into sKD (+ r_rep=0 H0 into sH0) while normalizing Q into sQ
            if warp_idx == Int32(0):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mb_kd, tx_kd)
                _tma_g2s_3d_at_row(tma_K, mK_tma, sKD, tma_row, i_hk, mb_kd, True)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mb_h0, tx_h)
                _tma_g2s_h_half(tma_H, mH_tma, sH0, Int32(0), ch_global, i_hk * Int32(rep_c), mb_h0)

            q_col_base = i_hk * Int32(128) + d0
            q_stride_bytes = Int64(Hk_c * 256) if cutlass.const_expr(self.split_qkv) else Int64((2 * Hk_c * 128 + self.Hv * 128) * 2)
            q_src_base = (
                mQ_in.iterator.toint() + Int64(i_hk) * Int64(256) + Int64(d0) * Int64(2)
                if cutlass.const_expr(self.split_qkv)
                else mY.iterator.toint() + Int64(q_col_base) * Int64(2)
            )
            for step in cutlass.range_constexpr(16):
                rq_t = warp_idx + Int32(step * 4)
                sq_addr = _sw128_64x128_addr_el4(p_Q, rq_t, d0)
                if rq_t < c_len:
                    tok = tok_base + Int64(rq_t)
                    qu0, qu1 = _ld_global_nc_v2_u32(q_src_base + tok * q_stride_bytes)
                    x0, x1 = _unpack_bf16x2(qu0)
                    x2, x3 = _unpack_bf16x2(qu1)
                    y0, y1, y2, y3 = l2norm_warp_128_4elem(x0, x1, x2, x3, Float32(_INV_SQRT_128))
                    _st_shared_v2_u32(
                        sq_addr,
                        _pack_bf16x2(Float32(y0), Float32(y1)),
                        _pack_bf16x2(Float32(y2), Float32(y3)),
                    )
                else:
                    _st_shared_v2_u32(sq_addr, Uint32(0), Uint32(0))

            cute.arch.mbarrier_wait(mb_kd, ph_kd)
            ph_kd = ph_kd ^ Int32(1)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier()

            # 2. G^(QK) = Q @ K^T [64, 64] ONCE per K-head
            if warp_idx == Int32(0):
                _tcgen05_mma_commit_ptx(
                    tmem_base, p_Q, p_KD, p_tc, p_z,
                    _IDESC_KK_64x64, _DESC_K, _DESC_K,
                    _OFFS_K128_64, _OFFS_K128_64, True,
                )
            cute.arch.mbarrier_wait(mb_tc, ph_tc)
            ph_tc = ph_tc ^ Int32(1)

            cute.copy(tiled_ld64, thr_ld64.partition_S(t64_sub), rG_qk)
            cute.arch.fence_view_async_tmem_load()
            for rep in cutlass.range_constexpr(8):
                rG_qk[((0, 0, rep), 0), 0, 0] = canonicalize_f32(rG_qk[((0, 0, rep), 0), 0, 0])
                rG_qk[((1, 0, rep), 0), 0, 0] = canonicalize_f32(rG_qk[((1, 0, rep), 0), 0, 0])
                rG_qk[((0, 1, rep), 0), 0, 0] = canonicalize_f32(rG_qk[((0, 1, rep), 0), 0, 0])
                rG_qk[((1, 1, rep), 0), 0, 0] = canonicalize_f32(rG_qk[((1, 1, rep), 0), 0, 0])

            # 3. Loop over GQA value heads r_rep = 0 .. rep - 1
            for r_rep in cutlass.range(0, rep_c, unroll=1):
                i_hv = i_hk * Int32(rep_c) + r_rep
                gcs_row = Int64(ch_global) * Int64(self.Hv) + Int64(i_hv)

                # Overlap tma_H1(r_rep) and sGamma (r_rep=0 H0 already prefetched with K_n) BEFORE waiting on previous tma_O.
                if warp_idx == Int32(0):
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mb_h1, tx_h)
                    _tma_g2s_h_half(tma_H, mH_tma, sH1, Int32(64), ch_global, i_hv, mb_h1)

                if tidx < Int32(64):
                    sGamma[tidx] = mGcs[gcs_row, tidx] if tidx < c_len else Float32(0.0)

                if tma_o_pending != Int32(0):
                    if warp_idx == Int32(0):
                        with cute.arch.elect_one():
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                    tma_o_pending = Int32(0)
                cute.arch.barrier()

                if warp_idx == Int32(0):
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mb_kd, tx_kd)
                    _tma_g2s_3d_at_row(tma_D, mD_tma, sKD, tma_row, i_hv, mb_kd, True)

                g0 = sGamma[row0]
                g1 = sGamma[row1]
                for rep in cutlass.range_constexpr(8):
                    col0 = c_base + Int32(rep * 8)
                    col1 = col0 + Int32(1)
                    gc0 = sGamma[col0]
                    gc1 = sGamma[col1]
                    rM_bf[((0, 0, rep), 0), 0, 0] = (
                        _cvt_bf16_rn(_mul_rn(exp_decay(_sub_rn(g0, gc0)), rG_qk[((0, 0, rep), 0), 0, 0]))
                        if (row0 >= col0 and row0 < c_len) else BFloat16(0.0)
                    )
                    rM_bf[((1, 0, rep), 0), 0, 0] = (
                        _cvt_bf16_rn(_mul_rn(exp_decay(_sub_rn(g0, gc1)), rG_qk[((1, 0, rep), 0), 0, 0]))
                        if (row0 >= col1 and row0 < c_len) else BFloat16(0.0)
                    )
                    rM_bf[((0, 1, rep), 0), 0, 0] = (
                        _cvt_bf16_rn(_mul_rn(exp_decay(_sub_rn(g1, gc0)), rG_qk[((0, 1, rep), 0), 0, 0]))
                        if (row1 >= col0 and row1 < c_len) else BFloat16(0.0)
                    )
                    rM_bf[((1, 1, rep), 0), 0, 0] = (
                        _cvt_bf16_rn(_mul_rn(exp_decay(_sub_rn(g1, gc1)), rG_qk[((1, 1, rep), 0), 0, 0]))
                        if (row1 >= col1 and row1 < c_len) else BFloat16(0.0)
                    )
                cute.copy(tiled_st64, rM_view, tDsM)
                cute.arch.fence_proxy("async.shared", space="cta")

                eg0 = exp_decay(g0) if row0 < c_len else Float32(0.0)
                eg1 = exp_decay(g1) if row1 < c_len else Float32(0.0)
                eg0_2 = (eg0, eg0)
                eg1_2 = (eg1, eg1)

                # Half 0: O_init0 = Q_c @ H0^T -> tmem[0..63], then prefetch H0(r_rep+1) while D0/H1 run.
                cute.arch.mbarrier_wait(mb_h0, ph_h0)
                ph_h0 = ph_h0 ^ Int32(1)
                cute.arch.barrier()
                if warp_idx == Int32(0):
                    _tcgen05_mma_commit_ptx(
                        tmem_base, p_Q, p_H0, p_tc, p_z,
                        _IDESC_KK_64x64, _DESC_K, _DESC_K,
                        _OFFS_K128_64, _OFFS_K128_64, True,
                    )
                cute.arch.mbarrier_wait(mb_kd, ph_kd)
                ph_kd = ph_kd ^ Int32(1)
                cute.arch.barrier()
                if warp_idx == Int32(0):
                    _tcgen05_mma_commit_ptx(
                        tmem_base + Int32(64), p_M, p_KD, p_tc2, p_z,
                        _IDESC_KMN_64x64, _DESC_K, _DESC_MN_128_R64,
                        _OFFS_K64, _OFFS_MN64, True,
                    )
                cute.arch.mbarrier_wait(mb_tc, ph_tc)
                ph_tc = ph_tc ^ Int32(1)
                if warp_idx == Int32(0):
                    if r_rep + Int32(1) < Int32(rep_c):
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(mb_h0, tx_h)
                        _tma_g2s_h_half(tma_H, mH_tma, sH0, Int32(0), ch_global, i_hv + Int32(1), mb_h0)
                cute.arch.mbarrier_wait(mb_tc2, ph_tc2)
                ph_tc2 = ph_tc2 ^ Int32(1)
                cute.copy(tiled_ld64, t64s0, rO_0)
                cute.copy(tiled_ld64, t64s1, rO_1)
                cute.arch.fence_view_async_tmem_load()
                for rep in cutlass.range_constexpr(8):
                    i00, i01 = cute.arch.add_packed_f32x2((rO_0[((0, 0, rep), 0), 0, 0], rO_0[((1, 0, rep), 0), 0, 0]), z2)
                    i10, i11 = cute.arch.add_packed_f32x2((rO_0[((0, 1, rep), 0), 0, 0], rO_0[((1, 1, rep), 0), 0, 0]), z2)
                    a00, a01 = cute.arch.add_packed_f32x2((rO_1[((0, 0, rep), 0), 0, 0], rO_1[((1, 0, rep), 0), 0, 0]), z2)
                    a10, a11 = cute.arch.add_packed_f32x2((rO_1[((0, 1, rep), 0), 0, 0], rO_1[((1, 1, rep), 0), 0, 0]), z2)
                    o00, o01 = cute.arch.fma_packed_f32x2(eg0_2, (i00, i01), (a00, a01))
                    o10, o11 = cute.arch.fma_packed_f32x2(eg1_2, (i10, i11), (a10, a11))
                    rM_bf[((0, 0, rep), 0), 0, 0] = _cvt_bf16_rn(o00)
                    rM_bf[((1, 0, rep), 0), 0, 0] = _cvt_bf16_rn(o01)
                    rM_bf[((0, 1, rep), 0), 0, 0] = _cvt_bf16_rn(o10)
                    rM_bf[((1, 1, rep), 0), 0, 0] = _cvt_bf16_rn(o11)
                cute.arch.barrier()
                cute.copy(tiled_st64, rO_view0, tDsO0)

                # Half 1: Q_c @ H1^T -> tmem[0..63], M_hat @ D1 -> tmem[64..127] (D1 untouched at p_KD+8192).
                cute.arch.mbarrier_wait(mb_h1, ph_h1)
                ph_h1 = ph_h1 ^ Int32(1)
                cute.arch.barrier()
                if warp_idx == Int32(0):
                    _tcgen05_mma_commit_ptx(
                        tmem_base, p_Q, p_H1, p_tc, p_z,
                        _IDESC_KK_64x64, _DESC_K, _DESC_K,
                        _OFFS_K128_64, _OFFS_K128_64, True,
                    )
                    _tcgen05_mma_commit_ptx(
                        tmem_base + Int32(64), p_M, p_KD + Int32(8192), p_tc2, p_z,
                        _IDESC_KMN_64x64, _DESC_K, _DESC_MN_128_R64,
                        _OFFS_K64, _OFFS_MN64, True,
                    )
                cute.arch.mbarrier_wait(mb_tc, ph_tc)
                ph_tc = ph_tc ^ Int32(1)
                cute.arch.mbarrier_wait(mb_tc2, ph_tc2)
                ph_tc2 = ph_tc2 ^ Int32(1)
                cute.copy(tiled_ld64, t64s0, rO_0)
                cute.copy(tiled_ld64, t64s1, rO_1)
                cute.arch.fence_view_async_tmem_load()
                for rep in cutlass.range_constexpr(8):
                    i00, i01 = cute.arch.add_packed_f32x2((rO_0[((0, 0, rep), 0), 0, 0], rO_0[((1, 0, rep), 0), 0, 0]), z2)
                    i10, i11 = cute.arch.add_packed_f32x2((rO_0[((0, 1, rep), 0), 0, 0], rO_0[((1, 1, rep), 0), 0, 0]), z2)
                    a00, a01 = cute.arch.add_packed_f32x2((rO_1[((0, 0, rep), 0), 0, 0], rO_1[((1, 0, rep), 0), 0, 0]), z2)
                    a10, a11 = cute.arch.add_packed_f32x2((rO_1[((0, 1, rep), 0), 0, 0], rO_1[((1, 1, rep), 0), 0, 0]), z2)
                    o00, o01 = cute.arch.fma_packed_f32x2(eg0_2, (i00, i01), (a00, a01))
                    o10, o11 = cute.arch.fma_packed_f32x2(eg1_2, (i10, i11), (a10, a11))
                    rM_bf[((0, 0, rep), 0), 0, 0] = _cvt_bf16_rn(o00)
                    rM_bf[((1, 0, rep), 0), 0, 0] = _cvt_bf16_rn(o01)
                    rM_bf[((0, 1, rep), 0), 0, 0] = _cvt_bf16_rn(o10)
                    rM_bf[((1, 1, rep), 0), 0, 0] = _cvt_bf16_rn(o11)
                cute.arch.barrier()
                cute.copy(tiled_st64, rO_view0, tDsO1)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.barrier()

                if is_full:
                    if warp_idx == Int32(0):
                        _tma_s2g_3d_at_row(tma_O, mO_tma, sKD, Int32(tok_base), i_hv)
                        with cute.arch.elect_one():
                            cute.arch.cp_async_bulk_commit_group()
                    tma_o_pending = Int32(1)
                else:
                    for it in cutlass.range_constexpr(8):
                        ro_t = Int32(it * 8) + row_t
                        if ro_t < c_len:
                            cute.autovec_copy(cute.local_tile(sKD, (1, 8), (ro_t, col8_t)), r_ld8)
                            tok_o = tok_base + Int64(ro_t)
                            for e in cutlass.range_constexpr(8):
                                mO_flat[tok_o, Int64(i_hv), col8_t * Int32(8) + Int32(e)] = r_ld8[e]

            job = job + grid_x

        if tma_o_pending != Int32(0):
            if warp_idx == Int32(0):
                with cute.arch.elect_one():
                    cute.arch.cp_async_bulk_wait_group(0)

        cute.arch.barrier()
        tmem.free(tmem_ptr)


# ============================================================================
# AOT-Cached Compile Helpers (exported for tools/precompile_kernels.py)
# ============================================================================
@lru_cache(maxsize=32)
def _compile_causal_wy_stage1_sm100(
    Hk: int,
    Hv: int,
    split_qkv: bool,
    save_open_tail: bool,
    a_log_bf16: bool = False,
    dt_bias_bf16: bool = False,
):
    dev = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(dev):
        conv_d = 2 * Hk * _D + Hv * _D
        T = 128
        nc = 2
        cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
        cidx = torch.tensor([[0, 0], [0, 1]], dtype=torch.int32, device=dev)
        trows = torch.zeros((1,), dtype=torch.int64, device=dev)
        y = torch.empty((T, conv_d), dtype=torch.bfloat16, device=dev)
        k_in = torch.empty((T, Hk, _D), dtype=torch.bfloat16, device=dev)
        v_in = torch.empty((T, Hv, _D), dtype=torch.bfloat16, device=dev)
        a = torch.empty((T, Hv), dtype=torch.bfloat16, device=dev)
        b = torch.empty((T, Hv), dtype=torch.bfloat16, device=dev)
        al = torch.empty((Hv,), dtype=torch.bfloat16 if a_log_bf16 else torch.float32, device=dev)
        db = torch.empty((Hv,), dtype=torch.bfloat16 if dt_bias_bf16 else torch.float32, device=dev)
        kn = torch.empty((nc * _C, Hk, _D), dtype=torch.bfloat16, device=dev)
        gcs = torch.empty((nc * Hv, _C), dtype=torch.float32, device=dev)
        w = torch.empty((nc * _C, Hv, _D), dtype=torch.bfloat16, device=dev)
        u = torch.empty((nc * _C, Hv, _D), dtype=torch.bfloat16, device=dev)
        tk = torch.empty((2, Hk, _C, _D), dtype=torch.bfloat16, device=dev)
        tvb = torch.empty((2, Hv, _C, _D), dtype=torch.bfloat16, device=dev)
        tTd = torch.empty((2, Hv, 16, 16), dtype=torch.float32, device=dev)
        tTop32 = torch.empty((2, Hv, 32, 32), dtype=torch.bfloat16, device=dev)
        tnLbot = torch.empty((2, Hv, 32, 32), dtype=torch.bfloat16, device=dev)
        tSch16 = torch.empty((2, Hv, 3, 16, 16), dtype=torch.bfloat16, device=dev)
        tG = torch.empty((2, Hv, _C), dtype=torch.float32, device=dev)
        tB = torch.empty((2, Hv, _C), dtype=torch.float32, device=dev)

        op = CausalWyStage1Sm100(
            Hk=Hk, Hv=Hv, split_qkv=split_qkv, save_open_tail=save_open_tail
        )
        return load_or_compile_cute_aot(
            key_parts=(
                "gdn_causal_wy_stage1_sm100_v5",
                Hk, Hv, split_qkv, save_open_tail, a_log_bf16, dt_bias_bf16,
            ),
            source_files=_AOT_SOURCES,
            compile_options=_gdn_compile_opts(),
            enable_tvm_ffi=True,
            build_fn=lambda: cute.compile(
                op,
                Int32(nc), Int32(64),
                mark_compact_1d(cu, 4), mark_compact_2d(cidx, 4), mark_compact_1d(trows, 8),
                _mark_2d(y, 16), _mark_3d_flat(k_in, 16), _mark_3d_flat(v_in, 16),
                _mark_2d(a, 2), _mark_2d(b, 2), _mark_1d(al, 4), _mark_1d(db, 4),
                _mark_3d_flat(kn, 16), _mark_2d(gcs, 4),
                _mark_3d_tma(w.transpose(1, 2), 16), _mark_3d_tma(u.transpose(1, 2), 16),
                mark_compact_4d(tk, 16), mark_compact_4d(tvb, 16),
                mark_compact_4d(tTd, 16), mark_compact_4d(tTop32, 16),
                mark_compact_4d(tnLbot, 16), mark_compact_5d(tSch16, 16),
                mark_compact_3d(tG, 4), mark_compact_3d(tB, 4),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options=_gdn_compile_opts(),
            ),
        )


@lru_cache(maxsize=64)
def _compile_causal_wy_stage2_sm100(
    Hk: int,
    Hv: int,
    has_e0: bool,
    save_open_tail: bool,
    bv: int = 128,
):
    bv_i = int(bv)
    dev = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(dev):
        nc = 2
        cu = torch.tensor([0, 128], dtype=torch.int32, device=dev)
        co = torch.tensor([0, nc], dtype=torch.int32, device=dev)
        srows = torch.zeros((1,), dtype=torch.int64, device=dev)
        trows = torch.zeros((1,), dtype=torch.int64, device=dev)
        hinit = torch.zeros((1,), dtype=torch.int32, device=dev)
        kn = torch.empty((nc * _C, Hk, _D), dtype=torch.bfloat16, device=dev)
        w = torch.empty((nc * _C, Hv, _D), dtype=torch.bfloat16, device=dev)
        u = torch.empty((nc * _C, Hv, _D), dtype=torch.bfloat16, device=dev)
        h = torch.empty((nc, Hv, _D, _D), dtype=torch.bfloat16, device=dev)
        d = torch.empty((nc * _C, Hv, _D), dtype=torch.bfloat16, device=dev)
        gcs = torch.empty((nc * Hv, _C), dtype=torch.float32, device=dev)
        hpool = torch.empty((2, Hv, _D, _D), dtype=torch.bfloat16, device=dev)
        dbuf = torch.empty((2, Hv, _C, _D), dtype=torch.bfloat16, device=dev)

        op = CausalWyStage2Sm100(
            Hk=Hk, Hv=Hv, has_e0=has_e0, save_open_tail=save_open_tail, bv=bv_i
        )
        return load_or_compile_cute_aot(
            key_parts=(
                "gdn_causal_wy_stage2_sm100_v3",
                Hk, Hv, has_e0, save_open_tail, bv_i,
            ),
            source_files=_AOT_SOURCES,
            compile_options=_gdn_compile_opts(),
            enable_tvm_ffi=True,
            build_fn=lambda: cute.compile(
                op,
                Int32(1),
                mark_compact_1d(cu, 4), mark_compact_1d(co, 4),
                mark_compact_1d(srows, 8), mark_compact_1d(trows, 8), mark_compact_1d(hinit, 4),
                _mark_3d_tma(kn.transpose(1, 2), 16),
                _mark_3d_tma(w.transpose(1, 2), 16),
                _mark_3d_tma(u.transpose(1, 2), 16),
                _mark_4d_h_tma(h.permute(2, 3, 1, 0), 16),
                _mark_3d_tma(d.transpose(1, 2), 16),
                _mark_2d(gcs, 4),
                _make_pitched_e_fake(Hv),
                _make_pitched_e_fake(Hv),
                mark_compact_4d(hpool, 16),
                mark_compact_4d(dbuf, 16),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options=_gdn_compile_opts(),
            ),
        )


@lru_cache(maxsize=32)
def _compile_causal_wy_stage3_sm100(Hk: int, Hv: int, split_qkv: bool):
    dev = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(dev):
        conv_d = 2 * Hk * _D + Hv * _D
        T = 128
        nc = 2
        cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
        cidx = torch.tensor([[0, 0], [0, 1]], dtype=torch.int32, device=dev)
        y = torch.empty((T, conv_d), dtype=torch.bfloat16, device=dev)
        q_in = torch.empty((T, Hk, _D), dtype=torch.bfloat16, device=dev)
        kn = torch.empty((nc * _C, Hk, _D), dtype=torch.bfloat16, device=dev)
        d = torch.empty((nc * _C, Hv, _D), dtype=torch.bfloat16, device=dev)
        h = torch.empty((nc, Hv, _D, _D), dtype=torch.bfloat16, device=dev)
        o = torch.empty((T, Hv, _D), dtype=torch.bfloat16, device=dev)
        gcs = torch.empty((nc * Hv, _C), dtype=torch.float32, device=dev)

        op = CausalWyStage3Sm100(Hk=Hk, Hv=Hv, split_qkv=split_qkv)
        return load_or_compile_cute_aot(
            key_parts=(
                "gdn_causal_wy_stage3_sm100_v5",
                Hk, Hv, split_qkv,
            ),
            source_files=_AOT_SOURCES,
            compile_options=_gdn_compile_opts(),
            enable_tvm_ffi=True,
            build_fn=lambda: cute.compile(
                op,
                Int32(nc), Int32(64),
                mark_compact_1d(cu, 4), mark_compact_2d(cidx, 4),
                _mark_2d(y, 16), _mark_3d_flat(q_in, 16),
                _mark_3d_tma(kn.transpose(1, 2), 16),
                _mark_3d_tma(d.transpose(1, 2), 16),
                _mark_4d_h_tma(h.permute(2, 3, 1, 0), 16),
                _mark_3d_tma(o.transpose(1, 2), 16),
                _mark_3d_flat(o, 16),
                _mark_2d(gcs, 4),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options=_gdn_compile_opts(),
            ),
        )


# ============================================================================
# Cached Dummy Tensors & Chunk Metadata Helpers
# ============================================================================
_DUMMY_CACHE: dict[tuple[int, int, int], dict[str, torch.Tensor]] = {}
_UNIFORM_META_CACHE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_CONST_VEC_CACHE: dict[tuple[int, str, int], torch.Tensor] = {}


def _get_const_vec(kind: str, n: int, dev: torch.device) -> torch.Tensor:
    """Cache small read-only int32/int64 constant vectors to avoid per-call fill/copy launches."""
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if n <= 4096:
        key = (dev_idx, kind, n)
        cached = _CONST_VEC_CACHE.get(key)
        if cached is not None:
            return cached
        if kind == "i64_neg1":
            t = torch.full((n,), -1, dtype=torch.int64, device=dev)
        elif kind == "i64_0":
            t = torch.zeros((n,), dtype=torch.int64, device=dev)
        elif kind == "i32_0":
            t = torch.zeros((n,), dtype=torch.int32, device=dev)
        elif kind == "i32_1":
            t = torch.ones((n,), dtype=torch.int32, device=dev)
        else:
            raise ValueError(f"unknown const vec kind={kind}")
        _CONST_VEC_CACHE[key] = t
        return t
    if kind == "i64_neg1":
        return torch.full((n,), -1, dtype=torch.int64, device=dev)
    if kind == "i64_0":
        return torch.zeros((n,), dtype=torch.int64, device=dev)
    if kind == "i32_0":
        return torch.zeros((n,), dtype=torch.int32, device=dev)
    return torch.ones((n,), dtype=torch.int32, device=dev)


def _get_dummies(Hk: int, Hv: int, dev: torch.device) -> dict[str, torch.Tensor]:
    key = (dev.index if dev.index is not None else torch.cuda.current_device(), Hk, Hv)
    cached = _DUMMY_CACHE.get(key)
    if cached is not None:
        return cached
    conv_d = 2 * Hk * _D + Hv * _D
    d = {
        "y": torch.empty((1, conv_d), dtype=torch.bfloat16, device=dev),
        "q": torch.empty((1, Hk, _D), dtype=torch.bfloat16, device=dev),
        "k": torch.empty((1, Hk, _D), dtype=torch.bfloat16, device=dev),
        "v": torch.empty((1, Hv, _D), dtype=torch.bfloat16, device=dev),
        "e": torch.empty((1, Hv, _D, _D), dtype=torch.float32, device=dev),
        "hpool": torch.empty((1, Hv, _D, _D), dtype=torch.bfloat16, device=dev),
        "tk": torch.empty((1, Hk, _C, _D), dtype=torch.bfloat16, device=dev),
        "tvb": torch.empty((1, Hv, _C, _D), dtype=torch.bfloat16, device=dev),
        "tdb": torch.empty((1, Hv, _C, _D), dtype=torch.bfloat16, device=dev),
        "tTd": torch.empty((1, Hv, 16, 16), dtype=torch.float32, device=dev),
        "tTop32": torch.empty((1, Hv, 32, 32), dtype=torch.bfloat16, device=dev),
        "tnLbot": torch.empty((1, Hv, 32, 32), dtype=torch.bfloat16, device=dev),
        "tSch16": torch.empty((1, Hv, 3, 16, 16), dtype=torch.bfloat16, device=dev),
        "tG": torch.empty((1, Hv, _C), dtype=torch.float32, device=dev),
        "tB": torch.empty((1, Hv, _C), dtype=torch.float32, device=dev),
        "i64_neg1": torch.full((1,), -1, dtype=torch.int64, device=dev),
        "i64_0": torch.zeros((1,), dtype=torch.int64, device=dev),
        "i32_0": torch.zeros((1,), dtype=torch.int32, device=dev),
        "i32_1": torch.ones((1,), dtype=torch.int32, device=dev),
    }
    _DUMMY_CACHE[key] = d
    return d


def _get_single_seq_meta(L: int, dev: torch.device):
    key = (dev.index if dev.index is not None else torch.cuda.current_device(), L)
    cached = _UNIFORM_META_CACHE.get(key)
    if cached is not None:
        return cached
    nc = (L + _C - 1) // _C
    cu = torch.tensor([0, L], dtype=torch.int32, device=dev)
    cidx = torch.stack(
        [
            torch.zeros(nc, dtype=torch.int32, device=dev),
            torch.arange(nc, dtype=torch.int32, device=dev),
        ],
        dim=1,
    ).contiguous()
    co = torch.tensor([0, nc], dtype=torch.int32, device=dev)
    res = (cu, cidx, co)
    if len(_UNIFORM_META_CACHE) < 64:
        _UNIFORM_META_CACHE[key] = res
    return res


def build_varlen_chunk_meta_from_lens(
    lens_host: list[int],
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build ``(cu_i32 [N+1], chunk_indices [nc,2], chunk_offsets [N+1], n_chunks)`` from host lengths.

    Packs ``cu_i32``, ``chunk_offsets``, and ``chunk_indices`` into a single 16-byte-aligned
    ``int32`` H2D transfer with zero GPU synchronization, enabling cross-layer reuse across
    all GDN layers in one prefill step.
    """
    import numpy as np

    n = len(lens_host)
    cu_np = np.empty(n + 1, dtype=np.int32)
    co_np = np.empty(n + 1, dtype=np.int32)
    cu_np[0] = 0
    co_np[0] = 0
    for seq_i, slen in enumerate(lens_host):
        sl = int(slen)
        cu_np[seq_i + 1] = cu_np[seq_i] + sl
        co_np[seq_i + 1] = co_np[seq_i] + ((sl + _C - 1) // _C)
    n_chunks = int(co_np[n])
    n_cu = n + 1
    off_co = (n_cu + 3) // 4 * 4
    if n_chunks > 0:
        counts_np = np.diff(co_np)
        seq_ids_np = np.repeat(np.arange(n, dtype=np.int32), counts_np)
        local_ids_np = np.arange(n_chunks, dtype=np.int32) - np.repeat(co_np[:-1], counts_np)
        cidx_np = np.empty((n_chunks, 2), dtype=np.int32)
        cidx_np[:, 0] = seq_ids_np
        cidx_np[:, 1] = local_ids_np
        off_cidx = off_co + (n_cu + 3) // 4 * 4
        flat_np = np.empty(off_cidx + n_chunks * 2, dtype=np.int32)
        flat_np[:n_cu] = cu_np
        flat_np[off_co : off_co + n_cu] = co_np
        flat_np[off_cidx:] = cidx_np.reshape(-1)
        d_flat = torch.from_numpy(flat_np).to(device=dev, non_blocking=True)
        cu_i32 = d_flat[:n_cu]
        co = d_flat[off_co : off_co + n_cu]
        cidx = d_flat[off_cidx:].view(n_chunks, 2)
    else:
        flat_np = np.empty(off_co + n_cu, dtype=np.int32)
        flat_np[:n_cu] = cu_np
        flat_np[off_co : off_co + n_cu] = co_np
        d_flat = torch.from_numpy(flat_np).to(device=dev, non_blocking=True)
        cu_i32 = d_flat[:n_cu]
        co = d_flat[off_co : off_co + n_cu]
        cidx = torch.empty((0, 2), dtype=torch.int32, device=dev)
    return cu_i32, cidx, co, n_chunks


def _build_varlen_chunk_meta(
    cu_seqlens: torch.Tensor,
    dev: torch.device,
    *,
    lens_host: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build ``(cu_i32, chunk_indices [nc,2], chunk_offsets [N+1], n_chunks)``."""
    cu_i32 = cu_seqlens.to(device=dev, dtype=torch.int32).contiguous()
    if lens_host is None:  # host-sync-ok: fallback metadata sync when caller omits precomputed lens_host
        cu_cpu = cu_i32.cpu().tolist()
        lens_host = [int(cu_cpu[i + 1] - cu_cpu[i]) for i in range(len(cu_cpu) - 1)]
    _, cidx, co, n_chunks = build_varlen_chunk_meta_from_lens(lens_host, dev)
    return cu_i32, cidx, co, n_chunks


# ============================================================================
# Hardware Dispatch & Slab Workspace Helpers
# ============================================================================
def _select_stage2_bv(n_seqs: int, hv: int, device: torch.device) -> int:
    """Select Stage 2 V-split tile (32, 64, or 128) purely from ``(N * Hv)`` vs ``sm_count``."""
    nsm = max(1, int(sm_count(device)))
    ctas_128 = max(1, int(n_seqs)) * int(hv)
    # BV=32 runs 2 CTAs/SM with ns=2 (~104 KB SMEM, 0 spills), so 4*N*Hv <= 2*nsm fits 1 wave.
    if ctas_128 * 4 <= 2 * nsm:
        return 32
    if ctas_128 * 2 <= nsm:
        return 64
    return 128


def _alloc_prefill_workspace(
    max_chunks: int, Hk: int, Hv: int, dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate one reusable chunk-aligned slab workspace ``(kn, gcs, w, u, h, d)``."""
    T_pad = max_chunks * _C
    return (
        torch.empty((T_pad, Hk, _D), dtype=torch.bfloat16, device=dev),
        torch.empty((max_chunks * Hv, _C), dtype=torch.float32, device=dev),
        torch.empty((T_pad, Hv, _D), dtype=torch.bfloat16, device=dev),
        torch.empty((T_pad, Hv, _D), dtype=torch.bfloat16, device=dev),
        torch.empty((max_chunks, Hv, _D, _D), dtype=torch.bfloat16, device=dev),
        torch.empty((T_pad, Hv, _D), dtype=torch.bfloat16, device=dev),
    )


def _plan_packed_slab_groups(
    lens: list[int], max_chunks: int
) -> list[tuple[int, int, int, int]]:
    """Partition packed sequence lengths into chunk-bounded ``(seq_a, seq_b, tok_a, tok_b)`` groups.

    Each group has either ``<= max_chunks`` total chunks across its sequences, or is a
    single sequence exceeding ``max_chunks * 64`` tokens (handled by the ``N == 1`` slabber).
    """
    groups: list[tuple[int, int, int, int]] = []
    g_seq0 = 0
    g_tok0 = 0
    g_chunks = 0
    tok_pos = 0
    for seq_i, slen in enumerate(lens):
        sl = int(slen)
        nc_i = (sl + _C - 1) // _C
        if nc_i > max_chunks:
            if g_seq0 < seq_i:
                groups.append((g_seq0, seq_i, g_tok0, tok_pos))
            groups.append((seq_i, seq_i + 1, tok_pos, tok_pos + sl))
            tok_pos += sl
            g_seq0 = seq_i + 1
            g_tok0 = tok_pos
            g_chunks = 0
        elif g_chunks > 0 and g_chunks + nc_i > max_chunks:
            groups.append((g_seq0, seq_i, g_tok0, tok_pos))
            g_seq0 = seq_i
            g_tok0 = tok_pos
            g_chunks = nc_i
            tok_pos += sl
        else:
            g_chunks += nc_i
            tok_pos += sl
    if g_seq0 < len(lens):
        groups.append((g_seq0, len(lens), g_tok0, tok_pos))
    return groups


# ============================================================================
# Public Launchers
# ============================================================================
def causal_wy_prefill_eligible(
    *,
    device: torch.device,
    dtype: torch.dtype,
    Hk: int,
    Hv: int,
    K: int,
    V: int,
    chunk_size: int,
) -> bool:
    """Return True iff SM100 Causal-WY C=64 prefill/training forward is eligible."""
    return (
        device.type == "cuda"
        and is_sm100(device)
        and dtype == torch.bfloat16
        and chunk_size == _C
        and K == _D
        and V == _D
        and Hk > 0
        and Hv > 0
        and Hv % Hk == 0
    )


def causal_wy_prefill_varlen(
    *,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu_seqlens: torch.Tensor,
    Hk: int,
    Hv: int,
    y: torch.Tensor | None = None,
    q: torch.Tensor | None = None,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    lens_host: list[int] | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
    initial_E: torch.Tensor | None = None,
    out_E: torch.Tensor | None = None,
    state_rows: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    tail_rows: torch.Tensor | None = None,
    tail_state: Any | None = None,
    out: torch.Tensor | None = None,
    slab_L: int | None = _DEFAULT_SLAB_L,
    stage2_bv: int | None = None,
    _workspace: tuple[torch.Tensor, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Execute 3-stage SM100 Causal-WY (C=64) prefill/training forward.

    Supports both fused post-conv ``y [T, 2*Hk*128 + Hv*128]`` (vLLM rollout and
    HF/VeOmni mixed training) and separate ``q, k, v`` (explicit split callers),
    packed varlen ``cu_seqlens``,
    pitched ``entry_state`` pages via ``state_rows``, direct multi-sequence open-tail
    writeback via ``tail_state`` + ``tail_rows``, and memory-bounded ``slab_L``
    streaming with single-workspace reuse on long single or packed sequences (``64K–524K``).
    """
    if stage2_bv is not None and int(stage2_bv) not in (32, 64, 128):
        raise ValueError(f"Unsupported stage2_bv={stage2_bv}; expected 32, 64, or 128")

    split_qkv = y is None
    ref_t = q if split_qkv else y
    assert ref_t is not None
    dev = ref_t.device
    torch.cuda.set_device(dev)

    if split_qkv:
        assert q is not None and k is not None and v is not None
        q_flat = q.reshape(-1, Hk, _D)
        k_flat = k.reshape(-1, Hk, _D)
        v_flat = v.reshape(-1, Hv, _D)
        if not q_flat.is_contiguous():
            q_flat = q_flat.contiguous()
        if not k_flat.is_contiguous():
            k_flat = k_flat.contiguous()
        if not v_flat.is_contiguous():
            v_flat = v_flat.contiguous()
        T = int(q_flat.shape[0])
        y_flat = None
    else:
        y_flat = y.reshape(-1, y.shape[-1])
        if not y_flat.is_contiguous():
            y_flat = y_flat.contiguous()
        T = int(y_flat.shape[0])
        q_flat = k_flat = v_flat = None

    a_flat = a.reshape(T, Hv)
    b_flat = b.reshape(T, Hv)
    if not a_flat.is_contiguous():
        a_flat = a_flat.contiguous()
    if not b_flat.is_contiguous():
        b_flat = b_flat.contiguous()

    al_1d = A_log.detach().reshape(Hv)
    db_1d = dt_bias.detach().reshape(Hv)
    if not al_1d.is_contiguous():
        al_1d = al_1d.contiguous()
    if not db_1d.is_contiguous():
        db_1d = db_1d.contiguous()

    need_copy_out = False
    if out is None:
        out_flat = torch.empty((T, Hv, _D), dtype=torch.bfloat16, device=dev)
        out_ret = out_flat
    else:
        out_ret = out
        out_view = out.reshape(T, Hv, _D)
        if out_view.is_contiguous() and out_view.data_ptr() % 16 == 0:
            out_flat = out_view
        else:
            out_flat = torch.empty((T, Hv, _D), dtype=torch.bfloat16, device=dev)
            need_copy_out = True

    if T == 0:
        return out_ret, out_E

    if state_rows is not None and out_E is None:
        raise ValueError("causal_wy_prefill_varlen requires out_E when state_rows is provided")
    N = int(cu_seqlens.numel()) - 1
    dum = _get_dummies(Hk, Hv, dev)

    # Memory-bounded slabbing for long single sequences (reuses ONE workspace across all slabs)
    if slab_L is not None and N == 1 and T > slab_L and (slab_L % _C == 0):
        if state_rows is not None:
            sr_val = state_rows
            e_out_buf = out_E
        else:
            e_out_buf = out_E if out_E is not None else torch.empty((1, Hv, _D, _D), dtype=torch.float32, device=dev)
            sr_val = dum["i64_0"]

        ws = _workspace if _workspace is not None else _alloc_prefill_workspace(slab_L // _C, Hk, Hv, dev)
        for s0 in range(0, T, slab_L):
            s1 = min(T, s0 + slab_L)
            sl = s1 - s0
            is_first = s0 == 0
            is_last = s1 == T
            cu_s, cidx_s, co_s = _get_single_seq_meta(sl, dev)
            if is_first:
                e_in_s = initial_E
                hinit_s = has_initial_state
            else:
                e_in_s = e_out_buf
                hinit_s = dum["i32_1"]
            causal_wy_prefill_varlen(
                a=a_flat[s0:s1],
                b=b_flat[s0:s1],
                A_log=al_1d,
                dt_bias=db_1d,
                cu_seqlens=cu_s,
                Hk=Hk,
                Hv=Hv,
                y=None if split_qkv else y_flat[s0:s1],
                q=q_flat[s0:s1] if split_qkv else None,
                k=k_flat[s0:s1] if split_qkv else None,
                v=v_flat[s0:s1] if split_qkv else None,
                lens_host=[sl],
                chunk_indices=cidx_s,
                chunk_offsets=co_s,
                initial_E=e_in_s,
                out_E=e_out_buf,
                state_rows=sr_val,
                has_initial_state=hinit_s,
                tail_rows=tail_rows if is_last else None,
                tail_state=tail_state if is_last else None,
                out=out_flat[s0:s1],
                slab_L=None,
                stage2_bv=stage2_bv,
                _workspace=ws,
            )
        if _workspace is None:
            del ws
        if need_copy_out:
            out_ret.reshape(T, Hv, _D).copy_(out_flat)
        return out_ret, e_out_buf

    # Memory-bounded slabbing for packed varlen batches (N > 1, T > slab_L), reusing ONE workspace
    if (  # host-sync-ok: non-capturing memory-bounded slab streaming above slab_L
        slab_L is not None
        and N > 1
        and T > slab_L
        and (slab_L % _C == 0)
        and chunk_indices is None
        and not torch.cuda.is_current_stream_capturing()
    ):
        lens_list = (
            [int(x) for x in lens_host]
            if lens_host is not None
            else [
                int(cu_cpu[i + 1] - cu_cpu[i])
                for cu_cpu in (cu_seqlens.to(device="cpu", dtype=torch.int32).tolist(),)
                for i in range(N)
            ]
        )
        max_chunks = slab_L // _C
        groups = _plan_packed_slab_groups(lens_list, max_chunks)
        if len(groups) > 1 or any((tb - ta) > slab_L for _, _, ta, tb in groups):
            save_tail = tail_state is not None and tail_rows is not None
            if out_E is not None:
                e_out_ret = out_E
            elif state_rows is None and initial_E is None and not save_tail:
                e_out_ret = None
            else:
                e_out_ret = torch.empty((N, Hv, _D, _D), dtype=torch.float32, device=dev)

            ws = _workspace if _workspace is not None else _alloc_prefill_workspace(max_chunks, Hk, Hv, dev)
            e_tmp: torch.Tensor | None = None
            for seq_a, seq_b, tok_a, tok_b in groups:
                n_g = seq_b - seq_a
                lens_g = lens_list[seq_a:seq_b]
                t_g = tok_b - tok_a
                if t_g == 0:
                    for si in range(seq_a, seq_b):
                        row_i = int(state_rows[si].item()) if state_rows is not None else si
                        use_init = (
                            initial_E is not None
                            and row_i >= 0
                            and (has_initial_state is None or int(has_initial_state[si].item()) != 0)
                        )
                        if e_out_ret is not None and row_i >= 0:
                            if use_init:
                                if e_out_ret is not initial_E:
                                    e_out_ret[row_i].copy_(initial_E[row_i])
                            else:
                                e_out_ret[row_i].zero_()
                        if save_tail and tail_rows is not None:
                            trow_i = int(tail_rows[si].item())
                            if trow_i > 0:
                                if use_init:
                                    tail_state.H_pool[trow_i].copy_(initial_E[row_i].to(torch.bfloat16))
                                else:
                                    tail_state.H_pool[trow_i].zero_()
                    continue
                if n_g == 1:
                    cu_g = _get_single_seq_meta(lens_g[0], dev)[0]
                else:
                    cu_vals = [0]
                    for sl in lens_g:
                        cu_vals.append(cu_vals[-1] + sl)
                    cu_g = torch.tensor(cu_vals, dtype=torch.int32, device=dev)
                if state_rows is not None:
                    sr_g = state_rows[seq_a:seq_b]
                    e_in_g = initial_E
                    e_out_g = e_out_ret
                else:
                    sr_g = None
                    e_in_g = initial_E[seq_a:seq_b] if initial_E is not None else None
                    if e_out_ret is not None:
                        e_out_g = e_out_ret[seq_a:seq_b]
                    elif n_g == 1 and t_g > slab_L:
                        if e_tmp is None:
                            e_tmp = torch.empty((1, Hv, _D, _D), dtype=torch.float32, device=dev)
                        e_out_g = e_tmp
                    else:
                        e_out_g = None
                hinit_g = has_initial_state[seq_a:seq_b] if has_initial_state is not None else None
                trows_g = tail_rows[seq_a:seq_b] if save_tail and tail_rows is not None else None
                causal_wy_prefill_varlen(
                    a=a_flat[tok_a:tok_b],
                    b=b_flat[tok_a:tok_b],
                    A_log=al_1d,
                    dt_bias=db_1d,
                    cu_seqlens=cu_g,
                    Hk=Hk,
                    Hv=Hv,
                    y=None if split_qkv else y_flat[tok_a:tok_b],
                    q=q_flat[tok_a:tok_b] if split_qkv else None,
                    k=k_flat[tok_a:tok_b] if split_qkv else None,
                    v=v_flat[tok_a:tok_b] if split_qkv else None,
                    lens_host=lens_g,
                    initial_E=e_in_g,
                    out_E=e_out_g,
                    state_rows=sr_g,
                    has_initial_state=hinit_g,
                    tail_rows=trows_g,
                    tail_state=tail_state if save_tail else None,
                    out=out_flat[tok_a:tok_b],
                    slab_L=slab_L if (n_g == 1 and t_g > slab_L) else None,
                    stage2_bv=stage2_bv,
                    _workspace=ws,
                )
            if _workspace is None:
                del ws
            if need_copy_out:
                out_ret.reshape(T, Hv, _D).copy_(out_flat)
            return out_ret, e_out_ret

    if chunk_indices is not None and chunk_offsets is not None:
        cu_i32 = cu_seqlens.to(device=dev, dtype=torch.int32).contiguous()
        cidx = chunk_indices.to(device=dev, dtype=torch.int32).contiguous()
        co = chunk_offsets.to(device=dev, dtype=torch.int32).contiguous()
        n_chunks = int(cidx.shape[0])
    elif N == 1 and (lens_host is None or lens_host[0] == T):
        cu_i32, cidx, co = _get_single_seq_meta(T, dev)
        n_chunks = int(cidx.shape[0])
    else:
        cu_i32, cidx, co, n_chunks = _build_varlen_chunk_meta(
            cu_seqlens, dev, lens_host=lens_host
        )

    if n_chunks == 0:
        if need_copy_out:
            out_ret.reshape(T, Hv, _D).copy_(out_flat)
        return out_ret, out_E

    save_tail = tail_state is not None and tail_rows is not None

    if state_rows is not None:
        srows = state_rows.to(device=dev, dtype=torch.int64).contiguous()
    elif out_E is not None or initial_E is not None:
        srows = dum["i64_0"] if N == 1 else torch.arange(N, dtype=torch.int64, device=dev)
    else:
        # Caller does not want final state written; pass -1 so Stage 2 skips E store.
        srows = dum["i64_neg1"] if N == 1 else _get_const_vec("i64_neg1", N, dev)

    if save_tail:
        trows = tail_rows.to(device=dev, dtype=torch.int64).contiguous()
    else:
        trows = dum["i64_0"] if N == 1 else _get_const_vec("i64_0", N, dev)

    has_e0 = initial_E is not None
    if has_e0:
        if has_initial_state is not None:
            hinit = has_initial_state.to(device=dev, dtype=torch.int32).contiguous()
        else:
            hinit = dum["i32_1"] if N == 1 else _get_const_vec("i32_1", N, dev)
        e_in = initial_E
    else:
        hinit = dum["i32_0"] if N == 1 else _get_const_vec("i32_0", N, dev)
        e_in = dum["e"]

    if out_E is not None:
        e_out = out_E
    elif state_rows is None and not has_e0 and not save_tail:
        e_out = dum["e"]
    else:
        e_out = torch.empty((N, Hv, _D, _D), dtype=torch.float32, device=dev)

    # Chunk-aligned temporary workspace (100% TMA-friendly for all chunk lengths)
    T_pad = n_chunks * _C
    if _workspace is not None:
        kn_ws, gcs_ws, w_ws, u_ws, h_ws, d_ws = _workspace
        kn = kn_ws[:T_pad]
        gcs = gcs_ws[: n_chunks * Hv]
        w = w_ws[:T_pad]
        u = u_ws[:T_pad]
        h = h_ws[:n_chunks]
        d = d_ws[:T_pad]
    else:
        kn = torch.empty((T_pad, Hk, _D), dtype=torch.bfloat16, device=dev)
        gcs = torch.empty((n_chunks * Hv, _C), dtype=torch.float32, device=dev)
        w = torch.empty((T_pad, Hv, _D), dtype=torch.bfloat16, device=dev)
        u = torch.empty((T_pad, Hv, _D), dtype=torch.bfloat16, device=dev)
        h = None
        d = None

    bv = int(stage2_bv) if stage2_bv is not None else _select_stage2_bv(N, Hv, dev)

    f1 = _compile_causal_wy_stage1_sm100(
        Hk, Hv, split_qkv, save_tail,
        al_1d.dtype == torch.bfloat16,
        db_1d.dtype == torch.bfloat16,
    )
    f2 = _compile_causal_wy_stage2_sm100(Hk, Hv, has_e0, save_tail, bv=bv)
    f3 = _compile_causal_wy_stage3_sm100(Hk, Hv, split_qkv)

    nsm = max(1, sm_count(dev))
    total_jobs = n_chunks * Hk
    g1 = min(total_jobs, nsm * 4)
    g3 = min(total_jobs, nsm * 3)

    tk = tail_state.k_buf if save_tail else dum["tk"]
    tvb = tail_state.vb_buf if save_tail else dum["tvb"]
    tTd = tail_state.T_diag if save_tail else dum["tTd"]
    tTop32 = tail_state.T_top32 if save_tail else dum["tTop32"]
    tnLbot = tail_state.nL_bot if save_tail else dum["tnLbot"]
    tSch16 = tail_state.sch16 if save_tail else dum["tSch16"]
    tG = tail_state.g_buf if save_tail else dum["tG"]
    tB = tail_state.b_buf if save_tail else dum["tB"]
    hpool = tail_state.H_pool if save_tail else dum["hpool"]
    dbuf = tail_state.d_buf if save_tail else dum["tdb"]

    f1(
        int(n_chunks), int(g1),
        cu_i32, cidx, trows,
        dum["y"] if split_qkv else y_flat,
        k_flat if split_qkv else dum["k"],
        v_flat if split_qkv else dum["v"],
        a_flat, b_flat, al_1d, db_1d,
        kn, gcs, w.transpose(1, 2), u.transpose(1, 2),
        tk, tvb, tTd, tTop32, tnLbot, tSch16, tG, tB,
    )

    if h is None or d is None:
        h = torch.empty((n_chunks, Hv, _D, _D), dtype=torch.bfloat16, device=dev)
        d = torch.empty((T_pad, Hv, _D), dtype=torch.bfloat16, device=dev)

    f2(
        int(N),
        cu_i32, co, srows, trows, hinit,
        kn.transpose(1, 2), w.transpose(1, 2), u.transpose(1, 2),
        h.permute(2, 3, 1, 0), d.transpose(1, 2),
        gcs, e_in, e_out, hpool, dbuf,
    )
    del w, u

    f3(
        int(n_chunks), int(g3),
        cu_i32, cidx,
        dum["y"] if split_qkv else y_flat,
        q_flat if split_qkv else dum["q"],
        kn.transpose(1, 2), d.transpose(1, 2),
        h.permute(2, 3, 1, 0), out_flat.transpose(1, 2),
        out_flat, gcs,
    )
    del kn, d, h, gcs

    if need_copy_out:
        out_ret.reshape(T, Hv, _D).copy_(out_flat)
    return out_ret, (e_out if (out_E is not None or state_rows is not None or has_e0 or save_tail) else None)


def causal_wy_prefill_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor,
    lens_host: list[int] | None = None,
    slab_L: int | None = _DEFAULT_SLAB_L,
) -> torch.Tensor:
    """Drop-in SM100 Causal-WY C=64 replacement for ``gdn_native_chunk_synced_fwd``."""
    torch.cuda.set_device(q.device)
    Hk = int(q.shape[-2])
    Hv = int(v.shape[-2])
    out = torch.empty_like(v)
    causal_wy_prefill_varlen(
        a=a, b=b, A_log=A_log, dt_bias=dt_bias,
        cu_seqlens=cu_seqlens, Hk=Hk, Hv=Hv,
        q=q, k=k, v=v, lens_host=lens_host,
        out=out, slab_L=slab_L,
    )
    return out
