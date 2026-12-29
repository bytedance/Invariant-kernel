# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 CuTe persistent fused ungated KKT Gram + 64x64 Schur triangular inverse."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.cpasync as cpasync
import cutlass.cute.nvgpu.tcgen05 as tcgen05
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cute.typing import BFloat16, Float32, Int32, Int64
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as bh
import torch

from ...common import cute_ptx_math as _cute_ptx_math
from ...common import cute_ptx_mem as _cute_ptx_mem
from ...common.arch import sm_count
from ...common.cute_aot_cache import load_or_compile_cute_aot
from ...common.cute_ptx_math import (
    ldmatrix_x2_trans_sync as _ldmatrix_x2_trans,
    ldmatrix_x4_sync as _ldmatrix_x4,
    mma_m16n8k16_bf16 as _mma_m16n8k16_bf16,
    pack_bf16x2 as _pack_bf16x2,
    stmatrix_x2 as _stmatrix_x2,
    stmatrix_x4 as _stmatrix_x4,
)
from ...common.cute_ptx_mem import st_shared_u32 as _st_shared_u32
from . import common
from .common import (
    _DESC_K,
    _gdn_compile_opts,
    _IDESC_KK_64x64,
    _OFFS_K128_64,
    _make_sw128_2d,
    _mark_1d,
    _mark_2d,
    _mark_3d_flat,
    _mark_3d_tma,
    _tcgen05_mma_commit_ptx,
    _tma_g2s_3d_at_row,
    _tma_s2g_3d_at_row,
)


@cute.jit
def _sw128_addr_64(base_addr: Int32, row: Int32, col: Int32) -> Int32:
    """Byte offset in a (64, 64) K_SW128 BF16 SMEM tile (128 B/row, Swizzle<3,3,3>)."""
    return (
        base_addr
        + (row << Int32(7))
        + (((col >> Int32(3)) ^ (row & Int32(7))) << Int32(4))
        + ((col & Int32(7)) << Int32(1))
    )


class CuteKktSolve64Sm100:
    """Persistent SM100 CuTe KKT Gram + 64x64 Schur triangular inverse.

    Persistent 8-CTA/SM (64-col TMEM + 25 KB SMEM) kernel sharing ``K [64, 128]``
    TMA load and ``Gram = K @ K^T [64, 64]`` ``tcgen05`` UMMA across all
    ``REP = H // Hg`` GQA value heads:
    - Zero-LDS ``shuffle_sync`` FP32 16x16 diagonal triangular inversion.
    - Bank-conflict-free ``K_SW128`` ``ldmatrix``/``stmatrix`` + ``mma.sync.m16n8k16.bf16``
      Level-1 & Level-2 Schur merges writing directly in-place into ``sOut`` (zero Step-5 copy;
      upper triangle permanently zeroed once at kernel start).
    - Eliminates ``kkt`` and ``Ai16`` HBM intermediates completely.
    """

    def __init__(self, Hg: int, H: int):
        self.Hg = int(Hg)
        self.H = int(H)
        self.rep = int(H) // int(Hg)

    @cute.jit
    def __call__(
        self,
        n_chunks: Int32,
        grid_x: Int32,
        mK_tma_in: cute.Tensor,     # [T, 128, Hg] BF16
        mA_tma_in: cute.Tensor,     # [T, 64, H] BF16
        mK_flat: cute.Tensor,       # [T, Hg, 128] BF16
        mA_flat: cute.Tensor,       # [T, H, 64] BF16
        mB: cute.Tensor,            # [T, H] BF16
        mCpCu: cute.Tensor,         # [n_part + 1] Int32
        mChunkIdx: cute.Tensor,     # [n_chunks, 2] Int32
        stream,
    ):
        mma_kk_64x64 = bh.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.ONE,
            (64, 64),
        )
        s64x128 = _make_sw128_2d(64, 128)
        s64x64_sw = _make_sw128_2d(64, 64)

        tma_g2s = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_s2g = cpasync.CopyBulkTensorTileS2GOp()
        tma_K, mK_tma = cpasync.make_tiled_tma_atom(tma_g2s, mK_tma_in, s64x128, (64, 128))
        tma_A, mA_tma = cpasync.make_tiled_tma_atom(tma_s2g, mA_tma_in, s64x64_sw, (64, 64))
        tx_k = cute.size_in_bytes(BFloat16, s64x128)

        @cute.struct
        class SharedStorage:
            mbar_k: cute.struct.Align[cute.struct.MemRange[Int64, 1], 8]
            mbar_tc: cute.struct.Align[cute.struct.MemRange[Int64, 1], 8]
            tmem_addr: cute.struct.Align[cute.struct.MemRange[Int32, 1], 16]
            sZero: cute.struct.Align[cute.struct.MemRange[Int32, 1], 16]
            sB: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
            # 16 KB buffer: sK [64, 128] BF16 -> overlaid with sA16_f32 (4352 B) + sWork [64,64] SW128 (8192 B)
            sK: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(s64x128)], 1024]
            # 8 KB K_SW128 output tile (zero bank conflicts for ldmatrix/stmatrix + direct TMA S2G)
            sOut: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(s64x64_sw)], 1024]

        assert SharedStorage.size_in_bytes() <= 27 * 1024, (
            f"CuteKktSolve64Sm100 SMEM {SharedStorage.size_in_bytes()} B exceeds 27 KB target"
        )
        self.shared_storage = SharedStorage

        self.kernel(
            n_chunks,
            grid_x,
            mK_tma,
            mA_tma,
            mK_flat,
            mA_flat,
            mB,
            mCpCu,
            mChunkIdx,
            tma_K,
            tma_A,
            mma_kk_64x64,
            s64x128,
            s64x64_sw,
            tx_k,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(128, 1, 1),
            cluster=(1, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=8,
        )

    @cute.kernel
    def kernel(
        self,
        n_chunks: Int32,
        grid_x: Int32,
        mK_tma: cute.Tensor,
        mA_tma: cute.Tensor,
        mK_flat: cute.Tensor,
        mA_flat: cute.Tensor,
        mB: cute.Tensor,
        mCpCu: cute.Tensor,
        mChunkIdx: cute.Tensor,
        tma_K,
        tma_A,
        mma_kk_64x64: cute.TiledMma,
        s64x128: cute.ComposedLayout,
        s64x64_sw: cute.ComposedLayout,
        tx_k: cutlass.Constexpr[int],
    ):
        bid, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = tidx & Int32(31)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        mb_k = storage.mbar_k.data_ptr()
        mb_tc = storage.mbar_tc.data_ptr()
        if tidx == Int32(0):
            cute.arch.mbarrier_init(mb_k, 1)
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

        tmem.allocate(64)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)
        tmem.relinquish_alloc_permit()

        sB = storage.sB.get_tensor(cute.make_layout((64,)))
        sK = storage.sK.get_tensor(s64x128.outer, swizzle=s64x128.inner)
        sOut = storage.sOut.get_tensor(s64x64_sw.outer, swizzle=s64x64_sw.inner)

        # Overlay inside 16 KB sK:
        # [0 .. 4352 B):     sA16_f32 [4, 16, 17] FP32 (padded stride 17 for 0-conflict load)
        # [5120 .. 13312 B): sWork [64, 64] BF16 K_SW128 (1024-aligned):
        #   - sL32:    rows [0..31],  cols [0..31]
        #   - sT32:    rows [32..63], cols [0..31]
        #   - sL16[0]: rows [0..15],  cols [32..47]
        #   - sL16[1]: rows [16..31], cols [32..47]
        f_base = cute.recast_ptr(storage.sK.data_ptr(), dtype=Float32)
        sA16 = cute.make_tensor(f_base, cute.make_layout((4, 16, 17), stride=(272, 17, 1)))

        tmem_base = storage.tmem_addr.get_tensor(cute.make_layout((1,)))[Int32(0)]
        p_K = storage.sK.data_ptr().toint()
        p_work = p_K + Int32(5120)
        p_out = storage.sOut.data_ptr().toint()
        p_tc = mb_tc.toint()
        p_z = storage.sZero.data_ptr().toint()

        # Zero entire sOut ONCE before persistent loop; upper triangle remains 0 forever.
        for z_i in cutlass.range_constexpr(16):
            _st_shared_u32(p_out + (tidx * Int32(64) + Int32(z_i * 4)), Int32(0))
        cute.arch.barrier()

        thr_64x64 = mma_kk_64x64.get_slice(0)
        t64x64_lay = thr_64x64.make_fragment_C(thr_64x64.partition_shape_C((64, 64))).layout
        tG_sub = cute.make_tensor(tmem_ptr, t64x64_lay)[(None, None), 0, 0]
        ld_64_atom = cute.make_copy_atom(
            tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(8)), Float32
        )
        tiled_ld_64 = tcgen05.make_tmem_copy(ld_64_atom, tG_sub)
        thr_ld_64 = tiled_ld_64.get_slice(tidx)
        tGs_ld = thr_ld_64.partition_S(tG_sub)
        c_id_64 = thr_64x64.partition_C(cute.make_identity_tensor((64, 64)))[(None, None), 0, 0]
        rG = cute.make_rmem_tensor(thr_ld_64.partition_D(c_id_64).shape, Float32)
        rCol = cute.make_rmem_tensor((16,), Float32)

        gid = lane_idx >> Int32(2)         # 0..7
        tid4 = lane_idx & Int32(3)         # 0..3
        c_base = tid4 * Int32(2)           # 0, 2, 4, 6
        row0 = warp_idx * Int32(16) + gid
        row1 = row0 + Int32(8)
        row0_loc = gid
        row1_loc = gid + Int32(8)
        j16 = lane_idx & Int32(15)
        w16 = warp_idx * Int32(16)

        wr = warp_idx >> Int32(1)          # 0 or 1
        wc = warp_idx & Int32(1)           # 0 or 1
        nh = wc * Int32(8)                 # 0 or 8
        r0_4 = wr * Int32(16)              # 0 or 16
        c0_4 = wc * Int32(16)              # 0 or 16
        c1_4 = c0_4 + Int32(8)             # 8 or 24
        q_off = wr * Int32(32)             # 0 or 32

        # Precomputed ldmatrix.x4 / stmatrix.x4 and ldmatrix.x2 / stmatrix.x2 per-lane coords
        sub4 = lane_idx >> Int32(3)                    # 0..3
        ld4_dr = (lane_idx & Int32(7)) + ((sub4 & Int32(1)) << Int32(3))  # 0..15
        ld4_dc = (sub4 >> Int32(1)) << Int32(3)        # 0 or 8
        ld2_dr = lane_idx & Int32(15)                  # 0..15

        # Constant SMEM byte addresses for Steps 3a, 3b, 4a, 4b (zero loop addr math!)
        addr_3a_A = _sw128_addr_64(p_out, q_off + Int32(16) + ld4_dr, q_off + Int32(16) + ld4_dc)
        addr_3a_B = _sw128_addr_64(p_work, r0_4 + ld2_dr, Int32(32) + nh)
        addr_3a_D = _sw128_addr_64(p_work, Int32(32) + r0_4 + ld2_dr, nh)

        addr_3b_A = _sw128_addr_64(p_work, Int32(32) + r0_4 + ld4_dr, ld4_dc)
        addr_3b_B = _sw128_addr_64(p_out, q_off + ld2_dr, q_off + nh)
        addr_3b_D = _sw128_addr_64(p_out, q_off + Int32(16) + ld2_dr, q_off + nh)

        addr_4a_A2 = _sw128_addr_64(p_out, Int32(32) + ld4_dr, Int32(32) + ld4_dc)
        addr_4a_L1 = _sw128_addr_64(p_out, Int32(48) + ld4_dr, Int32(32) + ld4_dc)
        addr_4a_A3 = _sw128_addr_64(p_out, Int32(48) + ld4_dr, Int32(48) + ld4_dc)
        addr_4a_B00 = _sw128_addr_64(p_work, ld2_dr, c0_4)
        addr_4a_B01 = _sw128_addr_64(p_work, ld2_dr, c1_4)
        addr_4a_B10 = _sw128_addr_64(p_work, Int32(16) + ld2_dr, c0_4)
        addr_4a_B11 = _sw128_addr_64(p_work, Int32(16) + ld2_dr, c1_4)
        addr_4a_D = _sw128_addr_64(p_work, Int32(32) + r0_4 + ld4_dr, c0_4 + ld4_dc)

        addr_4b_T0 = _sw128_addr_64(p_work, Int32(32) + r0_4 + ld4_dr, ld4_dc)
        addr_4b_T1 = _sw128_addr_64(p_work, Int32(32) + r0_4 + ld4_dr, Int32(16) + ld4_dc)
        addr_4b_A0_0 = _sw128_addr_64(p_out, ld2_dr, Int32(0))
        addr_4b_A0_1 = _sw128_addr_64(p_out, ld2_dr, Int32(8))
        addr_4b_L0_0 = _sw128_addr_64(p_out, Int32(16) + ld2_dr, Int32(0))
        addr_4b_L0_1 = _sw128_addr_64(p_out, Int32(16) + ld2_dr, Int32(8))
        addr_4b_A1_0 = _sw128_addr_64(p_out, Int32(16) + ld2_dr, Int32(16))
        addr_4b_A1_1 = _sw128_addr_64(p_out, Int32(16) + ld2_dr, Int32(24))
        addr_4b_D = _sw128_addr_64(p_out, Int32(32) + r0_4 + ld4_dr, c0_4 + ld4_dc)

        total_jobs = n_chunks * Int32(self.Hg)
        ph_k = Int32(0)
        ph_tc = Int32(0)
        tma_issued = Int32(0)

        job = bid
        while job < total_jobs:
            i_c = job // Int32(self.Hg)
            i_hg = job - i_c * Int32(self.Hg)

            i_p = mChunkIdx[i_c, Int32(0)]
            i_t = mChunkIdx[i_c, Int32(1)]
            bos = mCpCu[i_p]
            eos = mCpCu[i_p + Int32(1)]
            c0 = bos + i_t * Int32(64)

            if c0 < eos:
                is_full = c0 + Int32(64) <= eos
                if is_full:
                    if warp_idx == Int32(0):
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(mb_k, tx_k)
                        _tma_g2s_3d_at_row(tma_K, mK_tma, sK, c0, i_hg, mb_k, True)
                    cute.arch.mbarrier_wait(mb_k, ph_k)
                    ph_k = ph_k ^ Int32(1)
                else:
                    r_k = tidx >> Int32(1)
                    c_k0 = (tidx & Int32(1)) * Int32(64)
                    tok_k = Int64(c0) + Int64(r_k)
                    if tok_k < Int64(eos):
                        for j in cutlass.range(0, 64, unroll=1):
                            col = c_k0 + j
                            sK[r_k, col] = mK_flat[tok_k, Int64(i_hg), col]
                    else:
                        for j in cutlass.range(0, 64, unroll=1):
                            col = c_k0 + j
                            sK[r_k, col] = BFloat16(0.0)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.barrier()

                # Compute Gram = K @ K^T [64, 64] FP32 ONCE in TMEM cols [0..63]
                if warp_idx == Int32(0):
                    _tcgen05_mma_commit_ptx(
                        tmem_base,
                        p_K,
                        p_K,
                        p_tc,
                        p_z,
                        _IDESC_KK_64x64,
                        _DESC_K,
                        _DESC_K,
                        _OFFS_K128_64,
                        _OFFS_K128_64,
                        True,
                    )
                cute.arch.mbarrier_wait(mb_tc, ph_tc)
                ph_tc = ph_tc ^ Int32(1)

                for r_rep in cutlass.range(0, self.rep, unroll=1):
                    i_hv = i_hg * Int32(self.rep) + r_rep

                    # 1. Load beta[0..63] + TMEM Gram -> scatter L to sA16_f32 & sWork (BF16x2!)
                    if tidx < Int32(64):
                        tok_b = Int64(c0) + Int64(tidx)
                        if tok_b < Int64(eos):
                            sB[tidx] = Float32(mB[tok_b, Int64(i_hv)])
                        else:
                            sB[tidx] = Float32(0.0)
                    cute.copy(thr_ld_64, tGs_ld, rG)
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.barrier()

                    b0_pair = (sB[row0], sB[row0])
                    b1_pair = (sB[row1], sB[row1])
                    nb0_pair = (-b0_pair[0], -b0_pair[1])
                    nb1_pair = (-b1_pair[0], -b1_pair[1])

                    for rep in cutlass.range_constexpr(8):
                        col_blk = rep >> 1
                        col0 = c_base + Int32(rep * 8)
                        col1 = col0 + Int32(1)
                        col_loc0 = col0 & Int32(15)
                        col_loc1 = col_loc0 + Int32(1)
                        g00 = rG[((0, 0, rep), 0), 0, 0]
                        g01 = rG[((1, 0, rep), 0), 0, 0]
                        g10 = rG[((0, 1, rep), 0), 0, 0]
                        g11 = rG[((1, 1, rep), 0), 0, 0]

                        if warp_idx == Int32(col_blk):
                            v00, v01 = cute.arch.mul_packed_f32x2((g00, g01), b0_pair)
                            v10, v11 = cute.arch.mul_packed_f32x2((g10, g11), b1_pair)
                            sA16[warp_idx, row0_loc, col_loc0] = (
                                v00
                                if (row0 > col0)
                                else (Float32(1.0) if (row0 == col0) else Float32(0.0))
                            )
                            sA16[warp_idx, row0_loc, col_loc1] = (
                                v01
                                if (row0 > col1)
                                else (Float32(1.0) if (row0 == col1) else Float32(0.0))
                            )
                            sA16[warp_idx, row1_loc, col_loc0] = (
                                v10
                                if (row1 > col0)
                                else (Float32(1.0) if (row1 == col0) else Float32(0.0))
                            )
                            sA16[warp_idx, row1_loc, col_loc1] = (
                                v11
                                if (row1 > col1)
                                else (Float32(1.0) if (row1 == col1) else Float32(0.0))
                            )
                        elif cutlass.const_expr(col_blk == 0):
                            nv00, nv01 = cute.arch.mul_packed_f32x2((g00, g01), nb0_pair)
                            nv10, nv11 = cute.arch.mul_packed_f32x2((g10, g11), nb1_pair)
                            p0 = _pack_bf16x2(nv00, nv01)
                            p1 = _pack_bf16x2(nv10, nv11)
                            if warp_idx == Int32(1):
                                _st_shared_u32(
                                    _sw128_addr_64(p_work, row0_loc, Int32(32) + col_loc0), p0
                                )
                                _st_shared_u32(
                                    _sw128_addr_64(p_work, row1_loc, Int32(32) + col_loc0), p1
                                )
                            else:
                                _st_shared_u32(_sw128_addr_64(p_work, row0 - Int32(32), col0), p0)
                                _st_shared_u32(_sw128_addr_64(p_work, row1 - Int32(32), col0), p1)
                        elif cutlass.const_expr(col_blk == 1):
                            if warp_idx >= Int32(2):
                                nv00, nv01 = cute.arch.mul_packed_f32x2((g00, g01), nb0_pair)
                                nv10, nv11 = cute.arch.mul_packed_f32x2((g10, g11), nb1_pair)
                                _st_shared_u32(
                                    _sw128_addr_64(p_work, row0 - Int32(32), col0),
                                    _pack_bf16x2(nv00, nv01),
                                )
                                _st_shared_u32(
                                    _sw128_addr_64(p_work, row1 - Int32(32), col0),
                                    _pack_bf16x2(nv10, nv11),
                                )
                        elif cutlass.const_expr(col_blk == 2):
                            if warp_idx == Int32(3):
                                nv00, nv01 = cute.arch.mul_packed_f32x2((g00, g01), nb0_pair)
                                nv10, nv11 = cute.arch.mul_packed_f32x2((g10, g11), nb1_pair)
                                _st_shared_u32(
                                    _sw128_addr_64(
                                        p_work, Int32(16) + row0_loc, Int32(32) + col_loc0
                                    ),
                                    _pack_bf16x2(nv00, nv01),
                                )
                                _st_shared_u32(
                                    _sw128_addr_64(
                                        p_work, Int32(16) + row1_loc, Int32(32) + col_loc0
                                    ),
                                    _pack_bf16x2(nv10, nv11),
                                )

                    # Wait for previous TMA S2G read of sOut before Step 2 writes diagonal blocks
                    if tma_issued != Int32(0):
                        if warp_idx == Int32(0):
                            with cute.arch.elect_one():
                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                        tma_issued = Int32(0)
                    cute.arch.barrier()

                    # 2. Invert 4 diagonal 16x16 blocks in FP32 with 0-LDS shuffle_sync -> sOut!
                    for i in cutlass.range_constexpr(16):
                        rCol[i] = sA16[warp_idx, i, j16]
                    for i in cutlass.range_constexpr(1, 16):
                        orig_i = rCol[i]
                        acc = Float32(0.0)
                        for k in cutlass.range_constexpr(i):
                            aik = cute.arch.shuffle_sync(orig_i, Int32(k))
                            acc = acc - aik * rCol[k]
                        if j16 < Int32(i):
                            rCol[i] = acc

                    # Write diagonal 16x16 block directly into sOut as packed BF16x2 (8 STS.32/warp!)
                    # Half-warp 0 (even lanes 0,2..14) writes rows 0..7; half-warp 1 writes rows 8..15.
                    is_even_lane = (lane_idx & Int32(1)) == Int32(0)
                    if lane_idx < Int32(16):
                        for i in cutlass.range_constexpr(8):
                            v_lo = rCol[i]
                            v_hi = cute.arch.shuffle_sync_bfly(v_lo, offset=1)
                            if is_even_lane:
                                _st_shared_u32(
                                    _sw128_addr_64(p_out, w16 + Int32(i), w16 + j16),
                                    _pack_bf16x2(v_lo, v_hi),
                                )
                    else:
                        for i in cutlass.range_constexpr(8, 16):
                            v_lo = rCol[i]
                            v_hi = cute.arch.shuffle_sync_bfly(v_lo, offset=1)
                            if is_even_lane:
                                _st_shared_u32(
                                    _sw128_addr_64(p_out, w16 + Int32(i), w16 + j16),
                                    _pack_bf16x2(v_lo, v_hi),
                                )
                    cute.arch.barrier()

                    # 3a. Level-1 Schur: T16[wr] = A_hi @ (-L16[wr]) -> sWork[32 + wr*16, 0..15]
                    a0, a1, a2, a3 = _ldmatrix_x4(addr_3a_A)
                    b0, b1 = _ldmatrix_x2_trans(addr_3a_B)
                    d0, d1, d2, d3 = _mma_m16n8k16_bf16(
                        a0, a1, a2, a3, b0, b1,
                        Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0),
                    )
                    _stmatrix_x2(addr_3a_D, _pack_bf16x2(d0, d1), _pack_bf16x2(d2, d3))
                    cute.arch.barrier()

                    # 3b. Level-1 Schur: A_off16[wr] = T16[wr] @ A_lo -> directly into sOut!
                    a0, a1, a2, a3 = _ldmatrix_x4(addr_3b_A)
                    b0, b1 = _ldmatrix_x2_trans(addr_3b_B)
                    d0, d1, d2, d3 = _mma_m16n8k16_bf16(
                        a0, a1, a2, a3, b0, b1,
                        Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0),
                    )
                    _stmatrix_x2(addr_3b_D, _pack_bf16x2(d0, d1), _pack_bf16x2(d2, d3))
                    cute.arch.barrier()

                    # 4a. Level-2 Schur: T32 = A32_1 @ (-L32_10) -> sWork[32..63, 0..31]
                    d00 = Float32(0.0)
                    d01 = Float32(0.0)
                    d02 = Float32(0.0)
                    d03 = Float32(0.0)
                    d10 = Float32(0.0)
                    d11 = Float32(0.0)
                    d12 = Float32(0.0)
                    d13 = Float32(0.0)
                    if wr == Int32(0):
                        a0, a1, a2, a3 = _ldmatrix_x4(addr_4a_A2)
                        b0, b1 = _ldmatrix_x2_trans(addr_4a_B00)
                        d00, d01, d02, d03 = _mma_m16n8k16_bf16(
                            a0, a1, a2, a3, b0, b1, d00, d01, d02, d03
                        )
                        b0, b1 = _ldmatrix_x2_trans(addr_4a_B01)
                        d10, d11, d12, d13 = _mma_m16n8k16_bf16(
                            a0, a1, a2, a3, b0, b1, d10, d11, d12, d13
                        )
                    else:
                        a0, a1, a2, a3 = _ldmatrix_x4(addr_4a_L1)
                        b0, b1 = _ldmatrix_x2_trans(addr_4a_B00)
                        d00, d01, d02, d03 = _mma_m16n8k16_bf16(
                            a0, a1, a2, a3, b0, b1, d00, d01, d02, d03
                        )
                        b0, b1 = _ldmatrix_x2_trans(addr_4a_B01)
                        d10, d11, d12, d13 = _mma_m16n8k16_bf16(
                            a0, a1, a2, a3, b0, b1, d10, d11, d12, d13
                        )
                        a0, a1, a2, a3 = _ldmatrix_x4(addr_4a_A3)
                        b0, b1 = _ldmatrix_x2_trans(addr_4a_B10)
                        d00, d01, d02, d03 = _mma_m16n8k16_bf16(
                            a0, a1, a2, a3, b0, b1, d00, d01, d02, d03
                        )
                        b0, b1 = _ldmatrix_x2_trans(addr_4a_B11)
                        d10, d11, d12, d13 = _mma_m16n8k16_bf16(
                            a0, a1, a2, a3, b0, b1, d10, d11, d12, d13
                        )
                    _stmatrix_x4(
                        addr_4a_D,
                        _pack_bf16x2(d00, d01),
                        _pack_bf16x2(d02, d03),
                        _pack_bf16x2(d10, d11),
                        _pack_bf16x2(d12, d13),
                    )
                    cute.arch.barrier()

                    # 4b. Level-2 Schur: A32_10 = T32 @ A32_0 -> directly into sOut[32..63, 0..31]!
                    d00 = Float32(0.0)
                    d01 = Float32(0.0)
                    d02 = Float32(0.0)
                    d03 = Float32(0.0)
                    d10 = Float32(0.0)
                    d11 = Float32(0.0)
                    d12 = Float32(0.0)
                    d13 = Float32(0.0)
                    if wc == Int32(0):
                        a0, a1, a2, a3 = _ldmatrix_x4(addr_4b_T0)
                        b0, b1 = _ldmatrix_x2_trans(addr_4b_A0_0)
                        d00, d01, d02, d03 = _mma_m16n8k16_bf16(
                            a0, a1, a2, a3, b0, b1, d00, d01, d02, d03
                        )
                        b0, b1 = _ldmatrix_x2_trans(addr_4b_A0_1)
                        d10, d11, d12, d13 = _mma_m16n8k16_bf16(
                            a0, a1, a2, a3, b0, b1, d10, d11, d12, d13
                        )
                        a0, a1, a2, a3 = _ldmatrix_x4(addr_4b_T1)
                        b0, b1 = _ldmatrix_x2_trans(addr_4b_L0_0)
                        d00, d01, d02, d03 = _mma_m16n8k16_bf16(
                            a0, a1, a2, a3, b0, b1, d00, d01, d02, d03
                        )
                        b0, b1 = _ldmatrix_x2_trans(addr_4b_L0_1)
                        d10, d11, d12, d13 = _mma_m16n8k16_bf16(
                            a0, a1, a2, a3, b0, b1, d10, d11, d12, d13
                        )
                    else:
                        a0, a1, a2, a3 = _ldmatrix_x4(addr_4b_T1)
                        b0, b1 = _ldmatrix_x2_trans(addr_4b_A1_0)
                        d00, d01, d02, d03 = _mma_m16n8k16_bf16(
                            a0, a1, a2, a3, b0, b1, d00, d01, d02, d03
                        )
                        b0, b1 = _ldmatrix_x2_trans(addr_4b_A1_1)
                        d10, d11, d12, d13 = _mma_m16n8k16_bf16(
                            a0, a1, a2, a3, b0, b1, d10, d11, d12, d13
                        )
                    _stmatrix_x4(
                        addr_4b_D,
                        _pack_bf16x2(d00, d01),
                        _pack_bf16x2(d02, d03),
                        _pack_bf16x2(d10, d11),
                        _pack_bf16x2(d12, d13),
                    )
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.barrier()

                    if is_full:
                        if warp_idx == Int32(0):
                            _tma_s2g_3d_at_row(tma_A, mA_tma, sOut, c0, i_hv)
                            with cute.arch.elect_one():
                                cute.arch.cp_async_bulk_commit_group()
                        tma_issued = Int32(1)
                    else:
                        r_a = tidx >> Int32(1)
                        c_a0 = (tidx & Int32(1)) * Int32(32)
                        tok_a = Int64(c0) + Int64(r_a)
                        if tok_a < Int64(eos):
                            for j in cutlass.range(0, 32, unroll=1):
                                col = c_a0 + j
                                mA_flat[tok_a, Int64(i_hv), col] = sOut[r_a, col]
                        cute.arch.barrier()

            job = job + grid_x

        if tma_issued != Int32(0):
            if warp_idx == Int32(0):
                with cute.arch.elect_one():
                    cute.arch.cp_async_bulk_wait_group(0)

        cute.arch.barrier()
        tmem.free(tmem_ptr)


@lru_cache(maxsize=8)
def _compile_cute_kkt_solve_64(Hg: int, H: int):
    compile_opts = _gdn_compile_opts()

    def _build():
        dev = torch.device("cuda", torch.cuda.current_device())
        k = torch.empty((128, Hg, 128), dtype=torch.bfloat16, device=dev)
        a = torch.empty((128, H, 64), dtype=torch.bfloat16, device=dev)
        b = torch.empty((128, H), dtype=torch.bfloat16, device=dev)
        cu = torch.zeros((3,), dtype=torch.int32, device=dev)
        cidx = torch.zeros((2, 2), dtype=torch.int32, device=dev)

        op = CuteKktSolve64Sm100(Hg=Hg, H=H)
        return cute.compile(
            op,
            Int32(2),
            Int32(32),
            _mark_3d_tma(k.transpose(1, 2), 16),
            _mark_3d_tma(a.transpose(1, 2), 16),
            _mark_3d_flat(k, 16),
            _mark_3d_flat(a, 16),
            _mark_2d(b, 2),
            _mark_1d(cu, 4),
            _mark_2d(cidx, 4),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=compile_opts,
        )

    return load_or_compile_cute_aot(
        key_parts=("gdn_cute_kkt_solve_64_sm100_v3", Hg, H),
        source_files=(
            Path(__file__).resolve(),
            Path(common.__file__).resolve(),
            Path(_cute_ptx_math.__file__).resolve(),
            Path(_cute_ptx_mem.__file__).resolve(),
        ),
        compile_options=compile_opts,
        enable_tvm_ffi=True,
        build_fn=_build,
    )


def cute_kkt_solve_64_sm100(
    kn: torch.Tensor,
    beta_bf16: torch.Tensor,
    cp_cu: torch.Tensor,
    chunk_indices: torch.Tensor,
    A_r: torch.Tensor,
    *,
    n_chunks: int,
    Hg: int,
    H: int,
) -> None:
    """Launch SM100 CuTe persistent fused ungated KKT + 64x64 Schur triangular inverse."""
    if n_chunks <= 0:
        return
    torch.cuda.set_device(kn.device)
    k3 = kn.view(-1, Hg, 128)
    a3 = A_r.view(-1, H, 64)
    b2 = beta_bf16.view(-1, H)
    total_jobs = int(n_chunks) * int(Hg)
    grid_x = min(total_jobs, max(1, sm_count(kn.device)) * 8)
    fn = _compile_cute_kkt_solve_64(Hg, H)
    fn(
        int(n_chunks),
        int(grid_x),
        k3.transpose(1, 2),
        a3.transpose(1, 2),
        k3,
        a3,
        b2,
        cp_cu,
        chunk_indices,
    )
