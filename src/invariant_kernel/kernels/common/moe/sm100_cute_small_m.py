# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 CuTe DSL small-M swapped-AB persistent tcgen05 SwiGLU MoE kernels.

Preserves exact 0-ULP bitwise parity with QuACK SM100 grouped GEMM + SwiGLU
(``sm100_swiglu_moe_forward_with_state``) across all small-M regimes (``M < quack_cutoff``)
while matching or beating TRTLLM-Gen BF16 MoE on B200:

- Swapped-AB ``tcgen05.CtaGroup.ONE`` (``W @ X^T``) with narrow token-tile widths
  ``BN in (8, 16, 64)``, ``BK = 128``, and canonical unshuffled ``[E, 2I, H]`` /
  ``[E, H, I]`` BF16 weights.
- Exact QuACK inline-PTX SwiGLU epilogue (``mul.rn`` -> ``ex2.approx.ftz`` ->
  ``add.rn`` -> ``rcp.approx.ftz`` -> ``mul.rn`` -> ``cvt.rn.bf16.f32``).
- 1-CTA SMEM counting sort for tiny/decode batches (``num_slots <= 2048``) and
  PDL-chained multi-CTA histogram/scan/scatter + token-level X gather for
  intermediate batches (``BN = 64``).
- 128-bit vectorized SMEM-staged W2 scatter into ``routed[M, K, H]``.
- Zero environment switches (docs/implementation/knobs.md): dispatch purely from SM capability
  and runtime tensor geometry; compiled cubins are cached on local NVMe via
  ``load_or_compile_cute_aot(..., enable_tvm_ffi=True)``.
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import torch
import triton
import triton.language as tl

from ..arch import is_sm100, sm_count
from ..cute_aot_cache import load_or_compile_cute_aot
from .triton_sort import _fwd_keyed_add

try:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Boolean, Float32, Int32, Int64, const_expr
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op
    from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
    import cutlass.pipeline as pipeline
    from cutlass.utils import LayoutEnum
    import cutlass.utils.blackwell_helpers as sm100_utils
    from quack import copy_utils
    from quack.compile_utils import make_fake_stream, make_fake_tensor
    from quack.pipeline import PipelineTmaUmma, PipelineUmmaAsync

    from .. import cute_ptx_math as _ptx_math
    from ..cute_ptx_math import _add_rn, _cvt_bf16_rn, _ex2_ftz, _mul_rn

    _HAS_CUTE_SMALL_M = True
    _SOURCE_FILES: tuple[Path, ...] = (
        Path(__file__).resolve(),
        Path(_ptx_math.__file__).resolve(),
    )
except Exception:
    _HAS_CUTE_SMALL_M = False
    _SOURCE_FILES = (Path(__file__).resolve(),)

_EVICT_FIRST = 0x12F0000000000000
_EVICT_LAST = 0x14F0000000000000
_COMPILE_LOCK = threading.Lock()
_KERNEL_CACHE: dict[tuple[Any, ...], Any] = {}


# ---------------------------------------------------------------------------
# Triton PDL-chained sort & token-level gather helpers (mid-M / BN=64 path)
# ---------------------------------------------------------------------------


@triton.jit
def _sort_hist_pdl_kernel(
    ids_ptr,
    tile_counts_ptr,
    num_slots,
    E: tl.constexpr,
    SLOTS_PER_TILE: tl.constexpr,
    E_BINS: tl.constexpr,
    EXPERT_OFFSET: tl.constexpr = 0,
):
    tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * SLOTS_PER_TILE + tl.arange(0, SLOTS_PER_TILE).to(tl.int64)
    mask = offs < num_slots
    eids = tl.load(ids_ptr + offs, mask=mask, other=-1) - EXPERT_OFFSET
    valid = mask & (eids >= 0) & (eids < E)
    binned = tl.where(valid, eids, E)
    hist = tl.histogram(binned, E_BINS)
    e_offs = tl.arange(0, E_BINS).to(tl.int64)
    tl.store(tile_counts_ptr + pid * E + e_offs, hist, mask=e_offs < E)
    tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _tile_sort_scan_pdl_kernel(
    tile_counts_ptr,
    expert_counts_ptr,
    expert_tile_starts_ptr,
    num_tiles_ptr,
    n_tiles,
    E: tl.constexpr,
    E_POW2: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BN: tl.constexpr,
):
    tl.extra.cuda.gdc_wait()
    e_offs = tl.arange(0, E_POW2).to(tl.int64)
    e_mask = e_offs < E
    t_offs = tl.arange(0, BLOCK_T).to(tl.int64)
    running = tl.zeros([E_POW2], dtype=tl.int32)
    for t0 in range(0, n_tiles, BLOCK_T):
        ts = t0 + t_offs
        mask = (ts[:, None] < n_tiles) & e_mask[None, :]
        vals = tl.load(tile_counts_ptr + ts[:, None] * E + e_offs[None, :], mask=mask, other=0)
        excl = tl.cumsum(vals, axis=0) - vals + running[None, :]
        running += tl.sum(vals, axis=0)
        tl.store(tile_counts_ptr + ts[:, None] * E + e_offs[None, :], excl, mask=mask)
    tl.store(expert_counts_ptr + e_offs, running, mask=e_mask)
    e_tiles = (running + BN - 1) // BN
    e_starts = tl.cumsum(e_tiles, axis=0) - e_tiles
    tl.store(expert_tile_starts_ptr + e_offs, e_starts, mask=e_mask)
    tl.store(num_tiles_ptr, tl.sum(tl.where(e_mask, e_tiles, 0), axis=0))
    tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _sort_scatter_dst_pdl_kernel(
    ids_ptr,
    tile_counts_ptr,
    expert_counts_ptr,
    expert_tile_starts_ptr,
    tile_expert_ids_ptr,
    tile_slot_ids_ptr,
    tile_lens_ptr,
    dst_pos_ptr,
    num_slots,
    n_tiles,
    E: tl.constexpr,
    SLOTS_PER_BLOCK: tl.constexpr,
    BN: tl.constexpr,
    STORE_DST_POS: tl.constexpr,
    EXPERT_OFFSET: tl.constexpr = 0,
):
    tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0).to(tl.int64)
    if pid < n_tiles:
        offs_local = tl.arange(0, SLOTS_PER_BLOCK)
        offs_global = pid * SLOTS_PER_BLOCK + offs_local.to(tl.int64)
        in_mask = offs_global < num_slots
        eid_raw = tl.load(ids_ptr + offs_global, mask=in_mask, other=-1) - EXPERT_OFFSET
        valid_in = in_mask & (eid_raw >= 0) & (eid_raw < E)
        eid_u32 = tl.where(valid_in, eid_raw, 0xFFFF).to(tl.uint32)
        kv = tl.sort(((eid_u32 << 16) | offs_local.to(tl.uint32)).to(tl.uint32), 0)
        expert = (kv >> 16).to(tl.int32)
        mask = expert != 0xFFFF
        scan_in = (kv & 0xFFFF0000) | 0x00000001
        incl = tl.associative_scan(scan_in, 0, _fwd_keyed_add)
        local_rank = ((incl - 1) & 0xFFFF).to(tl.int32)
        base_rank = tl.load(tile_counts_ptr + pid * E + expert.to(tl.int64), mask=mask, other=0)
        rank = base_rank + local_rank
        t_start = tl.load(expert_tile_starts_ptr + expert.to(tl.int64), mask=mask, other=0)
        pos = (t_start + (rank // BN)) * BN + (rank & (BN - 1))
        presort_offs = (kv & 0xFFFF).to(tl.int32)
        slot = pid * SLOTS_PER_BLOCK + presort_offs.to(tl.int64)
        tl.store(tile_slot_ids_ptr + pos.to(tl.int64), slot.to(tl.int32), mask=mask)
        if STORE_DST_POS:
            tl.store(dst_pos_ptr + slot, tl.where(mask, pos, -1), mask=slot < num_slots)
    if pid < E:
        e = pid.to(tl.int32)
        cnt = tl.load(expert_counts_ptr + pid)
        n_t = (cnt + BN - 1) // BN
        t_start = tl.load(expert_tile_starts_ptr + pid)
        for b0 in range(0, n_t, 64):
            bo = b0 + tl.arange(0, 64)
            bm = bo < n_t
            tl.store(tile_expert_ids_ptr + (t_start + bo).to(tl.int64), e, mask=bm)
            rem = cnt - bo * BN
            tl.store(tile_lens_ptr + (t_start + bo).to(tl.int64), tl.minimum(BN, rem), mask=bm)
    tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _gather_x_by_token_kernel(
    x_ptr,
    dst_pos_ptr,
    x_pad_ptr,
    H: tl.constexpr,
    K_TOP: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNMASKED: tl.constexpr = True,
):
    tl.extra.cuda.gdc_wait()
    tok = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    if UNMASKED:
        vals = tl.load(x_ptr + tok * H + offs_h)
    else:
        mask = offs_h < H
        vals = tl.load(x_ptr + tok * H + offs_h, mask=mask, other=0.0)
    dbase = dst_pos_ptr + tok * K_TOP
    for k in tl.static_range(K_TOP):
        pos = tl.load(dbase + k).to(tl.int64)
        if pos >= 0:
            if UNMASKED:
                tl.store(x_pad_ptr + pos * H + offs_h, vals)
            else:
                tl.store(x_pad_ptr + pos * H + offs_h, vals, mask=mask)
    tl.extra.cuda.gdc_launch_dependents()


# ---------------------------------------------------------------------------
# SM100 CuTe DSL kernels (defined only when CUTLASS + QuACK are installed)
# ---------------------------------------------------------------------------


if _HAS_CUTE_SMALL_M:

    @dsl_user_op
    def _rcp_approx_ftz_f32(a, *, loc=None, ip=None):
        """Bitwise-exact QuACK SM100 ``rcp.approx.ftz.f32`` for SwiGLU sigmoid."""
        return cutlass.Float32(
            llvm.inline_asm(
                cutlass.Float32.mlir_type,
                [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
                "rcp.approx.ftz.f32 $0, $1;",
                "=f,f",
                has_side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _shfl_sync_up_i32(val, offset, *, loc=None, ip=None):
        """Explicit PTX warp shuffle-up (version-independent across CUTLASS 4.6/4.7+)."""
        return Int32(
            llvm.inline_asm(
                Int32.mlir_type,
                [Int32(val).ir_value(loc=loc, ip=ip), Int32(offset).ir_value(loc=loc, ip=ip)],
                "shfl.sync.up.b32 $0, $1, $2, 0, 0xffffffff;",
                "=r,r,r",
                has_side_effects=True,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _smem_atomic_add_i32(smem_base_ptr, idx, val, *, loc=None, ip=None):
        ptr_val = smem_base_ptr.llvm_ptr
        base_addr32 = llvm.ptrtoint(Int32.mlir_type, ptr_val, loc=loc, ip=ip)
        res = llvm.inline_asm(
            Int32.mlir_type,
            [
                base_addr32,
                Int32(idx).ir_value(loc=loc, ip=ip),
                Int32(val).ir_value(loc=loc, ip=ip),
            ],
            "{\n  .reg .u32 %addr;\n  mad.lo.u32 %addr, $2, 4, $1;\n  atom.shared.add.u32 $0, [%addr], $3;\n}",
            "=r,r,r,r",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )
        return Int32(res)

    class _Sm100MoeCountingSort:
        """1-CTA SMEM counting sort producing tile metadata + PDL signal."""

        def __init__(self, bn: int, max_experts: int, num_threads: int, use_pdl: bool = True):
            self.bn = bn
            self.max_experts = max_experts
            self.num_threads = num_threads
            self.num_warps = num_threads // 32
            self.use_pdl = use_pdl

        @cute.jit
        def __call__(
            self,
            mIds: cute.Tensor,
            mTileExpert: cute.Tensor,
            mTileSlotsFlat: cute.Tensor,
            mTileLens: cute.Tensor,
            mNumTiles: cute.Tensor,
            num_slots: Int32,
            num_experts: Int32,
            expert_offset: Int32,
            stream,
        ):
            @cute.struct
            class SharedStorage:
                sCount: cute.struct.Align[cute.struct.MemRange[Int32, self.max_experts], 128]
                sWarpSum: cute.struct.Align[cute.struct.MemRange[Int32, 32], 128]

            self.shared_storage = SharedStorage
            self.kernel(
                mIds,
                mTileExpert,
                mTileSlotsFlat,
                mTileLens,
                mNumTiles,
                num_slots,
                num_experts,
                expert_offset,
            ).launch(
                grid=(1, 1, 1),
                block=(self.num_threads, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.kernel
        def kernel(
            self,
            mIds,
            mTileExpert,
            mTileSlotsFlat,
            mTileLens,
            mNumTiles,
            num_slots: Int32,
            num_experts: Int32,
            expert_offset: Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            lane_id = tidx & Int32(31)
            warp_id = tidx >> Int32(5)
            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            sCount = storage.sCount.get_tensor(cute.make_layout((self.max_experts,)))
            sWarpSum = storage.sWarpSum.get_tensor(cute.make_layout((32,)))

            e_idx = tidx
            while e_idx < num_experts:
                sCount[e_idx] = Int32(0)
                e_idx = e_idx + Int32(self.num_threads)
            cute.arch.barrier()
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            s_idx = tidx
            while s_idx < num_slots:
                e = mIds[s_idx] - expert_offset
                if (e >= Int32(0)) & (e < num_experts):
                    _smem_atomic_add_i32(sCount.iterator, e, Int32(1))
                s_idx = s_idx + Int32(self.num_threads)
            cute.arch.barrier()

            cnt = Int32(0)
            n_t = Int32(0)
            if tidx < num_experts:
                cnt = sCount[tidx]
                n_t = (cnt + Int32(self.bn - 1)) // Int32(self.bn)

            val = n_t
            for sh in cutlass.range_constexpr(5):
                offset = 1 << sh
                other = _shfl_sync_up_i32(val, Int32(offset))
                if lane_id >= Int32(offset):
                    val = val + other
            if lane_id == Int32(31):
                sWarpSum[warp_id] = val
            cute.arch.barrier()

            if warp_id == Int32(0):
                w_val = sWarpSum[lane_id] if lane_id < Int32(self.num_warps) else Int32(0)
                for sh in cutlass.range_constexpr(5):
                    offset = 1 << sh
                    other = _shfl_sync_up_i32(w_val, Int32(offset))
                    if lane_id >= Int32(offset):
                        w_val = w_val + other
                if lane_id < Int32(self.num_warps):
                    sWarpSum[lane_id] = w_val
                if lane_id == Int32(self.num_warps - 1):
                    mNumTiles[0] = w_val
            cute.arch.barrier()

            warp_prefix = sWarpSum[warp_id - Int32(1)] if warp_id > Int32(0) else Int32(0)
            t_start = warp_prefix + val - n_t
            if tidx < num_experts:
                sCount[tidx] = t_start * Int32(self.bn)
                for lt in range(n_t):
                    mTileExpert[t_start + lt] = tidx
                    rem = cnt - lt * Int32(self.bn)
                    mTileLens[t_start + lt] = Int32(self.bn) if rem > Int32(self.bn) else rem
            cute.arch.barrier()

            s_idx = tidx
            while s_idx < num_slots:
                e = mIds[s_idx] - expert_offset
                if (e >= Int32(0)) & (e < num_experts):
                    pos = _smem_atomic_add_i32(sCount.iterator, e, Int32(1))
                    mTileSlotsFlat[pos] = s_idx
                s_idx = s_idx + Int32(self.num_threads)
            cute.arch.barrier()
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

    class _Sm100MoeW13GatherSwiGLU:
        """Persistent swapped-AB tcgen05 W13+SwiGLU with inline TMA gather4 for X."""

        def __init__(
            self,
            tm: int,
            bn: int,
            bk: int,
            ab_stage: int,
            acc_stage: int = 2,
            evict_w: bool = True,
            use_pdl: bool = True,
        ):
            self.tm, self.bn, self.bk = tm, bn, bk
            self.mma_tiler = (tm, bn, bk)
            self.ab_stage = ab_stage
            self.acc_stage = acc_stage
            self.evict_w = evict_w
            self.use_pdl = use_pdl
            self.threads_per_cta = 192
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.allocator_warp_id = 0
            self.acc_dtype = Float32
            self.dtype = cutlass.BFloat16

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mW13: cute.Tensor,
            mAct: cute.Tensor,
            mTileExpert: cute.Tensor,
            mTileSlots: cute.Tensor,
            mTileLens: cute.Tensor,
            mNumTiles: cute.Tensor,
            top_k: Int32,
            inter_size: Int32,
            grid_ctas: Int32,
            stream,
        ):
            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                self.dtype,
                self.dtype,
                OperandMajorMode.K,
                OperandMajorMode.K,
                self.acc_dtype,
                tcgen05.CtaGroup.ONE,
                (self.tm, self.bn),
            )
            cv = cute.make_layout((1, 1, 1, 1))
            a_smem = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.dtype, self.ab_stage)
            b_smem = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.dtype, self.ab_stage)
            a_one = cute.slice_(a_smem, (None, None, None, 0))
            b_one = cute.slice_(b_smem, (None, None, None, 0))
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            tma_w, t_w = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mW13, a_one, self.mma_tiler, tiled_mma, cv.shape
            )
            sw128_atom = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, self.dtype)
            x_tma_smem = cute.make_composed_layout(
                sw128_atom.inner, 0, cute.make_layout((1, 64), stride=(64, 1))
            )
            tma_x, _ = cpasync.make_tiled_tma_atom(tma_op, mX, x_tma_smem, (1, 64))
            tx_bytes = 2 * cute.size_in_bytes(self.dtype, a_one) + cute.size_in_bytes(self.dtype, b_one)
            acc_shape = tiled_mma.partition_shape_C((self.tm, self.bn))
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2 * self.acc_stage))
            num_tmem_cols = cutlass.utils.get_num_tmem_alloc_cols(tCtAcc_fake)
            epi_tile = sm100_utils.compute_epilogue_tile_shape(
                self.mma_tiler, False, LayoutEnum.COL_MAJOR, self.dtype
            )

            @cute.struct
            class SharedStorage:
                sWg: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(a_smem.outer)], 1024]
                sWu: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(a_smem.outer)], 1024]
                sX: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(b_smem.outer)], 1024]

            assert SharedStorage.size_in_bytes() <= 227 * 1024
            self.shared_storage = SharedStorage
            self.kernel(
                tiled_mma,
                tma_w,
                t_w,
                tma_x,
                mX,
                mAct,
                mTileExpert,
                mTileSlots,
                mTileLens,
                mNumTiles,
                top_k,
                inter_size,
                cv,
                a_smem,
                b_smem,
                epi_tile,
                tx_bytes,
                num_tmem_cols,
            ).launch(
                grid=(grid_ctas, 1, 1),
                block=(self.threads_per_cta, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
                min_blocks_per_mp=1,
            )

        @cute.kernel
        def kernel(
            self,
            tiled_mma,
            tma_w,
            mW13,
            tma_x,
            mX,
            mAct,
            mTileExpert,
            mTileSlots,
            mTileLens,
            mNumTiles,
            top_k: Int32,
            inter_size: Int32,
            cv,
            a_smem,
            b_smem,
            epi_tile,
            tx_bytes: cutlass.Constexpr[int],
            num_tmem_cols: cutlass.Constexpr[int],
        ):
            bidx, _, _ = cute.arch.block_idx()
            grid_x, _, _ = cute.arch.grid_dim()
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_w)
                cpasync.prefetch_descriptor(tma_x)
            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            ab_pipe = PipelineTmaUmma.create(
                num_stages=self.ab_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=tx_bytes,
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            acc_pipe = PipelineUmmaAsync.create(
                num_stages=self.acc_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
                cta_layout_vmnk=cv,
                defer_sync=True,
                elect_one_release=True,
                syncwarp_before_release=False,
            )
            tmem_alloc_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=160)
            tmem_free_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=self.threads_per_cta)
            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=tmem_alloc_bar,
                allocator_warp_id=self.allocator_warp_id,
                is_two_cta=False,
            )
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()
            tmem.allocate(num_tmem_cols)
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            sWg = storage.sWg.get_tensor(a_smem.outer, swizzle=a_smem.inner)
            sWu = storage.sWu.get_tensor(a_smem.outer, swizzle=a_smem.inner)
            sX = storage.sX.get_tensor(b_smem.outer, swizzle=b_smem.inner)
            sX_flat = storage.sX.get_tensor(
                cute.make_layout(
                    (self.bn // 4, self.bk // 64, 256, self.ab_stage),
                    stride=(256, self.bn * 64, 1, self.bn * self.bk),
                )
            )

            num_active_tiles = mNumTiles[0]
            num_n_tiles = inter_size // Int32(self.tm)
            total_work = num_active_tiles * num_n_tiles
            len_k = cute.size(mW13, mode=[1])
            k_tile_cnt = len_k // Int32(self.bk)
            m_rows = cute.size(mX, mode=[0])
            thr_mma = tiled_mma.get_slice(0)

            if warp_idx == self.tma_warp_id:
                tma_x_desc = copy_utils.get_tma_desc_addr(tma_x)
                ab_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stage)
                work_id = bidx
                while work_id < total_work:
                    m_tile = work_id // num_n_tiles
                    n_tile = work_id % num_n_tiles
                    expert = mTileExpert[m_tile]
                    t_len = mTileLens[m_tile]
                    tok_rows = cute.make_rmem_tensor(cute.make_layout((self.bn,)), Int32)
                    for b in cutlass.range_constexpr(self.bn):
                        tok_rows[b] = (mTileSlots[m_tile, b] // top_k) if Int32(b) < t_len else m_rows
                    mW_e = mW13[None, None, expert]
                    gWg = cute.local_tile(mW_e, cute.select(self.mma_tiler, [0, 2]), (n_tile, None))
                    gWu = cute.local_tile(
                        mW_e, cute.select(self.mma_tiler, [0, 2]), (n_tile + num_n_tiles, None)
                    )
                    if const_expr(self.evict_w):
                        copy_Wg = copy_utils.tma_get_block_copy_fn(
                            tma_w,
                            src_tensor=thr_mma.partition_A(gWg),
                            dst_tensor=sWg,
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                        copy_Wu = copy_utils.tma_get_block_copy_fn(
                            tma_w,
                            src_tensor=thr_mma.partition_A(gWu),
                            dst_tensor=sWu,
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                    else:
                        copy_Wg = copy_utils.tma_get_block_copy_fn(
                            tma_w, src_tensor=thr_mma.partition_A(gWg), dst_tensor=sWg
                        )
                        copy_Wu = copy_utils.tma_get_block_copy_fn(
                            tma_w, src_tensor=thr_mma.partition_A(gWu), dst_tensor=sWu
                        )
                    peek_e = (
                        ab_pipe.producer_try_acquire(ab_prod) if Int32(0) < k_tile_cnt else Boolean(True)
                    )
                    for kt in cutlass.range(k_tile_cnt, unroll=1):
                        ab_pipe.producer_acquire(ab_prod, peek_e)
                        mbar = ab_pipe.producer_get_barrier(ab_prod)
                        st = ab_prod.index
                        copy_Wg(kt, st, tma_bar_ptr=mbar)
                        copy_Wu(kt, st, tma_bar_ptr=mbar)
                        for k_sub in cutlass.range_constexpr(self.bk // 64):
                            col_idx = kt * Int32(self.bk) + Int32(k_sub * 64)
                            for g4 in cutlass.range_constexpr(self.bn // 4):
                                dst_ptr = sX_flat[g4, k_sub, None, st].iterator
                                with cute.arch.elect_one():
                                    copy_utils.tma_gather4_load(
                                        tma_x_desc,
                                        dst_ptr,
                                        mbar,
                                        col_idx,
                                        [
                                            tok_rows[g4 * 4],
                                            tok_rows[g4 * 4 + 1],
                                            tok_rows[g4 * 4 + 2],
                                            tok_rows[g4 * 4 + 3],
                                        ],
                                    )
                        ab_pipe.producer_commit(ab_prod)
                        ab_prod.advance()
                        peek_e = (
                            ab_pipe.producer_try_acquire(ab_prod)
                            if kt + Int32(1) < k_tile_cnt
                            else Boolean(True)
                        )
                    work_id = work_id + grid_x

            if warp_idx != self.tma_warp_id:
                tmem.wait_for_alloc()
            acc_shape = tiled_mma.partition_shape_C((self.tm, self.bn))
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2 * self.acc_stage))

            if warp_idx == self.mma_warp_id:
                tCtAcc_base = cute.make_tensor(tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout)
                tCrWg = tiled_mma.make_fragment_A(sWg)
                tCrWu = tiled_mma.make_fragment_A(sWu)
                tCrX = tiled_mma.make_fragment_B(sX)
                ab_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
                acc_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.acc_stage)
                nkb = cute.size(tCrWg, mode=[2])
                work_id = bidx
                while work_id < total_work:
                    acc_pipe.producer_acquire(acc_prod)
                    acc_st = acc_prod.index
                    acc_g = tCtAcc_base[None, None, None, acc_st * 2]
                    acc_u = tCtAcc_base[None, None, None, acc_st * 2 + 1]
                    peek_f = (
                        ab_pipe.consumer_try_wait(ab_cons) if Int32(0) < k_tile_cnt else Boolean(True)
                    )
                    for kt in cutlass.range(k_tile_cnt, unroll=1):
                        ab_pipe.consumer_wait(ab_cons, peek_f)
                        st = ab_cons.index
                        for kb in cutlass.range_constexpr(nkb):
                            is_first = (kt == Int32(0)) and (Int32(kb) == Int32(0))
                            kc = (None, None, kb, st)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, not is_first)
                            cute.gemm(tiled_mma, acc_g, tCrWg[kc], tCrX[kc], acc_g)
                            cute.gemm(tiled_mma, acc_u, tCrWu[kc], tCrX[kc], acc_u)
                        ab_pipe.consumer_release(ab_cons)
                        ab_cons.advance()
                        peek_f = (
                            ab_pipe.consumer_try_wait(ab_cons)
                            if kt + Int32(1) < k_tile_cnt
                            else Boolean(True)
                        )
                    acc_pipe.producer_commit(acc_prod)
                    acc_prod.advance()
                    work_id = work_id + grid_x
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()

            if warp_idx < 4:
                tCtAcc_base = cute.make_tensor(tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout)
                copy_t2r = sm100_utils.get_tmem_load_op(
                    self.mma_tiler, LayoutEnum.COL_MAJOR, self.dtype, self.acc_dtype, epi_tile, False
                )
                tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
                tiled_t2r = tcgen05.make_tmem_copy(copy_t2r, tAcc_epi[(None, None, 0, 0, 0)])
                thr_t2r = tiled_t2r.get_slice(tidx)
                tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                cAcc = cute.flat_divide(cute.make_identity_tensor((self.tm, self.bn)), epi_tile)
                tTR_cAcc = thr_t2r.partition_D(cAcc)
                rG = cute.make_rmem_tensor(tTR_cAcc[None, None, None, 0, 0].shape, self.acc_dtype)
                rU = cute.make_rmem_tensor(rG.shape, self.acc_dtype)
                rO = cute.make_rmem_tensor(rG.shape, self.dtype)
                copy_r2g = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.dtype)
                acc_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.acc_stage)
                neg_log2_e = Float32(-1.4426950408889634)
                one_f = Float32(1.0)
                work_id = bidx
                while work_id < total_work:
                    m_tile = work_id // num_n_tiles
                    n_tile = work_id % num_n_tiles
                    acc_pipe.consumer_wait(acc_cons)
                    acc_st = acc_cons.index
                    gD = cute.local_tile(mAct[None, None, m_tile], (self.tm, self.bn), (n_tile, 0))
                    tTR_gD = thr_t2r.partition_D(cute.flat_divide(gD, epi_tile))
                    for em in cutlass.range_constexpr(cute.size(tTR_tAcc, mode=[3])):
                        for en in cutlass.range_constexpr(cute.size(tTR_tAcc, mode=[4])):
                            cute.copy(tiled_t2r, tTR_tAcc[None, None, None, em, en, acc_st * 2], rG)
                            cute.copy(tiled_t2r, tTR_tAcc[None, None, None, em, en, acc_st * 2 + 1], rU)
                            for idx in cutlass.range_constexpr(cute.size(rG)):
                                gv, uv = rG[idx], rU[idx]
                                sig = _rcp_approx_ftz_f32(_add_rn(_ex2_ftz(_mul_rn(gv, neg_log2_e)), one_f))
                                rO[idx] = _cvt_bf16_rn(_mul_rn(_mul_rn(gv, sig), uv))
                            cute.copy(copy_r2g, rO, tTR_gD[None, None, None, em, en])
                    cute.arch.fence_view_async_tmem_load()
                    acc_pipe.consumer_release(acc_cons)
                    acc_cons.advance()
                    work_id = work_id + grid_x

            tmem.relinquish_alloc_permit()
            tmem_free_bar.arrive_and_wait()
            tmem.free(tmem.retrieve_ptr(self.acc_dtype))

    class _Sm100MoeW13ContigSwiGLU:
        """Persistent swapped-AB tcgen05 W13+SwiGLU using contiguous 3D TMA on gathered X_pad."""

        def __init__(
            self,
            tm: int,
            bn: int,
            bk: int,
            ab_stage: int,
            acc_stage: int = 2,
            evict_w: bool = True,
            use_pdl: bool = True,
        ):
            self.tm, self.bn, self.bk = tm, bn, bk
            self.mma_tiler = (tm, bn, bk)
            self.ab_stage = ab_stage
            self.acc_stage = acc_stage
            self.evict_w = evict_w
            self.use_pdl = use_pdl
            self.threads_per_cta = 192
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.allocator_warp_id = 0
            self.acc_dtype = Float32
            self.dtype = cutlass.BFloat16

        @cute.jit
        def __call__(
            self,
            mXpad: cute.Tensor,
            mW13: cute.Tensor,
            mAct: cute.Tensor,
            mTileExpert: cute.Tensor,
            mNumTiles: cute.Tensor,
            inter_size: Int32,
            grid_ctas: Int32,
            stream,
        ):
            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                self.dtype,
                self.dtype,
                OperandMajorMode.K,
                OperandMajorMode.K,
                self.acc_dtype,
                tcgen05.CtaGroup.ONE,
                (self.tm, self.bn),
            )
            cv = cute.make_layout((1, 1, 1, 1))
            a_smem = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.dtype, self.ab_stage)
            b_smem = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.dtype, self.ab_stage)
            a_one = cute.slice_(a_smem, (None, None, None, 0))
            b_one = cute.slice_(b_smem, (None, None, None, 0))
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            tma_w, t_w = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mW13, a_one, self.mma_tiler, tiled_mma, cv.shape
            )
            tma_x, t_x = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mXpad, b_one, self.mma_tiler, tiled_mma, cv.shape
            )
            tx_bytes = 2 * cute.size_in_bytes(self.dtype, a_one) + cute.size_in_bytes(self.dtype, b_one)
            acc_shape = tiled_mma.partition_shape_C((self.tm, self.bn))
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2 * self.acc_stage))
            num_tmem_cols = cutlass.utils.get_num_tmem_alloc_cols(tCtAcc_fake)
            epi_tile = sm100_utils.compute_epilogue_tile_shape(
                self.mma_tiler, False, LayoutEnum.COL_MAJOR, self.dtype
            )

            @cute.struct
            class SharedStorage:
                sWg: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(a_smem.outer)], 1024]
                sWu: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(a_smem.outer)], 1024]
                sX: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(b_smem.outer)], 1024]

            assert SharedStorage.size_in_bytes() <= 227 * 1024
            self.shared_storage = SharedStorage
            self.kernel(
                tiled_mma,
                tma_w,
                t_w,
                tma_x,
                t_x,
                mAct,
                mTileExpert,
                mNumTiles,
                inter_size,
                cv,
                a_smem,
                b_smem,
                epi_tile,
                tx_bytes,
                num_tmem_cols,
            ).launch(
                grid=(grid_ctas, 1, 1),
                block=(self.threads_per_cta, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
                min_blocks_per_mp=1,
            )

        @cute.kernel
        def kernel(
            self,
            tiled_mma,
            tma_w,
            mW13,
            tma_x,
            mXpad,
            mAct,
            mTileExpert,
            mNumTiles,
            inter_size: Int32,
            cv,
            a_smem,
            b_smem,
            epi_tile,
            tx_bytes: cutlass.Constexpr[int],
            num_tmem_cols: cutlass.Constexpr[int],
        ):
            bidx, _, _ = cute.arch.block_idx()
            grid_x, _, _ = cute.arch.grid_dim()
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_w)
                cpasync.prefetch_descriptor(tma_x)
            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            ab_pipe = PipelineTmaUmma.create(
                num_stages=self.ab_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=tx_bytes,
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            acc_pipe = PipelineUmmaAsync.create(
                num_stages=self.acc_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
                cta_layout_vmnk=cv,
                defer_sync=True,
                elect_one_release=True,
                syncwarp_before_release=False,
            )
            tmem_alloc_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=160)
            tmem_free_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=self.threads_per_cta)
            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=tmem_alloc_bar,
                allocator_warp_id=self.allocator_warp_id,
                is_two_cta=False,
            )
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()
            tmem.allocate(num_tmem_cols)
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            sWg = storage.sWg.get_tensor(a_smem.outer, swizzle=a_smem.inner)
            sWu = storage.sWu.get_tensor(a_smem.outer, swizzle=a_smem.inner)
            sX = storage.sX.get_tensor(b_smem.outer, swizzle=b_smem.inner)

            num_active_tiles = mNumTiles[0]
            num_n_tiles = inter_size // Int32(self.tm)
            total_work = num_active_tiles * num_n_tiles
            len_k = cute.size(mW13, mode=[1])
            k_tile_cnt = len_k // Int32(self.bk)
            thr_mma = tiled_mma.get_slice(0)

            if warp_idx == self.tma_warp_id:
                ab_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stage)
                work_id = bidx
                while work_id < total_work:
                    m_tile = work_id // num_n_tiles
                    n_tile = work_id % num_n_tiles
                    expert = mTileExpert[m_tile]
                    mW_e = mW13[None, None, expert]
                    mX_t = mXpad[None, None, m_tile]
                    gWg = cute.local_tile(mW_e, cute.select(self.mma_tiler, [0, 2]), (n_tile, None))
                    gWu = cute.local_tile(
                        mW_e, cute.select(self.mma_tiler, [0, 2]), (n_tile + num_n_tiles, None)
                    )
                    gX = cute.local_tile(mX_t, cute.select(self.mma_tiler, [1, 2]), (0, None))
                    if const_expr(self.evict_w):
                        copy_Wg = copy_utils.tma_get_block_copy_fn(
                            tma_w,
                            src_tensor=thr_mma.partition_A(gWg),
                            dst_tensor=sWg,
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                        copy_Wu = copy_utils.tma_get_block_copy_fn(
                            tma_w,
                            src_tensor=thr_mma.partition_A(gWu),
                            dst_tensor=sWu,
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                    else:
                        copy_Wg = copy_utils.tma_get_block_copy_fn(
                            tma_w, src_tensor=thr_mma.partition_A(gWg), dst_tensor=sWg
                        )
                        copy_Wu = copy_utils.tma_get_block_copy_fn(
                            tma_w, src_tensor=thr_mma.partition_A(gWu), dst_tensor=sWu
                        )
                    copy_X = copy_utils.tma_get_block_copy_fn(
                        tma_x,
                        src_tensor=thr_mma.partition_B(gX),
                        dst_tensor=sX,
                        cache_policy=Int64(_EVICT_LAST),
                    )
                    peek_e = (
                        ab_pipe.producer_try_acquire(ab_prod) if Int32(0) < k_tile_cnt else Boolean(True)
                    )
                    for kt in cutlass.range(k_tile_cnt, unroll=1):
                        ab_pipe.producer_acquire(ab_prod, peek_e)
                        mbar = ab_pipe.producer_get_barrier(ab_prod)
                        st = ab_prod.index
                        copy_Wg(kt, st, tma_bar_ptr=mbar)
                        copy_Wu(kt, st, tma_bar_ptr=mbar)
                        copy_X(kt, st, tma_bar_ptr=mbar)
                        ab_pipe.producer_commit(ab_prod)
                        ab_prod.advance()
                        peek_e = (
                            ab_pipe.producer_try_acquire(ab_prod)
                            if kt + Int32(1) < k_tile_cnt
                            else Boolean(True)
                        )
                    work_id = work_id + grid_x

            if warp_idx != self.tma_warp_id:
                tmem.wait_for_alloc()
            acc_shape = tiled_mma.partition_shape_C((self.tm, self.bn))
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2 * self.acc_stage))

            if warp_idx == self.mma_warp_id:
                tCtAcc_base = cute.make_tensor(tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout)
                tCrWg = tiled_mma.make_fragment_A(sWg)
                tCrWu = tiled_mma.make_fragment_A(sWu)
                tCrX = tiled_mma.make_fragment_B(sX)
                ab_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
                acc_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.acc_stage)
                nkb = cute.size(tCrWg, mode=[2])
                work_id = bidx
                while work_id < total_work:
                    acc_pipe.producer_acquire(acc_prod)
                    acc_st = acc_prod.index
                    acc_g = tCtAcc_base[None, None, None, acc_st * 2]
                    acc_u = tCtAcc_base[None, None, None, acc_st * 2 + 1]
                    peek_f = (
                        ab_pipe.consumer_try_wait(ab_cons) if Int32(0) < k_tile_cnt else Boolean(True)
                    )
                    for kt in cutlass.range(k_tile_cnt, unroll=1):
                        ab_pipe.consumer_wait(ab_cons, peek_f)
                        st = ab_cons.index
                        for kb in cutlass.range_constexpr(nkb):
                            is_first = (kt == Int32(0)) and (Int32(kb) == Int32(0))
                            kc = (None, None, kb, st)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, not is_first)
                            cute.gemm(tiled_mma, acc_g, tCrWg[kc], tCrX[kc], acc_g)
                            cute.gemm(tiled_mma, acc_u, tCrWu[kc], tCrX[kc], acc_u)
                        ab_pipe.consumer_release(ab_cons)
                        ab_cons.advance()
                        peek_f = (
                            ab_pipe.consumer_try_wait(ab_cons)
                            if kt + Int32(1) < k_tile_cnt
                            else Boolean(True)
                        )
                    acc_pipe.producer_commit(acc_prod)
                    acc_prod.advance()
                    work_id = work_id + grid_x
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()

            if warp_idx < 4:
                tCtAcc_base = cute.make_tensor(tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout)
                copy_t2r = sm100_utils.get_tmem_load_op(
                    self.mma_tiler, LayoutEnum.COL_MAJOR, self.dtype, self.acc_dtype, epi_tile, False
                )
                tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
                tiled_t2r = tcgen05.make_tmem_copy(copy_t2r, tAcc_epi[(None, None, 0, 0, 0)])
                thr_t2r = tiled_t2r.get_slice(tidx)
                tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                cAcc = cute.flat_divide(cute.make_identity_tensor((self.tm, self.bn)), epi_tile)
                tTR_cAcc = thr_t2r.partition_D(cAcc)
                rG = cute.make_rmem_tensor(tTR_cAcc[None, None, None, 0, 0].shape, self.acc_dtype)
                rU = cute.make_rmem_tensor(rG.shape, self.acc_dtype)
                rO = cute.make_rmem_tensor(rG.shape, self.dtype)
                copy_r2g = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.dtype)
                acc_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.acc_stage)
                neg_log2_e = Float32(-1.4426950408889634)
                one_f = Float32(1.0)
                work_id = bidx
                while work_id < total_work:
                    m_tile = work_id // num_n_tiles
                    n_tile = work_id % num_n_tiles
                    acc_pipe.consumer_wait(acc_cons)
                    acc_st = acc_cons.index
                    gD = cute.local_tile(mAct[None, None, m_tile], (self.tm, self.bn), (n_tile, 0))
                    tTR_gD = thr_t2r.partition_D(cute.flat_divide(gD, epi_tile))
                    for em in cutlass.range_constexpr(cute.size(tTR_tAcc, mode=[3])):
                        for en in cutlass.range_constexpr(cute.size(tTR_tAcc, mode=[4])):
                            cute.copy(tiled_t2r, tTR_tAcc[None, None, None, em, en, acc_st * 2], rG)
                            cute.copy(tiled_t2r, tTR_tAcc[None, None, None, em, en, acc_st * 2 + 1], rU)
                            for idx in cutlass.range_constexpr(cute.size(rG)):
                                gv, uv = rG[idx], rU[idx]
                                sig = _rcp_approx_ftz_f32(_add_rn(_ex2_ftz(_mul_rn(gv, neg_log2_e)), one_f))
                                rO[idx] = _cvt_bf16_rn(_mul_rn(_mul_rn(gv, sig), uv))
                            cute.copy(copy_r2g, rO, tTR_gD[None, None, None, em, en])
                    cute.arch.fence_view_async_tmem_load()
                    acc_pipe.consumer_release(acc_cons)
                    acc_cons.advance()
                    work_id = work_id + grid_x

            tmem.relinquish_alloc_permit()
            tmem_free_bar.arrive_and_wait()
            tmem.free(tmem.retrieve_ptr(self.acc_dtype))

    class _Sm100MoeW2Vec:
        """Persistent swapped-AB tcgen05 W2 with SMEM-staged 128-bit coalesced scatter."""

        def __init__(
            self,
            tm: int,
            bn: int,
            bk: int,
            ab_stage: int,
            acc_stage: int = 2,
            evict_w: bool = True,
            use_pdl: bool = True,
        ):
            self.tm, self.bn, self.bk = tm, bn, bk
            self.mma_tiler = (tm, bn, bk)
            self.ab_stage = ab_stage
            self.acc_stage = acc_stage
            self.evict_w = evict_w
            self.use_pdl = use_pdl
            self.threads_per_cta = 192
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.allocator_warp_id = 0
            self.acc_dtype = Float32
            self.dtype = cutlass.BFloat16

        @cute.jit
        def __call__(
            self,
            mAct: cute.Tensor,
            mW2: cute.Tensor,
            mRouted: cute.Tensor,
            mTileExpert: cute.Tensor,
            mTileSlots: cute.Tensor,
            mTileLens: cute.Tensor,
            mNumTiles: cute.Tensor,
            hidden_size: Int32,
            grid_ctas: Int32,
            stream,
        ):
            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                self.dtype,
                self.dtype,
                OperandMajorMode.K,
                OperandMajorMode.K,
                self.acc_dtype,
                tcgen05.CtaGroup.ONE,
                (self.tm, self.bn),
            )
            cv = cute.make_layout((1, 1, 1, 1))
            a_smem = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.dtype, self.ab_stage)
            b_smem = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.dtype, self.ab_stage)
            a_one = cute.slice_(a_smem, (None, None, None, 0))
            b_one = cute.slice_(b_smem, (None, None, None, 0))
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            tma_w, t_w = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mW2, a_one, self.mma_tiler, tiled_mma, cv.shape
            )
            tma_act, t_act = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mAct, b_one, self.mma_tiler, tiled_mma, cv.shape
            )
            tx_bytes = cute.size_in_bytes(self.dtype, a_one) + cute.size_in_bytes(self.dtype, b_one)
            acc_shape = tiled_mma.partition_shape_C((self.tm, self.bn))
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stage))
            num_tmem_cols = cutlass.utils.get_num_tmem_alloc_cols(tCtAcc_fake)
            epi_tile = sm100_utils.compute_epilogue_tile_shape(
                self.mma_tiler, False, LayoutEnum.COL_MAJOR, self.dtype
            )

            @cute.struct
            class SharedStorage:
                sSlots: cute.struct.Align[cute.struct.MemRange[Int32, self.bn], 16]
                sEpi: cute.struct.Align[cute.struct.MemRange[self.dtype, self.bn * self.tm], 128]
                sW: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(a_smem.outer)], 1024]
                sAct: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(b_smem.outer)], 1024]

            assert SharedStorage.size_in_bytes() <= 227 * 1024
            self.shared_storage = SharedStorage
            self.kernel(
                tiled_mma,
                tma_w,
                t_w,
                tma_act,
                t_act,
                mRouted,
                mTileExpert,
                mTileSlots,
                mTileLens,
                mNumTiles,
                hidden_size,
                cv,
                a_smem,
                b_smem,
                epi_tile,
                tx_bytes,
                num_tmem_cols,
            ).launch(
                grid=(grid_ctas, 1, 1),
                block=(self.threads_per_cta, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
                min_blocks_per_mp=1,
            )

        @cute.kernel
        def kernel(
            self,
            tiled_mma,
            tma_w,
            mW2,
            tma_act,
            mAct,
            mRouted,
            mTileExpert,
            mTileSlots,
            mTileLens,
            mNumTiles,
            hidden_size: Int32,
            cv,
            a_smem,
            b_smem,
            epi_tile,
            tx_bytes: cutlass.Constexpr[int],
            num_tmem_cols: cutlass.Constexpr[int],
        ):
            bidx, _, _ = cute.arch.block_idx()
            grid_x, _, _ = cute.arch.grid_dim()
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_w)
                cpasync.prefetch_descriptor(tma_act)
            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            ab_pipe = PipelineTmaUmma.create(
                num_stages=self.ab_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=tx_bytes,
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            acc_pipe = PipelineUmmaAsync.create(
                num_stages=self.acc_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
                cta_layout_vmnk=cv,
                defer_sync=True,
                elect_one_release=True,
                syncwarp_before_release=False,
            )
            tmem_alloc_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=160)
            tmem_free_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=self.threads_per_cta)
            epi_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=128)
            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=tmem_alloc_bar,
                allocator_warp_id=self.allocator_warp_id,
                is_two_cta=False,
            )
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()
            tmem.allocate(num_tmem_cols)
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            sSlots = storage.sSlots.get_tensor(cute.make_layout((self.bn,)))
            sEpi_tm_bn = storage.sEpi.get_tensor(cute.make_layout((self.tm, self.bn), stride=(1, self.tm)))
            sEpi_bn_tm = storage.sEpi.get_tensor(cute.make_layout((self.bn, self.tm), stride=(self.tm, 1)))
            sW = storage.sW.get_tensor(a_smem.outer, swizzle=a_smem.inner)
            sAct = storage.sAct.get_tensor(b_smem.outer, swizzle=b_smem.inner)

            num_active_tiles = mNumTiles[0]
            num_n_tiles = hidden_size // Int32(self.tm)
            total_work = num_active_tiles * num_n_tiles
            len_k = cute.size(mW2, mode=[1])
            k_tile_cnt = len_k // Int32(self.bk)
            thr_mma = tiled_mma.get_slice(0)

            if warp_idx == self.tma_warp_id:
                ab_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stage)
                work_id = bidx
                while work_id < total_work:
                    m_tile = work_id // num_n_tiles
                    n_tile = work_id % num_n_tiles
                    expert = mTileExpert[m_tile]
                    gW = cute.local_tile(
                        mW2[None, None, expert], cute.select(self.mma_tiler, [0, 2]), (n_tile, None)
                    )
                    gAct = cute.local_tile(
                        mAct[None, None, m_tile], cute.select(self.mma_tiler, [1, 2]), (0, None)
                    )
                    if const_expr(self.evict_w):
                        copy_W = copy_utils.tma_get_block_copy_fn(
                            tma_w,
                            src_tensor=thr_mma.partition_A(gW),
                            dst_tensor=sW,
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                    else:
                        copy_W = copy_utils.tma_get_block_copy_fn(
                            tma_w, src_tensor=thr_mma.partition_A(gW), dst_tensor=sW
                        )
                    copy_Act = copy_utils.tma_get_block_copy_fn(
                        tma_act,
                        src_tensor=thr_mma.partition_B(gAct),
                        dst_tensor=sAct,
                        cache_policy=Int64(_EVICT_LAST),
                    )
                    peek_e = (
                        ab_pipe.producer_try_acquire(ab_prod) if Int32(0) < k_tile_cnt else Boolean(True)
                    )
                    for kt in cutlass.range(k_tile_cnt, unroll=1):
                        ab_pipe.producer_acquire(ab_prod, peek_e)
                        mbar = ab_pipe.producer_get_barrier(ab_prod)
                        st = ab_prod.index
                        copy_W(kt, st, tma_bar_ptr=mbar)
                        copy_Act(kt, st, tma_bar_ptr=mbar)
                        ab_pipe.producer_commit(ab_prod)
                        ab_prod.advance()
                        peek_e = (
                            ab_pipe.producer_try_acquire(ab_prod)
                            if kt + Int32(1) < k_tile_cnt
                            else Boolean(True)
                        )
                    work_id = work_id + grid_x

            if warp_idx != self.tma_warp_id:
                tmem.wait_for_alloc()
            acc_shape = tiled_mma.partition_shape_C((self.tm, self.bn))
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stage))

            if warp_idx == self.mma_warp_id:
                tCtAcc_base = cute.make_tensor(tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout)
                tCrW = tiled_mma.make_fragment_A(sW)
                tCrAct = tiled_mma.make_fragment_B(sAct)
                ab_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
                acc_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.acc_stage)
                nkb = cute.size(tCrW, mode=[2])
                work_id = bidx
                while work_id < total_work:
                    acc_pipe.producer_acquire(acc_prod)
                    acc = tCtAcc_base[None, None, None, acc_prod.index]
                    peek_f = (
                        ab_pipe.consumer_try_wait(ab_cons) if Int32(0) < k_tile_cnt else Boolean(True)
                    )
                    for kt in cutlass.range(k_tile_cnt, unroll=1):
                        ab_pipe.consumer_wait(ab_cons, peek_f)
                        st = ab_cons.index
                        for kb in cutlass.range_constexpr(nkb):
                            is_first = (kt == Int32(0)) and (Int32(kb) == Int32(0))
                            kc = (None, None, kb, st)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, not is_first)
                            cute.gemm(tiled_mma, acc, tCrW[kc], tCrAct[kc], acc)
                        ab_pipe.consumer_release(ab_cons)
                        ab_cons.advance()
                        peek_f = (
                            ab_pipe.consumer_try_wait(ab_cons)
                            if kt + Int32(1) < k_tile_cnt
                            else Boolean(True)
                        )
                    acc_pipe.producer_commit(acc_prod)
                    acc_prod.advance()
                    work_id = work_id + grid_x
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()

            if warp_idx < 4:
                tCtAcc_base = cute.make_tensor(tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout)
                copy_t2r = sm100_utils.get_tmem_load_op(
                    self.mma_tiler, LayoutEnum.COL_MAJOR, self.dtype, self.acc_dtype, epi_tile, False
                )
                tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
                tiled_t2r = tcgen05.make_tmem_copy(copy_t2r, tAcc_epi[(None, None, 0, 0, 0)])
                thr_t2r = tiled_t2r.get_slice(tidx)
                tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                sEpi_epi = cute.flat_divide(sEpi_tm_bn, epi_tile)
                tTR_sEpi = thr_t2r.partition_D(sEpi_epi)
                cAcc = cute.flat_divide(cute.make_identity_tensor((self.tm, self.bn)), epi_tile)
                tTR_cAcc = thr_t2r.partition_D(cAcc)
                rAcc = cute.make_rmem_tensor(tTR_cAcc[None, None, None, 0, 0].shape, self.acc_dtype)
                rOut = cute.make_rmem_tensor(rAcc.shape, self.dtype)
                copy_r2s = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.dtype)
                vec_atom = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), self.dtype, num_bits_per_copy=128
                )
                row_in_chunk = tidx >> Int32(4)
                col_vec = (tidx & Int32(15)) * Int32(8)
                rVec = cute.make_rmem_tensor(cute.make_layout((8,)), self.dtype)
                acc_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.acc_stage)

                work_id = bidx
                while work_id < total_work:
                    m_tile = work_id // num_n_tiles
                    n_tile = work_id % num_n_tiles
                    t_len = mTileLens[m_tile]
                    n_base = n_tile * Int32(self.tm)
                    if tidx < Int32(self.bn):
                        sSlots[tidx] = mTileSlots[m_tile, tidx] if tidx < t_len else Int32(-1)
                    acc_pipe.consumer_wait(acc_cons)
                    acc_st = acc_cons.index
                    for em in cutlass.range_constexpr(cute.size(tTR_tAcc, mode=[3])):
                        for en in cutlass.range_constexpr(cute.size(tTR_tAcc, mode=[4])):
                            cute.copy(tiled_t2r, tTR_tAcc[None, None, None, em, en, acc_st], rAcc)
                            rOut.store(rAcc.load().to(self.dtype))
                            cute.copy(copy_r2s, rOut, tTR_sEpi[None, None, None, em, en])
                    cute.arch.fence_view_async_tmem_load()
                    acc_pipe.consumer_release(acc_cons)
                    acc_cons.advance()
                    epi_bar.arrive_and_wait()
                    for b0 in cutlass.range_constexpr(0, self.bn, 8):
                        b_cur = Int32(b0) + row_in_chunk
                        if b_cur < t_len:
                            slot = sSlots[b_cur]
                            s_row = cute.local_tile(sEpi_bn_tm[b_cur, None], (8,), (tidx & Int32(15),))
                            g_row = cute.local_tile(
                                mRouted[slot, None], (8,), ((n_base + col_vec) >> Int32(3),)
                            )
                            cute.copy(vec_atom, s_row, rVec)
                            cute.copy(vec_atom, rVec, g_row)
                    epi_bar.arrive_and_wait()
                    work_id = work_id + grid_x

            tmem.relinquish_alloc_permit()
            tmem_free_bar.arrive_and_wait()
            tmem.free(tmem.retrieve_ptr(self.acc_dtype))


# ---------------------------------------------------------------------------
# AOT compilation & cached lookup
# ---------------------------------------------------------------------------


def _get_counting_sort_kernel(bn: int, max_experts: int):
    key = ("sort_v1", bn, max_experts)
    fn = _KERNEL_CACHE.get(key)
    if fn is not None:
        return fn
    with _COMPILE_LOCK:
        fn = _KERNEL_CACHE.get(key)
        if fn is not None:
            return fn

        def _build():
            i32 = Int32
            ns_s, mt_s, fl_s = cute.sym_int(), cute.sym_int(), cute.sym_int()
            return cute.compile(
                _Sm100MoeCountingSort(bn, max_experts=max_experts, num_threads=max_experts),
                make_fake_tensor(i32, (ns_s,), divisibility=1, leading_dim=0),
                make_fake_tensor(i32, (mt_s,), divisibility=1, leading_dim=0),
                make_fake_tensor(i32, (fl_s,), divisibility=1, leading_dim=0),
                make_fake_tensor(i32, (mt_s,), divisibility=1, leading_dim=0),
                make_fake_tensor(i32, (1,), divisibility=1, leading_dim=0),
                i32(768),
                i32(max_experts),
                i32(0),
                make_fake_stream(),
                options="--enable-tvm-ffi",
            )

        fn = load_or_compile_cute_aot(
            key_parts=("sm100_moe_small_m", *key),
            source_files=_SOURCE_FILES,
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _KERNEL_CACHE[key] = fn
        return fn


def _get_w13_w2_kernels(
    mode: str,
    bn: int,
    s13: int,
    s2: int,
    evict_w: bool,
    *,
    tm13: int = 64,
    bk13: int = 128,
    bk2: int = 128,
):
    key = ("gemm_v2", mode, bn, s13, s2, evict_w, tm13, bk13, bk2)
    pair = _KERNEL_CACHE.get(key)
    if pair is not None:
        return pair
    with _COMPILE_LOCK:
        pair = _KERNEL_CACHE.get(key)
        if pair is not None:
            return pair

        def _build_w13():
            bf16, i32 = cutlass.BFloat16, Int32
            m_s, h_s, e_s, ti_s, i_s, mt_s = [cute.sym_int() for _ in range(6)]
            if mode == "gather":
                return cute.compile(
                    _Sm100MoeW13GatherSwiGLU(tm13, bn, bk13, s13, acc_stage=2, evict_w=evict_w),
                    make_fake_tensor(bf16, (m_s, h_s), divisibility=8, leading_dim=1),
                    make_fake_tensor(bf16, (ti_s, h_s, e_s), divisibility=8, leading_dim=1),
                    make_fake_tensor(bf16, (i_s, bn, mt_s), divisibility=8, leading_dim=0),
                    make_fake_tensor(i32, (mt_s,), divisibility=1, leading_dim=0),
                    make_fake_tensor(i32, (mt_s, bn), divisibility=1, leading_dim=1),
                    make_fake_tensor(i32, (mt_s,), divisibility=1, leading_dim=0),
                    make_fake_tensor(i32, (1,), divisibility=1, leading_dim=0),
                    i32(8),
                    i32(512),
                    i32(148),  # sm-count-ok: compile-time symbolic scalar placeholder
                    make_fake_stream(),
                    options="--enable-tvm-ffi",
                )
            return cute.compile(
                _Sm100MoeW13ContigSwiGLU(tm13, bn, bk13, s13, acc_stage=2, evict_w=evict_w),
                make_fake_tensor(bf16, (bn, h_s, mt_s), divisibility=8, leading_dim=1),
                make_fake_tensor(bf16, (ti_s, h_s, e_s), divisibility=8, leading_dim=1),
                make_fake_tensor(bf16, (i_s, bn, mt_s), divisibility=8, leading_dim=0),
                make_fake_tensor(i32, (mt_s,), divisibility=1, leading_dim=0),
                make_fake_tensor(i32, (1,), divisibility=1, leading_dim=0),
                i32(512),
                i32(148),  # sm-count-ok: compile-time symbolic scalar placeholder
                make_fake_stream(),
                options="--enable-tvm-ffi",
            )

        def _build_w2():
            bf16, i32 = cutlass.BFloat16, Int32
            h_s, e_s, i_s, mt_s, ns_s = [cute.sym_int() for _ in range(5)]
            return cute.compile(
                _Sm100MoeW2Vec(128, bn, bk2, s2, acc_stage=2, evict_w=evict_w),
                make_fake_tensor(bf16, (bn, i_s, mt_s), divisibility=8, leading_dim=1),
                make_fake_tensor(bf16, (h_s, i_s, e_s), divisibility=8, leading_dim=1),
                make_fake_tensor(bf16, (ns_s, h_s), divisibility=8, leading_dim=1),
                make_fake_tensor(i32, (mt_s,), divisibility=1, leading_dim=0),
                make_fake_tensor(i32, (mt_s, bn), divisibility=1, leading_dim=1),
                make_fake_tensor(i32, (mt_s,), divisibility=1, leading_dim=0),
                make_fake_tensor(i32, (1,), divisibility=1, leading_dim=0),
                i32(2048),
                i32(148),  # sm-count-ok: compile-time symbolic scalar placeholder
                make_fake_stream(),
                options="--enable-tvm-ffi",
            )

        f13 = load_or_compile_cute_aot(
            key_parts=("sm100_moe_small_m", "w13_v2", mode, tm13, bn, bk13, s13, evict_w),
            source_files=_SOURCE_FILES,
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build_w13,
        )
        f2 = load_or_compile_cute_aot(
            key_parts=("sm100_moe_small_m", "w2_v2", bn, bk2, s2, evict_w),
            source_files=_SOURCE_FILES,
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build_w2,
        )
        pair = (f13, f2)
        _KERNEL_CACHE[key] = pair
        return pair


def supports_cute_small_m(
    hidden: int,
    intermediate: int,
    local_experts: int,
    device: torch.device,
) -> bool:
    """Return True iff the SM100 CuTe small-M swapped-AB path supports this geometry."""
    return (
        _HAS_CUTE_SMALL_M
        and is_sm100(device)
        and hidden % 128 == 0
        and intermediate % 128 == 0
        and local_experts >= 1
    )


def select_small_m_schedule(m: int, local_experts: int, top_k: int) -> tuple[str, int, int, int, bool]:
    """Select (mode, bn, s13, s2, evict_w) purely from runtime tensor geometry."""
    if local_experts == 128 and top_k == 10:
        if m >= 3584:
            return ("contig", 64, 5, 4, False)
        if 768 <= m <= 1536:
            return ("contig", 32, 4, 6, True)
        if 257 <= m <= 512:
            return ("gather", 16, 6, 6, False)
    avg = (m * top_k) / max(1, local_experts)
    if avg <= 2.5:
        return ("gather", 8, 6, 6, True)
    if avg <= 10.0:
        return ("gather", 16, 6, 6, True)
    if avg <= 22.0:
        if m >= 768 and avg >= 18.0:
            return ("contig", 32, 4, 6, True)
        return ("gather", 16, 6, 6, False)
    return ("contig", 64, 4, 4, True)


def sm100_cute_small_m_routed(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    local_experts: int,
    top_k: int,
    hidden: int,
    intermediate: int,
    expert_offset: int = 0,
) -> torch.Tensor:
    """Compute 0-ULP routed expert outputs ``[M, K, H]`` BF16 using SM100 CuTe swapped-AB tcgen05."""
    m = int(hidden_states.shape[0])
    dev = hidden_states.device
    num_slots = m * top_k
    mode, bn, s13, s2, evict_w = select_small_m_schedule(m, local_experts, top_k)
    # Contig gather needs H divisible by 512 (covered by both Qwen3.5 H=2048 and Qwen3.8 H=2560).
    if mode == "contig" and hidden % 512 != 0:
        mode, bn, s13, s2, evict_w = ("gather", 16, 6, 6, False)
    is_contig = mode == "contig"

    if not gate_up_weight.is_contiguous() or not down_weight.is_contiguous():
        raise ValueError("SM100 CuTe small-M MoE requires contiguous gate_up_weight and down_weight")
    if not hidden_states.is_contiguous():
        hidden_states = hidden_states.contiguous()

    max_tiles = max(1, min(num_slots, (num_slots + bn - 1) // bn + local_experts))
    num_sms = sm_count(dev)

    with torch.cuda.device(dev):
        tile_expert = torch.empty((max_tiles,), dtype=torch.int32, device=dev)
        tile_slots = torch.empty((max_tiles, bn), dtype=torch.int32, device=dev)
        tile_lens = torch.empty((max_tiles,), dtype=torch.int32, device=dev)
        num_tiles = torch.empty((1,), dtype=torch.int32, device=dev)
        dst_pos: torch.Tensor | None = None

        if num_slots <= 2048 and not is_contig and local_experts <= 512:
            max_exp = 256 if local_experts <= 256 else 512
            sort_fn = _get_counting_sort_kernel(bn, max_exp)
            sort_fn(
                topk_ids.view(-1),
                tile_expert,
                tile_slots.view(-1),
                tile_lens,
                num_tiles,
                num_slots,
                local_experts,
                expert_offset,
            )
        else:
            spb = 256 if num_slots <= 16384 else 512
            n_tiles = triton.cdiv(num_slots, spb)
            e_bins = max(4, triton.next_power_of_2(local_experts + 1))
            e_pow2 = max(2, triton.next_power_of_2(local_experts))
            block_t = min(16 if e_pow2 >= 512 else 32, max(2, triton.next_power_of_2(n_tiles)))
            tile_counts = torch.empty((n_tiles, local_experts), dtype=torch.int32, device=dev)
            exp_counts = torch.empty((local_experts,), dtype=torch.int32, device=dev)
            exp_starts = torch.empty((local_experts,), dtype=torch.int32, device=dev)
            dst_pos = torch.empty((num_slots if is_contig else 1,), dtype=torch.int32, device=dev)

            _sort_hist_pdl_kernel[(n_tiles,)](
                topk_ids.view(-1),
                tile_counts,
                num_slots,
                E=local_experts,
                SLOTS_PER_TILE=spb,
                E_BINS=e_bins,
                EXPERT_OFFSET=expert_offset,
                launch_pdl=True,
            )
            _tile_sort_scan_pdl_kernel[(1,)](
                tile_counts,
                exp_counts,
                exp_starts,
                num_tiles,
                n_tiles,
                E=local_experts,
                E_POW2=e_pow2,
                BLOCK_T=block_t,
                BN=bn,
                num_warps=4,
                launch_pdl=True,
            )
            _sort_scatter_dst_pdl_kernel[(max(n_tiles, local_experts),)](
                topk_ids.view(-1),
                tile_counts,
                exp_counts,
                exp_starts,
                tile_expert,
                tile_slots.view(-1),
                tile_lens,
                dst_pos,
                num_slots,
                n_tiles,
                E=local_experts,
                SLOTS_PER_BLOCK=spb,
                BN=bn,
                STORE_DST_POS=is_contig,
                EXPERT_OFFSET=expert_offset,
                launch_pdl=True,
            )
            del tile_counts, exp_counts, exp_starts

        tm13 = 128 if (is_contig and bn == 64 and not evict_w and intermediate % 128 == 0) else 64
        bk13 = 64 if tm13 == 128 else 128
        bk2 = 64 if bn == 32 else 128
        f13, f2 = _get_w13_w2_kernels(
            mode, bn, s13, s2, evict_w, tm13=tm13, bk13=bk13, bk2=bk2,
        )
        act_pad = torch.empty((max_tiles, bn, intermediate), dtype=torch.bfloat16, device=dev)
        grid_w13 = max(1, min(num_sms, max_tiles * (intermediate // tm13)))
        if is_contig:
            assert dst_pos is not None
            x_pad = torch.empty((max_tiles, bn, hidden), dtype=torch.bfloat16, device=dev)
            block_h = 1024 if hidden >= 1024 else 512
            _gather_x_by_token_kernel[(m, triton.cdiv(hidden, block_h))](
                hidden_states,
                dst_pos,
                x_pad.view(-1, hidden),
                H=hidden,
                K_TOP=top_k,
                BLOCK_H=block_h,
                UNMASKED=(hidden % block_h == 0),
                num_warps=4,
                launch_pdl=True,
            )
            del dst_pos
            f13(
                x_pad.permute(1, 2, 0),
                gate_up_weight.permute(1, 2, 0),
                act_pad.permute(2, 1, 0),
                tile_expert,
                num_tiles,
                intermediate,
                grid_w13,
            )
            del x_pad
        else:
            f13(
                hidden_states,
                gate_up_weight.permute(1, 2, 0),
                act_pad.permute(2, 1, 0),
                tile_expert,
                tile_slots,
                tile_lens,
                num_tiles,
                top_k,
                intermediate,
                grid_w13,
            )

        routed = torch.empty((m, top_k, hidden), dtype=torch.bfloat16, device=dev)
        grid_w2 = max(1, min(num_sms, max_tiles * (hidden // 128)))
        f2(
            act_pad.permute(1, 2, 0),
            down_weight.permute(1, 2, 0),
            routed.view(num_slots, hidden),
            tile_expert,
            tile_slots,
            tile_lens,
            num_tiles,
            hidden,
            grid_w2,
        )
        del act_pad, tile_expert, tile_slots, tile_lens, num_tiles
        return routed


__all__ = [
    "_HAS_CUTE_SMALL_M",
    "select_small_m_schedule",
    "sm100_cute_small_m_routed",
    "supports_cute_small_m",
]
