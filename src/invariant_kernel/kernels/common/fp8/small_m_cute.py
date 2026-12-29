# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 CuTe DSL small-M fused persistent swapped-AB FP8 W8A8 SwiGLU MoE kernels.

Preserves exact ``0-ULP`` (``diff_bits == 0``) bitwise parity with DeepGEMM
``m_grouped_fp8_gemm_nt_contiguous`` (``1x128`` act / ``128x128`` weight,
packed ``INT32`` UE8M0 scales) while eliminating small-M padding bloat,
``a1_fp8`` scatter materialization, ``ensure_zero_padding``, the standalone
``gate_up`` BF16 round-trip + ``swiglu_quant`` launch, and the ``W13 -> W2``
tail-wave serialization barrier:

1. **Fused 1-CTA Sort + Parallel 1x128 Act Quant + Invalid-Slot Zeroing** (``_Sm100Fp8MoeSortQuant``):
   CTA 0 runs a direct-atomic SMEM counting sort (``E_local <= 512``,
   register-caching ``mIds`` for ``num_slots <= 2048`` and using a 1-barrier
   4-warp scan when ``E_local <= 128``) producing tile metadata
   ``(tile_expert, tile_slots, tile_lens, tile_done=0, num_tiles=[n_active, 0],
   inv_flat)``, while quant CTAs simultaneously quantize unique BF16 tokens
   once via quarter-warp 128-bit bit-exact UE8M0 (skipped when ``prequant_x``
   is provided; invalid ``top_k == 1`` padding rows are skipped warp-uniformly)
   and optional zeroing CTAs clear invalid ``routed`` rows in parallel (2 warps
   per slot, 128-bit coalesced, skipping valid slots warp-uniformly) so
   ``mask_invalid=True`` needs no separate ``routed.zero_()`` kernel.
   Entry-level PDL launches ``FusedW13W2`` early so SMEM/mbarrier init and TMEM
   allocation overlap with ``SortQuant``.
2. **Fused Persistent W13 (Gather + SwiGLU + 1x128 Quant) + Dynamic Dual-N W2**
   (``_Sm100Fp8MoeFusedW13W2``):
   Single resident persistent ``tcgen05.CtaGroup.ONE`` ``MmaMXF8F6F4Op`` kernel
   (``TM=128, BN in {8, 16, 32, 64}, BK=128, sf_vec_size=32``) that runs W13
   tiles first (hoisted-row single-shot 128B ``tma_gather4_load`` on ``x_fp8``,
   exact ``0-ULP`` SwiGLU matching ``_swiglu_bf16_x8``, in-epilogue ``1x128``
   UE8M0 quantization skipping padding rows ``>= t_len``, release-scoped
   per-tile completion counter ``tile_done``) and immediately transitions
   early-finishing CTAs into a dynamic Dual-N (``2x128`` output cols sharing
   L2-hot ``act_q``/``act_s``) W2 work queue, eliminating the W13 tail-wave
   bubble and scattering coalesced 128-bit BF16 rows directly into
   ``routed[slot, H]`` via a doubled W2 epilogue buffer with PDL chaining into
   combine.
3. **Low-M Persistent Cluster-2 Gate||Up + Adaptive W2**
   (``_Sm100Fp8MoeFusedW13W2Cluster2``):
   For ultra-low-M decode (``BN=8, H % 256 == 0``, ``avg <= 0.12`` or
   single-shot EP ``avg <= 0.5`` where active experts ``<= 12`` underutilize
   SM100 SMs), launches a ``cluster=(2, 1, 1)`` resident kernel splitting W13
   Gate (rank 0) || Up (rank 1) across 2x SMs with ``BK=256`` (``5`` stages)
   and Warp-0 SF || Warp-5 TMA overlap (``PipelineAsyncUmma``), fusing Up->Gate
   via DSMEM, then dynamically executing zero-inner-branch Single-N W2
   (``10`` stages, 20 CTAs/expert when ``active_tiles * num_n_w2 <= grid_x``)
   or Dual-N W2 (``5`` stages reusing the same 160 KB SMEM ring).
"""

import contextlib
from pathlib import Path
import threading
from typing import Any

import torch

from ..arch import is_sm100, sm_count as _arch_sm_count
from ..cute_aot_cache import load_or_compile_cute_aot
from .quant import fp8_quantize_act_1x128

_EVICT_FIRST: int = 0x12F0000000000000
_EVICT_LAST: int = 0x14F0000000000000
_FP8_SMALL_M_MAX_EXPERTS: int = 512
_FP8_SMALL_M_MAX_SLOTS: int = 16384
_FP8_SMALL_M_MAX_AVG: float = 28.0

_COMPILE_LOCK = threading.Lock()
_CUTE_CLASSES_HOLDER: list[Any] = [None]
_RUNNER_CACHE: dict[tuple[Any, ...], Any] = {}


def _source_files() -> tuple[Path, ...]:
    here = Path(__file__).resolve()
    common_dir = here.parent.parent
    return (
        here,
        here.parent / "moe.py",
        common_dir / "cute_ptx_math.py",
        common_dir / "cute_ptx_mem.py",
    )


def _build_cute_classes() -> tuple[Any, Any, Any]:
    """Lazily construct SM100 CuTe DSL FP8 small-M MoE kernel classes."""
    cached = _CUTE_CLASSES_HOLDER[0]
    if cached is not None:
        return cached

    import cutlass
    import cutlass.cute as cute
    from cutlass import Boolean, Float32, Int32, Int64, Uint8, Uint32, const_expr
    from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
    import cutlass.pipeline as pipeline
    from cutlass.utils import LayoutEnum
    import cutlass.utils.blackwell_helpers as sm100_utils
    import cutlass.utils.blockscaled_layout as blockscaled_utils
    from quack import copy_utils
    from quack.pipeline import (
        PipelineAsyncUmma,
        PipelineTmaUmma,
        PipelineUmmaAsync,
        mbarrier_acquire_cluster,
        mbarrier_arrive_release_cluster,
        prims as pipeline_prims,
    )

    from ..cute_ptx_math import (
        abs_f32,
        add_rn,
        div_full,
        ex2_noftz,
        fma_rn,
        fp8_pack_qwarp_exps,
        fp8_quant16_bf16_qwarp_ue8m0,
        fp8_ue8m0_from_4_warp_max as _fp8_sm_ue8m0_from_4_warp_max,
        ld_shared_cluster_f32,
        max_f32,
        mul_rn,
        rcp_approx_noftz_f32,
        round_bf16_f32,
        shfl_idx_s32,
        shfl_up_s32,
        syncwarp,
        warp_redux_max_f32,
    )
    from ..cute_ptx_mem import (
        cvt_f32_to_e4m3_st_shared as _fp8_sm_cvt_f32_to_e4m3_st_shared,
        global_atomic_add_rel_gpu_u32 as _fp8_sm_global_atomic_add_rel_gpu_u32,
        global_atomic_add_u32 as _fp8_sm_global_atomic_add_u32,
        ld_global_acq_gpu_u32 as _fp8_sm_ld_global_acq_gpu_u32,
        ld_global_s32,
        ld_global_v4_u32,
        ld_shared_s32,
        ld_shared_v4_f32,
        ld_shared_v4_u32,
        mapa_shared_cluster_u32 as _fp8_sm_mapa_shared_u32,
        smem_atomic_add_s32 as _fp8_sm_smem_atomic_add_s32,
        st_global_u32,
        st_global_v4_u32,
        st_shared_bf16_from_f32 as _fp8_sm_st_shared_bf16_from_f32,
        st_shared_f32,
        st_shared_s32,
        st_shared_u32,
        st_shared_v4_u32 as _fp8_sm_st_shared_v4_u32,
    )

    class _Sm100Fp8MoeSortQuant:
        """Single-launch fused 1-CTA counting sort + parallel 1x128 act quant + invalid-slot zeroing."""

        def __init__(
            self,
            bn: int,
            do_quant: bool,
            zero_invalid: bool = False,
            use_pdl: bool = True,
        ):
            self.bn = int(bn)
            self.do_quant = bool(do_quant)
            self.zero_invalid = bool(zero_invalid)
            self.use_pdl = bool(use_pdl)
            self.threads = 512
            self.warps = 16
            self.warps_per_slot = 2
            self.max_experts = _FP8_SMALL_M_MAX_EXPERTS

        @cute.jit
        def __call__(
            self,
            mIds: cute.Tensor,
            mTileExpert: cute.Tensor,
            mTileSlotsFlat: cute.Tensor,
            mTileLens: cute.Tensor,
            mTileDone: cute.Tensor,
            mNumTiles: cute.Tensor,  # [2]: [0] = num_active_tiles, [1] = w2_counter (0)
            mInvFlat: cute.Tensor,
            mX: cute.Tensor,
            mXfp8: cute.Tensor,
            mXscale: cute.Tensor,
            mRouted: cute.Tensor,
            num_tokens: Int32,
            num_slots: Int32,
            hidden: Int32,
            num_experts: Int32,
            expert_offset: Int32,
            xs_stride_k: Int64,
            grid_quant: Int32,
            grid_total: Int32,
            stream,
        ):
            self.kernel(
                mIds,
                mTileExpert,
                mTileSlotsFlat,
                mTileLens,
                mTileDone,
                mNumTiles,
                mInvFlat,
                mX,
                mXfp8,
                mXscale,
                mRouted,
                num_tokens,
                num_slots,
                hidden,
                num_experts,
                expert_offset,
                xs_stride_k,
                grid_quant,
            ).launch(
                grid=(grid_total, 1, 1),
                block=(self.threads, 1, 1),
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
            mTileDone,
            mNumTiles,
            mInvFlat,
            mX,
            mXfp8,
            mXscale,
            mRouted,
            num_tokens: Int32,
            num_slots: Int32,
            hidden: Int32,
            num_experts: Int32,
            expert_offset: Int32,
            xs_stride_k: Int64,
            grid_quant: Int32,
        ):
            bidx, _, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            warp_id = tidx >> Int32(5)
            lane_id = tidx & Int32(31)

            smem_ptr = cute.arch.alloc_smem(Uint8, (self.max_experts + 32) * 4, alignment=128)
            s_count_u32 = Uint32(smem_ptr.toint())
            s_wsum_u32 = s_count_u32 + Uint32(self.max_experts * 4)

            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
                # Launch dependent FusedW13W2 early so its CTA startup, SMEM/mbarrier
                # init, sSFB zeroing, and TMEM allocation overlap with SortQuant;
                # FusedW13W2 blocks on griddepcontrol_wait() before reading SortQuant outputs.
                cute.arch.griddepcontrol_launch_dependents()

            ids_base = mIds.iterator.toint()
            if bidx == Int32(0):
                te_base = mTileExpert.iterator.toint()
                ts_base = mTileSlotsFlat.iterator.toint()
                tl_base = mTileLens.iterator.toint()
                td_base = mTileDone.iterator.toint()
                nt_base = mNumTiles.iterator.toint()
                inv_base = mInvFlat.iterator.toint()

                if tidx < num_experts:
                    st_shared_s32(s_count_u32 + Uint32(tidx * Int32(4)), Int32(0))
                cute.arch.barrier()

                # Direct SMEM atomic histogram; cache up to 4 slots/thread (num_slots <= 2048)
                # in registers to avoid reading mIds twice during decode.
                num_slots64 = Int64(num_slots)
                small_cached = num_slots <= Int32(self.threads * 4)
                e0 = Int32(-1)
                e1 = Int32(-1)
                e2 = Int32(-1)
                e3 = Int32(-1)
                if small_cached:
                    i0 = Int64(tidx)
                    if i0 < num_slots64:
                        r0 = ld_global_s32(ids_base + i0 * Int64(4))
                        ev0 = r0 - expert_offset
                        if (r0 >= Int32(0)) & (ev0 >= Int32(0)) & (ev0 < num_experts):
                            e0 = ev0
                            _fp8_sm_smem_atomic_add_s32(s_count_u32, ev0, Int32(1))
                    i1 = i0 + Int64(self.threads)
                    if i1 < num_slots64:
                        r1 = ld_global_s32(ids_base + i1 * Int64(4))
                        ev1 = r1 - expert_offset
                        if (r1 >= Int32(0)) & (ev1 >= Int32(0)) & (ev1 < num_experts):
                            e1 = ev1
                            _fp8_sm_smem_atomic_add_s32(s_count_u32, ev1, Int32(1))
                    i2 = i0 + Int64(self.threads * 2)
                    if i2 < num_slots64:
                        r2 = ld_global_s32(ids_base + i2 * Int64(4))
                        ev2 = r2 - expert_offset
                        if (r2 >= Int32(0)) & (ev2 >= Int32(0)) & (ev2 < num_experts):
                            e2 = ev2
                            _fp8_sm_smem_atomic_add_s32(s_count_u32, ev2, Int32(1))
                    i3 = i0 + Int64(self.threads * 3)
                    if i3 < num_slots64:
                        r3 = ld_global_s32(ids_base + i3 * Int64(4))
                        ev3 = r3 - expert_offset
                        if (r3 >= Int32(0)) & (ev3 >= Int32(0)) & (ev3 < num_experts):
                            e3 = ev3
                            _fp8_sm_smem_atomic_add_s32(s_count_u32, ev3, Int32(1))
                else:
                    s_idx = Int64(tidx)
                    while s_idx < num_slots64:
                        raw_e = ld_global_s32(ids_base + s_idx * Int64(4))
                        e = raw_e - expert_offset
                        if (raw_e >= Int32(0)) & (e >= Int32(0)) & (e < num_experts):
                            _fp8_sm_smem_atomic_add_s32(s_count_u32, e, Int32(1))
                        s_idx = s_idx + Int64(self.threads)
                cute.arch.barrier()

                cnt = Int32(0)
                n_t = Int32(0)
                if tidx < num_experts:
                    cnt = ld_shared_s32(s_count_u32 + Uint32(tidx * Int32(4)))
                    n_t = (cnt + Int32(self.bn - 1)) // Int32(self.bn)

                # Inclusive prefix sum across 16 warps (512 experts max).
                val = n_t
                for sh in cutlass.range_constexpr(5):
                    off = Int32(1 << sh)
                    other = shfl_up_s32(val, off)
                    if lane_id >= off:
                        val = val + other
                if lane_id == Int32(31):
                    st_shared_s32(s_wsum_u32 + Uint32(warp_id * Int32(4)), val)
                cute.arch.barrier()

                w_prefix = Int32(0)
                if num_experts <= Int32(128):
                    # 1-barrier 4-warp scan for E_local <= 128 (Q38 EP4 / Gemma4).
                    ws0 = ld_shared_s32(s_wsum_u32 + Uint32(0))
                    ws1 = ld_shared_s32(s_wsum_u32 + Uint32(4))
                    ws2 = ld_shared_s32(s_wsum_u32 + Uint32(8))
                    ws3 = ld_shared_s32(s_wsum_u32 + Uint32(12))
                    if warp_id == Int32(1):
                        w_prefix = ws0
                    elif warp_id == Int32(2):
                        w_prefix = ws0 + ws1
                    elif warp_id == Int32(3):
                        w_prefix = ws0 + ws1 + ws2
                    if tidx == Int32(0):
                        st_global_u32(nt_base, Uint32(ws0 + ws1 + ws2 + ws3))
                        st_global_u32(nt_base + Int64(4), Uint32(0))
                else:
                    if warp_id == Int32(0):
                        wv = Int32(0)
                        if lane_id < Int32(self.warps):
                            wv = ld_shared_s32(s_wsum_u32 + Uint32(lane_id * Int32(4)))
                        for sh in cutlass.range_constexpr(4):
                            off = Int32(1 << sh)
                            ow = shfl_up_s32(wv, off)
                            if lane_id >= off:
                                wv = wv + ow
                        if lane_id < Int32(self.warps):
                            st_shared_s32(s_wsum_u32 + Uint32(lane_id * Int32(4)), wv)
                        if lane_id == Int32(self.warps - 1):
                            st_global_u32(nt_base, Uint32(wv))
                            st_global_u32(nt_base + Int64(4), Uint32(0))
                    cute.arch.barrier()
                    if warp_id > Int32(0):
                        w_prefix = ld_shared_s32(
                            s_wsum_u32 + Uint32((warp_id - Int32(1)) * Int32(4))
                        )
                t_start = w_prefix + val - n_t
                if tidx < num_experts:
                    st_shared_s32(s_count_u32 + Uint32(tidx * Int32(4)), t_start * Int32(self.bn))
                    lt = Int32(0)
                    while lt < n_t:
                        t_idx = Int64(t_start + lt)
                        st_global_u32(te_base + t_idx * Int64(4), Uint32(tidx))
                        rem = cnt - lt * Int32(self.bn)
                        tlen = Int32(self.bn) if rem > Int32(self.bn) else rem
                        st_global_u32(tl_base + t_idx * Int64(4), Uint32(tlen))
                        st_global_u32(td_base + t_idx * Int64(4), Uint32(0))
                        lt = lt + Int32(1)
                cute.arch.barrier()

                # Direct SMEM atomic scatter into tile_slots + inv_flat (s_idx if valid else -1).
                if small_cached:
                    i0 = Int64(tidx)
                    if i0 < num_slots64:
                        if e0 >= Int32(0):
                            pos0 = Int64(_fp8_sm_smem_atomic_add_s32(s_count_u32, e0, Int32(1)))
                            st_global_u32(ts_base + pos0 * Int64(4), Uint32(Int32(i0)))
                            st_global_u32(inv_base + i0 * Int64(4), Uint32(Int32(i0)))
                        else:
                            st_global_u32(inv_base + i0 * Int64(4), Uint32(Int32(-1)))
                    i1 = i0 + Int64(self.threads)
                    if i1 < num_slots64:
                        if e1 >= Int32(0):
                            pos1 = Int64(_fp8_sm_smem_atomic_add_s32(s_count_u32, e1, Int32(1)))
                            st_global_u32(ts_base + pos1 * Int64(4), Uint32(Int32(i1)))
                            st_global_u32(inv_base + i1 * Int64(4), Uint32(Int32(i1)))
                        else:
                            st_global_u32(inv_base + i1 * Int64(4), Uint32(Int32(-1)))
                    i2 = i0 + Int64(self.threads * 2)
                    if i2 < num_slots64:
                        if e2 >= Int32(0):
                            pos2 = Int64(_fp8_sm_smem_atomic_add_s32(s_count_u32, e2, Int32(1)))
                            st_global_u32(ts_base + pos2 * Int64(4), Uint32(Int32(i2)))
                            st_global_u32(inv_base + i2 * Int64(4), Uint32(Int32(i2)))
                        else:
                            st_global_u32(inv_base + i2 * Int64(4), Uint32(Int32(-1)))
                    i3 = i0 + Int64(self.threads * 3)
                    if i3 < num_slots64:
                        if e3 >= Int32(0):
                            pos3 = Int64(_fp8_sm_smem_atomic_add_s32(s_count_u32, e3, Int32(1)))
                            st_global_u32(ts_base + pos3 * Int64(4), Uint32(Int32(i3)))
                            st_global_u32(inv_base + i3 * Int64(4), Uint32(Int32(i3)))
                        else:
                            st_global_u32(inv_base + i3 * Int64(4), Uint32(Int32(-1)))
                else:
                    s_idx = Int64(tidx)
                    while s_idx < num_slots64:
                        raw_e = ld_global_s32(ids_base + s_idx * Int64(4))
                        e = raw_e - expert_offset
                        if (raw_e >= Int32(0)) & (e >= Int32(0)) & (e < num_experts):
                            pos = Int64(_fp8_sm_smem_atomic_add_s32(s_count_u32, e, Int32(1)))
                            st_global_u32(ts_base + pos * Int64(4), Uint32(Int32(s_idx)))
                            st_global_u32(inv_base + s_idx * Int64(4), Uint32(Int32(s_idx)))
                        else:
                            st_global_u32(inv_base + s_idx * Int64(4), Uint32(Int32(-1)))
                        s_idx = s_idx + Int64(self.threads)
            elif bidx <= grid_quant:
                if const_expr(self.do_quant):
                    # Parallel quarter-warp 1x128 BF16 -> FP8 E4M3 + packed INT32 UE8M0 quantization.
                    k_blocks = hidden >> Int32(7)
                    s_cols = (k_blocks + Int32(3)) >> Int32(2)
                    task_id = (bidx - Int32(1)) * Int32(self.warps) + warp_id
                    tok = Int64(task_id // s_cols)
                    k4 = Int64(task_id % s_cols)
                    if tok < Int64(num_tokens):
                        # When top_k == 1 (num_slots == num_tokens, e.g. EP All-to-All padded receive
                        # buffers), skip invalid padding rows warp-uniformly without touching HBM.
                        need_quant = Boolean(True)
                        if num_slots == num_tokens:
                            raw_e = ld_global_s32(ids_base + tok * Int64(4))
                            e = raw_e - expert_offset
                            need_quant = (raw_e >= Int32(0)) & (e >= Int32(0)) & (e < num_experts)
                        if need_quant:
                            qw_id = lane_id >> Int32(3)
                            qw_lane = lane_id & Int32(7)
                            k64 = Int64(hidden)
                            kb64 = Int64(k_blocks)
                            x_row_base = mX.iterator.toint() + tok * (k64 << Int64(1))
                            q_row_base = mXfp8.iterator.toint() + tok * k64
                            s_addr = mXscale.iterator.toint() + (k4 * xs_stride_k + tok) * Int64(4)

                            k_blk = (k4 << Int64(2)) + Int64(qw_id)
                            u0, u1, u2, u3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                            u4, u5, u6, u7 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                            if k_blk < kb64:
                                x_ptr = x_row_base + (k_blk << Int64(8)) + Int64(qw_lane << Int32(5))
                                u0, u1, u2, u3 = ld_global_v4_u32(x_ptr)
                                u4, u5, u6, u7 = ld_global_v4_u32(x_ptr + Int64(16))
                            q0, q1, q2, q3, e_raw = fp8_quant16_bf16_qwarp_ue8m0(
                                u0, u1, u2, u3, u4, u5, u6, u7
                            )
                            e_val = Uint32(0)
                            if k_blk < kb64:
                                st_global_v4_u32(
                                    q_row_base + (k_blk << Int64(7)) + Int64(qw_lane << Int32(4)),
                                    q0,
                                    q1,
                                    q2,
                                    q3,
                                )
                                e_val = e_raw
                            packed = fp8_pack_qwarp_exps(e_val)
                            if lane_id == Int32(0):
                                st_global_u32(s_addr, packed)
            else:
                if const_expr(self.zero_invalid):
                    # Parallel invalid-slot zeroing of mRouted (2 warps/slot, 128-bit coalesced)
                    # overlapped with CTA 0's sort and preserving SortQuant -> FusedW13W2 PDL.
                    slots_per_cta = const_expr(self.warps // self.warps_per_slot)
                    wps = const_expr(self.warps_per_slot)
                    z_cta = bidx - grid_quant - Int32(1)
                    slot_local = warp_id // Int32(wps)
                    sub_w = warp_id - slot_local * Int32(wps)
                    slot = z_cta * Int32(slots_per_cta) + slot_local
                    if slot < num_slots:
                        raw_e = ld_global_s32(ids_base + Int64(slot) * Int64(4))
                        e = raw_e - expert_offset
                        is_valid = (raw_e >= Int32(0)) & (e >= Int32(0)) & (e < num_experts)
                        if not is_valid:
                            row_bytes = Int64(hidden) * Int64(2)
                            row_ptr = mRouted.iterator.toint() + Int64(slot) * row_bytes
                            z0 = Uint32(0)
                            tid_in_slot = sub_w * Int32(32) + lane_id
                            off = Int64(tid_in_slot << Int32(4))
                            step = Int64(wps * 512)
                            while off < row_bytes:
                                st_global_v4_u32(row_ptr + off, z0, z0, z0, z0)
                                off = off + step

    from .moe import build_situ_bf16_scalar, build_swiglu_limit_bf16_scalar

    _situ_bf16_scalar = build_situ_bf16_scalar()
    _swiglu_limit_bf16_scalar = build_swiglu_limit_bf16_scalar()

    class _Sm100Fp8MoeFusedW13W2:
        """Persistent swapped-AB MmaMXF8F6F4Op W13 (SwiGLU/SiTU+Quant) -> dynamic Dual-N W2 -> scatter."""

        def __init__(
            self,
            bn: int,
            ab_stage: int,
            acc_stage: int = 2,
            evict_w: bool = True,
            use_pdl: bool = True,
            gate_softcap: float = 0.0,
            up_softcap: float = 0.0,
            swiglu_limit: float = 0.0,
        ):
            self.tm = 128
            self.bn = int(bn)
            self.bk = 128
            self.mma_tiler = (self.tm, self.bn, self.bk)
            self.ab_stage = int(ab_stage)
            self.acc_stage = int(acc_stage)
            self.work_stages = 4
            self.evict_w = bool(evict_w)
            self.use_pdl = bool(use_pdl)
            self.gate_softcap = float(gate_softcap)
            self.up_softcap = float(up_softcap)
            self.swiglu_limit = float(swiglu_limit)
            self.use_situ = (self.gate_softcap > 0.0) or (self.up_softcap > 0.0)
            self.use_swiglu_limit = self.swiglu_limit > 0.0
            self.threads_per_cta = 192
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.allocator_warp_id = 0
            self.dtype = cutlass.Float8E4M3FN
            self.sf_dtype = cutlass.Float8E8M0FNU
            self.acc_dtype = Float32
            self.out_dtype = cutlass.BFloat16
            self.sf_vec_size = 32
            self.epi_n = min(self.bn, 32)
            self.double_epi = self.bn <= 32

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,          # (M, H) fp8
            mXs: cute.Tensor,         # (M, H_pack) int32
            mW13: cute.Tensor,        # (2*I, H, E) fp8
            mW13s: cute.Tensor,       # (E, 2*I, H_pack) int32
            mW2: cute.Tensor,         # (H, I, E) fp8
            mW2s: cute.Tensor,        # (E, H, I_pack) int32
            mActQ: cute.Tensor,       # (max_tiles, BN, I) fp8
            mActQ3d: cute.Tensor,     # (BN, I, max_tiles) fp8 (permuted view of mActQ)
            mActS: cute.Tensor,       # (max_tiles, I//128, BN) int32
            mRouted: cute.Tensor,     # (M*K, H) bf16
            mTileExpert: cute.Tensor,
            mTileSlots: cute.Tensor,  # (max_tiles, BN) int32
            mTileLens: cute.Tensor,
            mTileDone: cute.Tensor,   # (max_tiles,) int32
            mNumTiles: cute.Tensor,   # (2,) int32
            top_k: Int32,
            inter_size: Int32,
            hidden_size: Int32,
            xs_stride_m: Int64,
            xs_stride_k: Int64,
            w13s_stride_e: Int64,
            w13s_stride_k: Int64,
            w2s_stride_e: Int64,
            w2s_stride_k: Int64,
            grid_ctas: Int32,
            stream,
        ):
            tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
                self.dtype,
                self.dtype,
                OperandMajorMode.K,
                OperandMajorMode.K,
                self.sf_dtype,
                self.sf_vec_size,
                tcgen05.CtaGroup.ONE,
                (self.tm, self.bn),
            )
            cv = cute.make_layout((1, 1, 1, 1))
            a_smem = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.dtype, self.ab_stage)
            b_smem = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.dtype, self.ab_stage)
            sfa_smem = blockscaled_utils.make_smem_layout_sfa(
                tiled_mma, self.mma_tiler, self.sf_vec_size, self.ab_stage
            )
            sfb_smem = blockscaled_utils.make_smem_layout_sfb(
                tiled_mma, self.mma_tiler, self.sf_vec_size, self.ab_stage
            )
            a_one = cute.slice_(a_smem, (None, None, None, 0))
            b_one = cute.slice_(b_smem, (None, None, None, 0))
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            tma_w13, t_w13 = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mW13, a_one, self.mma_tiler, tiled_mma, cv.shape
            )
            tma_w2, t_w2 = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mW2, a_one, self.mma_tiler, tiled_mma, cv.shape
            )
            tma_act, t_act = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mActQ3d, b_one, self.mma_tiler, tiled_mma, cv.shape
            )
            sw128_atom = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, self.dtype)
            x_tma_smem = cute.make_composed_layout(
                sw128_atom.inner, 0, cute.make_layout((1, 128), stride=(128, 1))
            )
            tma_x, _ = cpasync.make_tiled_tma_atom(tma_op, mX, x_tma_smem, (1, 128))
            tx_bytes = 2 * cute.size_in_bytes(self.dtype, a_one) + cute.size_in_bytes(self.dtype, b_one)

            acc_shape = tiled_mma.partition_shape_C((self.tm, self.bn))
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2 * self.acc_stage))
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfa_smem, (None, None, None, 0))
            )
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfb_smem, (None, None, None, 0))
            )
            acc_cols = const_expr(tcgen05.find_tmem_tensor_col_offset(tCtAcc_fake))
            sfa_cols = const_expr(
                tcgen05.find_tmem_tensor_col_offset(
                    cute.make_tensor(
                        cute.make_ptr(self.sf_dtype, 0, cute.AddressSpace.tmem), tCtSFA_layout
                    )
                )
            )
            sfb_cols = const_expr(
                tcgen05.find_tmem_tensor_col_offset(
                    cute.make_tensor(
                        cute.make_ptr(self.sf_dtype, 0, cute.AddressSpace.tmem), tCtSFB_layout
                    )
                )
            )
            raw_cols = const_expr(int(acc_cols) + 2 * int(sfa_cols) + int(sfb_cols))
            num_tmem_cols = const_expr(max(32, 1 << (raw_cols - 1).bit_length()))
            epi_bytes = const_expr((2 if self.double_epi else 1) * self.epi_n * 256)

            @cute.struct
            class SharedStorage:
                sW0: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(a_smem.outer)], 1024]
                sW1: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(a_smem.outer)], 1024]
                sB: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(b_smem.outer)], 1024]
                sSFA0: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sfa_smem)], 128]
                sSFA1: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sfa_smem)], 128]
                sSFB: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sfb_smem)], 128]
                sEpi: cute.struct.Align[cute.struct.MemRange[Uint8, epi_bytes], 128]
                sWarpMax: cute.struct.Align[cute.struct.MemRange[Float32, self.epi_n * 4], 128]
                sSlots: cute.struct.Align[cute.struct.MemRange[Int32, self.bn], 16]
                sW2Id: cute.struct.Align[cute.struct.MemRange[Int32, self.work_stages], 16]
                work_bar: cute.struct.Align[cute.struct.MemRange[Int64, self.work_stages * 2], 16]

            assert SharedStorage.size_in_bytes() <= 227 * 1024
            self.shared_storage = SharedStorage
            self.kernel(
                tiled_mma,
                tma_w13,
                t_w13,
                mW13s,
                tma_w2,
                t_w2,
                mW2s,
                tma_x,
                mX,
                mXs,
                tma_act,
                t_act,
                mActQ,
                mActS,
                mRouted,
                mTileExpert,
                mTileSlots,
                mTileLens,
                mTileDone,
                mNumTiles,
                top_k,
                inter_size,
                hidden_size,
                xs_stride_m,
                xs_stride_k,
                w13s_stride_e,
                w13s_stride_k,
                w2s_stride_e,
                w2s_stride_k,
                cv,
                a_smem,
                b_smem,
                sfa_smem,
                sfb_smem,
                tCtSFA_layout,
                tCtSFB_layout,
                tx_bytes,
                acc_cols,
                sfa_cols,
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
            tma_w13,
            mW13,
            mW13s,
            tma_w2,
            mW2,
            mW2s,
            tma_x,
            mX,
            mXs,
            tma_act,
            mActQ3d,
            mActQ,
            mActS,
            mRouted,
            mTileExpert,
            mTileSlots,
            mTileLens,
            mTileDone,
            mNumTiles,
            top_k: Int32,
            inter_size: Int32,
            hidden_size: Int32,
            xs_stride_m: Int64,
            xs_stride_k: Int64,
            w13s_stride_e: Int64,
            w13s_stride_k: Int64,
            w2s_stride_e: Int64,
            w2s_stride_k: Int64,
            cv,
            a_smem,
            b_smem,
            sfa_smem,
            sfb_smem,
            tCtSFA_layout,
            tCtSFB_layout,
            tx_bytes: cutlass.Constexpr[int],
            acc_cols: cutlass.Constexpr[int],
            sfa_cols: cutlass.Constexpr[int],
            num_tmem_cols: cutlass.Constexpr[int],
        ):
            bidx, _, _ = cute.arch.block_idx()
            grid_x, _, _ = cute.arch.grid_dim()
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane_id = tidx & Int32(31)

            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_w13)
                cpasync.prefetch_descriptor(tma_w2)
                cpasync.prefetch_descriptor(tma_x)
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
            work_pipe = pipeline.PipelineAsync.create(
                num_stages=self.work_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
                barrier_storage=storage.work_bar.data_ptr(),
                defer_sync=True,
            )
            tmem_alloc_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=160)
            tmem_free_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=self.threads_per_cta)
            epi_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=128)
            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=tmem_alloc_bar,
                allocator_warp_id=self.allocator_warp_id,
                is_two_cta=False,
            )

            sf0_base_u32 = Uint32(storage.sSFA0.data_ptr().toint())
            sf1_base_u32 = Uint32(storage.sSFA1.data_ptr().toint())
            sfb_base_u32 = Uint32(storage.sSFB.data_ptr().toint())
            s_epi_u32 = Uint32(storage.sEpi.data_ptr().toint())
            s_wmax_u32 = Uint32(storage.sWarpMax.data_ptr().toint())
            s_slots_u32 = Uint32(storage.sSlots.data_ptr().toint())
            s_w2id_u32 = Uint32(storage.sW2Id.data_ptr().toint())

            # Zero sSFB once at init so padding rows [BN..127] remain finite 0 across all stages.
            if warp_idx == self.tma_warp_id:
                for st_i in cutlass.range_constexpr(self.ab_stage):
                    st_base = sfb_base_u32 + Uint32(st_i * 512)
                    for it in cutlass.range_constexpr(4):
                        st_shared_u32(st_base + Uint32((it * 32 + lane_id) * 4), Uint32(0))

            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()
            tmem.allocate(num_tmem_cols)
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            sW0 = storage.sW0.get_tensor(a_smem.outer, swizzle=a_smem.inner)
            sW1 = storage.sW1.get_tensor(a_smem.outer, swizzle=a_smem.inner)
            sB = storage.sB.get_tensor(b_smem.outer, swizzle=b_smem.inner)
            sSFA0 = storage.sSFA0.get_tensor(sfa_smem)
            sSFA1 = storage.sSFA1.get_tensor(sfa_smem)
            sSFB = storage.sSFB.get_tensor(sfb_smem)
            sB_flat = storage.sB.get_tensor(
                cute.make_layout(
                    (self.bn // 4, 512, self.ab_stage),
                    stride=(512, 1, self.bn * 128),
                )
            )

            num_active_tiles = mNumTiles[0]
            num_n_w13 = inter_size >> Int32(7)
            num_n_w2 = hidden_size >> Int32(7)
            num_n_w2_pairs = (num_n_w2 + Int32(1)) >> Int32(1)
            total_w13 = num_active_tiles * num_n_w13
            total_w2 = num_active_tiles * num_n_w2_pairs
            k13_cnt = hidden_size >> Int32(7)
            k2_cnt = inter_size >> Int32(7)
            m_rows = cute.size(mX, mode=[0])
            thr_mma = tiled_mma.get_slice(0)
            td_base = mTileDone.iterator.toint()
            w2_cnt_addr = mNumTiles.iterator.toint() + Int64(4)

            if warp_idx == self.tma_warp_id:
                tma_x_desc = copy_utils.get_tma_desc_addr(tma_x)
                ab_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stage)
                w13s_base = mW13s.iterator.toint()
                w2s_base = mW2s.iterator.toint()
                xs_base = mXs.iterator.toint()
                acts_base = mActS.iterator.toint()
                lane16 = Uint32(lane_id * Int32(16))

                # ---------------- Phase 1: W13 (Gate + Up sharing gathered X) ----------------
                work_id = bidx
                while work_id < total_w13:
                    m_tile = work_id // num_n_w13
                    n_tile = work_id % num_n_w13
                    expert = mTileExpert[m_tile]
                    t_len = mTileLens[m_tile]
                    b0_row = m_rows
                    if lane_id < Int32(self.bn):
                        if lane_id < t_len:
                            b0_row = mTileSlots[m_tile, lane_id] // top_k
                    b1_row = m_rows
                    if const_expr(self.bn > 32):
                        if (lane_id + Int32(32)) < Int32(self.bn):
                            if (lane_id + Int32(32)) < t_len:
                                b1_row = mTileSlots[m_tile, lane_id + Int32(32)] // top_k

                    # Hoist loop-invariant tma_gather4 row indices out of the K loop.
                    g4_rows = cute.make_rmem_tensor(cute.make_layout((self.bn,), stride=(1,)), Int32)
                    for g4 in cutlass.range_constexpr(self.bn // 4):
                        if const_expr(g4 < 8):
                            g4_rows[g4 * 4 + 0] = shfl_idx_s32(b0_row, Int32(g4 * 4 + 0))
                            g4_rows[g4 * 4 + 1] = shfl_idx_s32(b0_row, Int32(g4 * 4 + 1))
                            g4_rows[g4 * 4 + 2] = shfl_idx_s32(b0_row, Int32(g4 * 4 + 2))
                            g4_rows[g4 * 4 + 3] = shfl_idx_s32(b0_row, Int32(g4 * 4 + 3))
                        else:
                            g4_rows[g4 * 4 + 0] = shfl_idx_s32(b1_row, Int32((g4 - 8) * 4 + 0))
                            g4_rows[g4 * 4 + 1] = shfl_idx_s32(b1_row, Int32((g4 - 8) * 4 + 1))
                            g4_rows[g4 * 4 + 2] = shfl_idx_s32(b1_row, Int32((g4 - 8) * 4 + 2))
                            g4_rows[g4 * 4 + 3] = shfl_idx_s32(b1_row, Int32((g4 - 8) * 4 + 3))

                    mW_e = mW13[None, None, expert]
                    gWg = cute.local_tile(mW_e, cute.select(self.mma_tiler, [0, 2]), (n_tile, None))
                    gWu = cute.local_tile(
                        mW_e, cute.select(self.mma_tiler, [0, 2]), (n_tile + num_n_w13, None)
                    )
                    if const_expr(self.evict_w):
                        copy_Wg = copy_utils.tma_get_block_copy_fn(
                            tma_w13,
                            src_tensor=thr_mma.partition_A(gWg),
                            dst_tensor=sW0,
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                        copy_Wu = copy_utils.tma_get_block_copy_fn(
                            tma_w13,
                            src_tensor=thr_mma.partition_A(gWu),
                            dst_tensor=sW1,
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                    else:
                        copy_Wg = copy_utils.tma_get_block_copy_fn(
                            tma_w13, src_tensor=thr_mma.partition_A(gWg), dst_tensor=sW0
                        )
                        copy_Wu = copy_utils.tma_get_block_copy_fn(
                            tma_w13, src_tensor=thr_mma.partition_A(gWu), dst_tensor=sW1
                        )

                    ws_e_base = w13s_base + Int64(expert) * w13s_stride_e * Int64(4)
                    wg_row_base = (Int64(n_tile) << Int64(7)) + Int64(lane_id)
                    wu_row_base = (Int64(n_tile + num_n_w13) << Int64(7)) + Int64(lane_id)
                    wg_w0, wg_w1, wg_w2, wg_w3 = Int32(0), Int32(0), Int32(0), Int32(0)
                    wu_w0, wu_w1, wu_w2, wu_w3 = Int32(0), Int32(0), Int32(0), Int32(0)
                    b0_xw, b1_xw = Int32(0), Int32(0)

                    for kt in cutlass.range(k13_cnt, unroll=1):
                        st = ab_prod.index
                        ab_pipe.sync_object_empty.wait(st, ab_prod.phase)

                        k_sub = kt & Int32(3)
                        if k_sub == Int32(0):
                            k_pack = Int64(kt >> Int32(2))
                            k_w_off = k_pack * w13s_stride_k
                            wg_p = ws_e_base + (k_w_off + wg_row_base) * Int64(4)
                            wu_p = ws_e_base + (k_w_off + wu_row_base) * Int64(4)
                            wg_w0 = ld_global_s32(wg_p)
                            wg_w1 = ld_global_s32(wg_p + Int64(128))
                            wg_w2 = ld_global_s32(wg_p + Int64(256))
                            wg_w3 = ld_global_s32(wg_p + Int64(384))
                            wu_w0 = ld_global_s32(wu_p)
                            wu_w1 = ld_global_s32(wu_p + Int64(128))
                            wu_w2 = ld_global_s32(wu_p + Int64(256))
                            wu_w3 = ld_global_s32(wu_p + Int64(384))
                            if b0_row < m_rows:
                                b0_xw = ld_global_s32(
                                    xs_base
                                    + (Int64(b0_row) * xs_stride_m + k_pack * xs_stride_k) * Int64(4)
                                )
                            if const_expr(self.bn > 32):
                                if b1_row < m_rows:
                                    b1_xw = ld_global_s32(
                                        xs_base
                                        + (Int64(b1_row) * xs_stride_m + k_pack * xs_stride_k)
                                        * Int64(4)
                                    )

                        k_shift = k_sub << Int32(3)
                        st512 = Uint32(st * Int32(512))
                        _fp8_sm_st_shared_v4_u32(
                            sf0_base_u32 + st512 + lane16,
                            Uint32((wg_w0 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                            Uint32((wg_w1 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                            Uint32((wg_w2 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                            Uint32((wg_w3 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                        )
                        _fp8_sm_st_shared_v4_u32(
                            sf1_base_u32 + st512 + lane16,
                            Uint32((wu_w0 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                            Uint32((wu_w1 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                            Uint32((wu_w2 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                            Uint32((wu_w3 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                        )
                        if lane_id < Int32(self.bn):
                            s_rep = (
                                Uint32((b0_xw >> k_shift) & Int32(0xFF)) * Uint32(0x01010101)
                                if b0_row < m_rows
                                else Uint32(0)
                            )
                            st_shared_u32(sfb_base_u32 + st512 + lane16, s_rep)
                        if const_expr(self.bn > 32):
                            if (lane_id + Int32(32)) < Int32(self.bn):
                                s_rep1 = (
                                    Uint32((b1_xw >> k_shift) & Int32(0xFF)) * Uint32(0x01010101)
                                    if b1_row < m_rows
                                    else Uint32(0)
                                )
                                st_shared_u32(sfb_base_u32 + st512 + lane16 + Uint32(4), s_rep1)

                        cute.arch.fence_proxy("async.shared", space="cta")
                        syncwarp()

                        ab_pipe.sync_object_full.arrive_and_expect_tx(st, tx_bytes)
                        mbar = ab_pipe.producer_get_barrier(ab_prod)
                        copy_Wg(kt, st, tma_bar_ptr=mbar)
                        copy_Wu(kt, st, tma_bar_ptr=mbar)
                        col_idx = kt << Int32(7)
                        for g4 in cutlass.range_constexpr(self.bn // 4):
                            dst_ptr = sB_flat[g4, None, st].iterator
                            with cute.arch.elect_one():
                                copy_utils.tma_gather4_load(
                                    tma_x_desc,
                                    dst_ptr,
                                    mbar,
                                    col_idx,
                                    [
                                        g4_rows[g4 * 4 + 0],
                                        g4_rows[g4 * 4 + 1],
                                        g4_rows[g4 * 4 + 2],
                                        g4_rows[g4 * 4 + 3],
                                    ],
                                )
                        ab_prod.advance()
                    work_id = work_id + grid_x

                # ---------------- Phase 2: Dynamic Dual-N W2 ----------------
                wp_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.work_stages)
                k2_64 = Int64(k2_cnt)
                bn64 = Int64(self.bn)
                keep_going = Boolean(True)
                while keep_going:
                    work_pipe.producer_acquire(wp_prod)
                    if lane_id == Int32(0):
                        w_raw = _fp8_sm_global_atomic_add_u32(w2_cnt_addr, Uint32(1))
                        st_shared_s32(s_w2id_u32 + Uint32(wp_prod.index * Int32(4)), Int32(w_raw))
                    syncwarp()
                    w2_id = ld_shared_s32(s_w2id_u32 + Uint32(wp_prod.index * Int32(4)))
                    work_pipe.producer_commit(wp_prod)
                    wp_prod.advance()
                    if w2_id >= total_w2:
                        keep_going = Boolean(False)
                    else:
                        m_tile = w2_id // num_n_w2_pairs
                        n_pair = w2_id % num_n_w2_pairs
                        n0 = n_pair << Int32(1)
                        n1 = n0 + Int32(1)
                        if n1 >= num_n_w2:
                            n1 = n0

                        td_addr = td_base + Int64(m_tile) * Int64(4)
                        while _fp8_sm_ld_global_acq_gpu_u32(td_addr) < Uint32(num_n_w13):
                            pass
                        syncwarp()

                        expert = mTileExpert[m_tile]
                        mW2_e = mW2[None, None, expert]
                        gW0 = cute.local_tile(mW2_e, cute.select(self.mma_tiler, [0, 2]), (n0, None))
                        gW1 = cute.local_tile(mW2_e, cute.select(self.mma_tiler, [0, 2]), (n1, None))
                        gAct = cute.local_tile(
                            mActQ3d[None, None, m_tile], cute.select(self.mma_tiler, [1, 2]), (0, None)
                        )
                        if const_expr(self.evict_w):
                            copy_W0 = copy_utils.tma_get_block_copy_fn(
                                tma_w2,
                                src_tensor=thr_mma.partition_A(gW0),
                                dst_tensor=sW0,
                                cache_policy=Int64(_EVICT_FIRST),
                            )
                            copy_W1 = copy_utils.tma_get_block_copy_fn(
                                tma_w2,
                                src_tensor=thr_mma.partition_A(gW1),
                                dst_tensor=sW1,
                                cache_policy=Int64(_EVICT_FIRST),
                            )
                        else:
                            copy_W0 = copy_utils.tma_get_block_copy_fn(
                                tma_w2, src_tensor=thr_mma.partition_A(gW0), dst_tensor=sW0
                            )
                            copy_W1 = copy_utils.tma_get_block_copy_fn(
                                tma_w2, src_tensor=thr_mma.partition_A(gW1), dst_tensor=sW1
                            )
                        copy_Act = copy_utils.tma_get_block_copy_fn(
                            tma_act,
                            src_tensor=thr_mma.partition_B(gAct),
                            dst_tensor=sB,
                            cache_policy=Int64(_EVICT_LAST),
                        )

                        w2s_e_base = w2s_base + Int64(expert) * w2s_stride_e * Int64(4)
                        w0_row_base = (Int64(n0) << Int64(7)) + Int64(lane_id)
                        w1_row_base = (Int64(n1) << Int64(7)) + Int64(lane_id)
                        acts_m_base = acts_base + Int64(m_tile) * k2_64 * bn64 * Int64(4)
                        w0_0, w0_1, w0_2, w0_3 = Int32(0), Int32(0), Int32(0), Int32(0)
                        w1_0, w1_1, w1_2, w1_3 = Int32(0), Int32(0), Int32(0), Int32(0)

                        for kt in cutlass.range(k2_cnt, unroll=1):
                            st = ab_prod.index
                            ab_pipe.sync_object_empty.wait(st, ab_prod.phase)

                            k_sub = kt & Int32(3)
                            if k_sub == Int32(0):
                                k_pack = Int64(kt >> Int32(2))
                                k_w_off = k_pack * w2s_stride_k
                                p0 = w2s_e_base + (k_w_off + w0_row_base) * Int64(4)
                                p1 = w2s_e_base + (k_w_off + w1_row_base) * Int64(4)
                                w0_0 = ld_global_s32(p0)
                                w0_1 = ld_global_s32(p0 + Int64(128))
                                w0_2 = ld_global_s32(p0 + Int64(256))
                                w0_3 = ld_global_s32(p0 + Int64(384))
                                w1_0 = ld_global_s32(p1)
                                w1_1 = ld_global_s32(p1 + Int64(128))
                                w1_2 = ld_global_s32(p1 + Int64(256))
                                w1_3 = ld_global_s32(p1 + Int64(384))

                            k_shift = k_sub << Int32(3)
                            st512 = Uint32(st * Int32(512))
                            _fp8_sm_st_shared_v4_u32(
                                sf0_base_u32 + st512 + lane16,
                                Uint32((w0_0 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                                Uint32((w0_1 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                                Uint32((w0_2 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                                Uint32((w0_3 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                            )
                            _fp8_sm_st_shared_v4_u32(
                                sf1_base_u32 + st512 + lane16,
                                Uint32((w1_0 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                                Uint32((w1_1 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                                Uint32((w1_2 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                                Uint32((w1_3 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                            )
                            acts_kt = acts_m_base + Int64(kt) * bn64 * Int64(4)
                            if lane_id < Int32(self.bn):
                                sw = Uint32(ld_global_s32(acts_kt + Int64(lane_id * Int32(4))))
                                st_shared_u32(sfb_base_u32 + st512 + lane16, sw)
                            if const_expr(self.bn > 32):
                                if (lane_id + Int32(32)) < Int32(self.bn):
                                    sw1 = Uint32(
                                        ld_global_s32(acts_kt + Int64((lane_id + Int32(32)) * Int32(4)))
                                    )
                                    st_shared_u32(sfb_base_u32 + st512 + lane16 + Uint32(4), sw1)

                            cute.arch.fence_proxy("async.shared", space="cta")
                            syncwarp()

                            ab_pipe.sync_object_full.arrive_and_expect_tx(st, tx_bytes)
                            mbar = ab_pipe.producer_get_barrier(ab_prod)
                            copy_W0(kt, st, tma_bar_ptr=mbar)
                            copy_W1(kt, st, tma_bar_ptr=mbar)
                            copy_Act(kt, st, tma_bar_ptr=mbar)
                            ab_prod.advance()

            if warp_idx != self.tma_warp_id:
                tmem.wait_for_alloc()
            acc_shape = tiled_mma.partition_shape_C((self.tm, self.bn))
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2 * self.acc_stage))

            if warp_idx == self.mma_warp_id:
                acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
                tCtSFA0 = cute.make_tensor(
                    cute.recast_ptr(acc_tmem_ptr + acc_cols, dtype=self.sf_dtype), tCtSFA_layout
                )
                tCtSFA1 = cute.make_tensor(
                    cute.recast_ptr(acc_tmem_ptr + acc_cols + sfa_cols, dtype=self.sf_dtype),
                    tCtSFA_layout,
                )
                tCtSFB = cute.make_tensor(
                    cute.recast_ptr(acc_tmem_ptr + acc_cols + 2 * sfa_cols, dtype=self.sf_dtype),
                    tCtSFB_layout,
                )
                copy_s2t_sfa0 = copy_utils.s2t_get_copy_fn(sSFA0, tCtSFA0, tcgen05.CtaGroup.ONE)
                copy_s2t_sfa1 = copy_utils.s2t_get_copy_fn(sSFA1, tCtSFA1, tcgen05.CtaGroup.ONE)
                copy_s2t_sfb = copy_utils.s2t_get_copy_fn(sSFB, tCtSFB, tcgen05.CtaGroup.ONE)

                tCrW0 = tiled_mma.make_fragment_A(sW0)
                tCrW1 = tiled_mma.make_fragment_A(sW1)
                tCrB = tiled_mma.make_fragment_B(sB)
                ab_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
                acc_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.acc_stage)
                nkb = cute.size(tCrW0, mode=[2])

                # Phase 1: W13 MMA
                work_id = bidx
                while work_id < total_w13:
                    acc_pipe.producer_acquire(acc_prod)
                    acc_st = acc_prod.index
                    acc_0 = tCtAcc_base[None, None, None, acc_st * 2]
                    acc_1 = tCtAcc_base[None, None, None, acc_st * 2 + 1]
                    peek_f = ab_pipe.consumer_try_wait(ab_cons) if Int32(0) < k13_cnt else Boolean(True)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for kt in cutlass.range(k13_cnt, unroll=1):
                        ab_pipe.consumer_wait(ab_cons, peek_f)
                        st = ab_cons.index
                        copy_s2t_sfa0(st)
                        copy_s2t_sfa1(st)
                        copy_s2t_sfb(st)
                        for kb in cutlass.range_constexpr(nkb):
                            kc = (None, None, kb, st)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB[None, None, kb].iterator)
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA0[None, None, kb].iterator)
                            cute.gemm(tiled_mma, acc_0, tCrW0[kc], tCrB[kc], acc_0)
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA1[None, None, kb].iterator)
                            cute.gemm(tiled_mma, acc_1, tCrW1[kc], tCrB[kc], acc_1)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab_pipe.consumer_release(ab_cons)
                        ab_cons.advance()
                        peek_f = (
                            ab_pipe.consumer_try_wait(ab_cons)
                            if kt + Int32(1) < k13_cnt
                            else Boolean(True)
                        )
                    acc_pipe.producer_commit(acc_prod)
                    acc_prod.advance()
                    work_id = work_id + grid_x

                # Phase 2: Dynamic Dual-N W2 MMA
                wp_mma = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.work_stages)
                keep_going = Boolean(True)
                while keep_going:
                    work_pipe.consumer_wait(wp_mma)
                    w2_id = ld_shared_s32(s_w2id_u32 + Uint32(wp_mma.index * Int32(4)))
                    wp_mma.advance()
                    if w2_id >= total_w2:
                        keep_going = Boolean(False)
                    else:
                        acc_pipe.producer_acquire(acc_prod)
                        acc_st = acc_prod.index
                        acc_0 = tCtAcc_base[None, None, None, acc_st * 2]
                        acc_1 = tCtAcc_base[None, None, None, acc_st * 2 + 1]
                        peek_f = ab_pipe.consumer_try_wait(ab_cons) if Int32(0) < k2_cnt else Boolean(True)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for kt in cutlass.range(k2_cnt, unroll=1):
                            ab_pipe.consumer_wait(ab_cons, peek_f)
                            st = ab_cons.index
                            copy_s2t_sfa0(st)
                            copy_s2t_sfa1(st)
                            copy_s2t_sfb(st)
                            for kb in cutlass.range_constexpr(nkb):
                                kc = (None, None, kb, st)
                                tiled_mma.set(tcgen05.Field.SFB, tCtSFB[None, None, kb].iterator)
                                tiled_mma.set(tcgen05.Field.SFA, tCtSFA0[None, None, kb].iterator)
                                cute.gemm(tiled_mma, acc_0, tCrW0[kc], tCrB[kc], acc_0)
                                tiled_mma.set(tcgen05.Field.SFA, tCtSFA1[None, None, kb].iterator)
                                cute.gemm(tiled_mma, acc_1, tCrW1[kc], tCrB[kc], acc_1)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            ab_pipe.consumer_release(ab_cons)
                            ab_cons.advance()
                            peek_f = (
                                ab_pipe.consumer_try_wait(ab_cons)
                                if kt + Int32(1) < k2_cnt
                                else Boolean(True)
                            )
                        acc_pipe.producer_commit(acc_prod)
                        acc_prod.advance()

                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()

            if warp_idx < 4:
                epi_tile = (self.tm, self.epi_n)
                tCtAcc_base = cute.make_tensor(tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout)
                copy_t2r = sm100_utils.get_tmem_load_op(
                    self.mma_tiler, LayoutEnum.ROW_MAJOR, self.out_dtype, self.acc_dtype, epi_tile, False
                )
                tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
                tiled_t2r = tcgen05.make_tmem_copy(copy_t2r, tAcc_epi[(None, None, 0, 0, 0)])
                thr_t2r = tiled_t2r.get_slice(tidx)
                tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                cAcc = cute.flat_divide(cute.make_identity_tensor((self.tm, self.bn)), epi_tile)
                tTR_cAcc = thr_t2r.partition_D(cAcc)
                r0 = cute.make_rmem_tensor(tTR_cAcc[None, None, None, 0, 0].shape, self.acc_dtype)
                r1 = cute.make_rmem_tensor(r0.shape, self.acc_dtype)
                rY = cute.make_rmem_tensor(cute.make_layout((self.epi_n,)), self.acc_dtype)
                acc_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.acc_stage)

                neg_log2_e = Float32(-1.4426950408889634)
                one_f = Float32(1.0)
                actq_base = mActQ.iterator.toint()
                acts_base = mActS.iterator.toint()
                routed_base = mRouted.iterator.toint()
                inter64 = Int64(inter_size)
                num_n13_64 = Int64(num_n_w13)
                bn64 = Int64(self.bn)
                row_chunk_16 = tidx >> Int32(3)
                col_chunk_16 = (tidx & Int32(7)) << Int32(4)
                row_bytes_w2 = Int64(hidden_size) * Int64(2)
                row_in_chunk_8 = tidx >> Int32(4)
                col_vec_bytes_8 = Int64((tidx & Int32(15)) << Int32(4))
                epi_half_bytes = Uint32(self.epi_n * 256)

                # ---------------- Phase 1 Epilogue: W13 Exact 0-ULP SwiGLU + 1x128 UE8M0 ----------------
                work_id = bidx
                while work_id < total_w13:
                    m_tile = work_id // num_n_w13
                    n_tile = work_id % num_n_w13
                    t_len = mTileLens[m_tile]
                    acc_pipe.consumer_wait(acc_cons)
                    acc_st = acc_cons.index

                    for en in cutlass.range_constexpr(self.bn // self.epi_n):
                        b_off = Int32(en * self.epi_n)
                        cute.copy(tiled_t2r, tTR_tAcc[None, None, None, 0, en, acc_st * 2], r0)
                        cute.copy(tiled_t2r, tTR_tAcc[None, None, None, 0, en, acc_st * 2 + 1], r1)
                        if const_expr(en == (self.bn // self.epi_n) - 1):
                            cute.arch.fence_view_async_tmem_load()
                            acc_pipe.consumer_release(acc_cons)
                            acc_cons.advance()

                        for b in cutlass.range_constexpr(self.epi_n):
                            if (b_off + Int32(b)) < t_len:
                                g_f = round_bf16_f32(r0[b])
                                u_f = round_bf16_f32(r1[b])
                                if const_expr(self.use_situ):
                                    y_f = _situ_bf16_scalar(
                                        g_f, u_f, self.gate_softcap, self.up_softcap
                                    )
                                elif const_expr(self.use_swiglu_limit):
                                    y_f = _swiglu_limit_bf16_scalar(
                                        g_f, u_f, self.swiglu_limit
                                    )
                                else:
                                    s_f = round_bf16_f32(
                                        mul_rn(
                                            g_f,
                                            rcp_approx_noftz_f32(
                                                add_rn(one_f, ex2_noftz(mul_rn(g_f, neg_log2_e)))
                                            ),
                                        )
                                    )
                                    y_f = round_bf16_f32(mul_rn(s_f, u_f))
                                rY[b] = y_f
                                w_max = warp_redux_max_f32(abs_f32(y_f))
                                if lane_id == Int32(0):
                                    st_shared_f32(s_wmax_u32 + Uint32((b * 4 + warp_idx) * 4), w_max)

                        epi_bar.arrive_and_wait()

                        acts_tile_base = (
                            acts_base
                            + ((Int64(m_tile) * num_n13_64 + Int64(n_tile)) * bn64 + Int64(b_off))
                            * Int64(4)
                        )
                        for b in cutlass.range_constexpr(self.epi_n):
                            if (b_off + Int32(b)) < t_len:
                                m0, m1, m2, m3 = ld_shared_v4_f32(s_wmax_u32 + Uint32(b * 16))
                                inv_sc, exp_rep = _fp8_sm_ue8m0_from_4_warp_max(m0, m1, m2, m3)
                                _fp8_sm_cvt_f32_to_e4m3_st_shared(
                                    s_epi_u32 + Uint32(b * 128 + tidx),
                                    mul_rn(rY[b], inv_sc),
                                )
                                if tidx == Int32(b):
                                    st_global_u32(acts_tile_base + Int64(b * 4), exp_rep)
                            else:
                                if tidx == Int32(b):
                                    st_global_u32(acts_tile_base + Int64(b * 4), Uint32(0))

                        epi_bar.arrive_and_wait()

                        actq_tile_base = (
                            actq_base
                            + (Int64(m_tile) * bn64 + Int64(b_off)) * inter64
                            + Int64(n_tile * Int32(128) + col_chunk_16)
                        )
                        for b0 in cutlass.range_constexpr(0, self.epi_n, 16):
                            b_loc = Int32(b0) + row_chunk_16
                            if (b_loc < Int32(self.epi_n)) & ((b_off + b_loc) < t_len):
                                v0, v1, v2, v3 = ld_shared_v4_u32(
                                    s_epi_u32 + Uint32(b_loc * Int32(128) + col_chunk_16)
                                )
                                st_global_v4_u32(
                                    actq_tile_base + Int64(b_loc) * inter64, v0, v1, v2, v3
                                )

                        # Order Phase 1 generic global stores before async-proxy TMA reads in Phase 2.
                        cute.arch.fence_proxy("async.global")
                        epi_bar.arrive_and_wait()

                    # Publish completed n_tile of m_tile to L2/GMEM for Phase 2 W2 consumers.
                    if tidx == Int32(0):
                        _fp8_sm_global_atomic_add_rel_gpu_u32(
                            td_base + Int64(m_tile) * Int64(4), Uint32(1)
                        )
                    work_id = work_id + grid_x

                # ---------------- Phase 2 Epilogue: Dual-N W2 Coalesced Scatter ----------------
                wp_epi = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.work_stages)
                keep_going = Boolean(True)
                while keep_going:
                    work_pipe.consumer_wait(wp_epi)
                    w2_id = ld_shared_s32(s_w2id_u32 + Uint32(wp_epi.index * Int32(4)))
                    if w2_id >= total_w2:
                        work_pipe.consumer_release(wp_epi)
                        wp_epi.advance()
                        keep_going = Boolean(False)
                    else:
                        m_tile = w2_id // num_n_w2_pairs
                        n_pair = w2_id % num_n_w2_pairs
                        n0 = n_pair << Int32(1)
                        n1 = n0 + Int32(1)
                        t_len = mTileLens[m_tile]
                        n0_base_bytes = Int64(n0 * Int32(128)) * Int64(2)
                        n1_base_bytes = Int64(n1 * Int32(128)) * Int64(2)
                        if tidx < Int32(self.bn):
                            s_val = mTileSlots[m_tile, tidx] if tidx < t_len else Int32(-1)
                            st_shared_s32(s_slots_u32 + Uint32(tidx * Int32(4)), s_val)
                        acc_pipe.consumer_wait(acc_cons)
                        acc_st = acc_cons.index

                        for en in cutlass.range_constexpr(self.bn // self.epi_n):
                            b_off = Int32(en * self.epi_n)
                            cute.copy(tiled_t2r, tTR_tAcc[None, None, None, 0, en, acc_st * 2], r0)
                            cute.copy(tiled_t2r, tTR_tAcc[None, None, None, 0, en, acc_st * 2 + 1], r1)
                            if const_expr(en == (self.bn // self.epi_n) - 1):
                                cute.arch.fence_view_async_tmem_load()
                                acc_pipe.consumer_release(acc_cons)
                                acc_cons.advance()

                            if const_expr(self.double_epi):
                                for b in cutlass.range_constexpr(self.epi_n):
                                    if (b_off + Int32(b)) < t_len:
                                        off = Uint32((b * 128 + tidx) * 2)
                                        _fp8_sm_st_shared_bf16_from_f32(s_epi_u32 + off, r0[b])
                                        if n1 < num_n_w2:
                                            _fp8_sm_st_shared_bf16_from_f32(
                                                s_epi_u32 + epi_half_bytes + off, r1[b]
                                            )
                                epi_bar.arrive_and_wait()
                                for b0 in cutlass.range_constexpr(0, self.epi_n, 8):
                                    b_loc = Int32(b0) + row_in_chunk_8
                                    b_cur = b_off + b_loc
                                    if b_cur < t_len:
                                        slot64 = Int64(
                                            ld_shared_s32(s_slots_u32 + Uint32(b_cur * Int32(4)))
                                        )
                                        row_dst = routed_base + slot64 * row_bytes_w2 + col_vec_bytes_8
                                        s_off = Uint32(b_loc * Int32(256)) + Uint32(Int32(col_vec_bytes_8))
                                        v0, v1, v2, v3 = ld_shared_v4_u32(s_epi_u32 + s_off)
                                        st_global_v4_u32(row_dst + n0_base_bytes, v0, v1, v2, v3)
                                        if n1 < num_n_w2:
                                            u0, u1, u2, u3 = ld_shared_v4_u32(
                                                s_epi_u32 + epi_half_bytes + s_off
                                            )
                                            st_global_v4_u32(row_dst + n1_base_bytes, u0, u1, u2, u3)
                                epi_bar.arrive_and_wait()
                            else:
                                for b in cutlass.range_constexpr(self.epi_n):
                                    if (b_off + Int32(b)) < t_len:
                                        _fp8_sm_st_shared_bf16_from_f32(
                                            s_epi_u32 + Uint32((b * 128 + tidx) * 2), r0[b]
                                        )
                                epi_bar.arrive_and_wait()
                                for b0 in cutlass.range_constexpr(0, self.epi_n, 8):
                                    b_loc = Int32(b0) + row_in_chunk_8
                                    b_cur = b_off + b_loc
                                    if b_cur < t_len:
                                        slot64 = Int64(
                                            ld_shared_s32(s_slots_u32 + Uint32(b_cur * Int32(4)))
                                        )
                                        v0, v1, v2, v3 = ld_shared_v4_u32(
                                            s_epi_u32
                                            + Uint32(b_loc * Int32(256))
                                            + Uint32(Int32(col_vec_bytes_8))
                                        )
                                        st_global_v4_u32(
                                            routed_base
                                            + slot64 * row_bytes_w2
                                            + n0_base_bytes
                                            + col_vec_bytes_8,
                                            v0,
                                            v1,
                                            v2,
                                            v3,
                                        )
                                epi_bar.arrive_and_wait()

                                if n1 < num_n_w2:
                                    for b in cutlass.range_constexpr(self.epi_n):
                                        if (b_off + Int32(b)) < t_len:
                                            _fp8_sm_st_shared_bf16_from_f32(
                                                s_epi_u32 + Uint32((b * 128 + tidx) * 2), r1[b]
                                            )
                                    epi_bar.arrive_and_wait()
                                    for b0 in cutlass.range_constexpr(0, self.epi_n, 8):
                                        b_loc = Int32(b0) + row_in_chunk_8
                                        b_cur = b_off + b_loc
                                        if b_cur < t_len:
                                            slot64 = Int64(
                                                ld_shared_s32(s_slots_u32 + Uint32(b_cur * Int32(4)))
                                            )
                                            v0, v1, v2, v3 = ld_shared_v4_u32(
                                                s_epi_u32
                                                + Uint32(b_loc * Int32(256))
                                                + Uint32(Int32(col_vec_bytes_8))
                                            )
                                            st_global_v4_u32(
                                                routed_base
                                                + slot64 * row_bytes_w2
                                                + n1_base_bytes
                                                + col_vec_bytes_8,
                                                v0,
                                                v1,
                                                v2,
                                                v3,
                                            )
                                    epi_bar.arrive_and_wait()

                        work_pipe.consumer_release(wp_epi)
                        wp_epi.advance()

            tmem.relinquish_alloc_permit()
            tmem_free_bar.arrive_and_wait()
            tmem.free(tmem.retrieve_ptr(self.acc_dtype))

    class _Sm100Fp8MoeFusedW13W2Cluster2:
        """Low-M persistent Cluster-2 (2,1,1) Gate||Up BK=256 + Warp-0 SF + Adaptive Single/Dual-N W2.

        - Phase 1 (W13, ``BK=256, ab_stage=5``): Rank 0 computes Gate while Rank 1 computes Up
          (2x SM parallelism, half weight per CTA = 327 KB) with Warp-0 SF || Warp-5 TMA overlap
          (``PipelineAsyncUmma``); Rank 1 stages FP32 Up in SMEM and Rank 0 reads via cluster DSMEM
          (``ld_shared_cluster_f32``) for exact ``0-ULP`` SwiGLU + ``1x128`` UE8M0 quantization.
        - Phase 2 (W2, ``BK=128``): Zero-inner-branch adaptive selection between Single-N W2
          (``ab_stage=10``, 20 CTAs/expert when ``active_tiles * num_n_w2 <= grid_x``) and Dual-N W2
          (``ab_stage=5``, reusing the same 160 KB ``sW`` / 5 KB ``sSFA`` via ``st`` / ``st + 5``).
        """

        def __init__(
            self,
            bn: int = 8,
            ab_stage_w2_s: int = 10,
            acc_stage: int = 2,
            evict_w: bool = True,
            use_pdl: bool = True,
            gate_softcap: float = 0.0,
            up_softcap: float = 0.0,
            swiglu_limit: float = 0.0,
        ):
            self.tm = 128
            self.bn = int(bn)
            self.ab_stage_w2_s = int(ab_stage_w2_s)
            self.ab_stage_w13 = self.ab_stage_w2_s // 2
            self.ab_stage_w2_d = self.ab_stage_w2_s // 2
            self.mma_tiler_w13 = (self.tm, self.bn, 256)
            self.mma_tiler_w2 = (self.tm, self.bn, 128)
            self.acc_stage = int(acc_stage)
            self.work_stages = 4
            self.evict_w = bool(evict_w)
            self.use_pdl = bool(use_pdl)
            self.gate_softcap = float(gate_softcap)
            self.up_softcap = float(up_softcap)
            self.swiglu_limit = float(swiglu_limit)
            self.use_situ = (self.gate_softcap > 0.0) or (self.up_softcap > 0.0)
            self.use_swiglu_limit = self.swiglu_limit > 0.0
            self.threads_per_cta = 192
            self.sf_warp_id = 0
            self.allocator_warp_id = 1
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.dtype = cutlass.Float8E4M3FN
            self.sf_dtype = cutlass.Float8E8M0FNU
            self.acc_dtype = Float32
            self.out_dtype = cutlass.BFloat16
            self.sf_vec_size = 32
            self.epi_n = min(self.bn, 32)

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mXs: cute.Tensor,
            mW13: cute.Tensor,
            mW13s: cute.Tensor,
            mW2: cute.Tensor,
            mW2s: cute.Tensor,
            mActQ: cute.Tensor,
            mActQ3d: cute.Tensor,
            mActS: cute.Tensor,
            mRouted: cute.Tensor,
            mTileExpert: cute.Tensor,
            mTileSlots: cute.Tensor,
            mTileLens: cute.Tensor,
            mTileDone: cute.Tensor,
            mNumTiles: cute.Tensor,
            top_k: Int32,
            inter_size: Int32,
            hidden_size: Int32,
            xs_stride_m: Int64,
            xs_stride_k: Int64,
            w13s_stride_e: Int64,
            w13s_stride_k: Int64,
            w2s_stride_e: Int64,
            w2s_stride_k: Int64,
            grid_ctas: Int32,
            stream,
        ):
            tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
                self.dtype,
                self.dtype,
                OperandMajorMode.K,
                OperandMajorMode.K,
                self.sf_dtype,
                self.sf_vec_size,
                tcgen05.CtaGroup.ONE,
                (self.tm, self.bn),
            )
            cv = cute.make_layout((1, 1, 1, 1))
            a_smem_w13 = sm100_utils.make_smem_layout_a(
                tiled_mma, self.mma_tiler_w13, self.dtype, self.ab_stage_w13
            )
            b_smem_w13 = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler_w13, self.dtype, self.ab_stage_w13
            )
            sfa_smem_w13 = blockscaled_utils.make_smem_layout_sfa(
                tiled_mma, self.mma_tiler_w13, self.sf_vec_size, self.ab_stage_w13
            )
            sfb_smem_w13 = blockscaled_utils.make_smem_layout_sfb(
                tiled_mma, self.mma_tiler_w13, self.sf_vec_size, self.ab_stage_w13
            )
            a_smem_w2s = sm100_utils.make_smem_layout_a(
                tiled_mma, self.mma_tiler_w2, self.dtype, self.ab_stage_w2_s
            )
            b_smem_w2s = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler_w2, self.dtype, self.ab_stage_w2_s
            )
            sfa_smem_w2s = blockscaled_utils.make_smem_layout_sfa(
                tiled_mma, self.mma_tiler_w2, self.sf_vec_size, self.ab_stage_w2_s
            )
            sfb_smem_w2s = blockscaled_utils.make_smem_layout_sfb(
                tiled_mma, self.mma_tiler_w2, self.sf_vec_size, self.ab_stage_w2_s
            )

            a_one_w13 = cute.slice_(a_smem_w13, (None, None, None, 0))
            b_one_w13 = cute.slice_(b_smem_w13, (None, None, None, 0))
            a_one_w2 = cute.slice_(a_smem_w2s, (None, None, None, 0))
            b_one_w2 = cute.slice_(b_smem_w2s, (None, None, None, 0))
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            tma_w13, t_w13 = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mW13, a_one_w13, self.mma_tiler_w13, tiled_mma, cv.shape
            )
            tma_w2, t_w2 = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mW2, a_one_w2, self.mma_tiler_w2, tiled_mma, cv.shape
            )
            tma_act, t_act = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mActQ3d, b_one_w2, self.mma_tiler_w2, tiled_mma, cv.shape
            )
            sw128_atom = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, self.dtype)
            x_tma_smem = cute.make_composed_layout(
                sw128_atom.inner, 0, cute.make_layout((1, 128), stride=(128, 1))
            )
            tma_x, _ = cpasync.make_tiled_tma_atom(tma_op, mX, x_tma_smem, (1, 128))
            tx_bytes_w13 = cute.size_in_bytes(self.dtype, a_one_w13) + cute.size_in_bytes(
                self.dtype, b_one_w13
            )
            tx_bytes_w2s = cute.size_in_bytes(self.dtype, a_one_w2) + cute.size_in_bytes(
                self.dtype, b_one_w2
            )
            tx_bytes_w2d = 2 * cute.size_in_bytes(self.dtype, a_one_w2) + cute.size_in_bytes(
                self.dtype, b_one_w2
            )

            acc_shape = tiled_mma.partition_shape_C((self.tm, self.bn))
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2 * self.acc_stage))
            tCtSFA_layout_w13 = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma, self.mma_tiler_w13, self.sf_vec_size, cute.slice_(sfa_smem_w13, (None, None, None, 0))
            )
            tCtSFB_layout_w13 = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma, self.mma_tiler_w13, self.sf_vec_size, cute.slice_(sfb_smem_w13, (None, None, None, 0))
            )
            tCtSFA_layout_w2 = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma, self.mma_tiler_w2, self.sf_vec_size, cute.slice_(sfa_smem_w2s, (None, None, None, 0))
            )
            tCtSFB_layout_w2 = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma, self.mma_tiler_w2, self.sf_vec_size, cute.slice_(sfb_smem_w2s, (None, None, None, 0))
            )
            acc_cols = const_expr(tcgen05.find_tmem_tensor_col_offset(tCtAcc_fake))
            sfa_cols_w13 = const_expr(
                tcgen05.find_tmem_tensor_col_offset(
                    cute.make_tensor(
                        cute.make_ptr(self.sf_dtype, 0, cute.AddressSpace.tmem), tCtSFA_layout_w13
                    )
                )
            )
            sfa_cols_w2 = const_expr(
                tcgen05.find_tmem_tensor_col_offset(
                    cute.make_tensor(
                        cute.make_ptr(self.sf_dtype, 0, cute.AddressSpace.tmem), tCtSFA_layout_w2
                    )
                )
            )
            sfb_cols_w13 = const_expr(
                tcgen05.find_tmem_tensor_col_offset(
                    cute.make_tensor(
                        cute.make_ptr(self.sf_dtype, 0, cute.AddressSpace.tmem), tCtSFB_layout_w13
                    )
                )
            )
            raw_cols = const_expr(
                int(acc_cols) + max(int(sfa_cols_w13), 2 * int(sfa_cols_w2)) + int(sfb_cols_w13)
            )
            num_tmem_cols = const_expr(max(32, 1 << (raw_cols - 1).bit_length()))
            # epi_n * 512 bytes matches both FP32 Up DSMEM staging and Dual-N BF16 (2 * epi_n * 256).
            epi_bytes = const_expr(self.epi_n * 512)

            @cute.struct
            class SharedStorage:
                sW: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(a_smem_w2s.outer)], 1024]
                sB: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(b_smem_w2s.outer)], 1024]
                sSFA: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sfa_smem_w2s)], 128]
                sSFB: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sfb_smem_w2s)], 128]
                sEpi: cute.struct.Align[cute.struct.MemRange[Uint8, epi_bytes], 128]
                sWarpMax: cute.struct.Align[cute.struct.MemRange[Float32, self.epi_n * 4], 128]
                sSlots: cute.struct.Align[cute.struct.MemRange[Int32, self.bn], 16]
                sW2Id: cute.struct.Align[cute.struct.MemRange[Int32, self.work_stages], 16]
                ab_bar_w13: cute.struct.Align[cute.struct.MemRange[Int64, self.ab_stage_w13 * 2], 16]
                sf_bar_w13: cute.struct.Align[cute.struct.MemRange[Int64, self.ab_stage_w13 * 2], 16]
                ab_bar_w2s: cute.struct.Align[cute.struct.MemRange[Int64, self.ab_stage_w2_s * 2], 16]
                sf_bar_w2s: cute.struct.Align[cute.struct.MemRange[Int64, self.ab_stage_w2_s * 2], 16]
                ab_bar_w2d: cute.struct.Align[cute.struct.MemRange[Int64, self.ab_stage_w2_d * 2], 16]
                sf_bar_w2d: cute.struct.Align[cute.struct.MemRange[Int64, self.ab_stage_w2_d * 2], 16]
                acc_bar: cute.struct.Align[cute.struct.MemRange[Int64, self.acc_stage * 2], 16]
                work_bar: cute.struct.Align[cute.struct.MemRange[Int64, self.work_stages * 2], 16]
                phase_bar: cute.struct.Align[cute.struct.MemRange[Int64, 1], 16]
                up_ready_bar: cute.struct.Align[cute.struct.MemRange[Int64, 1], 16]
                up_done_bar: cute.struct.Align[cute.struct.MemRange[Int64, 1], 16]

            assert SharedStorage.size_in_bytes() <= 227 * 1024
            self.shared_storage = SharedStorage
            self.kernel(
                tiled_mma,
                tma_w13,
                t_w13,
                mW13s,
                tma_w2,
                t_w2,
                mW2s,
                tma_x,
                mX,
                mXs,
                tma_act,
                t_act,
                mActQ,
                mActS,
                mRouted,
                mTileExpert,
                mTileSlots,
                mTileLens,
                mTileDone,
                mNumTiles,
                top_k,
                inter_size,
                hidden_size,
                xs_stride_m,
                xs_stride_k,
                w13s_stride_e,
                w13s_stride_k,
                w2s_stride_e,
                w2s_stride_k,
                cv,
                a_smem_w13,
                b_smem_w13,
                sfa_smem_w13,
                sfb_smem_w13,
                a_smem_w2s,
                b_smem_w2s,
                sfa_smem_w2s,
                sfb_smem_w2s,
                tCtSFA_layout_w13,
                tCtSFB_layout_w13,
                tCtSFA_layout_w2,
                tCtSFB_layout_w2,
                tx_bytes_w13,
                tx_bytes_w2s,
                tx_bytes_w2d,
                acc_cols,
                sfa_cols_w13,
                sfa_cols_w2,
                num_tmem_cols,
            ).launch(
                grid=(grid_ctas, 1, 1),
                block=(self.threads_per_cta, 1, 1),
                cluster=(2, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
                min_blocks_per_mp=1,
            )

        @cute.kernel
        def kernel(
            self,
            tiled_mma,
            tma_w13,
            mW13,
            mW13s,
            tma_w2,
            mW2,
            mW2s,
            tma_x,
            mX,
            mXs,
            tma_act,
            mActQ3d,
            mActQ,
            mActS,
            mRouted,
            mTileExpert,
            mTileSlots,
            mTileLens,
            mTileDone,
            mNumTiles,
            top_k: Int32,
            inter_size: Int32,
            hidden_size: Int32,
            xs_stride_m: Int64,
            xs_stride_k: Int64,
            w13s_stride_e: Int64,
            w13s_stride_k: Int64,
            w2s_stride_e: Int64,
            w2s_stride_k: Int64,
            cv,
            a_smem_w13,
            b_smem_w13,
            sfa_smem_w13,
            sfb_smem_w13,
            a_smem_w2s,
            b_smem_w2s,
            sfa_smem_w2s,
            sfb_smem_w2s,
            tCtSFA_layout_w13,
            tCtSFB_layout_w13,
            tCtSFA_layout_w2,
            tCtSFB_layout_w2,
            tx_bytes_w13: cutlass.Constexpr[int],
            tx_bytes_w2s: cutlass.Constexpr[int],
            tx_bytes_w2d: cutlass.Constexpr[int],
            acc_cols: cutlass.Constexpr[int],
            sfa_cols_w13: cutlass.Constexpr[int],
            sfa_cols_w2: cutlass.Constexpr[int],
            num_tmem_cols: cutlass.Constexpr[int],
        ):
            bidx, _, _ = cute.arch.block_idx()
            grid_x, _, _ = cute.arch.grid_dim()
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane_id = tidx & Int32(31)
            cluster_rank = cute.arch.block_idx_in_cluster()
            cluster_id = bidx >> Int32(1)
            num_clusters = grid_x >> Int32(1)

            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_w13)
                cpasync.prefetch_descriptor(tma_w2)
                cpasync.prefetch_descriptor(tma_x)
                cpasync.prefetch_descriptor(tma_act)

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            ab_pipe_w13 = PipelineTmaUmma.create(
                num_stages=self.ab_stage_w13,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=tx_bytes_w13,
                barrier_storage=storage.ab_bar_w13.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            sf_pipe_w13 = PipelineAsyncUmma.create(
                num_stages=self.ab_stage_w13,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                barrier_storage=storage.sf_bar_w13.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
                elect_one_commit=True,
                syncwarp_before_commit=True,
                elect_one_release=False,
                syncwarp_before_release=False,
            )
            ab_pipe_w2s = PipelineTmaUmma.create(
                num_stages=self.ab_stage_w2_s,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=tx_bytes_w2s,
                barrier_storage=storage.ab_bar_w2s.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            sf_pipe_w2s = PipelineAsyncUmma.create(
                num_stages=self.ab_stage_w2_s,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                barrier_storage=storage.sf_bar_w2s.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
                elect_one_commit=True,
                syncwarp_before_commit=True,
                elect_one_release=False,
                syncwarp_before_release=False,
            )
            ab_pipe_w2d = PipelineTmaUmma.create(
                num_stages=self.ab_stage_w2_d,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=tx_bytes_w2d,
                barrier_storage=storage.ab_bar_w2d.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            sf_pipe_w2d = PipelineAsyncUmma.create(
                num_stages=self.ab_stage_w2_d,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                barrier_storage=storage.sf_bar_w2d.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
                elect_one_commit=True,
                syncwarp_before_commit=True,
                elect_one_release=False,
                syncwarp_before_release=False,
            )
            acc_pipe = PipelineUmmaAsync.create(
                num_stages=self.acc_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
                barrier_storage=storage.acc_bar.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
                elect_one_release=True,
                syncwarp_before_release=False,
            )
            work_pipe = pipeline.PipelineAsync.create(
                num_stages=self.work_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
                barrier_storage=storage.work_bar.data_ptr(),
                defer_sync=True,
            )
            tmem_alloc_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=128)
            tmem_free_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=self.threads_per_cta)
            epi_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=128)
            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=tmem_alloc_bar,
                allocator_warp_id=self.allocator_warp_id,
                is_two_cta=False,
            )

            phase_bar_ptr = storage.phase_bar.data_ptr()
            up_ready_ptr = storage.up_ready_bar.data_ptr()
            up_done_ptr = storage.up_done_bar.data_ptr()
            if tidx == Int32(0):
                cute.arch.mbarrier_init(up_ready_ptr, Int32(1))
                cute.arch.mbarrier_init(up_done_ptr, Int32(1))
                cute.arch.mbarrier_init(phase_bar_ptr, Int32(1))

            sf0_base_u32 = Uint32(storage.sSFA.data_ptr().toint())
            sf1_base_u32 = sf0_base_u32 + Uint32(self.ab_stage_w2_d * 512)
            sfb_base_u32 = Uint32(storage.sSFB.data_ptr().toint())
            s_epi_u32 = Uint32(storage.sEpi.data_ptr().toint())
            s_wmax_u32 = Uint32(storage.sWarpMax.data_ptr().toint())
            s_slots_u32 = Uint32(storage.sSlots.data_ptr().toint())
            s_w2id_u32 = Uint32(storage.sW2Id.data_ptr().toint())

            if warp_idx == self.sf_warp_id:
                for st_i in cutlass.range_constexpr(self.ab_stage_w2_s):
                    st_base = sfb_base_u32 + Uint32(st_i * 512)
                    for it in cutlass.range_constexpr(4):
                        st_shared_u32(st_base + Uint32((it * 32 + lane_id) * 4), Uint32(0))

            cute.arch.mbarrier_init_fence()
            cute.arch.cluster_arrive_relaxed()
            cute.arch.barrier()
            tmem.allocate(num_tmem_cols)
            cute.arch.cluster_wait()
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            sW_w13 = storage.sW.get_tensor(a_smem_w13.outer, swizzle=a_smem_w13.inner)
            sB_w13 = storage.sB.get_tensor(b_smem_w13.outer, swizzle=b_smem_w13.inner)
            sSFA_w13 = storage.sSFA.get_tensor(sfa_smem_w13)
            sSFB_w13 = storage.sSFB.get_tensor(sfb_smem_w13)

            sW_w2s = storage.sW.get_tensor(a_smem_w2s.outer, swizzle=a_smem_w2s.inner)
            sB_w2s = storage.sB.get_tensor(b_smem_w2s.outer, swizzle=b_smem_w2s.inner)
            sSFA_w2s = storage.sSFA.get_tensor(sfa_smem_w2s)
            sSFB_w2s = storage.sSFB.get_tensor(sfb_smem_w2s)

            sB_flat = storage.sB.get_tensor(
                cute.make_layout(
                    (self.bn // 4, 512, 2, self.ab_stage_w13),
                    stride=(512, 1, self.bn * 128, self.bn * 256),
                )
            )

            num_active_tiles = mNumTiles[0]
            num_n_w13 = inter_size >> Int32(7)
            num_n_w2 = hidden_size >> Int32(7)
            num_n_w2_pairs = (num_n_w2 + Int32(1)) >> Int32(1)
            use_single_n = (num_active_tiles * num_n_w2) <= grid_x
            total_w13 = num_active_tiles * num_n_w13
            total_w2s = num_active_tiles * num_n_w2
            total_w2d = num_active_tiles * num_n_w2_pairs
            k13_cnt = hidden_size >> Int32(8)
            k2_cnt = inter_size >> Int32(7)
            m_rows = cute.size(mX, mode=[0])
            thr_mma = tiled_mma.get_slice(0)
            td_base = mTileDone.iterator.toint()
            w2_cnt_addr = mNumTiles.iterator.toint() + Int64(4)
            n_off_w13 = num_n_w13 if cluster_rank == Int32(1) else Int32(0)

            # ---------------- Warp 5: Pure TMA Producer ----------------
            if warp_idx == self.tma_warp_id:
                tma_x_desc = copy_utils.get_tma_desc_addr(tma_x)
                ab_prod_w13 = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.ab_stage_w13
                )

                work_id = cluster_id
                while work_id < total_w13:
                    m_tile = work_id // num_n_w13
                    n_tile = work_id % num_n_w13
                    expert = mTileExpert[m_tile]
                    t_len = mTileLens[m_tile]
                    b0_row = m_rows
                    if lane_id < Int32(self.bn):
                        if lane_id < t_len:
                            b0_row = mTileSlots[m_tile, lane_id] // top_k
                    g4_rows = cute.make_rmem_tensor(cute.make_layout((self.bn,), stride=(1,)), Int32)
                    for g4 in cutlass.range_constexpr(self.bn // 4):
                        g4_rows[g4 * 4 + 0] = shfl_idx_s32(b0_row, Int32(g4 * 4 + 0))
                        g4_rows[g4 * 4 + 1] = shfl_idx_s32(b0_row, Int32(g4 * 4 + 1))
                        g4_rows[g4 * 4 + 2] = shfl_idx_s32(b0_row, Int32(g4 * 4 + 2))
                        g4_rows[g4 * 4 + 3] = shfl_idx_s32(b0_row, Int32(g4 * 4 + 3))
                    mW_e = mW13[None, None, expert]
                    gW = cute.local_tile(
                        mW_e, cute.select(self.mma_tiler_w13, [0, 2]), (n_tile + n_off_w13, None)
                    )
                    if const_expr(self.evict_w):
                        copy_W = copy_utils.tma_get_block_copy_fn(
                            tma_w13,
                            src_tensor=thr_mma.partition_A(gW),
                            dst_tensor=sW_w13,
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                    else:
                        copy_W = copy_utils.tma_get_block_copy_fn(
                            tma_w13, src_tensor=thr_mma.partition_A(gW), dst_tensor=sW_w13
                        )
                    peek_e = (
                        ab_pipe_w13.producer_try_acquire(ab_prod_w13)
                        if Int32(0) < k13_cnt
                        else Boolean(True)
                    )
                    for kt in cutlass.range(k13_cnt, unroll=1):
                        ab_pipe_w13.producer_acquire(ab_prod_w13, peek_e)
                        st = ab_prod_w13.index
                        mbar = ab_pipe_w13.producer_get_barrier(ab_prod_w13)
                        copy_W(kt, st, tma_bar_ptr=mbar)
                        col_idx0 = kt << Int32(8)
                        for kh in cutlass.range_constexpr(2):
                            col_idx = col_idx0 + Int32(kh * 128)
                            for g4 in cutlass.range_constexpr(self.bn // 4):
                                dst_ptr = sB_flat[g4, None, kh, st].iterator
                                with cute.arch.elect_one():
                                    copy_utils.tma_gather4_load(
                                        tma_x_desc,
                                        dst_ptr,
                                        mbar,
                                        col_idx,
                                        [
                                            g4_rows[g4 * 4 + 0],
                                            g4_rows[g4 * 4 + 1],
                                            g4_rows[g4 * 4 + 2],
                                            g4_rows[g4 * 4 + 3],
                                        ],
                                    )
                        ab_pipe_w13.producer_commit(ab_prod_w13)
                        ab_prod_w13.advance()
                        peek_e = (
                            ab_pipe_w13.producer_try_acquire(ab_prod_w13)
                            if kt + Int32(1) < k13_cnt
                            else Boolean(True)
                        )
                    work_id = work_id + num_clusters

                cute.arch.mbarrier_wait(phase_bar_ptr, Int32(0))
                wp_prod = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.work_stages
                )
                if use_single_n:
                    ab_prod_w2 = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.ab_stage_w2_s
                    )
                    keep_going = Boolean(True)
                    while keep_going:
                        work_pipe.producer_acquire(wp_prod)
                        if lane_id == Int32(0):
                            w_raw = _fp8_sm_global_atomic_add_u32(w2_cnt_addr, Uint32(1))
                            st_shared_s32(s_w2id_u32 + Uint32(wp_prod.index * Int32(4)), Int32(w_raw))
                        syncwarp()
                        w2_id = ld_shared_s32(s_w2id_u32 + Uint32(wp_prod.index * Int32(4)))
                        if w2_id >= total_w2s:
                            work_pipe.producer_commit(wp_prod)
                            wp_prod.advance()
                            keep_going = Boolean(False)
                        else:
                            m_tile = w2_id // num_n_w2
                            n0 = w2_id % num_n_w2
                            while _fp8_sm_ld_global_acq_gpu_u32(td_base + Int64(m_tile) * Int64(4)) < Uint32(
                                num_n_w13
                            ):
                                pass
                            syncwarp()
                            work_pipe.producer_commit(wp_prod)
                            wp_prod.advance()
                            expert = mTileExpert[m_tile]
                            mW2_e = mW2[None, None, expert]
                            gW0 = cute.local_tile(
                                mW2_e, cute.select(self.mma_tiler_w2, [0, 2]), (n0, None)
                            )
                            gAct = cute.local_tile(
                                mActQ3d[None, None, m_tile],
                                cute.select(self.mma_tiler_w2, [1, 2]),
                                (0, None),
                            )
                            if const_expr(self.evict_w):
                                copy_W0 = copy_utils.tma_get_block_copy_fn(
                                    tma_w2,
                                    src_tensor=thr_mma.partition_A(gW0),
                                    dst_tensor=sW_w2s,
                                    cache_policy=Int64(_EVICT_FIRST),
                                )
                            else:
                                copy_W0 = copy_utils.tma_get_block_copy_fn(
                                    tma_w2, src_tensor=thr_mma.partition_A(gW0), dst_tensor=sW_w2s
                                )
                            copy_Act = copy_utils.tma_get_block_copy_fn(
                                tma_act,
                                src_tensor=thr_mma.partition_B(gAct),
                                dst_tensor=sB_w2s,
                                cache_policy=Int64(_EVICT_LAST),
                            )
                            peek_e = (
                                ab_pipe_w2s.producer_try_acquire(ab_prod_w2)
                                if Int32(0) < k2_cnt
                                else Boolean(True)
                            )
                            for kt in cutlass.range(k2_cnt, unroll=1):
                                ab_pipe_w2s.producer_acquire(ab_prod_w2, peek_e)
                                st = ab_prod_w2.index
                                mbar = ab_pipe_w2s.producer_get_barrier(ab_prod_w2)
                                copy_W0(kt, st, tma_bar_ptr=mbar)
                                copy_Act(kt, st, tma_bar_ptr=mbar)
                                ab_pipe_w2s.producer_commit(ab_prod_w2)
                                ab_prod_w2.advance()
                                peek_e = (
                                    ab_pipe_w2s.producer_try_acquire(ab_prod_w2)
                                    if kt + Int32(1) < k2_cnt
                                    else Boolean(True)
                                )
                else:
                    ab_prod_w2 = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.ab_stage_w2_d
                    )
                    keep_going = Boolean(True)
                    while keep_going:
                        work_pipe.producer_acquire(wp_prod)
                        if lane_id == Int32(0):
                            w_raw = _fp8_sm_global_atomic_add_u32(w2_cnt_addr, Uint32(1))
                            st_shared_s32(s_w2id_u32 + Uint32(wp_prod.index * Int32(4)), Int32(w_raw))
                        syncwarp()
                        w2_id = ld_shared_s32(s_w2id_u32 + Uint32(wp_prod.index * Int32(4)))
                        if w2_id >= total_w2d:
                            work_pipe.producer_commit(wp_prod)
                            wp_prod.advance()
                            keep_going = Boolean(False)
                        else:
                            m_tile = w2_id // num_n_w2_pairs
                            n_pair = w2_id % num_n_w2_pairs
                            n0 = n_pair << Int32(1)
                            n1 = n0 + Int32(1)
                            if n1 >= num_n_w2:
                                n1 = n0
                            while _fp8_sm_ld_global_acq_gpu_u32(td_base + Int64(m_tile) * Int64(4)) < Uint32(
                                num_n_w13
                            ):
                                pass
                            syncwarp()
                            work_pipe.producer_commit(wp_prod)
                            wp_prod.advance()
                            expert = mTileExpert[m_tile]
                            mW2_e = mW2[None, None, expert]
                            gW0 = cute.local_tile(
                                mW2_e, cute.select(self.mma_tiler_w2, [0, 2]), (n0, None)
                            )
                            gW1 = cute.local_tile(
                                mW2_e, cute.select(self.mma_tiler_w2, [0, 2]), (n1, None)
                            )
                            gAct = cute.local_tile(
                                mActQ3d[None, None, m_tile],
                                cute.select(self.mma_tiler_w2, [1, 2]),
                                (0, None),
                            )
                            if const_expr(self.evict_w):
                                copy_W0 = copy_utils.tma_get_block_copy_fn(
                                    tma_w2,
                                    src_tensor=thr_mma.partition_A(gW0),
                                    dst_tensor=sW_w2s,
                                    cache_policy=Int64(_EVICT_FIRST),
                                )
                                copy_W1 = copy_utils.tma_get_block_copy_fn(
                                    tma_w2,
                                    src_tensor=thr_mma.partition_A(gW1),
                                    dst_tensor=sW_w2s,
                                    cache_policy=Int64(_EVICT_FIRST),
                                )
                            else:
                                copy_W0 = copy_utils.tma_get_block_copy_fn(
                                    tma_w2, src_tensor=thr_mma.partition_A(gW0), dst_tensor=sW_w2s
                                )
                                copy_W1 = copy_utils.tma_get_block_copy_fn(
                                    tma_w2, src_tensor=thr_mma.partition_A(gW1), dst_tensor=sW_w2s
                                )
                            copy_Act = copy_utils.tma_get_block_copy_fn(
                                tma_act,
                                src_tensor=thr_mma.partition_B(gAct),
                                dst_tensor=sB_w2s,
                                cache_policy=Int64(_EVICT_LAST),
                            )
                            peek_e = (
                                ab_pipe_w2d.producer_try_acquire(ab_prod_w2)
                                if Int32(0) < k2_cnt
                                else Boolean(True)
                            )
                            for kt in cutlass.range(k2_cnt, unroll=1):
                                ab_pipe_w2d.producer_acquire(ab_prod_w2, peek_e)
                                st = ab_prod_w2.index
                                mbar = ab_pipe_w2d.producer_get_barrier(ab_prod_w2)
                                copy_W0(kt, st, tma_bar_ptr=mbar)
                                copy_W1(kt, st + Int32(self.ab_stage_w2_d), tma_bar_ptr=mbar)
                                copy_Act(kt, st, tma_bar_ptr=mbar)
                                ab_pipe_w2d.producer_commit(ab_prod_w2)
                                ab_prod_w2.advance()
                                peek_e = (
                                    ab_pipe_w2d.producer_try_acquire(ab_prod_w2)
                                    if kt + Int32(1) < k2_cnt
                                    else Boolean(True)
                                )

            if warp_idx != self.tma_warp_id and warp_idx != self.sf_warp_id:
                tmem.wait_for_alloc()
            acc_shape = tiled_mma.partition_shape_C((self.tm, self.bn))
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2 * self.acc_stage))

            # ---------------- Warp 4: MMA Consumer ----------------
            if warp_idx == self.mma_warp_id:
                acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
                sfb_col_off = const_expr(
                    int(acc_cols) + max(int(sfa_cols_w13), 2 * int(sfa_cols_w2))
                )
                tCtSFA_w13 = cute.make_tensor(
                    cute.recast_ptr(acc_tmem_ptr + acc_cols, dtype=self.sf_dtype),
                    tCtSFA_layout_w13,
                )
                tCtSFB_w13 = cute.make_tensor(
                    cute.recast_ptr(acc_tmem_ptr + sfb_col_off, dtype=self.sf_dtype),
                    tCtSFB_layout_w13,
                )
                copy_s2t_sfa_w13 = copy_utils.s2t_get_copy_fn(
                    sSFA_w13, tCtSFA_w13, tcgen05.CtaGroup.ONE
                )
                copy_s2t_sfb_w13 = copy_utils.s2t_get_copy_fn(
                    sSFB_w13, tCtSFB_w13, tcgen05.CtaGroup.ONE
                )
                tCrW_w13 = tiled_mma.make_fragment_A(sW_w13)
                tCrB_w13 = tiled_mma.make_fragment_B(sB_w13)
                nkb_w13 = cute.size(tCrW_w13, mode=[2])

                tCtSFA0_w2 = cute.make_tensor(
                    cute.recast_ptr(acc_tmem_ptr + acc_cols, dtype=self.sf_dtype),
                    tCtSFA_layout_w2,
                )
                tCtSFA1_w2 = cute.make_tensor(
                    cute.recast_ptr(acc_tmem_ptr + acc_cols + sfa_cols_w2, dtype=self.sf_dtype),
                    tCtSFA_layout_w2,
                )
                tCtSFB_w2 = cute.make_tensor(
                    cute.recast_ptr(acc_tmem_ptr + sfb_col_off, dtype=self.sf_dtype),
                    tCtSFB_layout_w2,
                )

                ab_cons_w13 = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.ab_stage_w13
                )
                sf_cons_w13 = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.ab_stage_w13
                )
                acc_prod = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.acc_stage
                )

                work_id = cluster_id
                while work_id < total_w13:
                    acc_pipe.producer_acquire(acc_prod)
                    acc_st = acc_prod.index
                    acc_0 = tCtAcc_base[None, None, None, acc_st * 2]
                    p_ab = (
                        ab_pipe_w13.consumer_try_wait(ab_cons_w13)
                        if Int32(0) < k13_cnt
                        else Boolean(True)
                    )
                    p_sf = (
                        sf_pipe_w13.consumer_try_wait(sf_cons_w13)
                        if Int32(0) < k13_cnt
                        else Boolean(True)
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for kt in cutlass.range(k13_cnt, unroll=1):
                        ab_pipe_w13.consumer_wait(ab_cons_w13, p_ab)
                        sf_pipe_w13.consumer_wait(sf_cons_w13, p_sf)
                        st = ab_cons_w13.index
                        copy_s2t_sfa_w13(st)
                        copy_s2t_sfb_w13(st)
                        for kb in cutlass.range_constexpr(nkb_w13):
                            kc = (None, None, kb, st)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB_w13[None, None, kb].iterator)
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA_w13[None, None, kb].iterator)
                            cute.gemm(tiled_mma, acc_0, tCrW_w13[kc], tCrB_w13[kc], acc_0)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab_pipe_w13.consumer_release(ab_cons_w13)
                        sf_pipe_w13.consumer_release(sf_cons_w13)
                        ab_cons_w13.advance()
                        sf_cons_w13.advance()
                        p_ab = (
                            ab_pipe_w13.consumer_try_wait(ab_cons_w13)
                            if kt + Int32(1) < k13_cnt
                            else Boolean(True)
                        )
                        p_sf = (
                            sf_pipe_w13.consumer_try_wait(sf_cons_w13)
                            if kt + Int32(1) < k13_cnt
                            else Boolean(True)
                        )
                    acc_pipe.producer_commit(acc_prod)
                    acc_prod.advance()
                    work_id = work_id + num_clusters

                if lane_id == Int32(0):
                    tcgen05.commit(phase_bar_ptr)

                wp_mma = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.work_stages
                )
                copy_s2t_sfa0_w2 = copy_utils.s2t_get_copy_fn(
                    sSFA_w2s, tCtSFA0_w2, tcgen05.CtaGroup.ONE
                )
                copy_s2t_sfa1_w2 = copy_utils.s2t_get_copy_fn(
                    sSFA_w2s, tCtSFA1_w2, tcgen05.CtaGroup.ONE
                )
                copy_s2t_sfb_w2 = copy_utils.s2t_get_copy_fn(
                    sSFB_w2s, tCtSFB_w2, tcgen05.CtaGroup.ONE
                )
                tCrW_w2 = tiled_mma.make_fragment_A(sW_w2s)
                tCrB_w2 = tiled_mma.make_fragment_B(sB_w2s)
                nkb_w2 = cute.size(tCrW_w2, mode=[2])

                if use_single_n:
                    ab_c = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.ab_stage_w2_s
                    )
                    sf_c = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.ab_stage_w2_s
                    )
                    keep_going = Boolean(True)
                    while keep_going:
                        work_pipe.consumer_wait(wp_mma)
                        w2_id = ld_shared_s32(s_w2id_u32 + Uint32(wp_mma.index * Int32(4)))
                        wp_mma.advance()
                        if w2_id >= total_w2s:
                            keep_going = Boolean(False)
                        else:
                            acc_pipe.producer_acquire(acc_prod)
                            acc_st = acc_prod.index
                            acc_0 = tCtAcc_base[None, None, None, acc_st * 2]
                            p_ab = (
                                ab_pipe_w2s.consumer_try_wait(ab_c)
                                if Int32(0) < k2_cnt
                                else Boolean(True)
                            )
                            p_sf = (
                                sf_pipe_w2s.consumer_try_wait(sf_c)
                                if Int32(0) < k2_cnt
                                else Boolean(True)
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            for kt in cutlass.range(k2_cnt, unroll=1):
                                ab_pipe_w2s.consumer_wait(ab_c, p_ab)
                                sf_pipe_w2s.consumer_wait(sf_c, p_sf)
                                st = ab_c.index
                                copy_s2t_sfa0_w2(st)
                                copy_s2t_sfb_w2(st)
                                for kb in cutlass.range_constexpr(nkb_w2):
                                    kc = (None, None, kb, st)
                                    tiled_mma.set(
                                        tcgen05.Field.SFB, tCtSFB_w2[None, None, kb].iterator
                                    )
                                    tiled_mma.set(
                                        tcgen05.Field.SFA, tCtSFA0_w2[None, None, kb].iterator
                                    )
                                    cute.gemm(tiled_mma, acc_0, tCrW_w2[kc], tCrB_w2[kc], acc_0)
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                ab_pipe_w2s.consumer_release(ab_c)
                                sf_pipe_w2s.consumer_release(sf_c)
                                ab_c.advance()
                                sf_c.advance()
                                p_ab = (
                                    ab_pipe_w2s.consumer_try_wait(ab_c)
                                    if kt + Int32(1) < k2_cnt
                                    else Boolean(True)
                                )
                                p_sf = (
                                    sf_pipe_w2s.consumer_try_wait(sf_c)
                                    if kt + Int32(1) < k2_cnt
                                    else Boolean(True)
                                )
                            acc_pipe.producer_commit(acc_prod)
                            acc_prod.advance()
                else:
                    ab_c = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.ab_stage_w2_d
                    )
                    sf_c = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.ab_stage_w2_d
                    )
                    keep_going = Boolean(True)
                    while keep_going:
                        work_pipe.consumer_wait(wp_mma)
                        w2_id = ld_shared_s32(s_w2id_u32 + Uint32(wp_mma.index * Int32(4)))
                        wp_mma.advance()
                        if w2_id >= total_w2d:
                            keep_going = Boolean(False)
                        else:
                            acc_pipe.producer_acquire(acc_prod)
                            acc_st = acc_prod.index
                            acc_0 = tCtAcc_base[None, None, None, acc_st * 2]
                            acc_1 = tCtAcc_base[None, None, None, acc_st * 2 + 1]
                            p_ab = (
                                ab_pipe_w2d.consumer_try_wait(ab_c)
                                if Int32(0) < k2_cnt
                                else Boolean(True)
                            )
                            p_sf = (
                                sf_pipe_w2d.consumer_try_wait(sf_c)
                                if Int32(0) < k2_cnt
                                else Boolean(True)
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            for kt in cutlass.range(k2_cnt, unroll=1):
                                ab_pipe_w2d.consumer_wait(ab_c, p_ab)
                                sf_pipe_w2d.consumer_wait(sf_c, p_sf)
                                st = ab_c.index
                                st1 = st + Int32(self.ab_stage_w2_d)
                                copy_s2t_sfa0_w2(st)
                                copy_s2t_sfa1_w2(st1)
                                copy_s2t_sfb_w2(st)
                                for kb in cutlass.range_constexpr(nkb_w2):
                                    kc0 = (None, None, kb, st)
                                    kc1 = (None, None, kb, st1)
                                    tiled_mma.set(
                                        tcgen05.Field.SFB, tCtSFB_w2[None, None, kb].iterator
                                    )
                                    tiled_mma.set(
                                        tcgen05.Field.SFA, tCtSFA0_w2[None, None, kb].iterator
                                    )
                                    cute.gemm(tiled_mma, acc_0, tCrW_w2[kc0], tCrB_w2[kc0], acc_0)
                                    tiled_mma.set(
                                        tcgen05.Field.SFA, tCtSFA1_w2[None, None, kb].iterator
                                    )
                                    cute.gemm(tiled_mma, acc_1, tCrW_w2[kc1], tCrB_w2[kc0], acc_1)
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                ab_pipe_w2d.consumer_release(ab_c)
                                sf_pipe_w2d.consumer_release(sf_c)
                                ab_c.advance()
                                sf_c.advance()
                                p_ab = (
                                    ab_pipe_w2d.consumer_try_wait(ab_c)
                                    if kt + Int32(1) < k2_cnt
                                    else Boolean(True)
                                )
                                p_sf = (
                                    sf_pipe_w2d.consumer_try_wait(sf_c)
                                    if kt + Int32(1) < k2_cnt
                                    else Boolean(True)
                                )
                            acc_pipe.producer_commit(acc_prod)
                            acc_prod.advance()

                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()

            # ---------------- Warps 0..3: Epilogue (+ Warp 0 SF Producer) ----------------
            if warp_idx < 4:
                epi_tile = (self.tm, self.epi_n)
                copy_t2r = sm100_utils.get_tmem_load_op(
                    self.mma_tiler_w2, LayoutEnum.ROW_MAJOR, self.out_dtype, self.acc_dtype, epi_tile, False
                )
                cAcc = cute.flat_divide(cute.make_identity_tensor((self.tm, self.bn)), epi_tile)
                tCtAcc_dummy = cute.make_tensor(
                    cute.make_ptr(self.acc_dtype, 0, cute.AddressSpace.tmem), tCtAcc_fake.layout
                )
                tAcc_epi_d = cute.flat_divide(tCtAcc_dummy[((None, None), 0, 0, None)], epi_tile)
                tiled_t2r = tcgen05.make_tmem_copy(copy_t2r, tAcc_epi_d[(None, None, 0, 0, 0)])
                thr_t2r = tiled_t2r.get_slice(tidx)
                tTR_cAcc = thr_t2r.partition_D(cAcc)
                r0 = cute.make_rmem_tensor(tTR_cAcc[None, None, None, 0, 0].shape, self.acc_dtype)
                r1 = cute.make_rmem_tensor(r0.shape, self.acc_dtype)
                rY = cute.make_rmem_tensor(cute.make_layout((self.epi_n,)), self.acc_dtype)
                acc_cons = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.acc_stage
                )
                sf_prod_w13 = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.ab_stage_w13
                )

                neg_log2_e = Float32(-1.4426950408889634)
                one_f = Float32(1.0)
                w13s_base = mW13s.iterator.toint()
                w2s_base = mW2s.iterator.toint()
                xs_base = mXs.iterator.toint()
                actq_base = mActQ.iterator.toint()
                acts_base = mActS.iterator.toint()
                routed_base = mRouted.iterator.toint()
                inter64 = Int64(inter_size)
                num_n13_64 = Int64(num_n_w13)
                bn64 = Int64(self.bn)
                k2_64 = Int64(k2_cnt)
                lane16 = Uint32(lane_id * Int32(16))
                row_chunk_16 = tidx >> Int32(3)
                col_chunk_16 = (tidx & Int32(7)) << Int32(4)
                row_bytes_w2 = Int64(hidden_size) * Int64(2)
                row_in_chunk_8 = tidx >> Int32(4)
                col_vec_bytes_8 = Int64((tidx & Int32(15)) << Int32(4))
                epi_half_bytes = Uint32(self.epi_n * 256)
                peer_epi_u32 = _fp8_sm_mapa_shared_u32(s_epi_u32, Int32(1))
                cl_phase = Int32(0)

                work_id = cluster_id
                while work_id < total_w13:
                    m_tile = work_id // num_n_w13
                    n_tile = work_id % num_n_w13
                    t_len = mTileLens[m_tile]
                    if warp_idx == self.sf_warp_id:
                        expert = mTileExpert[m_tile]
                        b0_row = m_rows
                        if lane_id < Int32(self.bn):
                            if lane_id < t_len:
                                b0_row = mTileSlots[m_tile, lane_id] // top_k
                        ws_e_base = w13s_base + Int64(expert) * w13s_stride_e * Int64(4)
                        w_row_base = (Int64(n_tile + n_off_w13) << Int64(7)) + Int64(lane_id)
                        w0, w1, w2, w3 = Int32(0), Int32(0), Int32(0), Int32(0)
                        b0_xw = Int32(0)
                        peek_s = (
                            sf_pipe_w13.producer_try_acquire(sf_prod_w13)
                            if Int32(0) < k13_cnt
                            else Boolean(True)
                        )
                        for kt in cutlass.range(k13_cnt, unroll=1):
                            k_sub = kt & Int32(1)
                            if k_sub == Int32(0):
                                k_pack = Int64(kt >> Int32(1))
                                k_w_off = k_pack * w13s_stride_k
                                wp = ws_e_base + (k_w_off + w_row_base) * Int64(4)
                                w0 = ld_global_s32(wp)
                                w1 = ld_global_s32(wp + Int64(128))
                                w2 = ld_global_s32(wp + Int64(256))
                                w3 = ld_global_s32(wp + Int64(384))
                                if b0_row < m_rows:
                                    b0_xw = ld_global_s32(
                                        xs_base
                                        + (Int64(b0_row) * xs_stride_m + k_pack * xs_stride_k)
                                        * Int64(4)
                                    )
                            sf_pipe_w13.producer_acquire(sf_prod_w13, peek_s)
                            st = sf_prod_w13.index
                            sh_base = k_sub << Int32(4)
                            st_off = Uint32(st * Int32(1024))
                            for blk in cutlass.range_constexpr(2):
                                k_shift = sh_base + Int32(blk * 8)
                                off_b = Uint32(blk * 512)
                                _fp8_sm_st_shared_v4_u32(
                                    sf0_base_u32 + st_off + off_b + lane16,
                                    Uint32((w0 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                                    Uint32((w1 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                                    Uint32((w2 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                                    Uint32((w3 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                                )
                                if lane_id < Int32(self.bn):
                                    s_rep = (
                                        Uint32((b0_xw >> k_shift) & Int32(0xFF)) * Uint32(0x01010101)
                                        if b0_row < m_rows
                                        else Uint32(0)
                                    )
                                    st_shared_u32(sfb_base_u32 + st_off + off_b + lane16, s_rep)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            sf_pipe_w13.producer_commit(sf_prod_w13)
                            sf_prod_w13.advance()
                            peek_s = (
                                sf_pipe_w13.producer_try_acquire(sf_prod_w13)
                                if kt + Int32(1) < k13_cnt
                                else Boolean(True)
                            )

                    acc_pipe.consumer_wait(acc_cons)
                    acc_st = acc_cons.index
                    tCtAcc_base = cute.make_tensor(tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout)
                    tTR_tAcc = thr_t2r.partition_S(
                        cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
                    )
                    cute.copy(tiled_t2r, tTR_tAcc[None, None, None, 0, 0, acc_st * 2], r0)
                    cute.arch.fence_view_async_tmem_load()
                    acc_pipe.consumer_release(acc_cons)
                    acc_cons.advance()

                    if cluster_rank == Int32(1):
                        for b in cutlass.range_constexpr(self.epi_n):
                            if Int32(b) < t_len:
                                st_shared_f32(s_epi_u32 + Uint32((b * 128 + tidx) * 4), r0[b])
                        epi_bar.arrive_and_wait()
                        if tidx == Int32(0):
                            mbarrier_arrive_release_cluster(up_ready_ptr, Int32(0))
                        cute.arch.mbarrier_wait(up_done_ptr, cl_phase)
                        mbarrier_acquire_cluster(up_done_ptr, cl_phase)
                        epi_bar.arrive_and_wait()
                    else:
                        cute.arch.mbarrier_wait(up_ready_ptr, cl_phase)
                        mbarrier_acquire_cluster(up_ready_ptr, cl_phase)
                        for b in cutlass.range_constexpr(self.epi_n):
                            if Int32(b) < t_len:
                                g_f = round_bf16_f32(r0[b])
                                u_f = round_bf16_f32(
                                    ld_shared_cluster_f32(
                                        peer_epi_u32 + Uint32((b * 128 + tidx) * 4)
                                    )
                                )
                                if const_expr(self.use_situ):
                                    y_f = _situ_bf16_scalar(
                                        g_f, u_f, self.gate_softcap, self.up_softcap
                                    )
                                elif const_expr(self.use_swiglu_limit):
                                    y_f = _swiglu_limit_bf16_scalar(
                                        g_f, u_f, self.swiglu_limit
                                    )
                                else:
                                    s_f = round_bf16_f32(
                                        mul_rn(
                                            g_f,
                                            rcp_approx_noftz_f32(
                                                add_rn(one_f, ex2_noftz(mul_rn(g_f, neg_log2_e)))
                                            ),
                                        )
                                    )
                                    y_f = round_bf16_f32(mul_rn(s_f, u_f))
                                rY[b] = y_f
                                w_max = warp_redux_max_f32(abs_f32(y_f))
                                if lane_id == Int32(0):
                                    st_shared_f32(s_wmax_u32 + Uint32((b * 4 + warp_idx) * 4), w_max)
                        epi_bar.arrive_and_wait()
                        if tidx == Int32(0):
                            pipeline_prims.mbarrier_arrive(
                                pipeline_prims.mapa(up_done_ptr.to_llvm_ptr(), Int32(1)),
                                scope=pipeline_prims.MemScope.CLUSTER,
                                relaxed=False,
                            )
                        acts_tile_base = (
                            acts_base
                            + (Int64(m_tile) * num_n13_64 + Int64(n_tile)) * bn64 * Int64(4)
                        )
                        for b in cutlass.range_constexpr(self.epi_n):
                            if Int32(b) < t_len:
                                m0, m1, m2, m3 = ld_shared_v4_f32(s_wmax_u32 + Uint32(b * 16))
                                inv_sc, exp_rep = _fp8_sm_ue8m0_from_4_warp_max(m0, m1, m2, m3)
                                _fp8_sm_cvt_f32_to_e4m3_st_shared(
                                    s_epi_u32 + Uint32(b * 128 + tidx),
                                    mul_rn(rY[b], inv_sc),
                                )
                                if tidx == Int32(b):
                                    st_global_u32(acts_tile_base + Int64(b * 4), exp_rep)
                            else:
                                if tidx == Int32(b):
                                    st_global_u32(acts_tile_base + Int64(b * 4), Uint32(0))
                        epi_bar.arrive_and_wait()
                        actq_tile_base = (
                            actq_base
                            + Int64(m_tile) * bn64 * inter64
                            + Int64(n_tile * Int32(128) + col_chunk_16)
                        )
                        for b0 in cutlass.range_constexpr(0, self.epi_n, 16):
                            b_loc = Int32(b0) + row_chunk_16
                            if (b_loc < Int32(self.epi_n)) & (b_loc < t_len):
                                v0, v1, v2, v3 = ld_shared_v4_u32(
                                    s_epi_u32 + Uint32(b_loc * Int32(128) + col_chunk_16)
                                )
                                st_global_v4_u32(
                                    actq_tile_base + Int64(b_loc) * inter64, v0, v1, v2, v3
                                )
                        cute.arch.fence_proxy("async.global")
                        epi_bar.arrive_and_wait()
                        if tidx == Int32(0):
                            _fp8_sm_global_atomic_add_rel_gpu_u32(
                                td_base + Int64(m_tile) * Int64(4), Uint32(1)
                            )
                    cl_phase = cl_phase ^ Int32(1)
                    work_id = work_id + num_clusters

                if warp_idx == self.sf_warp_id:
                    cute.arch.mbarrier_wait(phase_bar_ptr, Int32(0))
                wp_epi = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.work_stages
                )
                if use_single_n:
                    sf_p = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.ab_stage_w2_s
                    )
                    keep_going = Boolean(True)
                    while keep_going:
                        work_pipe.consumer_wait(wp_epi)
                        w2_id = ld_shared_s32(s_w2id_u32 + Uint32(wp_epi.index * Int32(4)))
                        if w2_id >= total_w2s:
                            work_pipe.consumer_release(wp_epi)
                            wp_epi.advance()
                            keep_going = Boolean(False)
                        else:
                            m_tile = w2_id // num_n_w2
                            n0 = w2_id % num_n_w2
                            if warp_idx == self.sf_warp_id:
                                while _fp8_sm_ld_global_acq_gpu_u32(
                                    td_base + Int64(m_tile) * Int64(4)
                                ) < Uint32(num_n_w13):
                                    pass
                                expert = mTileExpert[m_tile]
                                w2s_e_base = w2s_base + Int64(expert) * w2s_stride_e * Int64(4)
                                w0_row_base = (Int64(n0) << Int64(7)) + Int64(lane_id)
                                acts_m_base = acts_base + Int64(m_tile) * k2_64 * bn64 * Int64(4)
                                w0_0, w0_1, w0_2, w0_3 = Int32(0), Int32(0), Int32(0), Int32(0)
                                peek_s = (
                                    sf_pipe_w2s.producer_try_acquire(sf_p)
                                    if Int32(0) < k2_cnt
                                    else Boolean(True)
                                )
                                for kt in cutlass.range(k2_cnt, unroll=1):
                                    k_sub = kt & Int32(3)
                                    if k_sub == Int32(0):
                                        k_pack = Int64(kt >> Int32(2))
                                        k_w_off = k_pack * w2s_stride_k
                                        p0 = w2s_e_base + (k_w_off + w0_row_base) * Int64(4)
                                        w0_0 = ld_global_s32(p0)
                                        w0_1 = ld_global_s32(p0 + Int64(128))
                                        w0_2 = ld_global_s32(p0 + Int64(256))
                                        w0_3 = ld_global_s32(p0 + Int64(384))
                                    acts_kt = acts_m_base + Int64(kt) * bn64 * Int64(4)
                                    sw = (
                                        Uint32(ld_global_s32(acts_kt + Int64(lane_id * Int32(4))))
                                        if lane_id < Int32(self.bn)
                                        else Uint32(0)
                                    )
                                    sf_pipe_w2s.producer_acquire(sf_p, peek_s)
                                    st = sf_p.index
                                    k_shift = k_sub << Int32(3)
                                    st512 = Uint32(st * Int32(512))
                                    _fp8_sm_st_shared_v4_u32(
                                        sf0_base_u32 + st512 + lane16,
                                        Uint32((w0_0 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                                        Uint32((w0_1 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                                        Uint32((w0_2 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                                        Uint32((w0_3 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                                    )
                                    if lane_id < Int32(self.bn):
                                        st_shared_u32(sfb_base_u32 + st512 + lane16, sw)
                                    cute.arch.fence_proxy("async.shared", space="cta")
                                    sf_pipe_w2s.producer_commit(sf_p)
                                    sf_p.advance()
                                    peek_s = (
                                        sf_pipe_w2s.producer_try_acquire(sf_p)
                                        if kt + Int32(1) < k2_cnt
                                        else Boolean(True)
                                    )
                            t_len = mTileLens[m_tile]
                            n0_b = Int64(n0 * Int32(128)) * Int64(2)
                            if tidx < Int32(self.bn):
                                st_shared_s32(
                                    s_slots_u32 + Uint32(tidx * Int32(4)),
                                    mTileSlots[m_tile, tidx] if tidx < t_len else Int32(-1),
                                )
                            acc_pipe.consumer_wait(acc_cons)
                            acc_st = acc_cons.index
                            tCtAcc_base = cute.make_tensor(
                                tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout
                            )
                            tTR_tAcc = thr_t2r.partition_S(
                                cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
                            )
                            cute.copy(tiled_t2r, tTR_tAcc[None, None, None, 0, 0, acc_st * 2], r0)
                            cute.arch.fence_view_async_tmem_load()
                            acc_pipe.consumer_release(acc_cons)
                            acc_cons.advance()
                            for b in cutlass.range_constexpr(self.epi_n):
                                if Int32(b) < t_len:
                                    _fp8_sm_st_shared_bf16_from_f32(
                                        s_epi_u32 + Uint32((b * 128 + tidx) * 2), r0[b]
                                    )
                            epi_bar.arrive_and_wait()
                            for b0 in cutlass.range_constexpr(0, self.epi_n, 8):
                                b_loc = Int32(b0) + row_in_chunk_8
                                if b_loc < t_len:
                                    slot64 = Int64(
                                        ld_shared_s32(s_slots_u32 + Uint32(b_loc * Int32(4)))
                                    )
                                    row_dst = (
                                        routed_base + slot64 * row_bytes_w2 + col_vec_bytes_8 + n0_b
                                    )
                                    s_off = Uint32(b_loc * Int32(256)) + Uint32(Int32(col_vec_bytes_8))
                                    v0, v1, v2, v3 = ld_shared_v4_u32(s_epi_u32 + s_off)
                                    st_global_v4_u32(row_dst, v0, v1, v2, v3)
                            epi_bar.arrive_and_wait()
                            work_pipe.consumer_release(wp_epi)
                            wp_epi.advance()
                else:
                    sf_p = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.ab_stage_w2_d
                    )
                    keep_going = Boolean(True)
                    while keep_going:
                        work_pipe.consumer_wait(wp_epi)
                        w2_id = ld_shared_s32(s_w2id_u32 + Uint32(wp_epi.index * Int32(4)))
                        if w2_id >= total_w2d:
                            work_pipe.consumer_release(wp_epi)
                            wp_epi.advance()
                            keep_going = Boolean(False)
                        else:
                            m_tile = w2_id // num_n_w2_pairs
                            n_pair = w2_id % num_n_w2_pairs
                            n0 = n_pair << Int32(1)
                            n1 = n0 + Int32(1)
                            has_n1 = n1 < num_n_w2
                            n1_safe = n1 if has_n1 else n0
                            if warp_idx == self.sf_warp_id:
                                while _fp8_sm_ld_global_acq_gpu_u32(
                                    td_base + Int64(m_tile) * Int64(4)
                                ) < Uint32(num_n_w13):
                                    pass
                                expert = mTileExpert[m_tile]
                                w2s_e_base = w2s_base + Int64(expert) * w2s_stride_e * Int64(4)
                                w0_row_base = (Int64(n0) << Int64(7)) + Int64(lane_id)
                                w1_row_base = (Int64(n1_safe) << Int64(7)) + Int64(lane_id)
                                acts_m_base = acts_base + Int64(m_tile) * k2_64 * bn64 * Int64(4)
                                w0_0, w0_1, w0_2, w0_3 = Int32(0), Int32(0), Int32(0), Int32(0)
                                w1_0, w1_1, w1_2, w1_3 = Int32(0), Int32(0), Int32(0), Int32(0)
                                peek_s = (
                                    sf_pipe_w2d.producer_try_acquire(sf_p)
                                    if Int32(0) < k2_cnt
                                    else Boolean(True)
                                )
                                for kt in cutlass.range(k2_cnt, unroll=1):
                                    k_sub = kt & Int32(3)
                                    if k_sub == Int32(0):
                                        k_pack = Int64(kt >> Int32(2))
                                        k_w_off = k_pack * w2s_stride_k
                                        p0 = w2s_e_base + (k_w_off + w0_row_base) * Int64(4)
                                        p1 = w2s_e_base + (k_w_off + w1_row_base) * Int64(4)
                                        w0_0 = ld_global_s32(p0)
                                        w0_1 = ld_global_s32(p0 + Int64(128))
                                        w0_2 = ld_global_s32(p0 + Int64(256))
                                        w0_3 = ld_global_s32(p0 + Int64(384))
                                        w1_0 = ld_global_s32(p1)
                                        w1_1 = ld_global_s32(p1 + Int64(128))
                                        w1_2 = ld_global_s32(p1 + Int64(256))
                                        w1_3 = ld_global_s32(p1 + Int64(384))
                                    acts_kt = acts_m_base + Int64(kt) * bn64 * Int64(4)
                                    sw = (
                                        Uint32(ld_global_s32(acts_kt + Int64(lane_id * Int32(4))))
                                        if lane_id < Int32(self.bn)
                                        else Uint32(0)
                                    )
                                    sf_pipe_w2d.producer_acquire(sf_p, peek_s)
                                    st = sf_p.index
                                    k_shift = k_sub << Int32(3)
                                    st512 = Uint32(st * Int32(512))
                                    _fp8_sm_st_shared_v4_u32(
                                        sf0_base_u32 + st512 + lane16,
                                        Uint32((w0_0 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                                        Uint32((w0_1 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                                        Uint32((w0_2 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                                        Uint32((w0_3 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                                    )
                                    _fp8_sm_st_shared_v4_u32(
                                        sf1_base_u32 + st512 + lane16,
                                        Uint32((w1_0 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                                        Uint32((w1_1 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                                        Uint32((w1_2 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                                        Uint32((w1_3 >> k_shift) & Int32(0xFF)) * Uint32(0x01010101),
                                    )
                                    if lane_id < Int32(self.bn):
                                        st_shared_u32(sfb_base_u32 + st512 + lane16, sw)
                                    cute.arch.fence_proxy("async.shared", space="cta")
                                    sf_pipe_w2d.producer_commit(sf_p)
                                    sf_p.advance()
                                    peek_s = (
                                        sf_pipe_w2d.producer_try_acquire(sf_p)
                                        if kt + Int32(1) < k2_cnt
                                        else Boolean(True)
                                    )
                            t_len = mTileLens[m_tile]
                            n0_b = Int64(n0 * Int32(128)) * Int64(2)
                            n1_b = Int64(n1 * Int32(128)) * Int64(2)
                            if tidx < Int32(self.bn):
                                st_shared_s32(
                                    s_slots_u32 + Uint32(tidx * Int32(4)),
                                    mTileSlots[m_tile, tidx] if tidx < t_len else Int32(-1),
                                )
                            acc_pipe.consumer_wait(acc_cons)
                            acc_st = acc_cons.index
                            tCtAcc_base = cute.make_tensor(
                                tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout
                            )
                            tTR_tAcc = thr_t2r.partition_S(
                                cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
                            )
                            cute.copy(tiled_t2r, tTR_tAcc[None, None, None, 0, 0, acc_st * 2], r0)
                            if has_n1:
                                cute.copy(
                                    tiled_t2r, tTR_tAcc[None, None, None, 0, 0, acc_st * 2 + 1], r1
                                )
                            cute.arch.fence_view_async_tmem_load()
                            acc_pipe.consumer_release(acc_cons)
                            acc_cons.advance()
                            for b in cutlass.range_constexpr(self.epi_n):
                                if Int32(b) < t_len:
                                    off = Uint32((b * 128 + tidx) * 2)
                                    _fp8_sm_st_shared_bf16_from_f32(s_epi_u32 + off, r0[b])
                                    if has_n1:
                                        _fp8_sm_st_shared_bf16_from_f32(
                                            s_epi_u32 + epi_half_bytes + off, r1[b]
                                        )
                            epi_bar.arrive_and_wait()
                            for b0 in cutlass.range_constexpr(0, self.epi_n, 8):
                                b_loc = Int32(b0) + row_in_chunk_8
                                if b_loc < t_len:
                                    slot64 = Int64(
                                        ld_shared_s32(s_slots_u32 + Uint32(b_loc * Int32(4)))
                                    )
                                    row_dst = routed_base + slot64 * row_bytes_w2 + col_vec_bytes_8
                                    s_off = Uint32(b_loc * Int32(256)) + Uint32(Int32(col_vec_bytes_8))
                                    v0, v1, v2, v3 = ld_shared_v4_u32(s_epi_u32 + s_off)
                                    st_global_v4_u32(row_dst + n0_b, v0, v1, v2, v3)
                                    if has_n1:
                                        u0, u1, u2, u3 = ld_shared_v4_u32(
                                            s_epi_u32 + epi_half_bytes + s_off
                                        )
                                        st_global_v4_u32(row_dst + n1_b, u0, u1, u2, u3)
                            epi_bar.arrive_and_wait()
                            work_pipe.consumer_release(wp_epi)
                            wp_epi.advance()

            tmem.relinquish_alloc_permit()
            tmem_free_bar.arrive_and_wait()
            tmem.free(tmem.retrieve_ptr(self.acc_dtype))
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()

    classes = (_Sm100Fp8MoeSortQuant, _Sm100Fp8MoeFusedW13W2, _Sm100Fp8MoeFusedW13W2Cluster2)
    _CUTE_CLASSES_HOLDER[0] = classes
    return classes


def _get_sort_quant_runner(bn: int, do_quant: bool, zero_invalid: bool = False) -> Any:
    key = ("fp8_sm_sort_quant_v4", int(bn), bool(do_quant), bool(zero_invalid))
    fn = _RUNNER_CACHE.get(key)
    if fn is not None:
        return fn
    with _COMPILE_LOCK:
        fn = _RUNNER_CACHE.get(key)
        if fn is not None:
            return fn

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute
            from quack.compile_utils import make_fake_stream

            sort_cls = _build_cute_classes()[0]
            i32, i64 = cutlass.Int32, cutlass.Int64
            bf16, fp8 = cutlass.BFloat16, cutlass.Float8E4M3FN
            ns_s, mt_s, fl_s, mx_s, m_s, h_s, sc_s, nr_s = [cute.sym_int() for _ in range(8)]
            sm_s, sk_s = cute.sym_int64(), cute.sym_int64()
            return cute.compile(
                sort_cls(bn=bn, do_quant=do_quant, zero_invalid=zero_invalid),
                cute.runtime.make_fake_tensor(i32, (ns_s,), stride=(1,), assumed_align=4),
                cute.runtime.make_fake_tensor(i32, (mt_s,), stride=(1,), assumed_align=4),
                cute.runtime.make_fake_tensor(i32, (fl_s,), stride=(1,), assumed_align=4),
                cute.runtime.make_fake_tensor(i32, (mt_s,), stride=(1,), assumed_align=4),
                cute.runtime.make_fake_tensor(i32, (mt_s,), stride=(1,), assumed_align=4),
                cute.runtime.make_fake_tensor(i32, (2,), stride=(1,), assumed_align=4),
                cute.runtime.make_fake_tensor(i32, (ns_s,), stride=(1,), assumed_align=4),
                cute.runtime.make_fake_tensor(bf16, (mx_s, h_s), stride=(h_s, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(fp8, (m_s, h_s), stride=(h_s, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(i32, (m_s, sc_s), stride=(sm_s, sk_s), assumed_align=4),
                cute.runtime.make_fake_tensor(bf16, (nr_s, h_s), stride=(h_s, 1), assumed_align=16),
                i32(64),
                i32(640),
                i32(2560),
                i32(128),
                i32(0),
                i64(64),
                i32(20),
                i32(101),
                make_fake_stream(),
                options="--enable-tvm-ffi",
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_source_files(),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _RUNNER_CACHE[key] = fn
        return fn


def _get_fused_w13w2_runner(
    bn: int,
    ab_stage: int,
    evict_w: bool = True,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_limit: float = 0.0,
) -> Any:
    gc = float(gate_softcap)
    uc = float(up_softcap)
    lim = float(swiglu_limit)
    if gc > 0.0 or uc > 0.0:
        key: tuple[Any, ...] = (
            "fp8_sm_fused_w13w2_situ_v1",
            int(bn),
            int(ab_stage),
            bool(evict_w),
            gc,
            uc,
        )
    elif lim > 0.0:
        key = (
            "fp8_sm_fused_w13w2_limit_v1",
            int(bn),
            int(ab_stage),
            bool(evict_w),
            lim,
        )
    else:
        key = ("fp8_sm_fused_w13w2_v4", int(bn), int(ab_stage), bool(evict_w))
    fn = _RUNNER_CACHE.get(key)
    if fn is not None:
        return fn
    with _COMPILE_LOCK:
        fn = _RUNNER_CACHE.get(key)
        if fn is not None:
            return fn

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute
            from quack.compile_utils import make_fake_stream, make_fake_tensor

            fused_cls = _build_cute_classes()[1]
            i32, i64 = cutlass.Int32, cutlass.Int64
            fp8, bf16 = cutlass.Float8E4M3FN, cutlass.BFloat16
            m_s, h_s, e_s, ti_s, i_s, mt_s, ns_s, hpk_s, ipk_s, ni_s = [cute.sym_int() for _ in range(10)]
            xsm_s, xsk_s, w13e_s, w13k_s, w2e_s, w2k_s = [cute.sym_int64() for _ in range(6)]
            return cute.compile(
                fused_cls(
                    bn=bn,
                    ab_stage=ab_stage,
                    acc_stage=2,
                    evict_w=evict_w,
                    gate_softcap=gc,
                    up_softcap=uc,
                    swiglu_limit=lim,
                ),
                make_fake_tensor(fp8, (m_s, h_s), divisibility=16, leading_dim=1),
                cute.runtime.make_fake_tensor(i32, (m_s, hpk_s), stride=(xsm_s, xsk_s), assumed_align=4),
                make_fake_tensor(fp8, (ti_s, h_s, e_s), divisibility=16, leading_dim=1),
                cute.runtime.make_fake_tensor(i32, (e_s, ti_s, hpk_s), stride=(w13e_s, 1, w13k_s), assumed_align=4),
                make_fake_tensor(fp8, (h_s, i_s, e_s), divisibility=16, leading_dim=1),
                cute.runtime.make_fake_tensor(i32, (e_s, h_s, ipk_s), stride=(w2e_s, 1, w2k_s), assumed_align=4),
                make_fake_tensor(fp8, (mt_s, bn, i_s), divisibility=16, leading_dim=2),
                make_fake_tensor(fp8, (bn, i_s, mt_s), divisibility=16, leading_dim=1),
                make_fake_tensor(i32, (mt_s, ni_s, bn), divisibility=1, leading_dim=2),
                make_fake_tensor(bf16, (ns_s, h_s), divisibility=8, leading_dim=1),
                make_fake_tensor(i32, (mt_s,), divisibility=1, leading_dim=0),
                make_fake_tensor(i32, (mt_s, bn), divisibility=1, leading_dim=1),
                make_fake_tensor(i32, (mt_s,), divisibility=1, leading_dim=0),
                make_fake_tensor(i32, (mt_s,), divisibility=1, leading_dim=0),
                make_fake_tensor(i32, (2,), divisibility=1, leading_dim=0),
                i32(10),
                i32(640),
                i32(2560),
                i64(1),
                i64(64),
                i64(6400),
                i64(1280),
                i64(5120),
                i64(2560),
                i32(148),  # sm-count-ok: compile-time symbolic scalar placeholder
                make_fake_stream(),
                options="--enable-tvm-ffi",
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_source_files(),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _RUNNER_CACHE[key] = fn
        return fn


def _get_fused_w13w2_cluster2_runner(
    bn: int = 8,
    ab_stage_w2_s: int = 10,
    evict_w: bool = True,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_limit: float = 0.0,
) -> Any:
    gc = float(gate_softcap)
    uc = float(up_softcap)
    lim = float(swiglu_limit)
    if gc > 0.0 or uc > 0.0:
        key: tuple[Any, ...] = (
            "fp8_sm_fused_w13w2_cl2_situ_v1",
            int(bn),
            int(ab_stage_w2_s),
            bool(evict_w),
            gc,
            uc,
        )
    elif lim > 0.0:
        key = (
            "fp8_sm_fused_w13w2_cl2_limit_v1",
            int(bn),
            int(ab_stage_w2_s),
            bool(evict_w),
            lim,
        )
    else:
        key = ("fp8_sm_fused_w13w2_cl2_v2", int(bn), int(ab_stage_w2_s), bool(evict_w))
    fn = _RUNNER_CACHE.get(key)
    if fn is not None:
        return fn
    with _COMPILE_LOCK:
        fn = _RUNNER_CACHE.get(key)
        if fn is not None:
            return fn

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute
            from quack.compile_utils import make_fake_stream, make_fake_tensor

            cl2_cls = _build_cute_classes()[2]
            i32, i64 = cutlass.Int32, cutlass.Int64
            fp8, bf16 = cutlass.Float8E4M3FN, cutlass.BFloat16
            m_s, h_s, e_s, ti_s, i_s, mt_s, ns_s, hpk_s, ipk_s, ni_s = [
                cute.sym_int() for _ in range(10)
            ]
            xsm_s, xsk_s, w13e_s, w13k_s, w2e_s, w2k_s = [cute.sym_int64() for _ in range(6)]
            return cute.compile(
                cl2_cls(
                    bn=bn,
                    ab_stage_w2_s=ab_stage_w2_s,
                    acc_stage=2,
                    evict_w=evict_w,
                    gate_softcap=gc,
                    up_softcap=uc,
                    swiglu_limit=lim,
                ),
                make_fake_tensor(fp8, (m_s, h_s), divisibility=16, leading_dim=1),
                cute.runtime.make_fake_tensor(
                    i32, (m_s, hpk_s), stride=(xsm_s, xsk_s), assumed_align=4
                ),
                make_fake_tensor(fp8, (ti_s, h_s, e_s), divisibility=16, leading_dim=1),
                cute.runtime.make_fake_tensor(
                    i32, (e_s, ti_s, hpk_s), stride=(w13e_s, 1, w13k_s), assumed_align=4
                ),
                make_fake_tensor(fp8, (h_s, i_s, e_s), divisibility=16, leading_dim=1),
                cute.runtime.make_fake_tensor(
                    i32, (e_s, h_s, ipk_s), stride=(w2e_s, 1, w2k_s), assumed_align=4
                ),
                make_fake_tensor(fp8, (mt_s, bn, i_s), divisibility=16, leading_dim=2),
                make_fake_tensor(fp8, (bn, i_s, mt_s), divisibility=16, leading_dim=1),
                make_fake_tensor(i32, (mt_s, ni_s, bn), divisibility=1, leading_dim=2),
                make_fake_tensor(bf16, (ns_s, h_s), divisibility=8, leading_dim=1),
                make_fake_tensor(i32, (mt_s,), divisibility=1, leading_dim=0),
                make_fake_tensor(i32, (mt_s, bn), divisibility=1, leading_dim=1),
                make_fake_tensor(i32, (mt_s,), divisibility=1, leading_dim=0),
                make_fake_tensor(i32, (mt_s,), divisibility=1, leading_dim=0),
                make_fake_tensor(i32, (2,), divisibility=1, leading_dim=0),
                i32(10),
                i32(640),
                i32(2560),
                i64(1),
                i64(64),
                i64(6400),
                i64(1280),
                i64(5120),
                i64(2560),
                i32(148),  # sm-count-ok: compile-time symbolic scalar placeholder
                make_fake_stream(),
                options="--enable-tvm-ffi",
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_source_files(),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _RUNNER_CACHE[key] = fn
        return fn


def select_fp8_small_m_schedule(
    num_tokens: int,
    num_local_experts: int,
    top_k: int,
    *,
    expert_offset: int = 0,
    num_total_experts: int | None = None,
) -> tuple[int, int, bool] | None:
    """Return ``(bn, ab_stage, evict_w)`` for small-M FP8 MoE, or ``None`` to use DeepGEMM."""
    num_slots = num_tokens * top_k
    if num_slots <= 0 or num_slots > _FP8_SMALL_M_MAX_SLOTS:
        return None
    eff_experts = (
        max(num_local_experts, int(num_total_experts))
        if num_total_experts is not None
        else max(num_local_experts, expert_offset + num_local_experts)
    )
    avg = num_slots / max(1, eff_experts)
    # EP All-to-All single-shot padded buffers arrive as top_k=1 with expert_offset=0 and
    # ~1/ep_size valid slots (e.g. n_buf=2560..10240 for E_local=128 at M=64..256).
    if top_k == 1 and expert_offset == 0 and num_total_experts is None:
        if avg <= 8.0:
            return (8, 6, True)
        if avg <= 36.0:
            return (16, 6, True)
        if avg <= 96.0:
            return (32, 5, True)
        return None
    # avg <= 8.0 keeps bn=8 (double active tiles across 148/152 SMs, ab_stage=6) over bn=16 (-2..-3% on B200/GB300).
    if avg <= 8.0:
        return (8, 6, True)
    if avg <= 12.0:
        return (16, 6, True)
    if avg <= _FP8_SMALL_M_MAX_AVG:
        return (32, 5, True)
    return None


def should_use_fp8_small_m_cluster2(
    num_tokens: int,
    num_local_experts: int,
    top_k: int,
    hidden_dim: int,
    *,
    expert_offset: int = 0,
    num_total_experts: int | None = None,
    bn: int = 8,
    evict_w: bool = True,
) -> bool:
    """Return True when the ultra-low-M persistent Cluster-2 Gate||Up kernel outperforms 1-CTA."""
    if bn != 8 or not evict_w or hidden_dim < 256 or (hidden_dim & 255) != 0:
        return False
    num_slots = num_tokens * top_k
    if num_slots <= 0 or num_slots > _FP8_SMALL_M_MAX_SLOTS:
        return False
    if top_k == 1 and expert_offset == 0 and num_total_experts is None:
        return (num_slots / max(1, num_local_experts)) <= 0.5
    eff_experts = (
        max(num_local_experts, int(num_total_experts))
        if num_total_experts is not None
        else max(num_local_experts, expert_offset + num_local_experts)
    )
    return (num_slots / max(1, eff_experts)) <= 0.12


def supports_fp8_small_m_cute(
    hidden: int,
    intermediate: int,
    num_local_experts: int,
    num_route_slots: int,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    device: torch.device,
) -> bool:
    """Return True iff the SM100 CuTe fused swapped-AB FP8 small-M path supports these tensors."""
    return (
        is_sm100(device)
        and hidden >= 128
        and intermediate >= 128
        and (hidden & 127) == 0
        and (intermediate & 127) == 0
        and 1 <= num_local_experts <= _FP8_SMALL_M_MAX_EXPERTS
        and 1 <= num_route_slots <= _FP8_SMALL_M_MAX_SLOTS
        and w13_fp8.is_contiguous()
        and w2_fp8.is_contiguous()
        and (w13_fp8.data_ptr() & 15) == 0
        and (w2_fp8.data_ptr() & 15) == 0
        and w13_scale.dtype is torch.int32
        and w2_scale.dtype is torch.int32
        and w13_scale.stride(1) == 1
        and w2_scale.stride(1) == 1
    )


def sm100_fp8_small_m_cute_prepare(
    device: torch.device | int | None = None,
    *,
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
    swiglu_limit: float = 0.0,
) -> dict[str, Any]:
    """Precompile and AOT-cache SM100 CuTe FP8 small-M MoE kernels for default schedules."""
    if device is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    elif isinstance(device, int):
        dev = torch.device("cuda", device)
    else:
        dev = device
    if not is_sm100(dev):
        raise RuntimeError(f"sm100_fp8_small_m_cute_prepare requires SM100 CUDA device, got {dev}")
    gc = 0.0 if gate_softcap is None else float(gate_softcap)
    uc = 0.0 if up_softcap is None else float(up_softcap)
    lim = float(swiglu_limit)
    if lim < 0.0 or (lim > 0.0 and (gc > 0.0 or uc > 0.0)):
        raise ValueError(
            f"sm100_fp8_small_m_cute_prepare: invalid swiglu_limit={lim} with softcaps ({gc}, {uc})"
        )
    configs = (
        (8, 6, True),
        (16, 6, True),
        (32, 5, True),
    )
    cluster2_configs = ((8, 10, True),)
    with torch.cuda.device(dev):
        for bn in (8, 16, 32):
            for do_quant in (False, True):
                for zero_invalid in (False, True):
                    _get_sort_quant_runner(bn, do_quant, zero_invalid)
        for cfg in configs:
            _get_fused_w13w2_runner(*cfg, gate_softcap=gc, up_softcap=uc, swiglu_limit=lim)
        for ccfg in cluster2_configs:
            _get_fused_w13w2_cluster2_runner(*ccfg, gate_softcap=gc, up_softcap=uc, swiglu_limit=lim)
    return {
        "device": str(dev),
        "configs": configs,
        "cluster2_configs": cluster2_configs,
        "gate_softcap": gc,
        "up_softcap": uc,
        "swiglu_limit": lim,
    }


def sm100_fp8_small_m_routed_cute(
    hidden: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    ids_contig: torch.Tensor,
    *,
    expert_offset: int = 0,
    num_total_experts: int | None = None,
    prequant_x: tuple[torch.Tensor, torch.Tensor] | None = None,
    routed_out: torch.Tensor | None = None,
    zero_invalid_routed: bool = False,
    schedule_override: tuple[int, int, bool] | None = None,
    cluster_override: bool | None = None,
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
    swiglu_limit: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run SM100 CuTe fused swapped-AB FP8 small-M MoE returning ``(routed [M*K, H], inv_flat [M*K])``."""
    dev = hidden.device
    num_tokens, hidden_dim = int(hidden.shape[0]), int(hidden.shape[1])
    num_local_experts = int(w13_fp8.shape[0])
    intermediate = int(w13_fp8.shape[1]) // 2
    top_k = int(ids_contig.shape[1])
    num_slots = num_tokens * top_k
    s_cols = (hidden_dim + 511) >> 9
    num_n_w13 = intermediate >> 7
    num_n_w2 = hidden_dim >> 7
    num_n_w2_pairs = (num_n_w2 + 1) >> 1

    if schedule_override is not None:
        bn, ab_stage, evict_w = schedule_override
    else:
        sched = select_fp8_small_m_schedule(
            num_tokens,
            num_local_experts,
            top_k,
            expert_offset=expert_offset,
            num_total_experts=num_total_experts,
        )
        if sched is None:
            bn, ab_stage, evict_w = (32, 5, True)
        else:
            bn, ab_stage, evict_w = sched

    max_tiles = max(1, min(num_slots, (num_slots + bn - 1) // bn + num_local_experts))
    num_sms = _arch_sm_count(dev)

    if cluster_override is not None:
        use_cluster2 = (
            bool(cluster_override)
            and bn == 8
            and hidden_dim >= 256
            and (hidden_dim & 255) == 0
            and num_sms >= 2
        )
    else:
        use_cluster2 = num_sms >= 2 and should_use_fp8_small_m_cluster2(
            num_tokens,
            num_local_experts,
            top_k,
            hidden_dim,
            expert_offset=expert_offset,
            num_total_experts=num_total_experts,
            bn=bn,
            evict_w=evict_w,
        )

    dev_idx = dev.index
    need_dev_ctx = dev_idx is not None and dev_idx != torch.cuda.current_device()
    dev_ctx = torch.cuda.device(dev) if need_dev_ctx else contextlib.nullcontext()

    with dev_ctx:
        if prequant_x is None and hidden.dtype is not torch.bfloat16:
            prequant_x = fp8_quantize_act_1x128(hidden, use_ue8m0=True, pack_ue8m0=True)

        do_quant = prequant_x is None
        if prequant_x is not None:
            x_fp8, x_scale = prequant_x
            if not x_fp8.is_contiguous():
                x_fp8 = x_fp8.contiguous()
            if (x_fp8.data_ptr() & 15) != 0:
                x_fp8 = x_fp8.clone(memory_format=torch.contiguous_format)
            x_bf16_arg = (
                hidden
                if (
                    hidden.dtype is torch.bfloat16
                    and hidden.is_contiguous()
                    and (hidden.data_ptr() & 15) == 0
                )
                else torch.empty((1, hidden_dim), dtype=torch.bfloat16, device=dev)
            )
            xs_stride_m = int(x_scale.stride(0))
            xs_stride_k = int(x_scale.stride(1))
            grid_quant = 0
        else:
            x_bf16_arg = hidden if hidden.is_contiguous() else hidden.contiguous()
            if (x_bf16_arg.data_ptr() & 15) != 0:
                x_bf16_arg = x_bf16_arg.clone(memory_format=torch.contiguous_format)
            aligned_m = (num_tokens + 3) & ~3
            x_fp8 = torch.empty((num_tokens, hidden_dim), dtype=torch.float8_e4m3fn, device=dev)
            x_scale = torch.empty_strided((num_tokens, s_cols), (1, aligned_m), dtype=torch.int32, device=dev)
            xs_stride_m = 1
            xs_stride_k = aligned_m
            grid_quant = (num_tokens * s_cols + 15) >> 4

        routed = (
            routed_out.view(num_slots, hidden_dim)
            if routed_out is not None
            else torch.empty((num_slots, hidden_dim), dtype=torch.bfloat16, device=dev)
        )
        use_fused_zero = bool(zero_invalid_routed) and (routed.data_ptr() & 15) == 0
        if zero_invalid_routed and not use_fused_zero:
            routed.zero_()
        grid_zero = ((num_slots + 7) >> 3) if use_fused_zero else 0
        grid_sq_total = 1 + grid_quant + grid_zero

        # Single flat int32 workspace for sort metadata + W13->W2 tile completion + W2 counter.
        ws_len = max_tiles * (3 + bn) + 2 + num_slots
        ws = torch.empty((ws_len,), dtype=torch.int32, device=dev)
        off0 = max_tiles
        off1 = off0 + max_tiles * bn
        off2 = off1 + max_tiles
        off3 = off2 + max_tiles
        off4 = off3 + 2
        tile_expert = ws[:off0]
        tile_slots_flat = ws[off0:off1]
        tile_slots = tile_slots_flat.view(max_tiles, bn)
        tile_lens = ws[off1:off2]
        tile_done = ws[off2:off3]
        num_tiles = ws[off3:off4]
        inv_flat = ws[off4:]

        gc = 0.0 if gate_softcap is None else float(gate_softcap)
        uc = 0.0 if up_softcap is None else float(up_softcap)
        lim = float(swiglu_limit)
        if lim < 0.0 or (lim > 0.0 and (gc > 0.0 or uc > 0.0)):
            raise ValueError(
                f"sm100_fp8_small_m_routed_cute: invalid swiglu_limit={lim} with softcaps ({gc}, {uc})"
            )
        sort_quant_fn = _get_sort_quant_runner(bn, do_quant, use_fused_zero)
        fused_fn = (
            _get_fused_w13w2_cluster2_runner(
                bn, 10, evict_w, gate_softcap=gc, up_softcap=uc, swiglu_limit=lim
            )
            if use_cluster2
            else _get_fused_w13w2_runner(
                bn, ab_stage, evict_w, gate_softcap=gc, up_softcap=uc, swiglu_limit=lim
            )
        )

        sort_quant_fn(
            ids_contig.view(-1),
            tile_expert,
            tile_slots_flat,
            tile_lens,
            tile_done,
            num_tiles,
            inv_flat,
            x_bf16_arg,
            x_fp8,
            x_scale,
            routed,
            num_tokens,
            num_slots,
            hidden_dim,
            num_local_experts,
            expert_offset,
            xs_stride_k,
            grid_quant,
            grid_sq_total,
        )

        act_q = torch.empty((max_tiles, bn, intermediate), dtype=torch.float8_e4m3fn, device=dev)
        act_s = torch.empty((max_tiles, num_n_w13, bn), dtype=torch.int32, device=dev)

        # Must stay <= num_sms so all CTAs are simultaneously resident (deadlock-free W13->W2 sync).
        if use_cluster2:
            max_cl2_grid = max(2, num_sms & ~1)
            want_grid = max(2, max_tiles * max(num_n_w13 * 2, num_n_w2))
            grid_fused = min(max_cl2_grid, (want_grid + 1) & ~1)
        else:
            grid_fused = max(1, min(num_sms, max_tiles * max(num_n_w13, num_n_w2_pairs)))
        fused_fn(
            x_fp8,
            x_scale,
            w13_fp8.permute(1, 2, 0),
            w13_scale,
            w2_fp8.permute(1, 2, 0),
            w2_scale,
            act_q,
            act_q.permute(1, 2, 0),
            act_s,
            routed,
            tile_expert,
            tile_slots,
            tile_lens,
            tile_done,
            num_tiles,
            top_k,
            intermediate,
            hidden_dim,
            xs_stride_m,
            xs_stride_k,
            int(w13_scale.stride(0)),
            int(w13_scale.stride(2)),
            int(w2_scale.stride(0)),
            int(w2_scale.stride(2)),
            grid_fused,
        )
        del act_q, act_s, x_fp8, x_scale
        return routed, inv_flat


__all__ = [
    "select_fp8_small_m_schedule",
    "should_use_fp8_small_m_cluster2",
    "sm100_fp8_small_m_cute_prepare",
    "sm100_fp8_small_m_routed_cute",
    "supports_fp8_small_m_cute",
]
