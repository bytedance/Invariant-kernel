# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 CuTe DSL ``tcgen05`` atomic-free Wave-2 OTF backward kernels for Inkling-2 attention.

Physical Schedule Sheet (SM100 / B200, ``D=128``, BF16, ``CtaGroup.ONE``, ``384T``):

1. :class:`Inkling2BwdDQOtfSm100` (Q-outer OTF: ``dQ`` + ``dr_eff`` + deterministic ``mDRelProjPart``)
   - Recomputes ``Rel = r_eff @ rel_proj`` on the fly via ``tcgen05.mma(128, 128, 16)``
     with zero ``[T, HQ, 1024]`` ``mRel``/``mDRel`` HBM allocation, fires dual
     ``tcgen05.mma(128, 16, 128)`` for atomic-free ``dr_eff`` and persistent
     ``num_slots = sm_count`` FP32 ``mDRelProjPart`` (``9.25 MiB``), reduced
     deterministically by :class:`Inkling2DRelProjReduceSm100`.
2. :class:`Inkling2BwdDKVOtfSm100` (KV-outer OTF: atomic-free ``dK`` + ``dV`` across all ``GQA`` heads)
   - Overlapped 4-GEMM pipeline with on-the-fly ``K=16`` ``tcgen05.mma`` relative
     bias recomputation isolated to relative-window tiles (``96.5%`` pure interior on Full).

Zero inline PTX lives in this module (all PTX math comes from ``..common.cute_ptx_math``).
All 10 OTF kernels compile offline on CPU targeting ``sm_100a`` via ``load_or_compile_cute_aot``
(superseded Wave-1 materialized ``Inkling2BwdDQSm100`` / ``Inkling2BwdDKVSm100`` were
removed pre-release; materialized Triton fallback stays in
``attention.py``).
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import torch

from ..common.arch import is_sm100 as _is_sm100_arch
from ..common.arch import sm_count as _sm_count_arch
from ..common.cute_aot_cache import (
    is_aligned_16b,
    load_or_compile_cute_aot,
    make_fake_1d,
    make_fake_2d,
    make_fake_2d_fixed,
    make_fake_3d_bf16,
    make_fake_3d_f32,
)
from .spec import D as _HEAD_DIM
from .spec import D_REL as _D_REL
from .spec import LOG2_E, REL_EXTENT, W_SWA

try:
    import cuda.bindings.driver as cuda
    import cutlass
    from cutlass import BFloat16, Float32, Int32, Int64, Uint32, const_expr
    import cutlass.cute as cute
    import cutlass.cute.nvgpu.cpasync as cpasync
    import cutlass.cute.nvgpu.tcgen05 as tcgen05
    import cutlass.pipeline as pipeline
    import cutlass.utils as utils
    import cutlass.utils.blackwell_helpers as bh
    from ..common import cute_ptx_math as _cute_ptx_math
    from ..common.cute_ptx_math import (
        _pack_bf16x2,
        _shfl_idx_s32,
        _unpack_bf16x2,
    )
    import flash_attn.cute.blackwell_helpers as fbh

    _HAS_CUTE_SM100 = True
except Exception:  # pragma: no cover - CPU-only without CUTLASS DSL
    cuda = None  # type: ignore[assignment]
    cutlass = None  # type: ignore[assignment]
    cute = None  # type: ignore[assignment]
    cpasync = None  # type: ignore[assignment]
    tcgen05 = None  # type: ignore[assignment]
    pipeline = None  # type: ignore[assignment]
    utils = None  # type: ignore[assignment]
    bh = None  # type: ignore[assignment]
    fbh = None  # type: ignore[assignment]
    _cute_ptx_math = None  # type: ignore[assignment]
    _HAS_CUTE_SM100 = False


_EVICT_FIRST = 0x12F0000000000000
_EVICT_NORMAL = 0x1000000000000000

_BWD_TILE_M: int = 128
_BWD_TILE_N: int = 128
_BWD_HALF_N: int = 64
_BWD_THREADS: int = 384

_COMPILE_LOCK = threading.Lock()
_DQ_OTF_CACHE: dict[tuple[Any, ...], Any] = {}
_DKV_OTF_CACHE: dict[tuple[Any, ...], Any] = {}
_DREL_REDUCE_CACHE: dict[tuple[Any, ...], Any] = {}


def is_inkling2_cute_bwd_sm100_available(device: torch.device | None = None) -> bool:
    """Return True when SM100 CuTe DSL backward kernels can run on ``device``."""
    if not _HAS_CUTE_SM100 or not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
        return False
    return bool(_is_sm100_arch(device))


def can_use_inkling2_cute_bwd_otf(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r_eff: torch.Tensor,
    rel_proj: torch.Tensor,
    do_sink: torch.Tensor,
    delta: torch.Tensor,
    lse_tot: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    dr_eff: torch.Tensor,
    drel_proj: torch.Tensor,
    *,
    is_local: bool,
    window_size: int,
) -> bool:
    """Return True when SM100 CuTe OTF backward can run without materializing ``mRel``/``mDRel``."""
    if not is_inkling2_cute_bwd_sm100_available(q.device):
        return False
    if (
        q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or v.dtype != torch.bfloat16
        or r_eff.dtype != torch.bfloat16
        or rel_proj.dtype != torch.bfloat16
        or do_sink.dtype != torch.bfloat16
        or dq.dtype != torch.bfloat16
        or dk.dtype != torch.bfloat16
        or dv.dtype != torch.bfloat16
        or dr_eff.dtype != torch.bfloat16
    ):
        return False
    if drel_proj.dtype not in (torch.bfloat16, torch.float32):
        return False
    if delta.dtype != torch.float32 or lse_tot.dtype != torch.float32:
        return False
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3 or r_eff.ndim != 3 or dr_eff.ndim != 3:
        return False
    if delta.ndim != 2 or lse_tot.ndim != 2:
        return False
    if tuple(delta.shape) != (int(q.shape[0]), int(q.shape[1])) or tuple(lse_tot.shape) != (
        int(q.shape[0]),
        int(q.shape[1]),
    ):
        return False
    if rel_proj.ndim != 2 or drel_proj.ndim != 2:
        return False
    if int(q.shape[-1]) != _HEAD_DIM or int(k.shape[-1]) != _HEAD_DIM or int(v.shape[-1]) != _HEAD_DIM:
        return False
    if int(r_eff.shape[-1]) != _D_REL or int(dr_eff.shape[-1]) != _D_REL:
        return False
    if tuple(r_eff.shape) != (int(q.shape[0]), int(q.shape[1]), _D_REL):
        return False
    if tuple(dr_eff.shape) != tuple(r_eff.shape):
        return False
    if tuple(rel_proj.shape) != (_D_REL, REL_EXTENT) or tuple(drel_proj.shape) != (_D_REL, REL_EXTENT):
        return False
    if is_local and int(window_size) != W_SWA:
        return False
    hq, hkv = int(q.shape[1]), int(k.shape[1])
    if hq <= 0 or hkv <= 0 or (hq % hkv) != 0:
        return False
    rel_proj_ok = is_aligned_16b(rel_proj) or (
        rel_proj.transpose(0, 1).is_contiguous() and (rel_proj.data_ptr() % 16) == 0
    )
    if not (
        is_aligned_16b(q)
        and is_aligned_16b(k)
        and is_aligned_16b(v)
        and is_aligned_16b(r_eff)
        and rel_proj_ok
        and is_aligned_16b(do_sink)
        and is_aligned_16b(dq)
        and is_aligned_16b(dk)
        and is_aligned_16b(dv)
        and is_aligned_16b(dr_eff)
    ):
        return False
    if drel_proj.stride(-1) != 1 or (drel_proj.data_ptr() % 4) != 0:
        return False
    if delta.stride(-1) != 1 or lse_tot.stride(-1) != 1:
        return False
    return True


if _HAS_CUTE_SM100:

    @cute.jit
    def _swap16_i32(x: Int32) -> Int32:
        return ((x >> Int32(16)) & Int32(0xFFFF)) | (x << Int32(16))

    @cute.jit
    def _shift1_bf16_i32(lo_w: Int32, hi_w: Int32) -> Int32:
        return ((lo_w >> Int32(16)) & Int32(0xFFFF)) | (hi_w << Int32(16))

    @cute.jit
    def _barrel_shift_bf16x8(
        a0: Int32,
        a1: Int32,
        a2: Int32,
        a3: Int32,
        b0: Int32,
        b1: Int32,
        b2: Int32,
        b3: Int32,
        shift: Int32,
    ):
        """Left-shift 16 packed BF16s (a0..a3, b0..b3) by ``shift in 0..7`` BF16 elements."""
        if (shift & Int32(4)) != Int32(0):
            a0, a1, a2, a3, b0, b1 = a2, a3, b0, b1, b2, b3
        if (shift & Int32(2)) != Int32(0):
            a0, a1, a2, a3, b0 = a1, a2, a3, b0, b1
        if (shift & Int32(1)) != Int32(0):
            a0 = _shift1_bf16_i32(a0, a1)
            a1 = _shift1_bf16_i32(a1, a2)
            a2 = _shift1_bf16_i32(a2, a3)
            a3 = _shift1_bf16_i32(a3, b0)
        return a0, a1, a2, a3

    @cute.jit
    def _otf_rel_chunk_flags(c_mid: Int32, q_off: Int32):
        """Return CTA-uniform chunk flags ``(need_c0, need_cm1, need_cp1, has_rel)``."""
        need_c0 = (c_mid >= Int32(0)) and (c_mid < Int32(8))
        need_cm1 = (c_mid >= Int32(1)) and (c_mid <= Int32(8))
        need_cp1 = (q_off != Int32(0)) and (c_mid >= Int32(-1)) and (c_mid <= Int32(6))
        has_rel = need_c0 or need_cm1 or need_cp1
        return need_c0, need_cm1, need_cp1, has_rel

    @cute.jit
    def _load_r_cpasync_32t(
        mR_v,
        sR_flat,
        q_start: Int32,
        q_local_0: Int32,
        q_len: Int32,
        hq_i64: Int64,
        lane: Int32,
        cp_atom,
    ) -> None:
        """32T async ``cp.async.cg.128`` (HW zero-fill) loading ``sR [128, 16]`` (4 KiB)."""
        pred = cute.make_rmem_tensor(cute.make_layout((8,), stride=(0,)), cutlass.Boolean)
        for it in cutlass.range_constexpr(8):
            idx = Int32(it * 32) + lane
            r = idx >> Int32(1)
            k_blk = idx & Int32(1)
            q_r = q_local_0 + r
            ok = q_r < q_len
            pred[0] = ok
            tok_i64 = Int64(q_start + q_r) if ok else Int64(0)
            cute.copy(cp_atom, mR_v[tok_i64, hq_i64, k_blk, None], sR_flat[r, k_blk, None], pred=pred)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()

    @cute.jit
    def _load_relproj_cpasync_32t(
        mRelProj_v,
        sP_flat,
        chunk_idx: Int32,
        lane: Int32,
        cp_atom,
    ) -> None:
        """32T async ``cp.async.cg.128`` loading ``sRelProj_c [16, 128]`` (4 KiB) into ``S<3,4,3>``."""
        c_off = chunk_idx << Int32(4)
        for it in cutlass.range_constexpr(8):
            idx = Int32(it * 32) + lane
            k_row = idx >> Int32(4)
            c_blk = idx & Int32(15)
            cute.copy(
                cp_atom,
                mRelProj_v[k_row, c_off + c_blk, None],
                sP_flat[k_row, c_blk >> Int32(3), c_blk & Int32(7), None],
            )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()

    @cute.jit
    def _load_r_and_proj_cpasync_32t(
        mR_v,
        mRelProj_v,
        sR_flat,
        sP0_flat,
        sP1_flat,
        sP2_flat,
        q_start: Int32,
        q_local_0: Int32,
        q_len: Int32,
        hq_i64: Int64,
        c_mid: Int32,
        need_c0,
        need_cm1,
        need_cp1,
        lane: Int32,
        cp_atom,
        self_attn: cutlass.Constexpr[bool] = False,
    ) -> None:
        """32T batched ``cp.async.ca.128`` loading ``sR`` (4 KiB) + active ``sRelProj`` chunks (4 KiB each)."""
        pred = cute.make_rmem_tensor(cute.make_layout((8,), stride=(0,)), cutlass.Boolean)
        for it in cutlass.range_constexpr(8):
            idx = Int32(it * 32) + lane
            r = idx >> Int32(1)
            k_blk = idx & Int32(1)
            q_r = q_local_0 + r
            ok = q_r < q_len
            pred[0] = ok
            tok_i64 = Int64(q_start + q_r) if ok else Int64(0)
            cute.copy(cp_atom, mR_v[tok_i64, hq_i64, k_blk, None], sR_flat[r, k_blk, None], pred=pred)

        if need_c0:
            c_off = c_mid << Int32(4)
            for it in cutlass.range_constexpr(8):
                idx = Int32(it * 32) + lane
                k_row = idx >> Int32(4)
                c_blk = idx & Int32(15)
                cute.copy(
                    cp_atom,
                    mRelProj_v[k_row, c_off + c_blk, None],
                    sP0_flat[k_row, c_blk >> Int32(3), c_blk & Int32(7), None],
                )
        if need_cm1:
            c_off = (c_mid - Int32(1)) << Int32(4)
            for it in cutlass.range_constexpr(8):
                idx = Int32(it * 32) + lane
                k_row = idx >> Int32(4)
                c_blk = idx & Int32(15)
                cute.copy(
                    cp_atom,
                    mRelProj_v[k_row, c_off + c_blk, None],
                    sP1_flat[k_row, c_blk >> Int32(3), c_blk & Int32(7), None],
                )
        if const_expr(not self_attn):
            if need_cp1:
                c_off = (c_mid + Int32(1)) << Int32(4)
                for it in cutlass.range_constexpr(8):
                    idx = Int32(it * 32) + lane
                    k_row = idx >> Int32(4)
                    c_blk = idx & Int32(15)
                    cute.copy(
                        cp_atom,
                        mRelProj_v[k_row, c_off + c_blk, None],
                        sP2_flat[k_row, c_blk >> Int32(3), c_blk & Int32(7), None],
                    )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()

    # ========================================================================
    # Kernel 3: Inkling2BwdDQOtfSm100 (Persistent Q-Outer OTF: dQ + dr_eff + drel_proj)
    # ========================================================================

    class Inkling2BwdDQOtfSm100:
        """SM100 ``tcgen05`` persistent 384T Q-outer OTF backward kernel (zero ``mRel``/``mDRel`` HBM)."""

        def __init__(
            self,
            *,
            is_local: bool = False,
            self_attn: bool = False,
            window_size: int = W_SWA,
            rel_extent: int = REL_EXTENT,
            evict_kv: bool = False,
        ) -> None:
            self.is_local = bool(is_local)
            self.self_attn = bool(self_attn)
            self.window_size = int(window_size)
            self.rel_extent = int(rel_extent)
            self.k_stages_p1 = 2 if self.is_local else 3
            self.k_stages_p2 = 2
            self.v_stages = 1
            self.evict_kv = bool(evict_kv)

        @cute.jit
        def __call__(
            self,
            mQ_raw: cute.Tensor,          # [total_q, HQ, 128] bf16
            mK_raw: cute.Tensor,          # [total_k, HKV, 128] bf16
            mV_raw: cute.Tensor,          # [total_k, HKV, 128] bf16
            mR_raw: cute.Tensor,          # [total_q, HQ, 16] bf16
            mRelProj: cute.Tensor,        # [16, 1024] bf16
            mDO_raw: cute.Tensor,         # [total_q, HQ, 128] bf16
            mDelta: cute.Tensor,          # [total_q, HQ] fp32
            mLseTot: cute.Tensor,         # [total_q, HQ] fp32
            mDQ: cute.Tensor,             # [total_q, HQ, 128] bf16
            mDR_eff: cute.Tensor,         # [total_q, HQ, 16] bf16
            mDRelProjPart: cute.Tensor,   # [num_slots, 1024, 16] fp32
            mCuQ: cute.Tensor,            # [B + 1] int32
            mCuK: cute.Tensor,            # [B + 1] int32
            softmax_scale: Float32,
            inv_scale: Float32,
            scale_log2: Float32,
            B: Int32,
            HQ: Int32,
            GQA: Int32,
            num_m_blocks: Int32,
            total_work: Int32,
            num_slots: Int32,
            stream: cuda.CUstream,
        ):
            mma_qk = bh.make_trivial_tiled_mma(
                BFloat16,
                BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
                Float32,
                tcgen05.CtaGroup.ONE,
                (_BWD_TILE_M, _BWD_TILE_N),
            )
            mma_dq = bh.make_trivial_tiled_mma(
                BFloat16,
                BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.MN,
                Float32,
                tcgen05.CtaGroup.ONE,
                (_BWD_TILE_M, _HEAD_DIM),
                tcgen05.OperandSource.TMEM,
            )
            mma_rel = bh.make_trivial_tiled_mma(
                BFloat16,
                BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.MN,
                Float32,
                tcgen05.CtaGroup.ONE,
                (_BWD_TILE_M, _BWD_TILE_N),
            )
            mma_dr = bh.make_trivial_tiled_mma(
                BFloat16,
                BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
                Float32,
                tcgen05.CtaGroup.ONE,
                (_BWD_TILE_M, _D_REL),
            )
            mma_dp = bh.make_trivial_tiled_mma(
                BFloat16,
                BFloat16,
                cute.nvgpu.OperandMajorMode.MN,
                cute.nvgpu.OperandMajorMode.MN,
                Float32,
                tcgen05.CtaGroup.ONE,
                (_BWD_TILE_M, _D_REL),
            )

            tiler_qk = (_BWD_TILE_M, _BWD_TILE_N, _HEAD_DIM)
            tiler_dq = (_BWD_TILE_M, _HEAD_DIM, _BWD_TILE_N)

            sQ_layout = bh.make_smem_layout_a(mma_qk, tiler_qk, BFloat16, 1)
            sDO_layout = bh.make_smem_layout_a(mma_qk, tiler_qk, BFloat16, 1)
            sK_qk_layout = bh.make_smem_layout_b(mma_qk, tiler_qk, BFloat16, self.k_stages_p1)
            sK_dq_layout = bh.make_smem_layout_b(mma_dq, tiler_dq, BFloat16, self.k_stages_p1)
            sK_qk_p2_layout = bh.make_smem_layout_b(mma_qk, tiler_qk, BFloat16, self.k_stages_p2)
            sK_dq_p2_layout = bh.make_smem_layout_b(mma_dq, tiler_dq, BFloat16, self.k_stages_p2)
            sV_layout = bh.make_smem_layout_b(mma_qk, tiler_qk, BFloat16, self.v_stages)
            tDA_layout = bh.make_smem_layout_a(mma_dq, tiler_dq, BFloat16, 2)

            sR_a_l = bh.make_smem_layout_a(mma_rel, (_BWD_TILE_M, _BWD_TILE_N, _D_REL), BFloat16, 1)
            sR_b_l = bh.make_smem_layout_b(mma_dp, (_BWD_TILE_M, _D_REL, _BWD_TILE_N), BFloat16, 1)
            sP_b1_l = bh.make_smem_layout_b(mma_rel, (_BWD_TILE_M, _BWD_TILE_N, _D_REL), BFloat16, 1)
            sP_b2_l = bh.make_smem_layout_b(mma_dr, (_BWD_TILE_M, _D_REL, _BWD_TILE_N), BFloat16, 1)
            sDR_a1_l = bh.make_smem_layout_a(mma_dr, (_BWD_TILE_M, _D_REL, _BWD_TILE_N), BFloat16, 1)
            sDR_a2_l = bh.make_smem_layout_a(mma_dp, (_BWD_TILE_M, _D_REL, _BWD_TILE_N), BFloat16, 1)

            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            mQ = cute.make_tensor(
                mQ_raw.iterator,
                cute.make_layout(
                    (mQ_raw.shape[0], _HEAD_DIM, HQ),
                    stride=(mQ_raw.stride[0], 1, mQ_raw.stride[1]),
                ),
            )
            mDO = cute.make_tensor(
                mDO_raw.iterator,
                cute.make_layout(
                    (mDO_raw.shape[0], _HEAD_DIM, HQ),
                    stride=(mDO_raw.stride[0], 1, mDO_raw.stride[1]),
                ),
            )
            mK = cute.make_tensor(
                mK_raw.iterator,
                cute.make_layout(
                    (mK_raw.shape[0], _HEAD_DIM, mK_raw.shape[1]),
                    stride=(mK_raw.stride[0], 1, mK_raw.stride[1]),
                ),
            )
            mV = cute.make_tensor(
                mV_raw.iterator,
                cute.make_layout(
                    (mV_raw.shape[0], _HEAD_DIM, mV_raw.shape[1]),
                    stride=(mV_raw.stride[0], 1, mV_raw.stride[1]),
                ),
            )
            tma_Q, mQ_tma = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mQ, cute.select(sQ_layout, mode=[0, 1, 2]), tiler_qk, mma_qk, (1, 1, 1, 1)
            )
            tma_DO, mDO_tma = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mDO, cute.select(sDO_layout, mode=[0, 1, 2]), tiler_qk, mma_qk, (1, 1, 1, 1)
            )
            tma_K, mK_tma = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mK, cute.select(sK_qk_layout, mode=[0, 1, 2]), tiler_qk, mma_qk, (1, 1, 1, 1)
            )
            tma_V, mV_tma = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mV, cute.select(sV_layout, mode=[0, 1, 2]), tiler_qk, mma_qk, (1, 1, 1, 1)
            )

            tx_q = _BWD_TILE_M * _HEAD_DIM * 2
            tx_do = _BWD_TILE_M * _HEAD_DIM * 2
            tx_k = _BWD_TILE_N * _HEAD_DIM * 2
            tx_v = _BWD_TILE_N * _HEAD_DIM * 2
            otf_extra_elems = 16384 if self.is_local else 16
            tri_diag_elems = (_BWD_TILE_M * 8) if self.self_attn else 8

            @cute.struct
            class SS:
                sQ: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sQ_layout)], 1024]
                sDO: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sDO_layout)], 1024]
                sK: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sK_qk_layout)], 1024]
                sV: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sV_layout)], 1024]
                sRelIn: cute.struct.Align[cute.struct.MemRange[BFloat16, _BWD_TILE_M * _BWD_TILE_N], 1024]
                sOtfScratch: cute.struct.Align[cute.struct.MemRange[BFloat16, otf_extra_elems], 1024]
                sTriDiag: cute.struct.Align[cute.struct.MemRange[BFloat16, tri_diag_elems], 16]
                mq: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mdo: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mk: cute.struct.Align[cute.struct.MemRange[Int64, self.k_stages_p1 * 2], 8]
                mk2: cute.struct.Align[cute.struct.MemRange[Int64, self.k_stages_p2 * 2], 8]
                mv: cute.struct.Align[cute.struct.MemRange[Int64, self.v_stages * 2], 8]
                ms: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mdp: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mda: cute.struct.Align[cute.struct.MemRange[Int64, 4], 8]
                mdq: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mr_load: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mp_load: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mdrel: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                ta: cute.struct.Align[cute.struct.MemRange[Int32, 1], 16]

            self.ss = SS
            self.kernel(
                mQ_tma,
                mDO_tma,
                mK_tma,
                mV_tma,
                mR_raw,
                mRelProj,
                mDelta,
                mLseTot,
                mDQ,
                mDR_eff,
                mDRelProjPart,
                mCuQ,
                mCuK,
                tma_Q,
                tma_DO,
                tma_K,
                tma_V,
                mma_qk,
                mma_dq,
                mma_rel,
                mma_dr,
                mma_dp,
                sQ_layout,
                sDO_layout,
                sK_qk_layout,
                sK_dq_layout,
                sK_qk_p2_layout,
                sK_dq_p2_layout,
                sV_layout,
                tDA_layout,
                sR_a_l,
                sR_b_l,
                sP_b1_l,
                sP_b2_l,
                sDR_a1_l,
                sDR_a2_l,
                tx_q,
                tx_do,
                tx_k,
                tx_v,
                softmax_scale,
                inv_scale,
                scale_log2,
                B,
                HQ,
                GQA,
                num_m_blocks,
                total_work,
                num_slots,
            ).launch(
                grid=(num_slots, 1, 1),
                block=(_BWD_THREADS, 1, 1),
                smem=SS.size_in_bytes(),
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.jit
        def _s_step(
            self,
            tile_idx: Int32,
            seqlen_k: Int32,
            lane: Int32,
            mma_qk,
            tS,
            tSrQ,
            tSrK,
            sQ,
            sK_qk,
            sK_flat,
            pk,
            skc_qk,
            ps,
            ssp,
        ):
            pk.consumer_wait(skc_qk)
            k_slot = skc_qk.index
            kv_base = tile_idx * Int32(_BWD_TILE_N)
            if kv_base + Int32(_BWD_TILE_N) > seqlen_k:
                valid_rows = seqlen_k - kv_base
                if valid_rows < Int32(0):
                    valid_rows = Int32(0)
                for k_off in cutlass.range(valid_rows, _BWD_TILE_N, unroll=1):
                    for d_i in cutlass.range_constexpr(4):
                        d = lane + d_i * Int32(32)
                        sK_flat[d & Int32(63), k_off, d >> Int32(6), k_slot] = BFloat16(0.0)
                cute.arch.sync_warp()
                cute.arch.fence_proxy("async.shared", space="cta")
            ps.producer_acquire(ssp)
            fbh.gemm_ptx_w_idx(
                mma_qk,
                tS,
                tSrQ,
                tSrK,
                sA=sQ,
                sB=sK_qk,
                A_idx=0,
                B_idx=k_slot,
                zero_init=True,
                cta_group=1,
            )
            ps.producer_commit(ssp)
            ssp.advance()
            skc_qk.advance()
            return skc_qk, ssp

        @cute.jit
        def _dp_step(
            self,
            tile_idx: Int32,
            seqlen_k: Int32,
            lane: Int32,
            mma_qk,
            tDP,
            tSrDO,
            tSrV,
            sDO,
            sV,
            sV_flat,
            pv,
            svc,
            pdp,
            sdpp,
        ):
            pv.consumer_wait(svc)
            v_slot = svc.index
            kv_base = tile_idx * Int32(_BWD_TILE_N)
            if kv_base + Int32(_BWD_TILE_N) > seqlen_k:
                valid_rows = seqlen_k - kv_base
                if valid_rows < Int32(0):
                    valid_rows = Int32(0)
                for k_off in cutlass.range(valid_rows, _BWD_TILE_N, unroll=1):
                    for d_i in cutlass.range_constexpr(4):
                        d = lane + d_i * Int32(32)
                        sV_flat[d & Int32(63), k_off, d >> Int32(6), v_slot] = BFloat16(0.0)
                cute.arch.sync_warp()
                cute.arch.fence_proxy("async.shared", space="cta")
            pdp.producer_acquire(sdpp)
            fbh.gemm_ptx_w_idx(
                mma_qk,
                tDP,
                tSrDO,
                tSrV,
                sA=sDO,
                sB=sV,
                A_idx=0,
                B_idx=v_slot,
                zero_init=True,
                cta_group=1,
            )
            pv.consumer_release(svc)
            svc.advance()
            pdp.producer_commit(sdpp)
            sdpp.advance()
            return svc, sdpp

        @cute.jit
        def _dq_step(
            self,
            is_first: cutlass.Constexpr[bool],
            mma_dq,
            tDQ,
            tDrDA_0,
            tDrK,
            sK_dq,
            tmem_base_i32: Int32,
            pda,
            sdac,
            pk,
            skc_dq,
        ):
            pda.consumer_wait(sdac)
            k_slot = skc_dq.index
            tA_addr = tmem_base_i32 if sdac.index == 0 else (tmem_base_i32 + Int32(64))
            fbh.gemm_ptx_w_idx(
                mma_dq,
                tDQ,
                tDrDA_0,
                tDrK,
                sA=None,
                sB=sK_dq,
                A_idx=None,
                B_idx=k_slot,
                zero_init=is_first,
                tA_addr=tA_addr,
                cta_group=1,
            )
            pda.consumer_release(sdac)
            sdac.advance()
            pk.consumer_release(skc_dq)
            skc_dq.advance()
            return sdac, skc_dq

        @cute.jit
        def _dq_p1_tile_compute(
            self,
            scale_log2_2,
            neg_lse_2,
            delta_2,
            thr_ld_32,
            thr_st_16,
            tmem_wg32,
            tmem_wg16,
            t32_l,
            t16_l,
            rS0,
            rS1,
            rDP,
            rDA0_f32,
            rDA1_f32,
            rDA0_u32,
            rDA1_u32,
            ps,
            s_cons,
            pdp,
            dp_cons,
            pda,
            da_prod,
        ):
            """Phase 1 pure-interior Full compute step (100% identical to Wave-1 v9)."""
            ps.consumer_wait(s_cons)
            cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 128, t32_l)), rS0)
            cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 160, t32_l)), rS1)
            cute.arch.fence_view_async_tmem_load()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                ps.consumer_release(s_cons)
            s_cons.advance()

            for c_i in cutlass.range_constexpr(0, 32, 2):
                v0, v1 = cute.arch.fma_packed_f32x2((rS0[c_i], rS0[c_i + 1]), scale_log2_2, neg_lse_2)
                rS0[c_i] = cute.math.exp2(v0, fastmath=True)
                rS0[c_i + 1] = cute.math.exp2(v1, fastmath=True)
            for c_i in cutlass.range_constexpr(0, 32, 2):
                v0, v1 = cute.arch.fma_packed_f32x2((rS1[c_i], rS1[c_i + 1]), scale_log2_2, neg_lse_2)
                rS1[c_i] = cute.math.exp2(v0, fastmath=True)
                rS1[c_i + 1] = cute.math.exp2(v1, fastmath=True)

            pdp.consumer_wait(dp_cons)
            cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 256, t32_l)), rDP)
            cute.arch.fence_view_async_tmem_load()
            for c_i in cutlass.range_constexpr(0, 32, 2):
                sub0, sub1 = cute.arch.sub_packed_f32x2((rDP[c_i], rDP[c_i + 1]), delta_2)
                da0, da1 = cute.arch.mul_packed_f32x2((rS0[c_i], rS0[c_i + 1]), (sub0, sub1))
                rDA0_u32[c_i >> 1] = _pack_bf16x2(da0, da1)

            cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 288, t32_l)), rDP)
            cute.arch.fence_view_async_tmem_load()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                pdp.consumer_release(dp_cons)
            dp_cons.advance()
            for c_i in cutlass.range_constexpr(0, 32, 2):
                sub0, sub1 = cute.arch.sub_packed_f32x2((rDP[c_i], rDP[c_i + 1]), delta_2)
                da0, da1 = cute.arch.mul_packed_f32x2((rS1[c_i], rS1[c_i + 1]), (sub0, sub1))
                rDA1_u32[c_i >> 1] = _pack_bf16x2(da0, da1)

            pda.producer_acquire(da_prod)
            if da_prod.index == 0:
                cute.copy(thr_st_16, rDA0_f32, thr_st_16.partition_D(cute.make_tensor(tmem_wg16, t16_l)))
                cute.copy(
                    thr_st_16, rDA1_f32, thr_st_16.partition_D(cute.make_tensor(tmem_wg16 + 16, t16_l))
                )
            else:
                cute.copy(
                    thr_st_16, rDA0_f32, thr_st_16.partition_D(cute.make_tensor(tmem_wg16 + 64, t16_l))
                )
                cute.copy(
                    thr_st_16, rDA1_f32, thr_st_16.partition_D(cute.make_tensor(tmem_wg16 + 80, t16_l))
                )
            cute.arch.fence_view_async_tmem_store()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                pda.producer_commit(da_prod)
            da_prod.advance()
            return s_cons, dp_cons, da_prod

        @cute.jit
        def _drain_bwd_rel_tmem(
            self,
            chunk_idx: Int32,
            wg_id: Int32,
            local_c: Int32,
            slot_i64: Int64,
            sDR_acc_v,
            mDRelProjPart_v,
            vec_f32_atom,
            thr_ld_16,
            tmem_ptr,
            t16_l,
            rOut16_f32,
            rOut16_v4,
            rTmp4,
            pdp,
            dp_cons,
        ):
            """Vectorized 128-bit drain of ``tDP[0..15]`` (``dr_eff`` WG0) & ``tDP[16..31]`` (``drel_proj`` WG1)."""
            pdp.consumer_wait(dp_cons)
            if wg_id == Int32(0):
                cute.copy(
                    thr_ld_16,
                    thr_ld_16.partition_S(cute.make_tensor(tmem_ptr + 256, t16_l)),
                    rOut16_f32,
                )
            else:
                cute.copy(
                    thr_ld_16,
                    thr_ld_16.partition_S(cute.make_tensor(tmem_ptr + 272, t16_l)),
                    rOut16_f32,
                )
            cute.arch.fence_view_async_tmem_load()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                pdp.consumer_release(dp_cons)
            dp_cons.advance()

            if wg_id == Int32(0):
                dr_swz = (local_c >> Int32(1)) & Int32(3)
                for g in cutlass.range_constexpr(4):
                    g_swz = Int32(g) ^ dr_swz
                    cute.copy(vec_f32_atom, sDR_acc_v[local_c, g_swz, None], rTmp4)
                    rTmp4[0], rTmp4[1] = cute.arch.add_packed_f32x2(
                        (rTmp4[0], rTmp4[1]), (rOut16_v4[g, 0], rOut16_v4[g, 1])
                    )
                    rTmp4[2], rTmp4[3] = cute.arch.add_packed_f32x2(
                        (rTmp4[2], rTmp4[3]), (rOut16_v4[g, 2], rOut16_v4[g, 3])
                    )
                    cute.copy(vec_f32_atom, rTmp4, sDR_acc_v[local_c, g_swz, None])
            else:
                d_i64 = Int64((chunk_idx << Int32(7)) + local_c)
                for g in cutlass.range_constexpr(4):
                    cute.copy(vec_f32_atom, mDRelProjPart_v[slot_i64, d_i64, Int32(g), None], rTmp4)
                    rTmp4[0], rTmp4[1] = cute.arch.add_packed_f32x2(
                        (rTmp4[0], rTmp4[1]), (rOut16_v4[g, 0], rOut16_v4[g, 1])
                    )
                    rTmp4[2], rTmp4[3] = cute.arch.add_packed_f32x2(
                        (rTmp4[2], rTmp4[3]), (rOut16_v4[g, 2], rOut16_v4[g, 3])
                    )
                    cute.copy(vec_f32_atom, rTmp4, mDRelProjPart_v[slot_i64, d_i64, Int32(g), None])
            return dp_cons

        @cute.jit
        def _dq_p2_fast_step(
            self,
            tile: Int32,
            kt_i0: Int32,
            kt_i1: Int32,
            q_len: Int32,
            q_local_0: Int32,
            q_local: Int32,
            q_valid,
            wg_id: Int32,
            local_c: Int32,
            col_off: Int32,
            slot_i64: Int64,
            scale_log2_2,
            inv_scale_2,
            neg_lse_2,
            delta_2,
            sRel_v,
            sSeam_v,
            sDRel_v,
            sTri_v,
            sTriDiag_v,
            sDR_acc_v,
            mDRelProjPart_v,
            vec_atom,
            vec_f32_atom,
            compute_bar,
            thr_ld_32,
            thr_ld_16,
            thr_st_16,
            tmem_ptr,
            tmem_wg32,
            tmem_wg16,
            t32_l,
            t16_l,
            rS0,
            rS1,
            rDP,
            rDA0_f32,
            rDA1_f32,
            rDA0_u32,
            rDA1_u32,
            rDA0_i,
            rDA1_i,
            rDA0_v8,
            rDA1_v8,
            rOut16_f32,
            rOut16_v4,
            rTmp4,
            rRel8,
            rRel8_i,
            rRel8_u,
            rRel8_b,
            rRel8_bi,
            rRel8_bu,
            ps,
            s_cons,
            pdp,
            dp_cons,
            pda,
            da_prod,
            pdrel,
            dr_prod,
        ):
            """Fast self-attn (past==0) Phase 2 / SWA step: parallel Rel(tS/tDP) + 128-bit vectorized sDRel/sTri."""
            kv_base = tile * Int32(_BWD_TILE_N)
            c_mid = (q_local_0 - kv_base) >> Int32(7)
            need_c0 = (c_mid >= Int32(0)) and (c_mid < Int32(8))
            need_cm1 = (c_mid >= Int32(1)) and (c_mid <= Int32(8))
            has_any_rel = need_c0 or need_cm1
            swz = local_c & Int32(7)

            # 1. Drain parallel Rel_cm1 (tS) and Rel_c0 (tDP) directly into rS0/rS1 (zero redundant clear/sel!)
            if has_any_rel:
                if need_cm1:
                    ps.consumer_wait(s_cons)
                    cute.copy(
                        thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 128, t32_l)), rS0
                    )
                    cute.copy(
                        thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 160, t32_l)), rS1
                    )
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        ps.consumer_release(s_cons)
                    s_cons.advance()
                    if need_c0:
                        pdp.consumer_wait(dp_cons)
                        cute.copy(
                            thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 256, t32_l)), rDP
                        )
                        cute.arch.fence_view_async_tmem_load()
                        for i in cutlass.range_constexpr(32):
                            if (col_off + Int32(i)) <= local_c:
                                rS0[i] = rDP[i]
                        cute.copy(
                            thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 288, t32_l)), rDP
                        )
                        cute.arch.fence_view_async_tmem_load()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            pdp.consumer_release(dp_cons)
                        dp_cons.advance()
                        for i in cutlass.range_constexpr(32):
                            if (col_off + Int32(32 + i)) <= local_c:
                                rS1[i] = rDP[i]
                    else:
                        for i in cutlass.range_constexpr(32):
                            if (col_off + Int32(i)) <= local_c:
                                rS0[i] = Float32(0.0)
                        for i in cutlass.range_constexpr(32):
                            if (col_off + Int32(32 + i)) <= local_c:
                                rS1[i] = Float32(0.0)
                else:
                    pdp.consumer_wait(dp_cons)
                    cute.copy(
                        thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 256, t32_l)), rS0
                    )
                    cute.copy(
                        thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 288, t32_l)), rS1
                    )
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        pdp.consumer_release(dp_cons)
                    dp_cons.advance()
                    for i in cutlass.range_constexpr(32):
                        if (col_off + Int32(i)) > local_c:
                            rS0[i] = Float32(0.0)
                    for i in cutlass.range_constexpr(32):
                        if (col_off + Int32(32 + i)) > local_c:
                            rS1[i] = Float32(0.0)

                for c_i in cutlass.range_constexpr(0, 32, 2):
                    rDA0_u32[c_i >> 1] = _pack_bf16x2(rS0[c_i], rS0[c_i + 1])
                for c_i in cutlass.range_constexpr(0, 32, 2):
                    rDA1_u32[c_i >> 1] = _pack_bf16x2(rS1[c_i], rS1[c_i + 1])
                c_base_w = wg_id * Int32(8)
                for g in cutlass.range_constexpr(4):
                    cute.copy(
                        vec_atom,
                        rDA0_v8[g, None],
                        sRel_v[local_c, (c_base_w + Int32(g)) ^ swz, None],
                    )
                    cute.copy(
                        vec_atom,
                        rDA1_v8[g, None],
                        sRel_v[local_c, (c_base_w + Int32(4 + g)) ^ swz, None],
                    )
                compute_bar.arrive_and_wait()

            # 2. Load S = Q @ K^T from TMEM and immediately release ps
            ps.consumer_wait(s_cons)
            cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 128, t32_l)), rS0)
            cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 160, t32_l)), rS1)
            cute.arch.fence_view_async_tmem_load()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                ps.consumer_release(s_cons)
            s_cons.advance()

            # 3. Read XOR-swizzled sRel_v via 9x LDS.128 + barrel shift and FMA into rS0/rS1
            if has_any_rel:
                rem_q = (local_c + Int32(1)) & Int32(7)
                u_min = (local_c - (col_off + Int32(63))) & Int32(127)
                c0_r = u_min >> Int32(3)
                cute.copy(
                    vec_atom,
                    sRel_v[local_c, ((c0_r + Int32(8)) & Int32(15)) ^ swz, None],
                    rRel8_b,
                )
                b0, b1, b2, b3 = rRel8_bi[0], rRel8_bi[1], rRel8_bi[2], rRel8_bi[3]
                for g in cutlass.range_constexpr(4):
                    cute.copy(
                        vec_atom,
                        sRel_v[local_c, ((c0_r + Int32(7 - g)) & Int32(15)) ^ swz, None],
                        rRel8,
                    )
                    a0, a1, a2, a3 = rRel8_i[0], rRel8_i[1], rRel8_i[2], rRel8_i[3]
                    s0, s1, s2, s3 = _barrel_shift_bf16x8(a0, a1, a2, a3, b0, b1, b2, b3, rem_q)
                    rRel8_bi[0], rRel8_bi[1], rRel8_bi[2], rRel8_bi[3] = s0, s1, s2, s3
                    for p in cutlass.range_constexpr(4):
                        v_lo, v_hi = _unpack_bf16x2(rRel8_bu[3 - p])
                        idx = g * 8 + p * 2
                        rS0[idx], rS0[idx + 1] = cute.arch.fma_packed_f32x2(
                            (v_hi, v_lo), inv_scale_2, (rS0[idx], rS0[idx + 1])
                        )
                    b0, b1, b2, b3 = a0, a1, a2, a3
                for g in cutlass.range_constexpr(4):
                    cute.copy(
                        vec_atom,
                        sRel_v[local_c, ((c0_r + Int32(3 - g)) & Int32(15)) ^ swz, None],
                        rRel8,
                    )
                    a0, a1, a2, a3 = rRel8_i[0], rRel8_i[1], rRel8_i[2], rRel8_i[3]
                    s0, s1, s2, s3 = _barrel_shift_bf16x8(a0, a1, a2, a3, b0, b1, b2, b3, rem_q)
                    rRel8_bi[0], rRel8_bi[1], rRel8_bi[2], rRel8_bi[3] = s0, s1, s2, s3
                    for p in cutlass.range_constexpr(4):
                        v_lo, v_hi = _unpack_bf16x2(rRel8_bu[3 - p])
                        idx = g * 8 + p * 2
                        rS1[idx], rS1[idx + 1] = cute.arch.fma_packed_f32x2(
                            (v_hi, v_lo), inv_scale_2, (rS1[idx], rS1[idx + 1])
                        )
                    b0, b1, b2, b3 = a0, a1, a2, a3

            # 4. Softmax P_sink = exp2(S * scale_log2 - lse_tot_log2) with CTA-uniform interior fast path (PRED_EX2: 0)
            if const_expr(self.is_local):
                is_int = (tile >= kt_i0) and (tile < kt_i1)
                if is_int:
                    for c_i in cutlass.range_constexpr(0, 32, 2):
                        v0, v1 = cute.arch.fma_packed_f32x2(
                            (rS0[c_i], rS0[c_i + 1]), scale_log2_2, neg_lse_2
                        )
                        rS0[c_i] = cute.math.exp2(v0, fastmath=True)
                        rS0[c_i + 1] = cute.math.exp2(v1, fastmath=True)
                    for c_i in cutlass.range_constexpr(0, 32, 2):
                        v0, v1 = cute.arch.fma_packed_f32x2(
                            (rS1[c_i], rS1[c_i + 1]), scale_log2_2, neg_lse_2
                        )
                        rS1[c_i] = cute.math.exp2(v0, fastmath=True)
                        rS1[c_i + 1] = cute.math.exp2(v1, fastmath=True)
                else:
                    k_base_wg = kv_base + col_off
                    for c_i in cutlass.range_constexpr(0, 32, 2):
                        v0, v1 = cute.arch.fma_packed_f32x2(
                            (rS0[c_i], rS0[c_i + 1]), scale_log2_2, neg_lse_2
                        )
                        p0 = cute.math.exp2(v0, fastmath=True)
                        p1 = cute.math.exp2(v1, fastmath=True)
                        kp0 = k_base_wg + Int32(c_i)
                        kp1 = k_base_wg + Int32(c_i + 1)
                        d0 = q_local - kp0
                        d1 = q_local - kp1
                        vis0 = q_valid and (kp0 < q_len) and (d0 >= Int32(0)) and (d0 < Int32(self.window_size))
                        vis1 = q_valid and (kp1 < q_len) and (d1 >= Int32(0)) and (d1 < Int32(self.window_size))
                        rS0[c_i] = p0 if vis0 else Float32(0.0)
                        rS0[c_i + 1] = p1 if vis1 else Float32(0.0)
                    for c_i in cutlass.range_constexpr(0, 32, 2):
                        v0, v1 = cute.arch.fma_packed_f32x2(
                            (rS1[c_i], rS1[c_i + 1]), scale_log2_2, neg_lse_2
                        )
                        p0 = cute.math.exp2(v0, fastmath=True)
                        p1 = cute.math.exp2(v1, fastmath=True)
                        kp0 = k_base_wg + Int32(32 + c_i)
                        kp1 = k_base_wg + Int32(33 + c_i)
                        d0 = q_local - kp0
                        d1 = q_local - kp1
                        vis0 = q_valid and (kp0 < q_len) and (d0 >= Int32(0)) and (d0 < Int32(self.window_size))
                        vis1 = q_valid and (kp1 < q_len) and (d1 >= Int32(0)) and (d1 < Int32(self.window_size))
                        rS1[c_i] = p0 if vis0 else Float32(0.0)
                        rS1[c_i + 1] = p1 if vis1 else Float32(0.0)
            else:
                k_base_wg = kv_base + col_off
                for c_i in cutlass.range_constexpr(0, 32, 2):
                    v0, v1 = cute.arch.fma_packed_f32x2(
                        (rS0[c_i], rS0[c_i + 1]), scale_log2_2, neg_lse_2
                    )
                    p0 = cute.math.exp2(v0, fastmath=True)
                    p1 = cute.math.exp2(v1, fastmath=True)
                    kp0 = k_base_wg + Int32(c_i)
                    kp1 = k_base_wg + Int32(c_i + 1)
                    d0 = q_local - kp0
                    d1 = q_local - kp1
                    vis0 = q_valid and (kp0 < q_len) and (d0 >= Int32(0))
                    vis1 = q_valid and (kp1 < q_len) and (d1 >= Int32(0))
                    rS0[c_i] = p0 if vis0 else Float32(0.0)
                    rS0[c_i + 1] = p1 if vis1 else Float32(0.0)
                for c_i in cutlass.range_constexpr(0, 32, 2):
                    v0, v1 = cute.arch.fma_packed_f32x2(
                        (rS1[c_i], rS1[c_i + 1]), scale_log2_2, neg_lse_2
                    )
                    p0 = cute.math.exp2(v0, fastmath=True)
                    p1 = cute.math.exp2(v1, fastmath=True)
                    kp0 = k_base_wg + Int32(32 + c_i)
                    kp1 = k_base_wg + Int32(33 + c_i)
                    d0 = q_local - kp0
                    d1 = q_local - kp1
                    vis0 = q_valid and (kp0 < q_len) and (d0 >= Int32(0))
                    vis1 = q_valid and (kp1 < q_len) and (d1 >= Int32(0))
                    rS1[c_i] = p0 if vis0 else Float32(0.0)
                    rS1[c_i + 1] = p1 if vis1 else Float32(0.0)

            # 5. Stream dP in 32-col halves into rDP & pack dA in-place into rS0/rS1
            pdp.consumer_wait(dp_cons)
            cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 256, t32_l)), rDP)
            cute.arch.fence_view_async_tmem_load()
            for c_i in cutlass.range_constexpr(0, 32, 2):
                sub0, sub1 = cute.arch.sub_packed_f32x2((rDP[c_i], rDP[c_i + 1]), delta_2)
                da0, da1 = cute.arch.mul_packed_f32x2((rS0[c_i], rS0[c_i + 1]), (sub0, sub1))
                rDA0_u32[c_i >> 1] = _pack_bf16x2(da0, da1)

            cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 288, t32_l)), rDP)
            cute.arch.fence_view_async_tmem_load()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                pdp.consumer_release(dp_cons)
            dp_cons.advance()
            for c_i in cutlass.range_constexpr(0, 32, 2):
                sub0, sub1 = cute.arch.sub_packed_f32x2((rDP[c_i], rDP[c_i + 1]), delta_2)
                da0, da1 = cute.arch.mul_packed_f32x2((rS1[c_i], rS1[c_i + 1]), (sub0, sub1))
                rDA1_u32[c_i >> 1] = _pack_bf16x2(da0, da1)

            # 6. Store dA_bf16 to TMEM tDA[0/1] & commit pda -> W8 runs dQ(t) overlapped with sDRel!
            pda.producer_acquire(da_prod)
            if da_prod.index == 0:
                cute.copy(thr_st_16, rDA0_f32, thr_st_16.partition_D(cute.make_tensor(tmem_wg16, t16_l)))
                cute.copy(
                    thr_st_16, rDA1_f32, thr_st_16.partition_D(cute.make_tensor(tmem_wg16 + 16, t16_l))
                )
            else:
                cute.copy(
                    thr_st_16, rDA0_f32, thr_st_16.partition_D(cute.make_tensor(tmem_wg16 + 64, t16_l))
                )
                cute.copy(
                    thr_st_16, rDA1_f32, thr_st_16.partition_D(cute.make_tensor(tmem_wg16 + 80, t16_l))
                )
            cute.arch.fence_view_async_tmem_store()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                pda.producer_commit(da_prod)
            da_prod.advance()

            # 7. 100% 128-bit vectorized unsheared sDRel (S<3,4,3>) + folded sTri/sTriDiag (ZERO STS.U16!)
            # Recompute cheap Step-7 scalars HERE (rDP is dead -> 64 free regs, zero live across exp2/dA!)
            if has_any_rel:
                tri_r = local_c if (local_c < Int32(64)) else (Int32(127) - local_c)
                tri_swz = tri_r & Int32(7)
                r_rem = local_c & Int32(7)
                shift_d = (Int32(7) - r_rem) & Int32(7)
                c_diag = local_c >> Int32(3)
                c_base_d = ((local_c + Int32(64) - col_off) & Int32(127)) >> Int32(3)
                if need_c0:
                    pdrel.producer_acquire(dr_prod)
                compute_bar.arrive_and_wait()
                # Exchange V[7] (rDA0_i[0..3] reversed) across WG0 <-> WG1 via 4 KiB sSeam_v (aliasing sRelIn)
                rRel8_i[0] = _swap16_i32(rDA0_i[3])
                rRel8_i[1] = _swap16_i32(rDA0_i[2])
                rRel8_i[2] = _swap16_i32(rDA0_i[1])
                rRel8_i[3] = _swap16_i32(rDA0_i[0])
                cute.copy(vec_atom, rRel8, sSeam_v[wg_id, local_c, None])
                compute_bar.arrive_and_wait()
                cute.copy(vec_atom, sSeam_v[Int32(1) - wg_id, local_c, None], rRel8)
                a0, a1, a2, a3 = rRel8_i[0], rRel8_i[1], rRel8_i[2], rRel8_i[3]
                compute_bar.arrive_and_wait()

                if need_c0:
                    m0 = (Int32(0xFFFF) if (Int32(0) <= r_rem) else Int32(0)) | (
                        Int32(-65536) if (Int32(1) <= r_rem) else Int32(0)
                    )
                    m1 = (Int32(0xFFFF) if (Int32(2) <= r_rem) else Int32(0)) | (
                        Int32(-65536) if (Int32(3) <= r_rem) else Int32(0)
                    )
                    m2 = (Int32(0xFFFF) if (Int32(4) <= r_rem) else Int32(0)) | (
                        Int32(-65536) if (Int32(5) <= r_rem) else Int32(0)
                    )
                    m3 = (Int32(0xFFFF) if (Int32(6) <= r_rem) else Int32(0)) | (
                        Int32(-65536) if (Int32(7) <= r_rem) else Int32(0)
                    )
                    for g in cutlass.range_constexpr(8):
                        if const_expr(g < 4):
                            base_w = (3 - g) * 4
                            b0 = _swap16_i32(rDA1_i[base_w + 3])
                            b1 = _swap16_i32(rDA1_i[base_w + 2])
                            b2 = _swap16_i32(rDA1_i[base_w + 1])
                            b3 = _swap16_i32(rDA1_i[base_w + 0])
                        else:
                            base_w = (7 - g) * 4
                            b0 = _swap16_i32(rDA0_i[base_w + 3])
                            b1 = _swap16_i32(rDA0_i[base_w + 2])
                            b2 = _swap16_i32(rDA0_i[base_w + 1])
                            b3 = _swap16_i32(rDA0_i[base_w + 0])
                        w0, w1, w2, w3 = _barrel_shift_bf16x8(a0, a1, a2, a3, b0, b1, b2, b3, shift_d)
                        a0, a1, a2, a3 = b0, b1, b2, b3
                        rRel8_i[0], rRel8_i[1], rRel8_i[2], rRel8_i[3] = w0, w1, w2, w3
                        c = (c_base_d + Int32(g)) & Int32(15)
                        c_hi = c >> Int32(3)
                        c_swz = (c & Int32(7)) ^ swz
                        if const_expr(g == 0):
                            if wg_id == Int32(1):
                                # Diagonal chunk c == c_diag (always g==0 in WG1!)
                                cute.copy(vec_atom, sTriDiag_v[local_c, None], rRel8_b)
                                rRel8_bi[0] = (w0 & m0) | (rRel8_bi[0] & (m0 ^ Int32(-1)))
                                rRel8_bi[1] = (w1 & m1) | (rRel8_bi[1] & (m1 ^ Int32(-1)))
                                rRel8_bi[2] = (w2 & m2) | (rRel8_bi[2] & (m2 ^ Int32(-1)))
                                rRel8_bi[3] = (w3 & m3) | (rRel8_bi[3] & (m3 ^ Int32(-1)))
                                cute.copy(vec_atom, rRel8_b, sDRel_v[local_c, c_hi, c_swz, None])
                                if not need_cm1:
                                    rRel8_u[0] = Uint32(0)
                                    rRel8_u[1] = Uint32(0)
                                    rRel8_u[2] = Uint32(0)
                                    rRel8_u[3] = Uint32(0)
                                cute.copy(vec_atom, rRel8, sTriDiag_v[local_c, None])
                            else:
                                if c < c_diag:
                                    cute.copy(vec_atom, rRel8, sDRel_v[local_c, c_hi, c_swz, None])
                                else:
                                    tri_c = (c if (local_c < Int32(64)) else (Int32(15) - c)) ^ tri_swz
                                    cute.copy(vec_atom, sTri_v[tri_r, tri_c, None], rRel8_b)
                                    cute.copy(vec_atom, rRel8_b, sDRel_v[local_c, c_hi, c_swz, None])
                                    if not need_cm1:
                                        rRel8_u[0] = Uint32(0)
                                        rRel8_u[1] = Uint32(0)
                                        rRel8_u[2] = Uint32(0)
                                        rRel8_u[3] = Uint32(0)
                                    cute.copy(vec_atom, rRel8, sTri_v[tri_r, tri_c, None])
                        else:
                            if c < c_diag:
                                cute.copy(vec_atom, rRel8, sDRel_v[local_c, c_hi, c_swz, None])
                            else:
                                tri_c = (c if (local_c < Int32(64)) else (Int32(15) - c)) ^ tri_swz
                                cute.copy(vec_atom, sTri_v[tri_r, tri_c, None], rRel8_b)
                                cute.copy(vec_atom, rRel8_b, sDRel_v[local_c, c_hi, c_swz, None])
                                if not need_cm1:
                                    rRel8_u[0] = Uint32(0)
                                    rRel8_u[1] = Uint32(0)
                                    rRel8_u[2] = Uint32(0)
                                    rRel8_u[3] = Uint32(0)
                                cute.copy(vec_atom, rRel8, sTri_v[tri_r, tri_c, None])

                    cute.arch.fence_proxy("async.shared", space="cta")
                    compute_bar.arrive_and_wait()
                    with cute.arch.elect_one():
                        pdrel.producer_commit(dr_prod)
                    dr_prod.advance()

                    dp_cons = self._drain_bwd_rel_tmem(
                        c_mid,
                        wg_id,
                        local_c,
                        slot_i64,
                        sDR_acc_v,
                        mDRelProjPart_v,
                        vec_f32_atom,
                        thr_ld_16,
                        tmem_ptr,
                        t16_l,
                        rOut16_f32,
                        rOut16_v4,
                        rTmp4,
                        pdp,
                        dp_cons,
                    )
                else:
                    # need_cm1 only (c_mid == 8): store upper-triangle carry into sTri/sTriDiag
                    for g in cutlass.range_constexpr(8):
                        if const_expr(g < 4):
                            base_w = (3 - g) * 4
                            b0 = _swap16_i32(rDA1_i[base_w + 3])
                            b1 = _swap16_i32(rDA1_i[base_w + 2])
                            b2 = _swap16_i32(rDA1_i[base_w + 1])
                            b3 = _swap16_i32(rDA1_i[base_w + 0])
                        else:
                            base_w = (7 - g) * 4
                            b0 = _swap16_i32(rDA0_i[base_w + 3])
                            b1 = _swap16_i32(rDA0_i[base_w + 2])
                            b2 = _swap16_i32(rDA0_i[base_w + 1])
                            b3 = _swap16_i32(rDA0_i[base_w + 0])
                        w0, w1, w2, w3 = _barrel_shift_bf16x8(a0, a1, a2, a3, b0, b1, b2, b3, shift_d)
                        a0, a1, a2, a3 = b0, b1, b2, b3
                        rRel8_i[0], rRel8_i[1], rRel8_i[2], rRel8_i[3] = w0, w1, w2, w3
                        c = (c_base_d + Int32(g)) & Int32(15)
                        if const_expr(g == 0):
                            if wg_id == Int32(1):
                                cute.copy(vec_atom, rRel8, sTriDiag_v[local_c, None])
                            elif c > c_diag:
                                tri_c = (c if (local_c < Int32(64)) else (Int32(15) - c)) ^ tri_swz
                                cute.copy(vec_atom, rRel8, sTri_v[tri_r, tri_c, None])
                        elif c > c_diag:
                            tri_c = (c if (local_c < Int32(64)) else (Int32(15) - c)) ^ tri_swz
                            cute.copy(vec_atom, rRel8, sTri_v[tri_r, tri_c, None])

            return s_cons, dp_cons, da_prod, dr_prod

        @cute.jit
        def _dq_p2_tile_compute(
            self,
            do_mask: cutlass.Constexpr[bool],
            tile: Int32,
            seqlen_k: Int32,
            q_local_0: Int32,
            past: Int32,
            q_off: Int32,
            pos_q: Int32,
            q_valid,
            r_hi: Int32,
            r_lo: Int32,
            tri_r: Int32,
            rem_q: Int32,
            wg_id: Int32,
            local_c: Int32,
            col_off: Int32,
            slot_i64: Int64,
            scale_log2_2,
            inv_scale_2,
            neg_lse_2,
            delta_2,
            sRel_v,
            sDRel_elem,
            sTri,
            sDR_acc_v,
            mDRelProjPart_v,
            vec_atom,
            vec_f32_atom,
            compute_bar,
            thr_ld_32,
            thr_ld_16,
            thr_st_16,
            tmem_ptr,
            tmem_wg32,
            tmem_wg16,
            t32_l,
            t16_l,
            rS0,
            rS1,
            rDP,
            rDA0_f32,
            rDA1_f32,
            rDA0_u32,
            rDA1_u32,
            rDA0_v8,
            rDA1_v8,
            rDA0_bf16,
            rDA1_bf16,
            rOut16_f32,
            rOut16_v4,
            rTmp4,
            rRel8,
            rRel8_i,
            rRel8_b,
            rRel8_bi,
            rRel8_bu,
            ps,
            s_cons,
            pdp,
            dp_cons,
            pda,
            da_prod,
            pdrel,
            dr_prod,
        ):
            """Phase 2 / SWA OTF tile step: tcgen05 Rel -> Softmax/dA -> unsheared sDRel -> dr_eff/drel_proj."""
            kv_base = tile * Int32(_BWD_TILE_N)
            c_mid = (past + q_local_0 - kv_base) >> Int32(7)
            need_c0, need_cm1, need_cp1, has_any_rel = _otf_rel_chunk_flags(c_mid, q_off)

            # 1. Consume tcgen05 Rel chunks from tS (order: cm1 -> cp1 -> c0), pack BF16 -> sRel_v
            if has_any_rel:
                for i in cutlass.range_constexpr(32):
                    rS0[i] = Float32(0.0)
                    rS1[i] = Float32(0.0)
                if need_cm1:
                    ps.consumer_wait(s_cons)
                    cute.copy(
                        thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 128, t32_l)), rDP
                    )
                    cute.arch.fence_view_async_tmem_load()
                    for i in cutlass.range_constexpr(32):
                        u = col_off + Int32(i)
                        if (r_hi == Int32(0)) and (u > r_lo):
                            rS0[i] = rDP[i]
                    cute.copy(
                        thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 160, t32_l)), rDP
                    )
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        ps.consumer_release(s_cons)
                    s_cons.advance()
                    for i in cutlass.range_constexpr(32):
                        u = col_off + Int32(32 + i)
                        if (r_hi == Int32(0)) and (u > r_lo):
                            rS1[i] = rDP[i]
                if need_cp1:
                    ps.consumer_wait(s_cons)
                    cute.copy(
                        thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 128, t32_l)), rDP
                    )
                    cute.arch.fence_view_async_tmem_load()
                    for i in cutlass.range_constexpr(32):
                        u = col_off + Int32(i)
                        if (r_hi != Int32(0)) and (u <= r_lo):
                            rS0[i] = rDP[i]
                    cute.copy(
                        thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 160, t32_l)), rDP
                    )
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        ps.consumer_release(s_cons)
                    s_cons.advance()
                    for i in cutlass.range_constexpr(32):
                        u = col_off + Int32(32 + i)
                        if (r_hi != Int32(0)) and (u <= r_lo):
                            rS1[i] = rDP[i]
                if need_c0:
                    ps.consumer_wait(s_cons)
                    cute.copy(
                        thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 128, t32_l)), rDP
                    )
                    cute.arch.fence_view_async_tmem_load()
                    for i in cutlass.range_constexpr(32):
                        u = col_off + Int32(i)
                        take = (u <= r_lo) if (r_hi == Int32(0)) else (u > r_lo)
                        if take:
                            rS0[i] = rDP[i]
                    cute.copy(
                        thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 160, t32_l)), rDP
                    )
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        ps.consumer_release(s_cons)
                    s_cons.advance()
                    for i in cutlass.range_constexpr(32):
                        u = col_off + Int32(32 + i)
                        take = (u <= r_lo) if (r_hi == Int32(0)) else (u > r_lo)
                        if take:
                            rS1[i] = rDP[i]

                for c_i in cutlass.range_constexpr(0, 32, 2):
                    rDA0_u32[c_i >> 1] = _pack_bf16x2(rS0[c_i], rS0[c_i + 1])
                for c_i in cutlass.range_constexpr(0, 32, 2):
                    rDA1_u32[c_i >> 1] = _pack_bf16x2(rS1[c_i], rS1[c_i + 1])
                swz = local_c & Int32(7)
                c_base_w = wg_id * Int32(8)
                for g in cutlass.range_constexpr(4):
                    cute.copy(
                        vec_atom,
                        rDA0_v8[g, None],
                        sRel_v[local_c, (c_base_w + Int32(g)) ^ swz, None],
                    )
                    cute.copy(
                        vec_atom,
                        rDA1_v8[g, None],
                        sRel_v[local_c, (c_base_w + Int32(4 + g)) ^ swz, None],
                    )
                compute_bar.arrive_and_wait()

            # 2. Load S = Q @ K^T from TMEM and immediately release ps
            ps.consumer_wait(s_cons)
            cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 128, t32_l)), rS0)
            cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 160, t32_l)), rS1)
            cute.arch.fence_view_async_tmem_load()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                ps.consumer_release(s_cons)
            s_cons.advance()

            # 3. Read XOR-swizzled sRel_v via 9x LDS.128 + barrel shift and FMA into rS0/rS1
            if has_any_rel:
                swz = local_c & Int32(7)
                u_min = (r_lo - (col_off + Int32(63))) & Int32(127)
                c0_r = u_min >> Int32(3)
                cute.copy(
                    vec_atom,
                    sRel_v[local_c, ((c0_r + Int32(8)) & Int32(15)) ^ swz, None],
                    rRel8_b,
                )
                b0 = rRel8_bi[0]
                b1 = rRel8_bi[1]
                b2 = rRel8_bi[2]
                b3 = rRel8_bi[3]
                for g in cutlass.range_constexpr(4):
                    cute.copy(
                        vec_atom,
                        sRel_v[local_c, ((c0_r + Int32(7 - g)) & Int32(15)) ^ swz, None],
                        rRel8,
                    )
                    a0, a1, a2, a3 = rRel8_i[0], rRel8_i[1], rRel8_i[2], rRel8_i[3]
                    s0, s1, s2, s3 = _barrel_shift_bf16x8(a0, a1, a2, a3, b0, b1, b2, b3, rem_q)
                    rRel8_bi[0], rRel8_bi[1], rRel8_bi[2], rRel8_bi[3] = s0, s1, s2, s3
                    for p in cutlass.range_constexpr(4):
                        v_lo, v_hi = _unpack_bf16x2(rRel8_bu[3 - p])
                        idx = g * 8 + p * 2
                        rS0[idx], rS0[idx + 1] = cute.arch.fma_packed_f32x2(
                            (v_hi, v_lo), inv_scale_2, (rS0[idx], rS0[idx + 1])
                        )
                    b0, b1, b2, b3 = a0, a1, a2, a3
                for g in cutlass.range_constexpr(4):
                    cute.copy(
                        vec_atom,
                        sRel_v[local_c, ((c0_r + Int32(3 - g)) & Int32(15)) ^ swz, None],
                        rRel8,
                    )
                    a0, a1, a2, a3 = rRel8_i[0], rRel8_i[1], rRel8_i[2], rRel8_i[3]
                    s0, s1, s2, s3 = _barrel_shift_bf16x8(a0, a1, a2, a3, b0, b1, b2, b3, rem_q)
                    rRel8_bi[0], rRel8_bi[1], rRel8_bi[2], rRel8_bi[3] = s0, s1, s2, s3
                    for p in cutlass.range_constexpr(4):
                        v_lo, v_hi = _unpack_bf16x2(rRel8_bu[3 - p])
                        idx = g * 8 + p * 2
                        rS1[idx], rS1[idx + 1] = cute.arch.fma_packed_f32x2(
                            (v_hi, v_lo), inv_scale_2, (rS1[idx], rS1[idx + 1])
                        )
                    b0, b1, b2, b3 = a0, a1, a2, a3

            # 4. Compute P_sink = exp2(S * scale_log2 - lse_tot_log2)
            if const_expr(not do_mask):
                for c_i in cutlass.range_constexpr(0, 32, 2):
                    v0, v1 = cute.arch.fma_packed_f32x2(
                        (rS0[c_i], rS0[c_i + 1]), scale_log2_2, neg_lse_2
                    )
                    rS0[c_i] = cute.math.exp2(v0, fastmath=True)
                    rS0[c_i + 1] = cute.math.exp2(v1, fastmath=True)
                for c_i in cutlass.range_constexpr(0, 32, 2):
                    v0, v1 = cute.arch.fma_packed_f32x2(
                        (rS1[c_i], rS1[c_i + 1]), scale_log2_2, neg_lse_2
                    )
                    rS1[c_i] = cute.math.exp2(v0, fastmath=True)
                    rS1[c_i + 1] = cute.math.exp2(v1, fastmath=True)
            else:
                k_base_wg = kv_base + col_off
                for c_i in cutlass.range_constexpr(0, 32, 2):
                    v0, v1 = cute.arch.fma_packed_f32x2(
                        (rS0[c_i], rS0[c_i + 1]), scale_log2_2, neg_lse_2
                    )
                    p0 = cute.math.exp2(v0, fastmath=True)
                    p1 = cute.math.exp2(v1, fastmath=True)
                    kp0 = k_base_wg + Int32(c_i)
                    kp1 = k_base_wg + Int32(c_i + 1)
                    d0 = pos_q - kp0
                    d1 = pos_q - kp1
                    vis0 = q_valid and (kp0 < seqlen_k) and (d0 >= Int32(0))
                    vis1 = q_valid and (kp1 < seqlen_k) and (d1 >= Int32(0))
                    if const_expr(self.is_local):
                        vis0 = vis0 and (d0 < Int32(self.window_size))
                        vis1 = vis1 and (d1 < Int32(self.window_size))
                    rS0[c_i] = p0 if vis0 else Float32(0.0)
                    rS0[c_i + 1] = p1 if vis1 else Float32(0.0)
                for c_i in cutlass.range_constexpr(0, 32, 2):
                    v0, v1 = cute.arch.fma_packed_f32x2(
                        (rS1[c_i], rS1[c_i + 1]), scale_log2_2, neg_lse_2
                    )
                    p0 = cute.math.exp2(v0, fastmath=True)
                    p1 = cute.math.exp2(v1, fastmath=True)
                    kp0 = k_base_wg + Int32(32 + c_i)
                    kp1 = k_base_wg + Int32(33 + c_i)
                    d0 = pos_q - kp0
                    d1 = pos_q - kp1
                    vis0 = q_valid and (kp0 < seqlen_k) and (d0 >= Int32(0))
                    vis1 = q_valid and (kp1 < seqlen_k) and (d1 >= Int32(0))
                    if const_expr(self.is_local):
                        vis0 = vis0 and (d0 < Int32(self.window_size))
                        vis1 = vis1 and (d1 < Int32(self.window_size))
                    rS1[c_i] = p0 if vis0 else Float32(0.0)
                    rS1[c_i + 1] = p1 if vis1 else Float32(0.0)

            # 5. Stream dP in 32-col halves into rDP & pack dA in-place into rS0/rS1
            pdp.consumer_wait(dp_cons)
            cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 256, t32_l)), rDP)
            cute.arch.fence_view_async_tmem_load()
            for c_i in cutlass.range_constexpr(0, 32, 2):
                sub0, sub1 = cute.arch.sub_packed_f32x2((rDP[c_i], rDP[c_i + 1]), delta_2)
                da0, da1 = cute.arch.mul_packed_f32x2((rS0[c_i], rS0[c_i + 1]), (sub0, sub1))
                rDA0_u32[c_i >> 1] = _pack_bf16x2(da0, da1)

            cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 288, t32_l)), rDP)
            cute.arch.fence_view_async_tmem_load()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                pdp.consumer_release(dp_cons)
            dp_cons.advance()
            for c_i in cutlass.range_constexpr(0, 32, 2):
                sub0, sub1 = cute.arch.sub_packed_f32x2((rDP[c_i], rDP[c_i + 1]), delta_2)
                da0, da1 = cute.arch.mul_packed_f32x2((rS1[c_i], rS1[c_i + 1]), (sub0, sub1))
                rDA1_u32[c_i >> 1] = _pack_bf16x2(da0, da1)

            # 6. Store dA_bf16 to TMEM tDA[0/1] & commit pda -> W8 runs dQ(t) overlapped with sDRel!
            pda.producer_acquire(da_prod)
            if da_prod.index == 0:
                cute.copy(thr_st_16, rDA0_f32, thr_st_16.partition_D(cute.make_tensor(tmem_wg16, t16_l)))
                cute.copy(
                    thr_st_16, rDA1_f32, thr_st_16.partition_D(cute.make_tensor(tmem_wg16 + 16, t16_l))
                )
            else:
                cute.copy(
                    thr_st_16, rDA0_f32, thr_st_16.partition_D(cute.make_tensor(tmem_wg16 + 64, t16_l))
                )
                cute.copy(
                    thr_st_16, rDA1_f32, thr_st_16.partition_D(cute.make_tensor(tmem_wg16 + 80, t16_l))
                )
            cute.arch.fence_view_async_tmem_store()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                pda.producer_commit(da_prod)
            da_prod.advance()

            # 7. Assemble unsheared sDRel (aliasing dead sRelIn!) + update sTri carry + drain dr_eff/drel_proj
            emit_bwd0 = need_c0
            emit_bwd1 = (q_off != Int32(0)) and (c_mid >= Int32(-1)) and (c_mid <= Int32(6))
            if emit_bwd0:
                pdrel.producer_acquire(dr_prod)
                compute_bar.arrive_and_wait()
                for i in cutlass.range_constexpr(32):
                    j = col_off + Int32(i)
                    u = (r_lo - j) & Int32(127)
                    if r_hi == Int32(0):
                        da_v = rDA0_bf16[i]
                        if j <= r_lo:
                            sDRel_elem[local_c, u >> Int32(6), u & Int32(63)] = da_v
                        else:
                            tri_u = u if (r_lo < Int32(64)) else (Int32(127) - u)
                            old_v = sTri[tri_r, tri_u]
                            sDRel_elem[local_c, u >> Int32(6), u & Int32(63)] = old_v
                            sTri[tri_r, tri_u] = da_v if need_cm1 else BFloat16(0.0)
                    else:
                        sDRel_elem[local_c, u >> Int32(6), u & Int32(63)] = BFloat16(0.0)
                for i in cutlass.range_constexpr(32):
                    j = col_off + Int32(32 + i)
                    u = (r_lo - j) & Int32(127)
                    if r_hi == Int32(0):
                        da_v = rDA1_bf16[i]
                        if j <= r_lo:
                            sDRel_elem[local_c, u >> Int32(6), u & Int32(63)] = da_v
                        else:
                            tri_u = u if (r_lo < Int32(64)) else (Int32(127) - u)
                            old_v = sTri[tri_r, tri_u]
                            sDRel_elem[local_c, u >> Int32(6), u & Int32(63)] = old_v
                            sTri[tri_r, tri_u] = da_v if need_cm1 else BFloat16(0.0)
                    else:
                        sDRel_elem[local_c, u >> Int32(6), u & Int32(63)] = BFloat16(0.0)
                cute.arch.fence_proxy("async.shared", space="cta")
                compute_bar.arrive_and_wait()
                with cute.arch.elect_one():
                    pdrel.producer_commit(dr_prod)
                dr_prod.advance()

                dp_cons = self._drain_bwd_rel_tmem(
                    c_mid,
                    wg_id,
                    local_c,
                    slot_i64,
                    sDR_acc_v,
                    mDRelProjPart_v,
                    vec_f32_atom,
                    thr_ld_16,
                    tmem_ptr,
                    t16_l,
                    rOut16_f32,
                    rOut16_v4,
                    rTmp4,
                    pdp,
                    dp_cons,
                )
            elif need_cm1:
                if r_hi == Int32(0):
                    for i in cutlass.range_constexpr(32):
                        j = col_off + Int32(i)
                        if j > r_lo:
                            u = (r_lo - j) & Int32(127)
                            tri_u = u if (r_lo < Int32(64)) else (Int32(127) - u)
                            sTri[tri_r, tri_u] = rDA0_bf16[i]
                    for i in cutlass.range_constexpr(32):
                        j = col_off + Int32(32 + i)
                        if j > r_lo:
                            u = (r_lo - j) & Int32(127)
                            tri_u = u if (r_lo < Int32(64)) else (Int32(127) - u)
                            sTri[tri_r, tri_u] = rDA1_bf16[i]

            if emit_bwd1:
                pdrel.producer_acquire(dr_prod)
                compute_bar.arrive_and_wait()
                for i in cutlass.range_constexpr(32):
                    j = col_off + Int32(i)
                    u = (r_lo - j) & Int32(127)
                    if r_hi != Int32(0):
                        da_v = rDA0_bf16[i]
                        if j <= r_lo:
                            sDRel_elem[local_c, u >> Int32(6), u & Int32(63)] = da_v
                        else:
                            tri_u = u if (r_lo < Int32(64)) else (Int32(127) - u)
                            old_v = sTri[tri_r, tri_u]
                            sDRel_elem[local_c, u >> Int32(6), u & Int32(63)] = old_v
                            sTri[tri_r, tri_u] = da_v if need_c0 else BFloat16(0.0)
                    else:
                        sDRel_elem[local_c, u >> Int32(6), u & Int32(63)] = BFloat16(0.0)
                for i in cutlass.range_constexpr(32):
                    j = col_off + Int32(32 + i)
                    u = (r_lo - j) & Int32(127)
                    if r_hi != Int32(0):
                        da_v = rDA1_bf16[i]
                        if j <= r_lo:
                            sDRel_elem[local_c, u >> Int32(6), u & Int32(63)] = da_v
                        else:
                            tri_u = u if (r_lo < Int32(64)) else (Int32(127) - u)
                            old_v = sTri[tri_r, tri_u]
                            sDRel_elem[local_c, u >> Int32(6), u & Int32(63)] = old_v
                            sTri[tri_r, tri_u] = da_v if need_c0 else BFloat16(0.0)
                    else:
                        sDRel_elem[local_c, u >> Int32(6), u & Int32(63)] = BFloat16(0.0)
                cute.arch.fence_proxy("async.shared", space="cta")
                compute_bar.arrive_and_wait()
                with cute.arch.elect_one():
                    pdrel.producer_commit(dr_prod)
                dr_prod.advance()

                dp_cons = self._drain_bwd_rel_tmem(
                    c_mid + Int32(1),
                    wg_id,
                    local_c,
                    slot_i64,
                    sDR_acc_v,
                    mDRelProjPart_v,
                    vec_f32_atom,
                    thr_ld_16,
                    tmem_ptr,
                    t16_l,
                    rOut16_f32,
                    rOut16_v4,
                    rTmp4,
                    pdp,
                    dp_cons,
                )
            elif (q_off != Int32(0)) and need_c0:
                if r_hi != Int32(0):
                    for i in cutlass.range_constexpr(32):
                        j = col_off + Int32(i)
                        if j > r_lo:
                            u = (r_lo - j) & Int32(127)
                            tri_u = u if (r_lo < Int32(64)) else (Int32(127) - u)
                            sTri[tri_r, tri_u] = rDA0_bf16[i]
                    for i in cutlass.range_constexpr(32):
                        j = col_off + Int32(32 + i)
                        if j > r_lo:
                            u = (r_lo - j) & Int32(127)
                            tri_u = u if (r_lo < Int32(64)) else (Int32(127) - u)
                            sTri[tri_r, tri_u] = rDA1_bf16[i]

            return s_cons, dp_cons, da_prod, dr_prod

        @cute.jit
        def _decode_work_tile(
            self,
            work_idx: Int32,
            mCuQ,
            mCuK,
            B: Int32,
            HQ: Int32,
            GQA: Int32,
            num_m_blocks: Int32,
        ):
            head_q = work_idx % HQ
            rem_w = work_idx // HQ
            b = rem_w % B
            bz = rem_w // B
            m_block = num_m_blocks - Int32(1) - bz
            kv_h = head_q // GQA

            q_start = mCuQ[b]
            q_end = mCuQ[b + Int32(1)]
            q_len = q_end - q_start
            if const_expr(self.self_attn):
                kv_start = q_start
                seqlen_k = q_len
                past = Int32(0)
                q_off = Int32(0)
            else:
                kv_start = mCuK[b]
                kv_end = mCuK[b + Int32(1)]
                seqlen_k = kv_end - kv_start
                past = seqlen_k - q_len
                q_off = past & Int32(127)

            q_local_0 = m_block * Int32(_BWD_TILE_M)
            has_q = q_local_0 < q_len
            min_pos_q = past + q_local_0
            q_last = q_local_0 + Int32(_BWD_TILE_M)
            q_last = q_last if q_last < q_len else q_len
            max_pos_q = past + q_last - Int32(1)

            has_keys = has_q and (seqlen_k > Int32(0)) and (max_pos_q >= Int32(0))
            k_min = Int32(0)
            if const_expr(self.is_local):
                lo_w = min_pos_q - Int32(self.window_size - 1)
                k_min = lo_w if lo_w > Int32(0) else Int32(0)
            k_max = max_pos_q + Int32(1)
            k_max = seqlen_k if seqlen_k < k_max else k_max
            kt_start = (k_min >> Int32(7)) if has_keys else Int32(0)
            kt_stop = (
                ((k_max + Int32(127)) >> Int32(7)) if (has_keys and k_max > k_min) else kt_start
            )
            n_tiles = kt_stop - kt_start

            q_full_cta = (q_local_0 + Int32(_BWD_TILE_M)) <= q_len
            k_full_tiles = seqlen_k >> Int32(7)

            if const_expr(not self.is_local):
                d_fast = min_pos_q - Int32(self.rel_extent + 127)
                kt_fast_stop = (
                    ((d_fast >> Int32(7)) + Int32(1))
                    if (q_full_cta and (d_fast >= Int32(0)))
                    else kt_start
                )
                if kt_fast_stop < kt_start:
                    kt_fast_stop = kt_start
                if kt_fast_stop > kt_stop:
                    kt_fast_stop = kt_stop
                if kt_fast_stop > k_full_tiles:
                    kt_fast_stop = k_full_tiles
                if kt_fast_stop < kt_start:
                    kt_fast_stop = kt_start
            else:
                kt_fast_stop = kt_start
            n_p1 = kt_fast_stop - kt_start
            n_p2 = kt_stop - kt_fast_stop

            c_last = (past + q_local_0 - ((kt_stop - Int32(1)) * Int32(_BWD_TILE_N))) >> Int32(7)
            c_flush = c_last - Int32(1)
            need_flush0 = (n_p2 > Int32(0)) and (c_flush >= Int32(0)) and (c_flush < Int32(8))
            need_flush1 = (
                cutlass.Boolean(False)
                if const_expr(self.self_attn)
                else (
                    (n_p2 > Int32(0))
                    and (q_off != Int32(0))
                    and (c_last >= Int32(0))
                    and (c_last < Int32(8))
                )
            )
            return (
                head_q, kv_h, m_block, q_start, q_len, kv_start, seqlen_k, past, q_off,
                q_local_0, has_q, min_pos_q, max_pos_q, kt_start, kt_stop, n_tiles,
                q_full_cta, k_full_tiles, kt_fast_stop, n_p1, n_p2,
                c_last, c_flush, need_flush0, need_flush1,
            )

        @cute.kernel
        def kernel(
            self,
            mQ,
            mDO,
            mK,
            mV,
            mR_raw,
            mRelProj,
            mDelta,
            mLseTot,
            mDQ,
            mDR_eff,
            mDRelProjPart,
            mCuQ,
            mCuK,
            tma_Q,
            tma_DO,
            tma_K,
            tma_V,
            mma_qk,
            mma_dq,
            mma_rel,
            mma_dr,
            mma_dp,
            sQ_layout,
            sDO_layout,
            sK_qk_layout,
            sK_dq_layout,
            sK_qk_p2_layout,
            sK_dq_p2_layout,
            sV_layout,
            tDA_layout,
            sR_a_l,
            sR_b_l,
            sP_b1_l,
            sP_b2_l,
            sDR_a1_l,
            sDR_a2_l,
            tx_q: cutlass.Constexpr[int],
            tx_do: cutlass.Constexpr[int],
            tx_k: cutlass.Constexpr[int],
            tx_v: cutlass.Constexpr[int],
            softmax_scale: Float32,
            inv_scale: Float32,
            scale_log2: Float32,
            B: Int32,
            HQ: Int32,
            GQA: Int32,
            num_m_blocks: Int32,
            total_work: Int32,
            num_slots: Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            slot, _, _ = cute.arch.block_idx()
            slot_i64 = Int64(slot)
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

            smem = utils.SmemAllocator()
            storage = smem.allocate(self.ss)
            sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
            sDO = storage.sDO.get_tensor(sDO_layout.outer, swizzle=sDO_layout.inner)
            sK_qk = storage.sK.get_tensor(sK_qk_layout.outer, swizzle=sK_qk_layout.inner)
            sK_dq = storage.sK.get_tensor(sK_dq_layout.outer, swizzle=sK_dq_layout.inner)
            sK_qk_p2 = storage.sK.get_tensor(sK_qk_p2_layout.outer, swizzle=sK_qk_p2_layout.inner)
            sK_dq_p2 = storage.sK.get_tensor(sK_dq_p2_layout.outer, swizzle=sK_dq_p2_layout.inner)
            sV = storage.sV.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
            sK_flat = storage.sK.get_tensor(
                cute.make_layout((64, _BWD_TILE_N, 2, self.k_stages_p1), stride=(1, 64, 8192, 16384)),
                swizzle=sK_qk_layout.inner,
            )
            sK_flat_p2 = storage.sK.get_tensor(
                cute.make_layout((64, _BWD_TILE_N, 2, self.k_stages_p2), stride=(1, 64, 8192, 16384)),
                swizzle=sK_qk_p2_layout.inner,
            )
            sV_flat = storage.sV.get_tensor(
                cute.make_layout((64, _BWD_TILE_N, 2, self.v_stages), stride=(1, 64, 8192, 16384)),
                swizzle=sV_layout.inner,
            )

            sRel_v = storage.sRelIn.get_tensor(
                cute.make_layout((_BWD_TILE_M, 16, 8), stride=(128, 8, 1))
            )
            sSeam_v = storage.sRelIn.get_tensor(
                cute.make_layout((2, _BWD_TILE_M, 8), stride=(1024, 8, 1))
            )
            sDRel_v = storage.sRelIn.get_tensor(
                cute.make_layout((_BWD_TILE_M, 2, 8, 8), stride=(64, 8192, 8, 1))
            )
            sDR_a1 = storage.sRelIn.get_tensor(sDR_a1_l.outer, swizzle=sDR_a1_l.inner)
            sDR_a2 = storage.sRelIn.get_tensor(sDR_a2_l.outer, swizzle=sDR_a2_l.inner)
            sDRel_elem = storage.sRelIn.get_tensor(
                cute.make_layout((_BWD_TILE_M, 2, 64), stride=(64, 8192, 1)),
                swizzle=sDR_a1_l.inner,
            )
            sEpiDQ_v = storage.sK.get_tensor(
                cute.make_layout((_BWD_TILE_M, 16, 8), stride=(128, 8, 1))
            )

            otf_ptr = (
                storage.sOtfScratch.data_ptr()
                if const_expr(self.is_local)
                else (storage.sK.data_ptr() + 32768)
            )
            sR_ptr_swz = cute.recast_ptr(otf_ptr, sR_a_l.inner, dtype=BFloat16)
            sR_a = cute.make_tensor(sR_ptr_swz, sR_a_l.outer)
            sR_b = cute.make_tensor(sR_ptr_swz, sR_b_l.outer)
            sR_flat = cute.make_tensor(sR_ptr_swz, cute.make_layout((128, 2, 8), stride=(16, 8, 1)))
            p_ptr_swz = cute.recast_ptr(otf_ptr + 2048, sP_b1_l.inner, dtype=BFloat16)
            sP_b1 = cute.make_tensor(p_ptr_swz, sP_b1_l.outer)
            sP_b2 = cute.make_tensor(p_ptr_swz, sP_b2_l.outer)
            sP_flat = cute.make_tensor(
                p_ptr_swz, cute.make_layout((16, 2, 8, 8), stride=(64, 1024, 8, 1))
            )
            sTri = cute.make_tensor(otf_ptr + 4096, cute.make_layout((64, 128), stride=(128, 1)))
            sTri_c = cute.make_tensor(otf_ptr + 4096, cute.make_layout((64, 16, 8), stride=(128, 8, 1)))
            sTri_v = cute.make_tensor(otf_ptr + 4096, cute.make_layout((1024, 8), stride=(8, 1)))
            sTriDiag_v = storage.sTriDiag.get_tensor(
                cute.make_layout((_BWD_TILE_M, 8), stride=(8, 1))
            )
            dr_acc_ptr = cute.recast_ptr(otf_ptr + 12288, dtype=Float32)
            sDR_acc = cute.make_tensor(dr_acc_ptr, cute.make_layout((128, 16), stride=(16, 1)))
            sDR_acc_v = cute.make_tensor(dr_acc_ptr, cute.make_layout((128, 4, 4), stride=(16, 4, 1)))

            mR_v = cute.make_tensor(
                mR_raw.iterator,
                cute.make_layout(
                    (mR_raw.shape[0], mR_raw.shape[1], 2, 8),
                    stride=(mR_raw.stride[0], mR_raw.stride[1], 8, 1),
                ),
            )
            mRelProj_v = cute.make_tensor(
                mRelProj.iterator,
                cute.make_layout((16, 128, 8), stride=(mRelProj.stride[0], 8, 1)),
            )
            mDQ_v = cute.make_tensor(
                mDQ.iterator,
                cute.make_layout(
                    (mDQ.shape[0], mDQ.shape[1], 16, 8),
                    stride=(mDQ.stride[0], mDQ.stride[1], 8, 1),
                ),
            )
            mDR_eff_v = cute.make_tensor(
                mDR_eff.iterator,
                cute.make_layout(
                    (mDR_eff.shape[0], mDR_eff.shape[1], 2, 8),
                    stride=(mDR_eff.stride[0], mDR_eff.stride[1], 8, 1),
                ),
            )
            mDRelProjPart_v = cute.make_tensor(
                mDRelProjPart.iterator,
                cute.make_layout(
                    (mDRelProjPart.shape[0], REL_EXTENT, 4, 4),
                    stride=(mDRelProjPart.stride[0], 16, 4, 1),
                ),
            )

            cv = cute.make_layout((1, 1, 1, 1))
            t1 = pipeline.CooperativeGroup(pipeline.Agent.Thread)
            tw8 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 8)
            tw32 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 32)
            pq = pipeline.PipelineTmaUmma.create(
                num_stages=1,
                producer_group=t1,
                consumer_group=t1,
                tx_count=tx_q,
                barrier_storage=storage.mq.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            pdo = pipeline.PipelineTmaUmma.create(
                num_stages=1,
                producer_group=t1,
                consumer_group=t1,
                tx_count=tx_do,
                barrier_storage=storage.mdo.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            pk = pipeline.PipelineTmaUmma.create(
                num_stages=self.k_stages_p1,
                producer_group=t1,
                consumer_group=t1,
                tx_count=tx_k,
                barrier_storage=storage.mk.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            pk2 = pipeline.PipelineTmaUmma.create(
                num_stages=self.k_stages_p2,
                producer_group=t1,
                consumer_group=t1,
                tx_count=tx_k,
                barrier_storage=storage.mk2.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            pv = pipeline.PipelineTmaUmma.create(
                num_stages=self.v_stages,
                producer_group=t1,
                consumer_group=t1,
                tx_count=tx_v,
                barrier_storage=storage.mv.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            ps = pipeline.PipelineUmmaAsync.create(
                num_stages=1,
                producer_group=t1,
                consumer_group=tw8,
                barrier_storage=storage.ms.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            pdp = pipeline.PipelineUmmaAsync.create(
                num_stages=1,
                producer_group=t1,
                consumer_group=tw8,
                barrier_storage=storage.mdp.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            pda = pipeline.PipelineAsyncUmma.create(
                num_stages=2,
                producer_group=tw8,
                consumer_group=t1,
                barrier_storage=storage.mda.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            pdq = pipeline.PipelineUmmaAsync.create(
                num_stages=1,
                producer_group=t1,
                consumer_group=tw8,
                barrier_storage=storage.mdq.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            pr_load = pipeline.PipelineAsyncUmma.create(
                num_stages=1,
                producer_group=tw32,
                consumer_group=t1,
                barrier_storage=storage.mr_load.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            pp_load = pipeline.PipelineAsyncUmma.create(
                num_stages=1,
                producer_group=tw32,
                consumer_group=t1,
                barrier_storage=storage.mp_load.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            pdrel = pipeline.PipelineAsyncUmma.create(
                num_stages=1,
                producer_group=tw8,
                consumer_group=t1,
                barrier_storage=storage.mdrel.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()

            vec_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
            vec_f32_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128)
            cp_atom = cute.make_copy_atom(
                cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.ALWAYS),
                BFloat16,
                num_bits_per_copy=128,
            )

            # Vectorized STG.128 zero of this slot's 64 KiB slice of mDRelProjPart[slot, 1024, 16]
            if tidx < Int32(256):
                rZ4 = cute.make_rmem_tensor((4,), Float32)
                rZ4[0] = Float32(0.0)
                rZ4[1] = Float32(0.0)
                rZ4[2] = Float32(0.0)
                rZ4[3] = Float32(0.0)
                for z_i in cutlass.range_constexpr(16):
                    flat_z = Int32(z_i * 256) + tidx
                    cute.copy(
                        vec_f32_atom,
                        rZ4,
                        mDRelProjPart_v[slot_i64, Int64(flat_z >> Int32(2)), flat_z & Int32(3), None],
                    )

            tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=288)
            tm = utils.TmemAllocator(
                storage.ta.data_ptr(),
                barrier_for_retrieve=tmem_bar,
                allocator_warp_id=8,
            )
            tm.allocate(512)
            if warp_idx < Int32(9):
                tm.wait_for_alloc()
            tmem_ptr = tm.retrieve_ptr(Float32)

            thr_qk = mma_qk.get_slice(0)
            thr_dq = mma_dq.get_slice(0)
            thr_rel = mma_rel.get_slice(0)
            thr_dr = mma_dr.get_slice(0)
            thr_dp = mma_dp.get_slice(0)

            tStS_l = thr_qk.make_fragment_C(thr_qk.partition_shape_C((_BWD_TILE_M, _BWD_TILE_N))).layout
            tDQtDQ_l = thr_dq.make_fragment_C(thr_dq.partition_shape_C((_BWD_TILE_M, _HEAD_DIM))).layout
            tRel_l = thr_rel.make_fragment_C(thr_rel.partition_shape_C((_BWD_TILE_M, _BWD_TILE_N))).layout
            tDR_l = thr_dr.make_fragment_C(thr_dr.partition_shape_C((_BWD_TILE_M, _D_REL))).layout
            tDP_p_l = thr_dp.make_fragment_C(thr_dp.partition_shape_C((_BWD_TILE_M, _D_REL))).layout

            tDA_all = cute.make_tensor(cute.recast_ptr(tmem_ptr, dtype=BFloat16), tDA_layout.outer)
            tDrDA_0 = thr_dq.make_fragment_A(tDA_all)[None, None, None, 0]
            tS = cute.make_tensor(tmem_ptr + 128, tStS_l)
            tRel = cute.make_tensor(tmem_ptr + 128, tRel_l)
            tDP = cute.make_tensor(tmem_ptr + 256, tStS_l)
            tRelDP = cute.make_tensor(tmem_ptr + 256, tRel_l)
            tDR_tmp = cute.make_tensor(tmem_ptr + 256, tDR_l)
            tDP_tmp = cute.make_tensor(tmem_ptr + 272, tDP_p_l)
            tDQ = cute.make_tensor(tmem_ptr + 384, tDQtDQ_l)

            tSrQ = thr_qk.make_fragment_A(sQ)
            tSrDO = thr_qk.make_fragment_A(sDO)
            tSrK = thr_qk.make_fragment_B(sK_qk)
            tSrK_p2 = thr_qk.make_fragment_B(sK_qk_p2)
            tSrV = thr_qk.make_fragment_B(sV)
            tDrK = thr_dq.make_fragment_B(sK_dq)
            tDrK_p2 = thr_dq.make_fragment_B(sK_dq_p2)

            tR_a = thr_rel.make_fragment_A(sR_a)
            tP_b1 = thr_rel.make_fragment_B(sP_b1)
            tDR_a1 = thr_dr.make_fragment_A(sDR_a1)
            tP_b2 = thr_dr.make_fragment_B(sP_b2)
            tDR_a2 = thr_dp.make_fragment_A(sDR_a2)
            tR_b = thr_dp.make_fragment_B(sR_b)

            cp_kv = Int64(_EVICT_FIRST if self.evict_kv else _EVICT_NORMAL)

            if warp_idx < Int32(8):
                wg_id = cute.arch.make_warp_uniform(warp_idx >> Int32(2))
                local_c = tidx & Int32(127)
                lane = tidx & Int32(31)
                col_off = cute.arch.make_warp_uniform(wg_id * Int32(_BWD_HALF_N))
                compute_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=256)
                scale_log2_2 = (scale_log2, scale_log2)
                inv_scale_2 = (inv_scale, inv_scale)

                tmem_wg32 = tmem_ptr + cute.arch.make_warp_uniform(wg_id * Int32(64))
                tmem_wg16 = tmem_ptr + cute.arch.make_warp_uniform(wg_id * Int32(32))
                tS_sub = tS[(None, None), 0, 0]
                t32_l = cute.composition(tS_sub.layout, cute.make_layout((_BWD_TILE_M, 32)))
                ld_atom_32 = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32
                )
                thr_ld_32 = tcgen05.make_tmem_copy(
                    ld_atom_32, cute.make_tensor(tS_sub.iterator, t32_l)
                ).get_slice(local_c)
                tSc32 = cute.composition(
                    thr_qk.partition_C(cute.make_identity_tensor((_BWD_TILE_M, _BWD_TILE_N)))[
                        (None, None), 0, 0
                    ],
                    cute.make_layout((_BWD_TILE_M, 32)),
                )
                c32_shape = thr_ld_32.partition_D(tSc32).shape

                tDA_base = cute.make_tensor(tmem_ptr, tStS_l)[(None, None), 0, 0]
                t16_l = cute.composition(tDA_base.layout, cute.make_layout((_BWD_TILE_M, 16)))
                st_atom_16 = cute.make_copy_atom(
                    tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(16)), Float32
                )
                thr_st_16 = tcgen05.make_tmem_copy(
                    st_atom_16, cute.make_tensor(tDA_base.iterator, t16_l)
                ).get_slice(local_c)
                p16_shape = thr_st_16.partition_S(
                    cute.make_identity_tensor((_BWD_TILE_M, 16))
                ).shape
                ld_atom_16 = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(16)), Float32
                )
                thr_ld_16 = tcgen05.make_tmem_copy(
                    ld_atom_16, cute.make_tensor(tDA_base.iterator, t16_l)
                ).get_slice(local_c)
                tDQ_sub = tDQ[(None, None), 0, 0]
                tDQ32_l = cute.composition(tDQ_sub.layout, cute.make_layout((_BWD_TILE_M, 32)))

                rS0 = cute.make_rmem_tensor(c32_shape, Float32)
                rS1 = cute.make_rmem_tensor(c32_shape, Float32)
                rDP = cute.make_rmem_tensor(c32_shape, Float32)
                rDA0_f32 = cute.make_tensor(rS0.iterator, p16_shape)
                rDA1_f32 = cute.make_tensor(rS1.iterator, p16_shape)
                rOut16_f32 = cute.make_tensor(rDP.iterator, p16_shape)
                rOut16_v4 = cute.make_tensor(rDP.iterator, cute.make_layout((4, 4), stride=(4, 1)))
                rTmp4 = cute.make_tensor(rDP.iterator + 16, (4,))
                rDA0_u32 = cute.make_tensor(cute.recast_ptr(rS0.iterator, dtype=Uint32), (16,))
                rDA1_u32 = cute.make_tensor(cute.recast_ptr(rS1.iterator, dtype=Uint32), (16,))
                rDA0_i = cute.make_tensor(cute.recast_ptr(rS0.iterator, dtype=Int32), (16,))
                rDA1_i = cute.make_tensor(cute.recast_ptr(rS1.iterator, dtype=Int32), (16,))
                rDA0_bf16 = cute.make_tensor(cute.recast_ptr(rS0.iterator, dtype=BFloat16), (32,))
                rDA1_bf16 = cute.make_tensor(cute.recast_ptr(rS1.iterator, dtype=BFloat16), (32,))
                rDA0_v8 = cute.make_tensor(
                    cute.recast_ptr(rS0.iterator, dtype=BFloat16),
                    cute.make_layout((4, 8), stride=(8, 1)),
                )
                rDA1_v8 = cute.make_tensor(
                    cute.recast_ptr(rS1.iterator, dtype=BFloat16),
                    cute.make_layout((4, 8), stride=(8, 1)),
                )
                rRel8 = cute.make_tensor(cute.recast_ptr(rDP.iterator + 20, dtype=BFloat16), (8,))
                rRel8_i = cute.make_tensor(cute.recast_ptr(rDP.iterator + 20, dtype=Int32), (4,))
                rRel8_u = cute.make_tensor(cute.recast_ptr(rDP.iterator + 20, dtype=Uint32), (4,))
                rRel8_b = cute.make_tensor(cute.recast_ptr(rDP.iterator + 24, dtype=BFloat16), (8,))
                rRel8_bi = cute.make_tensor(cute.recast_ptr(rDP.iterator + 24, dtype=Int32), (4,))
                rRel8_bu = cute.make_tensor(cute.recast_ptr(rDP.iterator + 24, dtype=Uint32), (4,))

                s_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                dp_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                da_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
                dq_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                dr_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)

                for work_idx in cutlass.range(slot, total_work, num_slots, unroll=1):
                    (
                        head_q, _kv_h, _m_block, q_start, q_len, _kv_start, seqlen_k, past, q_off,
                        q_local_0, has_q, min_pos_q, max_pos_q, kt_start, kt_stop, n_tiles,
                        q_full_cta, k_full_tiles, kt_fast_stop, n_p1, n_p2,
                        c_last, c_flush, need_flush0, need_flush1,
                    ) = self._decode_work_tile(work_idx, mCuQ, mCuK, B, HQ, GQA, num_m_blocks)

                    q_local = q_local_0 + local_c
                    q_valid = q_local < q_len
                    tok_i64 = Int64(q_start + q_local) if q_valid else Int64(0)
                    hq_i64 = Int64(head_q)

                    if n_tiles > Int32(0):
                        delta_val = mDelta[tok_i64, hq_i64] if q_valid else Float32(0.0)
                        neg_lse = (
                            Float32(0.0) - (mLseTot[tok_i64, hq_i64] * Float32(LOG2_E))
                            if q_valid
                            else Float32(0.0)
                        )
                        neg_lse_2 = (neg_lse, neg_lse)
                        delta_2 = (delta_val, delta_val)

                        # Phase 1 (Full interior only, 100% Wave-1 v9)
                        if const_expr(not self.is_local):
                            if n_p1 > Int32(0):
                                for _tile in cutlass.range(kt_start, kt_fast_stop, unroll=1):
                                    s_cons, dp_cons, da_prod = self._dq_p1_tile_compute(
                                        scale_log2_2, neg_lse_2, delta_2,
                                        thr_ld_32, thr_st_16, tmem_wg32, tmem_wg16, t32_l, t16_l,
                                        rS0, rS1, rDP, rDA0_f32, rDA1_f32, rDA0_u32, rDA1_u32,
                                        ps, s_cons, pdp, dp_cons, pda, da_prod,
                                    )
                                if n_p2 > Int32(0):
                                    pdq.consumer_wait(dq_cons)
                                    cute.arch.sync_warp()
                                    with cute.arch.elect_one():
                                        pdq.consumer_release(dq_cons)
                                    dq_cons.advance()
                                    cute.arch.barrier()

                        # Phase 2 (Full rel window or ALL of SWA)
                        if n_p2 > Int32(0):
                            rRel8_u[0] = Uint32(0)
                            rRel8_u[1] = Uint32(0)
                            rRel8_u[2] = Uint32(0)
                            rRel8_u[3] = Uint32(0)
                            for z_i in cutlass.range_constexpr(4):
                                cute.copy(vec_atom, rRel8, sTri_v[Int32(z_i * 256) + tidx, None])
                            if const_expr(self.self_attn):
                                if wg_id == Int32(0):
                                    cute.copy(vec_atom, rRel8, sTriDiag_v[local_c, None])
                            rTmp4[0] = Float32(0.0)
                            rTmp4[1] = Float32(0.0)
                            rTmp4[2] = Float32(0.0)
                            rTmp4[3] = Float32(0.0)
                            if wg_id == Int32(0):
                                dr_swz_z = (local_c >> Int32(1)) & Int32(3)
                                for g in cutlass.range_constexpr(4):
                                    cute.copy(
                                        vec_f32_atom, rTmp4, sDR_acc_v[local_c, Int32(g) ^ dr_swz_z, None]
                                    )
                            compute_bar.arrive_and_wait()

                            if const_expr(self.self_attn):
                                kt_i0 = kt_stop
                                kt_i1 = kt_stop
                                if const_expr(self.is_local):
                                    num_lo = max_pos_q - Int32(self.window_size - 1)
                                    kt_i0 = (
                                        ((num_lo + Int32(127)) >> Int32(7))
                                        if (num_lo > Int32(0))
                                        else Int32(0)
                                    )
                                    if kt_i0 < kt_start:
                                        kt_i0 = kt_start
                                    if kt_i0 > kt_stop:
                                        kt_i0 = kt_stop
                                    num_hi = min_pos_q - Int32(127)
                                    kt_i1 = (
                                        ((num_hi >> Int32(7)) + Int32(1))
                                        if (q_full_cta and (num_hi >= Int32(0)))
                                        else kt_i0
                                    )
                                    kt_hi_cap = k_full_tiles if k_full_tiles < kt_stop else kt_stop
                                    if kt_i1 > kt_hi_cap:
                                        kt_i1 = kt_hi_cap
                                    if kt_i1 < kt_i0:
                                        kt_i1 = kt_i0

                                for tile in cutlass.range(kt_fast_stop, kt_stop, unroll=1):
                                    s_cons, dp_cons, da_prod, dr_prod = self._dq_p2_fast_step(
                                        tile, kt_i0, kt_i1, q_len, q_local_0, q_local, q_valid,
                                        wg_id, local_c, col_off, slot_i64,
                                        scale_log2_2, inv_scale_2, neg_lse_2, delta_2,
                                        sRel_v, sSeam_v, sDRel_v, sTri_c, sTriDiag_v, sDR_acc_v, mDRelProjPart_v,
                                        vec_atom, vec_f32_atom, compute_bar,
                                        thr_ld_32, thr_ld_16, thr_st_16,
                                        tmem_ptr, tmem_wg32, tmem_wg16, t32_l, t16_l,
                                        rS0, rS1, rDP, rDA0_f32, rDA1_f32, rDA0_u32, rDA1_u32,
                                        rDA0_i, rDA1_i, rDA0_v8, rDA1_v8,
                                        rOut16_f32, rOut16_v4, rTmp4,
                                        rRel8, rRel8_i, rRel8_u, rRel8_b, rRel8_bi, rRel8_bu,
                                        ps, s_cons, pdp, dp_cons, pda, da_prod, pdrel, dr_prod,
                                    )

                                if need_flush0:
                                    tri_r = local_c if (local_c < Int32(64)) else (Int32(127) - local_c)
                                    tri_swz = tri_r & Int32(7)
                                    c_diag = local_c >> Int32(3)
                                    r_rem = local_c & Int32(7)
                                    m0 = (Int32(0xFFFF) if (Int32(0) <= r_rem) else Int32(0)) | (
                                        Int32(-65536) if (Int32(1) <= r_rem) else Int32(0)
                                    )
                                    m1 = (Int32(0xFFFF) if (Int32(2) <= r_rem) else Int32(0)) | (
                                        Int32(-65536) if (Int32(3) <= r_rem) else Int32(0)
                                    )
                                    m2 = (Int32(0xFFFF) if (Int32(4) <= r_rem) else Int32(0)) | (
                                        Int32(-65536) if (Int32(5) <= r_rem) else Int32(0)
                                    )
                                    m3 = (Int32(0xFFFF) if (Int32(6) <= r_rem) else Int32(0)) | (
                                        Int32(-65536) if (Int32(7) <= r_rem) else Int32(0)
                                    )
                                    pdrel.producer_acquire(dr_prod)
                                    compute_bar.arrive_and_wait()
                                    swz = local_c & Int32(7)
                                    c_fl_start = wg_id * Int32(8)
                                    for g in cutlass.range_constexpr(8):
                                        c = c_fl_start + Int32(g)
                                        c_hi = c >> Int32(3)
                                        c_swz = (c & Int32(7)) ^ swz
                                        if c > c_diag:
                                            tri_c = (c if (local_c < Int32(64)) else (Int32(15) - c)) ^ tri_swz
                                            cute.copy(vec_atom, sTri_c[tri_r, tri_c, None], rRel8_b)
                                            cute.copy(vec_atom, rRel8_b, sDRel_v[local_c, c_hi, c_swz, None])
                                        elif c == c_diag:
                                            cute.copy(vec_atom, sTriDiag_v[local_c, None], rRel8_b)
                                            rRel8_bi[0] = rRel8_bi[0] & (m0 ^ Int32(-1))
                                            rRel8_bi[1] = rRel8_bi[1] & (m1 ^ Int32(-1))
                                            rRel8_bi[2] = rRel8_bi[2] & (m2 ^ Int32(-1))
                                            rRel8_bi[3] = rRel8_bi[3] & (m3 ^ Int32(-1))
                                            cute.copy(vec_atom, rRel8_b, sDRel_v[local_c, c_hi, c_swz, None])
                                        else:
                                            rRel8_u[0] = Uint32(0)
                                            rRel8_u[1] = Uint32(0)
                                            rRel8_u[2] = Uint32(0)
                                            rRel8_u[3] = Uint32(0)
                                            cute.copy(vec_atom, rRel8, sDRel_v[local_c, c_hi, c_swz, None])
                                    cute.arch.fence_proxy("async.shared", space="cta")
                                    compute_bar.arrive_and_wait()
                                    with cute.arch.elect_one():
                                        pdrel.producer_commit(dr_prod)
                                    dr_prod.advance()
                                    dp_cons = self._drain_bwd_rel_tmem(
                                        c_flush, wg_id, local_c, slot_i64, sDR_acc_v, mDRelProjPart_v,
                                        vec_f32_atom, thr_ld_16, tmem_ptr, t16_l, rOut16_f32, rOut16_v4, rTmp4,
                                        pdp, dp_cons,
                                    )
                            else:
                                # General prefix-causal path (arbitrary past, including past % 128 != 0)
                                pos_q = past + q_local
                                rem_q = (pos_q + Int32(1)) & Int32(7)
                                r_hi = (local_c + q_off) >> Int32(7)
                                r_lo = (local_c + q_off) & Int32(127)
                                tri_r = r_lo if (r_lo < Int32(64)) else (Int32(127) - r_lo)
                                for tile in cutlass.range(kt_fast_stop, kt_stop, unroll=1):
                                    s_cons, dp_cons, da_prod, dr_prod = self._dq_p2_tile_compute(
                                        True, tile, seqlen_k, q_local_0, past, q_off, pos_q, q_valid,
                                        r_hi, r_lo, tri_r, rem_q, wg_id, local_c, col_off, slot_i64,
                                        scale_log2_2, inv_scale_2, neg_lse_2, delta_2,
                                        sRel_v, sDRel_elem, sTri, sDR_acc_v, mDRelProjPart_v,
                                        vec_atom, vec_f32_atom, compute_bar,
                                        thr_ld_32, thr_ld_16, thr_st_16,
                                        tmem_ptr, tmem_wg32, tmem_wg16, t32_l, t16_l,
                                        rS0, rS1, rDP, rDA0_f32, rDA1_f32, rDA0_u32, rDA1_u32,
                                        rDA0_v8, rDA1_v8, rDA0_bf16, rDA1_bf16,
                                        rOut16_f32, rOut16_v4, rTmp4,
                                        rRel8, rRel8_i, rRel8_b, rRel8_bi, rRel8_bu,
                                        ps, s_cons, pdp, dp_cons, pda, da_prod, pdrel, dr_prod,
                                    )

                                if need_flush0:
                                    pdrel.producer_acquire(dr_prod)
                                    compute_bar.arrive_and_wait()
                                    for i in cutlass.range(0, 64, unroll=1):
                                        u = col_off + Int32(i)
                                        if (r_hi == Int32(0)) and (u > r_lo):
                                            tri_u = u if (r_lo < Int32(64)) else (Int32(127) - u)
                                            sDRel_elem[local_c, u >> Int32(6), u & Int32(63)] = sTri[tri_r, tri_u]
                                        else:
                                            sDRel_elem[local_c, u >> Int32(6), u & Int32(63)] = BFloat16(0.0)
                                    cute.arch.fence_proxy("async.shared", space="cta")
                                    compute_bar.arrive_and_wait()
                                    with cute.arch.elect_one():
                                        pdrel.producer_commit(dr_prod)
                                    dr_prod.advance()
                                    dp_cons = self._drain_bwd_rel_tmem(
                                        c_flush, wg_id, local_c, slot_i64, sDR_acc_v, mDRelProjPart_v,
                                        vec_f32_atom, thr_ld_16, tmem_ptr, t16_l, rOut16_f32, rOut16_v4, rTmp4,
                                        pdp, dp_cons,
                                    )
                                if need_flush1:
                                    pdrel.producer_acquire(dr_prod)
                                    compute_bar.arrive_and_wait()
                                    for i in cutlass.range(0, 64, unroll=1):
                                        u = col_off + Int32(i)
                                        if (r_hi != Int32(0)) and (u > r_lo):
                                            tri_u = u if (r_lo < Int32(64)) else (Int32(127) - u)
                                            sDRel_elem[local_c, u >> Int32(6), u & Int32(63)] = sTri[tri_r, tri_u]
                                        else:
                                            sDRel_elem[local_c, u >> Int32(6), u & Int32(63)] = BFloat16(0.0)
                                    cute.arch.fence_proxy("async.shared", space="cta")
                                    compute_bar.arrive_and_wait()
                                    with cute.arch.elect_one():
                                        pdrel.producer_commit(dr_prod)
                                    dr_prod.advance()
                                    dp_cons = self._drain_bwd_rel_tmem(
                                        c_last, wg_id, local_c, slot_i64, sDR_acc_v, mDRelProjPart_v,
                                        vec_f32_atom, thr_ld_16, tmem_ptr, t16_l, rOut16_f32, rOut16_v4, rTmp4,
                                        pdp, dp_cons,
                                    )

                        # Epilogue: dQ (256T STG.128) + dr_eff (128T STG.128)
                        scale_2 = (softmax_scale, softmax_scale)
                        pdq.consumer_wait(dq_cons)
                        cute.copy(
                            thr_ld_32,
                            thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 384, tDQ32_l)),
                            rS0,
                        )
                        cute.copy(
                            thr_ld_32,
                            thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 416, tDQ32_l)),
                            rS1,
                        )
                        cute.arch.fence_view_async_tmem_load()
                        for c_i in cutlass.range_constexpr(0, 32, 2):
                            v0, v1 = cute.arch.mul_packed_f32x2((rS0[c_i], rS0[c_i + 1]), scale_2)
                            rDA0_u32[c_i >> 1] = _pack_bf16x2(v0, v1)
                        for c_i in cutlass.range_constexpr(0, 32, 2):
                            v0, v1 = cute.arch.mul_packed_f32x2((rS1[c_i], rS1[c_i + 1]), scale_2)
                            rDA1_u32[c_i >> 1] = _pack_bf16x2(v0, v1)
                        swz = local_c & Int32(7)
                        c_base_epi = wg_id * Int32(8)
                        for g in cutlass.range_constexpr(4):
                            cute.copy(
                                vec_atom,
                                rDA0_v8[g, None],
                                sEpiDQ_v[local_c, (c_base_epi + Int32(g)) ^ swz, None],
                            )
                            cute.copy(
                                vec_atom,
                                rDA1_v8[g, None],
                                sEpiDQ_v[local_c, (c_base_epi + Int32(4 + g)) ^ swz, None],
                            )
                        compute_bar.arrive_and_wait()

                        r_sub_e = lane >> Int32(4)
                        c_sub_e = lane & Int32(15)
                        m_epi_base = warp_idx * Int32(16)
                        for r_off in cutlass.range_constexpr(0, 16, 2):
                            m_r = m_epi_base + Int32(r_off) + r_sub_e
                            q_r = q_local_0 + m_r
                            if q_r < q_len:
                                cute.copy(
                                    vec_atom, sEpiDQ_v[m_r, c_sub_e ^ (m_r & Int32(7)), None], rRel8
                                )
                                cute.copy(
                                    vec_atom, rRel8, mDQ_v[Int64(q_start + q_r), hq_i64, c_sub_e, None]
                                )

                        if (wg_id == Int32(0)) and q_valid:
                            if n_p2 > Int32(0):
                                dr_swz_e = (local_c >> Int32(1)) & Int32(3)
                                cute.copy(vec_f32_atom, sDR_acc_v[local_c, Int32(0) ^ dr_swz_e, None], rTmp4)
                                rRel8_u[0] = _pack_bf16x2(rTmp4[0], rTmp4[1])
                                rRel8_u[1] = _pack_bf16x2(rTmp4[2], rTmp4[3])
                                cute.copy(vec_f32_atom, sDR_acc_v[local_c, Int32(1) ^ dr_swz_e, None], rTmp4)
                                rRel8_u[2] = _pack_bf16x2(rTmp4[0], rTmp4[1])
                                rRel8_u[3] = _pack_bf16x2(rTmp4[2], rTmp4[3])
                                cute.copy(vec_atom, rRel8, mDR_eff_v[tok_i64, hq_i64, Int32(0), None])
                                cute.copy(vec_f32_atom, sDR_acc_v[local_c, Int32(2) ^ dr_swz_e, None], rTmp4)
                                rRel8_u[0] = _pack_bf16x2(rTmp4[0], rTmp4[1])
                                rRel8_u[1] = _pack_bf16x2(rTmp4[2], rTmp4[3])
                                cute.copy(vec_f32_atom, sDR_acc_v[local_c, Int32(3) ^ dr_swz_e, None], rTmp4)
                                rRel8_u[2] = _pack_bf16x2(rTmp4[0], rTmp4[1])
                                rRel8_u[3] = _pack_bf16x2(rTmp4[2], rTmp4[3])
                                cute.copy(vec_atom, rRel8, mDR_eff_v[tok_i64, hq_i64, Int32(1), None])
                            else:
                                rRel8_u[0] = Uint32(0)
                                rRel8_u[1] = Uint32(0)
                                rRel8_u[2] = Uint32(0)
                                rRel8_u[3] = Uint32(0)
                                cute.copy(vec_atom, rRel8, mDR_eff_v[tok_i64, hq_i64, Int32(0), None])
                                cute.copy(vec_atom, rRel8, mDR_eff_v[tok_i64, hq_i64, Int32(1), None])

                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            pdq.consumer_release(dq_cons)
                        dq_cons.advance()
                    elif has_q and q_valid and (wg_id == Int32(0)):
                        rRel8_u[0] = Uint32(0)
                        rRel8_u[1] = Uint32(0)
                        rRel8_u[2] = Uint32(0)
                        rRel8_u[3] = Uint32(0)
                        for c_i in cutlass.range_constexpr(16):
                            cute.copy(vec_atom, rRel8, mDQ_v[tok_i64, hq_i64, Int32(c_i), None])
                        cute.copy(vec_atom, rRel8, mDR_eff_v[tok_i64, hq_i64, Int32(0), None])
                        cute.copy(vec_atom, rRel8, mDR_eff_v[tok_i64, hq_i64, Int32(1), None])

                    cute.arch.barrier()

            elif warp_idx == Int32(8):
                lane = tidx & Int32(31)
                tmem_base_i32 = tmem_ptr.toint()
                sqc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                sdoc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                skc_qk = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.k_stages_p1)
                skc_dq = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.k_stages_p1)
                skc2_qk = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.k_stages_p2)
                skc2_dq = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.k_stages_p2)
                svc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.v_stages)
                ssp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                sdpp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                sdac = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
                sdqp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                src = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                spc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                sdrc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

                for work_idx in cutlass.range(slot, total_work, num_slots, unroll=1):
                    (
                        _head_q, _kv_h, _m_block, _q_start, _q_len, _kv_start, seqlen_k, past, q_off,
                        q_local_0, _has_q, _min_pos_q, _max_pos_q, kt_start, _kt_stop, _n_tiles,
                        _q_full_cta, _k_full_tiles, kt_fast_stop, n_p1, n_p2,
                        _c_last, _c_flush, need_flush0, need_flush1,
                    ) = self._decode_work_tile(work_idx, mCuQ, mCuK, B, HQ, GQA, num_m_blocks)

                    if const_expr(not self.is_local):
                        if n_p1 > Int32(0):
                            pq.consumer_wait(sqc)
                            pdo.consumer_wait(sdoc)
                            skc_qk, ssp = self._s_step(
                                kt_start, seqlen_k, lane, mma_qk, tS, tSrQ, tSrK, sQ, sK_qk, sK_flat, pk, skc_qk, ps, ssp
                            )
                            svc, sdpp = self._dp_step(
                                kt_start, seqlen_k, lane, mma_qk, tDP, tSrDO, tSrV, sDO, sV, sV_flat, pv, svc, pdp, sdpp
                            )
                            pdq.producer_acquire(sdqp)
                            if Int32(1) < n_p1:
                                skc_qk, ssp = self._s_step(
                                    kt_start + Int32(1), seqlen_k, lane, mma_qk, tS, tSrQ, tSrK, sQ, sK_qk, sK_flat, pk, skc_qk, ps, ssp
                                )
                                svc, sdpp = self._dp_step(
                                    kt_start + Int32(1), seqlen_k, lane, mma_qk, tDP, tSrDO, tSrV, sDO, sV, sV_flat, pv, svc, pdp, sdpp
                                )
                            sdac, skc_dq = self._dq_step(
                                True, mma_dq, tDQ, tDrDA_0, tDrK, sK_dq, tmem_base_i32, pda, sdac, pk, skc_dq
                            )
                            for t_i in cutlass.range(1, n_p1, unroll=1):
                                if t_i + Int32(1) < n_p1:
                                    skc_qk, ssp = self._s_step(
                                        kt_start + t_i + Int32(1), seqlen_k, lane, mma_qk, tS, tSrQ, tSrK, sQ, sK_qk, sK_flat, pk, skc_qk, ps, ssp
                                    )
                                    svc, sdpp = self._dp_step(
                                        kt_start + t_i + Int32(1), seqlen_k, lane, mma_qk, tDP, tSrDO, tSrV, sDO, sV, sV_flat, pv, svc, pdp, sdpp
                                    )
                                sdac, skc_dq = self._dq_step(
                                    False, mma_dq, tDQ, tDrDA_0, tDrK, sK_dq, tmem_base_i32, pda, sdac, pk, skc_dq
                                )
                            pdq.producer_commit(sdqp)
                            sdqp.advance()
                            if n_p2 == Int32(0):
                                pq.consumer_release(sqc)
                                sqc.advance()
                                pdo.consumer_release(sdoc)
                                sdoc.advance()
                            else:
                                cute.arch.barrier()

                    if n_p2 > Int32(0):
                        if n_p1 == Int32(0):
                            pq.consumer_wait(sqc)
                            pdo.consumer_wait(sdoc)
                        pr_load.consumer_wait(src)
                        pdq.producer_acquire(sdqp)

                        for t_i in cutlass.range(0, n_p2, unroll=1):
                            tile = kt_fast_stop + t_i
                            c_mid = (past + q_local_0 - tile * Int32(_BWD_TILE_N)) >> Int32(7)
                            need_c0, need_cm1, need_cp1, _has_any = _otf_rel_chunk_flags(c_mid, q_off)
                            hold_p_for_bwd = (
                                need_c0 if const_expr(self.self_attn) else ((q_off == Int32(0)) and need_c0)
                            )
                            emit_bwd0 = need_c0

                            if need_cm1:
                                pp_load.consumer_wait(spc)
                                ps.producer_acquire(ssp)
                                fbh.gemm(
                                    mma_rel, tRel, tR_a[None, None, None, 0], tP_b1[None, None, None, 0], zero_init=True
                                )
                                pp_load.consumer_release(spc)
                                spc.advance()
                                ps.producer_commit(ssp)
                                ssp.advance()
                            if const_expr(not self.self_attn):
                                if need_cp1:
                                    pp_load.consumer_wait(spc)
                                    ps.producer_acquire(ssp)
                                    fbh.gemm(
                                        mma_rel, tRel, tR_a[None, None, None, 0], tP_b1[None, None, None, 0], zero_init=True
                                    )
                                    pp_load.consumer_release(spc)
                                    spc.advance()
                                    ps.producer_commit(ssp)
                                    ssp.advance()
                            if need_c0:
                                pp_load.consumer_wait(spc)
                                if const_expr(self.self_attn):
                                    pdp.producer_acquire(sdpp)
                                    fbh.gemm(
                                        mma_rel,
                                        tRelDP,
                                        tR_a[None, None, None, 0],
                                        tP_b1[None, None, None, 0],
                                        zero_init=True,
                                    )
                                    pdp.producer_commit(sdpp)
                                    sdpp.advance()
                                else:
                                    ps.producer_acquire(ssp)
                                    fbh.gemm(
                                        mma_rel,
                                        tRel,
                                        tR_a[None, None, None, 0],
                                        tP_b1[None, None, None, 0],
                                        zero_init=True,
                                    )
                                    if not hold_p_for_bwd:
                                        pp_load.consumer_release(spc)
                                        spc.advance()
                                    ps.producer_commit(ssp)
                                    ssp.advance()

                            skc2_qk, ssp = self._s_step(
                                tile, seqlen_k, lane, mma_qk, tS, tSrQ, tSrK_p2, sQ, sK_qk_p2, sK_flat_p2, pk2, skc2_qk, ps, ssp
                            )
                            svc, sdpp = self._dp_step(
                                tile, seqlen_k, lane, mma_qk, tDP, tSrDO, tSrV, sDO, sV, sV_flat, pv, svc, pdp, sdpp
                            )
                            if (t_i == Int32(0)) and (n_p1 == Int32(0)):
                                sdac, skc2_dq = self._dq_step(
                                    True, mma_dq, tDQ, tDrDA_0, tDrK_p2, sK_dq_p2, tmem_base_i32, pda, sdac, pk2, skc2_dq
                                )
                            else:
                                sdac, skc2_dq = self._dq_step(
                                    False, mma_dq, tDQ, tDrDA_0, tDrK_p2, sK_dq_p2, tmem_base_i32, pda, sdac, pk2, skc2_dq
                                )

                            if emit_bwd0:
                                if const_expr(not self.self_attn):
                                    if not hold_p_for_bwd:
                                        pp_load.consumer_wait(spc)
                                pdrel.consumer_wait(sdrc)
                                pdp.producer_acquire(sdpp)
                                fbh.gemm(
                                    mma_dr, tDR_tmp, tDR_a1[None, None, None, 0], tP_b2[None, None, None, 0], zero_init=True
                                )
                                pp_load.consumer_release(spc)
                                spc.advance()
                                fbh.gemm(
                                    mma_dp, tDP_tmp, tDR_a2[None, None, None, 0], tR_b[None, None, None, 0], zero_init=True
                                )
                                pdrel.consumer_release(sdrc)
                                sdrc.advance()
                                pdp.producer_commit(sdpp)
                                sdpp.advance()
                            if const_expr(not self.self_attn):
                                emit_bwd1 = (
                                    (q_off != Int32(0)) and (c_mid >= Int32(-1)) and (c_mid <= Int32(6))
                                )
                                if emit_bwd1:
                                    pp_load.consumer_wait(spc)
                                    pdrel.consumer_wait(sdrc)
                                    pdp.producer_acquire(sdpp)
                                    fbh.gemm(
                                        mma_dr, tDR_tmp, tDR_a1[None, None, None, 0], tP_b2[None, None, None, 0], zero_init=True
                                    )
                                    pp_load.consumer_release(spc)
                                    spc.advance()
                                    fbh.gemm(
                                        mma_dp, tDP_tmp, tDR_a2[None, None, None, 0], tR_b[None, None, None, 0], zero_init=True
                                    )
                                    pdrel.consumer_release(sdrc)
                                    sdrc.advance()
                                    pdp.producer_commit(sdpp)
                                    sdpp.advance()

                        if need_flush0:
                            pp_load.consumer_wait(spc)
                            pdrel.consumer_wait(sdrc)
                            pdp.producer_acquire(sdpp)
                            fbh.gemm(
                                mma_dr, tDR_tmp, tDR_a1[None, None, None, 0], tP_b2[None, None, None, 0], zero_init=True
                            )
                            pp_load.consumer_release(spc)
                            spc.advance()
                            fbh.gemm(
                                mma_dp, tDP_tmp, tDR_a2[None, None, None, 0], tR_b[None, None, None, 0], zero_init=True
                            )
                            pdrel.consumer_release(sdrc)
                            sdrc.advance()
                            pdp.producer_commit(sdpp)
                            sdpp.advance()
                        if const_expr(not self.self_attn):
                            if need_flush1:
                                pp_load.consumer_wait(spc)
                                pdrel.consumer_wait(sdrc)
                                pdp.producer_acquire(sdpp)
                                fbh.gemm(
                                    mma_dr, tDR_tmp, tDR_a1[None, None, None, 0], tP_b2[None, None, None, 0], zero_init=True
                                )
                                pp_load.consumer_release(spc)
                                spc.advance()
                                fbh.gemm(
                                    mma_dp, tDP_tmp, tDR_a2[None, None, None, 0], tR_b[None, None, None, 0], zero_init=True
                                )
                                pdrel.consumer_release(sdrc)
                                sdrc.advance()
                                pdp.producer_commit(sdpp)
                                sdpp.advance()

                        pr_load.consumer_release(src)
                        src.advance()
                        pdq.producer_commit(sdqp)
                        sdqp.advance()
                        pq.consumer_release(sqc)
                        sqc.advance()
                        pdo.consumer_release(sdoc)
                        sdoc.advance()

                    cute.arch.barrier()

            elif warp_idx == Int32(9):
                sqp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                sdop = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                skp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.k_stages_p1)
                skp2 = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.k_stages_p2)

                for work_idx in cutlass.range(slot, total_work, num_slots, unroll=1):
                    (
                        head_q, kv_h, m_block, q_start, _q_len, kv_start, _seqlen_k, _past, _q_off,
                        _q_local_0, _has_q, _min_pos_q, _max_pos_q, kt_start, _kt_stop, n_tiles,
                        _q_full_cta, _k_full_tiles, kt_fast_stop, n_p1, n_p2,
                        _c_last, _c_flush, _need_flush0, _need_flush1,
                    ) = self._decode_work_tile(work_idx, mCuQ, mCuK, B, HQ, GQA, num_m_blocks)

                    if n_tiles > Int32(0):
                        mQ_off = cute.domain_offset((q_start, 0, 0), mQ)
                        gQ_tile = cute.local_tile(
                            mQ_off[None, None, head_q], (_BWD_TILE_M, _HEAD_DIM), (m_block, 0)
                        )
                        tQsQ, tQgQ = cpasync.tma_partition(
                            tma_Q, 0, cute.make_layout(1),
                            cute.group_modes(sQ[None, None, None, 0], 0, 3),
                            cute.group_modes(thr_qk.partition_A(gQ_tile), 0, 3),
                        )
                        pq.producer_acquire(sqp)
                        cute.copy(
                            tma_Q, tQgQ, tQsQ,
                            tma_bar_ptr=pq.producer_get_barrier(sqp),
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                        sqp.advance()

                        mDO_off = cute.domain_offset((q_start, 0, 0), mDO)
                        gDO_tile = cute.local_tile(
                            mDO_off[None, None, head_q], (_BWD_TILE_M, _HEAD_DIM), (m_block, 0)
                        )
                        tDOs, tDOg = cpasync.tma_partition(
                            tma_DO, 0, cute.make_layout(1),
                            cute.group_modes(sDO[None, None, None, 0], 0, 3),
                            cute.group_modes(thr_qk.partition_A(gDO_tile), 0, 3),
                        )
                        pdo.producer_acquire(sdop)
                        cute.copy(
                            tma_DO, tDOg, tDOs,
                            tma_bar_ptr=pdo.producer_get_barrier(sdop),
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                        sdop.advance()

                        mK_off = cute.domain_offset((kv_start, 0, 0), mK)
                        gK_all = cute.local_tile(
                            mK_off[None, None, kv_h], (_BWD_TILE_N, _HEAD_DIM), (None, 0)
                        )
                        if const_expr(not self.is_local):
                            if n_p1 > Int32(0):
                                tKs, tKg = cpasync.tma_partition(
                                    tma_K, 0, cute.make_layout(1),
                                    cute.group_modes(sK_qk, 0, 3),
                                    cute.group_modes(thr_qk.partition_B(gK_all), 0, 3),
                                )
                                for t_i in cutlass.range(0, n_p1, unroll=1):
                                    tile = kt_start + t_i
                                    pk.producer_acquire(skp)
                                    cute.copy(
                                        tma_K, tKg[None, tile], tKs[None, skp.index],
                                        tma_bar_ptr=pk.producer_get_barrier(skp),
                                        cache_policy=cp_kv,
                                    )
                                    skp.advance()
                                if n_p2 > Int32(0):
                                    cute.arch.barrier()

                        if n_p2 > Int32(0):
                            tKs2, tKg2 = cpasync.tma_partition(
                                tma_K, 0, cute.make_layout(1),
                                cute.group_modes(sK_qk_p2, 0, 3),
                                cute.group_modes(thr_qk.partition_B(gK_all), 0, 3),
                            )
                            for t_i in cutlass.range(0, n_p2, unroll=1):
                                tile = kt_fast_stop + t_i
                                pk2.producer_acquire(skp2)
                                cute.copy(
                                    tma_K, tKg2[None, tile], tKs2[None, skp2.index],
                                    tma_bar_ptr=pk2.producer_get_barrier(skp2),
                                    cache_policy=cp_kv,
                                )
                                skp2.advance()

                    cute.arch.barrier()

            elif warp_idx == Int32(10):
                svp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.v_stages)

                for work_idx in cutlass.range(slot, total_work, num_slots, unroll=1):
                    (
                        _head_q, kv_h, _m_block, _q_start, _q_len, kv_start, _seqlen_k, _past, _q_off,
                        _q_local_0, _has_q, _min_pos_q, _max_pos_q, kt_start, _kt_stop, n_tiles,
                        _q_full_cta, _k_full_tiles, kt_fast_stop, n_p1, n_p2,
                        _c_last, _c_flush, _need_flush0, _need_flush1,
                    ) = self._decode_work_tile(work_idx, mCuQ, mCuK, B, HQ, GQA, num_m_blocks)

                    if n_tiles > Int32(0):
                        mV_off = cute.domain_offset((kv_start, 0, 0), mV)
                        gV_all = cute.local_tile(
                            mV_off[None, None, kv_h], (_BWD_TILE_N, _HEAD_DIM), (None, 0)
                        )
                        tVs, tVg = cpasync.tma_partition(
                            tma_V, 0, cute.make_layout(1),
                            cute.group_modes(sV, 0, 3),
                            cute.group_modes(thr_qk.partition_B(gV_all), 0, 3),
                        )
                        if const_expr(not self.is_local):
                            if n_p1 > Int32(0):
                                for t_i in cutlass.range(0, n_p1, unroll=1):
                                    tile = kt_start + t_i
                                    pv.producer_acquire(svp)
                                    cute.copy(
                                        tma_V, tVg[None, tile], tVs[None, svp.index],
                                        tma_bar_ptr=pv.producer_get_barrier(svp),
                                        cache_policy=cp_kv,
                                    )
                                    svp.advance()
                                if n_p2 > Int32(0):
                                    cute.arch.barrier()

                        if n_p2 > Int32(0):
                            for t_i in cutlass.range(0, n_p2, unroll=1):
                                tile = kt_fast_stop + t_i
                                pv.producer_acquire(svp)
                                cute.copy(
                                    tma_V, tVg[None, tile], tVs[None, svp.index],
                                    tma_bar_ptr=pv.producer_get_barrier(svp),
                                    cache_policy=cp_kv,
                                )
                                svp.advance()

                    cute.arch.barrier()

            elif warp_idx == Int32(11):
                lane = tidx & Int32(31)
                srp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                spp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)

                for work_idx in cutlass.range(slot, total_work, num_slots, unroll=1):
                    (
                        head_q, _kv_h, _m_block, q_start, q_len, _kv_start, _seqlen_k, past, q_off,
                        q_local_0, _has_q, _min_pos_q, _max_pos_q, _kt_start, _kt_stop, _n_tiles,
                        _q_full_cta, _k_full_tiles, kt_fast_stop, n_p1, n_p2,
                        c_last, c_flush, need_flush0, need_flush1,
                    ) = self._decode_work_tile(work_idx, mCuQ, mCuK, B, HQ, GQA, num_m_blocks)

                    if const_expr(not self.is_local):
                        if (n_p1 > Int32(0)) and (n_p2 > Int32(0)):
                            cute.arch.barrier()

                    if n_p2 > Int32(0):
                        hq_i64 = Int64(head_q)
                        pr_load.producer_acquire(srp)
                        _load_r_cpasync_32t(
                            mR_v, sR_flat, q_start, q_local_0, q_len, hq_i64, lane, cp_atom
                        )
                        pr_load.producer_commit(srp)
                        srp.advance()

                        for t_i in cutlass.range(0, n_p2, unroll=1):
                            tile = kt_fast_stop + t_i
                            c_mid = (past + q_local_0 - tile * Int32(_BWD_TILE_N)) >> Int32(7)
                            need_c0, need_cm1, need_cp1, _has_any = _otf_rel_chunk_flags(c_mid, q_off)
                            if need_cm1:
                                pp_load.producer_acquire(spp)
                                _load_relproj_cpasync_32t(
                                    mRelProj_v, sP_flat, c_mid - Int32(1), lane, cp_atom
                                )
                                pp_load.producer_commit(spp)
                                spp.advance()
                            if const_expr(not self.self_attn):
                                if need_cp1:
                                    pp_load.producer_acquire(spp)
                                    _load_relproj_cpasync_32t(
                                        mRelProj_v, sP_flat, c_mid + Int32(1), lane, cp_atom
                                    )
                                    pp_load.producer_commit(spp)
                                    spp.advance()
                            if need_c0:
                                pp_load.producer_acquire(spp)
                                _load_relproj_cpasync_32t(mRelProj_v, sP_flat, c_mid, lane, cp_atom)
                                pp_load.producer_commit(spp)
                                spp.advance()
                            if const_expr(not self.self_attn):
                                hold_p_for_bwd = (q_off == Int32(0)) and need_c0
                                emit_bwd0 = need_c0
                                emit_bwd1 = (
                                    (q_off != Int32(0)) and (c_mid >= Int32(-1)) and (c_mid <= Int32(6))
                                )
                                if emit_bwd0 and (not hold_p_for_bwd):
                                    pp_load.producer_acquire(spp)
                                    _load_relproj_cpasync_32t(mRelProj_v, sP_flat, c_mid, lane, cp_atom)
                                    pp_load.producer_commit(spp)
                                    spp.advance()
                                if emit_bwd1:
                                    pp_load.producer_acquire(spp)
                                    _load_relproj_cpasync_32t(
                                        mRelProj_v, sP_flat, c_mid + Int32(1), lane, cp_atom
                                    )
                                    pp_load.producer_commit(spp)
                                    spp.advance()

                        if need_flush0:
                            pp_load.producer_acquire(spp)
                            _load_relproj_cpasync_32t(mRelProj_v, sP_flat, c_flush, lane, cp_atom)
                            pp_load.producer_commit(spp)
                            spp.advance()
                        if const_expr(not self.self_attn):
                            if need_flush1:
                                pp_load.producer_acquire(spp)
                                _load_relproj_cpasync_32t(mRelProj_v, sP_flat, c_last, lane, cp_atom)
                                pp_load.producer_commit(spp)
                                spp.advance()

                    cute.arch.barrier()

            tm.relinquish_alloc_permit()
            tm.free(tmem_ptr)

    # ========================================================================
    # Kernel 4: Inkling2BwdDKVOtfSm100 (KV-Outer OTF: dK + dV Without mRel HBM)
    # ========================================================================

    class Inkling2BwdDKVOtfSm100:
        """SM100 ``tcgen05`` 128x128 384T KV-outer OTF backward kernel (zero ``mRel`` HBM)."""

        def __init__(
            self,
            *,
            is_local: bool = False,
            self_attn: bool = False,
            window_size: int = W_SWA,
            rel_extent: int = REL_EXTENT,
            q_stages: int = 2,
            do_stages: int = 2,
            evict_q: bool = False,
        ) -> None:
            self.is_local = bool(is_local)
            self.self_attn = bool(self_attn)
            self.window_size = int(window_size)
            self.rel_extent = int(rel_extent)
            self.q_stages = int(q_stages)
            self.do_stages = int(do_stages)
            self.evict_q = bool(evict_q)

        @cute.jit
        def __call__(
            self,
            mQ_raw: cute.Tensor,     # [total_q, HQ, 128] bf16
            mK_raw: cute.Tensor,     # [total_k, HKV, 128] bf16
            mV_raw: cute.Tensor,     # [total_k, HKV, 128] bf16
            mR_raw: cute.Tensor,     # [total_q, HQ, 16] bf16
            mRelProj: cute.Tensor,   # [16, 1024] bf16
            mDO_raw: cute.Tensor,    # [total_q, HQ, 128] bf16
            mDelta: cute.Tensor,     # [total_q, HQ] fp32
            mLseTot: cute.Tensor,    # [total_q, HQ] fp32
            mDK: cute.Tensor,        # [total_k, HKV, 128] bf16
            mDV: cute.Tensor,        # [total_k, HKV, 128] bf16
            mCuQ: cute.Tensor,       # [B + 1] int32
            mCuK: cute.Tensor,       # [B + 1] int32
            softmax_scale: Float32,
            inv_scale: Float32,
            scale_log2: Float32,
            B: Int32,
            HKV: Int32,
            GQA: Int32,
            num_n_blocks: Int32,
            stream: cuda.CUstream,
        ):
            mma_st = bh.make_trivial_tiled_mma(
                BFloat16,
                BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
                Float32,
                tcgen05.CtaGroup.ONE,
                (_BWD_TILE_M, _BWD_TILE_N),
            )
            mma_dkv = bh.make_trivial_tiled_mma(
                BFloat16,
                BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.MN,
                Float32,
                tcgen05.CtaGroup.ONE,
                (_BWD_TILE_M, _HEAD_DIM),
                tcgen05.OperandSource.TMEM,
            )
            mma_rel = bh.make_trivial_tiled_mma(
                BFloat16,
                BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.MN,
                Float32,
                tcgen05.CtaGroup.ONE,
                (_BWD_TILE_M, _BWD_TILE_N),
            )

            tiler_st = (_BWD_TILE_M, _BWD_TILE_N, _HEAD_DIM)
            tiler_dkv = (_BWD_TILE_M, _HEAD_DIM, _BWD_TILE_N)

            sK_layout = bh.make_smem_layout_a(mma_st, tiler_st, BFloat16, 1)
            sV_layout = bh.make_smem_layout_a(mma_st, tiler_st, BFloat16, 1)
            sQ_st_layout = bh.make_smem_layout_b(mma_st, tiler_st, BFloat16, self.q_stages)
            sQ_dk_layout = bh.make_smem_layout_b(mma_dkv, tiler_dkv, BFloat16, self.q_stages)
            sDO_st_layout = bh.make_smem_layout_b(mma_st, tiler_st, BFloat16, self.do_stages)
            sDO_dv_layout = bh.make_smem_layout_b(mma_dkv, tiler_dkv, BFloat16, self.do_stages)
            tA_layout = bh.make_smem_layout_a(mma_dkv, tiler_dkv, BFloat16, 4)

            sR_a_l = bh.make_smem_layout_a(mma_rel, (_BWD_TILE_M, _BWD_TILE_N, _D_REL), BFloat16, 1)
            sP_b1_l = bh.make_smem_layout_b(mma_rel, (_BWD_TILE_M, _BWD_TILE_N, _D_REL), BFloat16, 1)

            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            mK = cute.make_tensor(
                mK_raw.iterator,
                cute.make_layout(
                    (mK_raw.shape[0], _HEAD_DIM, HKV),
                    stride=(mK_raw.stride[0], 1, mK_raw.stride[1]),
                ),
            )
            mV = cute.make_tensor(
                mV_raw.iterator,
                cute.make_layout(
                    (mV_raw.shape[0], _HEAD_DIM, HKV),
                    stride=(mV_raw.stride[0], 1, mV_raw.stride[1]),
                ),
            )
            mQ = cute.make_tensor(
                mQ_raw.iterator,
                cute.make_layout(
                    (mQ_raw.shape[0], _HEAD_DIM, mQ_raw.shape[1]),
                    stride=(mQ_raw.stride[0], 1, mQ_raw.stride[1]),
                ),
            )
            mDO = cute.make_tensor(
                mDO_raw.iterator,
                cute.make_layout(
                    (mDO_raw.shape[0], _HEAD_DIM, mDO_raw.shape[1]),
                    stride=(mDO_raw.stride[0], 1, mDO_raw.stride[1]),
                ),
            )
            tma_K, mK_tma = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mK, cute.select(sK_layout, mode=[0, 1, 2]), tiler_st, mma_st, (1, 1, 1, 1)
            )
            tma_V, mV_tma = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mV, cute.select(sV_layout, mode=[0, 1, 2]), tiler_st, mma_st, (1, 1, 1, 1)
            )
            tma_Q, mQ_tma = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mQ, cute.select(sQ_st_layout, mode=[0, 1, 2]), tiler_st, mma_st, (1, 1, 1, 1)
            )
            tma_DO, mDO_tma = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mDO, cute.select(sDO_st_layout, mode=[0, 1, 2]), tiler_st, mma_st, (1, 1, 1, 1)
            )

            tx_k = _BWD_TILE_M * _HEAD_DIM * 2
            tx_v = _BWD_TILE_M * _HEAD_DIM * 2
            tx_q = _BWD_TILE_N * _HEAD_DIM * 2
            tx_do = _BWD_TILE_N * _HEAD_DIM * 2

            @cute.struct
            class SS:
                sK: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sK_layout)], 1024]
                sV: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sV_layout)], 1024]
                sQ: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sQ_st_layout)], 1024]
                sDO: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sDO_st_layout)], 1024]
                sRel: cute.struct.Align[cute.struct.MemRange[BFloat16, _BWD_TILE_M * 136], 1024]
                sStat: cute.struct.Align[cute.struct.MemRange[Float32, _BWD_TILE_N], 16]
                mk: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mv: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mq: cute.struct.Align[cute.struct.MemRange[Int64, self.q_stages * 2], 8]
                mdo: cute.struct.Align[cute.struct.MemRange[Int64, self.do_stages * 2], 8]
                ms: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mp: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mdp: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mda: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mdkv: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mstat: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mrel_in: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mrel_tile: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                ta: cute.struct.Align[cute.struct.MemRange[Int32, 1], 16]

            self.ss = SS
            self.kernel(
                mK_tma,
                mV_tma,
                mQ_tma,
                mDO_tma,
                mR_raw,
                mRelProj,
                mDelta,
                mLseTot,
                mDK,
                mDV,
                mCuQ,
                mCuK,
                tma_K,
                tma_V,
                tma_Q,
                tma_DO,
                mma_st,
                mma_dkv,
                mma_rel,
                sK_layout,
                sV_layout,
                sQ_st_layout,
                sQ_dk_layout,
                sDO_st_layout,
                sDO_dv_layout,
                tA_layout,
                sR_a_l,
                sP_b1_l,
                tx_k,
                tx_v,
                tx_q,
                tx_do,
                softmax_scale,
                inv_scale,
                scale_log2,
                GQA,
                num_n_blocks,
            ).launch(
                grid=(B * num_n_blocks, HKV, 1),
                block=(_BWD_THREADS, 1, 1),
                smem=SS.size_in_bytes(),
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.jit
        def _consume_rel_chunks_dkv(
            self,
            need_c0,
            need_cm1,
            need_cp1,
            wg_id: Int32,
            local_c: Int32,
            q_col_off: Int32,
            r_hi: Int32,
            r_lo: Int32,
            sRelTile_v,
            vec_atom,
            compute_bar,
            thr_ld_32,
            tmem_wg32,
            t32_l,
            rS0,
            rS1,
            rBuf,
            rDA0_u32,
            rDA1_u32,
            rRelOut0_v8,
            rRelOut1_v8,
            ps,
            s_cons,
            pdp,
            dp_cons,
        ):
            """Consume overlapped tcgen05 Rel chunks (1st in tST/ps, 2nd in tDPT/pdp) into sRelTile."""
            if const_expr(self.self_attn):
                if need_c0:
                    ps.consumer_wait(s_cons)
                    cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32, t32_l)), rS0)
                    cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 32, t32_l)), rS1)
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        ps.consumer_release(s_cons)
                    s_cons.advance()
                    if need_cm1:
                        pdp.consumer_wait(dp_cons)
                        cute.copy(
                            thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 128, t32_l)), rBuf
                        )
                        cute.arch.fence_view_async_tmem_load()
                        for i in cutlass.range_constexpr(32):
                            if (q_col_off + Int32(i)) > local_c:
                                rS0[i] = rBuf[i]
                        cute.copy(
                            thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 160, t32_l)), rBuf
                        )
                        cute.arch.fence_view_async_tmem_load()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            pdp.consumer_release(dp_cons)
                        dp_cons.advance()
                        for i in cutlass.range_constexpr(32):
                            if (q_col_off + Int32(32 + i)) > local_c:
                                rS1[i] = rBuf[i]
                    else:
                        for i in cutlass.range_constexpr(32):
                            if (q_col_off + Int32(i)) > local_c:
                                rS0[i] = Float32(0.0)
                        for i in cutlass.range_constexpr(32):
                            if (q_col_off + Int32(32 + i)) > local_c:
                                rS1[i] = Float32(0.0)
                else:
                    ps.consumer_wait(s_cons)
                    cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32, t32_l)), rS0)
                    cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 32, t32_l)), rS1)
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        ps.consumer_release(s_cons)
                    s_cons.advance()
                    for i in cutlass.range_constexpr(32):
                        if (q_col_off + Int32(i)) <= local_c:
                            rS0[i] = Float32(0.0)
                    for i in cutlass.range_constexpr(32):
                        if (q_col_off + Int32(32 + i)) <= local_c:
                            rS1[i] = Float32(0.0)
            else:
                for i in cutlass.range_constexpr(32):
                    rS0[i] = Float32(0.0)
                    rS1[i] = Float32(0.0)
                if need_c0:
                    ps.consumer_wait(s_cons)
                    cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32, t32_l)), rBuf)
                    cute.arch.fence_view_async_tmem_load()
                    for i in cutlass.range_constexpr(32):
                        u = q_col_off + Int32(i)
                        take = (u <= r_lo) if (r_hi == Int32(0)) else (u > r_lo)
                        if take:
                            rS0[i] = rBuf[i]
                    cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 32, t32_l)), rBuf)
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        ps.consumer_release(s_cons)
                    s_cons.advance()
                    for i in cutlass.range_constexpr(32):
                        u = q_col_off + Int32(32 + i)
                        take = (u <= r_lo) if (r_hi == Int32(0)) else (u > r_lo)
                        if take:
                            rS1[i] = rBuf[i]

                    if need_cm1:
                        pdp.consumer_wait(dp_cons)
                        cute.copy(
                            thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 128, t32_l)), rBuf
                        )
                        cute.arch.fence_view_async_tmem_load()
                        for i in cutlass.range_constexpr(32):
                            u = q_col_off + Int32(i)
                            if (r_hi == Int32(0)) and (u > r_lo):
                                rS0[i] = rBuf[i]
                        cute.copy(
                            thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 160, t32_l)), rBuf
                        )
                        cute.arch.fence_view_async_tmem_load()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            pdp.consumer_release(dp_cons)
                        dp_cons.advance()
                        for i in cutlass.range_constexpr(32):
                            u = q_col_off + Int32(32 + i)
                            if (r_hi == Int32(0)) and (u > r_lo):
                                rS1[i] = rBuf[i]

                        if need_cp1:
                            ps.consumer_wait(s_cons)
                            cute.copy(
                                thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32, t32_l)), rBuf
                            )
                            cute.arch.fence_view_async_tmem_load()
                            for i in cutlass.range_constexpr(32):
                                u = q_col_off + Int32(i)
                                if (r_hi != Int32(0)) and (u <= r_lo):
                                    rS0[i] = rBuf[i]
                            cute.copy(
                                thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 32, t32_l)), rBuf
                            )
                            cute.arch.fence_view_async_tmem_load()
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                ps.consumer_release(s_cons)
                            s_cons.advance()
                            for i in cutlass.range_constexpr(32):
                                u = q_col_off + Int32(32 + i)
                                if (r_hi != Int32(0)) and (u <= r_lo):
                                    rS1[i] = rBuf[i]
                    elif need_cp1:
                        pdp.consumer_wait(dp_cons)
                        cute.copy(
                            thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 128, t32_l)), rBuf
                        )
                        cute.arch.fence_view_async_tmem_load()
                        for i in cutlass.range_constexpr(32):
                            u = q_col_off + Int32(i)
                            if (r_hi != Int32(0)) and (u <= r_lo):
                                rS0[i] = rBuf[i]
                        cute.copy(
                            thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 160, t32_l)), rBuf
                        )
                        cute.arch.fence_view_async_tmem_load()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            pdp.consumer_release(dp_cons)
                        dp_cons.advance()
                        for i in cutlass.range_constexpr(32):
                            u = q_col_off + Int32(32 + i)
                            if (r_hi != Int32(0)) and (u <= r_lo):
                                rS1[i] = rBuf[i]
                elif need_cm1:
                    ps.consumer_wait(s_cons)
                    cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32, t32_l)), rBuf)
                    cute.arch.fence_view_async_tmem_load()
                    for i in cutlass.range_constexpr(32):
                        u = q_col_off + Int32(i)
                        if (r_hi == Int32(0)) and (u > r_lo):
                            rS0[i] = rBuf[i]
                    cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 32, t32_l)), rBuf)
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        ps.consumer_release(s_cons)
                    s_cons.advance()
                    for i in cutlass.range_constexpr(32):
                        u = q_col_off + Int32(32 + i)
                        if (r_hi == Int32(0)) and (u > r_lo):
                            rS1[i] = rBuf[i]
                    if need_cp1:
                        pdp.consumer_wait(dp_cons)
                        cute.copy(
                            thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 128, t32_l)), rBuf
                        )
                        cute.arch.fence_view_async_tmem_load()
                        for i in cutlass.range_constexpr(32):
                            u = q_col_off + Int32(i)
                            if (r_hi != Int32(0)) and (u <= r_lo):
                                rS0[i] = rBuf[i]
                        cute.copy(
                            thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 160, t32_l)), rBuf
                        )
                        cute.arch.fence_view_async_tmem_load()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            pdp.consumer_release(dp_cons)
                        dp_cons.advance()
                        for i in cutlass.range_constexpr(32):
                            u = q_col_off + Int32(32 + i)
                            if (r_hi != Int32(0)) and (u <= r_lo):
                                rS1[i] = rBuf[i]
                elif need_cp1:
                    ps.consumer_wait(s_cons)
                    cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32, t32_l)), rBuf)
                    cute.arch.fence_view_async_tmem_load()
                    for i in cutlass.range_constexpr(32):
                        u = q_col_off + Int32(i)
                        if (r_hi != Int32(0)) and (u <= r_lo):
                            rS0[i] = rBuf[i]
                    cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 32, t32_l)), rBuf)
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        ps.consumer_release(s_cons)
                    s_cons.advance()
                    for i in cutlass.range_constexpr(32):
                        u = q_col_off + Int32(32 + i)
                        if (r_hi != Int32(0)) and (u <= r_lo):
                            rS1[i] = rBuf[i]

            for c_i in cutlass.range_constexpr(0, 32, 2):
                rDA0_u32[c_i >> 1] = _pack_bf16x2(rS0[c_i], rS0[c_i + 1])
            for c_i in cutlass.range_constexpr(0, 32, 2):
                rDA1_u32[c_i >> 1] = _pack_bf16x2(rS1[c_i], rS1[c_i + 1])
            c_base_w = wg_id * Int32(8)
            for g in cutlass.range_constexpr(4):
                cute.copy(
                    vec_atom,
                    rRelOut0_v8[g, None],
                    sRelTile_v[local_c, c_base_w + Int32(g), None],
                )
                cute.copy(
                    vec_atom,
                    rRelOut1_v8[g, None],
                    sRelTile_v[local_c, c_base_w + Int32(4 + g), None],
                )
            compute_bar.arrive_and_wait()
            return s_cons, dp_cons

        @cute.jit
        def _dkv_otf_tile_compute(
            self,
            do_rel: cutlass.Constexpr[bool],
            do_mask_mode: cutlass.Constexpr[int],
            always_rel: cutlass.Constexpr[bool],
            qt_cur: Int32,
            qt_f0: Int32,
            qt_f1: Int32,
            q_len: Int32,
            past: Int32,
            q_off: Int32,
            k_local_0: Int32,
            k_local: Int32,
            k_valid,
            wg_id: Int32,
            warp_in_wg: Int32,
            local_c: Int32,
            q_col_off: Int32,
            r_hi: Int32,
            r_lo: Int32,
            lane: Int32,
            scale_log2_2,
            inv_scale_2,
            sRelTile_v,
            sRelFlat,
            sRel1d,
            sStat,
            vec_atom,
            compute_bar,
            thr_ld_32,
            thr_st_16,
            tmem_wg32,
            tmem_wg16,
            t32_l,
            t16_l,
            rS0,
            rS1,
            rBuf,
            rPT0_f32,
            rPT1_f32,
            rPT0_u32,
            rPT1_u32,
            rDA0_f32,
            rDA1_f32,
            rDA0_u32,
            rDA1_u32,
            rRelOut0_v8,
            rRelOut1_v8,
            ps,
            s_cons,
            pp,
            p_prod,
            pdp,
            dp_cons,
            pda,
            da_prod,
            pstat,
            stat_cons,
            prel_tile,
            rt_p,
        ):
            """Zero-spill OTF dKV compute step (single Rel consume at top, tw8 mbarriers, 1 BAR.SYNC)."""
            q_local_0 = qt_cur * Int32(_BWD_TILE_N)
            has_rel_cur = cutlass.Boolean(False)
            if const_expr(do_rel):
                c_mid_cur = (past + q_local_0 - k_local_0) >> Int32(7)
                c0_cur, cm1_cur, cp1_cur, hr_dyn = _otf_rel_chunk_flags(c_mid_cur, q_off)
                has_rel_cur = cutlass.Boolean(True) if const_expr(always_rel) else hr_dyn
                if const_expr(always_rel):
                    s_cons, dp_cons = self._consume_rel_chunks_dkv(
                        c0_cur, cm1_cur, cp1_cur,
                        wg_id, local_c, q_col_off, r_hi, r_lo,
                        sRelTile_v, vec_atom, compute_bar,
                        thr_ld_32, tmem_wg32, t32_l,
                        rS0, rS1, rBuf, rDA0_u32, rDA1_u32, rRelOut0_v8, rRelOut1_v8,
                        ps, s_cons, pdp, dp_cons,
                    )
                elif has_rel_cur:
                    s_cons, dp_cons = self._consume_rel_chunks_dkv(
                        c0_cur, cm1_cur, cp1_cur,
                        wg_id, local_c, q_col_off, r_hi, r_lo,
                        sRelTile_v, vec_atom, compute_bar,
                        thr_ld_32, tmem_wg32, t32_l,
                        rS0, rS1, rBuf, rDA0_u32, rDA1_u32, rRelOut0_v8, rRelOut1_v8,
                        ps, s_cons, pdp, dp_cons,
                    )

            ps.consumer_wait(s_cons)
            cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32, t32_l)), rS0)
            cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 32, t32_l)), rS1)
            cute.arch.fence_view_async_tmem_load()
            compute_bar.arrive_and_wait()
            with cute.arch.elect_one():
                ps.consumer_release(s_cons)
            s_cons.advance()

            pstat.consumer_wait(stat_cons)
            lse_lo = sStat[q_col_off + lane]
            lse_hi = sStat[q_col_off + Int32(32) + lane]
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                pstat.consumer_release(stat_cons)
            stat_cons.advance()

            if const_expr(do_rel):
                if const_expr(always_rel) or has_rel_cur:
                    if const_expr(self.self_attn):
                        # 1-register base + immediate stride 137 on un-XORed [128, 136] -> ZERO LICM spills!
                        qw0 = wg_id * Int32(2)
                        b0_lo = q_col_off * Int32(137) - local_c
                        if warp_in_wg != qw0:
                            base0 = b0_lo if (warp_in_wg < qw0) else (b0_lo + Int32(128))
                            for c_i in cutlass.range_constexpr(0, 32, 2):
                                b0 = sRel1d[base0 + Int32(c_i * 137)].to(Float32)
                                b1 = sRel1d[base0 + Int32((c_i + 1) * 137)].to(Float32)
                                rS0[c_i], rS0[c_i + 1] = cute.arch.fma_packed_f32x2(
                                    (b0, b1), inv_scale_2, (rS0[c_i], rS0[c_i + 1])
                                )
                        else:
                            for c_i in cutlass.range_constexpr(0, 32, 2):
                                idx0 = (b0_lo if (Int32(c_i) >= lane) else (b0_lo + Int32(128))) + Int32(
                                    c_i * 137
                                )
                                idx1 = (
                                    b0_lo if (Int32(c_i + 1) >= lane) else (b0_lo + Int32(128))
                                ) + Int32((c_i + 1) * 137)
                                b0 = sRel1d[idx0].to(Float32)
                                b1 = sRel1d[idx1].to(Float32)
                                rS0[c_i], rS0[c_i + 1] = cute.arch.fma_packed_f32x2(
                                    (b0, b1), inv_scale_2, (rS0[c_i], rS0[c_i + 1])
                                )
                        qw1 = qw0 + Int32(1)
                        b0_hi = (q_col_off + Int32(32)) * Int32(137) - local_c
                        if warp_in_wg != qw1:
                            base1 = b0_hi if (warp_in_wg < qw1) else (b0_hi + Int32(128))
                            for c_i in cutlass.range_constexpr(0, 32, 2):
                                b0 = sRel1d[base1 + Int32(c_i * 137)].to(Float32)
                                b1 = sRel1d[base1 + Int32((c_i + 1) * 137)].to(Float32)
                                rS1[c_i], rS1[c_i + 1] = cute.arch.fma_packed_f32x2(
                                    (b0, b1), inv_scale_2, (rS1[c_i], rS1[c_i + 1])
                                )
                        else:
                            for c_i in cutlass.range_constexpr(0, 32, 2):
                                idx0 = (b0_hi if (Int32(c_i) >= lane) else (b0_hi + Int32(128))) + Int32(
                                    c_i * 137
                                )
                                idx1 = (
                                    b0_hi if (Int32(c_i + 1) >= lane) else (b0_hi + Int32(128))
                                ) + Int32((c_i + 1) * 137)
                                b0 = sRel1d[idx0].to(Float32)
                                b1 = sRel1d[idx1].to(Float32)
                                rS1[c_i], rS1[c_i + 1] = cute.arch.fma_packed_f32x2(
                                    (b0, b1), inv_scale_2, (rS1[c_i], rS1[c_i + 1])
                                )
                    else:
                        for c_i in cutlass.range_constexpr(0, 32, 2):
                            q0 = q_col_off + Int32(c_i)
                            q1 = q_col_off + Int32(c_i + 1)
                            u0 = (q0 + q_off - local_c) & Int32(127)
                            u1 = (q1 + q_off - local_c) & Int32(127)
                            b0 = sRelFlat[q0, u0].to(Float32)
                            b1 = sRelFlat[q1, u1].to(Float32)
                            rS0[c_i], rS0[c_i + 1] = cute.arch.fma_packed_f32x2(
                                (b0, b1), inv_scale_2, (rS0[c_i], rS0[c_i + 1])
                            )
                        for c_i in cutlass.range_constexpr(0, 32, 2):
                            q0 = q_col_off + Int32(32 + c_i)
                            q1 = q_col_off + Int32(33 + c_i)
                            u0 = (q0 + q_off - local_c) & Int32(127)
                            u1 = (q1 + q_off - local_c) & Int32(127)
                            b0 = sRelFlat[q0, u0].to(Float32)
                            b1 = sRelFlat[q1, u1].to(Float32)
                            rS1[c_i], rS1[c_i + 1] = cute.arch.fma_packed_f32x2(
                                (b0, b1), inv_scale_2, (rS1[c_i], rS1[c_i + 1])
                            )

                    # Release sRelTile to Warp 11 IMMEDIATELY after reading sRel -> 100% hidden behind exp2!
                    prel_tile.producer_acquire(rt_p)
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        prel_tile.producer_commit(rt_p)
                    rt_p.advance()

            if const_expr(do_mask_mode == 0):
                for c_i in cutlass.range_constexpr(0, 32, 2):
                    nl0 = cute.arch.shuffle_sync(lse_lo, Int32(c_i))
                    nl1 = cute.arch.shuffle_sync(lse_lo, Int32(c_i + 1))
                    v0, v1 = cute.arch.fma_packed_f32x2(
                        (rS0[c_i], rS0[c_i + 1]), scale_log2_2, (nl0, nl1)
                    )
                    p0 = cute.math.exp2(v0, fastmath=True)
                    p1 = cute.math.exp2(v1, fastmath=True)
                    rS0[c_i] = p0
                    rS0[c_i + 1] = p1
                    rPT0_u32[c_i >> 1] = _pack_bf16x2(p0, p1)
                for c_i in cutlass.range_constexpr(0, 32, 2):
                    nl0 = cute.arch.shuffle_sync(lse_hi, Int32(c_i))
                    nl1 = cute.arch.shuffle_sync(lse_hi, Int32(c_i + 1))
                    v0, v1 = cute.arch.fma_packed_f32x2(
                        (rS1[c_i], rS1[c_i + 1]), scale_log2_2, (nl0, nl1)
                    )
                    p0 = cute.math.exp2(v0, fastmath=True)
                    p1 = cute.math.exp2(v1, fastmath=True)
                    rS1[c_i] = p0
                    rS1[c_i + 1] = p1
                    rPT1_u32[c_i >> 1] = _pack_bf16x2(p0, p1)
            elif const_expr(do_mask_mode == 2):
                # CTA-uniform interior/boundary branch for SWA (PRED_EX2: 0)
                is_int = (qt_cur >= qt_f0) and (qt_cur < qt_f1)
                if is_int:
                    for c_i in cutlass.range_constexpr(0, 32, 2):
                        nl0 = cute.arch.shuffle_sync(lse_lo, Int32(c_i))
                        nl1 = cute.arch.shuffle_sync(lse_lo, Int32(c_i + 1))
                        v0, v1 = cute.arch.fma_packed_f32x2(
                            (rS0[c_i], rS0[c_i + 1]), scale_log2_2, (nl0, nl1)
                        )
                        p0 = cute.math.exp2(v0, fastmath=True)
                        p1 = cute.math.exp2(v1, fastmath=True)
                        rS0[c_i] = p0
                        rS0[c_i + 1] = p1
                        rPT0_u32[c_i >> 1] = _pack_bf16x2(p0, p1)
                    for c_i in cutlass.range_constexpr(0, 32, 2):
                        nl0 = cute.arch.shuffle_sync(lse_hi, Int32(c_i))
                        nl1 = cute.arch.shuffle_sync(lse_hi, Int32(c_i + 1))
                        v0, v1 = cute.arch.fma_packed_f32x2(
                            (rS1[c_i], rS1[c_i + 1]), scale_log2_2, (nl0, nl1)
                        )
                        p0 = cute.math.exp2(v0, fastmath=True)
                        p1 = cute.math.exp2(v1, fastmath=True)
                        rS1[c_i] = p0
                        rS1[c_i + 1] = p1
                        rPT1_u32[c_i >> 1] = _pack_bf16x2(p0, p1)
                else:
                    q_base_wg = q_local_0 + q_col_off
                    for c_i in cutlass.range_constexpr(0, 32, 2):
                        nl0 = cute.arch.shuffle_sync(lse_lo, Int32(c_i))
                        nl1 = cute.arch.shuffle_sync(lse_lo, Int32(c_i + 1))
                        v0, v1 = cute.arch.fma_packed_f32x2(
                            (rS0[c_i], rS0[c_i + 1]), scale_log2_2, (nl0, nl1)
                        )
                        p0 = cute.math.exp2(v0, fastmath=True)
                        p1 = cute.math.exp2(v1, fastmath=True)
                        qr0 = q_base_wg + Int32(c_i)
                        qr1 = q_base_wg + Int32(c_i + 1)
                        d0 = (past + qr0) - k_local
                        d1 = (past + qr1) - k_local
                        vis0 = (qr0 < q_len) and k_valid and (d0 >= Int32(0)) and (d0 < Int32(self.window_size))
                        vis1 = (qr1 < q_len) and k_valid and (d1 >= Int32(0)) and (d1 < Int32(self.window_size))
                        p0 = p0 if vis0 else Float32(0.0)
                        p1 = p1 if vis1 else Float32(0.0)
                        rS0[c_i] = p0
                        rS0[c_i + 1] = p1
                        rPT0_u32[c_i >> 1] = _pack_bf16x2(p0, p1)
                    for c_i in cutlass.range_constexpr(0, 32, 2):
                        nl0 = cute.arch.shuffle_sync(lse_hi, Int32(c_i))
                        nl1 = cute.arch.shuffle_sync(lse_hi, Int32(c_i + 1))
                        v0, v1 = cute.arch.fma_packed_f32x2(
                            (rS1[c_i], rS1[c_i + 1]), scale_log2_2, (nl0, nl1)
                        )
                        p0 = cute.math.exp2(v0, fastmath=True)
                        p1 = cute.math.exp2(v1, fastmath=True)
                        qr0 = q_base_wg + Int32(32 + c_i)
                        qr1 = q_base_wg + Int32(33 + c_i)
                        d0 = (past + qr0) - k_local
                        d1 = (past + qr1) - k_local
                        vis0 = (qr0 < q_len) and k_valid and (d0 >= Int32(0)) and (d0 < Int32(self.window_size))
                        vis1 = (qr1 < q_len) and k_valid and (d1 >= Int32(0)) and (d1 < Int32(self.window_size))
                        p0 = p0 if vis0 else Float32(0.0)
                        p1 = p1 if vis1 else Float32(0.0)
                        rS1[c_i] = p0
                        rS1[c_i + 1] = p1
                        rPT1_u32[c_i >> 1] = _pack_bf16x2(p0, p1)
            else:
                q_base_wg = q_local_0 + q_col_off
                for c_i in cutlass.range_constexpr(0, 32, 2):
                    nl0 = cute.arch.shuffle_sync(lse_lo, Int32(c_i))
                    nl1 = cute.arch.shuffle_sync(lse_lo, Int32(c_i + 1))
                    v0, v1 = cute.arch.fma_packed_f32x2(
                        (rS0[c_i], rS0[c_i + 1]), scale_log2_2, (nl0, nl1)
                    )
                    p0 = cute.math.exp2(v0, fastmath=True)
                    p1 = cute.math.exp2(v1, fastmath=True)
                    qr0 = q_base_wg + Int32(c_i)
                    qr1 = q_base_wg + Int32(c_i + 1)
                    d0 = (past + qr0) - k_local
                    d1 = (past + qr1) - k_local
                    vis0 = (qr0 < q_len) and k_valid and (d0 >= Int32(0))
                    vis1 = (qr1 < q_len) and k_valid and (d1 >= Int32(0))
                    p0 = p0 if vis0 else Float32(0.0)
                    p1 = p1 if vis1 else Float32(0.0)
                    rS0[c_i] = p0
                    rS0[c_i + 1] = p1
                    rPT0_u32[c_i >> 1] = _pack_bf16x2(p0, p1)
                for c_i in cutlass.range_constexpr(0, 32, 2):
                    nl0 = cute.arch.shuffle_sync(lse_hi, Int32(c_i))
                    nl1 = cute.arch.shuffle_sync(lse_hi, Int32(c_i + 1))
                    v0, v1 = cute.arch.fma_packed_f32x2(
                        (rS1[c_i], rS1[c_i + 1]), scale_log2_2, (nl0, nl1)
                    )
                    p0 = cute.math.exp2(v0, fastmath=True)
                    p1 = cute.math.exp2(v1, fastmath=True)
                    qr0 = q_base_wg + Int32(32 + c_i)
                    qr1 = q_base_wg + Int32(33 + c_i)
                    d0 = (past + qr0) - k_local
                    d1 = (past + qr1) - k_local
                    vis0 = (qr0 < q_len) and k_valid and (d0 >= Int32(0))
                    vis1 = (qr1 < q_len) and k_valid and (d1 >= Int32(0))
                    p0 = p0 if vis0 else Float32(0.0)
                    p1 = p1 if vis1 else Float32(0.0)
                    rS1[c_i] = p0
                    rS1[c_i + 1] = p1
                    rPT1_u32[c_i >> 1] = _pack_bf16x2(p0, p1)

            pp.producer_acquire(p_prod)
            cute.copy(thr_st_16, rPT0_f32, thr_st_16.partition_D(cute.make_tensor(tmem_wg16, t16_l)))
            cute.copy(thr_st_16, rPT1_f32, thr_st_16.partition_D(cute.make_tensor(tmem_wg16 + 16, t16_l)))
            cute.arch.fence_view_async_tmem_store()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                pp.producer_commit(p_prod)
            p_prod.advance()

            pdp.consumer_wait(dp_cons)
            cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 128, t32_l)), rBuf)
            cute.arch.fence_view_async_tmem_load()
            pstat.consumer_wait(stat_cons)
            del_lo = sStat[q_col_off + lane]
            del_hi = sStat[q_col_off + Int32(32) + lane]
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                pstat.consumer_release(stat_cons)
            stat_cons.advance()
            for c_i in cutlass.range_constexpr(0, 32, 2):
                dl0 = cute.arch.shuffle_sync(del_lo, Int32(c_i))
                dl1 = cute.arch.shuffle_sync(del_lo, Int32(c_i + 1))
                sub0, sub1 = cute.arch.sub_packed_f32x2((rBuf[c_i], rBuf[c_i + 1]), (dl0, dl1))
                da0, da1 = cute.arch.mul_packed_f32x2((rS0[c_i], rS0[c_i + 1]), (sub0, sub1))
                rDA0_u32[c_i >> 1] = _pack_bf16x2(da0, da1)

            cute.copy(thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 160, t32_l)), rBuf)
            cute.arch.fence_view_async_tmem_load()
            compute_bar.arrive_and_wait()
            with cute.arch.elect_one():
                pdp.consumer_release(dp_cons)
            dp_cons.advance()
            for c_i in cutlass.range_constexpr(0, 32, 2):
                dl0 = cute.arch.shuffle_sync(del_hi, Int32(c_i))
                dl1 = cute.arch.shuffle_sync(del_hi, Int32(c_i + 1))
                sub0, sub1 = cute.arch.sub_packed_f32x2((rBuf[c_i], rBuf[c_i + 1]), (dl0, dl1))
                da0, da1 = cute.arch.mul_packed_f32x2((rS1[c_i], rS1[c_i + 1]), (sub0, sub1))
                rDA1_u32[c_i >> 1] = _pack_bf16x2(da0, da1)

            pda.producer_acquire(da_prod)
            cute.copy(thr_st_16, rDA0_f32, thr_st_16.partition_D(cute.make_tensor(tmem_wg16 + 128, t16_l)))
            cute.copy(thr_st_16, rDA1_f32, thr_st_16.partition_D(cute.make_tensor(tmem_wg16 + 144, t16_l)))
            cute.arch.fence_view_async_tmem_store()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                pda.producer_commit(da_prod)
            da_prod.advance()

            return s_cons, p_prod, dp_cons, da_prod, stat_cons, rt_p

        @cute.jit
        def _st_step(
            self,
            qt_tile: Int32,
            q_len: Int32,
            lane: Int32,
            mma_st,
            tST,
            tSrK,
            tSrQ,
            sK,
            sQ_st,
            sQ_flat,
            pq,
            sqc_st,
            ps,
            ssp,
        ):
            pq.consumer_wait(sqc_st)
            q_slot = sqc_st.index
            q_base = qt_tile * Int32(_BWD_TILE_N)
            if q_base + Int32(_BWD_TILE_N) > q_len:
                valid_q = q_len - q_base
                if valid_q < Int32(0):
                    valid_q = Int32(0)
                for q_off in cutlass.range(valid_q, _BWD_TILE_N, unroll=1):
                    for d_i in cutlass.range_constexpr(4):
                        d = lane + d_i * Int32(32)
                        sQ_flat[d & Int32(63), q_off, d >> Int32(6), q_slot] = BFloat16(0.0)
                cute.arch.sync_warp()
                cute.arch.fence_proxy("async.shared", space="cta")
            ps.producer_acquire(ssp)
            fbh.gemm_ptx_w_idx(
                mma_st,
                tST,
                tSrK,
                tSrQ,
                sA=sK,
                sB=sQ_st,
                A_idx=0,
                B_idx=q_slot,
                zero_init=True,
                cta_group=1,
            )
            ps.producer_commit(ssp)
            ssp.advance()
            sqc_st.advance()
            return sqc_st, ssp

        @cute.jit
        def _dpt_step(
            self,
            qt_tile: Int32,
            q_len: Int32,
            lane: Int32,
            mma_st,
            tDPT,
            tSrV,
            tSrDO,
            sV,
            sDO_st,
            sDO_flat,
            pdo,
            sdoc_st,
            pdp,
            sdpp,
        ):
            pdo.consumer_wait(sdoc_st)
            do_slot = sdoc_st.index
            q_base = qt_tile * Int32(_BWD_TILE_N)
            if q_base + Int32(_BWD_TILE_N) > q_len:
                valid_q = q_len - q_base
                if valid_q < Int32(0):
                    valid_q = Int32(0)
                for q_off in cutlass.range(valid_q, _BWD_TILE_N, unroll=1):
                    for d_i in cutlass.range_constexpr(4):
                        d = lane + d_i * Int32(32)
                        sDO_flat[d & Int32(63), q_off, d >> Int32(6), do_slot] = BFloat16(0.0)
                cute.arch.sync_warp()
                cute.arch.fence_proxy("async.shared", space="cta")
            pdp.producer_acquire(sdpp)
            fbh.gemm_ptx_w_idx(
                mma_st,
                tDPT,
                tSrV,
                tSrDO,
                sA=sV,
                sB=sDO_st,
                A_idx=0,
                B_idx=do_slot,
                zero_init=True,
                cta_group=1,
            )
            pdp.producer_commit(sdpp)
            sdpp.advance()
            sdoc_st.advance()
            return sdoc_st, sdpp

        @cute.kernel
        def kernel(
            self,
            mK,
            mV,
            mQ,
            mDO,
            mR_raw,
            mRelProj,
            mDelta,
            mLseTot,
            mDK,
            mDV,
            mCuQ,
            mCuK,
            tma_K,
            tma_V,
            tma_Q,
            tma_DO,
            mma_st,
            mma_dkv,
            mma_rel,
            sK_layout,
            sV_layout,
            sQ_st_layout,
            sQ_dk_layout,
            sDO_st_layout,
            sDO_dv_layout,
            tA_layout,
            sR_a_l,
            sP_b1_l,
            tx_k: cutlass.Constexpr[int],
            tx_v: cutlass.Constexpr[int],
            tx_q: cutlass.Constexpr[int],
            tx_do: cutlass.Constexpr[int],
            softmax_scale: Float32,
            inv_scale: Float32,
            scale_log2: Float32,
            GQA: Int32,
            num_n_blocks: Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bx, kv_h, _ = cute.arch.block_idx()
            b = bx // num_n_blocks
            n_block = bx - b * num_n_blocks
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

            smem = utils.SmemAllocator()
            storage = smem.allocate(self.ss)
            sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
            sV = storage.sV.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
            sQ_st = storage.sQ.get_tensor(sQ_st_layout.outer, swizzle=sQ_st_layout.inner)
            sQ_dk = storage.sQ.get_tensor(sQ_dk_layout.outer, swizzle=sQ_dk_layout.inner)
            sDO_st = storage.sDO.get_tensor(sDO_st_layout.outer, swizzle=sDO_st_layout.inner)
            sDO_dv = storage.sDO.get_tensor(sDO_dv_layout.outer, swizzle=sDO_dv_layout.inner)
            sQ_flat = storage.sQ.get_tensor(
                cute.make_layout((64, _BWD_TILE_N, 2, self.q_stages), stride=(1, 64, 8192, 16384)),
                swizzle=sQ_st_layout.inner,
            )
            sDO_flat = storage.sDO.get_tensor(
                cute.make_layout((64, _BWD_TILE_N, 2, self.do_stages), stride=(1, 64, 8192, 16384)),
                swizzle=sDO_st_layout.inner,
            )
            sStat = storage.sStat.get_tensor(cute.make_layout((_BWD_TILE_N,), stride=(1,)))

            sRel_ptr = storage.sRel.data_ptr()
            sR_ptr_swz = cute.recast_ptr(sRel_ptr, sR_a_l.inner, dtype=BFloat16)
            sP0_ptr_swz = cute.recast_ptr(sRel_ptr + 2048, sP_b1_l.inner, dtype=BFloat16)
            sP1_ptr_swz = cute.recast_ptr(sRel_ptr + 4096, sP_b1_l.inner, dtype=BFloat16)
            sP2_ptr_swz = cute.recast_ptr(sRel_ptr + 6144, sP_b1_l.inner, dtype=BFloat16)
            sR_a = cute.make_tensor(sR_ptr_swz, sR_a_l.outer)
            sP0_b = cute.make_tensor(sP0_ptr_swz, sP_b1_l.outer)
            sP1_b = cute.make_tensor(sP1_ptr_swz, sP_b1_l.outer)
            sP2_b = cute.make_tensor(sP2_ptr_swz, sP_b1_l.outer)
            sR_flat = cute.make_tensor(sR_ptr_swz, cute.make_layout((128, 2, 8), stride=(16, 8, 1)))
            sP0_flat = cute.make_tensor(
                sP0_ptr_swz, cute.make_layout((16, 2, 8, 8), stride=(64, 1024, 8, 1))
            )
            sP1_flat = cute.make_tensor(
                sP1_ptr_swz, cute.make_layout((16, 2, 8, 8), stride=(64, 1024, 8, 1))
            )
            sP2_flat = cute.make_tensor(
                sP2_ptr_swz, cute.make_layout((16, 2, 8, 8), stride=(64, 1024, 8, 1))
            )
            sRelTile_v = storage.sRel.get_tensor(
                cute.make_layout((_BWD_TILE_M, 17, 8), stride=(136, 8, 1))
            )
            sRelFlat = storage.sRel.get_tensor(
                cute.make_layout((_BWD_TILE_M, 136), stride=(136, 1))
            )
            sRel1d = storage.sRel.get_tensor(
                cute.make_layout((_BWD_TILE_M * 136,), stride=(1,))
            )

            sEpiV_v = storage.sQ.get_tensor(cute.make_layout((_BWD_TILE_M, 16, 8), stride=(128, 8, 1)))
            sEpiK_v = storage.sDO.get_tensor(cute.make_layout((_BWD_TILE_M, 16, 8), stride=(128, 8, 1)))

            mR_v = cute.make_tensor(
                mR_raw.iterator,
                cute.make_layout(
                    (mR_raw.shape[0], mR_raw.shape[1], 2, 8),
                    stride=(mR_raw.stride[0], mR_raw.stride[1], 8, 1),
                ),
            )
            mRelProj_v = cute.make_tensor(
                mRelProj.iterator,
                cute.make_layout((16, 128, 8), stride=(mRelProj.stride[0], 8, 1)),
            )
            mDK_v = cute.make_tensor(
                mDK.iterator,
                cute.make_layout(
                    (mDK.shape[0], mDK.shape[1], 16, 8),
                    stride=(mDK.stride[0], mDK.stride[1], 8, 1),
                ),
            )
            mDV_v = cute.make_tensor(
                mDV.iterator,
                cute.make_layout(
                    (mDV.shape[0], mDV.shape[1], 16, 8),
                    stride=(mDV.stride[0], mDV.stride[1], 8, 1),
                ),
            )

            cv = cute.make_layout((1, 1, 1, 1))
            t1 = pipeline.CooperativeGroup(pipeline.Agent.Thread)
            tw8 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 8)
            tw32 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 32)
            pk = pipeline.PipelineTmaUmma.create(
                num_stages=1,
                producer_group=t1,
                consumer_group=t1,
                tx_count=tx_k,
                barrier_storage=storage.mk.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            pv = pipeline.PipelineTmaUmma.create(
                num_stages=1,
                producer_group=t1,
                consumer_group=t1,
                tx_count=tx_v,
                barrier_storage=storage.mv.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            pq = pipeline.PipelineTmaUmma.create(
                num_stages=self.q_stages,
                producer_group=t1,
                consumer_group=t1,
                tx_count=tx_q,
                barrier_storage=storage.mq.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            pdo = pipeline.PipelineTmaUmma.create(
                num_stages=self.do_stages,
                producer_group=t1,
                consumer_group=t1,
                tx_count=tx_do,
                barrier_storage=storage.mdo.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            ps = pipeline.PipelineUmmaAsync.create(
                num_stages=1,
                producer_group=t1,
                consumer_group=tw8,
                barrier_storage=storage.ms.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            pp = pipeline.PipelineAsyncUmma.create(
                num_stages=1,
                producer_group=tw8,
                consumer_group=t1,
                barrier_storage=storage.mp.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            pdp = pipeline.PipelineUmmaAsync.create(
                num_stages=1,
                producer_group=t1,
                consumer_group=tw8,
                barrier_storage=storage.mdp.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            pda = pipeline.PipelineAsyncUmma.create(
                num_stages=1,
                producer_group=tw8,
                consumer_group=t1,
                barrier_storage=storage.mda.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            pdkv = pipeline.PipelineUmmaAsync.create(
                num_stages=1,
                producer_group=t1,
                consumer_group=tw8,
                barrier_storage=storage.mdkv.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            pstat = pipeline.PipelineAsync.create(
                num_stages=1,
                producer_group=tw32,
                consumer_group=tw8,
                barrier_storage=storage.mstat.data_ptr(),
                defer_sync=True,
            )
            prel_in = pipeline.PipelineAsyncUmma.create(
                num_stages=1,
                producer_group=tw32,
                consumer_group=t1,
                barrier_storage=storage.mrel_in.data_ptr(),
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            prel_tile = pipeline.PipelineAsync.create(
                num_stages=1,
                producer_group=tw8,
                consumer_group=tw32,
                barrier_storage=storage.mrel_tile.data_ptr(),
                defer_sync=True,
            )
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()

            tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=288)
            tm = utils.TmemAllocator(
                storage.ta.data_ptr(),
                barrier_for_retrieve=tmem_bar,
                allocator_warp_id=8,
            )
            tm.allocate(512)
            if warp_idx < Int32(9):
                tm.wait_for_alloc()
            tmem_ptr = tm.retrieve_ptr(Float32)

            thr_st = mma_st.get_slice(0)
            thr_dkv = mma_dkv.get_slice(0)
            thr_rel = mma_rel.get_slice(0)
            tST_l = thr_st.make_fragment_C(thr_st.partition_shape_C((_BWD_TILE_M, _BWD_TILE_N))).layout
            tDKV_l = thr_dkv.make_fragment_C(thr_dkv.partition_shape_C((_BWD_TILE_M, _HEAD_DIM))).layout
            tRel_l = thr_rel.make_fragment_C(thr_rel.partition_shape_C((_BWD_TILE_M, _BWD_TILE_N))).layout

            tST = cute.make_tensor(tmem_ptr, tST_l)
            tRel = cute.make_tensor(tmem_ptr, tRel_l)
            tDPT = cute.make_tensor(tmem_ptr + 128, tST_l)
            tRelDP = cute.make_tensor(tmem_ptr + 128, tRel_l)
            tA_all = cute.make_tensor(cute.recast_ptr(tmem_ptr, dtype=BFloat16), tA_layout.outer)
            tAr_all = thr_dkv.make_fragment_A(tA_all)
            tVrPT = tAr_all[None, None, None, 0]
            tKrDAT = tAr_all[None, None, None, 2]
            tDV = cute.make_tensor(tmem_ptr + 256, tDKV_l)
            tDK = cute.make_tensor(tmem_ptr + 384, tDKV_l)

            tSrK = thr_st.make_fragment_A(sK)
            tSrV = thr_st.make_fragment_A(sV)
            tSrQ = thr_st.make_fragment_B(sQ_st)
            tSrDO = thr_st.make_fragment_B(sDO_st)
            tVrDO = thr_dkv.make_fragment_B(sDO_dv)
            tKrQ = thr_dkv.make_fragment_B(sQ_dk)
            tR_a = thr_rel.make_fragment_A(sR_a)
            tP0_b = thr_rel.make_fragment_B(sP0_b)
            tP1_b = thr_rel.make_fragment_B(sP1_b)
            tP2_b = thr_rel.make_fragment_B(sP2_b)

            kv_start = mCuK[b]
            kv_end = mCuK[b + Int32(1)]
            seqlen_k = kv_end - kv_start
            if const_expr(self.self_attn):
                q_start = kv_start
                q_len = seqlen_k
                past = Int32(0)
                q_off = Int32(0)
            else:
                q_start = mCuQ[b]
                q_end = mCuQ[b + Int32(1)]
                q_len = q_end - q_start
                past = seqlen_k - q_len
                q_off = past & Int32(127)

            k_local_0 = n_block * Int32(_BWD_TILE_M)
            has_k = k_local_0 < seqlen_k
            k_end_valid = k_local_0 + Int32(_BWD_TILE_M)
            k_end_valid = k_end_valid if k_end_valid < seqlen_k else seqlen_k

            has_q = has_k and (q_len > Int32(0))
            q_min = k_local_0 - past
            q_min = q_min if q_min > Int32(0) else Int32(0)
            if const_expr(self.is_local):
                q_max_w = k_end_valid - Int32(1) + Int32(self.window_size) - past
                q_max = q_len if q_len < q_max_w else q_max_w
            else:
                q_max = q_len
            qt_start = (q_min >> Int32(7)) if has_q else Int32(0)
            qt_stop = (
                ((q_max + Int32(127)) >> Int32(7)) if (has_q and q_max > q_min) else qt_start
            )
            n_qt = qt_stop - qt_start
            total_steps = GQA * n_qt
            k_full_cta = (k_local_0 + Int32(_BWD_TILE_M)) <= seqlen_k
            q_full_tiles = q_len >> Int32(7)
            if const_expr(not self.is_local):
                num_f = k_local_0 + Int32(self.rel_extent + 128) - past
                qt_f0 = ((num_f + Int32(127)) >> Int32(7)) if (num_f > Int32(0)) else Int32(0)
                if qt_f0 < qt_start:
                    qt_f0 = qt_start
                if qt_f0 > qt_stop:
                    qt_f0 = qt_stop
                qt_hi_cap = q_full_tiles if q_full_tiles < qt_stop else qt_stop
                qt_f1 = qt_hi_cap if k_full_cta else qt_f0
                if qt_f1 < qt_f0:
                    qt_f1 = qt_f0
            else:
                num_lo = k_local_0 + Int32(127) - past
                qt_f0 = ((num_lo + Int32(127)) >> Int32(7)) if (num_lo > Int32(0)) else Int32(0)
                if qt_f0 < qt_start:
                    qt_f0 = qt_start
                if qt_f0 > qt_stop:
                    qt_f0 = qt_stop
                num_hi = k_local_0 + Int32(self.window_size - 128) - past
                qt_f1 = (
                    ((num_hi >> Int32(7)) + Int32(1))
                    if (k_full_cta and (num_hi >= Int32(0)))
                    else qt_f0
                )
                qt_hi_cap = q_full_tiles if q_full_tiles < qt_stop else qt_stop
                if qt_f1 > qt_hi_cap:
                    qt_f1 = qt_hi_cap
                if qt_f1 < qt_f0:
                    qt_f1 = qt_f0
            always_rel_swa = self.is_local and self.self_attn and (self.window_size == self.rel_extent)
            cp_q = Int64(_EVICT_FIRST if self.evict_q else _EVICT_NORMAL)
            vec_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
            cp_atom = cute.make_copy_atom(
                cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.ALWAYS),
                BFloat16,
                num_bits_per_copy=128,
            )

            if warp_idx < Int32(8):
                wg_id = cute.arch.make_warp_uniform(warp_idx >> Int32(2))
                warp_in_wg = cute.arch.make_warp_uniform(warp_idx & Int32(3))
                local_c = tidx & Int32(127)
                lane = tidx & Int32(31)
                q_col_off = cute.arch.make_warp_uniform(wg_id * Int32(_BWD_HALF_N))
                k_local = k_local_0 + local_c
                k_valid = k_local < seqlen_k
                k_tok_i64 = Int64(kv_start + k_local) if k_valid else Int64(0)
                kvh_i64 = Int64(kv_h)
                r_hi = Int32(0) if const_expr(self.self_attn) else ((local_c + q_off) >> Int32(7))
                r_lo = local_c if const_expr(self.self_attn) else ((local_c + q_off) & Int32(127))

                if total_steps > Int32(0):
                    compute_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=256)
                    scale_log2_2 = (scale_log2, scale_log2)
                    inv_scale_2 = (inv_scale, inv_scale)

                    tmem_wg32 = tmem_ptr + cute.arch.make_warp_uniform(wg_id * Int32(64))
                    tmem_wg16 = tmem_ptr + cute.arch.make_warp_uniform(wg_id * Int32(32))
                    tST_sub = tST[(None, None), 0, 0]
                    t32_l = cute.composition(tST_sub.layout, cute.make_layout((_BWD_TILE_M, 32)))
                    ld_atom_32 = cute.make_copy_atom(
                        tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32
                    )
                    thr_ld_32 = tcgen05.make_tmem_copy(
                        ld_atom_32, cute.make_tensor(tST_sub.iterator, t32_l)
                    ).get_slice(local_c)
                    tSc32 = cute.composition(
                        thr_st.partition_C(cute.make_identity_tensor((_BWD_TILE_M, _BWD_TILE_N)))[
                            (None, None), 0, 0
                        ],
                        cute.make_layout((_BWD_TILE_M, 32)),
                    )
                    c32_shape = thr_ld_32.partition_D(tSc32).shape

                    t16_l = cute.composition(tST_sub.layout, cute.make_layout((_BWD_TILE_M, 16)))
                    st_atom_16 = cute.make_copy_atom(
                        tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(16)), Float32
                    )
                    thr_st_16 = tcgen05.make_tmem_copy(
                        st_atom_16, cute.make_tensor(tST_sub.iterator, t16_l)
                    ).get_slice(local_c)
                    p16_shape = thr_st_16.partition_S(
                        cute.make_identity_tensor((_BWD_TILE_M, 16))
                    ).shape

                    tDV_sub = tDV[(None, None), 0, 0]
                    tDKV32_l = cute.composition(tDV_sub.layout, cute.make_layout((_BWD_TILE_M, 32)))

                    rS0 = cute.make_rmem_tensor(c32_shape, Float32)
                    rS1 = cute.make_rmem_tensor(c32_shape, Float32)
                    rBuf = cute.make_rmem_tensor(c32_shape, Float32)
                    rPT0_f32 = cute.make_tensor(rBuf.iterator, p16_shape)
                    rPT1_f32 = cute.make_tensor(rBuf.iterator + 16, p16_shape)
                    rPT0_u32 = cute.make_tensor(cute.recast_ptr(rBuf.iterator, dtype=Uint32), (16,))
                    rPT1_u32 = cute.make_tensor(
                        cute.recast_ptr(rBuf.iterator + 16, dtype=Uint32), (16,)
                    )
                    rDA0_f32 = cute.make_tensor(rS0.iterator, p16_shape)
                    rDA1_f32 = cute.make_tensor(rS1.iterator, p16_shape)
                    rDA0_u32 = cute.make_tensor(cute.recast_ptr(rS0.iterator, dtype=Uint32), (16,))
                    rDA1_u32 = cute.make_tensor(cute.recast_ptr(rS1.iterator, dtype=Uint32), (16,))
                    rRelOut0_v8 = cute.make_tensor(
                        cute.recast_ptr(rS0.iterator, dtype=BFloat16),
                        cute.make_layout((4, 8), stride=(8, 1)),
                    )
                    rRelOut1_v8 = cute.make_tensor(
                        cute.recast_ptr(rS1.iterator, dtype=BFloat16),
                        cute.make_layout((4, 8), stride=(8, 1)),
                    )
                    rOut0_v8 = cute.make_tensor(
                        cute.recast_ptr(rBuf.iterator, dtype=BFloat16),
                        cute.make_layout((4, 8), stride=(8, 1)),
                    )
                    rOut1_v8 = cute.make_tensor(
                        cute.recast_ptr(rBuf.iterator + 16, dtype=BFloat16),
                        cute.make_layout((4, 8), stride=(8, 1)),
                    )
                    rEpi8 = cute.make_rmem_tensor((8,), BFloat16)

                    s_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    p_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    dp_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    da_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    dkv_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    stat_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    rt_p = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)

                    for _g_cur in cutlass.range(0, GQA, unroll=1):
                        if const_expr(not self.is_local):
                            for qt_cur in cutlass.range(qt_start, qt_f0, unroll=1):
                                s_cons, p_prod, dp_cons, da_prod, stat_cons, rt_p = (
                                    self._dkv_otf_tile_compute(
                                        True, 1, False, qt_cur, qt_f0, qt_f1,
                                        q_len, past, q_off, k_local_0, k_local, k_valid,
                                        wg_id, warp_in_wg, local_c, q_col_off, r_hi, r_lo, lane,
                                        scale_log2_2, inv_scale_2, sRelTile_v, sRelFlat, sRel1d, sStat,
                                        vec_atom, compute_bar, thr_ld_32, thr_st_16,
                                        tmem_wg32, tmem_wg16, t32_l, t16_l,
                                        rS0, rS1, rBuf, rPT0_f32, rPT1_f32, rPT0_u32, rPT1_u32,
                                        rDA0_f32, rDA1_f32, rDA0_u32, rDA1_u32, rRelOut0_v8, rRelOut1_v8,
                                        ps, s_cons, pp, p_prod, pdp, dp_cons, pda, da_prod,
                                        pstat, stat_cons, prel_tile, rt_p,
                                    )
                                )
                            for qt_cur in cutlass.range(qt_f0, qt_f1, unroll=1):
                                s_cons, p_prod, dp_cons, da_prod, stat_cons, rt_p = (
                                    self._dkv_otf_tile_compute(
                                        False, 0, False, qt_cur, qt_f0, qt_f1,
                                        q_len, past, q_off, k_local_0, k_local, k_valid,
                                        wg_id, warp_in_wg, local_c, q_col_off, r_hi, r_lo, lane,
                                        scale_log2_2, inv_scale_2, sRelTile_v, sRelFlat, sRel1d, sStat,
                                        vec_atom, compute_bar, thr_ld_32, thr_st_16,
                                        tmem_wg32, tmem_wg16, t32_l, t16_l,
                                        rS0, rS1, rBuf, rPT0_f32, rPT1_f32, rPT0_u32, rPT1_u32,
                                        rDA0_f32, rDA1_f32, rDA0_u32, rDA1_u32, rRelOut0_v8, rRelOut1_v8,
                                        ps, s_cons, pp, p_prod, pdp, dp_cons, pda, da_prod,
                                        pstat, stat_cons, prel_tile, rt_p,
                                    )
                                )
                            for qt_cur in cutlass.range(qt_f1, qt_stop, unroll=1):
                                s_cons, p_prod, dp_cons, da_prod, stat_cons, rt_p = (
                                    self._dkv_otf_tile_compute(
                                        False, 1, False, qt_cur, qt_f0, qt_f1,
                                        q_len, past, q_off, k_local_0, k_local, k_valid,
                                        wg_id, warp_in_wg, local_c, q_col_off, r_hi, r_lo, lane,
                                        scale_log2_2, inv_scale_2, sRelTile_v, sRelFlat, sRel1d, sStat,
                                        vec_atom, compute_bar, thr_ld_32, thr_st_16,
                                        tmem_wg32, tmem_wg16, t32_l, t16_l,
                                        rS0, rS1, rBuf, rPT0_f32, rPT1_f32, rPT0_u32, rPT1_u32,
                                        rDA0_f32, rDA1_f32, rDA0_u32, rDA1_u32, rRelOut0_v8, rRelOut1_v8,
                                        ps, s_cons, pp, p_prod, pdp, dp_cons, pda, da_prod,
                                        pstat, stat_cons, prel_tile, rt_p,
                                    )
                                )
                        else:
                            for qt_cur in cutlass.range(qt_start, qt_stop, unroll=1):
                                s_cons, p_prod, dp_cons, da_prod, stat_cons, rt_p = (
                                    self._dkv_otf_tile_compute(
                                        True, 2, always_rel_swa, qt_cur, qt_f0, qt_f1,
                                        q_len, past, q_off, k_local_0, k_local, k_valid,
                                        wg_id, warp_in_wg, local_c, q_col_off, r_hi, r_lo, lane,
                                        scale_log2_2, inv_scale_2, sRelTile_v, sRelFlat, sRel1d, sStat,
                                        vec_atom, compute_bar, thr_ld_32, thr_st_16,
                                        tmem_wg32, tmem_wg16, t32_l, t16_l,
                                        rS0, rS1, rBuf, rPT0_f32, rPT1_f32, rPT0_u32, rPT1_u32,
                                        rDA0_f32, rDA1_f32, rDA0_u32, rDA1_u32, rRelOut0_v8, rRelOut1_v8,
                                        ps, s_cons, pp, p_prod, pdp, dp_cons, pda, da_prod,
                                        pstat, stat_cons, prel_tile, rt_p,
                                    )
                                )

                    scale_2 = (softmax_scale, softmax_scale)
                    swz = local_c & Int32(7)
                    c_base_epi = wg_id * Int32(8)
                    pdkv.consumer_wait(dkv_cons)

                    cute.copy(
                        thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 256, tDKV32_l)), rS0
                    )
                    cute.copy(
                        thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 288, tDKV32_l)), rS1
                    )
                    cute.arch.fence_view_async_tmem_load()
                    for c_i in cutlass.range_constexpr(0, 32, 2):
                        rPT0_u32[c_i >> 1] = _pack_bf16x2(rS0[c_i], rS0[c_i + 1])
                    for c_i in cutlass.range_constexpr(0, 32, 2):
                        rPT1_u32[c_i >> 1] = _pack_bf16x2(rS1[c_i], rS1[c_i + 1])
                    for g in cutlass.range_constexpr(4):
                        cute.copy(
                            vec_atom,
                            rOut0_v8[g, None],
                            sEpiV_v[local_c, (c_base_epi + Int32(g)) ^ swz, None],
                        )
                        cute.copy(
                            vec_atom,
                            rOut1_v8[g, None],
                            sEpiV_v[local_c, (c_base_epi + Int32(4 + g)) ^ swz, None],
                        )

                    cute.copy(
                        thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 384, tDKV32_l)), rS0
                    )
                    cute.copy(
                        thr_ld_32, thr_ld_32.partition_S(cute.make_tensor(tmem_wg32 + 416, tDKV32_l)), rS1
                    )
                    cute.arch.fence_view_async_tmem_load()
                    for c_i in cutlass.range_constexpr(0, 32, 2):
                        v0, v1 = cute.arch.mul_packed_f32x2((rS0[c_i], rS0[c_i + 1]), scale_2)
                        rPT0_u32[c_i >> 1] = _pack_bf16x2(v0, v1)
                    for c_i in cutlass.range_constexpr(0, 32, 2):
                        v0, v1 = cute.arch.mul_packed_f32x2((rS1[c_i], rS1[c_i + 1]), scale_2)
                        rPT1_u32[c_i >> 1] = _pack_bf16x2(v0, v1)
                    for g in cutlass.range_constexpr(4):
                        cute.copy(
                            vec_atom,
                            rOut0_v8[g, None],
                            sEpiK_v[local_c, (c_base_epi + Int32(g)) ^ swz, None],
                        )
                        cute.copy(
                            vec_atom,
                            rOut1_v8[g, None],
                            sEpiK_v[local_c, (c_base_epi + Int32(4 + g)) ^ swz, None],
                        )
                    compute_bar.arrive_and_wait()

                    r_sub_e = lane >> Int32(4)
                    c_sub_e = lane & Int32(15)
                    m_epi_base = warp_idx * Int32(16)
                    for r_off in cutlass.range_constexpr(0, 16, 2):
                        m_r = m_epi_base + Int32(r_off) + r_sub_e
                        k_r = k_local_0 + m_r
                        if k_r < seqlen_k:
                            kt_u = Int64(kv_start + k_r)
                            sc = c_sub_e ^ (m_r & Int32(7))
                            cute.copy(vec_atom, sEpiV_v[m_r, sc, None], rEpi8)
                            cute.copy(vec_atom, rEpi8, mDV_v[kt_u, kvh_i64, c_sub_e, None])
                            cute.copy(vec_atom, sEpiK_v[m_r, sc, None], rEpi8)
                            cute.copy(vec_atom, rEpi8, mDK_v[kt_u, kvh_i64, c_sub_e, None])
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        pdkv.consumer_release(dkv_cons)
                    dkv_cons.advance()
                elif has_k and k_valid and (wg_id == Int32(0)):
                    rZ = cute.make_rmem_tensor((8,), BFloat16)
                    rZ_u = cute.make_tensor(cute.recast_ptr(rZ.iterator, dtype=Uint32), (4,))
                    rZ_u[0] = Uint32(0)
                    rZ_u[1] = Uint32(0)
                    rZ_u[2] = Uint32(0)
                    rZ_u[3] = Uint32(0)
                    for c_i in cutlass.range_constexpr(16):
                        cute.copy(vec_atom, rZ, mDK_v[k_tok_i64, kvh_i64, Int32(c_i), None])
                        cute.copy(vec_atom, rZ, mDV_v[k_tok_i64, kvh_i64, Int32(c_i), None])

            elif warp_idx == Int32(8):
                if total_steps > Int32(0):
                    lane = tidx & Int32(31)
                    tmem_base_i32 = tmem_ptr.toint()
                    skc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    svc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    sqc_st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.q_stages)
                    sqc_dk = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.q_stages)
                    sdoc_st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.do_stages)
                    sdoc_dv = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.do_stages)
                    ssp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    p_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    sdpp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    da_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    dkvp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    rel_in_c = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

                    pk.consumer_wait(skc)
                    pv.consumer_wait(svc)
                    pdkv.producer_acquire(dkvp)

                    if const_expr(not self.is_local):
                        # Full: split Phase 1 (<=9 rel tiles) vs Phase 2 (96.5% pure Wave-1 Mat, 0 spills!)
                        for g_cur in cutlass.range(0, GQA, unroll=1):
                            if qt_start < qt_f0:
                                c_mid_0 = (past + qt_start * Int32(_BWD_TILE_N) - k_local_0) >> Int32(7)
                                c0_0, cm1_0, cp1_0, has_rel_0 = _otf_rel_chunk_flags(c_mid_0, q_off)
                                if has_rel_0:
                                    prel_in.consumer_wait(rel_in_c)
                                    if c0_0:
                                        ps.producer_acquire(ssp)
                                        fbh.gemm(
                                            mma_rel, tRel, tR_a[None, None, None, 0], tP0_b[None, None, None, 0], zero_init=True
                                        )
                                        ps.producer_commit(ssp)
                                        ssp.advance()
                                        if cm1_0:
                                            pdp.producer_acquire(sdpp)
                                            fbh.gemm(
                                                mma_rel, tRelDP, tR_a[None, None, None, 0], tP1_b[None, None, None, 0], zero_init=True
                                            )
                                            pdp.producer_commit(sdpp)
                                            sdpp.advance()
                                            if const_expr(not self.self_attn):
                                                if cp1_0:
                                                    ps.producer_acquire(ssp)
                                                    fbh.gemm(
                                                        mma_rel, tRel, tR_a[None, None, None, 0], tP2_b[None, None, None, 0], zero_init=True
                                                    )
                                                    ps.producer_commit(ssp)
                                                    ssp.advance()
                                        elif const_expr(not self.self_attn):
                                            if cp1_0:
                                                pdp.producer_acquire(sdpp)
                                                fbh.gemm(
                                                    mma_rel, tRelDP, tR_a[None, None, None, 0], tP2_b[None, None, None, 0], zero_init=True
                                                )
                                                pdp.producer_commit(sdpp)
                                                sdpp.advance()
                                    elif cm1_0:
                                        ps.producer_acquire(ssp)
                                        fbh.gemm(
                                            mma_rel, tRel, tR_a[None, None, None, 0], tP1_b[None, None, None, 0], zero_init=True
                                        )
                                        ps.producer_commit(ssp)
                                        ssp.advance()
                                        if const_expr(not self.self_attn):
                                            if cp1_0:
                                                pdp.producer_acquire(sdpp)
                                                fbh.gemm(
                                                    mma_rel, tRelDP, tR_a[None, None, None, 0], tP2_b[None, None, None, 0], zero_init=True
                                                )
                                                pdp.producer_commit(sdpp)
                                                sdpp.advance()
                                    elif const_expr(not self.self_attn):
                                        if cp1_0:
                                            ps.producer_acquire(ssp)
                                            fbh.gemm(
                                                mma_rel, tRel, tR_a[None, None, None, 0], tP2_b[None, None, None, 0], zero_init=True
                                            )
                                            ps.producer_commit(ssp)
                                            ssp.advance()
                                    prel_in.consumer_release(rel_in_c)
                                    rel_in_c.advance()

                            sqc_st, ssp = self._st_step(
                                qt_start, q_len, lane, mma_st, tST, tSrK, tSrQ, sK, sQ_st, sQ_flat, pq, sqc_st, ps, ssp
                            )
                            sdoc_st, sdpp = self._dpt_step(
                                qt_start, q_len, lane, mma_st, tDPT, tSrV, tSrDO, sV, sDO_st, sDO_flat, pdo, sdoc_st, pdp, sdpp
                            )

                            # Phase 1: rel window (qt_start .. qt_f0)
                            for qt_cur in cutlass.range(qt_start, qt_f0, unroll=1):
                                is_first_step = (g_cur == Int32(0)) and (qt_cur == qt_start)
                                pp.consumer_wait(p_cons)
                                do_slot = sdoc_dv.index
                                fbh.gemm_ptx_w_idx(
                                    mma_dkv,
                                    tDV,
                                    tVrPT,
                                    tVrDO,
                                    sA=None,
                                    sB=sDO_dv,
                                    A_idx=None,
                                    B_idx=do_slot,
                                    zero_init=is_first_step,
                                    tA_addr=tmem_base_i32,
                                    cta_group=1,
                                )
                                pp.consumer_release(p_cons)
                                p_cons.advance()
                                pdo.consumer_release(sdoc_dv)
                                sdoc_dv.advance()

                                qt_n = qt_cur + Int32(1)
                                has_next_g = qt_n < qt_stop
                                n_in_p1 = qt_n < qt_f0
                                n_c0 = cutlass.Boolean(False)
                                n_cm1 = cutlass.Boolean(False)
                                n_cp1 = cutlass.Boolean(False)
                                n_has_rel = cutlass.Boolean(False)
                                first_is_cm1 = cutlass.Boolean(False)
                                first_is_cp1 = cutlass.Boolean(False)
                                if has_next_g:
                                    if n_in_p1:
                                        n_c_mid = (past + qt_n * Int32(_BWD_TILE_N) - k_local_0) >> Int32(7)
                                        n_c0, n_cm1, n_cp1, n_has_rel = _otf_rel_chunk_flags(n_c_mid, q_off)
                                    if not n_has_rel:
                                        sqc_st, ssp = self._st_step(
                                            qt_n, q_len, lane, mma_st, tST, tSrK, tSrQ, sK, sQ_st, sQ_flat, pq, sqc_st, ps, ssp
                                        )
                                    else:
                                        prel_in.consumer_wait(rel_in_c)
                                        if n_c0:
                                            ps.producer_acquire(ssp)
                                            fbh.gemm(
                                                mma_rel, tRel, tR_a[None, None, None, 0], tP0_b[None, None, None, 0], zero_init=True
                                            )
                                            ps.producer_commit(ssp)
                                            ssp.advance()
                                        elif n_cm1:
                                            first_is_cm1 = cutlass.Boolean(True)
                                            ps.producer_acquire(ssp)
                                            fbh.gemm(
                                                mma_rel, tRel, tR_a[None, None, None, 0], tP1_b[None, None, None, 0], zero_init=True
                                            )
                                            ps.producer_commit(ssp)
                                            ssp.advance()
                                        elif const_expr(not self.self_attn):
                                            if n_cp1:
                                                first_is_cp1 = cutlass.Boolean(True)
                                                ps.producer_acquire(ssp)
                                                fbh.gemm(
                                                    mma_rel, tRel, tR_a[None, None, None, 0], tP2_b[None, None, None, 0], zero_init=True
                                                )
                                                ps.producer_commit(ssp)
                                                ssp.advance()

                                pda.consumer_wait(da_cons)
                                q_slot = sqc_dk.index
                                fbh.gemm_ptx_w_idx(
                                    mma_dkv,
                                    tDK,
                                    tKrDAT,
                                    tKrQ,
                                    sA=None,
                                    sB=sQ_dk,
                                    A_idx=None,
                                    B_idx=q_slot,
                                    zero_init=is_first_step,
                                    tA_addr=tmem_base_i32 + Int32(128),
                                    cta_group=1,
                                )
                                pda.consumer_release(da_cons)
                                da_cons.advance()
                                pq.consumer_release(sqc_dk)
                                sqc_dk.advance()

                                if has_next_g:
                                    if n_has_rel:
                                        second_used = cutlass.Boolean(False)
                                        if n_cm1 and (not first_is_cm1):
                                            second_used = cutlass.Boolean(True)
                                            pdp.producer_acquire(sdpp)
                                            fbh.gemm(
                                                mma_rel, tRelDP, tR_a[None, None, None, 0], tP1_b[None, None, None, 0], zero_init=True
                                            )
                                            pdp.producer_commit(sdpp)
                                            sdpp.advance()
                                        if const_expr(not self.self_attn):
                                            if n_cp1 and (not first_is_cp1):
                                                if second_used:
                                                    ps.producer_acquire(ssp)
                                                    fbh.gemm(
                                                        mma_rel, tRel, tR_a[None, None, None, 0], tP2_b[None, None, None, 0], zero_init=True
                                                    )
                                                    ps.producer_commit(ssp)
                                                    ssp.advance()
                                                else:
                                                    pdp.producer_acquire(sdpp)
                                                    fbh.gemm(
                                                        mma_rel, tRelDP, tR_a[None, None, None, 0], tP2_b[None, None, None, 0], zero_init=True
                                                    )
                                                    pdp.producer_commit(sdpp)
                                                    sdpp.advance()
                                        prel_in.consumer_release(rel_in_c)
                                        rel_in_c.advance()
                                        sqc_st, ssp = self._st_step(
                                            qt_n, q_len, lane, mma_st, tST, tSrK, tSrQ, sK, sQ_st, sQ_flat, pq, sqc_st, ps, ssp
                                        )
                                    sdoc_st, sdpp = self._dpt_step(
                                        qt_n, q_len, lane, mma_st, tDPT, tSrV, tSrDO, sV, sDO_st, sDO_flat, pdo, sdoc_st, pdp, sdpp
                                    )

                            # Phase 2: pure interior/tail non-rel tiles (qt_f0 .. qt_stop), ZERO mma_rel / ZERO spills!
                            for qt_cur in cutlass.range(qt_f0, qt_stop, unroll=1):
                                is_first_p2 = (
                                    False
                                    if const_expr(self.self_attn)
                                    else ((g_cur == Int32(0)) and (qt_cur == qt_start))
                                )
                                pp.consumer_wait(p_cons)
                                do_slot = sdoc_dv.index
                                fbh.gemm_ptx_w_idx(
                                    mma_dkv,
                                    tDV,
                                    tVrPT,
                                    tVrDO,
                                    sA=None,
                                    sB=sDO_dv,
                                    A_idx=None,
                                    B_idx=do_slot,
                                    zero_init=is_first_p2,
                                    tA_addr=tmem_base_i32,
                                    cta_group=1,
                                )
                                pp.consumer_release(p_cons)
                                p_cons.advance()
                                pdo.consumer_release(sdoc_dv)
                                sdoc_dv.advance()

                                qt_n = qt_cur + Int32(1)
                                if qt_n < qt_stop:
                                    sqc_st, ssp = self._st_step(
                                        qt_n, q_len, lane, mma_st, tST, tSrK, tSrQ, sK, sQ_st, sQ_flat, pq, sqc_st, ps, ssp
                                    )

                                pda.consumer_wait(da_cons)
                                q_slot = sqc_dk.index
                                fbh.gemm_ptx_w_idx(
                                    mma_dkv,
                                    tDK,
                                    tKrDAT,
                                    tKrQ,
                                    sA=None,
                                    sB=sQ_dk,
                                    A_idx=None,
                                    B_idx=q_slot,
                                    zero_init=is_first_p2,
                                    tA_addr=tmem_base_i32 + Int32(128),
                                    cta_group=1,
                                )
                                pda.consumer_release(da_cons)
                                da_cons.advance()
                                pq.consumer_release(sqc_dk)
                                sqc_dk.advance()

                                if qt_n < qt_stop:
                                    sdoc_st, sdpp = self._dpt_step(
                                        qt_n, q_len, lane, mma_st, tDPT, tSrV, tSrDO, sV, sDO_st, sDO_flat, pdo, sdoc_st, pdp, sdpp
                                    )
                    else:
                        # SWA: full cross-GQA overlapped pipeline with PTX descriptor gemm & compile-time always_rel
                        qt_next = qt_start
                        c_mid_0 = (past + qt_next * Int32(_BWD_TILE_N) - k_local_0) >> Int32(7)
                        c0_0, cm1_0, cp1_0, has_rel_0 = _otf_rel_chunk_flags(c_mid_0, q_off)
                        if const_expr(always_rel_swa) or has_rel_0:
                            prel_in.consumer_wait(rel_in_c)
                            if c0_0:
                                ps.producer_acquire(ssp)
                                fbh.gemm(
                                    mma_rel, tRel, tR_a[None, None, None, 0], tP0_b[None, None, None, 0], zero_init=True
                                )
                                ps.producer_commit(ssp)
                                ssp.advance()
                                if cm1_0:
                                    pdp.producer_acquire(sdpp)
                                    fbh.gemm(
                                        mma_rel, tRelDP, tR_a[None, None, None, 0], tP1_b[None, None, None, 0], zero_init=True
                                    )
                                    pdp.producer_commit(sdpp)
                                    sdpp.advance()
                                    if const_expr(not self.self_attn):
                                        if cp1_0:
                                            ps.producer_acquire(ssp)
                                            fbh.gemm(
                                                mma_rel, tRel, tR_a[None, None, None, 0], tP2_b[None, None, None, 0], zero_init=True
                                            )
                                            ps.producer_commit(ssp)
                                            ssp.advance()
                                elif const_expr(not self.self_attn):
                                    if cp1_0:
                                        pdp.producer_acquire(sdpp)
                                        fbh.gemm(
                                            mma_rel, tRelDP, tR_a[None, None, None, 0], tP2_b[None, None, None, 0], zero_init=True
                                        )
                                        pdp.producer_commit(sdpp)
                                        sdpp.advance()
                            elif cm1_0:
                                ps.producer_acquire(ssp)
                                fbh.gemm(
                                    mma_rel, tRel, tR_a[None, None, None, 0], tP1_b[None, None, None, 0], zero_init=True
                                )
                                ps.producer_commit(ssp)
                                ssp.advance()
                                if const_expr(not self.self_attn):
                                    if cp1_0:
                                        pdp.producer_acquire(sdpp)
                                        fbh.gemm(
                                            mma_rel, tRelDP, tR_a[None, None, None, 0], tP2_b[None, None, None, 0], zero_init=True
                                        )
                                        pdp.producer_commit(sdpp)
                                        sdpp.advance()
                            elif const_expr(not self.self_attn):
                                if cp1_0:
                                    ps.producer_acquire(ssp)
                                    fbh.gemm(
                                        mma_rel, tRel, tR_a[None, None, None, 0], tP2_b[None, None, None, 0], zero_init=True
                                    )
                                    ps.producer_commit(ssp)
                                    ssp.advance()
                            prel_in.consumer_release(rel_in_c)
                            rel_in_c.advance()

                        sqc_st, ssp = self._st_step(
                            qt_next, q_len, lane, mma_st, tST, tSrK, tSrQ, sK, sQ_st, sQ_flat, pq, sqc_st, ps, ssp
                        )
                        sdoc_st, sdpp = self._dpt_step(
                            qt_next, q_len, lane, mma_st, tDPT, tSrV, tSrDO, sV, sDO_st, sDO_flat, pdo, sdoc_st, pdp, sdpp
                        )
                        qt_next = qt_next + Int32(1)
                        if qt_next == qt_stop:
                            qt_next = qt_start

                        for step in cutlass.range(0, total_steps, unroll=1):
                            is_first_step = step == Int32(0)
                            pp.consumer_wait(p_cons)
                            do_slot = sdoc_dv.index
                            fbh.gemm_ptx_w_idx(
                                mma_dkv,
                                tDV,
                                tVrPT,
                                tVrDO,
                                sA=None,
                                sB=sDO_dv,
                                A_idx=None,
                                B_idx=do_slot,
                                zero_init=is_first_step,
                                tA_addr=tmem_base_i32,
                                cta_group=1,
                            )
                            pp.consumer_release(p_cons)
                            p_cons.advance()
                            pdo.consumer_release(sdoc_dv)
                            sdoc_dv.advance()

                            has_next_step = (step + Int32(1)) < total_steps
                            n_c0 = cutlass.Boolean(False)
                            n_cm1 = cutlass.Boolean(False)
                            n_cp1 = cutlass.Boolean(False)
                            n_has_rel = cutlass.Boolean(False)
                            first_is_cm1 = cutlass.Boolean(False)
                            first_is_cp1 = cutlass.Boolean(False)
                            if has_next_step:
                                n_c_mid = (past + qt_next * Int32(_BWD_TILE_N) - k_local_0) >> Int32(7)
                                n_c0, n_cm1, n_cp1, n_hr_dyn = _otf_rel_chunk_flags(n_c_mid, q_off)
                                n_has_rel = cutlass.Boolean(True) if const_expr(always_rel_swa) else n_hr_dyn
                                if const_expr(not always_rel_swa):
                                    if not n_has_rel:
                                        sqc_st, ssp = self._st_step(
                                            qt_next, q_len, lane, mma_st, tST, tSrK, tSrQ, sK, sQ_st, sQ_flat, pq, sqc_st, ps, ssp
                                        )
                                if const_expr(always_rel_swa) or n_has_rel:
                                    prel_in.consumer_wait(rel_in_c)
                                    if n_c0:
                                        ps.producer_acquire(ssp)
                                        fbh.gemm(
                                            mma_rel, tRel, tR_a[None, None, None, 0], tP0_b[None, None, None, 0], zero_init=True
                                        )
                                        ps.producer_commit(ssp)
                                        ssp.advance()
                                    elif n_cm1:
                                        first_is_cm1 = cutlass.Boolean(True)
                                        ps.producer_acquire(ssp)
                                        fbh.gemm(
                                            mma_rel, tRel, tR_a[None, None, None, 0], tP1_b[None, None, None, 0], zero_init=True
                                        )
                                        ps.producer_commit(ssp)
                                        ssp.advance()
                                    elif const_expr(not self.self_attn):
                                        if n_cp1:
                                            first_is_cp1 = cutlass.Boolean(True)
                                            ps.producer_acquire(ssp)
                                            fbh.gemm(
                                                mma_rel, tRel, tR_a[None, None, None, 0], tP2_b[None, None, None, 0], zero_init=True
                                            )
                                            ps.producer_commit(ssp)
                                            ssp.advance()

                            pda.consumer_wait(da_cons)
                            q_slot = sqc_dk.index
                            fbh.gemm_ptx_w_idx(
                                mma_dkv,
                                tDK,
                                tKrDAT,
                                tKrQ,
                                sA=None,
                                sB=sQ_dk,
                                A_idx=None,
                                B_idx=q_slot,
                                zero_init=is_first_step,
                                tA_addr=tmem_base_i32 + Int32(128),
                                cta_group=1,
                            )
                            pda.consumer_release(da_cons)
                            da_cons.advance()
                            pq.consumer_release(sqc_dk)
                            sqc_dk.advance()

                            if has_next_step:
                                if const_expr(always_rel_swa) or n_has_rel:
                                    second_used = cutlass.Boolean(False)
                                    if n_cm1 and (not first_is_cm1):
                                        second_used = cutlass.Boolean(True)
                                        pdp.producer_acquire(sdpp)
                                        fbh.gemm(
                                            mma_rel, tRelDP, tR_a[None, None, None, 0], tP1_b[None, None, None, 0], zero_init=True
                                        )
                                        pdp.producer_commit(sdpp)
                                        sdpp.advance()
                                    if const_expr(not self.self_attn):
                                        if n_cp1 and (not first_is_cp1):
                                            if second_used:
                                                ps.producer_acquire(ssp)
                                                fbh.gemm(
                                                    mma_rel, tRel, tR_a[None, None, None, 0], tP2_b[None, None, None, 0], zero_init=True
                                                )
                                                ps.producer_commit(ssp)
                                                ssp.advance()
                                            else:
                                                pdp.producer_acquire(sdpp)
                                                fbh.gemm(
                                                    mma_rel, tRelDP, tR_a[None, None, None, 0], tP2_b[None, None, None, 0], zero_init=True
                                                )
                                                pdp.producer_commit(sdpp)
                                                sdpp.advance()
                                    prel_in.consumer_release(rel_in_c)
                                    rel_in_c.advance()
                                    sqc_st, ssp = self._st_step(
                                        qt_next, q_len, lane, mma_st, tST, tSrK, tSrQ, sK, sQ_st, sQ_flat, pq, sqc_st, ps, ssp
                                    )

                                sdoc_st, sdpp = self._dpt_step(
                                    qt_next, q_len, lane, mma_st, tDPT, tSrV, tSrDO, sV, sDO_st, sDO_flat, pdo, sdoc_st, pdp, sdpp
                                )
                                qt_next = qt_next + Int32(1)
                                if qt_next == qt_stop:
                                    qt_next = qt_start

                    pdkv.producer_commit(dkvp)
                    dkvp.advance()
                    pk.consumer_release(skc)
                    skc.advance()
                    pv.consumer_release(svc)
                    svc.advance()

            elif warp_idx == Int32(9):
                if total_steps > Int32(0):
                    skp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    sqp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.q_stages)

                    mK_off = cute.domain_offset((kv_start, 0, 0), mK)
                    gK_tile = cute.local_tile(
                        mK_off[None, None, kv_h], (_BWD_TILE_M, _HEAD_DIM), (n_block, 0)
                    )
                    tKs, tKg = cpasync.tma_partition(
                        tma_K,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sK[None, None, None, 0], 0, 3),
                        cute.group_modes(thr_st.partition_A(gK_tile), 0, 3),
                    )
                    pk.producer_acquire(skp)
                    cute.copy(
                        tma_K,
                        tKg,
                        tKs,
                        tma_bar_ptr=pk.producer_get_barrier(skp),
                        cache_policy=Int64(_EVICT_FIRST),
                    )
                    skp.advance()

                    mQ_off = cute.domain_offset((q_start, 0, 0), mQ)
                    for g_cur in cutlass.range(0, GQA, unroll=1):
                        head_q_cur = kv_h * GQA + g_cur
                        gQ_all = cute.local_tile(
                            mQ_off[None, None, head_q_cur], (_BWD_TILE_N, _HEAD_DIM), (None, 0)
                        )
                        tQs, tQg = cpasync.tma_partition(
                            tma_Q,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(sQ_st, 0, 3),
                            cute.group_modes(thr_st.partition_B(gQ_all), 0, 3),
                        )
                        for qt_cur in cutlass.range(qt_start, qt_stop, unroll=1):
                            pq.producer_acquire(sqp)
                            cute.copy(
                                tma_Q,
                                tQg[None, qt_cur],
                                tQs[None, sqp.index],
                                tma_bar_ptr=pq.producer_get_barrier(sqp),
                                cache_policy=cp_q,
                            )
                            sqp.advance()

            elif warp_idx == Int32(10):
                if total_steps > Int32(0):
                    svp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    sdop = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.do_stages)

                    mV_off = cute.domain_offset((kv_start, 0, 0), mV)
                    gV_tile = cute.local_tile(
                        mV_off[None, None, kv_h], (_BWD_TILE_M, _HEAD_DIM), (n_block, 0)
                    )
                    tVs, tVg = cpasync.tma_partition(
                        tma_V,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sV[None, None, None, 0], 0, 3),
                        cute.group_modes(thr_st.partition_A(gV_tile), 0, 3),
                    )
                    pv.producer_acquire(svp)
                    cute.copy(
                        tma_V,
                        tVg,
                        tVs,
                        tma_bar_ptr=pv.producer_get_barrier(svp),
                        cache_policy=Int64(_EVICT_FIRST),
                    )
                    svp.advance()

                    mDO_off = cute.domain_offset((q_start, 0, 0), mDO)
                    for g_cur in cutlass.range(0, GQA, unroll=1):
                        head_q_cur = kv_h * GQA + g_cur
                        gDO_all = cute.local_tile(
                            mDO_off[None, None, head_q_cur], (_BWD_TILE_N, _HEAD_DIM), (None, 0)
                        )
                        tDOs, tDOg = cpasync.tma_partition(
                            tma_DO,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(sDO_st, 0, 3),
                            cute.group_modes(thr_st.partition_B(gDO_all), 0, 3),
                        )
                        for qt_cur in cutlass.range(qt_start, qt_stop, unroll=1):
                            pdo.producer_acquire(sdop)
                            cute.copy(
                                tma_DO,
                                tDOg[None, qt_cur],
                                tDOs[None, sdop.index],
                                tma_bar_ptr=pdo.producer_get_barrier(sdop),
                                cache_policy=cp_q,
                            )
                            sdop.advance()

            elif warp_idx == Int32(11):
                if total_steps > Int32(0):
                    lane = tidx & Int32(31)
                    stat_p = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    rel_in_p = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    rt_c = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

                    if const_expr(not self.is_local):
                        rel_seen = cutlass.Boolean(False)
                        for g_cur in cutlass.range(0, GQA, unroll=1):
                            hq_i64 = Int64(kv_h * GQA + g_cur)
                            if qt_start < qt_f0:
                                c_mid_0 = (past + qt_start * Int32(_BWD_TILE_N) - k_local_0) >> Int32(7)
                                c0_0, cm1_0, cp1_0, hr_0 = _otf_rel_chunk_flags(c_mid_0, q_off)
                                if hr_0:
                                    if rel_seen:
                                        prel_tile.consumer_wait(rt_c)
                                    prel_in.producer_acquire(rel_in_p)
                                    _load_r_and_proj_cpasync_32t(
                                        mR_v, mRelProj_v, sR_flat, sP0_flat, sP1_flat, sP2_flat,
                                        q_start, qt_start * Int32(_BWD_TILE_N), q_len, hq_i64,
                                        c_mid_0, c0_0, cm1_0, cp1_0, lane, cp_atom, self.self_attn,
                                    )
                                    if rel_seen:
                                        prel_tile.consumer_release(rt_c)
                                        rt_c.advance()
                                    rel_seen = cutlass.Boolean(True)
                                    prel_in.producer_commit(rel_in_p)
                                    rel_in_p.advance()

                            for qt_cur in cutlass.range(qt_start, qt_f0, unroll=1):
                                q_local_0 = qt_cur * Int32(_BWD_TILE_N)
                                pstat.producer_acquire(stat_p)
                                for r_i in cutlass.range_constexpr(4):
                                    idx_q = r_i * Int32(32) + lane
                                    q_row = q_local_0 + idx_q
                                    if q_row < q_len:
                                        sStat[idx_q] = Float32(0.0) - (
                                            mLseTot[Int64(q_start + q_row), hq_i64] * Float32(LOG2_E)
                                        )
                                    else:
                                        sStat[idx_q] = Float32(0.0)
                                cute.arch.sync_warp()
                                pstat.producer_commit(stat_p)
                                stat_p.advance()

                                pstat.producer_acquire(stat_p)
                                for r_i in cutlass.range_constexpr(4):
                                    idx_q = r_i * Int32(32) + lane
                                    q_row = q_local_0 + idx_q
                                    if q_row < q_len:
                                        sStat[idx_q] = mDelta[Int64(q_start + q_row), hq_i64]
                                    else:
                                        sStat[idx_q] = Float32(0.0)
                                cute.arch.sync_warp()
                                pstat.producer_commit(stat_p)
                                stat_p.advance()

                                qt_n = qt_cur + Int32(1)
                                if qt_n < qt_f0:
                                    n_cm = (past + qt_n * Int32(_BWD_TILE_N) - k_local_0) >> Int32(7)
                                    nc0, ncm1, ncp1, nhr = _otf_rel_chunk_flags(n_cm, q_off)
                                    if nhr:
                                        if rel_seen:
                                            prel_tile.consumer_wait(rt_c)
                                        prel_in.producer_acquire(rel_in_p)
                                        _load_r_and_proj_cpasync_32t(
                                            mR_v, mRelProj_v, sR_flat, sP0_flat, sP1_flat, sP2_flat,
                                            q_start, qt_n * Int32(_BWD_TILE_N), q_len, hq_i64,
                                            n_cm, nc0, ncm1, ncp1, lane, cp_atom, self.self_attn,
                                        )
                                        if rel_seen:
                                            prel_tile.consumer_release(rt_c)
                                            rt_c.advance()
                                        rel_seen = cutlass.Boolean(True)
                                        prel_in.producer_commit(rel_in_p)
                                        rel_in_p.advance()

                            # Phase 2: pure LSE -> Delta loop (ZERO rel / cp.async!)
                            for qt_cur in cutlass.range(qt_f0, qt_stop, unroll=1):
                                q_local_0 = qt_cur * Int32(_BWD_TILE_N)
                                pstat.producer_acquire(stat_p)
                                for r_i in cutlass.range_constexpr(4):
                                    idx_q = r_i * Int32(32) + lane
                                    q_row = q_local_0 + idx_q
                                    if q_row < q_len:
                                        sStat[idx_q] = Float32(0.0) - (
                                            mLseTot[Int64(q_start + q_row), hq_i64] * Float32(LOG2_E)
                                        )
                                    else:
                                        sStat[idx_q] = Float32(0.0)
                                cute.arch.sync_warp()
                                pstat.producer_commit(stat_p)
                                stat_p.advance()

                                pstat.producer_acquire(stat_p)
                                for r_i in cutlass.range_constexpr(4):
                                    idx_q = r_i * Int32(32) + lane
                                    q_row = q_local_0 + idx_q
                                    if q_row < q_len:
                                        sStat[idx_q] = mDelta[Int64(q_start + q_row), hq_i64]
                                    else:
                                        sStat[idx_q] = Float32(0.0)
                                cute.arch.sync_warp()
                                pstat.producer_commit(stat_p)
                                stat_p.advance()
                    else:
                        rel_seen = cutlass.Boolean(False)
                        c_mid_0 = (past + qt_start * Int32(_BWD_TILE_N) - k_local_0) >> Int32(7)
                        c0_0, cm1_0, cp1_0, has_rel_0 = _otf_rel_chunk_flags(c_mid_0, q_off)
                        if const_expr(always_rel_swa) or has_rel_0:
                            prel_in.producer_acquire(rel_in_p)
                            _load_r_and_proj_cpasync_32t(
                                mR_v, mRelProj_v, sR_flat, sP0_flat, sP1_flat, sP2_flat,
                                q_start, qt_start * Int32(_BWD_TILE_N), q_len, Int64(kv_h * GQA),
                                c_mid_0, c0_0, cm1_0, cp1_0, lane, cp_atom, self.self_attn,
                            )
                            rel_seen = cutlass.Boolean(True)
                            prel_in.producer_commit(rel_in_p)
                            rel_in_p.advance()

                        g_cur = Int32(0)
                        qt_cur = qt_start
                        for step in cutlass.range(0, total_steps, unroll=1):
                            hq_i64 = Int64(kv_h * GQA + g_cur)
                            q_local_0 = qt_cur * Int32(_BWD_TILE_N)

                            pstat.producer_acquire(stat_p)
                            for r_i in cutlass.range_constexpr(4):
                                idx_q = r_i * Int32(32) + lane
                                q_row = q_local_0 + idx_q
                                if q_row < q_len:
                                    sStat[idx_q] = Float32(0.0) - (
                                        mLseTot[Int64(q_start + q_row), hq_i64] * Float32(LOG2_E)
                                    )
                                else:
                                    sStat[idx_q] = Float32(0.0)
                            cute.arch.sync_warp()
                            pstat.producer_commit(stat_p)
                            stat_p.advance()

                            pstat.producer_acquire(stat_p)
                            for r_i in cutlass.range_constexpr(4):
                                idx_q = r_i * Int32(32) + lane
                                q_row = q_local_0 + idx_q
                                if q_row < q_len:
                                    sStat[idx_q] = mDelta[Int64(q_start + q_row), hq_i64]
                                else:
                                    sStat[idx_q] = Float32(0.0)
                            cute.arch.sync_warp()
                            pstat.producer_commit(stat_p)
                            stat_p.advance()

                            qt_cur = qt_cur + Int32(1)
                            if qt_cur == qt_stop:
                                qt_cur = qt_start
                                g_cur = g_cur + Int32(1)

                            if (step + Int32(1)) < total_steps:
                                n_c_mid = (past + qt_cur * Int32(_BWD_TILE_N) - k_local_0) >> Int32(7)
                                n_c0, n_cm1, n_cp1, n_has_rel = _otf_rel_chunk_flags(n_c_mid, q_off)
                                if const_expr(always_rel_swa) or n_has_rel:
                                    if const_expr(always_rel_swa) or rel_seen:
                                        prel_tile.consumer_wait(rt_c)
                                    prel_in.producer_acquire(rel_in_p)
                                    _load_r_and_proj_cpasync_32t(
                                        mR_v, mRelProj_v, sR_flat, sP0_flat, sP1_flat, sP2_flat,
                                        q_start, qt_cur * Int32(_BWD_TILE_N), q_len, Int64(kv_h * GQA + g_cur),
                                        n_c_mid, n_c0, n_cm1, n_cp1, lane, cp_atom, self.self_attn,
                                    )
                                    if const_expr(always_rel_swa) or rel_seen:
                                        prel_tile.consumer_release(rt_c)
                                        rt_c.advance()
                                    rel_seen = cutlass.Boolean(True)
                                    prel_in.producer_commit(rel_in_p)
                                    rel_in_p.advance()

            cute.arch.barrier()
            tm.relinquish_alloc_permit()
            tm.free(tmem_ptr)

    # ========================================================================
    # Kernel 5: Inkling2DRelProjReduceSm100 (Deterministic Atomic-Free Reduce)
    # ========================================================================

    class Inkling2DRelProjReduceSm100:
        """Deterministic Stage-2 reduction ``[num_slots, 1024, 16] FP32 -> [16, 1024] BF16/FP32``."""

        def __init__(self, *, out_is_bf16: bool = True) -> None:
            self.out_is_bf16 = bool(out_is_bf16)

        @cute.jit
        def __call__(
            self,
            mPart: cute.Tensor,  # [num_slots, 1024, 16] fp32
            mOut: cute.Tensor,   # [16, 1024] bf16 or fp32
            num_slots: Int32,
            stream: cuda.CUstream,
        ):
            @cute.struct
            class SS:
                sTile: cute.struct.Align[cute.struct.MemRange[Float32, 16 * 17], 16]

            self.ss = SS
            self.kernel(mPart, mOut, num_slots).launch(
                grid=(64, 1, 1),
                block=(256, 1, 1),
                smem=SS.size_in_bytes(),
                stream=stream,
            )

        @cute.kernel
        def kernel(self, mPart, mOut, num_slots: Int32):
            tidx, _, _ = cute.arch.thread_idx()
            bx, _, _ = cute.arch.block_idx()

            smem = utils.SmemAllocator()
            storage = smem.allocate(self.ss)
            sTile = storage.sTile.get_tensor(cute.make_layout((16, 17), stride=(17, 1)))

            d_loc = tidx >> Int32(4)   # 0..15
            k_loc = tidx & Int32(15)   # 0..15
            d_idx = Int64((bx << Int32(4)) + d_loc)
            k_i64 = Int64(k_loc)

            acc = Float32(0.0)
            for s in cutlass.range(0, num_slots, unroll=1):
                acc = acc + mPart[Int64(s), d_idx, k_i64]

            sTile[d_loc, k_loc] = acc
            cute.arch.barrier()

            k_out = tidx >> Int32(4)
            d_out_loc = tidx & Int32(15)
            d_out = Int64((bx << Int32(4)) + d_out_loc)
            val = sTile[d_out_loc, k_out]
            if const_expr(self.out_is_bf16):
                mOut[Int64(k_out), d_out] = BFloat16(val)
            else:
                mOut[Int64(k_out), d_out] = val


# ============================================================================
# Offline-Capable Fake-Tensor Compilation & Persistent AOT Cache
# ============================================================================


def _source_files() -> tuple[Path, ...]:
    files = [Path(__file__), Path(__file__).with_name("spec.py")]
    if _cute_ptx_math is not None:
        files.append(Path(_cute_ptx_math.__file__))
    return tuple(files)


def _compile_bwd_dq_otf_kernel(
    *,
    is_local: bool,
    self_attn: bool = False,
    extra_options: str = "",
    use_aot_cache: bool = True,
) -> Any:
    if not _HAS_CUTE_SM100:
        raise RuntimeError("CUTLASS CuTe DSL is required for Inkling-2 SM100 OTF backward dQ")
    key = ("inkling2_bwd_dq_otf_sm100_v4", bool(is_local), bool(self_attn), W_SWA, REL_EXTENT, extra_options)
    if use_aot_cache and not extra_options:
        cached = _DQ_OTF_CACHE.get(key)
        if cached is not None:
            return cached

    compile_opts = ("--enable-tvm-ffi " + extra_options).strip()

    def _build():
        mod = Inkling2BwdDQOtfSm100(
            is_local=is_local, self_attn=self_attn, window_size=W_SWA, rel_extent=REL_EXTENT
        )
        cu_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        fq = make_fake_3d_bf16(_HEAD_DIM)
        fk = make_fake_3d_bf16(_HEAD_DIM)
        fv = make_fake_3d_bf16(_HEAD_DIM)
        fr = make_fake_3d_bf16(_D_REL)
        fproj = make_fake_2d_fixed(BFloat16, _D_REL, REL_EXTENT, align_d0=8, assumed_align=16)
        fdo = make_fake_3d_bf16(_HEAD_DIM)
        fdelta = make_fake_2d(Float32)
        flse = make_fake_2d(Float32)
        fdq = make_fake_3d_bf16(_HEAD_DIM)
        fdr = make_fake_3d_bf16(_D_REL)
        fpart = make_fake_3d_f32(REL_EXTENT, _D_REL)
        fcuq = make_fake_1d(Int32)
        fcuk = make_fake_1d(Int32)
        return cute.compile(
            mod,
            fq,
            fk,
            fv,
            fr,
            fproj,
            fdo,
            fdelta,
            flse,
            fdq,
            fdr,
            fpart,
            fcuq,
            fcuk,
            Float32(1.0),
            Float32(1.0),
            Float32(1.0),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            cu_stream,
            options=compile_opts,
        )

    with _COMPILE_LOCK:
        if use_aot_cache and not extra_options:
            cached = _DQ_OTF_CACHE.get(key)
            if cached is not None:
                return cached
        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_source_files(),
            compile_options=compile_opts,
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            enabled=use_aot_cache and not extra_options,
            build_fn=_build,
        )
        if use_aot_cache and not extra_options:
            _DQ_OTF_CACHE[key] = fn
        return fn


def _compile_bwd_dkv_otf_kernel(
    *,
    is_local: bool,
    self_attn: bool = False,
    extra_options: str = "",
    use_aot_cache: bool = True,
) -> Any:
    if not _HAS_CUTE_SM100:
        raise RuntimeError("CUTLASS CuTe DSL is required for Inkling-2 SM100 OTF backward dKV")
    key = ("inkling2_bwd_dkv_otf_sm100_v4", bool(is_local), bool(self_attn), W_SWA, REL_EXTENT, extra_options)
    if use_aot_cache and not extra_options:
        cached = _DKV_OTF_CACHE.get(key)
        if cached is not None:
            return cached

    compile_opts = ("--enable-tvm-ffi " + extra_options).strip()

    def _build():
        mod = Inkling2BwdDKVOtfSm100(
            is_local=is_local, self_attn=self_attn, window_size=W_SWA, rel_extent=REL_EXTENT
        )
        cu_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        fq = make_fake_3d_bf16(_HEAD_DIM)
        fk = make_fake_3d_bf16(_HEAD_DIM)
        fv = make_fake_3d_bf16(_HEAD_DIM)
        fr = make_fake_3d_bf16(_D_REL)
        fproj = make_fake_2d_fixed(BFloat16, _D_REL, REL_EXTENT, align_d0=8, assumed_align=16)
        fdo = make_fake_3d_bf16(_HEAD_DIM)
        fdelta = make_fake_2d(Float32)
        flse = make_fake_2d(Float32)
        fdk = make_fake_3d_bf16(_HEAD_DIM)
        fdv = make_fake_3d_bf16(_HEAD_DIM)
        fcuq = make_fake_1d(Int32)
        fcuk = make_fake_1d(Int32)
        return cute.compile(
            mod,
            fq,
            fk,
            fv,
            fr,
            fproj,
            fdo,
            fdelta,
            flse,
            fdk,
            fdv,
            fcuq,
            fcuk,
            Float32(1.0),
            Float32(1.0),
            Float32(1.0),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            cu_stream,
            options=compile_opts,
        )

    with _COMPILE_LOCK:
        if use_aot_cache and not extra_options:
            cached = _DKV_OTF_CACHE.get(key)
            if cached is not None:
                return cached
        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_source_files(),
            compile_options=compile_opts,
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            enabled=use_aot_cache and not extra_options,
            build_fn=_build,
        )
        if use_aot_cache and not extra_options:
            _DKV_OTF_CACHE[key] = fn
        return fn


def _compile_drel_proj_reduce_kernel(
    *,
    out_is_bf16: bool,
    extra_options: str = "",
    use_aot_cache: bool = True,
) -> Any:
    if not _HAS_CUTE_SM100:
        raise RuntimeError("CUTLASS CuTe DSL is required for Inkling-2 SM100 drel_proj reduce")
    key = ("inkling2_drel_proj_reduce_sm100_v1", bool(out_is_bf16), REL_EXTENT, _D_REL, extra_options)
    if use_aot_cache and not extra_options:
        cached = _DREL_REDUCE_CACHE.get(key)
        if cached is not None:
            return cached

    compile_opts = ("--enable-tvm-ffi " + extra_options).strip()

    def _build():
        mod = Inkling2DRelProjReduceSm100(out_is_bf16=out_is_bf16)
        cu_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        fpart = make_fake_3d_f32(REL_EXTENT, _D_REL)
        fout = (
            make_fake_2d_fixed(BFloat16, _D_REL, REL_EXTENT, align_d0=1, assumed_align=4)
            if out_is_bf16
            else make_fake_2d_fixed(Float32, _D_REL, REL_EXTENT, assumed_align=4)
        )
        return cute.compile(mod, fpart, fout, Int32(1), cu_stream, options=compile_opts)

    with _COMPILE_LOCK:
        if use_aot_cache and not extra_options:
            cached = _DREL_REDUCE_CACHE.get(key)
            if cached is not None:
                return cached
        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_source_files(),
            compile_options=compile_opts,
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            enabled=use_aot_cache and not extra_options,
            build_fn=_build,
        )
        if use_aot_cache and not extra_options:
            _DREL_REDUCE_CACHE[key] = fn
        return fn


# ============================================================================
# Public Runtime Launchers (Cache-Hit-Safe torch.cuda.set_device Guards)
# ============================================================================


def _is_same_cu_seqlens(cu_q: torch.Tensor, cu_k: torch.Tensor) -> bool:
    return (
        cu_q.data_ptr() == cu_k.data_ptr()
        and cu_q.shape == cu_k.shape
        and cu_q.stride() == cu_k.stride()
    )


def launch_inkling2_cute_bwd_dq_otf(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r_eff: torch.Tensor,
    rel_proj: torch.Tensor,
    do_sink: torch.Tensor,
    delta: torch.Tensor,
    lse_tot: torch.Tensor,
    dq: torch.Tensor,
    dr_eff: torch.Tensor,
    drel_proj: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    *,
    is_local: bool,
    softmax_scale: float,
    drel_proj_part: torch.Tensor | None = None,
    self_attn: bool | None = None,
) -> None:
    """Launch SM100 CuTe :class:`Inkling2BwdDQOtfSm100` + deterministic :class:`Inkling2DRelProjReduceSm100`."""
    torch.cuda.set_device(q.device)
    hq, hkv = int(q.shape[1]), int(k.shape[1])
    gqa = hq // hkv
    batch = int(cu_seqlens_q.shape[0]) - 1
    num_m_blocks = (int(max_seqlen_q) + _BWD_TILE_M - 1) // _BWD_TILE_M
    total_work = hq * batch * num_m_blocks
    if batch <= 0 or num_m_blocks <= 0 or total_work <= 0:
        if dq.numel() > 0:
            dq.zero_()
        if dr_eff.numel() > 0:
            dr_eff.zero_()
        drel_proj.zero_()
        return
    rel_proj_rm = rel_proj if is_aligned_16b(rel_proj) else rel_proj.contiguous()
    use_self_attn = _is_same_cu_seqlens(cu_seqlens_q, cu_seqlens_k) if self_attn is None else bool(self_attn)
    num_slots = min(max(1, int(_sm_count_arch(q.device))), total_work)
    if drel_proj_part is None or int(drel_proj_part.shape[0]) < num_slots:
        part = torch.empty((num_slots, REL_EXTENT, _D_REL), dtype=torch.float32, device=q.device)
    else:
        part = drel_proj_part[:num_slots]
    fn_dq = _compile_bwd_dq_otf_kernel(is_local=bool(is_local), self_attn=use_self_attn)
    fn_dq(
        q,
        k,
        v,
        r_eff,
        rel_proj_rm,
        do_sink,
        delta,
        lse_tot,
        dq,
        dr_eff,
        part,
        cu_seqlens_q,
        cu_seqlens_k,
        float(softmax_scale),
        float(1.0 / softmax_scale),
        float(softmax_scale * LOG2_E),
        batch,
        hq,
        gqa,
        num_m_blocks,
        total_work,
        num_slots,
    )
    fn_red = _compile_drel_proj_reduce_kernel(out_is_bf16=(drel_proj.dtype == torch.bfloat16))
    fn_red(part, drel_proj, num_slots)


def launch_inkling2_cute_bwd_dkv_otf(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r_eff: torch.Tensor,
    rel_proj: torch.Tensor,
    do_sink: torch.Tensor,
    delta: torch.Tensor,
    lse_tot: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_k: int,
    *,
    is_local: bool,
    softmax_scale: float,
    self_attn: bool | None = None,
) -> None:
    """Launch SM100 CuTe :class:`Inkling2BwdDKVOtfSm100` (atomic-free ``dK`` + ``dV``, zero ``mRel``)."""
    torch.cuda.set_device(q.device)
    hq, hkv = int(q.shape[1]), int(k.shape[1])
    gqa = hq // hkv
    batch = int(cu_seqlens_k.shape[0]) - 1
    num_n_blocks = (int(max_seqlen_k) + _BWD_TILE_M - 1) // _BWD_TILE_M
    if batch <= 0 or num_n_blocks <= 0:
        if dk.numel() > 0:
            dk.zero_()
        if dv.numel() > 0:
            dv.zero_()
        return
    rel_proj_rm = rel_proj if is_aligned_16b(rel_proj) else rel_proj.contiguous()
    use_self_attn = _is_same_cu_seqlens(cu_seqlens_q, cu_seqlens_k) if self_attn is None else bool(self_attn)
    fn_dkv = _compile_bwd_dkv_otf_kernel(is_local=bool(is_local), self_attn=use_self_attn)
    fn_dkv(
        q,
        k,
        v,
        r_eff,
        rel_proj_rm,
        do_sink,
        delta,
        lse_tot,
        dk,
        dv,
        cu_seqlens_q,
        cu_seqlens_k,
        float(softmax_scale),
        float(1.0 / softmax_scale),
        float(softmax_scale * LOG2_E),
        batch,
        hkv,
        gqa,
        num_n_blocks,
    )


def inkling2_attention_backward_otf_cute_sm100(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r_eff: torch.Tensor,
    rel_proj: torch.Tensor,
    do_sink: torch.Tensor,
    delta: torch.Tensor,
    lse_tot: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    dr_eff: torch.Tensor,
    drel_proj: torch.Tensor,
    *,
    is_local: bool,
    window_size: int,
    softmax_scale: float,
) -> None:
    """Fused SM100 CuTe OTF attention backward computing ``(dQ, dK, dV, dr_eff, drel_proj)`` with zero ``mRel``/``mDRel``."""
    del window_size
    torch.cuda.set_device(q.device)
    total_q = int(q.shape[0])
    total_k = int(k.shape[0])
    batch = int(cu_seqlens_q.shape[0]) - 1
    if batch <= 0 or total_q == 0 or total_k == 0 or int(max_seqlen_q) <= 0 or int(max_seqlen_k) <= 0:
        if dq.numel() > 0:
            dq.zero_()
        if dk.numel() > 0:
            dk.zero_()
        if dv.numel() > 0:
            dv.zero_()
        if dr_eff.numel() > 0:
            dr_eff.zero_()
        drel_proj.zero_()
        return

    rel_proj_rm = rel_proj if is_aligned_16b(rel_proj) else rel_proj.contiguous()
    use_self_attn = _is_same_cu_seqlens(cu_seqlens_q, cu_seqlens_k) or (
        batch == 1 and int(max_seqlen_q) == int(max_seqlen_k) and total_q == total_k
    )
    launch_inkling2_cute_bwd_dq_otf(
        q,
        k,
        v,
        r_eff,
        rel_proj_rm,
        do_sink,
        delta,
        lse_tot,
        dq,
        dr_eff,
        drel_proj,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        is_local=bool(is_local),
        softmax_scale=float(softmax_scale),
        self_attn=use_self_attn,
    )
    launch_inkling2_cute_bwd_dkv_otf(
        q,
        k,
        v,
        r_eff,
        rel_proj_rm,
        do_sink,
        delta,
        lse_tot,
        dk,
        dv,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_k,
        is_local=bool(is_local),
        softmax_scale=float(softmax_scale),
        self_attn=use_self_attn,
    )


def precompile_inkling2_attention_bwd_otf_cute(
    device: torch.device | None = None,
    *,
    use_aot_cache: bool = True,
) -> dict[str, int]:
    """Precompile all 10 SM100 CuTe Inkling-2 OTF attention backward AOT binaries (offline CPU-safe)."""
    if device is not None and device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    if not _HAS_CUTE_SM100:
        raise RuntimeError(
            "CUTLASS CuTe DSL is required to precompile Inkling-2 SM100 OTF attention backward"
        )
    counts = {"bwd_dq_otf": 0, "bwd_dkv_otf": 0, "bwd_drel_proj_reduce": 0}
    for is_local in (False, True):
        for self_attn in (True, False):
            _compile_bwd_dq_otf_kernel(is_local=is_local, self_attn=self_attn, use_aot_cache=use_aot_cache)
            counts["bwd_dq_otf"] += 1
            _compile_bwd_dkv_otf_kernel(is_local=is_local, self_attn=self_attn, use_aot_cache=use_aot_cache)
            counts["bwd_dkv_otf"] += 1
    for out_is_bf16 in (True, False):
        _compile_drel_proj_reduce_kernel(out_is_bf16=out_is_bf16, use_aot_cache=use_aot_cache)
        counts["bwd_drel_proj_reduce"] += 1
    return counts


def precompile_inkling2_attention_bwd_cute(
    device: torch.device | None = None,
    *,
    use_aot_cache: bool = True,
    include_otf_rel: bool = True,
) -> dict[str, int]:
    """Precompile SM100 CuTe Wave-2 OTF Inkling-2 attention backward AOT binaries."""
    if not include_otf_rel:
        return {}
    return precompile_inkling2_attention_bwd_otf_cute(
        device=device, use_aot_cache=use_aot_cache
    )


__all__ = [
    "Inkling2BwdDKVOtfSm100",
    "Inkling2BwdDQOtfSm100",
    "Inkling2DRelProjReduceSm100",
    "can_use_inkling2_cute_bwd_otf",
    "inkling2_attention_backward_otf_cute_sm100",
    "is_inkling2_cute_bwd_sm100_available",
    "launch_inkling2_cute_bwd_dkv_otf",
    "launch_inkling2_cute_bwd_dq_otf",
    "precompile_inkling2_attention_bwd_cute",
    "precompile_inkling2_attention_bwd_otf_cute",
]
