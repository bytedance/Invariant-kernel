# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 CuTe DSL Causal-WY (C=64) Zero-TMEM Warp-MMA Decode v3.5s.

Implements exact 0-ULP ``P == D == F`` single-token decode on NVIDIA B200 (SM100) using
warp-level ``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`` (bit-identical to
``tcgen05.mma.cta_group::1.kind::f16`` on SM100, requiring 0 TMEM and 34 KB SMEM ->
6 CTAs/SM):
  - Compact 5.5 KB Schur state (``T_top32``, ``nL_bot``, ``sch16``, ``T_diag``).
  - Full-32 KB 4-deep ``H_c`` ``cp.async.cg`` burst and zero-barrier warp-private
    Step 3 (``V_b``) / Step 5 (``D_c``) for ``j < 63``.
  - Inline ``j == 63`` boundary commit (zero-HBM ``K_c``/``D_c`` SMEM-resident rank-64
    update writing FP32 ``E_pool`` and BF16 ``H_pool`` directly inside the CUDA-Graph-
    captured decode kernel, eliminating outside-graph ``layer_batched_resync``).
  - Adaptive 1-pass unrolled Wave-0 ``j == 63`` priority scheduler (enabled when
    ``N * Hv <= 2048``).
  - Separate ``tail_rows`` (request-local workspace) and ``state_rows`` (vLLM native
    ``entry_state`` pages with arbitrary 64-bit pitched row stride), safe null-row
    (``<= 0``) handling for FULL CUDA Graph padding, and race-free post-step ``pos``
    / ``last_used`` advance.
"""

from __future__ import annotations

from functools import lru_cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.typing import BFloat16, Float32, Int32, Int64, Uint32

from ..common import cute_ptx_math as _ptx_math_mod
from ..common import cute_ptx_mem as _ptx_mem_mod
from ..common.arch import is_sm100
from ..common.cute_aot_cache import load_or_compile_cute_aot
from ..common.cute_ptx_math import (
    _cvt_bf16_rn,
    _fma_rn,
    _mul_rn,
    _sub_rn,
    ldmatrix_x2_sync as _ldmatrix_x2,
    ldmatrix_x2_trans_sync as _ldmatrix_x2_trans,
    ldmatrix_x4_sync as _ldmatrix_x4,
    ldmatrix_x4_trans_sync as _ldmatrix_x4_trans,
    mma_m16n8k16_bf16 as _mma_m16n8k16_bf16,
    pack_bf16x2 as _pack_bf16x2,
    stmatrix_x2 as _stmatrix_x2,
    unpack_bf16x2 as _unpack_bf16x2,
)
from ..common.cute_ptx_mem import (
    cp_async_commit as _cp_async_commit,
    cp_async_wait_group as _cp_async_wait_group,
    ld_global_v4_u32 as _ld_global_v4_u32,
    ld_shared_v4_u32 as _ld_shared_v4_u32,
    st_global_cs_u32 as _st_global_cs_u32,
    st_shared_u32 as _st_shared_u32,
)
from . import causal_wy_common as _cwy_common_mod
from .causal_wy_common import (
    CAUSAL_WY_CHUNK,
    CAUSAL_WY_HEAD_DIM,
    _INV_SQRT_128,
    _add_rn,
    _ballot_sync,
    _cp_async_cg_16,
    _cp_async_cg_16_pred,
    _fns,
    _ld_global_cs_v2_f32,
    _make_pitched_e_fake,
    _neg_f32,
    _popc,
    _st_global_cs_v2_f32,
    _st_shared_v4_u32,
    _sw64_32,
    _sw128_64,
    _sw128_8x128,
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

_C = CAUSAL_WY_CHUNK
_D = CAUSAL_WY_HEAD_DIM
_DECODE_COMPILE_OPTS = "--opt-level 3 --enable-tvm-ffi"

_AOT_SOURCES = (
    __file__,
    _cwy_common_mod.__file__,
    _ptx_math_mod.__file__,
    _ptx_mem_mod.__file__,
)


# ============================================================================
# Compact C=64 Causal-WY Decode State Container
# ============================================================================
class CausalWyDecodeState:
    """Compact C=64 Causal-WY decode state (4.46 MiB/slot/layer at Hk=16, Hv=32)."""

    __slots__ = (
        "max_slots",
        "Hk",
        "Hv",
        "C",
        "E_pool",
        "H_pool",
        "k_buf",
        "vb_buf",
        "d_buf",
        "T_diag",
        "T_top32",
        "nL_bot",
        "sch16",
        "g_buf",
        "b_buf",
        "pos",
        "H_u32",
        "k_u32",
        "vb_u32",
        "d_u32",
        "T_top32_u32",
        "nL_bot_u32",
        "sch16_u32",
    )

    def __init__(
        self,
        *,
        H_pool: torch.Tensor,
        k_buf: torch.Tensor,
        vb_buf: torch.Tensor,
        d_buf: torch.Tensor,
        T_diag: torch.Tensor,
        T_top32: torch.Tensor,
        nL_bot: torch.Tensor,
        sch16: torch.Tensor,
        g_buf: torch.Tensor,
        b_buf: torch.Tensor,
        E_pool: torch.Tensor | None = None,
        pos: torch.Tensor | None = None,
    ):
        self.max_slots = int(H_pool.shape[0])
        self.Hk = int(k_buf.shape[1])
        self.Hv = int(H_pool.shape[1])
        self.C = _C
        self.E_pool = E_pool
        self.H_pool = H_pool
        self.k_buf = k_buf
        self.vb_buf = vb_buf
        self.d_buf = d_buf
        self.T_diag = T_diag
        self.T_top32 = T_top32
        self.nL_bot = nL_bot
        self.sch16 = sch16
        self.g_buf = g_buf
        self.b_buf = b_buf
        self.pos = pos
        self.H_u32 = H_pool.view(torch.int32)
        self.k_u32 = k_buf.view(torch.int32)
        self.vb_u32 = vb_buf.view(torch.int32)
        self.d_u32 = d_buf.view(torch.int32)
        self.T_top32_u32 = T_top32.view(torch.int32)
        self.nL_bot_u32 = nL_bot.view(torch.int32)
        self.sch16_u32 = sch16.view(torch.int32)

    @staticmethod
    def arena_specs(*, rows: int, Hk: int, Hv: int) -> list[tuple[str, tuple[int, ...], torch.dtype]]:
        """Return ``(attr_name, shape, dtype)`` specs for sleep-arena or workspace allocation."""
        return [
            ("cwy_H_pool", (rows, Hv, _D, _D), torch.bfloat16),
            ("cwy_k_buf", (rows, Hk, _C, _D), torch.bfloat16),
            ("cwy_vb_buf", (rows, Hv, _C, _D), torch.bfloat16),
            ("cwy_d_buf", (rows, Hv, _C, _D), torch.bfloat16),
            ("cwy_T_diag", (rows, Hv, 16, 16), torch.float32),
            ("cwy_T_top32", (rows, Hv, 32, 32), torch.bfloat16),
            ("cwy_nL_bot", (rows, Hv, 32, 32), torch.bfloat16),
            ("cwy_sch16", (rows, Hv, 3, 16, 16), torch.bfloat16),
            ("cwy_g_buf", (rows, Hv, _C), torch.float32),
            ("cwy_b_buf", (rows, Hv, _C), torch.float32),
        ]

    @classmethod
    def allocate(
        cls,
        max_slots: int,
        Hk: int,
        Hv: int,
        device: torch.device,
        *,
        e_pool: torch.Tensor | None = None,
        alloc_e_pool: bool = True,
        alloc_pos: bool = True,
    ) -> "CausalWyDecodeState":
        specs = dict(
            (name, torch.zeros(shape, dtype=dtype, device=device))
            for name, shape, dtype in cls.arena_specs(rows=max_slots, Hk=Hk, Hv=Hv)
        )
        if e_pool is None and alloc_e_pool:
            e_pool = torch.zeros((max_slots, Hv, _D, _D), dtype=torch.float32, device=device)
        pos = torch.zeros((max_slots,), dtype=torch.int64, device=device) if alloc_pos else None
        return cls(
            H_pool=specs["cwy_H_pool"],
            k_buf=specs["cwy_k_buf"],
            vb_buf=specs["cwy_vb_buf"],
            d_buf=specs["cwy_d_buf"],
            T_diag=specs["cwy_T_diag"],
            T_top32=specs["cwy_T_top32"],
            nL_bot=specs["cwy_nL_bot"],
            sch16=specs["cwy_sch16"],
            g_buf=specs["cwy_g_buf"],
            b_buf=specs["cwy_b_buf"],
            E_pool=e_pool,
            pos=pos,
        )

    @classmethod
    def from_owner(cls, owner, *, e_pool: torch.Tensor | None = None, pos: torch.Tensor | None = None) -> "CausalWyDecodeState":
        return cls(
            H_pool=owner.cwy_H_pool,
            k_buf=owner.cwy_k_buf,
            vb_buf=owner.cwy_vb_buf,
            d_buf=owner.cwy_d_buf,
            T_diag=owner.cwy_T_diag,
            T_top32=owner.cwy_T_top32,
            nL_bot=owner.cwy_nL_bot,
            sch16=owner.cwy_sch16,
            g_buf=owner.cwy_g_buf,
            b_buf=owner.cwy_b_buf,
            E_pool=e_pool if e_pool is not None else getattr(owner, "entry_state", None),
            pos=pos if pos is not None else getattr(owner, "pos", None),
        )

    def zero_rows(self, rows_t: torch.Tensor) -> None:
        """Zero H_pool for cold rows (open-tail buffers are overwritten causally from j=0)."""
        if rows_t.numel() > 0:
            self.H_pool.index_fill_(0, rows_t, 0)

    def sync_h_from_e(
        self, rows_t: torch.Tensor, e_pool: torch.Tensor, state_rows_t: torch.Tensor
    ) -> None:
        """Populate ``H_pool[rows_t] = BF16(e_pool[state_rows_t])`` on prefix-cache hits."""
        if rows_t.numel() > 0:
            self.H_pool.index_copy_(0, rows_t, e_pool[state_rows_t].to(torch.bfloat16))


# ============================================================================
# CausalWyDecodeV35Sm100: Zero-TMEM Warp-MMA Decode + Inline j==63 Commit
# ============================================================================
class CausalWyDecodeV35Sm100:
    def __init__(self, Hk: int, Hv: int, *, sched_commit_first: bool = True):
        self.Hk = int(Hk)
        self.Hv = int(Hv)
        self.sched_commit_first = bool(sched_commit_first)

    @cute.jit
    def __call__(
        self,
        N: Int32,
        e_slot_stride_bytes: Int64,
        mY_u32: cute.Tensor,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mAlog: cute.Tensor,
        mDtb: cute.Tensor,
        mTailRows: cute.Tensor,   # [N] int64
        mStateRows: cute.Tensor,  # [N] int32
        mPosTable: cute.Tensor,   # [S_t] int64 (indexed by tail_row; READ-ONLY)
        mH_u32: cute.Tensor,
        mE_pool: cute.Tensor,
        mK_u32: cute.Tensor,
        mVb_u32: cute.Tensor,
        mD_u32: cute.Tensor,
        mTtop32_u32: cute.Tensor,
        mnLbot_u32: cute.Tensor,
        mSch16_u32: cute.Tensor,
        mTdiag: cute.Tensor,
        mGbuf: cute.Tensor,
        mBbuf: cute.Tensor,
        mOut_u32: cute.Tensor,
        stream,
    ):
        @cute.struct
        class ShmV35:
            sWork: cute.struct.Align[cute.struct.MemRange[Int32, 4096], 1024]  # 16 KB
            sK: cute.struct.Align[cute.struct.MemRange[Int32, 4096], 1024]     # 16 KB
            sGamma: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
            sBeta: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
            sScKb: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
            sGkk: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
            sGqk: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
            sL: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
            sM_u32: cute.struct.Align[cute.struct.MemRange[Int32, 32], 16]
            sTrow_u32: cute.struct.Align[cute.struct.MemRange[Int32, 32], 16]
            sW_u32: cute.struct.Align[cute.struct.MemRange[Int32, 64], 16]
            sQ_u32: cute.struct.Align[cute.struct.MemRange[Int32, 64], 16]
            sKcur_u32: cute.struct.Align[cute.struct.MemRange[Int32, 64], 16]
            sVbcur_u32: cute.struct.Align[cute.struct.MemRange[Int32, 64], 16]
            sIn: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]

        self.shared_storage = ShmV35
        self.kernel(
            N, e_slot_stride_bytes,
            mY_u32, mA, mB, mAlog, mDtb,
            mTailRows, mStateRows, mPosTable,
            mH_u32, mE_pool, mK_u32, mVb_u32, mD_u32,
            mTtop32_u32, mnLbot_u32, mSch16_u32, mTdiag,
            mGbuf, mBbuf, mOut_u32,
        ).launch(
            grid=(self.Hv, N, 1),
            block=(128, 1, 1),
            cluster=(1, 1, 1),
            smem=ShmV35.size_in_bytes(),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        N: Int32,
        e_slot_stride_bytes: Int64,
        mY_u32: cute.Tensor,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mAlog: cute.Tensor,
        mDtb: cute.Tensor,
        mTailRows: cute.Tensor,
        mStateRows: cute.Tensor,
        mPosTable: cute.Tensor,
        mH_u32: cute.Tensor,
        mE_pool: cute.Tensor,
        mK_u32: cute.Tensor,
        mVb_u32: cute.Tensor,
        mD_u32: cute.Tensor,
        mTtop32_u32: cute.Tensor,
        mnLbot_u32: cute.Tensor,
        mSch16_u32: cute.Tensor,
        mTdiag: cute.Tensor,
        mGbuf: cute.Tensor,
        mBbuf: cute.Tensor,
        mOut_u32: cute.Tensor,
    ):
        Hk_c = self.Hk
        Hv_c = self.Hv
        rep_c = Hv_c // Hk_c
        kd_u32 = Hk_c * 64
        vd_u32 = 2 * Hk_c * 64

        tidx, _, _ = cute.arch.thread_idx()
        i_hv, log_n, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = tidx & Int32(31)

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sIn = storage.sIn.get_tensor(cute.make_layout((4,)))

        # --------------------------------------------------------------------
        # Single-pass Wave-0 j == 63 Priority Scheduler (excludes null lanes)
        # --------------------------------------------------------------------
        i_n = log_n
        if cutlass.const_expr(self.sched_commit_first):
            if N > Int32(1) and N <= Int32(128):
                if warp_idx == Int32(0):
                    r0 = Int64(mTailRows[lane_idx]) if lane_idx < N else Int64(0)
                    sr0 = Int64(mStateRows[lane_idx]) if lane_idx < N else Int64(0)
                    ok0 = (lane_idx < N) and (r0 > Int64(0)) and (sr0 > Int64(0))
                    p0 = Int32(Int64(mPosTable[r0]) & Int64(63)) if ok0 else Int32(0)
                    v0 = _ballot_sync(Int32(1) if lane_idx < N else Int32(0))
                    m0 = _ballot_sync(Int32(1) if (ok0 and p0 == Int32(63)) else Int32(0))

                    i1 = Int32(32) + lane_idx
                    r1 = Int64(mTailRows[i1]) if i1 < N else Int64(0)
                    sr1 = Int64(mStateRows[i1]) if i1 < N else Int64(0)
                    ok1 = (i1 < N) and (r1 > Int64(0)) and (sr1 > Int64(0))
                    p1 = Int32(Int64(mPosTable[r1]) & Int64(63)) if ok1 else Int32(0)
                    v1 = _ballot_sync(Int32(1) if i1 < N else Int32(0))
                    m1 = _ballot_sync(Int32(1) if (ok1 and p1 == Int32(63)) else Int32(0))

                    i2 = Int32(64) + lane_idx
                    r2 = Int64(mTailRows[i2]) if i2 < N else Int64(0)
                    sr2 = Int64(mStateRows[i2]) if i2 < N else Int64(0)
                    ok2 = (i2 < N) and (r2 > Int64(0)) and (sr2 > Int64(0))
                    p2 = Int32(Int64(mPosTable[r2]) & Int64(63)) if ok2 else Int32(0)
                    v2 = _ballot_sync(Int32(1) if i2 < N else Int32(0))
                    m2 = _ballot_sync(Int32(1) if (ok2 and p2 == Int32(63)) else Int32(0))

                    i3 = Int32(96) + lane_idx
                    r3 = Int64(mTailRows[i3]) if i3 < N else Int64(0)
                    sr3 = Int64(mStateRows[i3]) if i3 < N else Int64(0)
                    ok3 = (i3 < N) and (r3 > Int64(0)) and (sr3 > Int64(0))
                    p3 = Int32(Int64(mPosTable[r3]) & Int64(63)) if ok3 else Int32(0)
                    v3 = _ballot_sync(Int32(1) if i3 < N else Int32(0))
                    m3 = _ballot_sync(Int32(1) if (ok3 and p3 == Int32(63)) else Int32(0))

                    if lane_idx == Int32(0):
                        c0 = _popc(m0); c1 = _popc(m1); c2 = _popc(m2); c3 = _popc(m3)
                        n_com = c0 + c1 + c2 + c3
                        if log_n < n_com:
                            r = log_n
                            if r < c0:
                                sIn[Int32(0)] = _fns(m0, r + Int32(1))
                            elif r < c0 + c1:
                                sIn[Int32(0)] = Int32(32) + _fns(m1, r - c0 + Int32(1))
                            elif r < c0 + c1 + c2:
                                sIn[Int32(0)] = Int32(64) + _fns(m2, r - c0 - c1 + Int32(1))
                            else:
                                sIn[Int32(0)] = Int32(96) + _fns(m3, r - c0 - c1 - c2 + Int32(1))
                        else:
                            q0 = v0 ^ m0; q1 = v1 ^ m1; q2 = v2 ^ m2; q3 = v3 ^ m3
                            d0c = _popc(q0); d1c = _popc(q1); d2c = _popc(q2)
                            r = log_n - n_com
                            if r < d0c:
                                sIn[Int32(0)] = _fns(q0, r + Int32(1))
                            elif r < d0c + d1c:
                                sIn[Int32(0)] = Int32(32) + _fns(q1, r - d0c + Int32(1))
                            elif r < d0c + d1c + d2c:
                                sIn[Int32(0)] = Int32(64) + _fns(q2, r - d0c - d1c + Int32(1))
                            else:
                                sIn[Int32(0)] = Int32(96) + _fns(q3, r - d0c - d1c - d2c + Int32(1))
                cute.arch.barrier()
                i_n = sIn[Int32(0)]

        row = Int64(mTailRows[i_n])
        state_row = Int64(mStateRows[i_n])

        # CTA-uniform null/padded lane guard (FULL CUDA Graph decode padding)
        if row <= Int64(0) or state_row <= Int64(0):
            if tidx < Int32(64):
                mOut_u32[i_n, i_hv, tidx] = Int32(0)
        else:
            i_hk = i_hv // Int32(rep_c)
            is_k_leader = (i_hv == i_hk * Int32(rep_c))
            j = Int32(Int64(mPosTable[row]) & Int64(63))
            kb = j >> Int32(4)
            jl = j & Int32(15)
            is_commit = (j == Int32(63))

            p_Work = Int32(storage.sWork.data_ptr().toint())
            p_K = Int32(storage.sK.data_ptr().toint())
            p_SchA = p_Work
            p_SchB = p_Work + Int32(4096)

            p_Kw0 = p_K + (warp_idx << Int32(12))
            p_Kw1 = p_Kw0 + Int32(2048)
            p_Wv0 = p_Work + (warp_idx << Int32(11))
            p_Wh0 = p_Work + Int32(8192) + (warp_idx << Int32(11))
            p_Wh1 = p_Work + (warp_idx << Int32(11))
            p_Wh2 = p_K + (warp_idx << Int32(11))
            p_Wh3 = p_K + Int32(8192) + (warp_idx << Int32(11))

            sTdiag = cute.make_tensor(
                cute.make_ptr(Float32, p_Work + Int32(12288), cute.AddressSpace.smem, assumed_align=16),
                cute.make_layout((16, 17), stride=(17, 1)),
            )
            sGamma = storage.sGamma.get_tensor(cute.make_layout((64,)))
            sBeta = storage.sBeta.get_tensor(cute.make_layout((64,)))
            sScKb = storage.sScKb.get_tensor(cute.make_layout((64,)))
            sGkk = storage.sGkk.get_tensor(cute.make_layout((64,)))
            sGqk = storage.sGqk.get_tensor(cute.make_layout((64,)))
            sL = storage.sL.get_tensor(cute.make_layout((64,)))
            sM_u32 = storage.sM_u32.get_tensor(cute.make_layout((32,)))
            sTrow_u32 = storage.sTrow_u32.get_tensor(cute.make_layout((32,)))
            sTrow_bf = cute.make_tensor(cute.recast_ptr(storage.sTrow_u32.data_ptr(), dtype=BFloat16), cute.make_layout((64,)))
            sM_bf = cute.make_tensor(cute.recast_ptr(storage.sM_u32.data_ptr(), dtype=BFloat16), cute.make_layout((64,)))
            sW_u32 = storage.sW_u32.get_tensor(cute.make_layout((64,)))
            sQ_u32 = storage.sQ_u32.get_tensor(cute.make_layout((64,)))
            sKcur_u32 = storage.sKcur_u32.get_tensor(cute.make_layout((64,)))
            sVbcur_u32 = storage.sVbcur_u32.get_tensor(cute.make_layout((64,)))
            sVbcur_bf = cute.make_tensor(cute.recast_ptr(storage.sVbcur_u32.data_ptr(), dtype=BFloat16), cute.make_layout((128,)))

            head_hv_idx = row * Int64(Hv_c) + Int64(i_hv)
            head_hk_idx = row * Int64(Hk_c) + Int64(i_hk)
            g_H_base = mH_u32.iterator.toint() + head_hv_idx * Int64(32768)
            g_E_base = mE_pool.iterator.toint() + state_row * e_slot_stride_bytes + Int64(i_hv) * Int64(65536)
            g_K_base = mK_u32.iterator.toint() + head_hk_idx * Int64(16384)
            g_Vb_base = mVb_u32.iterator.toint() + head_hv_idx * Int64(16384)
            g_D_base = mD_u32.iterator.toint() + head_hv_idx * Int64(16384)
            g_Ttop32_base = mTtop32_u32.iterator.toint() + head_hv_idx * Int64(2048)
            g_nLbot_base = mnLbot_u32.iterator.toint() + head_hv_idx * Int64(2048)

            gid = lane_idx >> Int32(2)
            tid4 = lane_idx & Int32(3)
            sub4 = lane_idx >> Int32(3)
            ld4_dr = (lane_idx & Int32(7)) + ((sub4 & Int32(1)) << Int32(3))
            ld4_dc = (sub4 >> Int32(1)) << Int32(3)
            ld2_dr = lane_idx & Int32(15)
            r_cp = lane_idx >> Int32(4)
            c8_cp = lane_idx & Int32(15)
            r_ldm = lane_idx & Int32(7)
            m_ldm = (lane_idx >> Int32(3)) & Int32(1)
            n_warp = warp_idx * Int32(32)

            # ================================================================
            # Step 0: Cycle-0 FULL-32KB Burst (j==0) or K_c Burst (j>0) + Norm
            # ================================================================
            if j == Int32(0):
                for nt_p in cutlass.range_constexpr(4):
                    p_dst_h = p_Wh0 if nt_p == 0 else (p_Wh1 if nt_p == 1 else (p_Wh2 if nt_p == 2 else p_Wh3))
                    n0_p = n_warp + Int32(nt_p * 8)
                    for p_r in cutlass.range_constexpr(4):
                        rl = Int32(p_r * 2) + r_cp
                        _cp_async_cg_16(
                            _sw128_8x128(p_dst_h, rl, c8_cp),
                            g_H_base + Int64(n0_p + rl) * Int64(256) + Int64(c8_cp) * Int64(16),
                        )
                    _cp_async_commit()
            else:
                n0_k = warp_idx * Int32(16)
                if n0_k <= j:
                    for p_r in cutlass.range_constexpr(4):
                        rl = Int32(p_r * 2) + r_cp
                        rk = n0_k + rl
                        sz = Int32(16) if rk < j else Int32(0)
                        _cp_async_cg_16_pred(
                            _sw128_8x128(p_Kw0, rl, c8_cp),
                            g_K_base + Int64(rk) * Int64(256) + Int64(c8_cp) * Int64(16),
                            sz,
                        )
                _cp_async_commit()
                if (n0_k + Int32(8)) <= j:
                    for p_r in cutlass.range_constexpr(4):
                        rl = Int32(p_r * 2) + r_cp
                        rk = n0_k + Int32(8) + rl
                        sz = Int32(16) if rk < j else Int32(0)
                        _cp_async_cg_16_pred(
                            _sw128_8x128(p_Kw1, rl, c8_cp),
                            g_K_base + Int64(rk) * Int64(256) + Int64(c8_cp) * Int64(16),
                            sz,
                        )
                _cp_async_commit()

            if warp_idx == Int32(0):
                qb = i_hk * Int32(64) + lane_idx * Int32(2)
                q0, q1 = _unpack_bf16x2(mY_u32[i_n, qb])
                q2, q3 = _unpack_bf16x2(mY_u32[i_n, qb + Int32(1)])
                y0, y1, y2, y3 = l2norm_warp_128_4elem(q0, q1, q2, q3, Float32(_INV_SQRT_128))
                sQ_u32[lane_idx * Int32(2)] = Int32(_pack_bf16x2(Float32(y0), Float32(y1)))
                sQ_u32[lane_idx * Int32(2) + Int32(1)] = Int32(_pack_bf16x2(Float32(y2), Float32(y3)))
            elif warp_idx == Int32(1):
                kb_u = Int32(kd_u32) + i_hk * Int32(64) + lane_idx * Int32(2)
                k0v, k1v = _unpack_bf16x2(mY_u32[i_n, kb_u])
                k2v, k3v = _unpack_bf16x2(mY_u32[i_n, kb_u + Int32(1)])
                y0, y1, y2, y3 = l2norm_warp_128_4elem(k0v, k1v, k2v, k3v, Float32(1.0))
                pk0 = Int32(_pack_bf16x2(Float32(y0), Float32(y1)))
                pk1 = Int32(_pack_bf16x2(Float32(y2), Float32(y3)))
                sKcur_u32[lane_idx * Int32(2)] = pk0
                sKcur_u32[lane_idx * Int32(2) + Int32(1)] = pk1
                if is_k_leader and (not is_commit):
                    mK_u32[row, i_hk, j, lane_idx * Int32(2)] = pk0
                    mK_u32[row, i_hk, j, lane_idx * Int32(2) + Int32(1)] = pk1
            elif warp_idx == Int32(2):
                for it in cutlass.range_constexpr(2):
                    idx = Int32(it * 32) + lane_idx
                    if idx < j:
                        gv = mGbuf[row, i_hv, idx]
                        bv = mBbuf[row, i_hv, idx]
                        sGamma[idx] = gv
                        sBeta[idx] = bv
                        sScKb[idx] = _mul_rn(bv, exp_decay(gv))
                    else:
                        sGamma[idx] = Float32(0.0)
                        sBeta[idx] = Float32(0.0)
                        sScKb[idx] = Float32(0.0)
                cute.arch.sync_warp()
                if lane_idx == Int32(0):
                    g_cur, beta_cur = compute_gate_and_beta(
                        mA[i_n, i_hv], mB[i_n, i_hv], Float32(mAlog[i_hv]), Float32(mDtb[i_hv])
                    )
                    prev_g = sGamma[j - Int32(1)] if j > Int32(0) else Float32(0.0)
                    gamma_cur = _add_rn(prev_g, g_cur)
                    sGamma[j] = gamma_cur
                    sBeta[j] = beta_cur
                    sScKb[j] = _mul_rn(beta_cur, exp_decay(gamma_cur))
                    if not is_commit:
                        mGbuf[row, i_hv, j] = gamma_cur
                        mBbuf[row, i_hv, j] = beta_cur
            else:
                if jl > Int32(0):
                    for it in cutlass.range_constexpr(8):
                        lin = Int32(it * 32) + lane_idx
                        r_d = lin >> Int32(4)
                        c_d = lin & Int32(15)
                        if r_d < jl:
                            if r_d == Int32(0):
                                sTdiag[r_d, c_d] = Float32(1.0) if c_d == Int32(0) else Float32(0.0)
                            else:
                                sTdiag[r_d, c_d] = mTdiag[row, i_hv, r_d, c_d]
            cute.arch.barrier()

            beta_j = sBeta[j]
            gamma_j = sGamma[j]
            eg_j = exp_decay(gamma_j)

            if tidx < Int32(64):
                vl, vh = _unpack_bf16x2(mY_u32[i_n, Int32(vd_u32) + i_hv * Int32(64) + tidx])
                pk_vb = Int32(
                    _pack_bf16x2(
                        Float32(_cvt_bf16_rn(_mul_rn(beta_j, vl))),
                        Float32(_cvt_bf16_rn(_mul_rn(beta_j, vh))),
                    )
                )
                sVbcur_u32[tidx] = pk_vb
                if not is_commit:
                    mVb_u32[row, i_hv, j, tidx] = pk_vb

            # ================================================================
            # FAST PATH: j == 0
            # ================================================================
            if j == Int32(0):
                sc0 = sScKb[Int32(0)]
                if tidx < Int32(64):
                    kl0, kh0 = _unpack_bf16x2(sKcur_u32[tidx])
                    sW_u32[tidx] = Int32(
                        _pack_bf16x2(
                            Float32(_cvt_bf16_rn(_mul_rn(sc0, kl0))),
                            Float32(_cvt_bf16_rn(_mul_rn(sc0, kh0))),
                        )
                    )
                if warp_idx == Int32(0):
                    d0 = Float32(0.0); d1 = Float32(0.0); d2 = Float32(0.0); d3 = Float32(0.0)
                    for k_blk in cutlass.range_constexpr(8):
                        k8 = Int32(k_blk * 8)
                        a0 = Uint32(sQ_u32[k8 + tid4]) if gid == Int32(1) else Uint32(0)
                        a2 = Uint32(sQ_u32[k8 + Int32(4) + tid4]) if gid == Int32(1) else Uint32(0)
                        b0 = Uint32(sKcur_u32[k8 + tid4]) if gid == Int32(0) else Uint32(0)
                        b1 = Uint32(sKcur_u32[k8 + Int32(4) + tid4]) if gid == Int32(0) else Uint32(0)
                        d0, d1, d2, d3 = _mma_m16n8k16_bf16(a0, Uint32(0), a2, Uint32(0), b0, b1, d0, d1, d2, d3)
                    if lane_idx == Int32(4):
                        sGqk[Int32(0)] = canonicalize_f32(d0)
                cute.arch.barrier()

                m00_f = Float32(_cvt_bf16_rn(_mul_rn(Float32(1.0), sGqk[Int32(0)])))

                for nt in cutlass.range_constexpr(4):
                    p_cur = p_Wh0 if nt == 0 else (p_Wh1 if nt == 1 else (p_Wh2 if nt == 2 else p_Wh3))
                    if cutlass.const_expr(nt == 0):
                        _cp_async_wait_group(3)
                    elif cutlass.const_expr(nt == 1):
                        _cp_async_wait_group(2)
                    elif cutlass.const_expr(nt == 2):
                        _cp_async_wait_group(1)
                    else:
                        _cp_async_wait_group(0)
                    cute.arch.sync_warp()

                    d0 = Float32(0.0); d1 = Float32(0.0); d2 = Float32(0.0); d3 = Float32(0.0)
                    for k_blk in cutlass.range_constexpr(8):
                        k8 = Int32(k_blk * 8)
                        a0 = Uint32(sW_u32[k8 + tid4]) if gid == Int32(0) else (Uint32(sQ_u32[k8 + tid4]) if gid == Int32(1) else Uint32(0))
                        a2 = Uint32(sW_u32[k8 + Int32(4) + tid4]) if gid == Int32(0) else (Uint32(sQ_u32[k8 + Int32(4) + tid4]) if gid == Int32(1) else Uint32(0))
                        b0m, b1m = _ldmatrix_x2(_sw128_8x128(p_cur, r_ldm, Int32(k_blk * 2) + m_ldm))
                        d0, d1, d2, d3 = _mma_m16n8k16_bf16(a0, Uint32(0), a2, Uint32(0), b0m, b1m, d0, d1, d2, d3)
                    o_in0 = cute.arch.shuffle_sync(canonicalize_f32(d0), lane_idx + Int32(4))
                    o_in1 = cute.arch.shuffle_sync(canonicalize_f32(d1), lane_idx + Int32(4))
                    if gid == Int32(0):
                        c_out = n_warp + Int32(nt * 8) + tid4 * Int32(2)
                        dc0 = _cvt_bf16_rn(_sub_rn(Float32(sVbcur_bf[c_out]), canonicalize_f32(d0)))
                        dc1 = _cvt_bf16_rn(_sub_rn(Float32(sVbcur_bf[c_out + Int32(1)]), canonicalize_f32(d1)))
                        mD_u32[row, i_hv, Int32(0), c_out >> Int32(1)] = Int32(_pack_bf16x2(Float32(dc0), Float32(dc1)))
                        oi0 = canonicalize_f32(_mul_rn(m00_f, Float32(dc0)))
                        oi1 = canonicalize_f32(_mul_rn(m00_f, Float32(dc1)))
                        mOut_u32[i_n, i_hv, c_out >> Int32(1)] = Int32(
                            _pack_bf16x2(_fma_rn(eg_j, o_in0, oi0), _fma_rn(eg_j, o_in1, oi1))
                        )

            # ================================================================
            # GENERAL PATH: j > 0
            # ================================================================
            else:
                n_w1 = warp_idx * Int32(16)
                for nt in cutlass.range_constexpr(2):
                    n0 = n_w1 + Int32(nt * 8)
                    p_cur = p_Kw0 if nt == 0 else p_Kw1
                    if cutlass.const_expr(nt == 0):
                        _cp_async_wait_group(1)
                    else:
                        _cp_async_wait_group(0)
                    cute.arch.sync_warp()
                    if n0 <= j:
                        if j >= n0 and j < n0 + Int32(8):
                            if lane_idx < Int32(16):
                                c8_p = lane_idx
                                _st_shared_v4_u32(
                                    _sw128_8x128(p_cur, j - n0, c8_p),
                                    sKcur_u32[c8_p * Int32(4)], sKcur_u32[c8_p * Int32(4) + Int32(1)],
                                    sKcur_u32[c8_p * Int32(4) + Int32(2)], sKcur_u32[c8_p * Int32(4) + Int32(3)],
                                )
                            cute.arch.sync_warp()
                        d0 = Float32(0.0); d1 = Float32(0.0); d2 = Float32(0.0); d3 = Float32(0.0)
                        for k_blk in cutlass.range_constexpr(8):
                            k8 = Int32(k_blk * 8)
                            a0 = Uint32(sKcur_u32[k8 + tid4]) if gid == Int32(0) else (Uint32(sQ_u32[k8 + tid4]) if gid == Int32(1) else Uint32(0))
                            a2 = Uint32(sKcur_u32[k8 + Int32(4) + tid4]) if gid == Int32(0) else (Uint32(sQ_u32[k8 + Int32(4) + tid4]) if gid == Int32(1) else Uint32(0))
                            b0m, b1m = _ldmatrix_x2(_sw128_8x128(p_cur, r_ldm, Int32(k_blk * 2) + m_ldm))
                            d0, d1, d2, d3 = _mma_m16n8k16_bf16(a0, Uint32(0), a2, Uint32(0), b0m, b1m, d0, d1, d2, d3)
                        c_out = n0 + tid4 * Int32(2)
                        if gid == Int32(0):
                            sGkk[c_out] = canonicalize_f32(d0)
                            sGkk[c_out + Int32(1)] = canonicalize_f32(d1)
                        elif gid == Int32(1):
                            sGqk[c_out] = canonicalize_f32(d0)
                            sGqk[c_out + Int32(1)] = canonicalize_f32(d1)
                cute.arch.barrier()

                if tidx < Int32(64):
                    eg = exp_decay(_sub_rn(gamma_j, sGamma[tidx])) if tidx <= j else Float32(0.0)
                    lv = _mul_rn(_mul_rn(beta_j, eg), sGkk[tidx]) if tidx < j else Float32(0.0)
                    sL[tidx] = lv
                    sM_bf[tidx] = _cvt_bf16_rn(_mul_rn(eg, sGqk[tidx])) if tidx <= j else BFloat16(0.0)
                    sTrow_bf[tidx] = BFloat16(0.0)
                    nl_v = _neg_f32(lv) if tidx < j else Float32(0.0)
                    nl_hi = cute.arch.shuffle_sync_bfly(nl_v, offset=1)
                    if (not is_commit) and ((tidx & Int32(1)) == Int32(0)):
                        pk_nl = Int32(_pack_bf16x2(nl_v, nl_hi))
                        if kb == Int32(1) and tidx < Int32(16):
                            mSch16_u32[row, i_hv, Int32(1), jl, tidx >> Int32(1)] = pk_nl
                        if kb >= Int32(2) and tidx < Int32(32):
                            mnLbot_u32[row, i_hv, j - Int32(32), tidx >> Int32(1)] = pk_nl
                        if kb == Int32(3) and tidx >= Int32(32) and tidx < Int32(48):
                            mSch16_u32[row, i_hv, Int32(2), jl, (tidx - Int32(32)) >> Int32(1)] = pk_nl
                cute.arch.barrier()

                # Step 2: Compact 5.5 KB Schur
                if tidx < Int32(16):
                    c_d = tidx
                    t_val = Float32(0.0)
                    if c_d == jl:
                        t_val = Float32(1.0)
                    elif c_d < jl:
                        t_val = _neg_f32(sL[kb * Int32(16) + c_d])
                        for m in cutlass.range(c_d + Int32(1), jl, unroll=1):
                            t_val = _fma_rn(_neg_f32(sL[kb * Int32(16) + m]), sTdiag[m, c_d], t_val)
                    if jl < Int32(15):
                        mTdiag[row, i_hv, jl, c_d] = t_val
                    sTrow_bf[kb * Int32(16) + c_d] = _cvt_bf16_rn(t_val) if c_d <= jl else BFloat16(0.0)
                cute.arch.barrier()
                if (not is_commit) and tidx < Int32(8):
                    if kb == Int32(0):
                        mTtop32_u32[row, i_hv, j, tidx] = sTrow_u32[tidx]
                    elif kb == Int32(1):
                        mTtop32_u32[row, i_hv, j, Int32(8) + tidx] = sTrow_u32[Int32(8) + tidx]
                    elif kb == Int32(2):
                        mSch16_u32[row, i_hv, Int32(0), jl, tidx] = sTrow_u32[Int32(16) + tidx]
                cute.arch.barrier()

                if kb == Int32(1) or kb == Int32(3):
                    blk_base = (kb - Int32(1)) * Int32(16)
                    r_s = tidx >> Int32(3)
                    c_s = (tidx & Int32(7)) * Int32(2)
                    pa = sTrow_u32[(kb * Int32(16) + c_s) >> Int32(1)] if r_s == Int32(0) else Int32(0)
                    _st_shared_u32(_sw128_64(p_SchA, r_s, c_s), pa)
                    pb = Int32(0)
                    if r_s < jl:
                        sl_nl = Int32(1) if kb == Int32(1) else Int32(2)
                        pb = mSch16_u32[row, i_hv, sl_nl, r_s, c_s >> Int32(1)]
                    elif r_s == jl:
                        pb = Int32(_pack_bf16x2(_neg_f32(sL[blk_base + c_s]), _neg_f32(sL[blk_base + c_s + Int32(1)])))
                    _st_shared_u32(_sw128_64(p_SchB, r_s, c_s), pb)
                    cute.arch.barrier()

                    if warp_idx < Int32(2):
                        nh = warp_idx * Int32(8)
                        a0, a1, a2, a3 = _ldmatrix_x4(_sw128_64(p_SchA, ld4_dr, ld4_dc))
                        b0m, b1m = _ldmatrix_x2_trans(_sw128_64(p_SchB, ld2_dr, nh))
                        d0m, d1m, d2m, d3m = _mma_m16n8k16_bf16(
                            a0, a1, a2, a3, b0m, b1m, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                        )
                        _stmatrix_x2(
                            _sw128_64(p_SchA, Int32(16) + ld2_dr, nh),
                            _pack_bf16x2(canonicalize_f32(d0m), canonicalize_f32(d1m)),
                            _pack_bf16x2(canonicalize_f32(d2m), canonicalize_f32(d3m)),
                        )
                    else:
                        t_w = tidx - Int32(64)
                        for it in cutlass.range_constexpr(2):
                            lin = Int32(it * 64) + t_w
                            rs2 = lin >> Int32(3)
                            cs2 = (lin & Int32(7)) * Int32(2)
                            tv2 = Int32(0)
                            if cs2 <= rs2:
                                if kb == Int32(1):
                                    if rs2 == Int32(0):
                                        tv2 = Int32(0x00003F80) if cs2 == Int32(0) else Int32(0)
                                    else:
                                        tv2 = mTtop32_u32[row, i_hv, rs2, cs2 >> Int32(1)]
                                        if cs2 == rs2:
                                            tv2 = tv2 & Int32(0x0000FFFF)
                                else:
                                    tv2 = mSch16_u32[row, i_hv, Int32(0), rs2, cs2 >> Int32(1)]
                                    if cs2 == rs2:
                                        tv2 = tv2 & Int32(0x0000FFFF)
                            _st_shared_u32(_sw128_64(p_SchB, Int32(16) + rs2, cs2), tv2)
                    cute.arch.barrier()

                    if warp_idx < Int32(2):
                        nh = warp_idx * Int32(8)
                        a0, a1, a2, a3 = _ldmatrix_x4(_sw128_64(p_SchA, Int32(16) + ld4_dr, ld4_dc))
                        b0m, b1m = _ldmatrix_x2_trans(_sw128_64(p_SchB, Int32(16) + ld2_dr, nh))
                        d0m, d1m, d2m, d3m = _mma_m16n8k16_bf16(
                            a0, a1, a2, a3, b0m, b1m, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                        )
                        if gid == Int32(0):
                            c_out = blk_base + nh + tid4 * Int32(2)
                            pk_t = Int32(_pack_bf16x2(canonicalize_f32(d0m), canonicalize_f32(d1m)))
                            sTrow_u32[c_out >> Int32(1)] = pk_t
                            if kb == Int32(1):
                                mTtop32_u32[row, i_hv, j, c_out >> Int32(1)] = pk_t
                    cute.arch.barrier()

                if kb >= Int32(2):
                    rs = tidx >> Int32(2)
                    c4 = tidx & Int32(3)
                    cs = c4 << Int32(3)
                    if rs < Int32(16):
                        pa0 = sTrow_u32[Int32(16) + c4 * Int32(4)] if rs == Int32(0) else Int32(0)
                        pa1 = sTrow_u32[Int32(16) + c4 * Int32(4) + Int32(1)] if rs == Int32(0) else Int32(0)
                        pa2 = sTrow_u32[Int32(16) + c4 * Int32(4) + Int32(2)] if rs == Int32(0) else Int32(0)
                        pa3 = sTrow_u32[Int32(16) + c4 * Int32(4) + Int32(3)] if rs == Int32(0) else Int32(0)
                        _st_shared_v4_u32(_sw128_64(p_SchA, rs, cs), pa0, pa1, pa2, pa3)
                    j_bot = j - Int32(32)
                    nb0 = Uint32(0); nb1 = Uint32(0); nb2 = Uint32(0); nb3 = Uint32(0)
                    if rs < j_bot:
                        nb0, nb1, nb2, nb3 = _ld_global_v4_u32(
                            g_nLbot_base + Int64(rs) * Int64(64) + Int64(c4) * Int64(16)
                        )
                    elif rs == j_bot:
                        nb0 = _pack_bf16x2(_neg_f32(sL[cs]), _neg_f32(sL[cs + Int32(1)]))
                        nb1 = _pack_bf16x2(_neg_f32(sL[cs + Int32(2)]), _neg_f32(sL[cs + Int32(3)]))
                        nb2 = _pack_bf16x2(_neg_f32(sL[cs + Int32(4)]), _neg_f32(sL[cs + Int32(5)]))
                        nb3 = _pack_bf16x2(_neg_f32(sL[cs + Int32(6)]), _neg_f32(sL[cs + Int32(7)]))
                    _st_shared_v4_u32(_sw128_64(p_SchB, rs, cs), nb0, nb1, nb2, nb3)
                    cute.arch.barrier()

                    n_col = warp_idx * Int32(8)
                    d0m = Float32(0.0); d1m = Float32(0.0); d2m = Float32(0.0); d3m = Float32(0.0)
                    a0, a1, a2, a3 = _ldmatrix_x4(_sw128_64(p_SchA, ld4_dr, ld4_dc))
                    b0m, b1m = _ldmatrix_x2_trans(_sw128_64(p_SchB, ld2_dr, n_col))
                    d0m, d1m, d2m, d3m = _mma_m16n8k16_bf16(a0, a1, a2, a3, b0m, b1m, d0m, d1m, d2m, d3m)
                    if kb == Int32(3):
                        a0, a1, a2, a3 = _ldmatrix_x4(_sw128_64(p_SchA, ld4_dr, Int32(16) + ld4_dc))
                        b0m, b1m = _ldmatrix_x2_trans(_sw128_64(p_SchB, Int32(16) + ld2_dr, n_col))
                        d0m, d1m, d2m, d3m = _mma_m16n8k16_bf16(a0, a1, a2, a3, b0m, b1m, d0m, d1m, d2m, d3m)
                    _stmatrix_x2(
                        _sw128_64(p_SchA, Int32(16) + ld2_dr, n_col),
                        _pack_bf16x2(canonicalize_f32(d0m), canonicalize_f32(d1m)),
                        _pack_bf16x2(canonicalize_f32(d2m), canonicalize_f32(d3m)),
                    )
                    cute.arch.barrier()

                    tb0 = Uint32(0); tb1 = Uint32(0); tb2 = Uint32(0); tb3 = Uint32(0)
                    if rs == Int32(0):
                        tb0 = Uint32(0x00003F80) if c4 == Int32(0) else Uint32(0)
                    elif cs <= rs:
                        tb0, tb1, tb2, tb3 = _ld_global_v4_u32(
                            g_Ttop32_base + Int64(rs) * Int64(64) + Int64(c4) * Int64(16)
                        )
                        if cs == rs:
                            tb0 = tb0 & Uint32(0x0000FFFF); tb1 = Uint32(0); tb2 = Uint32(0); tb3 = Uint32(0)
                        elif cs + Int32(2) > rs:
                            tb1 = Uint32(0); tb2 = Uint32(0); tb3 = Uint32(0)
                        elif cs + Int32(2) == rs:
                            tb1 = tb1 & Uint32(0x0000FFFF); tb2 = Uint32(0); tb3 = Uint32(0)
                        elif cs + Int32(4) > rs:
                            tb2 = Uint32(0); tb3 = Uint32(0)
                        elif cs + Int32(4) == rs:
                            tb2 = tb2 & Uint32(0x0000FFFF); tb3 = Uint32(0)
                        elif cs + Int32(6) > rs:
                            tb3 = Uint32(0)
                        elif cs + Int32(6) == rs:
                            tb3 = tb3 & Uint32(0x0000FFFF)
                    _st_shared_v4_u32(_sw128_64(p_SchB, rs, cs), tb0, tb1, tb2, tb3)
                    cute.arch.barrier()

                    d0m = Float32(0.0); d1m = Float32(0.0); d2m = Float32(0.0); d3m = Float32(0.0)
                    if warp_idx < Int32(2):
                        a0, a1, a2, a3 = _ldmatrix_x4(_sw128_64(p_SchA, Int32(16) + ld4_dr, ld4_dc))
                        b0m, b1m = _ldmatrix_x2_trans(_sw128_64(p_SchB, ld2_dr, n_col))
                        d0m, d1m, d2m, d3m = _mma_m16n8k16_bf16(a0, a1, a2, a3, b0m, b1m, d0m, d1m, d2m, d3m)
                        a0, a1, a2, a3 = _ldmatrix_x4(_sw128_64(p_SchA, Int32(16) + ld4_dr, Int32(16) + ld4_dc))
                        b0m, b1m = _ldmatrix_x2_trans(_sw128_64(p_SchB, Int32(16) + ld2_dr, n_col))
                        d0m, d1m, d2m, d3m = _mma_m16n8k16_bf16(a0, a1, a2, a3, b0m, b1m, d0m, d1m, d2m, d3m)
                    else:
                        a0, a1, a2, a3 = _ldmatrix_x4(_sw128_64(p_SchA, Int32(16) + ld4_dr, Int32(16) + ld4_dc))
                        b0m, b1m = _ldmatrix_x2_trans(_sw128_64(p_SchB, Int32(16) + ld2_dr, n_col))
                        d0m, d1m, d2m, d3m = _mma_m16n8k16_bf16(a0, a1, a2, a3, b0m, b1m, d0m, d1m, d2m, d3m)
                    if gid == Int32(0):
                        c_out = n_col + tid4 * Int32(2)
                        sTrow_u32[c_out >> Int32(1)] = Int32(_pack_bf16x2(canonicalize_f32(d0m), canonicalize_f32(d1m)))
                    cute.arch.barrier()

                # ------------------------------------------------------------
                # Step 3: Zero-barrier SMEM-K_c MMA 2 + Warp-private V_b MMA 3
                # + Early prefetch of H_c[nt=0] into p_Wh0
                # ------------------------------------------------------------
                col_byte_off = Int64(warp_idx * Int32(64) + tid4 * Int32(16))
                c8_sK = warp_idx * Int32(4) + tid4
                p_Kb_w = p_Wv0
                p_Vb_w = p_Wv0 + Int32(1024)

                for p_r in cutlass.range_constexpr(4):
                    rl = Int32(p_r * 2) + r_cp
                    _cp_async_cg_16(
                        _sw128_8x128(p_Wh0, rl, c8_cp),
                        g_H_base + Int64(n_warp + rl) * Int64(256) + Int64(c8_cp) * Int64(16),
                    )

                w_acc0 = cute.make_rmem_tensor((4,), Float32); w_acc0.fill(Float32(0.0))
                w_acc1 = cute.make_rmem_tensor((4,), Float32); w_acc1.fill(Float32(0.0))
                u_acc0 = cute.make_rmem_tensor((4,), Float32); u_acc0.fill(Float32(0.0))
                u_acc1 = cute.make_rmem_tensor((4,), Float32); u_acc1.fill(Float32(0.0))

                for k_blk in cutlass.range(0, kb + Int32(1), unroll=1):
                    k0 = k_blk * Int32(16)
                    k8 = k_blk * Int32(8)
                    a0 = Uint32(sTrow_u32[k8 + tid4]) if gid == Int32(0) else Uint32(0)
                    a2 = Uint32(sTrow_u32[k8 + Int32(4) + tid4]) if gid == Int32(0) else Uint32(0)

                    for half8 in cutlass.range_constexpr(2):
                        rl = Int32(half8 * 8) + gid
                        rk = k0 + rl
                        sz_v = Int32(16) if rk < j else Int32(0)
                        _cp_async_cg_16_pred(
                            _sw64_32(p_Vb_w, rl, tid4),
                            g_Vb_base + Int64(rk) * Int64(256) + col_byte_off,
                            sz_v,
                        )
                    _cp_async_commit()

                    p_sK_blk = p_K + (k_blk << Int32(12))
                    for half8 in cutlass.range_constexpr(2):
                        rl = Int32(half8 * 8) + gid
                        rk = k0 + rl
                        if rk <= j:
                            sc_r = sScKb[rk]
                            kv0, kv1, kv2, kv3 = _ld_shared_v4_u32(_sw128_8x128(p_sK_blk + Int32(half8 * 2048), gid, c8_sK))
                            xl0, xh0 = _unpack_bf16x2(kv0); o0 = _pack_bf16x2(Float32(_cvt_bf16_rn(_mul_rn(sc_r, xl0))), Float32(_cvt_bf16_rn(_mul_rn(sc_r, xh0))))
                            xl1, xh1 = _unpack_bf16x2(kv1); o1 = _pack_bf16x2(Float32(_cvt_bf16_rn(_mul_rn(sc_r, xl1))), Float32(_cvt_bf16_rn(_mul_rn(sc_r, xh1))))
                            xl2, xh2 = _unpack_bf16x2(kv2); o2 = _pack_bf16x2(Float32(_cvt_bf16_rn(_mul_rn(sc_r, xl2))), Float32(_cvt_bf16_rn(_mul_rn(sc_r, xh2))))
                            xl3, xh3 = _unpack_bf16x2(kv3); o3 = _pack_bf16x2(Float32(_cvt_bf16_rn(_mul_rn(sc_r, xl3))), Float32(_cvt_bf16_rn(_mul_rn(sc_r, xh3))))
                            _st_shared_v4_u32(_sw64_32(p_Kb_w, rl, tid4), o0, o1, o2, o3)
                        else:
                            _st_shared_v4_u32(_sw64_32(p_Kb_w, rl, tid4), Int32(0), Int32(0), Int32(0), Int32(0))
                    cute.arch.sync_warp()
                    for nt in cutlass.range_constexpr(4):
                        b0_2, b1_2 = _ldmatrix_x2_trans(_sw64_32(p_Kb_w, ld2_dr, Int32(nt)))
                        w0, w1, _, _ = _mma_m16n8k16_bf16(a0, Int32(0), a2, Int32(0), b0_2, b1_2, w_acc0[nt], w_acc1[nt], Float32(0.0), Float32(0.0))
                        w_acc0[nt] = w0; w_acc1[nt] = w1

                    _cp_async_wait_group(0)
                    if j >= k0 and j < k0 + Int32(16):
                        if gid == Int32(0):
                            bu = warp_idx * Int32(16) + tid4 * Int32(4)
                            _st_shared_v4_u32(
                                _sw64_32(p_Vb_w, j - k0, tid4),
                                sVbcur_u32[bu], sVbcur_u32[bu + Int32(1)], sVbcur_u32[bu + Int32(2)], sVbcur_u32[bu + Int32(3)],
                            )
                    cute.arch.sync_warp()
                    for nt in cutlass.range_constexpr(4):
                        b0_3, b1_3 = _ldmatrix_x2_trans(_sw64_32(p_Vb_w, ld2_dr, Int32(nt)))
                        u0, u1, _, _ = _mma_m16n8k16_bf16(a0, Int32(0), a2, Int32(0), b0_3, b1_3, u_acc0[nt], u_acc1[nt], Float32(0.0), Float32(0.0))
                        u_acc0[nt] = u0; u_acc1[nt] = u1
                    cute.arch.sync_warp()

                if gid == Int32(0):
                    for nt in cutlass.range_constexpr(4):
                        u_idx = warp_idx * Int32(16) + Int32(nt * 4) + tid4
                        sW_u32[u_idx] = Int32(_pack_bf16x2(canonicalize_f32(w_acc0[nt]), canonicalize_f32(w_acc1[nt])))
                        u_acc0[nt] = Float32(_cvt_bf16_rn(canonicalize_f32(u_acc0[nt])))
                        u_acc1[nt] = Float32(_cvt_bf16_rn(canonicalize_f32(u_acc1[nt])))
                _cp_async_commit()
                cute.arch.barrier()

                # ------------------------------------------------------------
                # Step 4 + Step 5 (+ Step 6 inline commit at j == 63)
                # ------------------------------------------------------------
                o_in0_arr = cute.make_rmem_tensor((4,), Float32)
                o_in1_arr = cute.make_rmem_tensor((4,), Float32)
                oi0_arr = cute.make_rmem_tensor((4,), Float32); oi0_arr.fill(Float32(0.0))
                oi1_arr = cute.make_rmem_tensor((4,), Float32); oi1_arr.fill(Float32(0.0))

                if not is_commit:
                    for nt_p in cutlass.range_constexpr(1, 4):
                        p_dst_h = p_Wh1 if nt_p == 1 else (p_Wh2 if nt_p == 2 else p_Wh3)
                        n0_p = n_warp + Int32(nt_p * 8)
                        for p_r in cutlass.range_constexpr(4):
                            rl = Int32(p_r * 2) + r_cp
                            _cp_async_cg_16(
                                _sw128_8x128(p_dst_h, rl, c8_cp),
                                g_H_base + Int64(n0_p + rl) * Int64(256) + Int64(c8_cp) * Int64(16),
                            )
                        _cp_async_commit()

                    for nt in cutlass.range_constexpr(4):
                        p_cur = p_Wh0 if nt == 0 else (p_Wh1 if nt == 1 else (p_Wh2 if nt == 2 else p_Wh3))
                        if cutlass.const_expr(nt == 0):
                            _cp_async_wait_group(3)
                        elif cutlass.const_expr(nt == 1):
                            _cp_async_wait_group(2)
                        elif cutlass.const_expr(nt == 2):
                            _cp_async_wait_group(1)
                        else:
                            for half8 in cutlass.range_constexpr(2):
                                rl = Int32(half8 * 8) + gid
                                sz_d = Int32(16) if rl < j else Int32(0)
                                _cp_async_cg_16_pred(
                                    _sw64_32(p_Wh0, rl, tid4),
                                    g_D_base + Int64(rl) * Int64(256) + col_byte_off,
                                    sz_d,
                                )
                            _cp_async_commit()
                            _cp_async_wait_group(1)
                        cute.arch.sync_warp()

                        d0 = Float32(0.0); d1 = Float32(0.0); d2 = Float32(0.0); d3 = Float32(0.0)
                        for k_blk in cutlass.range_constexpr(8):
                            k8 = Int32(k_blk * 8)
                            a0 = Uint32(sW_u32[k8 + tid4]) if gid == Int32(0) else (Uint32(sQ_u32[k8 + tid4]) if gid == Int32(1) else Uint32(0))
                            a2 = Uint32(sW_u32[k8 + Int32(4) + tid4]) if gid == Int32(0) else (Uint32(sQ_u32[k8 + Int32(4) + tid4]) if gid == Int32(1) else Uint32(0))
                            b0m, b1m = _ldmatrix_x2(_sw128_8x128(p_cur, r_ldm, Int32(k_blk * 2) + m_ldm))
                            d0, d1, d2, d3 = _mma_m16n8k16_bf16(a0, Uint32(0), a2, Uint32(0), b0m, b1m, d0, d1, d2, d3)
                        o_in0_arr[nt] = cute.arch.shuffle_sync(canonicalize_f32(d0), lane_idx + Int32(4))
                        o_in1_arr[nt] = cute.arch.shuffle_sync(canonicalize_f32(d1), lane_idx + Int32(4))
                        if gid == Int32(0):
                            dc0 = _cvt_bf16_rn(_sub_rn(u_acc0[nt], canonicalize_f32(d0)))
                            dc1 = _cvt_bf16_rn(_sub_rn(u_acc1[nt], canonicalize_f32(d1)))
                            pk_d = Int32(_pack_bf16x2(Float32(dc0), Float32(dc1)))
                            u_idx = warp_idx * Int32(16) + Int32(nt * 4) + tid4
                            mD_u32[row, i_hv, j, u_idx] = pk_d
                            sVbcur_u32[u_idx] = pk_d

                    for k_blk in cutlass.range(0, kb + Int32(1), unroll=1):
                        k0 = k_blk * Int32(16)
                        k8 = k_blk * Int32(8)
                        p_cur_d = p_Wh0 if ((k_blk & Int32(1)) == Int32(0)) else p_Wh1
                        p_nxt_d = p_Wh1 if ((k_blk & Int32(1)) == Int32(0)) else p_Wh0
                        if k_blk < kb:
                            kn = (k_blk + Int32(1)) * Int32(16)
                            for half8 in cutlass.range_constexpr(2):
                                rl = Int32(half8 * 8) + gid
                                rk_n = kn + rl
                                szn = Int32(16) if rk_n < j else Int32(0)
                                _cp_async_cg_16_pred(
                                    _sw64_32(p_nxt_d, rl, tid4),
                                    g_D_base + Int64(rk_n) * Int64(256) + col_byte_off,
                                    szn,
                                )
                            _cp_async_commit()
                            _cp_async_wait_group(1)
                        else:
                            _cp_async_wait_group(0)

                        if j >= k0 and j < k0 + Int32(16):
                            if gid == Int32(0):
                                bu = warp_idx * Int32(16) + tid4 * Int32(4)
                                _st_shared_v4_u32(
                                    _sw64_32(p_cur_d, j - k0, tid4),
                                    sVbcur_u32[bu], sVbcur_u32[bu + Int32(1)], sVbcur_u32[bu + Int32(2)], sVbcur_u32[bu + Int32(3)],
                                )
                        cute.arch.sync_warp()

                        a0 = Uint32(sM_u32[k8 + tid4]) if gid == Int32(0) else Uint32(0)
                        a2 = Uint32(sM_u32[k8 + Int32(4) + tid4]) if gid == Int32(0) else Uint32(0)
                        for nt in cutlass.range_constexpr(4):
                            b0_5, b1_5 = _ldmatrix_x2_trans(_sw64_32(p_cur_d, ld2_dr, Int32(nt)))
                            ov0, ov1, _, _ = _mma_m16n8k16_bf16(a0, Int32(0), a2, Int32(0), b0_5, b1_5, oi0_arr[nt], oi1_arr[nt], Float32(0.0), Float32(0.0))
                            oi0_arr[nt] = ov0; oi1_arr[nt] = ov1
                        cute.arch.sync_warp()

                    if gid == Int32(0):
                        for nt in cutlass.range_constexpr(4):
                            u_idx = warp_idx * Int32(16) + Int32(nt * 4) + tid4
                            mOut_u32[i_n, i_hv, u_idx] = Int32(
                                _pack_bf16x2(
                                    _fma_rn(eg_j, o_in0_arr[nt], canonicalize_f32(oi0_arr[nt])),
                                    _fma_rn(eg_j, o_in1_arr[nt], canonicalize_f32(oi1_arr[nt])),
                                )
                            )
                else:
                    # j == 63 inline commit path (sK stays resident; D_c coalesced -> sWork)
                    for nt in cutlass.range_constexpr(4):
                        p_cur = p_Wh0 if (nt % 2 == 0) else p_Wh1
                        p_nxt = p_Wh1 if (nt % 2 == 0) else p_Wh0
                        if cutlass.const_expr(nt < 3):
                            n_nx = n_warp + Int32((nt + 1) * 8)
                            for p_r in cutlass.range_constexpr(4):
                                rl = Int32(p_r * 2) + r_cp
                                _cp_async_cg_16(
                                    _sw128_8x128(p_nxt, rl, c8_cp),
                                    g_H_base + Int64(n_nx + rl) * Int64(256) + Int64(c8_cp) * Int64(16),
                                )
                            _cp_async_commit()
                            _cp_async_wait_group(1)
                        else:
                            _cp_async_wait_group(0)
                        cute.arch.sync_warp()

                        d0 = Float32(0.0); d1 = Float32(0.0); d2 = Float32(0.0); d3 = Float32(0.0)
                        for k_blk in cutlass.range_constexpr(8):
                            k8 = Int32(k_blk * 8)
                            a0 = Uint32(sW_u32[k8 + tid4]) if gid == Int32(0) else (Uint32(sQ_u32[k8 + tid4]) if gid == Int32(1) else Uint32(0))
                            a2 = Uint32(sW_u32[k8 + Int32(4) + tid4]) if gid == Int32(0) else (Uint32(sQ_u32[k8 + Int32(4) + tid4]) if gid == Int32(1) else Uint32(0))
                            b0m, b1m = _ldmatrix_x2(_sw128_8x128(p_cur, r_ldm, Int32(k_blk * 2) + m_ldm))
                            d0, d1, d2, d3 = _mma_m16n8k16_bf16(a0, Uint32(0), a2, Uint32(0), b0m, b1m, d0, d1, d2, d3)
                        o_in0_arr[nt] = cute.arch.shuffle_sync(canonicalize_f32(d0), lane_idx + Int32(4))
                        o_in1_arr[nt] = cute.arch.shuffle_sync(canonicalize_f32(d1), lane_idx + Int32(4))
                        if gid == Int32(0):
                            dc0 = _cvt_bf16_rn(_sub_rn(u_acc0[nt], canonicalize_f32(d0)))
                            dc1 = _cvt_bf16_rn(_sub_rn(u_acc1[nt], canonicalize_f32(d1)))
                            sVbcur_u32[warp_idx * Int32(16) + Int32(nt * 4) + tid4] = Int32(_pack_bf16x2(Float32(dc0), Float32(dc1)))

                    cute.arch.barrier()

                    r8_ld2 = ld2_dr & Int32(7)
                    sub_off_ld2 = Int32(0) if ld2_dr < Int32(8) else Int32(2048)
                    for p_r in cutlass.range_constexpr(2):
                        rl = warp_idx * Int32(4) + Int32(p_r * 2) + r_cp
                        _cp_async_cg_16_pred(
                            _sw128_8x128(p_Work + ((rl >> Int32(3)) << Int32(11)), rl & Int32(7), c8_cp),
                            g_D_base + Int64(rl) * Int64(256) + Int64(c8_cp) * Int64(16),
                            Int32(16),
                        )
                    _cp_async_commit()

                    for k_blk in cutlass.range_constexpr(4):
                        k8 = Int32(k_blk * 8)
                        p_dc_cur = p_Work + Int32(k_blk * 4096)
                        if cutlass.const_expr(k_blk < 3):
                            kn = Int32((k_blk + 1) * 16)
                            p_dc_nxt = p_Work + Int32((k_blk + 1) * 4096)
                            for p_r in cutlass.range_constexpr(2):
                                rl = warp_idx * Int32(4) + Int32(p_r * 2) + r_cp
                                rkn = kn + rl
                                szn = Int32(16) if rkn < Int32(63) else Int32(0)
                                _cp_async_cg_16_pred(
                                    _sw128_8x128(p_dc_nxt + ((rl >> Int32(3)) << Int32(11)), rl & Int32(7), c8_cp),
                                    g_D_base + Int64(rkn) * Int64(256) + Int64(c8_cp) * Int64(16),
                                    szn,
                                )
                            _cp_async_commit()
                            _cp_async_wait_group(1)
                        else:
                            _cp_async_wait_group(0)
                            if tidx < Int32(16):
                                _st_shared_v4_u32(
                                    _sw128_8x128(p_dc_cur + Int32(2048), Int32(7), tidx),
                                    sVbcur_u32[tidx * Int32(4)], sVbcur_u32[tidx * Int32(4) + Int32(1)],
                                    sVbcur_u32[tidx * Int32(4) + Int32(2)], sVbcur_u32[tidx * Int32(4) + Int32(3)],
                                )
                        cute.arch.barrier()

                        a0 = Uint32(sM_u32[k8 + tid4]) if gid == Int32(0) else Uint32(0)
                        a2 = Uint32(sM_u32[k8 + Int32(4) + tid4]) if gid == Int32(0) else Uint32(0)
                        for nt in cutlass.range_constexpr(4):
                            b0_5, b1_5 = _ldmatrix_x2_trans(
                                _sw128_8x128(p_dc_cur + sub_off_ld2, r8_ld2, warp_idx * Int32(4) + Int32(nt))
                            )
                            ov0, ov1, _, _ = _mma_m16n8k16_bf16(a0, Int32(0), a2, Int32(0), b0_5, b1_5, oi0_arr[nt], oi1_arr[nt], Float32(0.0), Float32(0.0))
                            oi0_arr[nt] = ov0; oi1_arr[nt] = ov1

                    if gid == Int32(0):
                        for nt in cutlass.range_constexpr(4):
                            u_idx = warp_idx * Int32(16) + Int32(nt * 4) + tid4
                            mOut_u32[i_n, i_hv, u_idx] = Int32(
                                _pack_bf16x2(
                                    _fma_rn(eg_j, o_in0_arr[nt], canonicalize_f32(oi0_arr[nt])),
                                    _fma_rn(eg_j, o_in1_arr[nt], canonicalize_f32(oi1_arr[nt])),
                                )
                            )
                    if tidx < Int32(64):
                        sL[tidx] = exp_decay(_sub_rn(gamma_j, sGamma[tidx]))
                    cute.arch.barrier()

                    # In-place D_c -> D_tilde scaling inside sWork
                    for ch in cutlass.range_constexpr(8):
                        lin = Int32(ch * 128) + tidx
                        rk = lin >> Int32(4)
                        c8 = lin & Int32(15)
                        sc_r = sL[rk]
                        addr = _sw128_8x128(p_Work + ((rk >> Int32(3)) << Int32(11)), rk & Int32(7), c8)
                        dv0, dv1, dv2, dv3 = _ld_shared_v4_u32(addr)
                        xl0, xh0 = _unpack_bf16x2(dv0); o0 = _pack_bf16x2(Float32(_cvt_bf16_rn(_mul_rn(sc_r, xl0))), Float32(_cvt_bf16_rn(_mul_rn(sc_r, xh0))))
                        xl1, xh1 = _unpack_bf16x2(dv1); o1 = _pack_bf16x2(Float32(_cvt_bf16_rn(_mul_rn(sc_r, xl1))), Float32(_cvt_bf16_rn(_mul_rn(sc_r, xh1))))
                        xl2, xh2 = _unpack_bf16x2(dv2); o2 = _pack_bf16x2(Float32(_cvt_bf16_rn(_mul_rn(sc_r, xl2))), Float32(_cvt_bf16_rn(_mul_rn(sc_r, xh2))))
                        xl3, xh3 = _unpack_bf16x2(dv3); o3 = _pack_bf16x2(Float32(_cvt_bf16_rn(_mul_rn(sc_r, xl3))), Float32(_cvt_bf16_rn(_mul_rn(sc_r, xh3))))
                        _st_shared_v4_u32(addr, o0, o1, o2, o3)
                    cute.arch.barrier()

                    # Zero-barrier-loop E_pool (FP32) + H_pool (BF16) update
                    half8_a = (sub4 >> Int32(1)) << Int32(11)
                    r8_a = lane_idx & Int32(7)
                    m_bit_a = sub4 & Int32(1)
                    e0_lo = cute.make_rmem_tensor((4,), Float32)
                    e0_hi = cute.make_rmem_tensor((4,), Float32)
                    e1_lo = cute.make_rmem_tensor((4,), Float32)
                    e1_hi = cute.make_rmem_tensor((4,), Float32)

                    for m_blk in cutlass.range(0, 8, unroll=1):
                        r0_g = m_blk * Int32(16) + gid
                        r1_g = r0_g + Int32(8)
                        row_e0 = g_E_base + Int64(r0_g) * Int64(512)
                        row_e1 = g_E_base + Int64(r1_g) * Int64(512)
                        for nt in cutlass.range_constexpr(4):
                            c_el = n_warp + Int32(nt * 8) + tid4 * Int32(2)
                            e0_lo[nt], e0_hi[nt] = _ld_global_cs_v2_f32(row_e0 + Int64(c_el) * Int64(4))
                            e1_lo[nt], e1_hi[nt] = _ld_global_cs_v2_f32(row_e1 + Int64(c_el) * Int64(4))

                        w_acc0.fill(Float32(0.0)); w_acc1.fill(Float32(0.0))
                        u_acc0.fill(Float32(0.0)); u_acc1.fill(Float32(0.0))
                        for k_blk in cutlass.range_constexpr(4):
                            a0, a1, a2, a3 = _ldmatrix_x4_trans(
                                _sw128_8x128(p_Work + Int32(k_blk * 4096) + half8_a, r8_a, m_blk * Int32(2) + m_bit_a)
                            )
                            p_sK_k = p_K + Int32(k_blk * 4096) + sub_off_ld2
                            for nt in cutlass.range_constexpr(4):
                                b0c, b1c = _ldmatrix_x2_trans(
                                    _sw128_8x128(p_sK_k, r8_ld2, warp_idx * Int32(4) + Int32(nt))
                                )
                                mc0, mc1, mc2, mc3 = _mma_m16n8k16_bf16(
                                    a0, a1, a2, a3, b0c, b1c,
                                    w_acc0[nt], w_acc1[nt], u_acc0[nt], u_acc1[nt],
                                )
                                w_acc0[nt] = mc0; w_acc1[nt] = mc1; u_acc0[nt] = mc2; u_acc1[nt] = mc3

                        row_h0 = g_H_base + Int64(r0_g) * Int64(256)
                        row_h1 = g_H_base + Int64(r1_g) * Int64(256)
                        for nt in cutlass.range_constexpr(4):
                            c_el = n_warp + Int32(nt * 8) + tid4 * Int32(2)
                            ne0_lo = _fma_rn(eg_j, e0_lo[nt], canonicalize_f32(w_acc0[nt]))
                            ne0_hi = _fma_rn(eg_j, e0_hi[nt], canonicalize_f32(w_acc1[nt]))
                            ne1_lo = _fma_rn(eg_j, e1_lo[nt], canonicalize_f32(u_acc0[nt]))
                            ne1_hi = _fma_rn(eg_j, e1_hi[nt], canonicalize_f32(u_acc1[nt]))
                            _st_global_cs_v2_f32(row_e0 + Int64(c_el) * Int64(4), ne0_lo, ne0_hi)
                            _st_global_cs_v2_f32(row_e1 + Int64(c_el) * Int64(4), ne1_lo, ne1_hi)
                            _st_global_cs_u32(row_h0 + Int64(c_el) * Int64(2), _pack_bf16x2(ne0_lo, ne0_hi))
                            _st_global_cs_u32(row_h1 + Int64(c_el) * Int64(2), _pack_bf16x2(ne1_lo, ne1_hi))


# ============================================================================
# Race-Free Post-Step Position & LRU Advance Kernel (1-CTA, Graph-Safe)
# ============================================================================
class _CausalWyAdvancePosSm100:
    def __init__(self, has_lu: bool = False):
        self.has_lu = bool(has_lu)

    @cute.jit
    def __call__(
        self,
        N: Int32,
        mTailRows: cute.Tensor,  # [N] int64
        mPosTable: cute.Tensor,  # [S_t] int64
        mLastUsed: cute.Tensor,  # [S_t] int64
        mClock: cute.Tensor,     # [1] int64
        stream,
    ):
        grid_x = (N + Int32(127)) // Int32(128)
        self.kernel(N, mTailRows, mPosTable, mLastUsed, mClock).launch(
            grid=(grid_x, 1, 1),
            block=(128, 1, 1),
            cluster=(1, 1, 1),
            smem=0,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        N: Int32,
        mTailRows: cute.Tensor,
        mPosTable: cute.Tensor,
        mLastUsed: cute.Tensor,
        mClock: cute.Tensor,
    ):
        bid, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        i_n = bid * Int32(128) + tidx
        if i_n < N:
            r = Int64(mTailRows[i_n])
            if r > Int64(0):
                mPosTable[r] = mPosTable[r] + Int64(1)
                if cutlass.const_expr(self.has_lu):
                    mLastUsed[r] = mClock[Int32(0)]


# ============================================================================
# AOT-Cached Compile Helpers (exported for tools/precompile_kernels.py)
# ============================================================================
@lru_cache(maxsize=32)
def _compile_causal_wy_decode_sm100(
    Hk: int,
    Hv: int,
    sched_commit_first: bool,
    a_log_bf16: bool = False,
    dt_bias_bf16: bool = False,
):
    dev = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(dev):
        conv_d = 2 * Hk * _D + Hv * _D
        y = torch.empty((2, conv_d), dtype=torch.bfloat16, device=dev)
        a = torch.empty((2, Hv), dtype=torch.bfloat16, device=dev)
        b = torch.empty((2, Hv), dtype=torch.bfloat16, device=dev)
        al = torch.empty((Hv,), dtype=torch.bfloat16 if a_log_bf16 else torch.float32, device=dev)
        db = torch.empty((Hv,), dtype=torch.bfloat16 if dt_bias_bf16 else torch.float32, device=dev)
        trows = torch.zeros((2,), dtype=torch.int64, device=dev)
        srows = torch.zeros((2,), dtype=torch.int32, device=dev)
        st = CausalWyDecodeState.allocate(2, Hk, Hv, dev, alloc_e_pool=False, alloc_pos=True)
        out = torch.empty((2, Hv, _D), dtype=torch.bfloat16, device=dev)

        op = CausalWyDecodeV35Sm100(Hk=Hk, Hv=Hv, sched_commit_first=sched_commit_first)
        return load_or_compile_cute_aot(
            key_parts=(
                "gdn_causal_wy_decode_v35_sm100_v1",
                Hk, Hv, sched_commit_first, a_log_bf16, dt_bias_bf16,
            ),
            source_files=_AOT_SOURCES,
            compile_options=_DECODE_COMPILE_OPTS,
            enable_tvm_ffi=True,
            build_fn=lambda: cute.compile(
                op,
                Int32(2), Int64(Hv * _D * _D * 4),
                mark_compact_2d(y.view(torch.int32), 16),
                mark_compact_2d(a, 2),
                mark_compact_2d(b, 2),
                mark_compact_1d(al, 4),
                mark_compact_1d(db, 4),
                mark_compact_1d(trows, 8),
                mark_compact_1d(srows, 4),
                mark_compact_1d(st.pos, 8),
                mark_compact_4d(st.H_u32, 16),
                _make_pitched_e_fake(Hv),
                mark_compact_4d(st.k_u32, 16),
                mark_compact_4d(st.vb_u32, 16),
                mark_compact_4d(st.d_u32, 16),
                mark_compact_4d(st.T_top32_u32, 16),
                mark_compact_4d(st.nL_bot_u32, 16),
                mark_compact_5d(st.sch16_u32, 16),
                mark_compact_4d(st.T_diag, 16),
                mark_compact_3d(st.g_buf, 4),
                mark_compact_3d(st.b_buf, 4),
                mark_compact_3d(out.view(torch.int32), 16),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options=_DECODE_COMPILE_OPTS,
            ),
        )


@lru_cache(maxsize=4)
def _compile_causal_wy_advance_pos_sm100(has_lu: bool):
    dev = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(dev):
        trows = torch.zeros((2,), dtype=torch.int64, device=dev)
        pos = torch.zeros((2,), dtype=torch.int64, device=dev)
        lu = torch.zeros((2,), dtype=torch.int64, device=dev)
        clk = torch.zeros((1,), dtype=torch.int64, device=dev)
        op = _CausalWyAdvancePosSm100(has_lu=has_lu)
        return load_or_compile_cute_aot(
            key_parts=("gdn_causal_wy_advance_pos_sm100_v1", has_lu),
            source_files=_AOT_SOURCES,
            compile_options=_DECODE_COMPILE_OPTS,
            enable_tvm_ffi=True,
            build_fn=lambda: cute.compile(
                op,
                Int32(2),
                mark_compact_1d(trows, 8),
                mark_compact_1d(pos, 8),
                mark_compact_1d(lu, 8),
                mark_compact_1d(clk, 8),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options=_DECODE_COMPILE_OPTS,
            ),
        )


# ============================================================================
# Public Eligibility & Launcher
# ============================================================================
def causal_wy_decode_eligible(
    y: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    e_pool: torch.Tensor,
    Hk: int,
    Hv: int,
) -> bool:
    """Return True iff SM100 Causal-WY C=64 decode v3.5s is eligible."""
    if not y.is_cuda or not is_sm100(y):
        return False
    if y.ndim != 2 or a.ndim != 2 or b.shape != a.shape:
        return False
    N, D = y.shape
    if N <= 0 or Hk <= 0 or Hv <= 0 or Hv % Hk != 0:
        return False
    if D != 2 * Hk * _D + Hv * _D or a.shape != (N, Hv):
        return False
    if y.dtype != torch.bfloat16 or a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        return False
    if A_log.dtype not in (torch.float32, torch.bfloat16) or dt_bias.dtype not in (
        torch.float32,
        torch.bfloat16,
    ):
        return False
    if (
        e_pool.dtype != torch.float32
        or e_pool.ndim != 4
        or tuple(e_pool.shape[1:]) != (Hv, _D, _D)
        or e_pool.stride()[1:] != (_D * _D, _D, 1)
        or e_pool.stride(0) < Hv * _D * _D
        or e_pool.stride(0) % 4 != 0
        or e_pool.data_ptr() % 16 != 0
    ):
        return False
    return True


def causal_wy_decode_step(
    y: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    state: CausalWyDecodeState,
    e_pool: torch.Tensor,
    tail_rows: torch.Tensor,
    state_rows: torch.Tensor,
    pos_table: torch.Tensor,
    last_used: torch.Tensor | None = None,
    clock: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    advance_pos: bool = True,
    sched_commit_first: bool | None = None,
) -> torch.Tensor:
    """Run SM100 Causal-WY C=64 Decode v3.5s (+ race-free pos/LRU advance if requested)."""
    dev = y.device
    torch.cuda.set_device(dev)

    N = int(y.shape[0])
    Hk = state.Hk
    Hv = state.Hv

    y_c = y if (y.is_contiguous() and y.data_ptr() % 16 == 0) else y.clone(memory_format=torch.contiguous_format)
    a_c = a if a.is_contiguous() else a.contiguous()
    b_c = b if b.is_contiguous() else b.contiguous()
    al_c = A_log.detach().reshape(Hv)
    db_c = dt_bias.detach().reshape(Hv)
    if not al_c.is_contiguous():
        al_c = al_c.contiguous()
    if not db_c.is_contiguous():
        db_c = db_c.contiguous()

    trows = tail_rows if (tail_rows.dtype == torch.int64 and tail_rows.is_contiguous()) else tail_rows.to(torch.int64).contiguous()
    srows = state_rows if (state_rows.dtype == torch.int32 and state_rows.is_contiguous()) else state_rows.to(torch.int32).contiguous()
    pos_c = pos_table if (pos_table.dtype == torch.int64 and pos_table.is_contiguous()) else pos_table.to(torch.int64).contiguous()

    need_copy_out = False
    if output is None:
        out_c = torch.empty((N, Hv, _D), dtype=torch.bfloat16, device=dev)
        out_ret = out_c
    else:
        out_ret = output
        if output.shape == (N, Hv, _D) and output.is_contiguous() and output.data_ptr() % 16 == 0:
            out_c = output
        else:
            out_c = torch.empty((N, Hv, _D), dtype=torch.bfloat16, device=dev)
            need_copy_out = True

    sched = (N * Hv <= 2048) if sched_commit_first is None else bool(sched_commit_first)
    f_dec = _compile_causal_wy_decode_sm100(
        Hk, Hv, sched, al_c.dtype == torch.bfloat16, db_c.dtype == torch.bfloat16
    )
    e_slot_stride_bytes = int(e_pool.stride(0)) * 4
    f_dec(
        N,
        e_slot_stride_bytes,
        y_c.view(torch.int32),
        a_c,
        b_c,
        al_c,
        db_c,
        trows,
        srows,
        pos_c,
        state.H_u32,
        e_pool,
        state.k_u32,
        state.vb_u32,
        state.d_u32,
        state.T_top32_u32,
        state.nL_bot_u32,
        state.sch16_u32,
        state.T_diag,
        state.g_buf,
        state.b_buf,
        out_c.view(torch.int32),
    )

    if advance_pos:
        has_lu = last_used is not None and clock is not None
        f_adv = _compile_causal_wy_advance_pos_sm100(has_lu)
        lu_arg = last_used if has_lu else pos_c
        clk_arg = clock.view(1) if has_lu else pos_c[:1]
        f_adv(N, trows, pos_c, lu_arg, clk_arg)

    if need_copy_out:
        out_ret.copy_(out_c)
    return out_ret
