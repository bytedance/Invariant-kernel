# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Blackwell (SM100/SM103) 0-SM VMM CE + 1-hop SM-P2P + NVL72 cross-host EP fast path.

Extracted from the Campaign 1227 Blackwell 3D track so ``ep_all2all.py`` preserves the full
upstream ``v0.2.0`` backward/FP8-dedup/K=6/SiTU contract untouched while dispatching verified
0-ULP forward waves (8xB200, 2x4 GB300 NVL72, 4xGB300, 32xB200 hierarchical) through the
Blackwell VMM CE + 1-hop engine.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field, replace
import inspect
import mmap
import os
from pathlib import Path
import secrets
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import weakref
import torch
import torch.distributed as dist
import triton
import triton.language as tl
from ..arch import cute_compile_options, is_sm100, is_sm103, sm_count
from ..cute_aot_cache import load_or_compile_cute_aot
from ..dist_p2p import (
    SYMM_NUM_SLOTS,
    SymmP2PPool,
    SymmSlotRing,
    _collective_all_ok,
    align_up,
)
from .gather_combine import _gather_combine_k8_1d
from .sm100_swiglu import (
    _HAS_QUACK_SM100,
    _ep_leaf_bucket,
    _ep_tree_1d_launch_cfg,
    _ep_tree_k10_compact_reduce,
    _patch_quack_sm100,
    _quack_gi,
    _quack_sm100_config,
    _sm100_sort_v2_scan_cu,
    _validate_ep_tree_combine_args,
    infer_geometry,
    sm100_cast_expert_weights_bf16,
    sm100_swiglu_moe_combine_slots,
    sm100_swiglu_moe_forward,
    sm100_swiglu_moe_forward_routed,
)
from .sm100_swiglu_backward import (
    _HAS_QUACK_BWD,
    _gather_combine_k10_1d,
    _quack_gemm_tuned,
    _select_dswiglu_epi,
    _sm100_gemm_config,
    sm100_swiglu_moe_backward,
)
from .triton_sort import _fwd_keyed_add, _sort_v2_counts_to_cu_kernel

from .ep_all2all import (
    _EP_SIG_BYTES,
    _META_RECV_STARTS_OFF,
    _SIG_CONS_OFF,
    _SIG_PROD_OFF,
    _SIG_STREAM_META_OFF,
    _SM100_EP_CUTE_LOCK,
    _SMETA_SEND_SLOT_COUNTS,
    _SMETA_SEND_SLOT_STARTS,
    _SMETA_SEND_TOK_COUNTS,
    _SMETA_SEND_TOK_STARTS,
    _STREAM_MAX_CTAS_PER_PEER,
    _STREAM_META_STRIDE,
    _STREAM_PAYLOAD_BYTES,
    _STREAM_THREADS,
    _STREAM_WARPS,
    _STREAM_WAVE_MAX_SLOTS,
    _SymmEPWorkspace,
    _TRITON_FAST_LAUNCH_CACHE,
    _can_use_direct_quack_dedup,
    _can_use_sm100_fp8_prequant_gather,
    _compute_overlap_dg_sms,
    _ep_counts_to_cu_fp8_meta_kernel,
    _ep_dedup_hist_kernel,
    _ep_dedup_recv_sort_hist_kernel,
    _ep_dedup_recv_sort_scan_cols_kernel,
    _ep_dedup_recv_sort_scan_cu_kernel,
    _ep_dedup_recv_sort_scatter_kernel,
    _ep_expand_x_uniq_for_fallback_kernel,
    _ep_p2p_combine_generic_kernel,
    _ep_p2p_combine_k10_ep_tree_kernel,
    _ep_p2p_combine_k10_kernel,
    _ep_p2p_combine_k8_kernel,
    _ep_remote_leaf_reduce_k10_kernel,
    _ep_stream_zero_meta_kernel,
    _fp8_ep_gather_prequant_a1_kernel,
    _fp8_ep_quant_pack_local_kernel,
    _fp8_ep_quant_scatter_a1_kernel,
    _fp8_ep_swiglu_quant_kernel,
    _fp8_packed_row_layout,
    _fp8_padded_rows_bound,
    _get_fp8_moe_grouped_ops,
    _get_fp8_moe_num_sms_ops,
    _get_fp8_moe_ops,
    _get_sm100_ep_remote_leaf_reduce_k10_runner,
    _get_sm100_fp8_ep_gather_prequant_a1_runner,
    _get_sm100_fp8_ep_quant_pack_local_runner,
    _get_sm100_fp8_ep_quant_scatter_a1_runner,
    _get_sm100_fp8_ep_swiglu_quant_runner,
    _join_deferred_shared_leaves,
    _launch_deferred_shared_leaves,
    _launch_p2p_stream_transfer,
    _prepare_single_fp8_weight,
    _run_stream_wave_combine,
    _select_fp8_swq_bm,
    _sm100_ep_cute_cache,
    _stream_sort_recv_slots,
    _unpack_shared_mlp_result,
    _validate_ep_fp8_args,
    _validate_ep_tree_args,
)

_ENABLE_BW_CE_CROSS_HOST: bool = True


_BW_CE_MAX_DISP_SLOTS: int = 2


_BW_CE_MAX_COMB_SLOTS: int = 2


_BW_CE_MAX_PAYLOAD_SLOTS: int = _BW_CE_MAX_DISP_SLOTS + _BW_CE_MAX_COMB_SLOTS  # 0..1 disp, 2..3 comb


_BW_CE_MAX_META_SLOTS: int = 2  # 4..5 slot_meta (16B/slot) ping-pong


_BW_CE_MAX_SEND_STAGES: int = 2


_BW_CE_MAX_SLOTS: int = _BW_CE_MAX_PAYLOAD_SLOTS + _BW_CE_MAX_META_SLOTS


_BW_CE_SIG_BYTES: int = 8192


_BW_CE_SIG_SLOT_STRIDE: int = 128  # 16 ranks * 8 B stride (uint32 mailboxes)


_BW_CE_ACK_BASE_OFF: int = _BW_CE_MAX_PAYLOAD_SLOTS * _BW_CE_SIG_SLOT_STRIDE  # 512..1023 payload ACKs


_BW_CE_SM1HOP_SIG_OFF: int = 1024  # 1024..1535 direct 1-hop SM P2P CTA barriers (8*16*4B)


_BW_CE_SM1HOP_WIDE_SIG_OFF: int = 1536  # 1536..3583 wide 1-hop SM P2P barriers (8*64*4B)


_BW_CE_PROBE_SCRATCH_OFF: int = 4088  # isolated tail 8 B for one-time signal backend probe


_BW_CE_META_SIG_BASE_OFF: int = 4096  # 4096..4351 slot_meta epochs (2 slots * 128 B)


_BW_CE_META_ACK_BASE_OFF: int = 4352  # 4352..4607 slot_meta ACKs (2 slots * 128 B)


_BW_CE_MAX_TOTAL_BYTES: int = 4096 * 1024 * 1024  # <= 4.0 GiB/GPU hard cap


_HLEAF_K10_BLOCK_H: int = 512


_HLEAF_K10_NUM_WARPS: int = 4


_BW_CE_TIERS: tuple[tuple[int, int, int], ...] = (
    (2, 2, 2),
    (2, 2, 1),
    (2, 1, 2),
    (2, 1, 1),
)


_BW_CE_ALLOC_ALIGN: int = 16 * 1024 * 1024


_BW_CE_SIG_RING: int = 256


_C_SIZE_4 = ctypes.c_size_t(4)  # ring for race-free 4B H2D->D2D epoch writes up to _CE_MAX_SAFE_EPOCH


_CE_MAX_SAFE_EPOCH: int = 0x7FFFFFF0


_BW_CE_WAVE_CAP_EP4_SM103: int = 655360


_BW_CE_SKIP_SHAPES_CAP: int = 64


_CE_CUDA_DRV_LIB: Any = None


def _load_ce_cuda_drv() -> Any | None:
    """Lazily load libcuda.so.1 CE memcpy and StreamMemOps symbols (no libcudart/IPC)."""
    global _CE_CUDA_DRV_LIB
    if _CE_CUDA_DRV_LIB is False:
        return None
    if _CE_CUDA_DRV_LIB is not None:
        return _CE_CUDA_DRV_LIB
    try:
        lib = ctypes.CDLL("libcuda.so.1")
        lib.cuMemcpyDtoDAsync_v2.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
        ]
        lib.cuMemcpyDtoDAsync_v2.restype = ctypes.c_int
        lib.cuMemcpyHtoDAsync_v2.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
        ]
        lib.cuMemcpyHtoDAsync_v2.restype = ctypes.c_int
        lib.cuStreamWriteValue32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ]
        lib.cuStreamWriteValue32.restype = ctypes.c_int
        lib.cuStreamWaitValue32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ]
        lib.cuStreamWaitValue32.restype = ctypes.c_int
        _CE_CUDA_DRV_LIB = lib
        return lib
    except Exception:
        _CE_CUDA_DRV_LIB = False
        return None


@triton.jit(do_not_specialize=["sig_off_words", "target_epoch"])
def _ce_wait_all_kernel(
    sig_local_ptr,
    sig_off_words,
    target_epoch,
    RANK: tl.constexpr,
    EP_SIZE: tl.constexpr,
) -> None:
    """1-CTA 1-warp volatile spin-wait + sys-acquire fence for GPUs lacking StreamMemOps (rc=801)."""
    if target_epoch <= 0:
        return
    base = sig_local_ptr + sig_off_words
    # For EP_SIZE <= 8, polling one peer word at a time keeps a single outstanding
    # FABRIC/L2 read stream. Defer nanosleep.u32 until verified on Triton 3.6/3.8 sm_100a/103a.
    for peer in tl.static_range(0, EP_SIZE):
        if peer != RANK:
            addr = base + peer * 2
            while tl.load(addr, volatile=True) < target_epoch:
                pass
    tl.debug_barrier()
    for peer in tl.static_range(0, EP_SIZE):
        if peer != RANK:
            addr = base + peer * 2
            tl.atomic_add(addr, 0, sem="acquire", scope="sys")


@triton.jit(do_not_specialize=["sig_off_words", "target_epoch"])
def _ce_ack_all_kernel(
    peer_sig_ptrs_dev,
    sig_off_words,
    target_epoch,
    RANK: tl.constexpr,
    EP_SIZE: tl.constexpr,
) -> None:
    """1-CTA 1-warp consumer-done ACK release broadcast (1 launch, zero ctypes loop)."""
    if target_epoch <= 0:
        return
    for peer in tl.static_range(0, EP_SIZE):
        if peer != RANK:
            peer_ptr = tl.load(peer_sig_ptrs_dev + peer).to(tl.pointer_type(tl.int32))
            tl.atomic_xchg(peer_ptr + sig_off_words + RANK * 2, target_epoch, sem="release", scope="sys")


@triton.jit
def _ep_ce_gather_rows_kernel(
    src_ptr,
    idx_ptr,
    dst_ptr,
    counts_ptr,
    starts_ptr,
    EP_SIZE: tl.constexpr,
    ROW_I32: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    """Persistent GPU-bounded int32 row packer into CE send_stage (zero D2H sync)."""
    total_rows = (
        tl.load(starts_ptr + (EP_SIZE - 1)) + tl.load(counts_ptr + (EP_SIZE - 1))
    ).to(tl.int64)
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64)
    row = pid
    while row < total_rows:
        src_row = tl.load(idx_ptr + row).to(tl.int64)
        src_base = src_ptr + src_row * ROW_I32
        dst_base = dst_ptr + row * ROW_I32
        c = 0
        while c < ROW_I32:
            offs = c + tl.arange(0, BLOCK_C)
            m = offs < ROW_I32
            tl.store(dst_base + offs, tl.load(src_base + offs, mask=m), mask=m)
            c += BLOCK_C
        row += stride


class _BlackwellVmmCeEngine:
    """Single-stream Blackwell VMM Copy Engine (CE_1S) with 2+2 ping-pong slots & dual signaling."""

    def __init__(self, ws: "_SymmEPWorkspace", ep_group: dist.ProcessGroup) -> None:
        lib = _load_ce_cuda_drv()
        assert lib is not None
        self.libcuda = lib
        self._ws_ref = weakref.ref(ws)
        self.ep_group = ep_group
        self.ep_size = ws.ep_size
        self.rank = ws.rank
        self.device = ws.device
        self.pool: SymmP2PPool | None = None
        self.n_disp_slots = 0
        self.n_comb_slots = 0
        self.n_meta_slots = 0
        self.n_send_stages = 0
        self.disp_cap = 0
        self.comb_cap = 0
        self.meta_cap = 0
        self.send_stage_cap = 0
        self.sig_base = 0
        self.slot_u8: list[torch.Tensor | None] = [None] * _BW_CE_MAX_SLOTS
        self.peer_slot_ptrs: list[list[int]] = [[0] * self.ep_size for _ in range(_BW_CE_MAX_SLOTS)]
        self.peer_slot_ptrs_dev: list[torch.Tensor | None] = [None] * _BW_CE_MAX_SLOTS
        self.peer_sig_ptrs: list[int] = [0] * self.ep_size
        self.peer_sig_ptrs_dev: torch.Tensor | None = None
        self.sm1hop_epoch: int = 0
        self.local_sig_i32: torch.Tensor | None = None
        self.use_ce_4b_sig: bool | None = None
        self.epochs = [0] * _BW_CE_MAX_SLOTS
        self.ack_target = [0] * _BW_CE_MAX_SLOTS
        # Dual hi-pri CE streams eliminate EP8 tail stalls/starvation (B200/NVL72 -280..-1024us);
        # EP4 keeps a single default-priority stream so _ce_wait_all never preempts local compute (+32..+55us).
        if self.ep_size >= 8:
            _, hi_pri = torch.cuda.Stream.priority_range()
            self.disp_stream = torch.cuda.Stream(device=ws.device, priority=hi_pri)
            self.comb_stream = torch.cuda.Stream(device=ws.device, priority=hi_pri)
        else:
            self.disp_stream = torch.cuda.Stream(device=ws.device)
            self.comb_stream = self.disp_stream
        self.stream = self.comb_stream
        self.ev_disp_done = [torch.cuda.Event() for _ in range(_BW_CE_MAX_DISP_SLOTS)]
        self.ev_disp_send_done = [torch.cuda.Event() for _ in range(_BW_CE_MAX_DISP_SLOTS)]
        self.ev_comb_done = [torch.cuda.Event() for _ in range(_BW_CE_MAX_COMB_SLOTS)]
        self.ev_go_slot = [torch.cuda.Event() for _ in range(_BW_CE_MAX_SLOTS)]
        self.ev_cons_done = [torch.cuda.Event() for _ in range(_BW_CE_MAX_SLOTS)]
        self._cons_done_rec = [False] * _BW_CE_MAX_SLOTS
        self.ev_comb_send_done = [torch.cuda.Event() for _ in range(_BW_CE_MAX_COMB_SLOTS)]
        self.ev_meta_recv_done = [torch.cuda.Event() for _ in range(_BW_CE_MAX_META_SLOTS)]
        self.ev_send_stage_done = [torch.cuda.Event() for _ in range(_BW_CE_MAX_SEND_STAGES)]
        self.ev_w0_go = torch.cuda.Event()
        self.ev_w0_comm = torch.cuda.Event()
        self.ev_in_ready = torch.cuda.Event()
        self.ev_prep_done = [torch.cuda.Event() for _ in range(2)]
        self.ev_c_go = torch.cuda.Event()
        self.ev_c_done = torch.cuda.Event()
        self.ev_drain = [torch.cuda.Event() for _ in range(2)]
        self._send_stage_used = [False] * _BW_CE_MAX_SEND_STAGES
        self.send_stage: list[torch.Tensor | None] = [None] * _BW_CE_MAX_SEND_STAGES
        meta_len = 8 * self.ep_size + 2 + 2 * self.ep_size * self.ep_size
        self.h_meta = [torch.empty((meta_len,), dtype=torch.int32, pin_memory=True) for _ in range(2)]
        self.ev_meta_d2h = [torch.cuda.Event() for _ in range(2)]
        self._sig_ring_h: torch.Tensor | None = None
        self._sig_ring_d: torch.Tensor | None = None
        self._sig_ring_evs: list[torch.cuda.Event] = []
        self._sig_ring_used: list[bool] = []
        self._sig_ring_seq = 0
        self._closed = False
        self._finalizer = weakref.finalize(self, self._cleanup_views, self.slot_u8)
        self._preload_meta_matrix_kernel(ws)

    @staticmethod
    def _cleanup_views(slot_views: list[torch.Tensor | None]) -> None:
        for i in range(len(slot_views)):
            slot_views[i] = None

    def _preload_meta_matrix_kernel(self, ws: "_SymmEPWorkspace") -> None:
        if self.device.type != "cuda" or torch.cuda.is_current_stream_capturing():
            return
        ep_pow2 = max(2, triton.next_power_of_2(self.ep_size))
        dummy = torch.empty(
            (8 * self.ep_size + 2 + 2 * self.ep_size * self.ep_size,),
            dtype=torch.int32,
            device=self.device,
        )
        with torch.cuda.device(self.device):
            for meta_slot in (0, 1):
                meta_base_off = _SIG_STREAM_META_OFF + meta_slot * _STREAM_META_STRIDE
                _ep_stream_compute_recv_meta_kernel[(1,)](
                    ws.sig_ptrs_dev,
                    dummy,
                    MY_RANK=self.rank,
                    EP_SIZE=self.ep_size,
                    EP_POW2=ep_pow2,
                    TOK_COUNTS_OFF=meta_base_off + _SMETA_SEND_TOK_COUNTS,
                    SLOT_COUNTS_OFF=meta_base_off + _SMETA_SEND_SLOT_COUNTS,
                    TOK_STARTS_OFF=meta_base_off + _SMETA_SEND_TOK_STARTS,
                    SLOT_STARTS_OFF=meta_base_off + _SMETA_SEND_SLOT_STARTS,
                    WRITE_ALL_TOK=True,
                    num_warps=1,
                )
            torch.cuda.current_stream(self.device).synchronize()  # host-sync-ok: one-time CE meta kernel preload

    def ready(self) -> bool:
        return (not self._closed) and max(self.epochs) < _CE_MAX_SAFE_EPOCH

    def _probe_signal_backend(self) -> bool:
        """Unanimously probe StreamMemOps vs 4B cuMemcpyDtoDAsync_v2 + 1-CTA volatile wait."""
        assert self.local_sig_i32 is not None
        rk = self.rank
        ep = self.ep_size
        peer = (rk + max(1, ep // 2)) % ep
        scratch_off = _BW_CE_PROBE_SCRATCH_OFF
        sp = ctypes.c_void_p(int(self.stream.cuda_stream))
        local_memops_ok = False
        try:
            with torch.cuda.device(self.device):
                rc_w = int(self.libcuda.cuStreamWriteValue32(
                    sp, ctypes.c_void_p(self.peer_sig_ptrs[peer] + scratch_off), 1, 0,
                ))
                rc_wt = int(self.libcuda.cuStreamWaitValue32(
                    sp, ctypes.c_void_p(self.peer_sig_ptrs[rk] + scratch_off), 0, 0,
                ))
                self.stream.synchronize()  # host-sync-ok: one-time StreamMemOps probe
                local_memops_ok = (rc_w == 0 and rc_wt == 0)
        except Exception:
            local_memops_ok = False

        all_memops_ok = _collective_all_ok(self.ep_group, self.device, local_memops_ok)
        self.local_sig_i32[scratch_off >> 2 : _BW_CE_SIG_BYTES >> 2].zero_()
        torch.cuda.synchronize(self.device)  # host-sync-ok: one-time CE signal probe cleanup
        dist.barrier(group=self.ep_group)
        if all_memops_ok:
            self.use_ce_4b_sig = False
            return True

        # Fallback for drivers/FABRIC returning rc=801 on StreamMemOps (e.g. GB300 / NVL72).
        local_ce4b_ok = False
        try:
            self._sig_ring_h = torch.zeros((_BW_CE_SIG_RING,), dtype=torch.int32, pin_memory=True)
            self._sig_ring_d = torch.zeros((_BW_CE_SIG_RING,), dtype=torch.int32, device=self.device)
            self._sig_ring_evs = [torch.cuda.Event() for _ in range(_BW_CE_SIG_RING)]
            self._sig_ring_used = [False] * _BW_CE_SIG_RING
            self._sig_ring_seq = 0
            self._sig_ring_h[0] = 1
            with torch.cuda.device(self.device):
                rc_h2d = int(self.libcuda.cuMemcpyHtoDAsync_v2(
                    ctypes.c_void_p(int(self._sig_ring_d.data_ptr())),
                    ctypes.c_void_p(int(self._sig_ring_h.data_ptr())),
                    ctypes.c_size_t(4),
                    sp,
                ))
                rc_d2d = int(self.libcuda.cuMemcpyDtoDAsync_v2(
                    ctypes.c_void_p(self.peer_sig_ptrs[peer] + scratch_off),
                    ctypes.c_void_p(int(self._sig_ring_d.data_ptr())),
                    ctypes.c_size_t(4),
                    sp,
                ))
                _launch_triton_cached(
                    _ce_wait_all_kernel,
                    ("ce_wait_all", _resolve_dev_idx_safe(self.device), rk, ep),
                    (1,),
                    self.device,
                    (self.local_sig_i32, scratch_off >> 2, 0),
                    dict(RANK=rk, EP_SIZE=ep, num_warps=1),
                    stream_ptr=int(self.stream.cuda_stream),
                )
                self.stream.synchronize()  # host-sync-ok: one-time CE 4B signal probe
                local_ce4b_ok = (rc_h2d == 0 and rc_d2d == 0)
        except Exception:
            local_ce4b_ok = False

        all_ce4b_ok = _collective_all_ok(self.ep_group, self.device, local_ce4b_ok)
        self.local_sig_i32[scratch_off >> 2 : _BW_CE_SIG_BYTES >> 2].zero_()
        torch.cuda.synchronize(self.device)  # host-sync-ok: one-time CE 4B signal probe cleanup
        dist.barrier(group=self.ep_group)
        if not all_ce4b_ok:
            self._sig_ring_h = None
            self._sig_ring_d = None
            self._sig_ring_evs.clear()
            self._sig_ring_used.clear()
            self._closed = True
            return False
        self.use_ce_4b_sig = True
        self._sig_ring_d_ptr = int(self._sig_ring_d.data_ptr())
        self._sig_ring_h_ptr = int(self._sig_ring_h.data_ptr())
        self._dev_idx = _resolve_dev_idx_safe(self.device)
        return True

    def ensure_buffers(self, disp_need: int, comb_need: int, send_need: int, meta_need: int = 0) -> bool:
        """Ensure 2+2/2+1 VMM recv slots + 2 slot_meta slots + 2/1 send_stage stay <= 4.0 GiB/GPU and <= 1/4 free VRAM."""
        if not self.ready():
            return False
        d_cap = align_up(max(4096, int(disp_need)), _BW_CE_ALLOC_ALIGN)
        c_cap = align_up(max(4096, int(comb_need)), _BW_CE_ALLOC_ALIGN)
        m_cap = align_up(max(4096, int(meta_need)), _BW_CE_ALLOC_ALIGN)
        s_cap = align_up(max(4096, int(send_need)), _BW_CE_ALLOC_ALIGN)
        cur_d = max(self.disp_cap, d_cap)
        cur_c = max(self.comb_cap, c_cap)
        cur_m = max(self.meta_cap, m_cap)
        cur_s = max(self.send_stage_cap, s_cap)
        want_ms = _BW_CE_MAX_META_SLOTS

        if (
            self.pool is not None
            and self.n_disp_slots == 2
            and self.n_comb_slots in (1, 2)
            and self.n_meta_slots == want_ms
            and self.n_send_stages in (1, 2)
            and cur_d <= self.disp_cap
            and cur_c <= self.comb_cap
            and cur_m <= self.meta_cap
            and cur_s <= self.send_stage_cap
            and all(self.send_stage[i] is not None for i in range(self.n_send_stages))
        ):
            return True

        try:
            free_bytes, _total_bytes = torch.cuda.mem_get_info(self.device)
        except Exception:
            free_bytes = -1
        cur_alloc_ss = sum(1 for i in range(self.n_send_stages) if self.send_stage[i] is not None)
        tier_ok: list[int] = [0] * len(_BW_CE_TIERS)
        for idx, (ds, cs, ss) in enumerate(_BW_CE_TIERS):
            if cs == 2 and self.n_comb_slots == 1:
                continue
            if ss == 2 and self.n_send_stages == 1:
                continue
            p_need = align_up(ds * cur_d + cs * cur_c + want_ms * cur_m, 4096) + _BW_CE_SIG_BYTES
            if (p_need + ss * cur_s) > _BW_CE_MAX_TOTAL_BYTES:
                continue
            need_pool_alloc = self.pool is None or self.pool.capacity_bytes < p_need
            send_alloc_bytes = (
                ss * cur_s
                if cur_s > self.send_stage_cap
                else max(0, ss - cur_alloc_ss) * cur_s
            )
            need_bytes = (p_need if need_pool_alloc else 0) + send_alloc_bytes
            if free_bytes >= 4 * need_bytes:
                tier_ok[idx] = 1

        # Query every tier unconditionally so all ranks execute identical collective calls.
        agreed = [_collective_all_ok(self.ep_group, self.device, bool(ok)) for ok in tier_ok]
        chosen: tuple[int, int, int] | None = None
        for idx, tier in enumerate(_BW_CE_TIERS):
            if agreed[idx]:
                chosen = tier
                break
        if chosen is None:
            return False
        want_ds, want_cs, want_ss = chosen
        pool_need = align_up(want_ds * cur_d + want_cs * cur_c + want_ms * cur_m, 4096) + _BW_CE_SIG_BYTES

        need_pool_relayout = (
            self.pool is None
            or self.pool.capacity_bytes < pool_need
            or cur_d > self.disp_cap
            or cur_c > self.comb_cap
            or cur_m > self.meta_cap
            or want_ds != self.n_disp_slots
            or want_cs != self.n_comb_slots
            or want_ms != self.n_meta_slots
        )
        if need_pool_relayout:
            if self.pool is not None:
                torch.cuda.synchronize(self.device)  # host-sync-ok: quiesce CE & main streams before VMM resize
                dist.barrier(group=self.ep_group)
                for i in range(_BW_CE_MAX_SLOTS):
                    self.slot_u8[i] = None
                self.local_sig_i32 = None
            if self.pool is None:
                pool = SymmP2PPool.get_or_create(
                    self.ep_group,
                    self.device,
                    pool_need,
                    expected_world_size=self.ep_size,
                    tag="ep_ce_pool",
                    max_bytes=_BW_CE_MAX_TOTAL_BYTES,
                    prefer_vmm=True,
                )
                if pool is None or pool.rank != self.rank:
                    self._closed = True
                    return False
                self.pool = pool
            elif self.pool.capacity_bytes < pool_need:
                ok_grow = self.pool.ensure_capacity(
                    pool_need,
                    max_bytes=_BW_CE_MAX_TOTAL_BYTES,
                    prefer_vmm=True,
                )
                if not ok_grow:
                    self._closed = True
                    return False

            rk = self.rank
            ep = self.ep_size
            slot_offs: list[int] = [0] * _BW_CE_MAX_SLOTS
            slot_caps: list[int] = [0] * _BW_CE_MAX_SLOTS
            off = 0
            for i in range(want_ds):
                slot_offs[i] = off
                slot_caps[i] = cur_d
                off += cur_d
            for i in range(want_cs):
                s = _BW_CE_MAX_DISP_SLOTS + i
                slot_offs[s] = off
                slot_caps[s] = cur_c
                off += cur_c
            for i in range(want_ms):
                s = _BW_CE_MAX_PAYLOAD_SLOTS + i
                slot_offs[s] = off
                slot_caps[s] = cur_m
                off += cur_m
            sig_base = align_up(off, 4096)
            assert sig_base + _BW_CE_SIG_BYTES <= self.pool.capacity_bytes

            peer_u8 = self.pool.peer_u8
            local_u8 = peer_u8[rk]
            for s in range(_BW_CE_MAX_SLOTS):
                if slot_caps[s] > 0:
                    self.slot_u8[s] = local_u8[slot_offs[s] : slot_offs[s] + slot_caps[s]]
                    ptrs_s = [int(peer_u8[p].data_ptr()) + slot_offs[s] for p in range(ep)]
                    self.peer_slot_ptrs[s] = ptrs_s
                    self.peer_slot_ptrs_dev[s] = torch.tensor(ptrs_s, dtype=torch.int64, device=self.device)
                else:
                    self.slot_u8[s] = None
                    self.peer_slot_ptrs[s] = [0] * ep
                    self.peer_slot_ptrs_dev[s] = None
            sig_ptrs = [int(peer_u8[p].data_ptr()) + sig_base for p in range(ep)]
            self.peer_sig_ptrs = sig_ptrs
            self.peer_sig_ptrs_dev = torch.tensor(sig_ptrs, dtype=torch.int64, device=self.device)
            self.local_sig_i32 = local_u8[sig_base : sig_base + _BW_CE_SIG_BYTES].view(torch.int32)
            self.local_sig_i32.zero_()
            torch.cuda.synchronize(self.device)  # host-sync-ok: publish zeroed CE sig pad before barrier
            dist.barrier(group=self.ep_group)
            self.sig_base = sig_base
            self.disp_cap = cur_d
            self.comb_cap = cur_c
            self.meta_cap = cur_m
            self.n_disp_slots = want_ds
            self.n_comb_slots = want_cs
            self.n_meta_slots = want_ms
            self.epochs = [0] * _BW_CE_MAX_SLOTS
            self.ack_target = [0] * _BW_CE_MAX_SLOTS
            self._cons_done_rec = [False] * _BW_CE_MAX_SLOTS
            self.sm1hop_epoch = 0
            if self.use_ce_4b_sig is None:
                if not self._probe_signal_backend():
                    return False

        need_send_realloc = (
            cur_s > self.send_stage_cap
            or want_ss != self.n_send_stages
            or any(self.send_stage[i] is None for i in range(want_ss))
        )
        if need_send_realloc:
            cur_st = torch.cuda.current_stream(self.device)
            for i in range(_BW_CE_MAX_SEND_STAGES):
                if self._send_stage_used[i]:
                    cur_st.wait_event(self.ev_send_stage_done[i])
                    self._send_stage_used[i] = False
            for i in range(_BW_CE_MAX_SEND_STAGES):
                if i < want_ss:
                    if self.send_stage[i] is None or cur_s > self.send_stage_cap:
                        self.send_stage[i] = None
                        self.send_stage[i] = torch.empty((cur_s,), dtype=torch.uint8, device=self.device)
                else:
                    self.send_stage[i] = None
            self.send_stage_cap = cur_s
            self.n_send_stages = want_ss
        return True

    def _stream_for_slot(self, slot: int) -> torch.cuda.Stream:
        return self.disp_stream if (slot < _BW_CE_MAX_DISP_SLOTS or slot >= _BW_CE_MAX_PAYLOAD_SLOTS) else self.comb_stream

    @staticmethod
    def _sig_off_for_slot(slot: int) -> int:
        if slot < _BW_CE_MAX_PAYLOAD_SLOTS:
            return slot * _BW_CE_SIG_SLOT_STRIDE
        return _BW_CE_META_SIG_BASE_OFF + (slot - _BW_CE_MAX_PAYLOAD_SLOTS) * _BW_CE_SIG_SLOT_STRIDE

    @staticmethod
    def _ack_off_for_slot(slot: int) -> int:
        if slot < _BW_CE_MAX_PAYLOAD_SLOTS:
            return _BW_CE_ACK_BASE_OFF + slot * _BW_CE_SIG_SLOT_STRIDE
        return _BW_CE_META_ACK_BASE_OFF + (slot - _BW_CE_MAX_PAYLOAD_SLOTS) * _BW_CE_SIG_SLOT_STRIDE

    def _stage_epoch_word(
        self, val: int, st_ptr: ctypes.c_void_p, stream: torch.cuda.Stream | None = None,
    ) -> tuple[int, int]:
        idx = self._sig_ring_seq & (_BW_CE_SIG_RING - 1)
        self._sig_ring_seq += 1
        if self._sig_ring_used[idx]:
            ev = self._sig_ring_evs[idx]
            if not ev.query():
                ev.synchronize()  # host-sync-ok: 256-slot sig ring reuse guard
        self._sig_ring_h[idx] = val
        off = idx << 2
        d_ptr = self._sig_ring_d_ptr + off
        h_ptr = self._sig_ring_h_ptr + off
        rc = self.libcuda.cuMemcpyHtoDAsync_v2(
            ctypes.c_void_p(d_ptr), ctypes.c_void_p(h_ptr), _C_SIZE_4, st_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"cuMemcpyHtoDAsync_v2(4B sig) failed rc={rc}")
        return d_ptr, idx

    def _record_sig_ring(self, idx: int, stream: torch.cuda.Stream) -> None:
        self._sig_ring_evs[idx].record(stream)
        self._sig_ring_used[idx] = True

    def _write_sig_peer(self, peer: int, sig_off: int, val: int, st_ptr: ctypes.c_void_p, d_word: int) -> None:
        if not self.use_ce_4b_sig:
            rc = self.libcuda.cuStreamWriteValue32(
                st_ptr, ctypes.c_void_p(self.peer_sig_ptrs[peer] + sig_off), val, 0,
            )
            if rc != 0:
                raise RuntimeError(f"cuStreamWriteValue32 peer={peer} rc={rc}")
        else:
            rc = self.libcuda.cuMemcpyDtoDAsync_v2(
                ctypes.c_void_p(self.peer_sig_ptrs[peer] + sig_off),
                ctypes.c_void_p(d_word),
                _C_SIZE_4,
                st_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"cuMemcpyDtoDAsync_v2(4B sig) peer={peer} rc={rc}")

    def _wait_sig_all(
        self, sig_off: int, target_val: int, st_ptr: ctypes.c_void_p, stream: torch.cuda.Stream | None = None,
    ) -> None:
        if target_val <= 0:
            return
        st = self.stream if stream is None else stream
        if not self.use_ce_4b_sig:
            my_sig = self.peer_sig_ptrs[self.rank] + sig_off
            wt_fn = self.libcuda.cuStreamWaitValue32
            for step in range(1, self.ep_size):
                p = (self.rank + step) % self.ep_size
                rc = wt_fn(st_ptr, ctypes.c_void_p(my_sig + p * 8), target_val, 0)
                if rc != 0:
                    raise RuntimeError(f"cuStreamWaitValue32 peer={p} rc={rc}")
        else:
            assert self.local_sig_i32 is not None
            dev_i = getattr(self, "_dev_idx", -1)
            if dev_i < 0:
                dev_i = _resolve_dev_idx_safe(self.device)
                self._dev_idx = dev_i
            _launch_triton_cached(
                _ce_wait_all_kernel,
                ("ce_wait_all", dev_i, self.rank, self.ep_size),
                (1,),
                self.device,
                (self.local_sig_i32, sig_off >> 2, target_val),
                dict(RANK=self.rank, EP_SIZE=self.ep_size, num_warps=1),
                stream_ptr=st.cuda_stream,
            )

    def launch_1hop(
        self,
        *,
        slot: int,
        src_ptr: int,
        sc: list[int],
        ss: list[int],
        peer_off_bytes: list[int],
        self_dst_off_bytes: int,
        row_bytes: int,
        wait_ev: torch.cuda.Event | None = None,
        wait_ev2: torch.cuda.Event | None = None,
        send_done_ev: torch.cuda.Event | None = None,
        extra_send_done_ev: torch.cuda.Event | None = None,
        done_ev: torch.cuda.Event | None = None,
    ) -> None:
        """Issue 1-hop CE transfer + monotonic epoch signal; skips 0-byte payload but always signals."""
        ep = self.ep_size
        rk = self.rank
        rb = int(row_bytes)
        prev_ack = self.ack_target[slot]
        self.epochs[slot] += 1
        ev_val = self.epochs[slot]
        st = self._stream_for_slot(slot)
        st_ptr = ctypes.c_void_p(int(st.cuda_stream))
        if wait_ev is not None:
            st.wait_event(wait_ev)
        if wait_ev2 is not None:
            st.wait_event(wait_ev2)
        if prev_ack > 0:
            self._wait_sig_all(self._ack_off_for_slot(slot), prev_ack, st_ptr, stream=st)

        c_void = ctypes.c_void_p
        c_size = ctypes.c_size_t
        memcpy_fn = self.libcuda.cuMemcpyDtoDAsync_v2
        peer_dst = self.peer_slot_ptrs[slot]
        if sc[rk] > 0:
            rc = memcpy_fn(
                c_void(peer_dst[rk] + self_dst_off_bytes),
                c_void(src_ptr + ss[rk] * rb),
                c_size(sc[rk] * rb),
                st_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"cuMemcpyDtoDAsync_v2 self slot={slot} rc={rc}")

        sig_off = self._sig_off_for_slot(slot)
        use_4b = self.use_ce_4b_sig
        d_word, sig_idx = self._stage_epoch_word(ev_val, st_ptr, stream=st) if use_4b else (0, -1)
        # Latin-square stagger across active non-self peers eliminates lockstep RX incast
        # (e.g. tail_split_p=4 ranks 4..7 hitting 0->1->2->3); batch all 4B signals after payloads.
        active_rem = [p for p in range(ep) if p != rk and sc[p] > 0]
        if active_rem:
            n_act = len(active_rem)
            rot = rk % n_act
            for idx_p in range(n_act):
                p = active_rem[(rot + idx_p) % n_act]
                rc = memcpy_fn(
                    c_void(peer_dst[p] + peer_off_bytes[p]),
                    c_void(src_ptr + ss[p] * rb),
                    c_size(sc[p] * rb),
                    st_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"cuMemcpyDtoDAsync_v2 peer={p} slot={slot} rc={rc}")
        psig = self.peer_sig_ptrs
        rk_sig_off = sig_off + (rk << 3)
        if use_4b:
            d_w_v = c_void(d_word)
            for step in range(1, ep):
                p = (rk + step) % ep
                rc = memcpy_fn(c_void(psig[p] + rk_sig_off), d_w_v, _C_SIZE_4, st_ptr)
                if rc != 0:
                    raise RuntimeError(f"cuMemcpyDtoDAsync_v2(4B sig) peer={p} rc={rc}")
        else:
            wr_fn = self.libcuda.cuStreamWriteValue32
            for step in range(1, ep):
                p = (rk + step) % ep
                rc = wr_fn(st_ptr, c_void(psig[p] + rk_sig_off), ev_val, 0)
                if rc != 0:
                    raise RuntimeError(f"cuStreamWriteValue32 peer={p} rc={rc}")
        if sig_idx >= 0:
            self._record_sig_ring(sig_idx, st)

        if send_done_ev is not None:
            send_done_ev.record(st)
        if extra_send_done_ev is not None:
            extra_send_done_ev.record(st)
        self._wait_sig_all(sig_off, ev_val, st_ptr, stream=st)
        if done_ev is not None:
            done_ev.record(st)
        self.ack_target[slot] = ev_val

    def release_slot(self, slot: int, cons_stream: torch.cuda.Stream) -> None:
        """Broadcast consumer-done ACK to peers after cons_stream finishes reading slot."""
        ev_val = self.ack_target[slot]
        if ev_val <= 0:
            return
        ev_cd = self.ev_cons_done[slot]
        ev_cd.record(cons_stream)
        st = self._stream_for_slot(slot)
        st_ptr = ctypes.c_void_p(st.cuda_stream)
        st.wait_event(ev_cd)
        ack_off = self._ack_off_for_slot(slot)
        rk = self.rank
        rk_ack_off = ack_off + (rk << 3)
        psig = self.peer_sig_ptrs
        c_void = ctypes.c_void_p
        if self.use_ce_4b_sig:
            d_word, sig_idx = self._stage_epoch_word(ev_val, st_ptr, stream=st)
            d_w_v = c_void(d_word)
            memcpy_fn = self.libcuda.cuMemcpyDtoDAsync_v2
            for step in range(1, self.ep_size):
                p = (rk + step) % self.ep_size
                rc = memcpy_fn(c_void(psig[p] + rk_ack_off), d_w_v, _C_SIZE_4, st_ptr)
                if rc != 0:
                    raise RuntimeError(f"cuMemcpyDtoDAsync_v2(4B ack) peer={p} rc={rc}")
            self._record_sig_ring(sig_idx, st)
        else:
            wr_fn = self.libcuda.cuStreamWriteValue32
            for step in range(1, self.ep_size):
                p = (rk + step) % self.ep_size
                rc = wr_fn(st_ptr, c_void(psig[p] + rk_ack_off), ev_val, 0)
                if rc != 0:
                    raise RuntimeError(f"cuStreamWriteValue32(ack) peer={p} rc={rc}")


def _resolve_dev_idx_safe(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    return int(torch.cuda.current_device()) if device.type == "cuda" and torch.cuda.is_available() else -1


def _get_or_init_bw_ce(ws: "_SymmEPWorkspace") -> _BlackwellVmmCeEngine | None:
    if getattr(ws, "bw_ce_failed", False) or _load_ce_cuda_drv() is None:
        return None
    pg_ref = getattr(ws.pool, "_pg_ref", None)
    ep_group = pg_ref() if callable(pg_ref) else None
    if ep_group is None:
        return None
    ce = getattr(ws, "bw_ce", None)
    if ce is None:
        try:
            ce = _BlackwellVmmCeEngine(ws, ep_group)
        except Exception:
            ws.bw_ce_failed = True
            return None
        ws.bw_ce = ce
    return ce if ce.ready() else None


class _CpuTcpMExchange:
    """Persistent TCP_NODELAY direct star exchange for cross-host NVL72 ``m_local`` (~20 us RTT, zero CUDA sync)."""

    def __init__(self, ep_size: int, rank: int, sock: Any, conns: list[Any] | None) -> None:
        import socket as _sock
        import struct as _struct
        self.ep_size = int(ep_size)
        self.rank = int(rank)
        self._sock = sock
        self._conns = conns
        self._struct = _struct
        self._sock_mod = _sock
        self._finalizer = weakref.finalize(self, self._close_all, sock, conns)

    @staticmethod
    def _close_all(sock: Any, conns: list[Any] | None) -> None:
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass
        if conns:
            for c in conns:
                if c is not None:
                    try:
                        c.close()
                    except Exception:
                        pass

    @staticmethod
    def _local_ip(family: int) -> str:
        import socket as _sock
        probe = "10.0.0.1" if family == _sock.AF_INET else "2001:db8::1"
        try:
            s = _sock.socket(family, _sock.SOCK_DGRAM)
            try:
                s.connect((probe, 80))
                return str(s.getsockname()[0])
            finally:
                s.close()
        except OSError:
            return "127.0.0.1" if family == _sock.AF_INET else "::1"

    @classmethod
    def create(cls, ep_group: Any, pool: Any, ep_size: int, rank: int) -> "_CpuTcpMExchange | None":
        import socket as _sock
        import struct as _struct
        c10d_mod = getattr(dist, "distributed_c10d", None)
        get_store = getattr(c10d_mod, "_get_process_group_store", None) if c10d_mod is not None else None
        if not callable(get_store) or ep_group is None:
            return None
        try:
            store = get_store(ep_group)
        except Exception:
            store = None
        if store is None:
            return None
        key = f"invrl_ep_fab_tcp/{getattr(pool, 'group_key', 'ep')}/{getattr(pool, 'generation', 0)}"
        srv = None
        conns: list[Any] | None = None
        cli = None
        published_addr = False
        try:
            if rank == 0:
                ip = cls._local_ip(_sock.AF_INET)
                fam = _sock.AF_INET
                if ip == "127.0.0.1":
                    ip6 = cls._local_ip(_sock.AF_INET6)
                    if ip6 != "::1":
                        ip, fam = ip6, _sock.AF_INET6
                srv = _sock.socket(fam, _sock.SOCK_STREAM)
                srv.setsockopt(_sock.SOL_SOCKET, _sock.SO_REUSEADDR, 1)
                srv.settimeout(30.0)
                srv.bind((ip, 0))
                port = int(srv.getsockname()[1])
                srv.listen(ep_size)
                store.set(f"{key}/addr", f"{int(fam)}|{ip}|{port}".encode("utf-8"))
                published_addr = True
                conns = [None] * ep_size
                for _ in range(ep_size - 1):
                    c, _ = srv.accept()
                    c.settimeout(30.0)
                    c.setsockopt(_sock.IPPROTO_TCP, _sock.TCP_NODELAY, 1)
                    data = b""
                    while len(data) < 4:
                        chunk = c.recv(4 - len(data))
                        if not chunk:
                            c.close()
                            raise OSError("eof during tcp handshake")
                        data += chunk
                    pr = int(_struct.unpack("<I", data)[0])
                    if not (1 <= pr < ep_size) or conns[pr] is not None:
                        c.close()
                        raise OSError(f"bad peer rank {pr}")
                    conns[pr] = c
                srv.close()
                srv = None
                ex = cls(ep_size, rank, None, conns)
            else:
                raw = store.get(f"{key}/addr")
                txt = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                if not txt:
                    raise OSError("rank 0 tcp m_local bind failed")
                fam_s, ip, port_s = txt.split("|", 2)
                fam, port = int(fam_s), int(port_s)
                cli = _sock.socket(fam, _sock.SOCK_STREAM)
                cli.settimeout(30.0)
                cli.setsockopt(_sock.IPPROTO_TCP, _sock.TCP_NODELAY, 1)
                cli.connect((ip, port))
                cli.sendall(_struct.pack("<I", rank))
                ex = cls(ep_size, rank, cli, None)
            if len(ex.exchange(0)) != ep_size:
                cls._close_all(cli or srv, conns)
                return None
            # Clear handshake timeout so long JIT compiles or checkpoints (>30s) never trigger TimeoutError.
            if cli is not None:
                cli.settimeout(None)
            if conns is not None:
                for c in conns:
                    if c is not None:
                        c.settimeout(None)
            return ex
        except Exception:
            if rank == 0 and not published_addr:
                try:
                    store.set(f"{key}/addr", b"")
                except Exception:
                    pass
            cls._close_all(cli or srv, conns)
            return None

    def _recv_exact(self, conn: Any, nbytes: int) -> bytes:
        buf = bytearray(nbytes)
        view = memoryview(buf)
        got = 0
        while got < nbytes:
            k = conn.recv_into(view[got:])
            if k == 0:
                raise OSError("peer closed tcp m_local socket")
            got += k
        return bytes(buf)

    def exchange(self, m_local: int) -> tuple[int, ...]:
        st = self._struct
        if self.rank == 0:
            assert self._conns is not None
            vals = [0] * self.ep_size
            vals[0] = int(m_local)
            for pr in range(1, self.ep_size):
                raw = self._recv_exact(self._conns[pr], 8)
                vals[pr] = int(st.unpack("<q", raw)[0])
            payload = st.pack(f"<{self.ep_size}q", *vals)
            for pr in range(1, self.ep_size):
                self._conns[pr].sendall(payload)
            return tuple(vals)
        self._sock.sendall(st.pack("<q", int(m_local)))
        raw = self._recv_exact(self._sock, 8 * self.ep_size)
        return tuple(int(x) for x in st.unpack(f"<{self.ep_size}q", raw))


class _CpuStoreMExchange:
    """Zero-CUDA-sync cross-host ``m_local`` exchange over PG TCPStore (for NVL72 Fabric EP)."""

    def __init__(self, ep_size: int, rank: int, store: Any, prefix: str) -> None:
        self.ep_size = int(ep_size)
        self.rank = int(rank)
        self._store = store
        self._prefix = prefix
        self._epoch = 0

    @classmethod
    def create(cls, ep_group: Any, pool: Any, ep_size: int, rank: int) -> "_CpuStoreMExchange | None":
        c10d_mod = getattr(dist, "distributed_c10d", None)
        get_store = getattr(c10d_mod, "_get_process_group_store", None) if c10d_mod is not None else None
        if not callable(get_store) or ep_group is None:
            return None
        try:
            store = get_store(ep_group)
        except Exception:
            store = None
        if store is None:
            return None
        prefix = f"invrl_ep_fab_m/{getattr(pool, 'group_key', 'ep')}/{getattr(pool, 'generation', 0)}"
        ex = cls(ep_size, rank, store, prefix)
        try:
            # Verify TCPStore exchange works symmetrically across all ranks.
            res = ex.exchange(0)
            if len(res) != ep_size:
                return None
        except Exception:
            return None
        return ex

    def exchange(self, m_local: int) -> tuple[int, ...]:
        self._epoch += 1
        ep = self._epoch
        base = f"{self._prefix}/{ep}"
        self._store.set(f"{base}/{self.rank}", str(int(m_local)).encode("utf-8"))
        out = [0] * self.ep_size
        for peer in range(self.ep_size):
            if peer == self.rank:
                out[peer] = int(m_local)
                continue
            raw = self._store.get(f"{base}/{peer}")
            out[peer] = int(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw))
        return tuple(out)


def _compile_sm100_ep_stream_runner(has_src_idx: bool) -> Callable[..., None]:
    """Compile and AOT-cache a generic SM100 CuTe persistent per-CTA-pair 2-slot P2P streamer."""

    def _build() -> Any:
        import cutlass
        import cutlass.cute as cute
        from quack.compile_utils import make_fake_stream, make_fake_tensor as fake_tensor

        from ..cute_ptx_mem import (
            global_atomic_add_rel_gpu_u32 as _atom_add_rel_gpu_u32,
            ld_global_cg_u32 as _ld_cg_u32,
            ld_global_cg_u64 as _ld_u64,
            ld_global_cg_v4_i32 as _ld_cg_v4_u32,
            ld_global_cg_v4_u64 as _ld_cg_v4_u64,
            ld_global_u32 as _ld_u32,
            ld_global_v4_i32 as _ld_v4_u32,
            ld_global_v4_u64 as _ld_v4_u64,
            st_global_cg_u32 as _st_cg_u32,
            st_global_cg_u64 as _st_u64,
            st_global_cg_v4_u32 as _st_cg_v4_u32,
            st_global_cg_v4_u64 as _st_cg_v4_u64,
            st_global_u32 as _st_u32,
            st_global_v4_u32 as _st_v4_u32,
            st_global_v4_u64 as _st_v4_u64,
            st_release_sys_global_u32 as _st_rel_sys_u32,
            wait_acquire_sys_global_u32 as _wait_acq_sys_u32,
        )

        @cute.jit
        def _copy_row_v8(
            s_addr,
            d_addr,
            lane,
            n_v8,
            ld_cg: cutlass.Constexpr[bool],
            st_cg: cutlass.Constexpr[bool],
        ):
            v = lane
            # 2x unroll keeps register pressure <= 48 regs/thread at 1024 threads/CTA (0 spills).
            while v + cutlass.Int64(32) < n_v8:
                b0 = v << cutlass.Int64(5)
                b1 = (v + cutlass.Int64(32)) << cutlass.Int64(5)
                if cutlass.const_expr(ld_cg):
                    x0, x1, x2, x3 = _ld_cg_v4_u64(s_addr + b0)
                    y0, y1, y2, y3 = _ld_cg_v4_u64(s_addr + b1)
                else:
                    x0, x1, x2, x3 = _ld_v4_u64(s_addr + b0)
                    y0, y1, y2, y3 = _ld_v4_u64(s_addr + b1)
                if cutlass.const_expr(st_cg):
                    _st_cg_v4_u64(d_addr + b0, x0, x1, x2, x3)
                    _st_cg_v4_u64(d_addr + b1, y0, y1, y2, y3)
                else:
                    _st_v4_u64(d_addr + b0, x0, x1, x2, x3)
                    _st_v4_u64(d_addr + b1, y0, y1, y2, y3)
                v = v + cutlass.Int64(64)
            while v < n_v8:
                b0 = v << cutlass.Int64(5)
                if cutlass.const_expr(ld_cg):
                    x0, x1, x2, x3 = _ld_cg_v4_u64(s_addr + b0)
                else:
                    x0, x1, x2, x3 = _ld_v4_u64(s_addr + b0)
                if cutlass.const_expr(st_cg):
                    _st_cg_v4_u64(d_addr + b0, x0, x1, x2, x3)
                else:
                    _st_v4_u64(d_addr + b0, x0, x1, x2, x3)
                v = v + cutlass.Int64(32)

        @cute.jit
        def _copy_row_v4(
            s_addr,
            d_addr,
            lane,
            n_vec,
            ld_cg: cutlass.Constexpr[bool],
            st_cg: cutlass.Constexpr[bool],
        ):
            v = lane
            while v + cutlass.Int64(32) < n_vec:
                b0 = v << cutlass.Int64(4)
                b1 = (v + cutlass.Int64(32)) << cutlass.Int64(4)
                if cutlass.const_expr(ld_cg):
                    x0, x1, x2, x3 = _ld_cg_v4_u32(s_addr + b0)
                    y0, y1, y2, y3 = _ld_cg_v4_u32(s_addr + b1)
                else:
                    x0, x1, x2, x3 = _ld_v4_u32(s_addr + b0)
                    y0, y1, y2, y3 = _ld_v4_u32(s_addr + b1)
                if cutlass.const_expr(st_cg):
                    _st_cg_v4_u32(d_addr + b0, x0, x1, x2, x3)
                    _st_cg_v4_u32(d_addr + b1, y0, y1, y2, y3)
                else:
                    _st_v4_u32(d_addr + b0, x0, x1, x2, x3)
                    _st_v4_u32(d_addr + b1, y0, y1, y2, y3)
                v = v + cutlass.Int64(64)
            while v < n_vec:
                b0 = v << cutlass.Int64(4)
                if cutlass.const_expr(ld_cg):
                    x0, x1, x2, x3 = _ld_cg_v4_u32(s_addr + b0)
                else:
                    x0, x1, x2, x3 = _ld_v4_u32(s_addr + b0)
                if cutlass.const_expr(st_cg):
                    _st_cg_v4_u32(d_addr + b0, x0, x1, x2, x3)
                else:
                    _st_v4_u32(d_addr + b0, x0, x1, x2, x3)
                v = v + cutlass.Int64(32)

        class _Sm100EpStreamP2pKernel:
            def __init__(self, gather_src: bool):
                self.gather_src = gather_src

            @cute.jit
            def __call__(
                self,
                src_ptr,
                src_idx_ptr,
                dst_ptr,
                admit_ptr,
                mPoolPtrs,
                mSigPtrs,
                mSendCounts,
                mSendStarts,
                mRecvCounts,
                mRecvStarts,
                mProdEpoch,
                mConsEpoch,
                ep_size,
                my_rank,
                k_ctas,
                local_ctas,
                row_bytes,
                mb_row_bytes,
                peer_stride,
                cta_stride,
                half_slot_bytes,
                chunk_rows,
                grid_ctas,
                stream,
            ):
                self.kernel(
                    src_ptr,
                    src_idx_ptr,
                    dst_ptr,
                    admit_ptr,
                    mPoolPtrs,
                    mSigPtrs,
                    mSendCounts,
                    mSendStarts,
                    mRecvCounts,
                    mRecvStarts,
                    mProdEpoch,
                    mConsEpoch,
                    ep_size,
                    my_rank,
                    k_ctas,
                    local_ctas,
                    row_bytes,
                    mb_row_bytes,
                    peer_stride,
                    cta_stride,
                    half_slot_bytes,
                    chunk_rows,
                ).launch(
                    grid=(grid_ctas, 1, 1),
                    block=(_STREAM_THREADS, 1, 1),
                    cluster=(2, 1, 1),
                    stream=stream,
                )

            @cute.kernel
            def kernel(
                self,
                src_ptr,
                src_idx_ptr,
                dst_ptr,
                admit_ptr,
                mPoolPtrs,
                mSigPtrs,
                mSendCounts,
                mSendStarts,
                mRecvCounts,
                mRecvStarts,
                mProdEpoch,
                mConsEpoch,
                ep_size,
                my_rank,
                k_ctas,
                local_ctas,
                row_bytes,
                mb_row_bytes,
                peer_stride,
                cta_stride,
                half_slot_bytes,
                chunk_rows,
            ):
                bidx, _, _ = cute.arch.block_idx()
                tidx, _, _ = cute.arch.thread_idx()
                if tidx == cutlass.Int32(0) and admit_ptr != cutlass.Int64(0):
                    _atom_add_rel_gpu_u32(admit_ptr, cutlass.Uint32(1))
                bid = cutlass.Int64(bidx)
                tid = cutlass.Int64(tidx)
                warp_id = tid >> cutlass.Int64(5)
                lane_id = tid & cutlass.Int64(31)

                pool_ptrs = mPoolPtrs.iterator.toint()
                sig_ptrs = mSigPtrs.iterator.toint()
                send_cnt_ptr = mSendCounts.iterator.toint()
                send_st_ptr = mSendStarts.iterator.toint()
                recv_cnt_ptr = mRecvCounts.iterator.toint()
                recv_st_ptr = mRecvStarts.iterator.toint()
                prod_ep_ptr = mProdEpoch.iterator.toint()
                cons_ep_ptr = mConsEpoch.iterator.toint()

                ep64 = cutlass.Int64(ep_size)
                rk64 = cutlass.Int64(my_rank)
                n_peers = ep64 - cutlass.Int64(1)
                k64 = cutlass.Int64(k_ctas)
                l64 = cutlass.Int64(local_ctas)
                rb64 = cutlass.Int64(row_bytes)
                mbrb64 = cutlass.Int64(mb_row_bytes)
                ps64 = cutlass.Int64(peer_stride)
                cs64 = cutlass.Int64(cta_stride)
                hs64 = cutlass.Int64(half_slot_bytes)
                cr64 = cutlass.Int64(chunk_rows)
                n_v8 = rb64 >> cutlass.Int64(5)
                n_vec = rb64 >> cutlass.Int64(4)
                n_u32 = rb64 >> cutlass.Int64(2)
                is_vec32 = (
                    (rb64 >= cutlass.Int64(64))
                    and ((rb64 & cutlass.Int64(31)) == cutlass.Int64(0))
                    and ((src_ptr & cutlass.Int64(31)) == cutlass.Int64(0))
                    and ((dst_ptr & cutlass.Int64(31)) == cutlass.Int64(0))
                )
                is_vec16 = (
                    (rb64 >= cutlass.Int64(64))
                    and ((rb64 & cutlass.Int64(15)) == cutlass.Int64(0))
                    and ((src_ptr & cutlass.Int64(15)) == cutlass.Int64(0))
                    and ((dst_ptr & cutlass.Int64(15)) == cutlass.Int64(0))
                )

                total_push_ctas = n_peers * k64
                total_remote_ctas = total_push_ctas + total_push_ctas

                if bid < total_remote_ctas:
                    # Interleave Pusher (even bid) and Drainer (odd bid) round-robin across
                    # peers so both B200 chiplets and all 18 NVLink 5 ports stay balanced.
                    is_pusher = (bid & cutlass.Int64(1)) == cutlass.Int64(0)
                    pair_id = bid >> cutlass.Int64(1)
                    peer_slot = pair_id % n_peers
                    k_idx = pair_id // n_peers

                    if is_pusher:
                        # --- Pusher CTA: my_rank -> dst ---
                        dst_rank = peer_slot if peer_slot < rk64 else peer_slot + cutlass.Int64(1)

                        total_rows = cutlass.Int64(_ld_u32(send_cnt_ptr + dst_rank * cutlass.Int64(4)))
                        if total_rows > cutlass.Int64(0):
                            base_per = total_rows // k64
                            rem = total_rows - base_per * k64
                            my_lo = k_idx * base_per + (k_idx if k_idx < rem else rem)
                            my_cnt = base_per + (cutlass.Int64(1) if k_idx < rem else cutlass.Int64(0))
                            if my_cnt > cutlass.Int64(0):
                                send_base = cutlass.Int64(_ld_u32(send_st_ptr + dst_rank * cutlass.Int64(4)))
                                dst_pool = _ld_u64(pool_ptrs + dst_rank * cutlass.Int64(8))
                                dst_sig_base = _ld_u64(sig_ptrs + dst_rank * cutlass.Int64(8))
                                my_sig_base = _ld_u64(sig_ptrs + rk64 * cutlass.Int64(8))

                                my_slot_on_dst = rk64 if rk64 < dst_rank else rk64 - cutlass.Int64(1)
                                mb_base = dst_pool + my_slot_on_dst * ps64 + k_idx * cs64

                                sig_idx = rk64 * cutlass.Int64(_STREAM_MAX_CTAS_PER_PEER) + k_idx
                                dst_prod_sig = dst_sig_base + cutlass.Int64(_SIG_PROD_OFF) + sig_idx * cutlass.Int64(4)
                                my_cons_idx = dst_rank * cutlass.Int64(_STREAM_MAX_CTAS_PER_PEER) + k_idx
                                my_cons_sig = my_sig_base + cutlass.Int64(_SIG_CONS_OFF) + my_cons_idx * cutlass.Int64(4)

                                ep_addr = prod_ep_ptr + my_cons_idx * cutlass.Int64(8)
                                base_ep = _ld_u64(ep_addr)
                                num_steps = (my_cnt + cr64 - cutlass.Int64(1)) // cr64

                                step = cutlass.Int64(0)
                                while step < num_steps:
                                    gstep = base_ep + step
                                    slot = gstep & cutlass.Int64(1)
                                    if gstep >= cutlass.Int64(2):
                                        if tidx == 0:
                                            _wait_acq_sys_u32(my_cons_sig, cutlass.Int32(gstep - cutlass.Int64(1)))
                                        cute.arch.barrier()

                                    row_off = my_lo + step * cr64
                                    cur_rows = my_cnt - step * cr64
                                    if cur_rows > cr64:
                                        cur_rows = cr64
                                    mb_slot = mb_base + slot * hs64

                                    if is_vec32:
                                        r = warp_id
                                        while r < cur_rows:
                                            pos = send_base + row_off + r
                                            if cutlass.const_expr(self.gather_src):
                                                s_row = cutlass.Int64(_ld_u32(src_idx_ptr + pos * cutlass.Int64(4)))
                                                if s_row < cutlass.Int64(0):
                                                    s_row = cutlass.Int64(0)
                                            else:
                                                s_row = pos
                                            _copy_row_v8(
                                                src_ptr + s_row * rb64,
                                                mb_slot + r * mbrb64,
                                                lane_id,
                                                n_v8,
                                                False,
                                                True,
                                            )
                                            r = r + cutlass.Int64(_STREAM_WARPS)
                                    elif is_vec16:
                                        r = warp_id
                                        while r < cur_rows:
                                            pos = send_base + row_off + r
                                            if cutlass.const_expr(self.gather_src):
                                                s_row = cutlass.Int64(_ld_u32(src_idx_ptr + pos * cutlass.Int64(4)))
                                                if s_row < cutlass.Int64(0):
                                                    s_row = cutlass.Int64(0)
                                            else:
                                                s_row = pos
                                            _copy_row_v4(
                                                src_ptr + s_row * rb64,
                                                mb_slot + r * mbrb64,
                                                lane_id,
                                                n_vec,
                                                False,
                                                True,
                                            )
                                            r = r + cutlass.Int64(_STREAM_WARPS)
                                    elif rb64 == cutlass.Int64(16):
                                        r = tid
                                        while r < cur_rows:
                                            pos = send_base + row_off + r
                                            if cutlass.const_expr(self.gather_src):
                                                s_row = cutlass.Int64(_ld_u32(src_idx_ptr + pos * cutlass.Int64(4)))
                                                if s_row < cutlass.Int64(0):
                                                    s_row = cutlass.Int64(0)
                                            else:
                                                s_row = pos
                                            a0, a1, a2, a3 = _ld_v4_u32(src_ptr + s_row * cutlass.Int64(16))
                                            _st_cg_v4_u32(mb_slot + r * mbrb64, a0, a1, a2, a3)
                                            r = r + cutlass.Int64(_STREAM_THREADS)
                                    elif rb64 == cutlass.Int64(4):
                                        r = tid
                                        while r < cur_rows:
                                            pos = send_base + row_off + r
                                            if cutlass.const_expr(self.gather_src):
                                                s_row = cutlass.Int64(_ld_u32(src_idx_ptr + pos * cutlass.Int64(4)))
                                                if s_row < cutlass.Int64(0):
                                                    s_row = cutlass.Int64(0)
                                            else:
                                                s_row = pos
                                            val = _ld_u32(src_ptr + s_row * cutlass.Int64(4))
                                            _st_cg_u32(mb_slot + r * mbrb64, val)
                                            r = r + cutlass.Int64(_STREAM_THREADS)
                                    else:
                                        r = warp_id
                                        while r < cur_rows:
                                            pos = send_base + row_off + r
                                            if cutlass.const_expr(self.gather_src):
                                                s_row = cutlass.Int64(_ld_u32(src_idx_ptr + pos * cutlass.Int64(4)))
                                                if s_row < cutlass.Int64(0):
                                                    s_row = cutlass.Int64(0)
                                            else:
                                                s_row = pos
                                            s_addr = src_ptr + s_row * rb64
                                            d_addr = mb_slot + r * mbrb64
                                            u = lane_id
                                            while u < n_u32:
                                                bo = u << cutlass.Int64(2)
                                                _st_cg_u32(d_addr + bo, _ld_u32(s_addr + bo))
                                                u = u + cutlass.Int64(32)
                                            r = r + cutlass.Int64(_STREAM_WARPS)

                                    cute.arch.barrier()
                                    if tidx == 0:
                                        _st_rel_sys_u32(dst_prod_sig, cutlass.Int32(gstep + cutlass.Int64(1)))
                                    step = step + cutlass.Int64(1)

                                if tidx == 0:
                                    _st_u64(ep_addr, base_ep + num_steps)

                    else:
                        # --- Drainer CTA: src -> my_rank ---
                        src_rank = peer_slot if peer_slot < rk64 else peer_slot + cutlass.Int64(1)

                        total_rows = cutlass.Int64(_ld_u32(recv_cnt_ptr + src_rank * cutlass.Int64(4)))
                        if total_rows > cutlass.Int64(0):
                            base_per = total_rows // k64
                            rem = total_rows - base_per * k64
                            my_lo = k_idx * base_per + (k_idx if k_idx < rem else rem)
                            my_cnt = base_per + (cutlass.Int64(1) if k_idx < rem else cutlass.Int64(0))
                            if my_cnt > cutlass.Int64(0):
                                recv_base = cutlass.Int64(_ld_u32(recv_st_ptr + src_rank * cutlass.Int64(4)))
                                my_pool = _ld_u64(pool_ptrs + rk64 * cutlass.Int64(8))
                                my_sig_base = _ld_u64(sig_ptrs + rk64 * cutlass.Int64(8))
                                src_sig_base = _ld_u64(sig_ptrs + src_rank * cutlass.Int64(8))

                                mb_base = my_pool + peer_slot * ps64 + k_idx * cs64

                                my_prod_idx = src_rank * cutlass.Int64(_STREAM_MAX_CTAS_PER_PEER) + k_idx
                                my_prod_sig = my_sig_base + cutlass.Int64(_SIG_PROD_OFF) + my_prod_idx * cutlass.Int64(4)
                                src_cons_idx = rk64 * cutlass.Int64(_STREAM_MAX_CTAS_PER_PEER) + k_idx
                                src_cons_sig = src_sig_base + cutlass.Int64(_SIG_CONS_OFF) + src_cons_idx * cutlass.Int64(4)

                                ep_addr = cons_ep_ptr + my_prod_idx * cutlass.Int64(8)
                                base_ep = _ld_u64(ep_addr)
                                num_steps = (my_cnt + cr64 - cutlass.Int64(1)) // cr64

                                step = cutlass.Int64(0)
                                while step < num_steps:
                                    gstep = base_ep + step
                                    slot = gstep & cutlass.Int64(1)
                                    wire_sig = cutlass.Int32(gstep + cutlass.Int64(1))
                                    if tidx == 0:
                                        _wait_acq_sys_u32(my_prod_sig, wire_sig)
                                    cute.arch.barrier()

                                    row_off = my_lo + step * cr64
                                    cur_rows = my_cnt - step * cr64
                                    if cur_rows > cr64:
                                        cur_rows = cr64
                                    mb_slot = mb_base + slot * hs64

                                    if is_vec32:
                                        r = warp_id
                                        while r < cur_rows:
                                            _copy_row_v8(
                                                mb_slot + r * mbrb64,
                                                dst_ptr + (recv_base + row_off + r) * rb64,
                                                lane_id,
                                                n_v8,
                                                True,
                                                False,
                                            )
                                            r = r + cutlass.Int64(_STREAM_WARPS)
                                    elif is_vec16:
                                        r = warp_id
                                        while r < cur_rows:
                                            _copy_row_v4(
                                                mb_slot + r * mbrb64,
                                                dst_ptr + (recv_base + row_off + r) * rb64,
                                                lane_id,
                                                n_vec,
                                                True,
                                                False,
                                            )
                                            r = r + cutlass.Int64(_STREAM_WARPS)
                                    elif rb64 == cutlass.Int64(16):
                                        r = tid
                                        while r < cur_rows:
                                            a0, a1, a2, a3 = _ld_cg_v4_u32(mb_slot + r * mbrb64)
                                            _st_v4_u32(
                                                dst_ptr + (recv_base + row_off + r) * cutlass.Int64(16),
                                                a0, a1, a2, a3,
                                            )
                                            r = r + cutlass.Int64(_STREAM_THREADS)
                                    elif rb64 == cutlass.Int64(4):
                                        r = tid
                                        while r < cur_rows:
                                            val = _ld_cg_u32(mb_slot + r * mbrb64)
                                            _st_u32(dst_ptr + (recv_base + row_off + r) * cutlass.Int64(4), val)
                                            r = r + cutlass.Int64(_STREAM_THREADS)
                                    else:
                                        r = warp_id
                                        while r < cur_rows:
                                            s_addr = mb_slot + r * mbrb64
                                            d_addr = dst_ptr + (recv_base + row_off + r) * rb64
                                            u = lane_id
                                            while u < n_u32:
                                                bo = u << cutlass.Int64(2)
                                                _st_u32(d_addr + bo, _ld_cg_u32(s_addr + bo))
                                                u = u + cutlass.Int64(32)
                                            r = r + cutlass.Int64(_STREAM_WARPS)

                                    cute.arch.barrier()
                                    if tidx == 0:
                                        _st_rel_sys_u32(src_cons_sig, wire_sig)
                                    step = step + cutlass.Int64(1)

                                if tidx == 0:
                                    _st_u64(ep_addr, base_ep + num_steps)

                else:
                    # --- Local self-copy CTA: my_rank -> my_rank (pure local HBM3e) ---
                    lk = bid - total_remote_ctas
                    total_rows = cutlass.Int64(_ld_u32(send_cnt_ptr + rk64 * cutlass.Int64(4)))
                    if total_rows > cutlass.Int64(0) and lk < l64:
                        base_per = total_rows // l64
                        rem = total_rows - base_per * l64
                        my_lo = lk * base_per + (lk if lk < rem else rem)
                        my_cnt = base_per + (cutlass.Int64(1) if lk < rem else cutlass.Int64(0))
                        if my_cnt > cutlass.Int64(0):
                            send_base = cutlass.Int64(_ld_u32(send_st_ptr + rk64 * cutlass.Int64(4)))
                            recv_base = cutlass.Int64(_ld_u32(recv_st_ptr + rk64 * cutlass.Int64(4)))
                            if is_vec32:
                                r = warp_id
                                while r < my_cnt:
                                    pos = send_base + my_lo + r
                                    if cutlass.const_expr(self.gather_src):
                                        s_row = cutlass.Int64(_ld_u32(src_idx_ptr + pos * cutlass.Int64(4)))
                                        if s_row < cutlass.Int64(0):
                                            s_row = cutlass.Int64(0)
                                    else:
                                        s_row = pos
                                    _copy_row_v8(
                                        src_ptr + s_row * rb64,
                                        dst_ptr + (recv_base + my_lo + r) * rb64,
                                        lane_id,
                                        n_v8,
                                        False,
                                        False,
                                    )
                                    r = r + cutlass.Int64(_STREAM_WARPS)
                            elif is_vec16:
                                r = warp_id
                                while r < my_cnt:
                                    pos = send_base + my_lo + r
                                    if cutlass.const_expr(self.gather_src):
                                        s_row = cutlass.Int64(_ld_u32(src_idx_ptr + pos * cutlass.Int64(4)))
                                        if s_row < cutlass.Int64(0):
                                            s_row = cutlass.Int64(0)
                                    else:
                                        s_row = pos
                                    _copy_row_v4(
                                        src_ptr + s_row * rb64,
                                        dst_ptr + (recv_base + my_lo + r) * rb64,
                                        lane_id,
                                        n_vec,
                                        False,
                                        False,
                                    )
                                    r = r + cutlass.Int64(_STREAM_WARPS)
                            elif rb64 == cutlass.Int64(16):
                                r = tid
                                while r < my_cnt:
                                    pos = send_base + my_lo + r
                                    if cutlass.const_expr(self.gather_src):
                                        s_row = cutlass.Int64(_ld_u32(src_idx_ptr + pos * cutlass.Int64(4)))
                                        if s_row < cutlass.Int64(0):
                                            s_row = cutlass.Int64(0)
                                    else:
                                        s_row = pos
                                    a0, a1, a2, a3 = _ld_v4_u32(src_ptr + s_row * cutlass.Int64(16))
                                    _st_v4_u32(
                                        dst_ptr + (recv_base + my_lo + r) * cutlass.Int64(16),
                                        a0, a1, a2, a3,
                                    )
                                    r = r + cutlass.Int64(_STREAM_THREADS)
                            elif rb64 == cutlass.Int64(4):
                                r = tid
                                while r < my_cnt:
                                    pos = send_base + my_lo + r
                                    if cutlass.const_expr(self.gather_src):
                                        s_row = cutlass.Int64(_ld_u32(src_idx_ptr + pos * cutlass.Int64(4)))
                                        if s_row < cutlass.Int64(0):
                                            s_row = cutlass.Int64(0)
                                    else:
                                        s_row = pos
                                    val = _ld_u32(src_ptr + s_row * cutlass.Int64(4))
                                    _st_u32(dst_ptr + (recv_base + my_lo + r) * cutlass.Int64(4), val)
                                    r = r + cutlass.Int64(_STREAM_THREADS)
                            else:
                                r = warp_id
                                while r < my_cnt:
                                    pos = send_base + my_lo + r
                                    if cutlass.const_expr(self.gather_src):
                                        s_row = cutlass.Int64(_ld_u32(src_idx_ptr + pos * cutlass.Int64(4)))
                                        if s_row < cutlass.Int64(0):
                                            s_row = cutlass.Int64(0)
                                    else:
                                        s_row = pos
                                    s_addr = src_ptr + s_row * rb64
                                    d_addr = dst_ptr + (recv_base + my_lo + r) * rb64
                                    u = lane_id
                                    while u < n_u32:
                                        bo = u << cutlass.Int64(2)
                                        _st_u32(d_addr + bo, _ld_u32(s_addr + bo))
                                        u = u + cutlass.Int64(32)
                                    r = r + cutlass.Int64(_STREAM_WARPS)

        n3 = cute.sym_int()
        n4 = cute.sym_int()
        m_pool = fake_tensor(cutlass.Int64, (n3,), divisibility=1, leading_dim=0)
        m_sig = fake_tensor(cutlass.Int64, (n3,), divisibility=1, leading_dim=0)
        m_sc = fake_tensor(cutlass.Int32, (n3,), divisibility=1, leading_dim=0)
        m_ss = fake_tensor(cutlass.Int32, (n3,), divisibility=1, leading_dim=0)
        m_rc = fake_tensor(cutlass.Int32, (n3,), divisibility=1, leading_dim=0)
        m_rs = fake_tensor(cutlass.Int32, (n3,), divisibility=1, leading_dim=0)
        m_pe = fake_tensor(cutlass.Int64, (n4,), divisibility=1, leading_dim=0)
        m_ce = fake_tensor(cutlass.Int64, (n4,), divisibility=1, leading_dim=0)
        return cute.compile(
            _Sm100EpStreamP2pKernel(bool(has_src_idx)),
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Int64(0),
            m_pool,
            m_sig,
            m_sc,
            m_ss,
            m_rc,
            m_rs,
            m_pe,
            m_ce,
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            make_fake_stream(),
            options=cute_compile_options("--enable-tvm-ffi"),
        )

    compiled = load_or_compile_cute_aot(
        key_parts=("sm100_ep_stream_p2p_v6", int(bool(has_src_idx))),
        source_files=(Path(__file__), Path(__file__).resolve().parents[1] / "cute_ptx_mem.py"),
        compile_options=cute_compile_options("--enable-tvm-ffi"),
        enable_tvm_ffi=True,
        build_fn=_build,
    )

    def _run(
        src_ptr: int,
        src_idx_ptr: int,
        dst_ptr: int,
        pool_ptrs: torch.Tensor,
        sig_ptrs: torch.Tensor,
        send_counts: torch.Tensor,
        send_starts: torch.Tensor,
        recv_counts: torch.Tensor,
        recv_starts: torch.Tensor,
        prod_epoch: torch.Tensor,
        cons_epoch: torch.Tensor,
        ep_size: int,
        my_rank: int,
        k_ctas: int,
        local_ctas: int,
        row_bytes: int,
        mb_row_bytes: int,
        peer_stride: int,
        cta_stride: int,
        half_slot_bytes: int,
        chunk_rows: int,
        grid_ctas: int,
        admit_ptr: int = 0,
    ) -> None:
        compiled(
            int(src_ptr),
            int(src_idx_ptr),
            int(dst_ptr),
            int(admit_ptr),
            pool_ptrs,
            sig_ptrs,
            send_counts,
            send_starts,
            recv_counts,
            recv_starts,
            prod_epoch,
            cons_epoch,
            int(ep_size),
            int(my_rank),
            int(k_ctas),
            int(local_ctas),
            int(row_bytes),
            int(mb_row_bytes),
            int(peer_stride),
            int(cta_stride),
            int(half_slot_bytes),
            int(chunk_rows),
            int(grid_ctas),
        )

    return _run


def _compile_sm100_ep_1hop_all2all_ep8_runner(
    k_per_peer: int = 18,
    self_ctas: int = 22,
    split_p: int = 0,
) -> Callable[..., None]:
    """Compile and AOT-cache a wide ILP=4 1-hop direct SM P2P all-to-all kernel for EP=8.

    When ``split_p > 0`` (e.g. ``2``), packs all CTAs onto destination ranks ``[split_p..7]``
    while ranks ``[0..split_p)`` are delivered concurrently by 0-SM CE.
    """
    split_p_c = int(split_p)
    k_pp_c = int(k_per_peer)
    self_c = int(self_ctas)
    if split_p_c < 0 or split_p_c >= 7:
        raise ValueError(f"invalid EP8 1hop split_p={split_p_c}")
    if k_pp_c <= 0 or k_pp_c > 64 or self_c <= 0:
        raise ValueError(f"invalid EP8 1hop grid k_per_peer={k_pp_c} self_ctas={self_c}")
    n_dst_c = 8 - split_p_c if split_p_c > 0 else 7
    n_hi_rem_c = n_dst_c - 1 if split_p_c > 0 else 7
    n_rem = 7 * k_pp_c
    n_grid = (n_rem + self_c) if split_p_c == 0 else max(n_dst_c * k_pp_c, n_hi_rem_c * k_pp_c + self_c)
    n_grid_launch = (n_grid + 1) & ~1

    def _build() -> Any:
        import cutlass.cute as cute
        from cutlass import Int32, Int64, const_expr
        from cutlass._mlir.dialects import llvm
        from cutlass.cutlass_dsl import dsl_user_op
        from quack.compile_utils import make_fake_stream

        @dsl_user_op
        def _ld_u64(addr, *, loc=None, ip=None) -> Int64:
            return Int64(
                llvm.inline_asm(
                    Int64.mlir_type,
                    [Int64(addr).ir_value(loc=loc, ip=ip)],
                    "ld.global.u64 $0, [$1];",
                    "=l,l",
                    has_side_effects=True,
                    is_align_stack=False,
                    loc=loc,
                    ip=ip,
                )
            )

        @dsl_user_op
        def _ld_nc_v4_u64(addr, *, loc=None, ip=None):
            ty = Int64.mlir_type
            st = llvm.StructType.get_literal([ty] * 4)
            res = llvm.inline_asm(
                st,
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.nc.v4.u64 {$0, $1, $2, $3}, [$4];",
                "=l,=l,=l,=l,l",
                has_side_effects=True,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
            return tuple(Int64(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(4))

        @dsl_user_op
        def _st_cs_v4_u64(addr, v0, v1, v2, v3, *, loc=None, ip=None):
            llvm.inline_asm(
                None,
                [
                    Int64(addr).ir_value(loc=loc, ip=ip),
                    Int64(v0).ir_value(loc=loc, ip=ip),
                    Int64(v1).ir_value(loc=loc, ip=ip),
                    Int64(v2).ir_value(loc=loc, ip=ip),
                    Int64(v3).ir_value(loc=loc, ip=ip),
                ],
                "st.global.cs.v4.u64 [$0], {$1, $2, $3, $4};",
                "l,l,l,l,l",
                has_side_effects=True,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def _st_rel_sys(addr, val, *, loc=None, ip=None):
            llvm.inline_asm(
                None,
                [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
                "st.release.sys.global.u32 [$0], $1;",
                "l,r",
                has_side_effects=True,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def _ld_acq_sys(addr, *, loc=None, ip=None) -> Int32:
            return Int32(
                llvm.inline_asm(
                    Int32.mlir_type,
                    [Int64(addr).ir_value(loc=loc, ip=ip)],
                    "ld.acquire.sys.global.u32 $0, [$1];",
                    "=r,l",
                    has_side_effects=True,
                    is_align_stack=False,
                    loc=loc,
                    ip=ip,
                )
            )

        @dsl_user_op
        def _bar(*, loc=None, ip=None):
            llvm.inline_asm(None, [], "bar.sync 0;", "", has_side_effects=True, is_align_stack=False, loc=loc, ip=ip)

        class _Sm100Ep1HopAll2AllEp8Kernel:
            @cute.jit
            def __call__(
                self,
                src_p,
                mPeerDst,
                mPeerSig,
                my_rank,
                row_bytes,
                ack_slot_off,
                prev_ack,
                sm_epoch,
                sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7,
                ss0, ss1, ss2, ss3, ss4, ss5, ss6, ss7,
                po0, po1, po2, po3, po4, po5, po6, po7,
                stream,
            ):
                self.kernel(
                    src_p, mPeerDst, mPeerSig, my_rank, row_bytes, ack_slot_off, prev_ack, sm_epoch,
                    sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7,
                    ss0, ss1, ss2, ss3, ss4, ss5, ss6, ss7,
                    po0, po1, po2, po3, po4, po5, po6, po7,
                ).launch(grid=(n_grid_launch, 1, 1), block=(512, 1, 1), cluster=(2, 1, 1), stream=stream)

            @cute.kernel
            def kernel(
                self,
                src_p,
                mPeerDst,
                mPeerSig,
                my_rank,
                row_bytes,
                ack_slot_off,
                prev_ack,
                sm_epoch,
                sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7,
                ss0, ss1, ss2, ss3, ss4, ss5, ss6, ss7,
                po0, po1, po2, po3, po4, po5, po6, po7,
            ):
                bidx, _, _ = cute.arch.block_idx()
                tidx, _, _ = cute.arch.thread_idx()
                bid = Int64(bidx)
                tid = Int64(tidx)
                rk = Int64(my_rank)
                rb = Int64(row_bytes)
                p_dst_tbl = mPeerDst.iterator.toint()
                p_sig_tbl = mPeerSig.iterator.toint()
                is_rem = Int32(0)
                active = Int32(1)
                k_idx = Int64(0)
                peer_slot = Int64(0)
                dst_rk = rk
                if const_expr(split_p_c == 0):
                    if bid >= Int64(n_grid):
                        active = Int32(0)
                    elif bid < Int64(n_rem):
                        is_rem = Int32(1)
                        peer_slot = bid % Int64(7)
                        k_idx = bid // Int64(7)
                        dst_rk = peer_slot if peer_slot < rk else peer_slot + Int64(1)
                    else:
                        k_idx = bid - Int64(n_rem)
                else:
                    if rk < Int64(split_p_c):
                        if bid < Int64(n_dst_c * k_pp_c):
                            is_rem = Int32(1)
                            peer_slot = bid % Int64(n_dst_c)
                            k_idx = bid // Int64(n_dst_c)
                            dst_rk = Int64(split_p_c) + peer_slot
                        else:
                            active = Int32(0)
                    else:
                        if bid < Int64(n_hi_rem_c * k_pp_c):
                            is_rem = Int32(1)
                            peer_slot = bid % Int64(n_hi_rem_c)
                            k_idx = bid // Int64(n_hi_rem_c)
                            raw_dst = Int64(split_p_c) + peer_slot
                            dst_rk = raw_dst if raw_dst < rk else raw_dst + Int64(1)
                        elif bid < Int64(n_hi_rem_c * k_pp_c + self_c):
                            k_idx = bid - Int64(n_hi_rem_c * k_pp_c)
                            dst_rk = rk
                        else:
                            active = Int32(0)

                if active != Int32(0):
                    cnt_rows = Int64(sc7)
                    st_rows = Int64(ss7)
                    p_off = po7
                    if dst_rk == Int64(0):
                        cnt_rows = Int64(sc0); st_rows = Int64(ss0); p_off = po0
                    elif dst_rk == Int64(1):
                        cnt_rows = Int64(sc1); st_rows = Int64(ss1); p_off = po1
                    elif dst_rk == Int64(2):
                        cnt_rows = Int64(sc2); st_rows = Int64(ss2); p_off = po2
                    elif dst_rk == Int64(3):
                        cnt_rows = Int64(sc3); st_rows = Int64(ss3); p_off = po3
                    elif dst_rk == Int64(4):
                        cnt_rows = Int64(sc4); st_rows = Int64(ss4); p_off = po4
                    elif dst_rk == Int64(5):
                        cnt_rows = Int64(sc5); st_rows = Int64(ss5); p_off = po5
                    elif dst_rk == Int64(6):
                        cnt_rows = Int64(sc6); st_rows = Int64(ss6); p_off = po6

                    if (is_rem != Int32(0)) and (prev_ack > Int32(0)):
                        if tid == Int64(0):
                            my_ack = _ld_u64(p_sig_tbl + rk * Int64(8)) + Int64(ack_slot_off) + dst_rk * Int64(8)
                            while _ld_acq_sys(my_ack) < prev_ack:
                                pass
                        _bar()

                    n_v8 = (cnt_rows * rb) >> Int64(5)
                    if n_v8 > Int64(0):
                        d_base = _ld_u64(p_dst_tbl + dst_rk * Int64(8)) + p_off
                        s_base = src_p + st_rows * rb
                        denom = Int64(k_pp_c) if (is_rem != Int32(0)) else Int64(self_c)
                        per = n_v8 // denom
                        rem = n_v8 % denom
                        lo = k_idx * per + (k_idx if k_idx < rem else rem)
                        hi = lo + per + (Int64(1) if k_idx < rem else Int64(0))
                        v = lo + tid
                        step = Int64(512)
                        while v + Int64(1536) < hi:
                            b0 = v << Int64(5)
                            b1 = (v + step) << Int64(5)
                            b2 = (v + Int64(1024)) << Int64(5)
                            b3 = (v + Int64(1536)) << Int64(5)
                            x0, x1, x2, x3 = _ld_nc_v4_u64(s_base + b0)
                            y0, y1, y2, y3 = _ld_nc_v4_u64(s_base + b1)
                            z0, z1, z2, z3 = _ld_nc_v4_u64(s_base + b2)
                            w0, w1, w2, w3 = _ld_nc_v4_u64(s_base + b3)
                            _st_cs_v4_u64(d_base + b0, x0, x1, x2, x3)
                            _st_cs_v4_u64(d_base + b1, y0, y1, y2, y3)
                            _st_cs_v4_u64(d_base + b2, z0, z1, z2, z3)
                            _st_cs_v4_u64(d_base + b3, w0, w1, w2, w3)
                            v = v + Int64(2048)
                        while v < hi:
                            b0 = v << Int64(5)
                            x0, x1, x2, x3 = _ld_nc_v4_u64(s_base + b0)
                            _st_cs_v4_u64(d_base + b0, x0, x1, x2, x3)
                            v = v + step

                    if is_rem != Int32(0):
                        _bar()
                        if tid == Int64(0):
                            sig_off = Int64(_BW_CE_SM1HOP_WIDE_SIG_OFF)
                            d_sig = _ld_u64(p_sig_tbl + dst_rk * Int64(8)) + sig_off + (rk * Int64(64) + k_idx) * Int64(4)
                            _st_rel_sys(d_sig, sm_epoch)
                            if const_expr(split_p_c == 0):
                                my_sig = _ld_u64(p_sig_tbl + rk * Int64(8)) + sig_off + (dst_rk * Int64(64) + k_idx) * Int64(4)
                                while _ld_acq_sys(my_sig) < sm_epoch:
                                    pass
                            elif rk >= Int64(split_p_c):
                                my_sig = _ld_u64(p_sig_tbl + rk * Int64(8)) + sig_off + (dst_rk * Int64(64) + k_idx) * Int64(4)
                                while _ld_acq_sys(my_sig) < sm_epoch:
                                    pass
                                if peer_slot < Int64(split_p_c):
                                    my_sig2 = _ld_u64(p_sig_tbl + rk * Int64(8)) + sig_off + (peer_slot * Int64(64) + k_idx) * Int64(4)
                                    while _ld_acq_sys(my_sig2) < sm_epoch:
                                        pass
                                if const_expr(split_p_c == 4) and peer_slot == Int64(0):
                                    # n_hi_rem_c == 3 (peer_slot in 0..2): peer_slot 0 also waits for low rank 3.
                                    my_sig3 = _ld_u64(p_sig_tbl + rk * Int64(8)) + sig_off + (Int64(3) * Int64(64) + k_idx) * Int64(4)
                                    while _ld_acq_sys(my_sig3) < sm_epoch:
                                        pass

        m1 = cute.runtime.make_fake_tensor(Int64, (8,), stride=(1,), assumed_align=8)
        m2 = cute.runtime.make_fake_tensor(Int64, (8,), stride=(1,), assumed_align=8)
        return cute.compile(
            _Sm100Ep1HopAll2AllEp8Kernel(),
            Int64(0), m1, m2, Int32(0), Int32(0), Int32(0), Int32(0), Int32(0),
            Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0),
            Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0),
            Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
            make_fake_stream(),
            options=cute_compile_options("--enable-tvm-ffi"),
        )

    compiled = load_or_compile_cute_aot(
        key_parts=("sm100_ep_1hop_all2all_ep8_wide_v4", k_pp_c, self_c, split_p_c),
        source_files=(Path(__file__),),
        compile_options=cute_compile_options("--enable-tvm-ffi"),
        enable_tvm_ffi=True,
        build_fn=_build,
    )

    def _run(
        src_ptr: int,
        peer_dst_ptrs_dev: torch.Tensor,
        peer_sig_ptrs_dev: torch.Tensor,
        my_rank: int,
        row_bytes: int,
        ack_slot_off: int,
        prev_ack: int,
        sm_epoch: int,
        sc: list[int],
        ss: list[int],
        po: list[int],
    ) -> None:
        compiled(
            int(src_ptr),
            peer_dst_ptrs_dev,
            peer_sig_ptrs_dev,
            int(my_rank),
            int(row_bytes),
            int(ack_slot_off),
            int(prev_ack),
            int(sm_epoch),
            sc[0], sc[1], sc[2], sc[3],
            sc[4], sc[5], sc[6], sc[7],
            ss[0], ss[1], ss[2], ss[3],
            ss[4], ss[5], ss[6], ss[7],
            po[0], po[1], po[2], po[3],
            po[4], po[5], po[6], po[7],
        )

    return _run


def _compile_sm100_ep_1hop_all2all_ep4_runner(
    k_per_peer: int = 42,
    self_ctas: int = 26,
    split_p: int = 0,
) -> Callable[..., None]:
    """Compile and AOT-cache a wide ILP=4 1-hop direct SM P2P all-to-all kernel for EP=4.

    When ``split_p > 0`` (e.g. ``2``), packs all CTAs onto destination ranks ``[split_p..3]``
    while ranks ``[0..split_p)`` are delivered concurrently by 0-SM CE.
    """
    split_p_c = int(split_p)
    k_pp_c = int(k_per_peer)
    self_c = int(self_ctas)
    if split_p_c < 0 or split_p_c >= 3:
        raise ValueError(f"invalid EP4 1hop split_p={split_p_c}")
    if k_pp_c <= 0 or k_pp_c > 64 or self_c <= 0:
        raise ValueError(f"invalid EP4 1hop grid k_per_peer={k_pp_c} self_ctas={self_c}")
    n_dst_c = 4 - split_p_c if split_p_c > 0 else 3
    n_hi_rem_c = n_dst_c - 1 if split_p_c > 0 else 3
    n_rem = 3 * k_pp_c
    n_grid = (n_rem + self_c) if split_p_c == 0 else max(n_dst_c * k_pp_c, n_hi_rem_c * k_pp_c + self_c)
    n_grid_launch = (n_grid + 1) & ~1

    def _build() -> Any:
        import cutlass.cute as cute
        from cutlass import Int32, Int64, const_expr
        from cutlass._mlir.dialects import llvm
        from cutlass.cutlass_dsl import dsl_user_op
        from quack.compile_utils import make_fake_stream

        @dsl_user_op
        def _ld_u64(addr, *, loc=None, ip=None) -> Int64:
            return Int64(llvm.inline_asm(
                Int64.mlir_type, [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.u64 $0, [$1];", "=l,l",
                has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
            ))

        @dsl_user_op
        def _ld_nc_v4_u64(addr, *, loc=None, ip=None):
            ty = Int64.mlir_type
            st = llvm.StructType.get_literal([ty] * 4)
            res = llvm.inline_asm(
                st, [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.nc.v4.u64 {$0, $1, $2, $3}, [$4];", "=l,=l,=l,=l,l",
                has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
            )
            return tuple(Int64(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(4))

        @dsl_user_op
        def _st_cs_v4_u64(addr, v0, v1, v2, v3, *, loc=None, ip=None):
            llvm.inline_asm(
                None,
                [Int64(addr).ir_value(loc=loc, ip=ip), Int64(v0).ir_value(loc=loc, ip=ip),
                 Int64(v1).ir_value(loc=loc, ip=ip), Int64(v2).ir_value(loc=loc, ip=ip),
                 Int64(v3).ir_value(loc=loc, ip=ip)],
                "st.global.cs.v4.u64 [$0], {$1, $2, $3, $4};", "l,l,l,l,l",
                has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
            )

        @dsl_user_op
        def _st_rel_sys(addr, val, *, loc=None, ip=None):
            llvm.inline_asm(
                None, [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
                "st.release.sys.global.u32 [$0], $1;", "l,r",
                has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
            )

        @dsl_user_op
        def _ld_acq_sys(addr, *, loc=None, ip=None) -> Int32:
            return Int32(llvm.inline_asm(
                Int32.mlir_type, [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.acquire.sys.global.u32 $0, [$1];", "=r,l",
                has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
            ))

        @dsl_user_op
        def _bar(*, loc=None, ip=None):
            llvm.inline_asm(None, [], "bar.sync 0;", "", has_side_effects=True, is_align_stack=False, loc=loc, ip=ip)

        class _Sm100Ep1HopAll2AllEp4Kernel:
            @cute.jit
            def __call__(
                self, src_p, mPeerDst, mPeerSig, my_rank, row_bytes, ack_slot_off, prev_ack, sm_epoch,
                sc0, sc1, sc2, sc3, ss0, ss1, ss2, ss3, po0, po1, po2, po3, stream,
            ):
                self.kernel(
                    src_p, mPeerDst, mPeerSig, my_rank, row_bytes, ack_slot_off, prev_ack, sm_epoch,
                    sc0, sc1, sc2, sc3, ss0, ss1, ss2, ss3, po0, po1, po2, po3,
                ).launch(grid=(n_grid_launch, 1, 1), block=(512, 1, 1), cluster=(2, 1, 1), stream=stream)

            @cute.kernel
            def kernel(
                self, src_p, mPeerDst, mPeerSig, my_rank, row_bytes, ack_slot_off, prev_ack, sm_epoch,
                sc0, sc1, sc2, sc3, ss0, ss1, ss2, ss3, po0, po1, po2, po3,
            ):
                bidx, _, _ = cute.arch.block_idx()
                tidx, _, _ = cute.arch.thread_idx()
                bid = Int64(bidx); tid = Int64(tidx)
                rk = Int64(my_rank); rb = Int64(row_bytes)
                p_dst_tbl = mPeerDst.iterator.toint()
                p_sig_tbl = mPeerSig.iterator.toint()
                is_rem = Int32(0)
                active = Int32(1)
                k_idx = Int64(0)
                peer_slot = Int64(0)
                dst_rk = rk
                if const_expr(split_p_c == 0):
                    if bid >= Int64(n_grid):
                        active = Int32(0)
                    elif bid < Int64(n_rem):
                        is_rem = Int32(1)
                        peer_slot = bid % Int64(3)
                        k_idx = bid // Int64(3)
                        dst_rk = peer_slot if peer_slot < rk else peer_slot + Int64(1)
                    else:
                        k_idx = bid - Int64(n_rem)
                else:
                    if rk < Int64(split_p_c):
                        if bid < Int64(n_dst_c * k_pp_c):
                            is_rem = Int32(1)
                            peer_slot = bid % Int64(n_dst_c)
                            k_idx = bid // Int64(n_dst_c)
                            dst_rk = Int64(split_p_c) + peer_slot
                        else:
                            active = Int32(0)
                    else:
                        if bid < Int64(n_hi_rem_c * k_pp_c):
                            is_rem = Int32(1)
                            peer_slot = bid % Int64(n_hi_rem_c)
                            k_idx = bid // Int64(n_hi_rem_c)
                            raw_dst = Int64(split_p_c) + peer_slot
                            dst_rk = raw_dst if raw_dst < rk else raw_dst + Int64(1)
                        elif bid < Int64(n_hi_rem_c * k_pp_c + self_c):
                            k_idx = bid - Int64(n_hi_rem_c * k_pp_c)
                            dst_rk = rk
                        else:
                            active = Int32(0)
                if active != Int32(0):
                    cnt_rows = Int64(sc3); st_rows = Int64(ss3); p_off = po3
                    if dst_rk == Int64(0):
                        cnt_rows = Int64(sc0); st_rows = Int64(ss0); p_off = po0
                    elif dst_rk == Int64(1):
                        cnt_rows = Int64(sc1); st_rows = Int64(ss1); p_off = po1
                    elif dst_rk == Int64(2):
                        cnt_rows = Int64(sc2); st_rows = Int64(ss2); p_off = po2
                    if (is_rem != Int32(0)) and (prev_ack > Int32(0)):
                        if tid == Int64(0):
                            my_ack = _ld_u64(p_sig_tbl + rk * Int64(8)) + Int64(ack_slot_off) + dst_rk * Int64(8)
                            while _ld_acq_sys(my_ack) < prev_ack:
                                pass
                        _bar()
                    n_v8 = (cnt_rows * rb) >> Int64(5)
                    if n_v8 > Int64(0):
                        d_base = _ld_u64(p_dst_tbl + dst_rk * Int64(8)) + p_off
                        s_base = src_p + st_rows * rb
                        denom = Int64(k_pp_c) if (is_rem != Int32(0)) else Int64(self_c)
                        per = n_v8 // denom
                        rem = n_v8 % denom
                        lo = k_idx * per + (k_idx if k_idx < rem else rem)
                        hi = lo + per + (Int64(1) if k_idx < rem else Int64(0))
                        v = lo + tid
                        step = Int64(512)
                        while v + Int64(1536) < hi:
                            b0 = v << Int64(5); b1 = (v + step) << Int64(5)
                            b2 = (v + Int64(1024)) << Int64(5); b3 = (v + Int64(1536)) << Int64(5)
                            x0, x1, x2, x3 = _ld_nc_v4_u64(s_base + b0)
                            y0, y1, y2, y3 = _ld_nc_v4_u64(s_base + b1)
                            z0, z1, z2, z3 = _ld_nc_v4_u64(s_base + b2)
                            w0, w1, w2, w3 = _ld_nc_v4_u64(s_base + b3)
                            _st_cs_v4_u64(d_base + b0, x0, x1, x2, x3)
                            _st_cs_v4_u64(d_base + b1, y0, y1, y2, y3)
                            _st_cs_v4_u64(d_base + b2, z0, z1, z2, z3)
                            _st_cs_v4_u64(d_base + b3, w0, w1, w2, w3)
                            v = v + Int64(2048)
                        while v < hi:
                            b0 = v << Int64(5)
                            x0, x1, x2, x3 = _ld_nc_v4_u64(s_base + b0)
                            _st_cs_v4_u64(d_base + b0, x0, x1, x2, x3)
                            v = v + step
                    if is_rem != Int32(0):
                        _bar()
                        if tid == Int64(0):
                            sig_off = Int64(_BW_CE_SM1HOP_WIDE_SIG_OFF)
                            d_sig = _ld_u64(p_sig_tbl + dst_rk * Int64(8)) + sig_off + (rk * Int64(64) + k_idx) * Int64(4)
                            _st_rel_sys(d_sig, sm_epoch)
                            if const_expr(split_p_c == 0):
                                my_sig = _ld_u64(p_sig_tbl + rk * Int64(8)) + sig_off + (dst_rk * Int64(64) + k_idx) * Int64(4)
                                while _ld_acq_sys(my_sig) < sm_epoch:
                                    pass
                            elif rk >= Int64(split_p_c):
                                my_sig = _ld_u64(p_sig_tbl + rk * Int64(8)) + sig_off + (dst_rk * Int64(64) + k_idx) * Int64(4)
                                while _ld_acq_sys(my_sig) < sm_epoch:
                                    pass
                                if const_expr(split_p_c == 2):
                                    # Both low ranks (0 and 1) send SM 1-hop writes to rk in {2, 3}.
                                    my_sig0 = _ld_u64(p_sig_tbl + rk * Int64(8)) + sig_off + (Int64(0) * Int64(64) + k_idx) * Int64(4)
                                    while _ld_acq_sys(my_sig0) < sm_epoch:
                                        pass
                                    my_sig1 = _ld_u64(p_sig_tbl + rk * Int64(8)) + sig_off + (Int64(1) * Int64(64) + k_idx) * Int64(4)
                                    while _ld_acq_sys(my_sig1) < sm_epoch:
                                        pass
                                elif peer_slot < Int64(split_p_c):
                                    my_sig2 = _ld_u64(p_sig_tbl + rk * Int64(8)) + sig_off + (peer_slot * Int64(64) + k_idx) * Int64(4)
                                    while _ld_acq_sys(my_sig2) < sm_epoch:
                                        pass

        m1 = cute.runtime.make_fake_tensor(Int64, (4,), stride=(1,), assumed_align=8)
        m2 = cute.runtime.make_fake_tensor(Int64, (4,), stride=(1,), assumed_align=8)
        return cute.compile(
            _Sm100Ep1HopAll2AllEp4Kernel(),
            Int64(0), m1, m2, Int32(0), Int32(0), Int32(0), Int32(0), Int32(0),
            Int32(0), Int32(0), Int32(0), Int32(0),
            Int32(0), Int32(0), Int32(0), Int32(0),
            Int64(0), Int64(0), Int64(0), Int64(0),
            make_fake_stream(), options=cute_compile_options("--enable-tvm-ffi"),
        )

    compiled = load_or_compile_cute_aot(
        key_parts=("sm100_ep_1hop_all2all_ep4_wide_v3", k_pp_c, self_c, split_p_c),
        source_files=(Path(__file__),),
        compile_options=cute_compile_options("--enable-tvm-ffi"),
        enable_tvm_ffi=True, build_fn=_build,
    )

    def _run(
        src_ptr: int, peer_dst_ptrs_dev: torch.Tensor, peer_sig_ptrs_dev: torch.Tensor,
        my_rank: int, row_bytes: int, ack_slot_off: int, prev_ack: int, sm_epoch: int,
        sc: list[int], ss: list[int], po: list[int],
    ) -> None:
        compiled(
            int(src_ptr), peer_dst_ptrs_dev, peer_sig_ptrs_dev,
            int(my_rank), int(row_bytes), int(ack_slot_off), int(prev_ack), int(sm_epoch),
            sc[0], sc[1], sc[2], sc[3], ss[0], ss[1], ss[2], ss[3], po[0], po[1], po[2], po[3],
        )

    return _run


def _get_sm100_ep_1hop_all2all_ep4_runner(
    k_per_peer: int = 42, self_ctas: int = 26, split_p: int = 0,
) -> Callable[..., None]:
    key = ("ep_1hop_all2all_ep4_v3", int(k_per_peer), int(self_ctas), int(split_p))
    cache = _sm100_ep_cute_cache()
    runner = cache.get(key)
    if runner is not None:
        return runner
    with _SM100_EP_CUTE_LOCK:
        runner = cache.get(key)
        if runner is not None:
            return runner
        runner = _compile_sm100_ep_1hop_all2all_ep4_runner(k_per_peer, self_ctas, split_p)
        cache[key] = runner
    return runner


def _get_sm100_ep_1hop_all2all_ep8_runner(
    k_per_peer: int = 18,
    self_ctas: int = 22,
    split_p: int = 0,
) -> Callable[..., None]:
    key = ("ep_1hop_all2all_ep8_v4", int(k_per_peer), int(self_ctas), int(split_p))
    cache = _sm100_ep_cute_cache()
    runner = cache.get(key)
    if runner is not None:
        return runner
    with _SM100_EP_CUTE_LOCK:
        runner = cache.get(key)
        if runner is not None:
            return runner
        runner = _compile_sm100_ep_1hop_all2all_ep8_runner(k_per_peer, self_ctas, split_p)
        cache[key] = runner
    return runner


def _compile_sm100_ep_ce_ack_all_runner(ep_size: int) -> Callable[..., None]:
    """Compile a 1-warp parallel non-blocking st.release.sys ACK broadcast (no atomic round-trip)."""
    ep_c = int(ep_size)
    if ep_c not in (4, 8):
        raise ValueError(f"unsupported ce_ack_all ep_size={ep_c}")

    def _build() -> Any:
        import cutlass.cute as cute
        from cutlass import Int32, Int64
        from cutlass._mlir.dialects import llvm
        from cutlass.cutlass_dsl import dsl_user_op
        from quack.compile_utils import make_fake_stream

        @dsl_user_op
        def _ld_u64(addr, *, loc=None, ip=None) -> Int64:
            return Int64(llvm.inline_asm(
                Int64.mlir_type, [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.u64 $0, [$1];", "=l,l",
                has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
            ))

        @dsl_user_op
        def _st_rel_sys(addr, val, *, loc=None, ip=None):
            llvm.inline_asm(
                None, [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
                "st.release.sys.global.u32 [$0], $1;", "l,r",
                has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
            )

        class _Sm100EpCeAckAllKernel:
            @cute.jit
            def __call__(self, mPeerSig, my_rank, ack_slot_off, target_epoch, stream):
                self.kernel(mPeerSig, my_rank, ack_slot_off, target_epoch).launch(
                    grid=(1, 1, 1), block=(32, 1, 1), stream=stream,
                )

            @cute.kernel
            def kernel(self, mPeerSig, my_rank, ack_slot_off, target_epoch):
                tidx, _, _ = cute.arch.thread_idx()
                tid = Int64(tidx)
                rk = Int64(my_rank)
                if (target_epoch > Int32(0)) and (tid < Int64(ep_c)) and (tid != rk):
                    p_sig_tbl = mPeerSig.iterator.toint()
                    d_sig = _ld_u64(p_sig_tbl + tid * Int64(8)) + Int64(ack_slot_off) + rk * Int64(8)
                    _st_rel_sys(d_sig, target_epoch)

        m_sig = cute.runtime.make_fake_tensor(Int64, (ep_c,), stride=(1,), assumed_align=8)
        return cute.compile(
            _Sm100EpCeAckAllKernel(),
            m_sig, Int32(0), Int32(0), Int32(0),
            make_fake_stream(), options=cute_compile_options("--enable-tvm-ffi"),
        )

    compiled = load_or_compile_cute_aot(
        key_parts=("sm100_ep_ce_ack_all_v1", ep_c),
        source_files=(Path(__file__),),
        compile_options=cute_compile_options("--enable-tvm-ffi"),
        enable_tvm_ffi=True,
        build_fn=_build,
    )

    def _run(peer_sig_ptrs_dev: torch.Tensor, my_rank: int, ack_slot_off: int, target_epoch: int) -> None:
        compiled(peer_sig_ptrs_dev, int(my_rank), int(ack_slot_off), int(target_epoch))

    return _run


def _get_sm100_ep_ce_ack_all_runner(ep_size: int) -> Callable[..., None]:
    key = ("ep_ce_ack_all_v1", int(ep_size))
    cache = _sm100_ep_cute_cache()
    runner = cache.get(key)
    if runner is not None:
        return runner
    with _SM100_EP_CUTE_LOCK:
        runner = cache.get(key)
        if runner is not None:
            return runner
        runner = _compile_sm100_ep_ce_ack_all_runner(ep_size)
        cache[key] = runner
    return runner


def _compile_sm100_ep_1hop_slot_meta_push_runner(ep_size: int) -> Callable[..., None]:
    """Compile a 1-CTA/peer fire-and-forget 1-hop 16B/row slot_meta push kernel reading smat on GPU."""
    ep_c = int(ep_size)
    if ep_c not in (4, 8):
        raise ValueError(f"unsupported slot_meta push ep_size={ep_c}")
    smat_base_bytes = (8 * ep_c + 2 + ep_c * ep_c) * 4

    def _build() -> Any:
        import cutlass.cute as cute
        from cutlass import Int32, Int64
        from cutlass._mlir.dialects import llvm
        from cutlass.cutlass_dsl import dsl_user_op
        from quack.compile_utils import make_fake_stream

        @dsl_user_op
        def _ld_u64(addr, *, loc=None, ip=None) -> Int64:
            return Int64(llvm.inline_asm(
                Int64.mlir_type, [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.u64 $0, [$1];", "=l,l",
                has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
            ))

        @dsl_user_op
        def _ld_i32(addr, *, loc=None, ip=None) -> Int32:
            return Int32(llvm.inline_asm(
                Int32.mlir_type, [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.s32 $0, [$1];", "=r,l",
                has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
            ))

        @dsl_user_op
        def _ld_nc_v2_u64(addr, *, loc=None, ip=None):
            ty = Int64.mlir_type
            st = llvm.StructType.get_literal([ty, ty])
            res = llvm.inline_asm(
                st, [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.nc.v2.u64 {$0, $1}, [$2];", "=l,=l,l",
                has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
            )
            return (
                Int64(llvm.extractvalue(ty, res, [0], loc=loc, ip=ip)),
                Int64(llvm.extractvalue(ty, res, [1], loc=loc, ip=ip)),
            )

        @dsl_user_op
        def _st_cs_v2_u64(addr, v0, v1, *, loc=None, ip=None):
            llvm.inline_asm(
                None,
                [Int64(addr).ir_value(loc=loc, ip=ip), Int64(v0).ir_value(loc=loc, ip=ip),
                 Int64(v1).ir_value(loc=loc, ip=ip)],
                "st.global.cs.v2.u64 [$0], {$1, $2};", "l,l,l",
                has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
            )

        @dsl_user_op
        def _st_rel_sys(addr, val, *, loc=None, ip=None):
            llvm.inline_asm(
                None, [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
                "st.release.sys.global.u32 [$0], $1;", "l,r",
                has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
            )

        @dsl_user_op
        def _ld_acq_sys(addr, *, loc=None, ip=None) -> Int32:
            return Int32(llvm.inline_asm(
                Int32.mlir_type, [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.acquire.sys.global.u32 $0, [$1];", "=r,l",
                has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
            ))

        @dsl_user_op
        def _bar(*, loc=None, ip=None):
            llvm.inline_asm(None, [], "bar.sync 0;", "", has_side_effects=True, is_align_stack=False, loc=loc, ip=ip)

        class _Sm100Ep1HopSlotMetaPushGpuMeta:
            @cute.jit
            def __call__(
                self, src_p, meta_buf_p, mPeerDst, mPeerSig, my_rank,
                sig_slot_off, ack_slot_off, prev_ack, sm_epoch, stream,
            ):
                self.kernel(
                    src_p, meta_buf_p, mPeerDst, mPeerSig, my_rank,
                    sig_slot_off, ack_slot_off, prev_ack, sm_epoch,
                ).launch(grid=(ep_c, 1, 1), block=(256, 1, 1), stream=stream)

            @cute.kernel
            def kernel(
                self, src_p, meta_buf_p, mPeerDst, mPeerSig, my_rank,
                sig_slot_off, ack_slot_off, prev_ack, sm_epoch,
            ):
                bidx, _, _ = cute.arch.block_idx()
                tidx, _, _ = cute.arch.thread_idx()
                dst_rk = Int64(bidx)
                tid = Int64(tidx)
                rk = Int64(my_rank)
                p_dst_tbl = mPeerDst.iterator.toint()
                p_sig_tbl = mPeerSig.iterator.toint()
                smat_p = meta_buf_p + Int64(smat_base_bytes)
                ep64 = Int64(ep_c)
                cnt_rows = Int64(_ld_i32(smat_p + ((rk * ep64 + dst_rk) << Int64(2))))
                st_rows = Int64(0)
                q = Int64(0)
                while q < dst_rk:
                    st_rows = st_rows + Int64(_ld_i32(smat_p + ((rk * ep64 + q) << Int64(2))))
                    q = q + Int64(1)
                p_rows = Int64(0)
                q2 = Int64(0)
                while q2 < rk:
                    p_rows = p_rows + Int64(_ld_i32(smat_p + ((q2 * ep64 + dst_rk) << Int64(2))))
                    q2 = q2 + Int64(1)
                p_off = p_rows << Int64(4)
                is_rem = dst_rk != rk
                if is_rem and (prev_ack > Int32(0)):
                    if tid == Int64(0):
                        my_ack = _ld_u64(p_sig_tbl + rk * Int64(8)) + Int64(ack_slot_off) + dst_rk * Int64(8)
                        while _ld_acq_sys(my_ack) < prev_ack:
                            pass
                    _bar()
                if cnt_rows > Int64(0):
                    d_base = _ld_u64(p_dst_tbl + dst_rk * Int64(8)) + p_off
                    s_base = src_p + (st_rows << Int64(4))
                    v = tid
                    while v < cnt_rows:
                        b0 = v << Int64(4)
                        x0, x1 = _ld_nc_v2_u64(s_base + b0)
                        _st_cs_v2_u64(d_base + b0, x0, x1)
                        v = v + Int64(256)
                if is_rem:
                    _bar()
                    if tid == Int64(0):
                        d_sig = _ld_u64(p_sig_tbl + dst_rk * Int64(8)) + Int64(sig_slot_off) + rk * Int64(8)
                        _st_rel_sys(d_sig, sm_epoch)

        m1 = cute.runtime.make_fake_tensor(Int64, (ep_c,), stride=(1,), assumed_align=8)
        m2 = cute.runtime.make_fake_tensor(Int64, (ep_c,), stride=(1,), assumed_align=8)
        return cute.compile(
            _Sm100Ep1HopSlotMetaPushGpuMeta(),
            Int64(0), Int64(0), m1, m2, Int32(0), Int32(0), Int32(0), Int32(0), Int32(0),
            make_fake_stream(), options=cute_compile_options("--enable-tvm-ffi"),
        )

    compiled = load_or_compile_cute_aot(
        key_parts=("sm100_ep_1hop_slot_meta_push_gm_v2", ep_c),
        source_files=(Path(__file__),),
        compile_options=cute_compile_options("--enable-tvm-ffi"),
        enable_tvm_ffi=True,
        build_fn=_build,
    )

    def _run(
        src_ptr: int, meta_buf_ptr: int, peer_dst_ptrs_dev: torch.Tensor, peer_sig_ptrs_dev: torch.Tensor,
        my_rank: int, sig_slot_off: int, ack_slot_off: int, prev_ack: int, sm_epoch: int,
    ) -> None:
        compiled(
            int(src_ptr), int(meta_buf_ptr), peer_dst_ptrs_dev, peer_sig_ptrs_dev,
            int(my_rank), int(sig_slot_off), int(ack_slot_off), int(prev_ack), int(sm_epoch),
        )

    return _run


def _get_sm100_ep_1hop_slot_meta_push_runner(ep_size: int) -> Callable[..., None]:
    key = ("ep_1hop_slot_meta_push_gm_v2", int(ep_size))
    cache = _sm100_ep_cute_cache()
    runner = cache.get(key)
    if runner is not None:
        return runner
    with _SM100_EP_CUTE_LOCK:
        runner = cache.get(key)
        if runner is not None:
            return runner
        runner = _compile_sm100_ep_1hop_slot_meta_push_runner(ep_size)
        cache[key] = runner
    return runner


def _compile_sm100_ep_1hop_disp_src_idx_ep8_runner() -> Callable[..., None]:
    """Compile AOT-cached 1-hop direct SM P2P dispatch with src_idx gather for EP=8 (128x512)."""

    def _build() -> Any:
        import cutlass
        import cutlass.cute as cute
        from cutlass import Int32, Int64
        from cutlass.cutlass_dsl import dsl_user_op
        from cutlass._mlir.dialects import llvm
        from quack.compile_utils import make_fake_stream

        @dsl_user_op
        def _ld_u64(addr, *, loc=None, ip=None) -> Int64:
            return Int64(
                llvm.inline_asm(
                    Int64.mlir_type, [Int64(addr).ir_value(loc=loc, ip=ip)],
                    "ld.global.nc.u64 $0, [$1];", "=l,l",
                    has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
                )
            )

        @dsl_user_op
        def _ld_u32(addr, *, loc=None, ip=None) -> Int32:
            return Int32(
                llvm.inline_asm(
                    Int32.mlir_type, [Int64(addr).ir_value(loc=loc, ip=ip)],
                    "ld.global.nc.u32 $0, [$1];", "=r,l",
                    has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
                )
            )

        @dsl_user_op
        def _ld_nc_v4_u64(addr, *, loc=None, ip=None):
            ty = Int64.mlir_type
            st = llvm.StructType.get_literal([ty] * 4)
            res = llvm.inline_asm(
                st, [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.nc.v4.u64 {$0, $1, $2, $3}, [$4];", "=l,=l,=l,=l,l",
                has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
            )
            return tuple(Int64(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(4))

        @dsl_user_op
        def _st_cs_v4_u64(addr, x0, x1, x2, x3, *, loc=None, ip=None):
            llvm.inline_asm(
                None,
                [
                    Int64(addr).ir_value(loc=loc, ip=ip),
                    Int64(x0).ir_value(loc=loc, ip=ip),
                    Int64(x1).ir_value(loc=loc, ip=ip),
                    Int64(x2).ir_value(loc=loc, ip=ip),
                    Int64(x3).ir_value(loc=loc, ip=ip),
                ],
                "st.global.cs.v4.u64 [$0], {$1, $2, $3, $4};", "l,l,l,l,l",
                has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
            )

        @dsl_user_op
        def _st_rel_sys(addr, val, *, loc=None, ip=None):
            llvm.inline_asm(
                None, [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
                "st.release.sys.global.u32 [$0], $1;", "l,r",
                has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
            )

        @dsl_user_op
        def _ld_acq_sys(addr, *, loc=None, ip=None) -> Int32:
            return Int32(
                llvm.inline_asm(
                    Int32.mlir_type, [Int64(addr).ir_value(loc=loc, ip=ip)],
                    "ld.acquire.sys.global.u32 $0, [$1];", "=r,l",
                    has_side_effects=True, is_align_stack=False, loc=loc, ip=ip,
                )
            )

        @dsl_user_op
        def _bar(*, loc=None, ip=None):
            llvm.inline_asm(None, [], "bar.sync 0;", "", has_side_effects=True, is_align_stack=False, loc=loc, ip=ip)

        class _Sm100Ep1HopDispSrcIdxEp8Kernel:
            @cute.jit
            def __call__(
                self, src_p, src_idx_p, mPeerDst, mPeerSig,
                my_rank, row_bytes, ack_slot_off, prev_ack, sm_epoch,
                sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7,
                ss0, ss1, ss2, ss3, ss4, ss5, ss6, ss7,
                po0, po1, po2, po3, po4, po5, po6, po7,
                stream,
            ):
                self.kernel(
                    src_p, src_idx_p, mPeerDst, mPeerSig,
                    my_rank, row_bytes, ack_slot_off, prev_ack, sm_epoch,
                    sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7,
                    ss0, ss1, ss2, ss3, ss4, ss5, ss6, ss7,
                    po0, po1, po2, po3, po4, po5, po6, po7,
                ).launch(grid=(128, 1, 1), block=(512, 1, 1), stream=stream)

            @cute.kernel
            def kernel(
                self, src_p, src_idx_p, mPeerDst, mPeerSig,
                my_rank, row_bytes, ack_slot_off, prev_ack, sm_epoch,
                sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7,
                ss0, ss1, ss2, ss3, ss4, ss5, ss6, ss7,
                po0, po1, po2, po3, po4, po5, po6, po7,
            ):
                bidx, _, _ = cute.arch.block_idx()
                tidx, _, _ = cute.arch.thread_idx()
                bid = Int64(bidx)
                tid = Int64(tidx)
                rk = Int64(my_rank)
                rb = Int64(row_bytes)
                p_dst_tbl = mPeerDst.iterator.toint()
                p_sig_tbl = mPeerSig.iterator.toint()
                is_rem = bid < Int64(112)
                k_idx = bid - Int64(112)
                dst_rk = rk
                if is_rem:
                    peer_slot = bid % Int64(7)
                    k_idx = bid // Int64(7)
                    dst_rk = peer_slot if peer_slot < rk else peer_slot + Int64(1)

                cnt_rows = Int64(sc7)
                st_rows = Int64(ss7)
                p_off = po7
                if dst_rk == Int64(0):
                    cnt_rows = Int64(sc0); st_rows = Int64(ss0); p_off = po0
                elif dst_rk == Int64(1):
                    cnt_rows = Int64(sc1); st_rows = Int64(ss1); p_off = po1
                elif dst_rk == Int64(2):
                    cnt_rows = Int64(sc2); st_rows = Int64(ss2); p_off = po2
                elif dst_rk == Int64(3):
                    cnt_rows = Int64(sc3); st_rows = Int64(ss3); p_off = po3
                elif dst_rk == Int64(4):
                    cnt_rows = Int64(sc4); st_rows = Int64(ss4); p_off = po4
                elif dst_rk == Int64(5):
                    cnt_rows = Int64(sc5); st_rows = Int64(ss5); p_off = po5
                elif dst_rk == Int64(6):
                    cnt_rows = Int64(sc6); st_rows = Int64(ss6); p_off = po6

                if is_rem and prev_ack > Int32(0):
                    if tid == Int64(0):
                        my_ack = _ld_u64(p_sig_tbl + rk * Int64(8)) + Int64(ack_slot_off) + dst_rk * Int64(8)
                        while _ld_acq_sys(my_ack) < prev_ack:
                            pass
                    _bar()

                if cnt_rows > Int64(0):
                    d_base = _ld_u64(p_dst_tbl + dst_rk * Int64(8)) + p_off
                    n_v8_row = rb >> Int64(5)
                    w_id = tid >> Int64(5)
                    lane = tid & Int64(31)
                    # 16 warps/CTA x 16 CTAs/peer = 256 rows/step; H=2560 BF16 is exact 5x32x32B.
                    r = k_idx * Int64(16) + w_id
                    while r < cnt_rows:
                        s_row = Int64(_ld_u32(src_idx_p + (st_rows + r) * Int64(4)))
                        s_r = src_p + s_row * rb
                        d_r = d_base + r * rb
                        v = lane
                        while v + Int64(128) < n_v8_row:
                            b0 = v << Int64(5)
                            b1 = (v + Int64(32)) << Int64(5)
                            b2 = (v + Int64(64)) << Int64(5)
                            b3 = (v + Int64(96)) << Int64(5)
                            b4 = (v + Int64(128)) << Int64(5)
                            a0, a1, a2, a3 = _ld_nc_v4_u64(s_r + b0)
                            c0, c1, c2, c3 = _ld_nc_v4_u64(s_r + b1)
                            e0, e1, e2, e3 = _ld_nc_v4_u64(s_r + b2)
                            f0, f1, f2, f3 = _ld_nc_v4_u64(s_r + b3)
                            g0, g1, g2, g3 = _ld_nc_v4_u64(s_r + b4)
                            _st_cs_v4_u64(d_r + b0, a0, a1, a2, a3)
                            _st_cs_v4_u64(d_r + b1, c0, c1, c2, c3)
                            _st_cs_v4_u64(d_r + b2, e0, e1, e2, e3)
                            _st_cs_v4_u64(d_r + b3, f0, f1, f2, f3)
                            _st_cs_v4_u64(d_r + b4, g0, g1, g2, g3)
                            v = v + Int64(160)
                        while v < n_v8_row:
                            b0 = v << Int64(5)
                            a0, a1, a2, a3 = _ld_nc_v4_u64(s_r + b0)
                            _st_cs_v4_u64(d_r + b0, a0, a1, a2, a3)
                            v = v + Int64(32)
                        r = r + Int64(256)

                if is_rem:
                    _bar()
                    if tid == Int64(0):
                        sig_off = Int64(_BW_CE_SM1HOP_SIG_OFF)
                        d_sig = _ld_u64(p_sig_tbl + dst_rk * Int64(8)) + sig_off + (rk * Int64(16) + k_idx) * Int64(4)
                        _st_rel_sys(d_sig, sm_epoch)
                        my_sig = _ld_u64(p_sig_tbl + rk * Int64(8)) + sig_off + (dst_rk * Int64(16) + k_idx) * Int64(4)
                        while _ld_acq_sys(my_sig) < sm_epoch:
                            pass

        m1 = cute.runtime.make_fake_tensor(Int64, (8,), stride=(1,), assumed_align=8)
        m2 = cute.runtime.make_fake_tensor(Int64, (8,), stride=(1,), assumed_align=8)
        return cute.compile(
            _Sm100Ep1HopDispSrcIdxEp8Kernel(),
            Int64(0), Int64(0), m1, m2, Int32(0), Int32(0), Int32(0), Int32(0), Int32(0),
            Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0),
            Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0),
            Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
            make_fake_stream(),
            options=cute_compile_options("--enable-tvm-ffi"),
        )

    compiled = load_or_compile_cute_aot(
        key_parts=("sm100_ep_1hop_disp_src_idx_ep8_v1",),
        source_files=(Path(__file__),),
        compile_options=cute_compile_options("--enable-tvm-ffi"),
        enable_tvm_ffi=True,
        build_fn=_build,
    )

    def _run(
        src_ptr: int,
        src_idx_ptr: int,
        peer_dst_ptrs_dev: torch.Tensor,
        peer_sig_ptrs_dev: torch.Tensor,
        my_rank: int,
        row_bytes: int,
        ack_slot_off: int,
        prev_ack: int,
        sm_epoch: int,
        sc: list[int],
        ss: list[int],
        po: list[int],
    ) -> None:
        compiled(
            int(src_ptr), int(src_idx_ptr), peer_dst_ptrs_dev, peer_sig_ptrs_dev,
            int(my_rank), int(row_bytes), int(ack_slot_off), int(prev_ack), int(sm_epoch),
            sc[0], sc[1], sc[2], sc[3],
            sc[4], sc[5], sc[6], sc[7],
            ss[0], ss[1], ss[2], ss[3],
            ss[4], ss[5], ss[6], ss[7],
            po[0], po[1], po[2], po[3],
            po[4], po[5], po[6], po[7],
        )

    return _run


def _get_sm100_ep_1hop_disp_src_idx_ep8_runner() -> Callable[..., None]:
    key = ("ep_1hop_disp_src_idx_ep8",)
    cache = _sm100_ep_cute_cache()
    runner = cache.get(key)
    if runner is not None:
        return runner
    with _SM100_EP_CUTE_LOCK:
        runner = cache.get(key)
        if runner is not None:
            return runner
        runner = _compile_sm100_ep_1hop_disp_src_idx_ep8_runner()
        cache[key] = runner
    return runner


def _compile_sm100_ep_wait_admit_runner() -> Callable[[torch.Tensor, int], None]:
    """Compile and AOT-cache a bounded deadlock-free GPU C->M CTA-admission wait kernel."""

    def _build() -> Any:
        import cutlass
        import cutlass.cute as cute
        from quack.compile_utils import make_fake_stream, make_fake_tensor as fake_tensor

        from ..cute_ptx_mem import ld_global_acq_gpu_u32 as _ld_acq_gpu_u32

        class _Sm100EpWaitAdmitKernel:
            @cute.jit
            def __call__(self, mAdmit, target, stream):
                self.kernel(mAdmit, target).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

            @cute.kernel
            def kernel(self, mAdmit, target):
                tidx, _, _ = cute.arch.thread_idx()
                if tidx == cutlass.Int32(0):
                    addr = mAdmit.iterator.toint()
                    it = cutlass.Int32(0)
                    done = cutlass.Int32(0)
                    # Bounded (~100 us max) GPU-scope acquire poll: 100% deadlock-free even if
                    # comm_stream is delayed, while returning in ~5 us once P2P CTAs enter SMs.
                    while (done == cutlass.Int32(0)) and (it < cutlass.Int32(1024)):
                        v = cutlass.Int32(_ld_acq_gpu_u32(addr))
                        if (v - target) >= cutlass.Int32(0):
                            done = cutlass.Int32(1)
                        else:
                            it = it + cutlass.Int32(1)

        n0 = cute.sym_int()
        m_admit = fake_tensor(cutlass.Int32, (n0,), divisibility=1, leading_dim=0)
        return cute.compile(
            _Sm100EpWaitAdmitKernel(),
            m_admit,
            cutlass.Int32(0),
            make_fake_stream(),
            options=cute_compile_options("--enable-tvm-ffi"),
        )

    compiled = load_or_compile_cute_aot(
        key_parts=("sm100_ep_wait_admit_v1",),
        source_files=(Path(__file__), Path(__file__).resolve().parents[1] / "cute_ptx_mem.py"),
        compile_options=cute_compile_options("--enable-tvm-ffi"),
        enable_tvm_ffi=True,
        build_fn=_build,
    )

    def _run(admit_dev: torch.Tensor, target: int) -> None:
        compiled(admit_dev, int(target))

    return _run


def _compile_sm100_fp8_ep_quant_scatter_a1_runner() -> Callable[..., None]:
    """Compile and AOT-cache SM100 CuTe PDL 0-ULP unique-token 1x128 UE8M0 quant + A1 scatter."""

    def _build() -> Any:
        import cutlass
        import cutlass.cute as cute
        from cutlass import Int32, Int64, Uint32
        from quack.compile_utils import make_fake_stream

        from ..cute_ptx_math import (
            fp8_pack_qwarp_exps as _fp8_pack_qwarp_exps,
            fp8_quant16_bf16_qwarp_ue8m0 as _fp8_quant16_qwarp,
            shfl_idx_s32 as _shfl_idx_s32,
        )
        from ..cute_ptx_mem import (
            ld_global_s32 as _ld_s32,
            ld_global_v4_u64_u32x8 as _ld_v8_u32,
            st_global_u32 as _st_u32,
            st_global_v4_u32 as _st_v4_u32,
        )

        class _Sm100Fp8EpQuantScatterA1Kernel:
            """8-warp 1D PDL quarter-warp UE8M0 quant + 256-bit load / 128-bit scatter A1."""

            @cute.jit
            def __call__(
                self,
                x_ptr,
                tb_ptr,
                inv_ptr,
                mRecvTotals,
                a1_ptr,
                a1s_ptr,
                hidden,
                m_padded,
                grid_tok,
                stream,
            ):
                self.kernel(
                    x_ptr,
                    tb_ptr,
                    inv_ptr,
                    mRecvTotals,
                    a1_ptr,
                    a1s_ptr,
                    hidden,
                    m_padded,
                ).launch(
                    grid=(grid_tok, 1, 1),
                    block=(256, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )

            @cute.kernel
            def kernel(
                self,
                x_ptr,
                tb_ptr,
                inv_ptr,
                mRecvTotals,
                a1_ptr,
                a1s_ptr,
                hidden,
                m_padded,
            ):
                bidx, _, _ = cute.arch.block_idx()
                grid_x, _, _ = cute.arch.grid_dim()
                tidx, _, _ = cute.arch.thread_idx()
                warp_id = tidx >> Int32(5)
                lane_id = tidx & Int32(31)
                qw = lane_id >> Int32(3)
                sl = lane_id & Int32(7)

                cute.arch.griddepcontrol_wait()
                rt_ptr = mRecvTotals.iterator.toint()
                n_recv_tok = Int64(cute.arch.make_warp_uniform(_ld_s32(rt_ptr)))

                k_blocks = hidden >> Int32(7)
                s_cols = (k_blocks + Int32(3)) >> Int32(2)
                hidden64 = Int64(hidden)
                row_bytes_x = hidden64 * Int64(2)
                tok_stride = Int64(grid_x) * Int64(8)
                zero_u = Uint32(0)

                tok = Int64(bidx) * Int64(8) + Int64(warp_id)
                while tok < n_recv_tok:
                    tb_off = tb_ptr + tok * Int64(8)
                    s_start = Int64(cute.arch.make_warp_uniform(_ld_s32(tb_off)))
                    s_end = Int64(cute.arch.make_warp_uniform(_ld_s32(tb_off + Int64(4))))
                    cnt = Int32(s_end - s_start)
                    if cnt > Int32(0):
                        # Cache up to 32 destination rows per token in warp registers (1 read of inv_padded).
                        my_dst = Int32(-1)
                        if (cnt <= Int32(32)) and (lane_id < cnt):
                            my_dst = _ld_s32(inv_ptr + (s_start + Int64(lane_id)) * Int64(4))
                        x_row = x_ptr + tok * row_bytes_x
                        k4 = Int32(0)
                        while k4 < s_cols:
                            k_blk = k4 * Int32(4) + qw
                            x_col_off = Int64(k_blk * Int32(256) + sl * Int32(32))
                            q_col_off = Int64(k_blk * Int32(128) + sl * Int32(16))
                            s_col_byte = Int64(k4) * m_padded * Int64(4)
                            k_valid = k_blk < k_blocks
                            u0, u1, u2, u3 = zero_u, zero_u, zero_u, zero_u
                            u4, u5, u6, u7 = zero_u, zero_u, zero_u, zero_u
                            if k_valid:
                                u0, u1, u2, u3, u4, u5, u6, u7 = _ld_v8_u32(x_row + x_col_off)
                            q0, q1, q2, q3, e_raw = _fp8_quant16_qwarp(u0, u1, u2, u3, u4, u5, u6, u7)
                            e_valid = e_raw if k_valid else zero_u
                            packed = _fp8_pack_qwarp_exps(e_valid)
                            if cnt <= Int32(32):
                                idx = Int32(0)
                                while idx < cnt:
                                    dst = Int64(cute.arch.make_warp_uniform(_shfl_idx_s32(my_dst, idx)))
                                    if dst >= Int64(0):
                                        if k_valid:
                                            _st_v4_u32(a1_ptr + dst * hidden64 + q_col_off, q0, q1, q2, q3)
                                        if lane_id == Int32(0):
                                            _st_u32(a1s_ptr + s_col_byte + dst * Int64(4), packed)
                                    idx = idx + Int32(1)
                            else:
                                s = s_start
                                while s < s_end:
                                    dst = Int64(cute.arch.make_warp_uniform(_ld_s32(inv_ptr + s * Int64(4))))
                                    if dst >= Int64(0):
                                        if k_valid:
                                            _st_v4_u32(a1_ptr + dst * hidden64 + q_col_off, q0, q1, q2, q3)
                                        if lane_id == Int32(0):
                                            _st_u32(a1s_ptr + s_col_byte + dst * Int64(4), packed)
                                    s = s + Int64(1)
                            k4 = k4 + Int32(1)
                    tok = tok + tok_stride
                cute.arch.griddepcontrol_launch_dependents()

        sym_rt = cute.sym_int()
        m_rt = cute.runtime.make_fake_tensor(Int32, (sym_rt,), stride=(1,), assumed_align=4)
        return cute.compile(
            _Sm100Fp8EpQuantScatterA1Kernel(),
            Int64(0),
            Int64(0),
            Int64(0),
            m_rt,
            Int64(0),
            Int64(0),
            Int32(0),
            Int64(0),
            Int32(0),
            make_fake_stream(),
            options=cute_compile_options("--enable-tvm-ffi"),
        )

    compiled = load_or_compile_cute_aot(
        key_parts=("sm100_fp8_ep_quant_scatter_a1_v1",),
        source_files=(
            Path(__file__),
            Path(__file__).resolve().parents[1] / "cute_ptx_math.py",
            Path(__file__).resolve().parents[1] / "cute_ptx_mem.py",
        ),
        compile_options=cute_compile_options("--enable-tvm-ffi"),
        enable_tvm_ffi=True,
        build_fn=_build,
    )

    def _run(
        x_ptr: int,
        tb_ptr: int,
        inv_ptr: int,
        recv_totals: torch.Tensor,
        a1_ptr: int,
        a1s_ptr: int,
        hidden: int,
        m_padded: int,
        grid_tok: int,
    ) -> None:
        compiled(
            int(x_ptr),
            int(tb_ptr),
            int(inv_ptr),
            recv_totals,
            int(a1_ptr),
            int(a1s_ptr),
            int(hidden),
            int(m_padded),
            int(grid_tok),
        )

    return _run


def _compile_sm100_ce_pack_tok_scatter_runner() -> Callable[..., None]:
    """Compile and AOT-cache SM100/SM103 16B v4.u32 1x-read token-to-rank CE send_stage packer."""

    def _build() -> Any:
        import cutlass
        import cutlass.cute as cute
        from cutlass import Int32, Int64, Uint8
        from quack.compile_utils import make_fake_stream

        from ..cute_ptx_mem import (
            ld_global_cs_v4_u32 as _ld_cs_v4_u32,
            ld_global_s32 as _ld_s32,
            st_global_cs_v4_u32 as _st_cs_v4_u32,
        )

        @cute.jit
        def _st_cs_v4_r8(r0, r1, r2, r3, r4, r5, r6, r7, off, v0, v1, v2, v3, z64):
            if r0 != z64:
                _st_cs_v4_u32(r0 + off, v0, v1, v2, v3)
            if r1 != z64:
                _st_cs_v4_u32(r1 + off, v0, v1, v2, v3)
            if r2 != z64:
                _st_cs_v4_u32(r2 + off, v0, v1, v2, v3)
            if r3 != z64:
                _st_cs_v4_u32(r3 + off, v0, v1, v2, v3)
            if r4 != z64:
                _st_cs_v4_u32(r4 + off, v0, v1, v2, v3)
            if r5 != z64:
                _st_cs_v4_u32(r5 + off, v0, v1, v2, v3)
            if r6 != z64:
                _st_cs_v4_u32(r6 + off, v0, v1, v2, v3)
            if r7 != z64:
                _st_cs_v4_u32(r7 + off, v0, v1, v2, v3)

        class _Sm100CePackTokScatterKernel:
            """8-warp 1D streaming v4.u32 packer reading each source token once (EP_SIZE <= 8)."""

            @cute.jit
            def __call__(
                self,
                mDev,
                src_ptr,
                tip_ptr,
                dst_ptr,
                m_tokens,
                ep_size,
                row_bytes,
                grid_ctas,
                stream,
            ):
                self.kernel(
                    src_ptr,
                    tip_ptr,
                    dst_ptr,
                    m_tokens,
                    ep_size,
                    row_bytes,
                ).launch(
                    grid=(grid_ctas, 1, 1),
                    block=(256, 1, 1),
                    stream=stream,
                )

            @cute.kernel
            def kernel(
                self,
                src_ptr,
                tip_ptr,
                dst_ptr,
                m_tokens,
                ep_size,
                row_bytes,
            ):
                bidx, _, _ = cute.arch.block_idx()
                grid_x, _, _ = cute.arch.grid_dim()
                tidx, _, _ = cute.arch.thread_idx()
                warp_id = tidx >> Int32(5)
                lane_id = tidx & Int32(31)

                row_bytes64 = Int64(row_bytes)
                ep_size64 = Int64(ep_size)
                tok_stride = Int64(grid_x) * Int64(8)
                lane_off = Int64(lane_id) * Int64(16)
                zero64 = Int64(0)

                tok = Int64(bidx) * Int64(8) + Int64(warp_id)
                while tok < m_tokens:
                    tip_row = tip_ptr + tok * ep_size64 * Int64(4)
                    r0, r1, r2, r3 = zero64, zero64, zero64, zero64
                    r4, r5, r6, r7 = zero64, zero64, zero64, zero64
                    any_dst = Int32(0)
                    d0 = cute.arch.make_warp_uniform(_ld_s32(tip_row))
                    if d0 >= Int32(0):
                        r0 = dst_ptr + Int64(d0) * row_bytes64
                        any_dst = Int32(1)
                    if ep_size > Int32(1):
                        d1 = cute.arch.make_warp_uniform(_ld_s32(tip_row + Int64(4)))
                        if d1 >= Int32(0):
                            r1 = dst_ptr + Int64(d1) * row_bytes64
                            any_dst = Int32(1)
                    if ep_size > Int32(2):
                        d2 = cute.arch.make_warp_uniform(_ld_s32(tip_row + Int64(8)))
                        if d2 >= Int32(0):
                            r2 = dst_ptr + Int64(d2) * row_bytes64
                            any_dst = Int32(1)
                    if ep_size > Int32(3):
                        d3 = cute.arch.make_warp_uniform(_ld_s32(tip_row + Int64(12)))
                        if d3 >= Int32(0):
                            r3 = dst_ptr + Int64(d3) * row_bytes64
                            any_dst = Int32(1)
                    if ep_size > Int32(4):
                        d4 = cute.arch.make_warp_uniform(_ld_s32(tip_row + Int64(16)))
                        if d4 >= Int32(0):
                            r4 = dst_ptr + Int64(d4) * row_bytes64
                            any_dst = Int32(1)
                    if ep_size > Int32(5):
                        d5 = cute.arch.make_warp_uniform(_ld_s32(tip_row + Int64(20)))
                        if d5 >= Int32(0):
                            r5 = dst_ptr + Int64(d5) * row_bytes64
                            any_dst = Int32(1)
                    if ep_size > Int32(6):
                        d6 = cute.arch.make_warp_uniform(_ld_s32(tip_row + Int64(24)))
                        if d6 >= Int32(0):
                            r6 = dst_ptr + Int64(d6) * row_bytes64
                            any_dst = Int32(1)
                    if ep_size > Int32(7):
                        d7 = cute.arch.make_warp_uniform(_ld_s32(tip_row + Int64(28)))
                        if d7 >= Int32(0):
                            r7 = dst_ptr + Int64(d7) * row_bytes64
                            any_dst = Int32(1)
                    if any_dst != Int32(0):
                        src_row = src_ptr + tok * row_bytes64
                        base = zero64
                        while base + Int64(1024) <= row_bytes64:
                            c0 = base + lane_off
                            c1 = c0 + Int64(512)
                            a0, a1, a2, a3 = _ld_cs_v4_u32(src_row + c0)
                            b0, b1, b2, b3 = _ld_cs_v4_u32(src_row + c1)
                            _st_cs_v4_r8(r0, r1, r2, r3, r4, r5, r6, r7, c0, a0, a1, a2, a3, zero64)
                            _st_cs_v4_r8(r0, r1, r2, r3, r4, r5, r6, r7, c1, b0, b1, b2, b3, zero64)
                            base = base + Int64(1024)
                        while base + Int64(512) <= row_bytes64:
                            c0 = base + lane_off
                            a0, a1, a2, a3 = _ld_cs_v4_u32(src_row + c0)
                            _st_cs_v4_r8(r0, r1, r2, r3, r4, r5, r6, r7, c0, a0, a1, a2, a3, zero64)
                            base = base + Int64(512)
                        if base < row_bytes64:
                            c0 = base + lane_off
                            if c0 < row_bytes64:
                                a0, a1, a2, a3 = _ld_cs_v4_u32(src_row + c0)
                                _st_cs_v4_r8(r0, r1, r2, r3, r4, r5, r6, r7, c0, a0, a1, a2, a3, zero64)
                    tok = tok + tok_stride

        sym_dev = cute.sym_int()
        m_dev = cute.runtime.make_fake_tensor(Uint8, (sym_dev,), stride=(1,), assumed_align=1)
        return cute.compile(
            _Sm100CePackTokScatterKernel(),
            m_dev,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(0),
            Int32(0),
            Int32(0),
            make_fake_stream(),
            options=cute_compile_options("--enable-tvm-ffi"),
        )

    compiled = load_or_compile_cute_aot(
        key_parts=("sm100_ce_pack_tok_scatter_v1",),
        source_files=(
            Path(__file__),
            Path(__file__).resolve().parents[1] / "cute_ptx_mem.py",
        ),
        compile_options=cute_compile_options("--enable-tvm-ffi"),
        enable_tvm_ffi=True,
        build_fn=_build,
    )

    def _run(
        dev_anchor: torch.Tensor,
        src_ptr: int,
        tip_ptr: int,
        dst_ptr: int,
        m_tokens: int,
        ep_size: int,
        row_bytes: int,
        grid_ctas: int,
    ) -> None:
        compiled(
            dev_anchor,
            int(src_ptr),
            int(tip_ptr),
            int(dst_ptr),
            int(m_tokens),
            int(ep_size),
            int(row_bytes),
            int(grid_ctas),
        )

    return _run


def _get_sm100_ce_pack_tok_scatter_runner() -> Callable[..., None]:
    key = ("ce_pack_tok_scatter",)
    cache = _sm100_ep_cute_cache()
    runner = cache.get(key)
    if runner is not None:
        return runner
    with _SM100_EP_CUTE_LOCK:
        runner = cache.get(key)
        if runner is not None:
            return runner
        runner = _compile_sm100_ce_pack_tok_scatter_runner()
        cache[key] = runner
        return runner


def _compile_sm100_fp8_ep_quant_scatter_ce_runner() -> Callable[..., None]:
    """Compile and AOT-cache SM100/SM103 PDL 0-ULP FP8 1x128 quant scattered into CE send_stage."""

    def _build() -> Any:
        import cutlass
        import cutlass.cute as cute
        from cutlass import Int32, Int64, Uint32, Uint8
        from quack.compile_utils import make_fake_stream

        from ..cute_ptx_math import (
            fp8_pack_qwarp_exps as _fp8_pack_qwarp_exps,
            fp8_quant16_bf16_qwarp_ue8m0 as _fp8_quant16_qwarp,
        )
        from ..cute_ptx_mem import (
            ld_global_s32 as _ld_s32,
            ld_global_v4_u64_u32x8 as _ld_v8_u32,
            st_global_cs_u32 as _st_cs_u32,
            st_global_cs_v4_u32 as _st_cs_v4_u32,
        )

        class _Sm100Fp8EpQuantScatterCeKernel:
            """32-warp 2D PDL quarter-warp UE8M0 quant scattered directly into CE send_stage."""

            @cute.jit
            def __call__(
                self,
                mDev,
                x_ptr,
                tip_ptr,
                stage_ptr,
                m_tokens,
                ep_size,
                hidden,
                row_bytes,
                grid_ctas,
                stream,
            ):
                s_cols = ((hidden >> Int32(7)) + Int32(3)) >> Int32(2)
                self.kernel(
                    x_ptr,
                    tip_ptr,
                    stage_ptr,
                    m_tokens,
                    ep_size,
                    hidden,
                    row_bytes,
                ).launch(
                    grid=(grid_ctas, s_cols, 1),
                    block=(1024, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )

            @cute.kernel
            def kernel(
                self,
                x_ptr,
                tip_ptr,
                stage_ptr,
                m_tokens,
                ep_size,
                hidden,
                row_bytes,
            ):
                bidx, bidy, _ = cute.arch.block_idx()
                grid_x, _, _ = cute.arch.grid_dim()
                tidx, _, _ = cute.arch.thread_idx()
                warp_id = tidx >> Int32(5)
                lane_id = tidx & Int32(31)
                qw = lane_id >> Int32(3)
                sl = lane_id & Int32(7)

                cute.arch.griddepcontrol_wait()

                k_blocks = hidden >> Int32(7)
                hidden64 = Int64(hidden)
                row_bytes_x = hidden64 * Int64(2)
                row_bytes64 = Int64(row_bytes)
                ep_size64 = Int64(ep_size)
                tok_stride = Int64(grid_x) * Int64(32)
                zero_u = Uint32(0)

                k_blk = bidy * Int32(4) + qw
                k_valid = k_blk < k_blocks
                x_col_off = Int64(k_blk * Int32(256) + sl * Int32(32))
                q_col_off = Int64(k_blk * Int32(128) + sl * Int32(16))
                sc_off = hidden64 + Int64(bidy) * Int64(4)

                tok = Int64(bidx) * Int64(32) + Int64(warp_id)
                while tok < m_tokens:
                    x_row = x_ptr + tok * row_bytes_x
                    u0, u1, u2, u3 = zero_u, zero_u, zero_u, zero_u
                    u4, u5, u6, u7 = zero_u, zero_u, zero_u, zero_u
                    if k_valid:
                        u0, u1, u2, u3, u4, u5, u6, u7 = _ld_v8_u32(x_row + x_col_off)
                    q0, q1, q2, q3, e_raw = _fp8_quant16_qwarp(u0, u1, u2, u3, u4, u5, u6, u7)
                    e_valid = e_raw if k_valid else zero_u
                    packed = _fp8_pack_qwarp_exps(e_valid)
                    tip_row = tip_ptr + tok * ep_size64 * Int64(4)
                    d = Int32(0)
                    while d < ep_size:
                        dst_tok = cute.arch.make_warp_uniform(
                            _ld_s32(tip_row + Int64(d) * Int64(4))
                        )
                        if dst_tok >= Int32(0):
                            out_row = stage_ptr + Int64(dst_tok) * row_bytes64
                            if k_valid:
                                _st_cs_v4_u32(out_row + q_col_off, q0, q1, q2, q3)
                            if lane_id == Int32(0):
                                _st_cs_u32(out_row + sc_off, packed)
                        d = d + Int32(1)
                    tok = tok + tok_stride
                cute.arch.griddepcontrol_launch_dependents()

        sym_dev = cute.sym_int()
        m_dev = cute.runtime.make_fake_tensor(Uint8, (sym_dev,), stride=(1,), assumed_align=1)
        return cute.compile(
            _Sm100Fp8EpQuantScatterCeKernel(),
            m_dev,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            make_fake_stream(),
            options=cute_compile_options("--enable-tvm-ffi"),
        )

    compiled = load_or_compile_cute_aot(
        key_parts=("sm100_fp8_ep_quant_scatter_ce_v2_b1024",),
        source_files=(
            Path(__file__),
            Path(__file__).resolve().parents[1] / "cute_ptx_math.py",
            Path(__file__).resolve().parents[1] / "cute_ptx_mem.py",
        ),
        compile_options=cute_compile_options("--enable-tvm-ffi"),
        enable_tvm_ffi=True,
        build_fn=_build,
    )

    def _run(
        dev_anchor: torch.Tensor,
        x_ptr: int,
        tip_ptr: int,
        stage_ptr: int,
        m_tokens: int,
        ep_size: int,
        hidden: int,
        row_bytes: int,
        grid_ctas: int,
    ) -> None:
        compiled(
            dev_anchor,
            int(x_ptr),
            int(tip_ptr),
            int(stage_ptr),
            int(m_tokens),
            int(ep_size),
            int(hidden),
            int(row_bytes),
            int(grid_ctas),
        )

    return _run


def _get_sm100_fp8_ep_quant_scatter_ce_runner() -> Callable[..., None]:
    key = ("fp8_ep_quant_scatter_ce",)
    cache = _sm100_ep_cute_cache()
    runner = cache.get(key)
    if runner is not None:
        return runner
    with _SM100_EP_CUTE_LOCK:
        runner = cache.get(key)
        if runner is not None:
            return runner
        runner = _compile_sm100_fp8_ep_quant_scatter_ce_runner()
        cache[key] = runner
        return runner


def _compile_sm100_fp8_ep_gather_prequant_a1_runner() -> Callable[..., None]:
    """Compile and AOT-cache SM100 CuTe PDL 0-ULP 1x-read pre-quantized FP8+scale A1 scatter."""

    def _build() -> Any:
        import cutlass
        import cutlass.cute as cute
        from cutlass import Int32, Int64
        from quack.compile_utils import make_fake_stream

        from ..cute_ptx_math import shfl_idx_s32 as _shfl_idx_s32
        from ..cute_ptx_mem import (
            ld_global_s32 as _ld_s32,
            ld_global_u32 as _ld_u32,
            ld_global_v4_u64 as _ld_v4_u64,
            st_global_u32 as _st_u32,
            st_global_v4_u64 as _st_v4_u64,
        )

        class _Sm100Fp8EpGatherPrequantA1Kernel:
            """8-warp 1D PDL 1x-read unique-token 256-bit scatter into aligned DeepGEMM A1."""

            @cute.jit
            def __call__(
                self,
                x_packed_ptr,
                tb_ptr,
                inv_ptr,
                mRecvTotals,
                a1_ptr,
                a1s_ptr,
                hidden,
                row_bytes,
                m_padded,
                grid_ctas,
                stream,
            ):
                self.kernel(
                    x_packed_ptr,
                    tb_ptr,
                    inv_ptr,
                    mRecvTotals,
                    a1_ptr,
                    a1s_ptr,
                    hidden,
                    row_bytes,
                    m_padded,
                ).launch(
                    grid=(grid_ctas, 1, 1),
                    block=(256, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )

            @cute.kernel
            def kernel(
                self,
                x_packed_ptr,
                tb_ptr,
                inv_ptr,
                mRecvTotals,
                a1_ptr,
                a1s_ptr,
                hidden,
                row_bytes,
                m_padded,
            ):
                bidx, _, _ = cute.arch.block_idx()
                grid_x, _, _ = cute.arch.grid_dim()
                tidx, _, _ = cute.arch.thread_idx()
                warp_id = tidx >> Int32(5)
                lane_id = tidx & Int32(31)

                cute.arch.griddepcontrol_wait()
                rt_ptr = mRecvTotals.iterator.toint()
                n_recv_tok = Int64(cute.arch.make_warp_uniform(_ld_s32(rt_ptr)))

                hidden64 = Int64(hidden)
                row_bytes64 = Int64(row_bytes)
                s_cols = ((hidden >> Int32(7)) + Int32(3)) >> Int32(2)
                n_chunks = (hidden + Int32(1023)) >> Int32(10)
                lane_off = Int64(lane_id * Int32(32))
                s_col_byte = Int64(lane_id) * m_padded * Int64(4)
                sc_valid = lane_id < s_cols
                tok_stride = Int64(grid_x) * Int64(8)

                tok = Int64(bidx) * Int64(8) + Int64(warp_id)
                if hidden <= Int32(3072):
                    off0 = lane_off
                    off1 = Int64(1024) + lane_off
                    off2 = Int64(2048) + lane_off
                    v0_ok = off0 < hidden64
                    v1_ok = off1 < hidden64
                    v2_ok = off2 < hidden64
                    while tok < n_recv_tok:
                        tb_off = tb_ptr + tok * Int64(8)
                        s_start = Int64(cute.arch.make_warp_uniform(_ld_s32(tb_off)))
                        s_end = Int64(cute.arch.make_warp_uniform(_ld_s32(tb_off + Int64(4))))
                        cnt = Int32(s_end - s_start)
                        if cnt > Int32(0):
                            my_dst = Int32(-1)
                            if (cnt <= Int32(32)) and (lane_id < cnt):
                                my_dst = _ld_s32(inv_ptr + (s_start + Int64(lane_id)) * Int64(4))
                            x_row = x_packed_ptr + tok * row_bytes64
                            a0, a1, a2, a3 = Int64(0), Int64(0), Int64(0), Int64(0)
                            b0, b1, b2, b3 = Int64(0), Int64(0), Int64(0), Int64(0)
                            c0, c1, c2, c3 = Int64(0), Int64(0), Int64(0), Int64(0)
                            if v0_ok:
                                a0, a1, a2, a3 = _ld_v4_u64(x_row + off0)
                            if v1_ok:
                                b0, b1, b2, b3 = _ld_v4_u64(x_row + off1)
                            if v2_ok:
                                c0, c1, c2, c3 = _ld_v4_u64(x_row + off2)
                            sc = Int32(0)
                            if sc_valid:
                                sc = _ld_u32(x_row + hidden64 + Int64(lane_id * Int32(4)))

                            if cnt <= Int32(32):
                                idx = Int32(0)
                                while idx < cnt:
                                    dst = Int64(
                                        cute.arch.make_warp_uniform(_shfl_idx_s32(my_dst, idx))
                                    )
                                    if dst >= Int64(0):
                                        d_row = a1_ptr + dst * hidden64
                                        if v0_ok:
                                            _st_v4_u64(d_row + off0, a0, a1, a2, a3)
                                        if v1_ok:
                                            _st_v4_u64(d_row + off1, b0, b1, b2, b3)
                                        if v2_ok:
                                            _st_v4_u64(d_row + off2, c0, c1, c2, c3)
                                        if sc_valid:
                                            _st_u32(a1s_ptr + s_col_byte + dst * Int64(4), sc)
                                    idx = idx + Int32(1)
                            else:
                                s = s_start
                                while s < s_end:
                                    dst = Int64(
                                        cute.arch.make_warp_uniform(_ld_s32(inv_ptr + s * Int64(4)))
                                    )
                                    if dst >= Int64(0):
                                        d_row = a1_ptr + dst * hidden64
                                        if v0_ok:
                                            _st_v4_u64(d_row + off0, a0, a1, a2, a3)
                                        if v1_ok:
                                            _st_v4_u64(d_row + off1, b0, b1, b2, b3)
                                        if v2_ok:
                                            _st_v4_u64(d_row + off2, c0, c1, c2, c3)
                                        if sc_valid:
                                            _st_u32(a1s_ptr + s_col_byte + dst * Int64(4), sc)
                                    s = s + Int64(1)
                        tok = tok + tok_stride
                else:
                    while tok < n_recv_tok:
                        tb_off = tb_ptr + tok * Int64(8)
                        s_start = Int64(cute.arch.make_warp_uniform(_ld_s32(tb_off)))
                        s_end = Int64(cute.arch.make_warp_uniform(_ld_s32(tb_off + Int64(4))))
                        cnt = Int32(s_end - s_start)
                        if cnt > Int32(0):
                            my_dst = Int32(-1)
                            if (cnt <= Int32(32)) and (lane_id < cnt):
                                my_dst = _ld_s32(inv_ptr + (s_start + Int64(lane_id)) * Int64(4))
                            x_row = x_packed_ptr + tok * row_bytes64
                            sc = Int32(0)
                            if sc_valid:
                                sc = _ld_u32(x_row + hidden64 + Int64(lane_id * Int32(4)))
                            c = Int32(0)
                            while c < n_chunks:
                                col_off = Int64(c * Int32(1024)) + lane_off
                                col_valid = col_off < hidden64
                                v0, v1, v2, v3 = Int64(0), Int64(0), Int64(0), Int64(0)
                                if col_valid:
                                    v0, v1, v2, v3 = _ld_v4_u64(x_row + col_off)
                                if cnt <= Int32(32):
                                    idx = Int32(0)
                                    while idx < cnt:
                                        dst = Int64(
                                            cute.arch.make_warp_uniform(_shfl_idx_s32(my_dst, idx))
                                        )
                                        if dst >= Int64(0):
                                            if col_valid:
                                                _st_v4_u64(
                                                    a1_ptr + dst * hidden64 + col_off, v0, v1, v2, v3
                                                )
                                            if (c == Int32(0)) and sc_valid:
                                                _st_u32(a1s_ptr + s_col_byte + dst * Int64(4), sc)
                                        idx = idx + Int32(1)
                                else:
                                    s = s_start
                                    while s < s_end:
                                        dst = Int64(
                                            cute.arch.make_warp_uniform(
                                                _ld_s32(inv_ptr + s * Int64(4))
                                            )
                                        )
                                        if dst >= Int64(0):
                                            if col_valid:
                                                _st_v4_u64(
                                                    a1_ptr + dst * hidden64 + col_off, v0, v1, v2, v3
                                                )
                                            if (c == Int32(0)) and sc_valid:
                                                _st_u32(a1s_ptr + s_col_byte + dst * Int64(4), sc)
                                        s = s + Int64(1)
                                c = c + Int32(1)
                        tok = tok + tok_stride
                cute.arch.griddepcontrol_launch_dependents()

        sym_rt = cute.sym_int()
        m_rt = cute.runtime.make_fake_tensor(Int32, (sym_rt,), stride=(1,), assumed_align=4)
        return cute.compile(
            _Sm100Fp8EpGatherPrequantA1Kernel(),
            Int64(0),
            Int64(0),
            Int64(0),
            m_rt,
            Int64(0),
            Int64(0),
            Int32(0),
            Int32(0),
            Int64(0),
            Int32(0),
            make_fake_stream(),
            options=cute_compile_options("--enable-tvm-ffi"),
        )

    compiled = load_or_compile_cute_aot(
        key_parts=("sm100_fp8_ep_gather_prequant_a1_v1",),
        source_files=(
            Path(__file__),
            Path(__file__).resolve().parents[1] / "cute_ptx_math.py",
            Path(__file__).resolve().parents[1] / "cute_ptx_mem.py",
        ),
        compile_options=cute_compile_options("--enable-tvm-ffi"),
        enable_tvm_ffi=True,
        build_fn=_build,
    )

    def _run(
        x_packed_ptr: int,
        tb_ptr: int,
        inv_ptr: int,
        recv_totals: torch.Tensor,
        a1_ptr: int,
        a1s_ptr: int,
        hidden: int,
        row_bytes: int,
        m_padded: int,
        grid_ctas: int,
    ) -> None:
        compiled(
            int(x_packed_ptr),
            int(tb_ptr),
            int(inv_ptr),
            recv_totals,
            int(a1_ptr),
            int(a1s_ptr),
            int(hidden),
            int(row_bytes),
            int(m_padded),
            int(grid_ctas),
        )

    return _run


def _compile_sm100_ep_remote_leaf_reduce_k10_runner(leaves_per_rank: int) -> Callable[..., None]:
    """Compile and AOT-cache an SM100 CuTe PDL 0-ULP remote leaf K=10 pre-reduction kernel (LPR in {1, 2}).

    Precondition: reads ``mRecvTotals``, ``tb_ptr``, ``y_idx_ptr``, and ``meta_ptr``
    before ``griddepcontrol_wait()`` so metadata gather hides behind GEMM2 tail;
    callers must ensure those metadata buffers were finalized by a non-PDL producer.
    """
    lpr = int(leaves_per_rank)
    if lpr not in (1, 2):
        raise ValueError(f"Unsupported leaves_per_rank={lpr} for SM100 CuTe K=10 leaf reduce")
    warps_per_cta = 2 if lpr == 1 else 1

    def _build() -> Any:
        import cutlass
        import cutlass.cute as cute
        from cutlass import Float32, Int32, Int64, Uint8, Uint32, const_expr
        from cutlass._mlir.dialects import llvm
        from cutlass.cutlass_dsl import dsl_user_op
        from quack.compile_utils import make_fake_stream

        from ..cute_ptx_math import (
            add_rn as _add_rn,
            bitcast_i32_to_f32 as _bitcast_i32_to_f32,
            match_any_sync_s32 as _match_any_sync_s32,
            mul_rn as _mul_rn,
            pack_bf16x2 as _pack_bf16x2,
            unpack_bf16x2 as _unpack_bf16x2,
        )
        from ..cute_ptx_mem import (
            ld_global_s32 as _ld_s32,
            ld_global_v4_i32 as _ld_v4_i32,
            ld_shared_f32 as _ld_sh_f32,
            ld_shared_s32 as _ld_sh_s32,
            st_shared_f32 as _st_sh_f32,
            st_shared_s32 as _st_sh_s32,
        )

        @dsl_user_op
        def _ld_ca_v4_u32(addr_i64, *, loc=None, ip=None):
            # L2-cached read (beats .cs on cold/hot SM100+SM103 random gather in W5B sweeps).
            ty = Uint32.mlir_type
            st = llvm.StructType.get_literal([ty] * 4)
            res = llvm.inline_asm(
                st,
                [Int64(addr_i64).ir_value(loc=loc, ip=ip)],
                "ld.global.ca.v4.u32 {$0, $1, $2, $3}, [$4];",
                "=r,=r,=r,=r,l",
                has_side_effects=True,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
            return tuple(Uint32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(4))

        @dsl_user_op
        def _st_wb_v4_u32(addr_i64, v0, v1, v2, v3, *, loc=None, ip=None):
            # L2 write-back keeps y_leaf hot for immediately following combine transfer.
            llvm.inline_asm(
                None,
                [
                    Int64(addr_i64).ir_value(loc=loc, ip=ip),
                    Uint32(v0).ir_value(loc=loc, ip=ip),
                    Uint32(v1).ir_value(loc=loc, ip=ip),
                    Uint32(v2).ir_value(loc=loc, ip=ip),
                    Uint32(v3).ir_value(loc=loc, ip=ip),
                ],
                "st.global.wb.v4.u32 [$0], {$1, $2, $3, $4};",
                "l,r,r,r,r",
                has_side_effects=True,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def _popc_s32(val, *, loc=None, ip=None) -> Int32:
            return Int32(
                llvm.inline_asm(
                    Int32.mlir_type,
                    [Int32(val).ir_value(loc=loc, ip=ip)],
                    "popc.b32 $0, $1;",
                    "=r,r",
                    has_side_effects=False,
                    is_align_stack=False,
                    loc=loc,
                    ip=ip,
                )
            )

        @dsl_user_op
        def _ffs_s32(val, *, loc=None, ip=None) -> Int32:
            return Int32(
                llvm.inline_asm(
                    Int32.mlir_type,
                    [Int32(val).ir_value(loc=loc, ip=ip)],
                    "{ .reg .u32 %r; brev.b32 %r, $1; clz.b32 $0, %r; }",
                    "=r,r",
                    has_side_effects=False,
                    is_align_stack=False,
                    loc=loc,
                    ip=ip,
                )
            )

        @cute.jit
        def _pack_st_cs(dst, t0, t1, t2, t3, t4, t5, t6, t7):
            zf = Float32(0.0)
            _st_wb_v4_u32(
                dst,
                _pack_bf16x2(_add_rn(t0, zf), _add_rn(t1, zf)),
                _pack_bf16x2(_add_rn(t2, zf), _add_rn(t3, zf)),
                _pack_bf16x2(_add_rn(t4, zf), _add_rn(t5, zf)),
                _pack_bf16x2(_add_rn(t6, zf), _add_rn(t7, zf)),
            )

        @cute.jit
        def _mul_x8(a0, a1, a2, a3, wa):
            x0, x1 = _unpack_bf16x2(a0)
            x2, x3 = _unpack_bf16x2(a1)
            x4, x5 = _unpack_bf16x2(a2)
            x6, x7 = _unpack_bf16x2(a3)
            return (
                _mul_rn(x0, wa),
                _mul_rn(x1, wa),
                _mul_rn(x2, wa),
                _mul_rn(x3, wa),
                _mul_rn(x4, wa),
                _mul_rn(x5, wa),
                _mul_rn(x6, wa),
                _mul_rn(x7, wa),
            )

        @cute.jit
        def _add_x8(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7):
            return (
                _add_rn(a0, b0),
                _add_rn(a1, b1),
                _add_rn(a2, b2),
                _add_rn(a3, b3),
                _add_rn(a4, b4),
                _add_rn(a5, b5),
                _add_rn(a6, b6),
                _add_rn(a7, b7),
            )

        @cute.jit
        def _pair_wsum_x8(a0, a1, a2, a3, wa, b0, b1, b2, b3, wb):
            x0, x1 = _unpack_bf16x2(a0)
            x2, x3 = _unpack_bf16x2(a1)
            x4, x5 = _unpack_bf16x2(a2)
            x6, x7 = _unpack_bf16x2(a3)
            y0, y1 = _unpack_bf16x2(b0)
            y2, y3 = _unpack_bf16x2(b1)
            y4, y5 = _unpack_bf16x2(b2)
            y6, y7 = _unpack_bf16x2(b3)
            return (
                _add_rn(_mul_rn(x0, wa), _mul_rn(y0, wb)),
                _add_rn(_mul_rn(x1, wa), _mul_rn(y1, wb)),
                _add_rn(_mul_rn(x2, wa), _mul_rn(y2, wb)),
                _add_rn(_mul_rn(x3, wa), _mul_rn(y3, wb)),
                _add_rn(_mul_rn(x4, wa), _mul_rn(y4, wb)),
                _add_rn(_mul_rn(x5, wa), _mul_rn(y5, wb)),
                _add_rn(_mul_rn(x6, wa), _mul_rn(y6, wb)),
                _add_rn(_mul_rn(x7, wa), _mul_rn(y7, wb)),
            )

        @cute.jit
        def _quad_smem_lpr1(yc, s_r, s_w, k0, k4, k1, k5, row_bytes, col_valid):
            r0 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(k0 * 4)))
            r4 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(k4 * 4)))
            r1 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(k1 * 4)))
            r5 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(k5 * 4)))
            w0 = _ld_sh_f32(s_w + Uint32(k0 * 4))
            w4 = _ld_sh_f32(s_w + Uint32(k4 * 4))
            w1 = _ld_sh_f32(s_w + Uint32(k1 * 4))
            w5 = _ld_sh_f32(s_w + Uint32(k5 * 4))
            zero_u = Uint32(0)
            zero_f = Float32(0.0)
            a0, a1, a2, a3 = zero_u, zero_u, zero_u, zero_u
            b0, b1, b2, b3 = zero_u, zero_u, zero_u, zero_u
            c0, c1, c2, c3 = zero_u, zero_u, zero_u, zero_u
            d0, d1, d2, d3 = zero_u, zero_u, zero_u, zero_u
            if col_valid and (r0 >= Int32(0)):
                a0, a1, a2, a3 = _ld_ca_v4_u32(yc + Int64(r0) * row_bytes)
            if col_valid and (r4 >= Int32(0)):
                b0, b1, b2, b3 = _ld_ca_v4_u32(yc + Int64(r4) * row_bytes)
            if col_valid and (r1 >= Int32(0)):
                c0, c1, c2, c3 = _ld_ca_v4_u32(yc + Int64(r1) * row_bytes)
            if col_valid and (r5 >= Int32(0)):
                d0, d1, d2, d3 = _ld_ca_v4_u32(yc + Int64(r5) * row_bytes)

            t0, t1, t2, t3 = zero_f, zero_f, zero_f, zero_f
            t4, t5, t6, t7 = zero_f, zero_f, zero_f, zero_f
            has04 = (r0 >= Int32(0)) or (r4 >= Int32(0))
            if (r0 >= Int32(0)) and (r4 >= Int32(0)):
                t0, t1, t2, t3, t4, t5, t6, t7 = _pair_wsum_x8(a0, a1, a2, a3, w0, b0, b1, b2, b3, w4)
            elif r0 >= Int32(0):
                t0, t1, t2, t3, t4, t5, t6, t7 = _mul_x8(a0, a1, a2, a3, w0)
            elif r4 >= Int32(0):
                t0, t1, t2, t3, t4, t5, t6, t7 = _mul_x8(b0, b1, b2, b3, w4)

            if (r1 >= Int32(0)) or (r5 >= Int32(0)):
                p0, p1, p2, p3 = zero_f, zero_f, zero_f, zero_f
                p4, p5, p6, p7 = zero_f, zero_f, zero_f, zero_f
                if (r1 >= Int32(0)) and (r5 >= Int32(0)):
                    p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(c0, c1, c2, c3, w1, d0, d1, d2, d3, w5)
                elif r1 >= Int32(0):
                    p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(c0, c1, c2, c3, w1)
                else:
                    p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(d0, d1, d2, d3, w5)
                if has04:
                    t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(
                        t0, t1, t2, t3, t4, t5, t6, t7, p0, p1, p2, p3, p4, p5, p6, p7
                    )
                else:
                    t0, t1, t2, t3, t4, t5, t6, t7 = p0, p1, p2, p3, p4, p5, p6, p7
            return t0, t1, t2, t3, t4, t5, t6, t7

        class _Sm100EpRemoteLeafReduceK10Kernel:
            """1-warp-per-token SMEM + LDG.E.EF.128 PDL 0-ULP K=10 remote leaf pre-reduction."""

            def __init__(self, leaves_per_rank: int, wpc: int):
                self.leaves_per_rank = int(leaves_per_rank)
                self.warps_per_cta = int(wpc)
                self.threads = self.warps_per_cta * 32

            @cute.jit
            def __call__(
                self,
                y_src_ptr,
                y_idx_ptr,
                meta_ptr,
                tb_ptr,
                mRecvTotals,
                out_ptr,
                hidden,
                local_experts,
                u_lo,
                u_hi,
                grid_ctas,
                stream,
            ):
                self.kernel(
                    y_src_ptr,
                    y_idx_ptr,
                    meta_ptr,
                    tb_ptr,
                    mRecvTotals,
                    out_ptr,
                    hidden,
                    local_experts,
                    u_lo,
                    u_hi,
                ).launch(
                    grid=(grid_ctas, 1, 1),
                    block=(self.threads, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )

            @cute.kernel
            def kernel(
                self,
                y_src_ptr,
                y_idx_ptr,
                meta_ptr,
                tb_ptr,
                mRecvTotals,
                out_ptr,
                hidden,
                local_experts,
                u_lo,
                u_hi,
            ):
                bidx, _, _ = cute.arch.block_idx()
                grid_x, _, _ = cute.arch.grid_dim()
                tidx, _, _ = cute.arch.thread_idx()
                warp_id = cute.arch.make_warp_uniform(tidx >> Int32(5))
                lane_id = tidx & Int32(31)

                # 128B per warp: s_r[10] (0..39), s_w[10] (40..79), s_o[10] (80..119), s_m[1] (120..123).
                smem_ptr = cute.arch.alloc_smem(Uint8, self.warps_per_cta * 128, alignment=128)
                s_tok_base = Uint32(smem_ptr.toint()) + Uint32(warp_id * Int32(128))
                s_r = s_tok_base
                s_w = s_tok_base + Uint32(40)
                s_o = s_tok_base + Uint32(80)
                s_m = s_tok_base + Uint32(120)

                rt_ptr = mRecvTotals.iterator.toint()
                n_recv_tok = Int64(cute.arch.make_warp_uniform(_ld_s32(rt_ptr)))
                n_end = n_recv_tok
                if u_hi >= Int32(0):
                    u_hi64 = Int64(u_hi)
                    if u_hi64 < n_end:
                        n_end = u_hi64
                row_bytes = Int64(hidden) * Int64(2)
                tok_stride = Int64(grid_x) * Int64(self.warps_per_cta)
                epl = local_experts >> Int32(1)
                zero_f = Float32(0.0)
                zero_u = Uint32(0)

                waited = Int32(0)
                u = Int64(u_lo) + Int64(bidx) * Int64(self.warps_per_cta) + Int64(warp_id)
                while u < n_end:
                    if lane_id < Int32(10):
                        off = Uint32(lane_id * Int32(4))
                        _st_sh_s32(s_r + off, Int32(-1))
                        _st_sh_f32(s_w + off, zero_f)
                        _st_sh_s32(s_o + off, Int32(-1))
                    cute.arch.sync_warp()

                    tb_off = tb_ptr + u * Int64(8)
                    s_start = Int64(cute.arch.make_warp_uniform(_ld_s32(tb_off)))
                    s_end = Int64(cute.arch.make_warp_uniform(_ld_s32(tb_off + Int64(4))))
                    cnt = Int32(s_end - s_start)
                    act_mask = Int32(0)
                    if cnt <= Int32(32):
                        # Coalesced parallel metadata gather across lanes 0..cnt-1 with deterministic
                        # highest-lane tie-breaking for duplicate k_s matching Triton's serial loop.
                        row_s = Int32(-1)
                        w_s = zero_f
                        k_s = Int32(-1)
                        lf_s = Int32(-1)
                        tag = Int32(-1) - lane_id
                        has_slot = Int32(0)
                        if lane_id < cnt:
                            s = s_start + Int64(lane_id)
                            row_s = _ld_s32(y_idx_ptr + s * Int64(4))
                            if row_s >= Int32(0):
                                eid_s, _u1, w_i, k_s = _ld_v4_i32(meta_ptr + s * Int64(16))
                                w_s = _bitcast_i32_to_f32(w_i)
                                lf_s = Int32(0)
                                if const_expr(self.leaves_per_rank == 2):
                                    if (eid_s >= Int32(0)) and (eid_s < local_experts):
                                        lf_s = Int32(0) if eid_s < epl else Int32(1)
                                    else:
                                        lf_s = Int32(-1)
                                if (k_s >= Int32(0)) and (k_s < Int32(10)):
                                    tag = k_s
                                    has_slot = Int32(1)
                        dup_mask = _match_any_sync_s32(tag)
                        my_bit = Int32(0)
                        if has_slot != Int32(0):
                            higher = Uint32(0) if lane_id == Int32(31) else (dup_mask >> Uint32(lane_id + Int32(1)))
                            if higher == Uint32(0):
                                k_off = Uint32(k_s * Int32(4))
                                _st_sh_s32(s_r + k_off, row_s)
                                _st_sh_f32(s_w + k_off, w_s)
                                _st_sh_s32(s_o + k_off, lf_s)
                                if lf_s >= Int32(0):
                                    my_bit = Int32(1) << k_s
                        am = cute.arch.warp_reduction(my_bit, lambda a, b: a | b)
                        act_mask = cute.arch.make_warp_uniform(am)
                        cute.arch.sync_warp()
                    else:
                        if lane_id == Int32(0):
                            am = Int32(0)
                            s = s_start
                            while s < s_end:
                                row_s = _ld_s32(y_idx_ptr + s * Int64(4))
                                if row_s >= Int32(0):
                                    eid_s, _u1, w_i, k_s = _ld_v4_i32(meta_ptr + s * Int64(16))
                                    w_s = _bitcast_i32_to_f32(w_i)
                                    lf_s = Int32(0)
                                    if const_expr(self.leaves_per_rank == 2):
                                        if (eid_s >= Int32(0)) and (eid_s < local_experts):
                                            lf_s = Int32(0) if eid_s < epl else Int32(1)
                                        else:
                                            lf_s = Int32(-1)
                                    if (k_s >= Int32(0)) and (k_s < Int32(10)):
                                        k_off = Uint32(k_s * Int32(4))
                                        _st_sh_s32(s_r + k_off, row_s)
                                        _st_sh_f32(s_w + k_off, w_s)
                                        _st_sh_s32(s_o + k_off, lf_s)
                                        if lf_s >= Int32(0):
                                            am = am | (Int32(1) << k_s)
                                        else:
                                            am = am & (Int32(-1) ^ (Int32(1) << k_s))
                                s = s + Int64(1)
                            _st_sh_s32(s_m, am)
                        cute.arch.sync_warp()
                        act_mask = cute.arch.make_warp_uniform(_ld_sh_s32(s_m))

                    # Hide first metadata gather behind GEMM2 tail via SM100 PDL.
                    if waited == Int32(0):
                        cute.arch.griddepcontrol_wait()
                        waited = Int32(1)

                    # Keep col_base warp-uniform across all 32 lanes so make_warp_uniform
                    # never executes under a divergent col < hidden tail mask.
                    col_base = Int32(0)
                    if const_expr(self.leaves_per_rank == 1):
                        n_act = cute.arch.make_warp_uniform(_popc_s32(act_mask))
                        out_row = out_ptr + u * row_bytes
                        if n_act == Int32(1):
                            # Fast path (~37-43% of EP=8 remote tokens): 5x unroll finishes H=2560 in 2 passes.
                            ka = _ffs_s32(act_mask)
                            ra = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(ka * Int32(4))))
                            wa = _ld_sh_f32(s_w + Uint32(ka * Int32(4)))
                            ya = y_src_ptr + Int64(ra) * row_bytes
                            while col_base + Int32(1280) <= hidden:
                                c0 = Int64(col_base + lane_id * Int32(8)) * Int64(2)
                                c1 = c0 + Int64(512)
                                c2 = c0 + Int64(1024)
                                c3 = c0 + Int64(1536)
                                c4 = c0 + Int64(2048)
                                a0, a1, a2, a3 = _ld_ca_v4_u32(ya + c0)
                                b0, b1, b2, b3 = _ld_ca_v4_u32(ya + c1)
                                d0, d1, d2, d3 = _ld_ca_v4_u32(ya + c2)
                                e0, e1, e2, e3 = _ld_ca_v4_u32(ya + c3)
                                f0, f1, f2, f3 = _ld_ca_v4_u32(ya + c4)
                                t0, t1, t2, t3, t4, t5, t6, t7 = _mul_x8(a0, a1, a2, a3, wa)
                                _pack_st_cs(out_row + c0, t0, t1, t2, t3, t4, t5, t6, t7)
                                t0, t1, t2, t3, t4, t5, t6, t7 = _mul_x8(b0, b1, b2, b3, wa)
                                _pack_st_cs(out_row + c1, t0, t1, t2, t3, t4, t5, t6, t7)
                                t0, t1, t2, t3, t4, t5, t6, t7 = _mul_x8(d0, d1, d2, d3, wa)
                                _pack_st_cs(out_row + c2, t0, t1, t2, t3, t4, t5, t6, t7)
                                t0, t1, t2, t3, t4, t5, t6, t7 = _mul_x8(e0, e1, e2, e3, wa)
                                _pack_st_cs(out_row + c3, t0, t1, t2, t3, t4, t5, t6, t7)
                                t0, t1, t2, t3, t4, t5, t6, t7 = _mul_x8(f0, f1, f2, f3, wa)
                                _pack_st_cs(out_row + c4, t0, t1, t2, t3, t4, t5, t6, t7)
                                col_base = col_base + Int32(1280)
                            while col_base + Int32(1024) <= hidden:
                                c0 = Int64(col_base + lane_id * Int32(8)) * Int64(2)
                                c1 = c0 + Int64(512)
                                c2 = c0 + Int64(1024)
                                c3 = c0 + Int64(1536)
                                a0, a1, a2, a3 = _ld_ca_v4_u32(ya + c0)
                                b0, b1, b2, b3 = _ld_ca_v4_u32(ya + c1)
                                d0, d1, d2, d3 = _ld_ca_v4_u32(ya + c2)
                                e0, e1, e2, e3 = _ld_ca_v4_u32(ya + c3)
                                t0, t1, t2, t3, t4, t5, t6, t7 = _mul_x8(a0, a1, a2, a3, wa)
                                _pack_st_cs(out_row + c0, t0, t1, t2, t3, t4, t5, t6, t7)
                                t0, t1, t2, t3, t4, t5, t6, t7 = _mul_x8(b0, b1, b2, b3, wa)
                                _pack_st_cs(out_row + c1, t0, t1, t2, t3, t4, t5, t6, t7)
                                t0, t1, t2, t3, t4, t5, t6, t7 = _mul_x8(d0, d1, d2, d3, wa)
                                _pack_st_cs(out_row + c2, t0, t1, t2, t3, t4, t5, t6, t7)
                                t0, t1, t2, t3, t4, t5, t6, t7 = _mul_x8(e0, e1, e2, e3, wa)
                                _pack_st_cs(out_row + c3, t0, t1, t2, t3, t4, t5, t6, t7)
                                col_base = col_base + Int32(1024)
                            while col_base + Int32(512) <= hidden:
                                c0 = Int64(col_base + lane_id * Int32(8)) * Int64(2)
                                c1 = c0 + Int64(512)
                                a0, a1, a2, a3 = _ld_ca_v4_u32(ya + c0)
                                b0, b1, b2, b3 = _ld_ca_v4_u32(ya + c1)
                                t0, t1, t2, t3, t4, t5, t6, t7 = _mul_x8(a0, a1, a2, a3, wa)
                                _pack_st_cs(out_row + c0, t0, t1, t2, t3, t4, t5, t6, t7)
                                t0, t1, t2, t3, t4, t5, t6, t7 = _mul_x8(b0, b1, b2, b3, wa)
                                _pack_st_cs(out_row + c1, t0, t1, t2, t3, t4, t5, t6, t7)
                                col_base = col_base + Int32(512)
                            while col_base < hidden:
                                col = col_base + lane_id * Int32(8)
                                if col < hidden:
                                    cb = Int64(col) * Int64(2)
                                    a0, a1, a2, a3 = _ld_ca_v4_u32(ya + cb)
                                    t0, t1, t2, t3, t4, t5, t6, t7 = _mul_x8(a0, a1, a2, a3, wa)
                                    _pack_st_cs(out_row + cb, t0, t1, t2, t3, t4, t5, t6, t7)
                                col_base = col_base + Int32(256)
                        elif n_act == Int32(2):
                            # Fast path (~41% of EP=8 remote tokens): 2-term FP32 add is strictly commutative (0-ULP).
                            ka = _ffs_s32(act_mask)
                            kb = _ffs_s32(act_mask & (act_mask - Int32(1)))
                            ra = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(ka * Int32(4))))
                            rb = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(kb * Int32(4))))
                            wa = _ld_sh_f32(s_w + Uint32(ka * Int32(4)))
                            wb = _ld_sh_f32(s_w + Uint32(kb * Int32(4)))
                            ya = y_src_ptr + Int64(ra) * row_bytes
                            yb = y_src_ptr + Int64(rb) * row_bytes
                            while col_base + Int32(512) <= hidden:
                                c0 = Int64(col_base + lane_id * Int32(8)) * Int64(2)
                                c1 = c0 + Int64(512)
                                a0, a1, a2, a3 = _ld_ca_v4_u32(ya + c0)
                                b0, b1, b2, b3 = _ld_ca_v4_u32(yb + c0)
                                a4, a5, a6, a7 = _ld_ca_v4_u32(ya + c1)
                                b4, b5, b6, b7 = _ld_ca_v4_u32(yb + c1)
                                t0, t1, t2, t3, t4, t5, t6, t7 = _pair_wsum_x8(
                                    a0, a1, a2, a3, wa, b0, b1, b2, b3, wb
                                )
                                _pack_st_cs(out_row + c0, t0, t1, t2, t3, t4, t5, t6, t7)
                                t0, t1, t2, t3, t4, t5, t6, t7 = _pair_wsum_x8(
                                    a4, a5, a6, a7, wa, b4, b5, b6, b7, wb
                                )
                                _pack_st_cs(out_row + c1, t0, t1, t2, t3, t4, t5, t6, t7)
                                col_base = col_base + Int32(512)
                            while col_base < hidden:
                                col = col_base + lane_id * Int32(8)
                                if col < hidden:
                                    cb = Int64(col) * Int64(2)
                                    a0, a1, a2, a3 = _ld_ca_v4_u32(ya + cb)
                                    b0, b1, b2, b3 = _ld_ca_v4_u32(yb + cb)
                                    t0, t1, t2, t3, t4, t5, t6, t7 = _pair_wsum_x8(
                                        a0, a1, a2, a3, wa, b0, b1, b2, b3, wb
                                    )
                                    _pack_st_cs(out_row + cb, t0, t1, t2, t3, t4, t5, t6, t7)
                                col_base = col_base + Int32(256)
                        elif n_act == Int32(3):
                            # Fast path (7.2% EP=8, 30.0% EP=4): exact 0-ULP canonical tree order
                            # verified across all 120 triples (G0={0,4,1,5}, G1={2,6,3,7}, G2={8,9}).
                            k0 = _ffs_s32(act_mask)
                            m1 = act_mask & (act_mask - Int32(1))
                            k1 = _ffs_s32(m1)
                            k2 = _ffs_s32(m1 & (m1 - Int32(1)))
                            g0 = ((k0 & Int32(3)) * Int32(2) + (k0 >> Int32(2))) if k0 < Int32(8) else k0
                            g1 = ((k1 & Int32(3)) * Int32(2) + (k1 >> Int32(2))) if k1 < Int32(8) else k1
                            g2 = ((k2 & Int32(3)) * Int32(2) + (k2 >> Int32(2))) if k2 < Int32(8) else k2
                            kx, gx = k0, g0
                            ky, gy = k1, g1
                            kz, gz = k2, g2
                            if gx > gy:
                                kx, ky = ky, kx; gx, gy = gy, gx
                            if gy > gz:
                                ky, kz = kz, ky; gy, gz = gz, gy
                            if gx > gy:
                                kx, ky = ky, kx; gx, gy = gy, gx
                            px = (kx & Int32(3)) if kx < Int32(8) else Int32(4)
                            py = (ky & Int32(3)) if ky < Int32(8) else Int32(4)
                            pz = (kz & Int32(3)) if kz < Int32(8) else Int32(4)
                            grpy = ((ky & Int32(3)) >> Int32(1)) if ky < Int32(8) else Int32(2)
                            grpz = ((kz & Int32(3)) >> Int32(1)) if kz < Int32(8) else Int32(2)
                            right_assoc = (py == pz) or ((px != py) and (grpy == grpz))
                            rx = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(kx * Int32(4))))
                            ry = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(ky * Int32(4))))
                            rz = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(kz * Int32(4))))
                            wx = _ld_sh_f32(s_w + Uint32(kx * Int32(4)))
                            wy = _ld_sh_f32(s_w + Uint32(ky * Int32(4)))
                            wz = _ld_sh_f32(s_w + Uint32(kz * Int32(4)))
                            yx = y_src_ptr + Int64(rx) * row_bytes
                            yy = y_src_ptr + Int64(ry) * row_bytes
                            yz = y_src_ptr + Int64(rz) * row_bytes
                            while col_base + Int32(512) <= hidden:
                                c0 = Int64(col_base + lane_id * Int32(8)) * Int64(2)
                                c1 = c0 + Int64(512)
                                xa0, xa1, xa2, xa3 = _ld_ca_v4_u32(yx + c0)
                                ya0, ya1, ya2, ya3 = _ld_ca_v4_u32(yy + c0)
                                za0, za1, za2, za3 = _ld_ca_v4_u32(yz + c0)
                                xb0, xb1, xb2, xb3 = _ld_ca_v4_u32(yx + c1)
                                yb0, yb1, yb2, yb3 = _ld_ca_v4_u32(yy + c1)
                                zb0, zb1, zb2, zb3 = _ld_ca_v4_u32(yz + c1)
                                if right_assoc:
                                    p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(ya0, ya1, ya2, ya3, wy, za0, za1, za2, za3, wz)
                                    q0, q1, q2, q3, q4, q5, q6, q7 = _mul_x8(xa0, xa1, xa2, xa3, wx)
                                    t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(q0, q1, q2, q3, q4, q5, q6, q7, p0, p1, p2, p3, p4, p5, p6, p7)
                                    _pack_st_cs(out_row + c0, t0, t1, t2, t3, t4, t5, t6, t7)
                                    p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(yb0, yb1, yb2, yb3, wy, zb0, zb1, zb2, zb3, wz)
                                    q0, q1, q2, q3, q4, q5, q6, q7 = _mul_x8(xb0, xb1, xb2, xb3, wx)
                                    t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(q0, q1, q2, q3, q4, q5, q6, q7, p0, p1, p2, p3, p4, p5, p6, p7)
                                    _pack_st_cs(out_row + c1, t0, t1, t2, t3, t4, t5, t6, t7)
                                else:
                                    p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(xa0, xa1, xa2, xa3, wx, ya0, ya1, ya2, ya3, wy)
                                    q0, q1, q2, q3, q4, q5, q6, q7 = _mul_x8(za0, za1, za2, za3, wz)
                                    t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(p0, p1, p2, p3, p4, p5, p6, p7, q0, q1, q2, q3, q4, q5, q6, q7)
                                    _pack_st_cs(out_row + c0, t0, t1, t2, t3, t4, t5, t6, t7)
                                    p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(xb0, xb1, xb2, xb3, wx, yb0, yb1, yb2, yb3, wy)
                                    q0, q1, q2, q3, q4, q5, q6, q7 = _mul_x8(zb0, zb1, zb2, zb3, wz)
                                    t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(p0, p1, p2, p3, p4, p5, p6, p7, q0, q1, q2, q3, q4, q5, q6, q7)
                                    _pack_st_cs(out_row + c1, t0, t1, t2, t3, t4, t5, t6, t7)
                                col_base = col_base + Int32(512)
                            while col_base < hidden:
                                col = col_base + lane_id * Int32(8)
                                if col < hidden:
                                    cb = Int64(col) * Int64(2)
                                    xa0, xa1, xa2, xa3 = _ld_ca_v4_u32(yx + cb)
                                    ya0, ya1, ya2, ya3 = _ld_ca_v4_u32(yy + cb)
                                    za0, za1, za2, za3 = _ld_ca_v4_u32(yz + cb)
                                    if right_assoc:
                                        p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(ya0, ya1, ya2, ya3, wy, za0, za1, za2, za3, wz)
                                        q0, q1, q2, q3, q4, q5, q6, q7 = _mul_x8(xa0, xa1, xa2, xa3, wx)
                                        t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(q0, q1, q2, q3, q4, q5, q6, q7, p0, p1, p2, p3, p4, p5, p6, p7)
                                        _pack_st_cs(out_row + cb, t0, t1, t2, t3, t4, t5, t6, t7)
                                    else:
                                        p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(xa0, xa1, xa2, xa3, wx, ya0, ya1, ya2, ya3, wy)
                                        q0, q1, q2, q3, q4, q5, q6, q7 = _mul_x8(za0, za1, za2, za3, wz)
                                        t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(p0, p1, p2, p3, p4, p5, p6, p7, q0, q1, q2, q3, q4, q5, q6, q7)
                                        _pack_st_cs(out_row + cb, t0, t1, t2, t3, t4, t5, t6, t7)
                                col_base = col_base + Int32(256)
                        elif n_act == Int32(4):
                            # Fast path (6.3% EP=8, ~25% EP=4): exact 0-ULP canonical tree order
                            # verified across all 210 quadruples (0/210 mismatches).
                            k0 = _ffs_s32(act_mask)
                            m1 = act_mask & (act_mask - Int32(1))
                            k1 = _ffs_s32(m1)
                            m2 = m1 & (m1 - Int32(1))
                            k2 = _ffs_s32(m2)
                            k3 = _ffs_s32(m2 & (m2 - Int32(1)))
                            g0 = ((k0 & Int32(3)) * Int32(2) + (k0 >> Int32(2))) if k0 < Int32(8) else k0
                            g1 = ((k1 & Int32(3)) * Int32(2) + (k1 >> Int32(2))) if k1 < Int32(8) else k1
                            g2 = ((k2 & Int32(3)) * Int32(2) + (k2 >> Int32(2))) if k2 < Int32(8) else k2
                            g3 = ((k3 & Int32(3)) * Int32(2) + (k3 >> Int32(2))) if k3 < Int32(8) else k3
                            ka, ga = k0, g0
                            kb, gb = k1, g1
                            kc, gc = k2, g2
                            kd, gd = k3, g3
                            if ga > gb:
                                ka, kb = kb, ka; ga, gb = gb, ga
                            if gc > gd:
                                kc, kd = kd, kc; gc, gd = gd, gc
                            if ga > gc:
                                ka, kc = kc, ka; ga, gc = gc, ga
                            if gb > gd:
                                kb, kd = kd, kb; gb, gd = gd, gb
                            if gb > gc:
                                kb, kc = kc, kb; gb, gc = gc, gb
                            pa = (ka & Int32(3)) if ka < Int32(8) else Int32(4)
                            pb = (kb & Int32(3)) if kb < Int32(8) else Int32(4)
                            pc = (kc & Int32(3)) if kc < Int32(8) else Int32(4)
                            da = ((ka & Int32(3)) >> Int32(1)) if ka < Int32(8) else Int32(2)
                            db = ((kb & Int32(3)) >> Int32(1)) if kb < Int32(8) else Int32(2)
                            dc = ((kc & Int32(3)) >> Int32(1)) if kc < Int32(8) else Int32(2)
                            dd = ((kd & Int32(3)) >> Int32(1)) if kd < Int32(8) else Int32(2)
                            sh = Int32(0)
                            if (dc == dd) and ((da == db) or (dd == Int32(2))):
                                sh = Int32(0)
                            elif dd == Int32(2):
                                sh = Int32(2) if ((pb == pc) or ((pa != pb) and (db == dc))) else Int32(1)
                            elif da == db:
                                sh = Int32(2) if (pb == pc) else Int32(1)
                            else:
                                sh = Int32(3) if (pb == pc) else Int32(4)
                            ra = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(ka * Int32(4))))
                            rb = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(kb * Int32(4))))
                            rc = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(kc * Int32(4))))
                            rd = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(kd * Int32(4))))
                            wa = _ld_sh_f32(s_w + Uint32(ka * Int32(4)))
                            wb = _ld_sh_f32(s_w + Uint32(kb * Int32(4)))
                            wc = _ld_sh_f32(s_w + Uint32(kc * Int32(4)))
                            wd = _ld_sh_f32(s_w + Uint32(kd * Int32(4)))
                            ya = y_src_ptr + Int64(ra) * row_bytes
                            yb = y_src_ptr + Int64(rb) * row_bytes
                            yc = y_src_ptr + Int64(rc) * row_bytes
                            yd = y_src_ptr + Int64(rd) * row_bytes
                            while col_base < hidden:
                                col = col_base + lane_id * Int32(8)
                                if col < hidden:
                                    cb = Int64(col) * Int64(2)
                                    a0, a1, a2, a3 = _ld_ca_v4_u32(ya + cb)
                                    b0, b1, b2, b3 = _ld_ca_v4_u32(yb + cb)
                                    c0, c1, c2, c3 = _ld_ca_v4_u32(yc + cb)
                                    d0, d1, d2, d3 = _ld_ca_v4_u32(yd + cb)
                                    if sh == Int32(0):
                                        p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(a0, a1, a2, a3, wa, b0, b1, b2, b3, wb)
                                        q0, q1, q2, q3, q4, q5, q6, q7 = _pair_wsum_x8(c0, c1, c2, c3, wc, d0, d1, d2, d3, wd)
                                        t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(p0, p1, p2, p3, p4, p5, p6, p7, q0, q1, q2, q3, q4, q5, q6, q7)
                                        _pack_st_cs(out_row + cb, t0, t1, t2, t3, t4, t5, t6, t7)
                                    elif sh == Int32(1):
                                        p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(a0, a1, a2, a3, wa, b0, b1, b2, b3, wb)
                                        q0, q1, q2, q3, q4, q5, q6, q7 = _mul_x8(c0, c1, c2, c3, wc)
                                        p0, p1, p2, p3, p4, p5, p6, p7 = _add_x8(p0, p1, p2, p3, p4, p5, p6, p7, q0, q1, q2, q3, q4, q5, q6, q7)
                                        q0, q1, q2, q3, q4, q5, q6, q7 = _mul_x8(d0, d1, d2, d3, wd)
                                        t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(p0, p1, p2, p3, p4, p5, p6, p7, q0, q1, q2, q3, q4, q5, q6, q7)
                                        _pack_st_cs(out_row + cb, t0, t1, t2, t3, t4, t5, t6, t7)
                                    elif sh == Int32(2):
                                        p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(b0, b1, b2, b3, wb, c0, c1, c2, c3, wc)
                                        q0, q1, q2, q3, q4, q5, q6, q7 = _mul_x8(a0, a1, a2, a3, wa)
                                        p0, p1, p2, p3, p4, p5, p6, p7 = _add_x8(q0, q1, q2, q3, q4, q5, q6, q7, p0, p1, p2, p3, p4, p5, p6, p7)
                                        q0, q1, q2, q3, q4, q5, q6, q7 = _mul_x8(d0, d1, d2, d3, wd)
                                        t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(p0, p1, p2, p3, p4, p5, p6, p7, q0, q1, q2, q3, q4, q5, q6, q7)
                                        _pack_st_cs(out_row + cb, t0, t1, t2, t3, t4, t5, t6, t7)
                                    elif sh == Int32(3):
                                        p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(b0, b1, b2, b3, wb, c0, c1, c2, c3, wc)
                                        q0, q1, q2, q3, q4, q5, q6, q7 = _mul_x8(d0, d1, d2, d3, wd)
                                        p0, p1, p2, p3, p4, p5, p6, p7 = _add_x8(p0, p1, p2, p3, p4, p5, p6, p7, q0, q1, q2, q3, q4, q5, q6, q7)
                                        q0, q1, q2, q3, q4, q5, q6, q7 = _mul_x8(a0, a1, a2, a3, wa)
                                        t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(q0, q1, q2, q3, q4, q5, q6, q7, p0, p1, p2, p3, p4, p5, p6, p7)
                                        _pack_st_cs(out_row + cb, t0, t1, t2, t3, t4, t5, t6, t7)
                                    else:
                                        p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(c0, c1, c2, c3, wc, d0, d1, d2, d3, wd)
                                        q0, q1, q2, q3, q4, q5, q6, q7 = _mul_x8(b0, b1, b2, b3, wb)
                                        p0, p1, p2, p3, p4, p5, p6, p7 = _add_x8(q0, q1, q2, q3, q4, q5, q6, q7, p0, p1, p2, p3, p4, p5, p6, p7)
                                        q0, q1, q2, q3, q4, q5, q6, q7 = _mul_x8(a0, a1, a2, a3, wa)
                                        t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(q0, q1, q2, q3, q4, q5, q6, q7, p0, p1, p2, p3, p4, p5, p6, p7)
                                        _pack_st_cs(out_row + cb, t0, t1, t2, t3, t4, t5, t6, t7)
                                col_base = col_base + Int32(256)
                        elif n_act > Int32(4):
                            while col_base < hidden:
                                col = col_base + lane_id * Int32(8)
                                col_valid = col < hidden
                                c_byte = Int64(col) * Int64(2)
                                yc = y_src_ptr + c_byte
                                t0, t1, t2, t3 = zero_f, zero_f, zero_f, zero_f
                                t4, t5, t6, t7 = zero_f, zero_f, zero_f, zero_f
                                if (act_mask & Int32(0x33)) != Int32(0):
                                    t0, t1, t2, t3, t4, t5, t6, t7 = _quad_smem_lpr1(
                                        yc, s_r, s_w, 0, 4, 1, 5, row_bytes, col_valid
                                    )
                                if (act_mask & Int32(0xCC)) != Int32(0):
                                    q0, q1, q2, q3, q4, q5, q6, q7 = _quad_smem_lpr1(
                                        yc, s_r, s_w, 2, 6, 3, 7, row_bytes, col_valid
                                    )
                                    t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(
                                        t0, t1, t2, t3, t4, t5, t6, t7, q0, q1, q2, q3, q4, q5, q6, q7
                                    )
                                if (act_mask & Int32(0x300)) != Int32(0):
                                    r8 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(32)))
                                    r9 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(36)))
                                    w8 = _ld_sh_f32(s_w + Uint32(32))
                                    w9 = _ld_sh_f32(s_w + Uint32(36))
                                    u8_0, u8_1, u8_2, u8_3 = zero_u, zero_u, zero_u, zero_u
                                    u9_0, u9_1, u9_2, u9_3 = zero_u, zero_u, zero_u, zero_u
                                    if col_valid and (r8 >= Int32(0)):
                                        u8_0, u8_1, u8_2, u8_3 = _ld_ca_v4_u32(yc + Int64(r8) * row_bytes)
                                    if col_valid and (r9 >= Int32(0)):
                                        u9_0, u9_1, u9_2, u9_3 = _ld_ca_v4_u32(yc + Int64(r9) * row_bytes)
                                    p0, p1, p2, p3 = zero_f, zero_f, zero_f, zero_f
                                    p4, p5, p6, p7 = zero_f, zero_f, zero_f, zero_f
                                    if (r8 >= Int32(0)) and (r9 >= Int32(0)):
                                        p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(
                                            u8_0, u8_1, u8_2, u8_3, w8, u9_0, u9_1, u9_2, u9_3, w9
                                        )
                                    elif r8 >= Int32(0):
                                        p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(u8_0, u8_1, u8_2, u8_3, w8)
                                    else:
                                        p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(u9_0, u9_1, u9_2, u9_3, w9)
                                    t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(
                                        t0, t1, t2, t3, t4, t5, t6, t7, p0, p1, p2, p3, p4, p5, p6, p7
                                    )
                                if col_valid:
                                    _pack_st_cs(out_row + c_byte, t0, t1, t2, t3, t4, t5, t6, t7)
                                col_base = col_base + Int32(256)
                        else:
                            while col_base < hidden:
                                col = col_base + lane_id * Int32(8)
                                if col < hidden:
                                    _st_wb_v4_u32(
                                        out_row + Int64(col) * Int64(2),
                                        zero_u,
                                        zero_u,
                                        zero_u,
                                        zero_u,
                                    )
                                col_base = col_base + Int32(256)
                    else:
                        if act_mask != Int32(0):
                            while col_base < hidden:
                                col = col_base + lane_id * Int32(8)
                                col_valid = col < hidden
                                c_byte = Int64(col) * Int64(2)
                                yc = y_src_ptr + c_byte
                                s0_0, s0_1, s0_2, s0_3 = zero_f, zero_f, zero_f, zero_f
                                s0_4, s0_5, s0_6, s0_7 = zero_f, zero_f, zero_f, zero_f
                                s1_0, s1_1, s1_2, s1_3 = zero_f, zero_f, zero_f, zero_f
                                s1_4, s1_5, s1_6, s1_7 = zero_f, zero_f, zero_f, zero_f

                                if (act_mask & Int32(0x33)) != Int32(0):
                                    o0 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(0)))
                                    o4 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(16)))
                                    o1 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(4)))
                                    o5 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(20)))
                                    r0 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(0)))
                                    r4 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(16)))
                                    r1 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(4)))
                                    r5 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(20)))
                                    w0 = _ld_sh_f32(s_w + Uint32(0))
                                    w4 = _ld_sh_f32(s_w + Uint32(16))
                                    w1 = _ld_sh_f32(s_w + Uint32(4))
                                    w5 = _ld_sh_f32(s_w + Uint32(20))
                                    a0, a1, a2, a3 = zero_u, zero_u, zero_u, zero_u
                                    b0, b1, b2, b3 = zero_u, zero_u, zero_u, zero_u
                                    c0, c1, c2, c3 = zero_u, zero_u, zero_u, zero_u
                                    d0, d1, d2, d3 = zero_u, zero_u, zero_u, zero_u
                                    if col_valid and (o0 >= Int32(0)):
                                        a0, a1, a2, a3 = _ld_ca_v4_u32(yc + Int64(r0) * row_bytes)
                                    if col_valid and (o4 >= Int32(0)):
                                        b0, b1, b2, b3 = _ld_ca_v4_u32(yc + Int64(r4) * row_bytes)
                                    if col_valid and (o1 >= Int32(0)):
                                        c0, c1, c2, c3 = _ld_ca_v4_u32(yc + Int64(r1) * row_bytes)
                                    if col_valid and (o5 >= Int32(0)):
                                        d0, d1, d2, d3 = _ld_ca_v4_u32(yc + Int64(r5) * row_bytes)
                                    if (o0 == o4) and (o0 >= Int32(0)):
                                        p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(
                                            a0, a1, a2, a3, w0, b0, b1, b2, b3, w4
                                        )
                                        if o0 == Int32(0):
                                            s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = (
                                                p0, p1, p2, p3, p4, p5, p6, p7
                                            )
                                        else:
                                            s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = (
                                                p0, p1, p2, p3, p4, p5, p6, p7
                                            )
                                    else:
                                        if o0 == Int32(0):
                                            s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _mul_x8(
                                                a0, a1, a2, a3, w0
                                            )
                                        elif o0 == Int32(1):
                                            s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _mul_x8(
                                                a0, a1, a2, a3, w0
                                            )
                                        if o4 == Int32(0):
                                            s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _mul_x8(
                                                b0, b1, b2, b3, w4
                                            )
                                        elif o4 == Int32(1):
                                            s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _mul_x8(
                                                b0, b1, b2, b3, w4
                                            )
                                    if (o1 == o5) and (o1 >= Int32(0)):
                                        p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(
                                            c0, c1, c2, c3, w1, d0, d1, d2, d3, w5
                                        )
                                        if o1 == Int32(0):
                                            s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _add_x8(
                                                s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                        else:
                                            s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _add_x8(
                                                s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                    else:
                                        if o1 == Int32(0):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(c0, c1, c2, c3, w1)
                                            s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _add_x8(
                                                s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                        elif o1 == Int32(1):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(c0, c1, c2, c3, w1)
                                            s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _add_x8(
                                                s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                        if o5 == Int32(0):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(d0, d1, d2, d3, w5)
                                            s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _add_x8(
                                                s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                        elif o5 == Int32(1):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(d0, d1, d2, d3, w5)
                                            s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _add_x8(
                                                s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )

                                if (act_mask & Int32(0xCC)) != Int32(0):
                                    o2 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(8)))
                                    o6 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(24)))
                                    o3 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(12)))
                                    o7 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(28)))
                                    r2 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(8)))
                                    r6 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(24)))
                                    r3 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(12)))
                                    r7 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(28)))
                                    w2 = _ld_sh_f32(s_w + Uint32(8))
                                    w6 = _ld_sh_f32(s_w + Uint32(24))
                                    w3 = _ld_sh_f32(s_w + Uint32(12))
                                    w7 = _ld_sh_f32(s_w + Uint32(28))
                                    a0, a1, a2, a3 = zero_u, zero_u, zero_u, zero_u
                                    b0, b1, b2, b3 = zero_u, zero_u, zero_u, zero_u
                                    c0, c1, c2, c3 = zero_u, zero_u, zero_u, zero_u
                                    d0, d1, d2, d3 = zero_u, zero_u, zero_u, zero_u
                                    if col_valid and (o2 >= Int32(0)):
                                        a0, a1, a2, a3 = _ld_ca_v4_u32(yc + Int64(r2) * row_bytes)
                                    if col_valid and (o6 >= Int32(0)):
                                        b0, b1, b2, b3 = _ld_ca_v4_u32(yc + Int64(r6) * row_bytes)
                                    if col_valid and (o3 >= Int32(0)):
                                        c0, c1, c2, c3 = _ld_ca_v4_u32(yc + Int64(r3) * row_bytes)
                                    if col_valid and (o7 >= Int32(0)):
                                        d0, d1, d2, d3 = _ld_ca_v4_u32(yc + Int64(r7) * row_bytes)
                                    for lf in cutlass.range_constexpr(2):
                                        lf_i = Int32(lf)
                                        m2 = o2 == lf_i
                                        m6 = o6 == lf_i
                                        m3 = o3 == lf_i
                                        m7 = o7 == lf_i
                                        if m2 or m6 or m3 or m7:
                                            q0, q1, q2, q3 = zero_f, zero_f, zero_f, zero_f
                                            q4, q5, q6, q7 = zero_f, zero_f, zero_f, zero_f
                                            if m2 and m6:
                                                q0, q1, q2, q3, q4, q5, q6, q7 = _pair_wsum_x8(
                                                    a0, a1, a2, a3, w2, b0, b1, b2, b3, w6
                                                )
                                            elif m2:
                                                q0, q1, q2, q3, q4, q5, q6, q7 = _mul_x8(a0, a1, a2, a3, w2)
                                            elif m6:
                                                q0, q1, q2, q3, q4, q5, q6, q7 = _mul_x8(b0, b1, b2, b3, w6)
                                            if m3 or m7:
                                                p0, p1, p2, p3 = zero_f, zero_f, zero_f, zero_f
                                                p4, p5, p6, p7 = zero_f, zero_f, zero_f, zero_f
                                                if m3 and m7:
                                                    p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(
                                                        c0, c1, c2, c3, w3, d0, d1, d2, d3, w7
                                                    )
                                                elif m3:
                                                    p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(
                                                        c0, c1, c2, c3, w3
                                                    )
                                                else:
                                                    p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(
                                                        d0, d1, d2, d3, w7
                                                    )
                                                if m2 or m6:
                                                    q0, q1, q2, q3, q4, q5, q6, q7 = _add_x8(
                                                        q0, q1, q2, q3, q4, q5, q6, q7,
                                                        p0, p1, p2, p3, p4, p5, p6, p7,
                                                    )
                                                else:
                                                    q0, q1, q2, q3, q4, q5, q6, q7 = (
                                                        p0, p1, p2, p3, p4, p5, p6, p7
                                                    )
                                            if const_expr(lf == 0):
                                                s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _add_x8(
                                                    s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7,
                                                    q0, q1, q2, q3, q4, q5, q6, q7,
                                                )
                                            else:
                                                s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _add_x8(
                                                    s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7,
                                                    q0, q1, q2, q3, q4, q5, q6, q7,
                                                )

                                if (act_mask & Int32(0x300)) != Int32(0):
                                    o8 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(32)))
                                    o9 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(36)))
                                    r8 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(32)))
                                    r9 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(36)))
                                    w8 = _ld_sh_f32(s_w + Uint32(32))
                                    w9 = _ld_sh_f32(s_w + Uint32(36))
                                    u8_0, u8_1, u8_2, u8_3 = zero_u, zero_u, zero_u, zero_u
                                    u9_0, u9_1, u9_2, u9_3 = zero_u, zero_u, zero_u, zero_u
                                    if col_valid and (o8 >= Int32(0)):
                                        u8_0, u8_1, u8_2, u8_3 = _ld_ca_v4_u32(yc + Int64(r8) * row_bytes)
                                    if col_valid and (o9 >= Int32(0)):
                                        u9_0, u9_1, u9_2, u9_3 = _ld_ca_v4_u32(yc + Int64(r9) * row_bytes)
                                    if (o8 == o9) and (o8 >= Int32(0)):
                                        p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(
                                            u8_0, u8_1, u8_2, u8_3, w8, u9_0, u9_1, u9_2, u9_3, w9
                                        )
                                        if o8 == Int32(0):
                                            s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _add_x8(
                                                s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                        else:
                                            s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _add_x8(
                                                s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                    else:
                                        if o8 == Int32(0):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(u8_0, u8_1, u8_2, u8_3, w8)
                                            s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _add_x8(
                                                s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                        elif o8 == Int32(1):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(u8_0, u8_1, u8_2, u8_3, w8)
                                            s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _add_x8(
                                                s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                        if o9 == Int32(0):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(u9_0, u9_1, u9_2, u9_3, w9)
                                            s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _add_x8(
                                                s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                        elif o9 == Int32(1):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(u9_0, u9_1, u9_2, u9_3, w9)
                                            s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _add_x8(
                                                s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )

                                if col_valid:
                                    out0 = out_ptr + (u * Int64(2)) * row_bytes + c_byte
                                    _pack_st_cs(out0, s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7)
                                    _pack_st_cs(out0 + row_bytes, s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7)
                                col_base = col_base + Int32(256)
                        else:
                            while col_base < hidden:
                                col = col_base + lane_id * Int32(8)
                                if col < hidden:
                                    out0 = out_ptr + (u * Int64(2)) * row_bytes + Int64(col) * Int64(2)
                                    _st_wb_v4_u32(out0, zero_u, zero_u, zero_u, zero_u)
                                    _st_wb_v4_u32(out0 + row_bytes, zero_u, zero_u, zero_u, zero_u)
                                col_base = col_base + Int32(256)
                    u = u + tok_stride
                cute.arch.griddepcontrol_launch_dependents()

        sym_rt = cute.sym_int()
        m_rt = cute.runtime.make_fake_tensor(Int32, (sym_rt,), stride=(1,), assumed_align=4)
        return cute.compile(
            _Sm100EpRemoteLeafReduceK10Kernel(lpr, warps_per_cta),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            m_rt,
            Int64(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            make_fake_stream(),
            options=cute_compile_options("--enable-tvm-ffi"),
        )

    compiled = load_or_compile_cute_aot(
        key_parts=("sm100_ep_remote_leaf_reduce_k10_v5", lpr),
        source_files=(
            Path(__file__),
            Path(__file__).resolve().parents[1] / "cute_ptx_math.py",
            Path(__file__).resolve().parents[1] / "cute_ptx_mem.py",
        ),
        compile_options=cute_compile_options("--enable-tvm-ffi"),
        enable_tvm_ffi=True,
        build_fn=_build,
    )

    def _run(
        y_src_ptr: int,
        y_idx_ptr: int,
        meta_ptr: int,
        tb_ptr: int,
        recv_totals: torch.Tensor,
        out_ptr: int,
        hidden: int,
        local_experts: int,
        grid_ctas: int,
        u_lo: int = 0,
        u_hi: int = -1,
    ) -> None:
        compiled(
            int(y_src_ptr),
            int(y_idx_ptr),
            int(meta_ptr),
            int(tb_ptr),
            recv_totals,
            int(out_ptr),
            int(hidden),
            int(local_experts),
            int(u_lo),
            int(u_hi),
            int(grid_ctas),
        )

    return _run


def _compile_sm100_ep_remote_leaf_reduce_k8_runner(leaves_per_rank: int) -> Callable[..., None]:
    """Compile and AOT-cache an SM100 CuTe PDL 0-ULP remote leaf K=8 pre-reduction kernel (LPR in {1, 2}).

    Matches ``_wcomb_k8_ep_tree_kernel`` bit-for-bit using strictly left-associative pairwise
    FP32 accumulation ``(((p0 + p4) + (p1 + p5)) + (p2 + p6)) + (p3 + p7)`` with scalar
    ``mul.rn.f32`` + ``add.rn.f32`` (never ``f32x2`` mul+add, which ``sm_100a`` ptxas contracts
    into ``FFMA2``), ``-0.0 -> +0.0`` canonicalization, and single BF16 leaf rounding.
    """
    lpr = int(leaves_per_rank)
    if lpr not in (1, 2):
        raise ValueError(f"Unsupported leaves_per_rank={lpr} for SM100 CuTe K=8 leaf reduce")
    warps_per_cta = 2 if lpr == 1 else 1

    def _build() -> Any:
        import cutlass.cute as cute
        from cutlass import Float32, Int32, Int64, Uint8, Uint32, const_expr
        from quack.compile_utils import make_fake_stream

        from ..cute_ptx_math import (
            add_rn as _add_rn,
            bitcast_i32_to_f32 as _bitcast_i32_to_f32,
            match_any_sync_s32 as _match_any_sync_s32,
            mul_rn as _mul_rn,
            pack_bf16x2 as _pack_bf16x2,
            unpack_bf16x2 as _unpack_bf16x2,
        )
        from ..cute_ptx_mem import (
            ld_global_cs_v4_u32 as _ld_cs_v4_u32,
            ld_global_s32 as _ld_s32,
            ld_global_v4_i32 as _ld_v4_i32,
            ld_shared_f32 as _ld_sh_f32,
            ld_shared_s32 as _ld_sh_s32,
            st_global_v4_u32 as _st_v4_u32,
            st_shared_f32 as _st_sh_f32,
            st_shared_s32 as _st_sh_s32,
        )

        @cute.jit
        def _mul_x8(a0, a1, a2, a3, wa):
            x0, x1 = _unpack_bf16x2(a0)
            x2, x3 = _unpack_bf16x2(a1)
            x4, x5 = _unpack_bf16x2(a2)
            x6, x7 = _unpack_bf16x2(a3)
            return (
                _mul_rn(x0, wa),
                _mul_rn(x1, wa),
                _mul_rn(x2, wa),
                _mul_rn(x3, wa),
                _mul_rn(x4, wa),
                _mul_rn(x5, wa),
                _mul_rn(x6, wa),
                _mul_rn(x7, wa),
            )

        @cute.jit
        def _add_x8(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7):
            return (
                _add_rn(a0, b0),
                _add_rn(a1, b1),
                _add_rn(a2, b2),
                _add_rn(a3, b3),
                _add_rn(a4, b4),
                _add_rn(a5, b5),
                _add_rn(a6, b6),
                _add_rn(a7, b7),
            )

        @cute.jit
        def _pair_wsum_x8(a0, a1, a2, a3, wa, b0, b1, b2, b3, wb):
            x0, x1 = _unpack_bf16x2(a0)
            x2, x3 = _unpack_bf16x2(a1)
            x4, x5 = _unpack_bf16x2(a2)
            x6, x7 = _unpack_bf16x2(a3)
            y0, y1 = _unpack_bf16x2(b0)
            y2, y3 = _unpack_bf16x2(b1)
            y4, y5 = _unpack_bf16x2(b2)
            y6, y7 = _unpack_bf16x2(b3)
            return (
                _add_rn(_mul_rn(x0, wa), _mul_rn(y0, wb)),
                _add_rn(_mul_rn(x1, wa), _mul_rn(y1, wb)),
                _add_rn(_mul_rn(x2, wa), _mul_rn(y2, wb)),
                _add_rn(_mul_rn(x3, wa), _mul_rn(y3, wb)),
                _add_rn(_mul_rn(x4, wa), _mul_rn(y4, wb)),
                _add_rn(_mul_rn(x5, wa), _mul_rn(y5, wb)),
                _add_rn(_mul_rn(x6, wa), _mul_rn(y6, wb)),
                _add_rn(_mul_rn(x7, wa), _mul_rn(y7, wb)),
            )

        @cute.jit
        def _quad_smem_lpr1(yc, s_r, s_w, k0, k4, k1, k5, row_bytes, col_valid):
            r0 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(k0 * 4)))
            r4 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(k4 * 4)))
            r1 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(k1 * 4)))
            r5 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(k5 * 4)))
            w0 = _ld_sh_f32(s_w + Uint32(k0 * 4))
            w4 = _ld_sh_f32(s_w + Uint32(k4 * 4))
            w1 = _ld_sh_f32(s_w + Uint32(k1 * 4))
            w5 = _ld_sh_f32(s_w + Uint32(k5 * 4))
            zero_u = Uint32(0)
            zero_f = Float32(0.0)
            a0, a1, a2, a3 = zero_u, zero_u, zero_u, zero_u
            b0, b1, b2, b3 = zero_u, zero_u, zero_u, zero_u
            c0, c1, c2, c3 = zero_u, zero_u, zero_u, zero_u
            d0, d1, d2, d3 = zero_u, zero_u, zero_u, zero_u
            if col_valid and (r0 >= Int32(0)):
                a0, a1, a2, a3 = _ld_cs_v4_u32(yc + Int64(r0) * row_bytes)
            if col_valid and (r4 >= Int32(0)):
                b0, b1, b2, b3 = _ld_cs_v4_u32(yc + Int64(r4) * row_bytes)
            if col_valid and (r1 >= Int32(0)):
                c0, c1, c2, c3 = _ld_cs_v4_u32(yc + Int64(r1) * row_bytes)
            if col_valid and (r5 >= Int32(0)):
                d0, d1, d2, d3 = _ld_cs_v4_u32(yc + Int64(r5) * row_bytes)

            t0, t1, t2, t3 = zero_f, zero_f, zero_f, zero_f
            t4, t5, t6, t7 = zero_f, zero_f, zero_f, zero_f
            has04 = (r0 >= Int32(0)) or (r4 >= Int32(0))
            if (r0 >= Int32(0)) and (r4 >= Int32(0)):
                t0, t1, t2, t3, t4, t5, t6, t7 = _pair_wsum_x8(a0, a1, a2, a3, w0, b0, b1, b2, b3, w4)
            elif r0 >= Int32(0):
                t0, t1, t2, t3, t4, t5, t6, t7 = _mul_x8(a0, a1, a2, a3, w0)
            elif r4 >= Int32(0):
                t0, t1, t2, t3, t4, t5, t6, t7 = _mul_x8(b0, b1, b2, b3, w4)

            if (r1 >= Int32(0)) or (r5 >= Int32(0)):
                p0, p1, p2, p3 = zero_f, zero_f, zero_f, zero_f
                p4, p5, p6, p7 = zero_f, zero_f, zero_f, zero_f
                if (r1 >= Int32(0)) and (r5 >= Int32(0)):
                    p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(c0, c1, c2, c3, w1, d0, d1, d2, d3, w5)
                elif r1 >= Int32(0):
                    p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(c0, c1, c2, c3, w1)
                else:
                    p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(d0, d1, d2, d3, w5)
                if has04:
                    t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(
                        t0, t1, t2, t3, t4, t5, t6, t7, p0, p1, p2, p3, p4, p5, p6, p7
                    )
                else:
                    t0, t1, t2, t3, t4, t5, t6, t7 = p0, p1, p2, p3, p4, p5, p6, p7
            return t0, t1, t2, t3, t4, t5, t6, t7

        class _Sm100EpRemoteLeafReduceK8Kernel:
            """1-warp-per-token SMEM + LDG.E.EF.128 PDL 0-ULP K=8 remote leaf pre-reduction."""

            def __init__(self, leaves_per_rank: int, wpc: int):
                self.leaves_per_rank = int(leaves_per_rank)
                self.warps_per_cta = int(wpc)
                self.threads = self.warps_per_cta * 32

            @cute.jit
            def __call__(
                self,
                y_src_ptr,
                y_idx_ptr,
                meta_ptr,
                tb_ptr,
                mRecvTotals,
                out_ptr,
                hidden,
                local_experts,
                grid_ctas,
                stream,
            ):
                self.kernel(
                    y_src_ptr,
                    y_idx_ptr,
                    meta_ptr,
                    tb_ptr,
                    mRecvTotals,
                    out_ptr,
                    hidden,
                    local_experts,
                ).launch(
                    grid=(grid_ctas, 1, 1),
                    block=(self.threads, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )

            @cute.kernel
            def kernel(
                self,
                y_src_ptr,
                y_idx_ptr,
                meta_ptr,
                tb_ptr,
                mRecvTotals,
                out_ptr,
                hidden,
                local_experts,
            ):
                bidx, _, _ = cute.arch.block_idx()
                grid_x, _, _ = cute.arch.grid_dim()
                tidx, _, _ = cute.arch.thread_idx()
                warp_id = cute.arch.make_warp_uniform(tidx >> Int32(5))
                lane_id = tidx & Int32(31)

                # 128B per warp: s_r[8] (0..31), s_w[8] (32..63), s_o[8] (64..95), s_m[1] (96..99).
                smem_ptr = cute.arch.alloc_smem(Uint8, self.warps_per_cta * 128, alignment=128)
                s_tok_base = Uint32(smem_ptr.toint()) + Uint32(warp_id * Int32(128))
                s_r = s_tok_base
                s_w = s_tok_base + Uint32(32)
                s_o = s_tok_base + Uint32(64)
                s_m = s_tok_base + Uint32(96)

                rt_ptr = mRecvTotals.iterator.toint()
                n_recv_tok = Int64(cute.arch.make_warp_uniform(_ld_s32(rt_ptr)))
                row_bytes = Int64(hidden) * Int64(2)
                tok_stride = Int64(grid_x) * Int64(self.warps_per_cta)
                epl = local_experts >> Int32(1)
                zero_f = Float32(0.0)
                zero_u = Uint32(0)

                waited = Int32(0)
                u = Int64(bidx) * Int64(self.warps_per_cta) + Int64(warp_id)
                while u < n_recv_tok:
                    if lane_id < Int32(8):
                        off = Uint32(lane_id * Int32(4))
                        _st_sh_s32(s_r + off, Int32(-1))
                        _st_sh_f32(s_w + off, zero_f)
                        _st_sh_s32(s_o + off, Int32(-1))
                    cute.arch.sync_warp()

                    tb_off = tb_ptr + u * Int64(8)
                    s_start = Int64(cute.arch.make_warp_uniform(_ld_s32(tb_off)))
                    s_end = Int64(cute.arch.make_warp_uniform(_ld_s32(tb_off + Int64(4))))
                    cnt = Int32(s_end - s_start)
                    act_mask = Int32(0)
                    if cnt <= Int32(32):
                        row_s = Int32(-1)
                        w_s = zero_f
                        k_s = Int32(-1)
                        lf_s = Int32(-1)
                        tag = Int32(-1) - lane_id
                        has_slot = Int32(0)
                        if lane_id < cnt:
                            s = s_start + Int64(lane_id)
                            row_s = _ld_s32(y_idx_ptr + s * Int64(4))
                            if row_s >= Int32(0):
                                eid_s, _u1, w_i, k_s = _ld_v4_i32(meta_ptr + s * Int64(16))
                                w_s = _bitcast_i32_to_f32(w_i)
                                lf_s = Int32(0)
                                if const_expr(self.leaves_per_rank == 2):
                                    if (eid_s >= Int32(0)) and (eid_s < local_experts):
                                        lf_s = Int32(0) if eid_s < epl else Int32(1)
                                    else:
                                        lf_s = Int32(-1)
                                if (k_s >= Int32(0)) and (k_s < Int32(8)):
                                    tag = k_s
                                    has_slot = Int32(1)
                        dup_mask = _match_any_sync_s32(tag)
                        my_bit = Int32(0)
                        if has_slot != Int32(0):
                            higher = Uint32(0) if lane_id == Int32(31) else (dup_mask >> Uint32(lane_id + Int32(1)))
                            if higher == Uint32(0):
                                k_off = Uint32(k_s * Int32(4))
                                _st_sh_s32(s_r + k_off, row_s)
                                _st_sh_f32(s_w + k_off, w_s)
                                _st_sh_s32(s_o + k_off, lf_s)
                                if lf_s >= Int32(0):
                                    my_bit = Int32(1) << k_s
                        am = cute.arch.warp_reduction(my_bit, lambda a, b: a | b)
                        act_mask = cute.arch.make_warp_uniform(am)
                        cute.arch.sync_warp()
                    else:
                        if lane_id == Int32(0):
                            am = Int32(0)
                            s = s_start
                            while s < s_end:
                                row_s = _ld_s32(y_idx_ptr + s * Int64(4))
                                if row_s >= Int32(0):
                                    eid_s, _u1, w_i, k_s = _ld_v4_i32(meta_ptr + s * Int64(16))
                                    w_s = _bitcast_i32_to_f32(w_i)
                                    lf_s = Int32(0)
                                    if const_expr(self.leaves_per_rank == 2):
                                        if (eid_s >= Int32(0)) and (eid_s < local_experts):
                                            lf_s = Int32(0) if eid_s < epl else Int32(1)
                                        else:
                                            lf_s = Int32(-1)
                                    if (k_s >= Int32(0)) and (k_s < Int32(8)):
                                        k_off = Uint32(k_s * Int32(4))
                                        _st_sh_s32(s_r + k_off, row_s)
                                        _st_sh_f32(s_w + k_off, w_s)
                                        _st_sh_s32(s_o + k_off, lf_s)
                                        if lf_s >= Int32(0):
                                            am = am | (Int32(1) << k_s)
                                        else:
                                            am = am & (Int32(-1) ^ (Int32(1) << k_s))
                                s = s + Int64(1)
                            _st_sh_s32(s_m, am)
                        cute.arch.sync_warp()
                        act_mask = cute.arch.make_warp_uniform(_ld_sh_s32(s_m))

                    if waited == Int32(0):
                        cute.arch.griddepcontrol_wait()
                        waited = Int32(1)

                    col_base = Int32(0)
                    if const_expr(self.leaves_per_rank == 1):
                        if act_mask != Int32(0):
                            while col_base < hidden:
                                col = col_base + lane_id * Int32(8)
                                col_valid = col < hidden
                                c_byte = Int64(col) * Int64(2)
                                yc = y_src_ptr + c_byte
                                t0, t1, t2, t3 = zero_f, zero_f, zero_f, zero_f
                                t4, t5, t6, t7 = zero_f, zero_f, zero_f, zero_f
                                if (act_mask & Int32(0x33)) != Int32(0):
                                    t0, t1, t2, t3, t4, t5, t6, t7 = _quad_smem_lpr1(
                                        yc, s_r, s_w, 0, 4, 1, 5, row_bytes, col_valid
                                    )
                                if (act_mask & Int32(0xCC)) != Int32(0):
                                    r2 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(8)))
                                    r6 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(24)))
                                    r3 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(12)))
                                    r7 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(28)))
                                    w2 = _ld_sh_f32(s_w + Uint32(8))
                                    w6 = _ld_sh_f32(s_w + Uint32(24))
                                    w3 = _ld_sh_f32(s_w + Uint32(12))
                                    w7 = _ld_sh_f32(s_w + Uint32(28))
                                    a0, a1, a2, a3 = zero_u, zero_u, zero_u, zero_u
                                    b0, b1, b2, b3 = zero_u, zero_u, zero_u, zero_u
                                    c0, c1, c2, c3 = zero_u, zero_u, zero_u, zero_u
                                    d0, d1, d2, d3 = zero_u, zero_u, zero_u, zero_u
                                    if col_valid and (r2 >= Int32(0)):
                                        a0, a1, a2, a3 = _ld_cs_v4_u32(yc + Int64(r2) * row_bytes)
                                    if col_valid and (r6 >= Int32(0)):
                                        b0, b1, b2, b3 = _ld_cs_v4_u32(yc + Int64(r6) * row_bytes)
                                    if col_valid and (r3 >= Int32(0)):
                                        c0, c1, c2, c3 = _ld_cs_v4_u32(yc + Int64(r3) * row_bytes)
                                    if col_valid and (r7 >= Int32(0)):
                                        d0, d1, d2, d3 = _ld_cs_v4_u32(yc + Int64(r7) * row_bytes)
                                    # Strictly left-associative: add (p2 + p6) FIRST, then (p3 + p7) SECOND.
                                    if (r2 >= Int32(0)) or (r6 >= Int32(0)):
                                        p0, p1, p2, p3 = zero_f, zero_f, zero_f, zero_f
                                        p4, p5, p6, p7 = zero_f, zero_f, zero_f, zero_f
                                        if (r2 >= Int32(0)) and (r6 >= Int32(0)):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(
                                                a0, a1, a2, a3, w2, b0, b1, b2, b3, w6
                                            )
                                        elif r2 >= Int32(0):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(a0, a1, a2, a3, w2)
                                        else:
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(b0, b1, b2, b3, w6)
                                        t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(
                                            t0, t1, t2, t3, t4, t5, t6, t7,
                                            p0, p1, p2, p3, p4, p5, p6, p7,
                                        )
                                    if (r3 >= Int32(0)) or (r7 >= Int32(0)):
                                        q0, q1, q2, q3 = zero_f, zero_f, zero_f, zero_f
                                        q4, q5, q6, q7 = zero_f, zero_f, zero_f, zero_f
                                        if (r3 >= Int32(0)) and (r7 >= Int32(0)):
                                            q0, q1, q2, q3, q4, q5, q6, q7 = _pair_wsum_x8(
                                                c0, c1, c2, c3, w3, d0, d1, d2, d3, w7
                                            )
                                        elif r3 >= Int32(0):
                                            q0, q1, q2, q3, q4, q5, q6, q7 = _mul_x8(c0, c1, c2, c3, w3)
                                        else:
                                            q0, q1, q2, q3, q4, q5, q6, q7 = _mul_x8(d0, d1, d2, d3, w7)
                                        t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(
                                            t0, t1, t2, t3, t4, t5, t6, t7,
                                            q0, q1, q2, q3, q4, q5, q6, q7,
                                        )
                                if col_valid:
                                    _st_v4_u32(
                                        out_ptr + u * row_bytes + c_byte,
                                        _pack_bf16x2(_add_rn(t0, zero_f), _add_rn(t1, zero_f)),
                                        _pack_bf16x2(_add_rn(t2, zero_f), _add_rn(t3, zero_f)),
                                        _pack_bf16x2(_add_rn(t4, zero_f), _add_rn(t5, zero_f)),
                                        _pack_bf16x2(_add_rn(t6, zero_f), _add_rn(t7, zero_f)),
                                    )
                                col_base = col_base + Int32(256)
                        else:
                            while col_base < hidden:
                                col = col_base + lane_id * Int32(8)
                                if col < hidden:
                                    _st_v4_u32(
                                        out_ptr + u * row_bytes + Int64(col) * Int64(2),
                                        zero_u,
                                        zero_u,
                                        zero_u,
                                        zero_u,
                                    )
                                col_base = col_base + Int32(256)
                    else:
                        if act_mask != Int32(0):
                            while col_base < hidden:
                                col = col_base + lane_id * Int32(8)
                                col_valid = col < hidden
                                c_byte = Int64(col) * Int64(2)
                                yc = y_src_ptr + c_byte
                                s0_0, s0_1, s0_2, s0_3 = zero_f, zero_f, zero_f, zero_f
                                s0_4, s0_5, s0_6, s0_7 = zero_f, zero_f, zero_f, zero_f
                                s1_0, s1_1, s1_2, s1_3 = zero_f, zero_f, zero_f, zero_f
                                s1_4, s1_5, s1_6, s1_7 = zero_f, zero_f, zero_f, zero_f

                                if (act_mask & Int32(0x33)) != Int32(0):
                                    o0 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(0)))
                                    o4 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(16)))
                                    o1 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(4)))
                                    o5 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(20)))
                                    r0 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(0)))
                                    r4 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(16)))
                                    r1 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(4)))
                                    r5 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(20)))
                                    w0 = _ld_sh_f32(s_w + Uint32(0))
                                    w4 = _ld_sh_f32(s_w + Uint32(16))
                                    w1 = _ld_sh_f32(s_w + Uint32(4))
                                    w5 = _ld_sh_f32(s_w + Uint32(20))
                                    a0, a1, a2, a3 = zero_u, zero_u, zero_u, zero_u
                                    b0, b1, b2, b3 = zero_u, zero_u, zero_u, zero_u
                                    c0, c1, c2, c3 = zero_u, zero_u, zero_u, zero_u
                                    d0, d1, d2, d3 = zero_u, zero_u, zero_u, zero_u
                                    if col_valid and (o0 >= Int32(0)):
                                        a0, a1, a2, a3 = _ld_cs_v4_u32(yc + Int64(r0) * row_bytes)
                                    if col_valid and (o4 >= Int32(0)):
                                        b0, b1, b2, b3 = _ld_cs_v4_u32(yc + Int64(r4) * row_bytes)
                                    if col_valid and (o1 >= Int32(0)):
                                        c0, c1, c2, c3 = _ld_cs_v4_u32(yc + Int64(r1) * row_bytes)
                                    if col_valid and (o5 >= Int32(0)):
                                        d0, d1, d2, d3 = _ld_cs_v4_u32(yc + Int64(r5) * row_bytes)
                                    if (o0 == o4) and (o0 >= Int32(0)):
                                        p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(
                                            a0, a1, a2, a3, w0, b0, b1, b2, b3, w4
                                        )
                                        if o0 == Int32(0):
                                            s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = (
                                                p0, p1, p2, p3, p4, p5, p6, p7
                                            )
                                        else:
                                            s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = (
                                                p0, p1, p2, p3, p4, p5, p6, p7
                                            )
                                    else:
                                        if o0 == Int32(0):
                                            s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _mul_x8(
                                                a0, a1, a2, a3, w0
                                            )
                                        elif o0 == Int32(1):
                                            s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _mul_x8(
                                                a0, a1, a2, a3, w0
                                            )
                                        if o4 == Int32(0):
                                            s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _mul_x8(
                                                b0, b1, b2, b3, w4
                                            )
                                        elif o4 == Int32(1):
                                            s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _mul_x8(
                                                b0, b1, b2, b3, w4
                                            )
                                    if (o1 == o5) and (o1 >= Int32(0)):
                                        p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(
                                            c0, c1, c2, c3, w1, d0, d1, d2, d3, w5
                                        )
                                        if o1 == Int32(0):
                                            s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _add_x8(
                                                s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                        else:
                                            s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _add_x8(
                                                s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                    else:
                                        if o1 == Int32(0):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(c0, c1, c2, c3, w1)
                                            s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _add_x8(
                                                s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                        elif o1 == Int32(1):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(c0, c1, c2, c3, w1)
                                            s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _add_x8(
                                                s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                        if o5 == Int32(0):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(d0, d1, d2, d3, w5)
                                            s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _add_x8(
                                                s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                        elif o5 == Int32(1):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(d0, d1, d2, d3, w5)
                                            s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _add_x8(
                                                s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )

                                if (act_mask & Int32(0xCC)) != Int32(0):
                                    o2 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(8)))
                                    o6 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(24)))
                                    o3 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(12)))
                                    o7 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(28)))
                                    r2 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(8)))
                                    r6 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(24)))
                                    r3 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(12)))
                                    r7 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(28)))
                                    w2 = _ld_sh_f32(s_w + Uint32(8))
                                    w6 = _ld_sh_f32(s_w + Uint32(24))
                                    w3 = _ld_sh_f32(s_w + Uint32(12))
                                    w7 = _ld_sh_f32(s_w + Uint32(28))
                                    a0, a1, a2, a3 = zero_u, zero_u, zero_u, zero_u
                                    b0, b1, b2, b3 = zero_u, zero_u, zero_u, zero_u
                                    c0, c1, c2, c3 = zero_u, zero_u, zero_u, zero_u
                                    d0, d1, d2, d3 = zero_u, zero_u, zero_u, zero_u
                                    if col_valid and (o2 >= Int32(0)):
                                        a0, a1, a2, a3 = _ld_cs_v4_u32(yc + Int64(r2) * row_bytes)
                                    if col_valid and (o6 >= Int32(0)):
                                        b0, b1, b2, b3 = _ld_cs_v4_u32(yc + Int64(r6) * row_bytes)
                                    if col_valid and (o3 >= Int32(0)):
                                        c0, c1, c2, c3 = _ld_cs_v4_u32(yc + Int64(r3) * row_bytes)
                                    if col_valid and (o7 >= Int32(0)):
                                        d0, d1, d2, d3 = _ld_cs_v4_u32(yc + Int64(r7) * row_bytes)
                                    # Strictly left-associative: add pair (2, 6) FIRST, then pair (3, 7) SECOND.
                                    if (o2 == o6) and (o2 >= Int32(0)):
                                        p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(
                                            a0, a1, a2, a3, w2, b0, b1, b2, b3, w6
                                        )
                                        if o2 == Int32(0):
                                            s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _add_x8(
                                                s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                        else:
                                            s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _add_x8(
                                                s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                    else:
                                        if o2 == Int32(0):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(a0, a1, a2, a3, w2)
                                            s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _add_x8(
                                                s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                        elif o2 == Int32(1):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(a0, a1, a2, a3, w2)
                                            s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _add_x8(
                                                s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                        if o6 == Int32(0):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(b0, b1, b2, b3, w6)
                                            s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _add_x8(
                                                s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                        elif o6 == Int32(1):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(b0, b1, b2, b3, w6)
                                            s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _add_x8(
                                                s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                    if (o3 == o7) and (o3 >= Int32(0)):
                                        p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(
                                            c0, c1, c2, c3, w3, d0, d1, d2, d3, w7
                                        )
                                        if o3 == Int32(0):
                                            s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _add_x8(
                                                s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                        else:
                                            s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _add_x8(
                                                s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                    else:
                                        if o3 == Int32(0):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(c0, c1, c2, c3, w3)
                                            s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _add_x8(
                                                s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                        elif o3 == Int32(1):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(c0, c1, c2, c3, w3)
                                            s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _add_x8(
                                                s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                        if o7 == Int32(0):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(d0, d1, d2, d3, w7)
                                            s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _add_x8(
                                                s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )
                                        elif o7 == Int32(1):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(d0, d1, d2, d3, w7)
                                            s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _add_x8(
                                                s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7,
                                                p0, p1, p2, p3, p4, p5, p6, p7,
                                            )

                                if col_valid:
                                    out0 = out_ptr + (u * Int64(2)) * row_bytes + c_byte
                                    _st_v4_u32(
                                        out0,
                                        _pack_bf16x2(_add_rn(s0_0, zero_f), _add_rn(s0_1, zero_f)),
                                        _pack_bf16x2(_add_rn(s0_2, zero_f), _add_rn(s0_3, zero_f)),
                                        _pack_bf16x2(_add_rn(s0_4, zero_f), _add_rn(s0_5, zero_f)),
                                        _pack_bf16x2(_add_rn(s0_6, zero_f), _add_rn(s0_7, zero_f)),
                                    )
                                    _st_v4_u32(
                                        out0 + row_bytes,
                                        _pack_bf16x2(_add_rn(s1_0, zero_f), _add_rn(s1_1, zero_f)),
                                        _pack_bf16x2(_add_rn(s1_2, zero_f), _add_rn(s1_3, zero_f)),
                                        _pack_bf16x2(_add_rn(s1_4, zero_f), _add_rn(s1_5, zero_f)),
                                        _pack_bf16x2(_add_rn(s1_6, zero_f), _add_rn(s1_7, zero_f)),
                                    )
                                col_base = col_base + Int32(256)
                        else:
                            while col_base < hidden:
                                col = col_base + lane_id * Int32(8)
                                if col < hidden:
                                    out0 = out_ptr + (u * Int64(2)) * row_bytes + Int64(col) * Int64(2)
                                    _st_v4_u32(out0, zero_u, zero_u, zero_u, zero_u)
                                    _st_v4_u32(out0 + row_bytes, zero_u, zero_u, zero_u, zero_u)
                                col_base = col_base + Int32(256)
                    u = u + tok_stride
                cute.arch.griddepcontrol_launch_dependents()

        sym_rt = cute.sym_int()
        m_rt = cute.runtime.make_fake_tensor(Int32, (sym_rt,), stride=(1,), assumed_align=4)
        return cute.compile(
            _Sm100EpRemoteLeafReduceK8Kernel(lpr, warps_per_cta),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            m_rt,
            Int64(0),
            Int32(0),
            Int32(0),
            Int32(0),
            make_fake_stream(),
            options=cute_compile_options("--enable-tvm-ffi"),
        )

    compiled = load_or_compile_cute_aot(
        key_parts=("sm100_ep_remote_leaf_reduce_k8_v1", lpr),
        source_files=(
            Path(__file__),
            Path(__file__).resolve().parents[1] / "cute_ptx_math.py",
            Path(__file__).resolve().parents[1] / "cute_ptx_mem.py",
        ),
        compile_options=cute_compile_options("--enable-tvm-ffi"),
        enable_tvm_ffi=True,
        build_fn=_build,
    )

    def _run(
        y_src_ptr: int,
        y_idx_ptr: int,
        meta_ptr: int,
        tb_ptr: int,
        recv_totals: torch.Tensor,
        out_ptr: int,
        hidden: int,
        local_experts: int,
        grid_ctas: int,
    ) -> None:
        compiled(
            int(y_src_ptr),
            int(y_idx_ptr),
            int(meta_ptr),
            int(tb_ptr),
            recv_totals,
            int(out_ptr),
            int(hidden),
            int(local_experts),
            int(grid_ctas),
        )

    return _run


def _get_sm100_ep_remote_leaf_reduce_k8_runner(leaves_per_rank: int) -> Callable[..., None]:
    lpr = int(leaves_per_rank)
    key = ("ep_remote_leaf_reduce_k8", lpr)
    cache = _sm100_ep_cute_cache()
    runner = cache.get(key)
    if runner is not None:
        return runner
    with _SM100_EP_CUTE_LOCK:
        runner = cache.get(key)
        if runner is not None:
            return runner
        runner = _compile_sm100_ep_remote_leaf_reduce_k8_runner(lpr)
        cache[key] = runner
        return runner


_TRITON_NO_PMETA_SENTINEL = object()


_TRITON_MODE_PMETA_ALL = 0


_TRITON_MODE_PMETA_POS = 1


_TRITON_MODE_NOPMETA_ALL = 2


_TRITON_MODE_NOPMETA_POS = 3


def _triton_tail_constexpr_vals(
    kernel: Any,
    n_pos: int,
    kwargs: dict[str, Any],
) -> tuple[Any, ...] | None:
    """Extract trailing tl.constexpr arguments in declaration order for Triton 3.6+/3.8 launchers."""
    arg_names = getattr(kernel, "arg_names", None)
    fn = getattr(kernel, "fn", None)
    sig = None
    if fn is not None:
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            sig = None
    if arg_names is None:
        if sig is None:
            return None
        arg_names = tuple(sig.parameters.keys())
    else:
        arg_names = tuple(arg_names)
    if n_pos > len(arg_names):
        return None
    params = getattr(kernel, "params", None)
    if params is not None:
        if len(params) != len(arg_names):
            return None
        if any(not getattr(p, "is_constexpr", False) for p in params[n_pos:]):
            return None
    else:
        constexprs = getattr(kernel, "constexprs", None)
        if constexprs is not None:
            cset = set(constexprs)
            if any(i not in cset for i in range(n_pos, len(arg_names))):
                return None
    defaults = sig.parameters if sig is not None else {}
    vals: list[Any] = []
    for pname in arg_names[n_pos:]:
        if pname in kwargs:
            vals.append(kwargs[pname])
        elif pname in defaults and defaults[pname].default is not inspect.Parameter.empty:
            vals.append(defaults[pname].default)
        else:
            return None
    return tuple(vals)


def _invoke_triton_run(
    run_fn: Any,
    mode: int,
    gx: int,
    gy: int,
    gz: int,
    s_ptr: int,
    fn_h: Any,
    pmeta: Any,
    args: tuple[Any, ...],
    tail_vals: tuple[Any, ...],
) -> None:
    if mode == _TRITON_MODE_PMETA_ALL:
        run_fn(gx, gy, gz, s_ptr, fn_h, pmeta, None, None, None, *args, *tail_vals)
    elif mode == _TRITON_MODE_PMETA_POS:
        run_fn(gx, gy, gz, s_ptr, fn_h, pmeta, None, None, None, *args)
    elif mode == _TRITON_MODE_NOPMETA_ALL:
        run_fn(gx, gy, gz, s_ptr, fn_h, *args, *tail_vals)
    else:
        run_fn(gx, gy, gz, s_ptr, fn_h, *args)


def _filter_triton_run_modes(
    run_fn: Any,
    raw_modes: tuple[int, ...],
    fn_h: Any,
    pmeta: Any,
    args: tuple[Any, ...],
    tail_vals: tuple[Any, ...],
) -> tuple[int, ...]:
    try:
        sig = inspect.signature(run_fn)
    except (TypeError, ValueError):
        return ()
    valid: list[int] = []
    for mode in raw_modes:
        try:
            if mode == _TRITON_MODE_PMETA_ALL:
                sig.bind(1, 1, 1, 0, fn_h, pmeta, None, None, None, *args, *tail_vals)
            elif mode == _TRITON_MODE_PMETA_POS:
                sig.bind(1, 1, 1, 0, fn_h, pmeta, None, None, None, *args)
            elif mode == _TRITON_MODE_NOPMETA_ALL:
                sig.bind(1, 1, 1, 0, fn_h, *args, *tail_vals)
            else:
                sig.bind(1, 1, 1, 0, fn_h, *args)
        except TypeError:
            continue
        valid.append(mode)
    return tuple(valid)


def _launch_triton_cached(
    kernel: Any,
    cache_key: tuple[Any, ...],
    grid: tuple[int, ...],
    dev: torch.device,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    stream_ptr: int = 0,
) -> None:
    """Invoke a compiled Triton kernel via cached CudaLauncher across Triton <3.6, 3.6, and 3.8."""
    if dev.type == "cuda":
        entry = _TRITON_FAST_LAUNCH_CACHE.get(cache_key)
        if entry is not None and entry[3] is kernel:
            run_fn, fn_h, pmeta, _, tail_vals, mode, candidates = entry
            if run_fn is None:
                kernel[grid](*args, **kwargs)
                return
            gx = grid[0]
            gy = grid[1] if len(grid) > 1 else 1
            gz = grid[2] if len(grid) > 2 else 1
            s_ptr = stream_ptr if stream_ptr else torch.cuda.current_stream(dev).cuda_stream
            if candidates is not None:
                for cand in candidates:
                    try:
                        _invoke_triton_run(run_fn, cand, gx, gy, gz, s_ptr, fn_h, pmeta, args, tail_vals)
                    except TypeError:
                        continue
                    _TRITON_FAST_LAUNCH_CACHE[cache_key] = (run_fn, fn_h, pmeta, kernel, tail_vals, cand, None)
                    return
                _TRITON_FAST_LAUNCH_CACHE[cache_key] = (None, None, None, kernel, (), -1, None)
                kernel[grid](*args, **kwargs)
                return
            if mode == _TRITON_MODE_PMETA_ALL:
                run_fn(gx, gy, gz, s_ptr, fn_h, pmeta, None, None, None, *args, *tail_vals)
            elif mode == _TRITON_MODE_PMETA_POS:
                run_fn(gx, gy, gz, s_ptr, fn_h, pmeta, None, None, None, *args)
            elif mode == _TRITON_MODE_NOPMETA_ALL:
                run_fn(gx, gy, gz, s_ptr, fn_h, *args, *tail_vals)
            else:
                run_fn(gx, gy, gz, s_ptr, fn_h, *args)
            return
    compiled = kernel[grid](*args, **kwargs)
    if dev.type != "cuda" or not hasattr(compiled, "run") or not hasattr(compiled, "function"):
        return
    compiled._init_handles()
    run_fn = compiled.run
    meta = getattr(compiled, "metadata", None)
    if (
        bool(getattr(run_fn, "global_scratch_size", 0))
        or bool(getattr(run_fn, "profile_scratch_size", 0))
        or bool(getattr(compiled, "global_scratch_size", 0))
        or bool(getattr(compiled, "profile_scratch_size", 0))
        or bool(getattr(meta, "global_scratch_size", 0))
        or bool(getattr(meta, "profile_scratch_size", 0))
        or getattr(meta, "launch_enter_hook", None) is not None
        or getattr(compiled, "launch_enter_hook", None) is not None
        or getattr(run_fn, "launch_enter_hook", None) is not None
        or getattr(meta, "launch_exit_hook", None) is not None
    ):
        _TRITON_FAST_LAUNCH_CACHE[cache_key] = (None, None, None, kernel, (), -1, None)
        return
    tail_vals = _triton_tail_constexpr_vals(kernel, len(args), kwargs)
    has_pmeta = hasattr(compiled, "packed_metadata")
    pmeta = compiled.packed_metadata if has_pmeta else _TRITON_NO_PMETA_SENTINEL
    has_pdl = hasattr(run_fn, "launch_pdl")
    if has_pmeta:
        if tail_vals is not None and len(tail_vals) > 0:
            raw_modes = (
                (_TRITON_MODE_PMETA_ALL, _TRITON_MODE_PMETA_POS)
                if has_pdl
                else (_TRITON_MODE_PMETA_POS, _TRITON_MODE_PMETA_ALL)
            )
        else:
            raw_modes = (_TRITON_MODE_PMETA_POS,)
            tail_vals = ()
    else:
        if tail_vals is not None and len(tail_vals) > 0:
            raw_modes = (
                (_TRITON_MODE_NOPMETA_ALL, _TRITON_MODE_NOPMETA_POS)
                if has_pdl
                else (_TRITON_MODE_NOPMETA_POS, _TRITON_MODE_NOPMETA_ALL)
            )
        else:
            raw_modes = (_TRITON_MODE_NOPMETA_POS,)
            tail_vals = ()
    candidates = _filter_triton_run_modes(run_fn, raw_modes, compiled.function, pmeta, args, tail_vals)
    if not candidates:
        _TRITON_FAST_LAUNCH_CACHE[cache_key] = (None, None, None, kernel, (), -1, None)
        return
    _TRITON_FAST_LAUNCH_CACHE[cache_key] = (run_fn, compiled.function, pmeta, kernel, tail_vals, -1, candidates)


_DEDUP_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void dedup_hist_k(
    const int32_t* __restrict__ ids,
    int32_t* __restrict__ tile_tok_counts,
    int32_t* __restrict__ tile_slot_counts,
    int32_t m_tokens,
    int32_t E_local,
    int32_t E_total,
    int32_t K_TOP,
    int32_t EP_SIZE
) {
    constexpr int TPB = 128;
    int tid = threadIdx.x;
    int pid = blockIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int t = pid * TPB + tid;
    int cnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (t < m_tokens) {
        const int32_t* row = ids + (int64_t)t * K_TOP;
        for (int k = 0; k < K_TOP; ++k) {
            int eid = row[k];
            if (eid >= 0 && eid < E_total) {
                cnt[eid / E_local]++;
            }
        }
    }
    __shared__ int s_tok[4][8];
    __shared__ int s_slot[4][8];
    for (int d = 0; d < EP_SIZE; ++d) {
        int vt = (cnt[d] > 0) ? 1 : 0;
        int vs = cnt[d];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            vt += __shfl_down_sync(0xffffffffu, vt, off);
            vs += __shfl_down_sync(0xffffffffu, vs, off);
        }
        if (lane == 0) {
            s_tok[warp][d] = vt;
            s_slot[warp][d] = vs;
        }
    }
    __syncthreads();
    if (warp == 0 && lane < EP_SIZE) {
        int st = s_tok[0][lane] + s_tok[1][lane] + s_tok[2][lane] + s_tok[3][lane];
        int ss = s_slot[0][lane] + s_slot[1][lane] + s_slot[2][lane] + s_slot[3][lane];
        tile_tok_counts[(int64_t)pid * EP_SIZE + lane] = st;
        tile_slot_counts[(int64_t)pid * EP_SIZE + lane] = ss;
    }
}

__global__ void dedup_scan_push_k(
    int32_t* __restrict__ tile_tok_counts,
    int32_t* __restrict__ tile_slot_counts,
    int32_t* __restrict__ s_tok_cnt,
    int32_t* __restrict__ s_slot_cnt,
    int32_t* __restrict__ s_tok_st,
    int32_t* __restrict__ s_slot_st,
    int32_t n_tiles,
    const uint64_t* __restrict__ sig_ptrs_dev,
    int32_t push_epoch,
    int32_t EP_SIZE,
    int32_t MY_RANK,
    int32_t PUSH_META_BASE_OFF
) {
    int lane = threadIdx.x;
    int run_tok = 0;
    int run_slot = 0;
    if (lane < EP_SIZE) {
        for (int t = 0; t < n_tiles; ++t) {
            int64_t idx = (int64_t)t * EP_SIZE + lane;
            int vt = tile_tok_counts[idx];
            tile_tok_counts[idx] = run_tok;
            run_tok += vt;
            int vs = tile_slot_counts[idx];
            tile_slot_counts[idx] = run_slot;
            run_slot += vs;
        }
        s_tok_cnt[lane] = run_tok;
        s_slot_cnt[lane] = run_slot;
    }
    int inc_t = run_tok;
    int inc_s = run_slot;
    #pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
        int nt = __shfl_up_sync(0xffffffffu, inc_t, off);
        int ns = __shfl_up_sync(0xffffffffu, inc_s, off);
        if (lane >= off) {
            inc_t += nt;
            inc_s += ns;
        }
    }
    if (lane < EP_SIZE) {
        s_tok_st[lane] = inc_t - run_tok;
        s_slot_st[lane] = inc_s - run_slot;
    }
    __syncwarp();
    // Broadcast counts via registers and push per-peer in parallel (payload before release epoch).
    int all_t[8], all_s[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        all_t[j] = __shfl_sync(0xffffffffu, run_tok, j);
        all_s[j] = __shfl_sync(0xffffffffu, run_slot, j);
    }
    if (lane < EP_SIZE && lane != MY_RANK) {
        int64_t slot_peer_off = (int64_t)PUSH_META_BASE_OFF + (int64_t)(push_epoch & 3) * 1024 + (int64_t)MY_RANK * 128;
        uint8_t* peer_base = reinterpret_cast<uint8_t*>(sig_ptrs_dev[lane]) + slot_peer_off;
        int32_t* pt = reinterpret_cast<int32_t*>(peer_base + 8);
        int32_t* ps = reinterpret_cast<int32_t*>(peer_base + 40);
        for (int j = 0; j < EP_SIZE; ++j) {
            pt[j] = all_t[j];
            ps[j] = all_s[j];
        }
        *reinterpret_cast<int32_t*>(peer_base + 4) = all_s[lane];
        int32_t dummy = 0;
        asm volatile(
            "atom.release.sys.global.exch.b32 %0, [%1], %2;"
            : "=r"(dummy)
            : "l"(reinterpret_cast<uint64_t>(peer_base)), "r"(push_epoch)
            : "memory"
        );
    }
}

__global__ void dedup_scatter_k(
    const int32_t* __restrict__ ids,
    const float* __restrict__ w_ptr,
    const int32_t* __restrict__ tile_tok_excl,
    const int32_t* __restrict__ tile_slot_excl,
    const int32_t* __restrict__ s_tok_st,
    const int32_t* __restrict__ s_slot_st,
    int32_t* __restrict__ send_tok_ids,
    int32_t* __restrict__ send_slot_meta_i32,
    int32_t* __restrict__ inv_perm,
    int32_t* __restrict__ tok_inv_perm,
    int32_t m_tokens,
    int32_t E_local,
    int32_t E_total,
    int32_t K_TOP,
    int32_t EP_SIZE,
    int32_t HAS_WEIGHT,
    int32_t NEED_BWD_META,
    int32_t STORE_SLOT_K
) {
    constexpr int TPB = 128;
    int tid = threadIdx.x;
    int pid = blockIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int t = pid * TPB + tid;
    bool valid_t = (t < m_tokens);

    int eids[16];
    int dsts[16];
    float ws[16];
    int cnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    if (valid_t) {
        int64_t base = (int64_t)t * K_TOP;
        for (int k = 0; k < K_TOP; ++k) {
            inv_perm[base + k] = -1;
            int eid = ids[base + k];
            eids[k] = eid;
            if (eid >= 0 && eid < E_total) {
                int d = eid / E_local;
                dsts[k] = d;
                cnt[d]++;
                if (HAS_WEIGHT) ws[k] = w_ptr[base + k];
            } else {
                dsts[k] = -1;
            }
        }
        if (NEED_BWD_META) {
            int64_t t_ep = (int64_t)t * EP_SIZE;
            for (int d = 0; d < EP_SIZE; ++d) {
                tok_inv_perm[t_ep + d] = -1;
            }
        }
    }

    __shared__ int s_tok_w[8][4];
    __shared__ int s_slot_w[8][4];
    int inc_t_arr[8];
    int inc_s_arr[8];

    for (int d = 0; d < EP_SIZE; ++d) {
        int inc_t = (cnt[d] > 0) ? 1 : 0;
        int inc_s = cnt[d];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int nt = __shfl_up_sync(0xffffffffu, inc_t, off);
            int ns = __shfl_up_sync(0xffffffffu, inc_s, off);
            if (lane >= off) {
                inc_t += nt;
                inc_s += ns;
            }
        }
        inc_t_arr[d] = inc_t;
        inc_s_arr[d] = inc_s;
        if (lane == 31) {
            s_tok_w[d][warp] = inc_t;
            s_slot_w[d][warp] = inc_s;
        }
    }
    __syncthreads();

    if (!valid_t) return;
    int64_t base = (int64_t)t * K_TOP;
    int64_t t_ep = (int64_t)t * EP_SIZE;
    float* send_slot_meta_f32 = reinterpret_cast<float*>(send_slot_meta_i32);

    for (int d = 0; d < EP_SIZE; ++d) {
        int cd = cnt[d];
        if (cd == 0) continue;
        int wt = 0, ws_off = 0;
        for (int w = 0; w < warp; ++w) {
            wt += s_tok_w[d][w];
            ws_off += s_slot_w[d][w];
        }
        int tok_rel = tile_tok_excl[(int64_t)pid * EP_SIZE + d] + wt + (inc_t_arr[d] - 1);
        int64_t tok_dst = (int64_t)s_tok_st[d] + tok_rel;
        send_tok_ids[tok_dst] = t;
        if (NEED_BWD_META) {
            tok_inv_perm[t_ep + d] = (int32_t)tok_dst;
        }
        int slot_rel_start = tile_slot_excl[(int64_t)pid * EP_SIZE + d] + ws_off + (inc_s_arr[d] - cd);
        int64_t s_base = (int64_t)s_slot_st[d] + slot_rel_start;
        int run_k = 0;
        int d_e_off = d * E_local;
        for (int k = 0; k < K_TOP; ++k) {
            if (dsts[k] == d) {
                int64_t sd = s_base + run_k;
                inv_perm[base + k] = (int32_t)sd;
                send_slot_meta_i32[sd * 4 + 0] = eids[k] - d_e_off;
                send_slot_meta_i32[sd * 4 + 1] = tok_rel;
                if (HAS_WEIGHT) send_slot_meta_f32[sd * 4 + 2] = ws[k];
                if (STORE_SLOT_K) send_slot_meta_i32[sd * 4 + 3] = k;
                run_k++;
            }
        }
    }
}

__global__ void dedup_recv_meta_push_k(
    const uint64_t* __restrict__ sig_ptrs_dev,
    int32_t* __restrict__ meta_out,
    int32_t expected_epoch,
    int32_t MY_RANK,
    int32_t EP_SIZE,
    int32_t TOK_COUNTS_OFF,
    int32_t SLOT_COUNTS_OFF,
    int32_t TOK_STARTS_OFF,
    int32_t SLOT_STARTS_OFF,
    int32_t PUSH_META_BASE_OFF,
    int32_t WRITE_ALL_TOK
) {
    int p = threadIdx.x;
    uint8_t* my_u8 = reinterpret_cast<uint8_t*>(sig_ptrs_dev[MY_RANK]);
    uint8_t* my_slot_base = my_u8 + (int64_t)PUSH_META_BASE_OFF + (int64_t)(expected_epoch & 3) * 1024;
    if (p < EP_SIZE && p != MY_RANK) {
        int32_t* ep_ptr = reinterpret_cast<int32_t*>(my_slot_base + p * 128);
        int32_t v;
        do {
            asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(reinterpret_cast<uint64_t>(ep_ptr)) : "memory");
        } while (v < expected_epoch);
        int32_t dummy = 0;
        asm volatile("atom.acquire.sys.global.add.s32 %0, [%1], 0;" : "=r"(dummy) : "l"(reinterpret_cast<uint64_t>(ep_ptr)) : "memory");
    }
    __syncwarp();

    int32_t s_tok_cnt = 0, s_slot_cnt = 0, s_tok_st = 0, s_slot_st = 0;
    int32_t tc = 0, sc = 0;
    if (p < EP_SIZE) {
        s_tok_cnt = reinterpret_cast<const int32_t*>(my_u8 + TOK_COUNTS_OFF)[p];
        s_slot_cnt = reinterpret_cast<const int32_t*>(my_u8 + SLOT_COUNTS_OFF)[p];
        s_tok_st = reinterpret_cast<const int32_t*>(my_u8 + TOK_STARTS_OFF)[p];
        s_slot_st = reinterpret_cast<const int32_t*>(my_u8 + SLOT_STARTS_OFF)[p];
        if (p == MY_RANK) {
            tc = s_tok_cnt;
            sc = s_slot_cnt;
        } else {
            const uint8_t* peer_entry = my_slot_base + p * 128;
            int32_t tv, sv;
            asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(tv) : "l"(reinterpret_cast<uint64_t>(peer_entry + 8 + MY_RANK * 4)));
            asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(sv) : "l"(reinterpret_cast<uint64_t>(peer_entry + 4)));
            tc = tv;
            sc = sv;
        }
    }
    int inc_t = tc, inc_s = sc;
    #pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
        int nt = __shfl_up_sync(0xffffffffu, inc_t, off);
        int ns = __shfl_up_sync(0xffffffffu, inc_s, off);
        if (p >= off) {
            inc_t += nt;
            inc_s += ns;
        }
    }
    int total_t = __shfl_sync(0xffffffffu, inc_t, EP_SIZE - 1);
    int total_s = __shfl_sync(0xffffffffu, inc_s, EP_SIZE - 1);
    if (p < EP_SIZE) {
        meta_out[0 * EP_SIZE + p] = s_tok_cnt;
        meta_out[1 * EP_SIZE + p] = s_slot_cnt;
        meta_out[2 * EP_SIZE + p] = s_tok_st;
        meta_out[3 * EP_SIZE + p] = s_slot_st;
        meta_out[4 * EP_SIZE + p] = tc;
        meta_out[5 * EP_SIZE + p] = inc_t - tc;
        meta_out[6 * EP_SIZE + p] = sc;
        meta_out[7 * EP_SIZE + p] = inc_s - sc;
    }
    if (p == 0) {
        meta_out[8 * EP_SIZE + 0] = total_t;
        meta_out[8 * EP_SIZE + 1] = total_s;
    }
    if (WRITE_ALL_TOK && p < EP_SIZE) {
        int32_t* out_mat = meta_out + 8 * EP_SIZE + 2;
        int32_t* out_smat = out_mat + EP_SIZE * EP_SIZE;
        for (int q = 0; q < EP_SIZE; ++q) {
            if (q == MY_RANK) {
                out_mat[q * EP_SIZE + p] = s_tok_cnt;
                out_smat[q * EP_SIZE + p] = s_slot_cnt;
            } else {
                const uint8_t* q_base = my_slot_base + q * 128;
                int32_t qt, qs;
                asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(qt) : "l"(reinterpret_cast<uint64_t>(q_base + 8 + p * 4)));
                asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(qs) : "l"(reinterpret_cast<uint64_t>(q_base + 40 + p * 4)));
                out_mat[q * EP_SIZE + p] = qt;
                out_smat[q * EP_SIZE + p] = qs;
            }
        }
    }
}

extern "C" int ep_dedup_dispatch_push_meta(
    uint64_t ids_ptr,
    uint64_t w_ptr,
    uint64_t tile_tok_ptr,
    uint64_t tile_slot_ptr,
    uint64_t s_tok_cnt_ptr,
    uint64_t s_slot_cnt_ptr,
    uint64_t s_tok_st_ptr,
    uint64_t s_slot_st_ptr,
    uint64_t sig_ptrs_dev_ptr,
    uint64_t send_tok_ids_ptr,
    uint64_t send_slot_meta_ptr,
    uint64_t inv_perm_ptr,
    uint64_t tok_inv_perm_ptr,
    uint64_t meta_out_ptr,
    uint64_t h_meta_out_ptr,
    int32_t meta_bytes,
    int32_t m_tokens,
    int32_t n_tiles,
    int32_t E_local,
    int32_t E_total,
    int32_t K_TOP,
    int32_t EP_SIZE,
    int32_t MY_RANK,
    int32_t push_epoch,
    int32_t HAS_WEIGHT,
    int32_t NEED_BWD_META,
    int32_t STORE_SLOT_K,
    int32_t TOK_COUNTS_OFF,
    int32_t SLOT_COUNTS_OFF,
    int32_t TOK_STARTS_OFF,
    int32_t SLOT_STARTS_OFF,
    int32_t PUSH_META_BASE_OFF,
    int32_t WRITE_ALL_TOK,
    uint64_t stream_u64
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_u64);
    dedup_hist_k<<<n_tiles, 128, 0, st>>>(
        reinterpret_cast<const int32_t*>(ids_ptr),
        reinterpret_cast<int32_t*>(tile_tok_ptr),
        reinterpret_cast<int32_t*>(tile_slot_ptr),
        m_tokens, E_local, E_total, K_TOP, EP_SIZE
    );
    dedup_scan_push_k<<<1, 32, 0, st>>>(
        reinterpret_cast<int32_t*>(tile_tok_ptr),
        reinterpret_cast<int32_t*>(tile_slot_ptr),
        reinterpret_cast<int32_t*>(s_tok_cnt_ptr),
        reinterpret_cast<int32_t*>(s_slot_cnt_ptr),
        reinterpret_cast<int32_t*>(s_tok_st_ptr),
        reinterpret_cast<int32_t*>(s_slot_st_ptr),
        n_tiles,
        reinterpret_cast<const uint64_t*>(sig_ptrs_dev_ptr),
        push_epoch, EP_SIZE, MY_RANK, PUSH_META_BASE_OFF
    );
    dedup_scatter_k<<<n_tiles, 128, 0, st>>>(
        reinterpret_cast<const int32_t*>(ids_ptr),
        reinterpret_cast<const float*>(w_ptr),
        reinterpret_cast<const int32_t*>(tile_tok_ptr),
        reinterpret_cast<const int32_t*>(tile_slot_ptr),
        reinterpret_cast<const int32_t*>(s_tok_st_ptr),
        reinterpret_cast<const int32_t*>(s_slot_st_ptr),
        reinterpret_cast<int32_t*>(send_tok_ids_ptr),
        reinterpret_cast<int32_t*>(send_slot_meta_ptr),
        reinterpret_cast<int32_t*>(inv_perm_ptr),
        reinterpret_cast<int32_t*>(tok_inv_perm_ptr),
        m_tokens, E_local, E_total, K_TOP, EP_SIZE,
        HAS_WEIGHT, NEED_BWD_META, STORE_SLOT_K
    );
    dedup_recv_meta_push_k<<<1, 32, 0, st>>>(
        reinterpret_cast<const uint64_t*>(sig_ptrs_dev_ptr),
        reinterpret_cast<int32_t*>(meta_out_ptr),
        push_epoch, MY_RANK, EP_SIZE,
        TOK_COUNTS_OFF, SLOT_COUNTS_OFF, TOK_STARTS_OFF, SLOT_STARTS_OFF,
        PUSH_META_BASE_OFF, WRITE_ALL_TOK
    );
    if (h_meta_out_ptr != 0 && meta_bytes > 0) {
        cudaError_t ce = cudaMemcpyAsync(
            reinterpret_cast<void*>(h_meta_out_ptr),
            reinterpret_cast<const void*>(meta_out_ptr),
            (size_t)meta_bytes,
            cudaMemcpyDeviceToHost,
            st
        );
        if (ce != cudaSuccess) return (int)ce;
    }
    return (int)cudaPeekAtLastError();
}

__global__ void ep_mex_push_wait_k(
    const uint64_t* __restrict__ sig_ptrs,
    volatile uint64_t* __restrict__ host_out,
    int32_t m_val,
    int32_t epoch,
    int32_t my_rank,
    int32_t ep_size,
    int32_t off_bytes
) {
    int p = threadIdx.x;
    if (p < ep_size) {
        int slot = (epoch & 3) * 64;
        uint64_t packed = ((uint64_t)(uint32_t)epoch << 32) | (uint64_t)(uint32_t)m_val;
        uint64_t* dst = reinterpret_cast<uint64_t*>(sig_ptrs[p] + (uint64_t)(off_bytes + slot + (my_rank << 3)));
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(dst), "l"(packed) : "memory");
    }
    if (p < ep_size) {
        int slot = (epoch & 3) * 64;
        uint64_t* src = reinterpret_cast<uint64_t*>(sig_ptrs[my_rank] + (uint64_t)(off_bytes + slot + (p << 3)));
        uint64_t v = 0;
        do {
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(src) : "memory");
        } while ((uint32_t)(v >> 32) < (uint32_t)epoch);
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(host_out + p), "l"(v) : "memory");
    }
}

extern "C" int ep_mex_alloc_host(uint64_t* host_ptr_out, uint64_t* dev_ptr_out) {
    void* hp = nullptr;
    void* dp = nullptr;
    cudaError_t ce = cudaHostAlloc(&hp, 64, cudaHostAllocMapped);
    if (ce != cudaSuccess) return (int)ce;
    ce = cudaHostGetDevicePointer(&dp, hp, 0);
    if (ce != cudaSuccess) {
        cudaFreeHost(hp);
        return (int)ce;
    }
    uint64_t* h64 = reinterpret_cast<uint64_t*>(hp);
    for (int i = 0; i < 8; ++i) h64[i] = 0;
    *host_ptr_out = reinterpret_cast<uint64_t>(hp);
    *dev_ptr_out = reinterpret_cast<uint64_t>(dp);
    return 0;
}

extern "C" void ep_mex_free_host(uint64_t host_ptr) {
    if (host_ptr != 0) {
        cudaFreeHost(reinterpret_cast<void*>(host_ptr));
    }
}

extern "C" int ep_mex_exchange_sync(
    uint64_t sig_ptrs_dev,
    uint64_t host_ptr_u64,
    uint64_t host_dev_u64,
    int32_t m_val,
    int32_t epoch,
    int32_t my_rank,
    int32_t ep_size,
    int32_t off_bytes,
    uint64_t stream_u64,
    int32_t* out_vals
) {
    ep_mex_push_wait_k<<<1, 32, 0, reinterpret_cast<cudaStream_t>(stream_u64)>>>(
        reinterpret_cast<const uint64_t*>(sig_ptrs_dev),
        reinterpret_cast<volatile uint64_t*>(host_dev_u64),
        m_val, epoch, my_rank, ep_size, off_bytes
    );
    cudaError_t ce = cudaPeekAtLastError();
    if (ce != cudaSuccess) return (int)ce;
    volatile uint64_t* h = reinterpret_cast<volatile uint64_t*>(host_ptr_u64);
    uint32_t ep_u = (uint32_t)epoch;
    for (int p = 0; p < ep_size; ++p) {
        uint64_t v = h[p];
        while ((uint32_t)(v >> 32) < ep_u) {
            v = h[p];
        }
        out_vals[p] = (int32_t)(v & 0xFFFFFFFFu);
    }
    return 0;
}
"""


_DEDUP_CUDA_LIB_CACHE: dict[str, Any] = {}


_MEX_CUDA_LIB_CACHE: dict[str, Any] = {}


_SIG_MEX_OFF: int = 14336  # 4 slots * 8 peers * 8B = 256B inside unused tail [14336, 16384)


class _CudaP2pMExchange:
    """Zero-TCP cross-host MNNVL P2P ``m_local`` exchange via mapped pinned host + sig tail."""

    def __init__(
        self,
        ws: _SymmEPWorkspace,
        mex_ex_fn: Any,
        mex_free_fn: Any,
        host_ptr: int,
        dev_ptr: int,
    ) -> None:
        self._ws_ref = weakref.ref(ws)
        self._ex_fn = mex_ex_fn
        self._host_ptr = host_ptr
        self._dev_ptr = dev_ptr
        self._stream = torch.cuda.Stream(device=ws.device, priority=-1)
        self._stream_ptr = int(self._stream.cuda_stream)
        self._sig_ptrs_u64 = int(ws.sig_ptrs_dev.data_ptr())
        self._rank = int(ws.rank)
        self._ep_size = int(ws.ep_size)
        self._epoch = 0
        self._out_arr = (ctypes.c_int32 * 8)()
        self._finalizer = weakref.finalize(self, mex_free_fn, ctypes.c_uint64(host_ptr))

    @classmethod
    def try_create(cls, ws: _SymmEPWorkspace) -> "_CudaP2pMExchange | None":
        local_fns = None
        if getattr(ws.pool, "capacity_bytes", 0) >= _STREAM_PAYLOAD_BYTES + _EP_SIG_BYTES:
            if _get_dedup_cuda_lib(ws.device) is not None:
                maj, mn = torch.cuda.get_device_capability(ws.device)
                local_fns = _MEX_CUDA_LIB_CACHE.get(f"sm_{maj}{mn}")
        hp = ctypes.c_uint64(0)
        dp = ctypes.c_uint64(0)
        local_ok = False
        if local_fns is not None:
            alloc_fn, free_fn, ex_fn = local_fns
            with torch.cuda.device(ws.device):
                if int(alloc_fn(ctypes.byref(hp), ctypes.byref(dp))) == 0 and hp.value != 0:
                    local_ok = True
        all_ok = all(v == 1 for v in ws.shm.exchange(1 if local_ok else 0))
        if not all_ok:
            if local_ok and local_fns is not None:
                with torch.cuda.device(ws.device):
                    local_fns[1](ctypes.c_uint64(hp.value))
            return None
        assert local_fns is not None
        ex = cls(ws, local_fns[2], local_fns[1], int(hp.value), int(dp.value))
        # Verify one symmetric round-trip before activating.
        try:
            with torch.cuda.device(ws.device):
                res = ex.exchange(0)
            ok2 = (len(res) == ws.ep_size and all(v == 0 for v in res))
        except Exception:
            ok2 = False
        if not all(v == 1 for v in ws.shm.exchange(1 if ok2 else 0)):
            return None
        return ex

    def exchange(self, m_local: int) -> tuple[int, ...]:
        self._epoch += 1
        ep = self._epoch
        if ep >= 0x7FFFFFF0:
            ws = self._ws_ref()
            assert ws is not None
            self._stream.synchronize()
            ws.shm.exchange(0)
            off = _STREAM_PAYLOAD_BYTES + _SIG_MEX_OFF
            ws.pool.peer_u8[self._rank][off : off + 256].zero_()
            h_arr = (ctypes.c_uint64 * 8).from_address(self._host_ptr)
            for i in range(8):
                h_arr[i] = 0
            if ws.device.type == "cuda":
                torch.cuda.current_stream(ws.device).synchronize()
            ws.shm.exchange(0)
            self._epoch = 1
            ep = 1
        out_arr = self._out_arr
        rc = self._ex_fn(
            self._sig_ptrs_u64,
            self._host_ptr,
            self._dev_ptr,
            m_local,
            ep,
            self._rank,
            self._ep_size,
            _SIG_MEX_OFF,
            self._stream_ptr,
            out_arr,
        )
        if rc != 0:
            raise RuntimeError(f"ep_mex_exchange_sync CUDA error rc={rc}")
        ep_s = self._ep_size
        if ep_s == 8:
            return (out_arr[0], out_arr[1], out_arr[2], out_arr[3], out_arr[4], out_arr[5], out_arr[6], out_arr[7])
        if ep_s == 4:
            return (out_arr[0], out_arr[1], out_arr[2], out_arr[3])
        return tuple(out_arr[i] for i in range(ep_s))


def _get_dedup_cuda_lib(dev: torch.device) -> Any | None:
    if dev.type != "cuda":
        return None
    maj, mn = torch.cuda.get_device_capability(dev)
    arch = f"sm_{maj}{mn}"
    cached = _DEDUP_CUDA_LIB_CACHE.get(arch)
    if cached is not None:
        return None if cached is False else cached
    try:
        import fcntl, hashlib, shutil, subprocess, uuid
        src_bytes = _DEDUP_CUDA_SRC.encode("utf-8")
        flags = ("-std=c++17", "-O3", f"-arch={arch}", "--shared", "-Xcompiler=-fPIC")
        key = hashlib.sha256(src_bytes + repr(flags).encode("utf-8")).hexdigest()[:24]
        base = Path.home() / ".cache" / "invariant_kernel" / "ep_dedup_cuda" / key
        base.mkdir(parents=True, exist_ok=True)
        so_path = base / f"ep_dedup_{arch}.so"
        if not so_path.exists():
            lock_path = base / ".build.lock"
            with open(lock_path, "a+", encoding="utf-8") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    if not so_path.exists():
                        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
                        if not nvcc or not Path(nvcc).is_file():
                            _DEDUP_CUDA_LIB_CACHE[arch] = False
                            return None
                        cu_path = base / f"ep_dedup_{os.getpid()}_{uuid.uuid4().hex}.cu"
                        tmp_so = base / f"ep_dedup_{os.getpid()}_{uuid.uuid4().hex}.so"
                        try:
                            cu_path.write_bytes(src_bytes)
                            res = subprocess.run([nvcc, *flags, str(cu_path), "-o", str(tmp_so)], capture_output=True, text=True)
                            if res.returncode != 0:
                                _DEDUP_CUDA_LIB_CACHE[arch] = False
                                return None
                            os.replace(tmp_so, so_path)
                        finally:
                            cu_path.unlink(missing_ok=True)
                            tmp_so.unlink(missing_ok=True)
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        lib = ctypes.CDLL(str(so_path))
        fn = lib.ep_dedup_dispatch_push_meta
        fn.argtypes = (
            [ctypes.c_uint64] * 15
            + [ctypes.c_int32] * 18
            + [ctypes.c_uint64]
        )
        fn.restype = ctypes.c_int
        m_alloc = lib.ep_mex_alloc_host
        m_alloc.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
        m_alloc.restype = ctypes.c_int
        m_free = lib.ep_mex_free_host
        m_free.argtypes = [ctypes.c_uint64]
        m_free.restype = None
        m_ex = lib.ep_mex_exchange_sync
        m_ex.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_uint64, ctypes.POINTER(ctypes.c_int32),
        ]
        m_ex.restype = ctypes.c_int
        _MEX_CUDA_LIB_CACHE[arch] = (m_alloc, m_free, m_ex)
        _DEDUP_CUDA_LIB_CACHE[arch] = fn
        return fn
    except Exception:
        _DEDUP_CUDA_LIB_CACHE[arch] = False
        return None


_SIG_PUSH_META_OFF = 10240


_PUSH_META_MAX_EP = 8


_PUSH_META_SLOTS = 4


_PUSH_META_PEER_STRIDE = 128


_PUSH_META_SLOT_STRIDE = _PUSH_META_MAX_EP * _PUSH_META_PEER_STRIDE  # 1024 B


_PUSH_META_TOTAL_BYTES = _PUSH_META_SLOTS * _PUSH_META_SLOT_STRIDE  # 4096 B


_PUSH_META_MAX_EPOCH = 0x7FFFFFF0


_PUSH_META_EPOCHS: dict[int, tuple[Any, int, int]] = {}


def _next_push_meta_epoch(ws: _SymmEPWorkspace, meta_slot: int) -> int:
    pid = id(ws.pool)
    gen = int(getattr(ws, "generation", 0))
    entry = _PUSH_META_EPOCHS.get(pid)
    cur_epoch = 0 if (entry is None or entry[0]() is not ws.pool or entry[1] != gen) else entry[2]
    if cur_epoch >= _PUSH_META_MAX_EPOCH:
        # Drain readers of old epochs before zeroing, then publish zeros before epoch=1.
        ws.pool.barrier(channel=meta_slot)
        off = _STREAM_PAYLOAD_BYTES + _SIG_PUSH_META_OFF
        ws.pool.peer_u8[ws.rank][off : off + _PUSH_META_TOTAL_BYTES].zero_()
        ws.pool.barrier(channel=meta_slot ^ 1)
        cur_epoch = 0
    nxt = cur_epoch + 1
    _PUSH_META_EPOCHS[pid] = (weakref.ref(ws.pool), gen, nxt)
    return nxt


@triton.jit(do_not_specialize=["push_epoch"])
def _ep_stream_zero_meta_push_kernel(
    send_tok_counts_ptr,
    send_slot_counts_ptr,
    send_tok_starts_ptr,
    send_slot_starts_ptr,
    sig_ptrs_dev,
    push_epoch,
    MY_RANK: tl.constexpr,
    EP_SIZE: tl.constexpr,
    EP_POW2: tl.constexpr,
    PUSH_META_BASE_OFF: tl.constexpr,
):
    offs = tl.arange(0, EP_POW2).to(tl.int64)
    mask = offs < EP_SIZE
    z = tl.zeros((EP_POW2,), dtype=tl.int32)
    tl.store(send_tok_counts_ptr + offs, z, mask=mask)
    tl.store(send_slot_counts_ptr + offs, z, mask=mask)
    tl.store(send_tok_starts_ptr + offs, z, mask=mask)
    tl.store(send_slot_starts_ptr + offs, z, mask=mask)

    slot_peer_off = PUSH_META_BASE_OFF + (push_epoch & 3) * 1024 + MY_RANK * 128
    z64 = tl.zeros((), dtype=tl.uint64)
    z32 = tl.zeros((), dtype=tl.int32)
    # Phase 1: push zero payload (tok_counts[0..EP_SIZE-1] + slot_cnt) to every remote peer.
    for peer in tl.static_range(EP_SIZE):
        if peer != MY_RANK:
            peer_base = tl.load(sig_ptrs_dev + peer).to(tl.pointer_type(tl.uint8)) + slot_peer_off
            peer_tok_u64 = (peer_base + 8).to(tl.pointer_type(tl.uint64))
            tl.store(peer_tok_u64 + 0, z64)
            if EP_SIZE > 2:
                tl.store(peer_tok_u64 + 1, z64)
            if EP_SIZE > 4:
                tl.store(peer_tok_u64 + 2, z64)
            if EP_SIZE > 6:
                tl.store(peer_tok_u64 + 3, z64)
            peer_slot_u64 = (peer_base + 40).to(tl.pointer_type(tl.uint64))
            tl.store(peer_slot_u64 + 0, z64)
            if EP_SIZE > 2:
                tl.store(peer_slot_u64 + 1, z64)
            if EP_SIZE > 4:
                tl.store(peer_slot_u64 + 2, z64)
            if EP_SIZE > 6:
                tl.store(peer_slot_u64 + 3, z64)
            tl.store((peer_base + 4).to(tl.pointer_type(tl.int32)), z32)
    # Phase 2: release-store epoch LAST (same thread as Phase 1 for PTX causality).
    for peer in tl.static_range(EP_SIZE):
        if peer != MY_RANK:
            peer_base = tl.load(sig_ptrs_dev + peer).to(tl.pointer_type(tl.uint8)) + slot_peer_off
            tl.atomic_xchg(peer_base.to(tl.pointer_type(tl.int32)), push_epoch, sem="release", scope="sys")


@triton.jit(do_not_specialize=["n_tiles", "push_epoch"])
def _ep_dedup_scan_kernel(
    tile_tok_counts_ptr,
    tile_slot_counts_ptr,
    send_tok_counts_ptr,
    send_slot_counts_ptr,
    send_tok_starts_ptr,
    send_slot_starts_ptr,
    n_tiles,
    sig_ptrs_dev,
    push_epoch,
    ep_size: tl.constexpr,
    EP_POW2: tl.constexpr,
    BLOCK_T: tl.constexpr,
    PUSH_META: tl.constexpr = False,
    MY_RANK: tl.constexpr = 0,
    PUSH_META_BASE_OFF: tl.constexpr = 0,
):
    r_offs = tl.arange(0, EP_POW2).to(tl.int64)
    r_mask = r_offs < ep_size
    t_offs = tl.arange(0, BLOCK_T).to(tl.int64)
    run_tok = tl.zeros([EP_POW2], dtype=tl.int32)
    run_slot = tl.zeros([EP_POW2], dtype=tl.int32)
    for t0 in range(0, n_tiles, BLOCK_T):
        ts = t0 + t_offs
        mask = (ts[:, None] < n_tiles) & r_mask[None, :]
        off = ts[:, None] * ep_size + r_offs[None, :]
        v_tok = tl.load(tile_tok_counts_ptr + off, mask=mask, other=0)
        excl_tok = tl.cumsum(v_tok, axis=0) - v_tok + run_tok[None, :]
        run_tok += tl.sum(v_tok, axis=0)
        tl.store(tile_tok_counts_ptr + off, excl_tok, mask=mask)

        v_slot = tl.load(tile_slot_counts_ptr + off, mask=mask, other=0)
        excl_slot = tl.cumsum(v_slot, axis=0) - v_slot + run_slot[None, :]
        run_slot += tl.sum(v_slot, axis=0)
        tl.store(tile_slot_counts_ptr + off, excl_slot, mask=mask)

    tok_starts = tl.cumsum(run_tok, axis=0) - run_tok
    slot_starts = tl.cumsum(run_slot, axis=0) - run_slot
    tl.store(send_tok_counts_ptr + r_offs, run_tok, mask=r_mask)
    tl.store(send_slot_counts_ptr + r_offs, run_slot, mask=r_mask)
    tl.store(send_tok_starts_ptr + r_offs, tok_starts, mask=r_mask)
    tl.store(send_slot_starts_ptr + r_offs, slot_starts, mask=r_mask)
    if PUSH_META:
        tl.debug_barrier()
        slot_peer_off = PUSH_META_BASE_OFF + (push_epoch & 3) * 1024 + MY_RANK * 128
        # Hoist packed uint64 reads of local send_tok_counts (64B buffer, 8B aligned).
        tok_u64_ptr = send_tok_counts_ptr.to(tl.pointer_type(tl.uint64))
        p0 = tl.load(tok_u64_ptr + 0)
        if ep_size > 2:
            p1 = tl.load(tok_u64_ptr + 1)
        if ep_size > 4:
            p2 = tl.load(tok_u64_ptr + 2)
        if ep_size > 6:
            p3 = tl.load(tok_u64_ptr + 3)
        slot_u64_ptr = send_slot_counts_ptr.to(tl.pointer_type(tl.uint64))
        s0 = tl.load(slot_u64_ptr + 0)
        if ep_size > 2:
            s1 = tl.load(slot_u64_ptr + 1)
        if ep_size > 4:
            s2 = tl.load(slot_u64_ptr + 2)
        if ep_size > 6:
            s3 = tl.load(slot_u64_ptr + 3)
        # Phase 1: push payload (tok_counts[0..ep_size-1] + slot_counts[0..ep_size-1]) to all peers.
        for peer in tl.static_range(ep_size):
            if peer != MY_RANK:
                peer_base = tl.load(sig_ptrs_dev + peer).to(tl.pointer_type(tl.uint8)) + slot_peer_off
                peer_tok_u64 = (peer_base + 8).to(tl.pointer_type(tl.uint64))
                tl.store(peer_tok_u64 + 0, p0)
                if ep_size > 2:
                    tl.store(peer_tok_u64 + 1, p1)
                if ep_size > 4:
                    tl.store(peer_tok_u64 + 2, p2)
                if ep_size > 6:
                    tl.store(peer_tok_u64 + 3, p3)
                peer_slot_u64 = (peer_base + 40).to(tl.pointer_type(tl.uint64))
                tl.store(peer_slot_u64 + 0, s0)
                if ep_size > 2:
                    tl.store(peer_slot_u64 + 1, s1)
                if ep_size > 4:
                    tl.store(peer_slot_u64 + 2, s2)
                if ep_size > 6:
                    tl.store(peer_slot_u64 + 3, s3)
                tl.store(
                    (peer_base + 4).to(tl.pointer_type(tl.int32)),
                    tl.load(send_slot_counts_ptr + peer),
                )
        # Phase 2: release-store epoch LAST (same thread as Phase 1 for PTX causality).
        for peer in tl.static_range(ep_size):
            if peer != MY_RANK:
                peer_base = tl.load(sig_ptrs_dev + peer).to(tl.pointer_type(tl.uint8)) + slot_peer_off
                tl.atomic_xchg(peer_base.to(tl.pointer_type(tl.int32)), push_epoch, sem="release", scope="sys")


@triton.jit(do_not_specialize=["m_tokens"])
def _ep_dedup_scatter_kernel(
    ids_ptr,
    w_ptr,
    tile_tok_excl_ptr,
    tile_slot_excl_ptr,
    send_tok_starts_ptr,
    send_slot_starts_ptr,
    send_tok_ids_ptr,
    send_slot_meta_i32_ptr,
    send_slot_meta_f32_ptr,
    inv_perm_ptr,
    tok_inv_perm_ptr,
    m_tokens,
    E_local: tl.constexpr,
    E_total: tl.constexpr,
    K_TOP: tl.constexpr,
    EP_SIZE: tl.constexpr,
    TOKENS_PER_TILE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    NEED_BWD_META: tl.constexpr,
    STORE_SLOT_K: tl.constexpr = False,
    K_POW2: tl.constexpr = 16,
):
    pid = tl.program_id(0).to(tl.int64)
    t_offs = pid * TOKENS_PER_TILE + tl.arange(0, TOKENS_PER_TILE).to(tl.int64)
    t_mask = t_offs < m_tokens
    base = t_offs * K_TOP

    # Initialize invalid slots to -1 up front so padded (-1) slots stay -1.
    neg1 = tl.full((TOKENS_PER_TILE,), -1, dtype=tl.int32)
    k_offs = tl.arange(0, K_POW2)
    k_mask = t_mask[:, None] & (k_offs[None, :] < K_TOP)
    tl.store(inv_perm_ptr + base[:, None] + k_offs[None, :], -1, mask=k_mask)
    if NEED_BWD_META:
        t_ep_base = t_offs * EP_SIZE
        for d in tl.static_range(EP_SIZE):
            tl.store(tok_inv_perm_ptr + t_ep_base + d, neg1, mask=t_mask)

    # Single coalesced 2D load of routing IDs/weights + rank divisions (replaces 160 scalar loads).
    eids_2d = tl.load(ids_ptr + base[:, None] + k_offs[None, :], mask=k_mask, other=-1)
    valid_2d = k_mask & (eids_2d >= 0) & (eids_2d < E_total)
    dsts_2d = tl.where(valid_2d, eids_2d // E_local, -1)
    if HAS_WEIGHT:
        w_2d = tl.load(w_ptr + base[:, None] + k_offs[None, :], mask=valid_2d, other=0.0).to(tl.float32)

    for d in tl.static_range(EP_SIZE):
        hit_2d = dsts_2d == d
        hit_i32 = hit_2d.to(tl.int32)
        cnt_d = tl.sum(hit_i32, axis=1)
        has_d = cnt_d > 0
        tok_tile_base = tl.load(tile_tok_excl_ptr + pid * EP_SIZE + d)
        tok_rank_start = tl.load(send_tok_starts_ptr + d)
        tok_rel = tok_tile_base + tl.cumsum(has_d.to(tl.int32), axis=0) - 1
        tok_dst = (tok_rank_start + tok_rel).to(tl.int64)

        tl.store(send_tok_ids_ptr + tok_dst, t_offs.to(tl.int32), mask=has_d)

        slot_tile_base = tl.load(tile_slot_excl_ptr + pid * EP_SIZE + d)
        slot_rank_start = tl.load(send_slot_starts_ptr + d)
        slot_rel_start = slot_tile_base + tl.cumsum(cnt_d, axis=0) - cnt_d

        if NEED_BWD_META:
            tl.store(tok_inv_perm_ptr + t_offs * EP_SIZE + d, tok_dst.to(tl.int32), mask=has_d)

        run_k_2d = tl.cumsum(hit_i32, axis=1) - 1
        s_dst_2d = (slot_rank_start + slot_rel_start[:, None] + run_k_2d).to(tl.int64)
        tl.store(inv_perm_ptr + base[:, None] + k_offs[None, :], s_dst_2d.to(tl.int32), mask=hit_2d)
        tl.store(send_slot_meta_i32_ptr + s_dst_2d * 4 + 0, (eids_2d - d * E_local).to(tl.int32), mask=hit_2d)
        tl.store(send_slot_meta_i32_ptr + s_dst_2d * 4 + 1, tok_rel[:, None], mask=hit_2d)
        if HAS_WEIGHT:
            tl.store(send_slot_meta_f32_ptr + s_dst_2d * 4 + 2, w_2d, mask=hit_2d)
        if STORE_SLOT_K:
            tl.store(send_slot_meta_i32_ptr + s_dst_2d * 4 + 3, k_offs[None, :].to(tl.int32), mask=hit_2d)


@triton.jit
def _ep_stream_compute_recv_meta_kernel(
    sig_ptrs_dev,
    meta_out_ptr,
    MY_RANK: tl.constexpr,
    EP_SIZE: tl.constexpr,
    EP_POW2: tl.constexpr,
    TOK_COUNTS_OFF: tl.constexpr,
    SLOT_COUNTS_OFF: tl.constexpr,
    TOK_STARTS_OFF: tl.constexpr,
    SLOT_STARTS_OFF: tl.constexpr,
    WRITE_ALL_TOK: tl.constexpr = False,
):
    p_offs = tl.arange(0, EP_POW2).to(tl.int64)
    p_mask = p_offs < EP_SIZE
    peer_u8 = tl.load(sig_ptrs_dev + p_offs, mask=p_mask, other=0).to(tl.pointer_type(tl.uint8))
    my_u8 = tl.load(sig_ptrs_dev + MY_RANK).to(tl.pointer_type(tl.uint8))

    # Copy local send counts/starts out of the ping-pong sig pad in the same launch (0 aten::copy_).
    s_tok_cnt = tl.load((my_u8 + TOK_COUNTS_OFF).to(tl.pointer_type(tl.int32)) + p_offs, mask=p_mask, other=0)
    s_slot_cnt = tl.load((my_u8 + SLOT_COUNTS_OFF).to(tl.pointer_type(tl.int32)) + p_offs, mask=p_mask, other=0)
    s_tok_st = tl.load((my_u8 + TOK_STARTS_OFF).to(tl.pointer_type(tl.int32)) + p_offs, mask=p_mask, other=0)
    s_slot_st = tl.load((my_u8 + SLOT_STARTS_OFF).to(tl.pointer_type(tl.int32)) + p_offs, mask=p_mask, other=0)

    tok_cnts = tl.load(
        (peer_u8 + TOK_COUNTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK,
        mask=p_mask,
        other=0,
    )
    slot_cnts = tl.load(
        (peer_u8 + SLOT_COUNTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK,
        mask=p_mask,
        other=0,
    )
    tok_starts = tl.cumsum(tok_cnts, axis=0) - tok_cnts
    slot_starts = tl.cumsum(slot_cnts, axis=0) - slot_cnts
    n_tok = tl.sum(tok_cnts, axis=0)
    n_slot = tl.sum(slot_cnts, axis=0)

    tl.store(meta_out_ptr + 0 * EP_SIZE + p_offs, s_tok_cnt, mask=p_mask)
    tl.store(meta_out_ptr + 1 * EP_SIZE + p_offs, s_slot_cnt, mask=p_mask)
    tl.store(meta_out_ptr + 2 * EP_SIZE + p_offs, s_tok_st, mask=p_mask)
    tl.store(meta_out_ptr + 3 * EP_SIZE + p_offs, s_slot_st, mask=p_mask)
    tl.store(meta_out_ptr + 4 * EP_SIZE + p_offs, tok_cnts, mask=p_mask)
    tl.store(meta_out_ptr + 5 * EP_SIZE + p_offs, tok_starts, mask=p_mask)
    tl.store(meta_out_ptr + 6 * EP_SIZE + p_offs, slot_cnts, mask=p_mask)
    tl.store(meta_out_ptr + 7 * EP_SIZE + p_offs, slot_starts, mask=p_mask)
    tl.store(meta_out_ptr + 8 * EP_SIZE + 0, n_tok)
    tl.store(meta_out_ptr + 8 * EP_SIZE + 1, n_slot)
    if WRITE_ALL_TOK:
        out_mat = meta_out_ptr + 8 * EP_SIZE + 2
        out_smat = out_mat + EP_SIZE * EP_SIZE
        for q in tl.static_range(EP_SIZE):
            q_u8 = tl.load(sig_ptrs_dev + q).to(tl.pointer_type(tl.uint8))
            q_cnts = tl.load(
                (q_u8 + TOK_COUNTS_OFF).to(tl.pointer_type(tl.int32)) + p_offs,
                mask=p_mask,
                other=0,
            )
            tl.store(out_mat + q * EP_SIZE + p_offs, q_cnts, mask=p_mask)
            q_scnts = tl.load(
                (q_u8 + SLOT_COUNTS_OFF).to(tl.pointer_type(tl.int32)) + p_offs,
                mask=p_mask,
                other=0,
            )
            tl.store(out_smat + q * EP_SIZE + p_offs, q_scnts, mask=p_mask)


@triton.jit(do_not_specialize=["expected_epoch"])
def _ep_stream_compute_recv_meta_push_kernel(
    sig_ptrs_dev,
    meta_out_ptr,
    expected_epoch,
    MY_RANK: tl.constexpr,
    EP_SIZE: tl.constexpr,
    EP_POW2: tl.constexpr,
    TOK_COUNTS_OFF: tl.constexpr,
    SLOT_COUNTS_OFF: tl.constexpr,
    TOK_STARTS_OFF: tl.constexpr,
    SLOT_STARTS_OFF: tl.constexpr,
    PUSH_META_BASE_OFF: tl.constexpr,
    WRITE_ALL_TOK: tl.constexpr = False,
):
    p_offs = tl.arange(0, EP_POW2).to(tl.int64)
    p_mask = p_offs < EP_SIZE
    my_u8 = tl.load(sig_ptrs_dev + MY_RANK).to(tl.pointer_type(tl.uint8))

    # Local send counts/starts are already visible on this stream (0 remote reads).
    s_tok_cnt = tl.load((my_u8 + TOK_COUNTS_OFF).to(tl.pointer_type(tl.int32)) + p_offs, mask=p_mask, other=0)
    s_slot_cnt = tl.load((my_u8 + SLOT_COUNTS_OFF).to(tl.pointer_type(tl.int32)) + p_offs, mask=p_mask, other=0)
    s_tok_st = tl.load((my_u8 + TOK_STARTS_OFF).to(tl.pointer_type(tl.int32)) + p_offs, mask=p_mask, other=0)
    s_slot_st = tl.load((my_u8 + SLOT_STARTS_OFF).to(tl.pointer_type(tl.int32)) + p_offs, mask=p_mask, other=0)

    my_slot_base = my_u8 + PUSH_META_BASE_OFF + (expected_epoch & 3) * 1024
    # Spin on local GPU mailbox until every peer release-stores expected_epoch (no barrier).
    for peer in tl.static_range(EP_SIZE):
        if peer != MY_RANK:
            ep_ptr = (my_slot_base + peer * 128).to(tl.pointer_type(tl.int32))
            while tl.load(ep_ptr, volatile=True) < expected_epoch:
                pass
    tl.debug_barrier()
    for peer in tl.static_range(EP_SIZE):
        if peer != MY_RANK:
            ep_ptr = (my_slot_base + peer * 128).to(tl.pointer_type(tl.int32))
            tl.atomic_add(ep_ptr, 0, sem="acquire", scope="sys")
    tl.debug_barrier()

    peer_entry_base = my_slot_base + p_offs * 128
    self_tok = tl.load((my_u8 + TOK_COUNTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK)
    self_slot = tl.load((my_u8 + SLOT_COUNTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK)
    rem_mask = p_mask & (p_offs != MY_RANK)
    tok_cnts = tl.load(
        (peer_entry_base + 8).to(tl.pointer_type(tl.int32)) + MY_RANK,
        mask=rem_mask,
        other=0,
        volatile=True,
    )
    slot_cnts = tl.load(
        (peer_entry_base + 4).to(tl.pointer_type(tl.int32)),
        mask=rem_mask,
        other=0,
        volatile=True,
    )
    tok_cnts = tl.where(p_offs == MY_RANK, self_tok, tok_cnts)
    slot_cnts = tl.where(p_offs == MY_RANK, self_slot, slot_cnts)

    tok_starts = tl.cumsum(tok_cnts, axis=0) - tok_cnts
    slot_starts = tl.cumsum(slot_cnts, axis=0) - slot_cnts
    n_tok = tl.sum(tok_cnts, axis=0)
    n_slot = tl.sum(slot_cnts, axis=0)

    tl.store(meta_out_ptr + 0 * EP_SIZE + p_offs, s_tok_cnt, mask=p_mask)
    tl.store(meta_out_ptr + 1 * EP_SIZE + p_offs, s_slot_cnt, mask=p_mask)
    tl.store(meta_out_ptr + 2 * EP_SIZE + p_offs, s_tok_st, mask=p_mask)
    tl.store(meta_out_ptr + 3 * EP_SIZE + p_offs, s_slot_st, mask=p_mask)
    tl.store(meta_out_ptr + 4 * EP_SIZE + p_offs, tok_cnts, mask=p_mask)
    tl.store(meta_out_ptr + 5 * EP_SIZE + p_offs, tok_starts, mask=p_mask)
    tl.store(meta_out_ptr + 6 * EP_SIZE + p_offs, slot_cnts, mask=p_mask)
    tl.store(meta_out_ptr + 7 * EP_SIZE + p_offs, slot_starts, mask=p_mask)
    tl.store(meta_out_ptr + 8 * EP_SIZE + 0, n_tok)
    tl.store(meta_out_ptr + 8 * EP_SIZE + 1, n_slot)
    if WRITE_ALL_TOK:
        out_mat = meta_out_ptr + 8 * EP_SIZE + 2
        out_smat = out_mat + EP_SIZE * EP_SIZE
        for q in tl.static_range(EP_SIZE):
            if q == MY_RANK:
                tl.store(out_mat + q * EP_SIZE + p_offs, s_tok_cnt, mask=p_mask)
                tl.store(out_smat + q * EP_SIZE + p_offs, s_slot_cnt, mask=p_mask)
            else:
                q_base = my_slot_base + q * 128
                q_cnts = tl.load(
                    (q_base + 8).to(tl.pointer_type(tl.int32)) + p_offs,
                    mask=p_mask,
                    other=0,
                    volatile=True,
                )
                tl.store(out_mat + q * EP_SIZE + p_offs, q_cnts, mask=p_mask)
                q_scnts = tl.load(
                    (q_base + 40).to(tl.pointer_type(tl.int32)) + p_offs,
                    mask=p_mask,
                    other=0,
                    volatile=True,
                )
                tl.store(out_smat + q * EP_SIZE + p_offs, q_scnts, mask=p_mask)


@triton.jit
def _ep_remote_leaf_reduce_k8_kernel(
    y_src_ptr,
    y_src_idx_ptr,
    recv_meta_i32_ptr,
    recv_meta_f32_ptr,
    tok_bounds_ptr,
    recv_totals_ptr,
    out_leaf_ptr,
    H: tl.constexpr,
    E_LOCAL: tl.constexpr,
    LEAVES_PER_RANK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNMASKED_H: tl.constexpr,
):
    """Exact 0-ULP remote leaf pre-reduction for ``top_k=8`` (strictly left-associative pairwise)."""
    u = tl.program_id(0).to(tl.int64)
    n_recv_tok = tl.load(recv_totals_ptr + 0).to(tl.int64)
    if u >= n_recv_tok:
        return
    s_start = tl.load(tok_bounds_ptr + u * 2 + 0).to(tl.int64)
    s_end = tl.load(tok_bounds_ptr + u * 2 + 1).to(tl.int64)

    experts_per_leaf = E_LOCAL // LEAVES_PER_RANK
    r0 = tl.full((), -1, tl.int64)
    r1 = tl.full((), -1, tl.int64)
    r2 = tl.full((), -1, tl.int64)
    r3 = tl.full((), -1, tl.int64)
    r4 = tl.full((), -1, tl.int64)
    r5 = tl.full((), -1, tl.int64)
    r6 = tl.full((), -1, tl.int64)
    r7 = tl.full((), -1, tl.int64)

    w0 = tl.full((), 0.0, tl.float32)
    w1 = tl.full((), 0.0, tl.float32)
    w2 = tl.full((), 0.0, tl.float32)
    w3 = tl.full((), 0.0, tl.float32)
    w4 = tl.full((), 0.0, tl.float32)
    w5 = tl.full((), 0.0, tl.float32)
    w6 = tl.full((), 0.0, tl.float32)
    w7 = tl.full((), 0.0, tl.float32)

    o0 = tl.full((), -1, tl.int32)
    o1 = tl.full((), -1, tl.int32)
    o2 = tl.full((), -1, tl.int32)
    o3 = tl.full((), -1, tl.int32)
    o4 = tl.full((), -1, tl.int32)
    o5 = tl.full((), -1, tl.int32)
    o6 = tl.full((), -1, tl.int32)
    o7 = tl.full((), -1, tl.int32)

    s = s_start
    while s < s_end:
        row_s = tl.load(y_src_idx_ptr + s).to(tl.int64)
        if row_s >= 0:
            w_s = tl.load(recv_meta_f32_ptr + s * 4 + 2)
            k_s = tl.load(recv_meta_i32_ptr + s * 4 + 3)
            if LEAVES_PER_RANK > 1:
                eid_s = tl.load(recv_meta_i32_ptr + s * 4 + 0)
                lf_s = _ep_leaf_bucket(eid_s, (eid_s >= 0) & (eid_s < E_LOCAL), experts_per_leaf)
            else:
                lf_s = 0
            r0 = tl.where(k_s == 0, row_s, r0)
            w0 = tl.where(k_s == 0, w_s, w0)
            o0 = tl.where(k_s == 0, lf_s, o0)
            r1 = tl.where(k_s == 1, row_s, r1)
            w1 = tl.where(k_s == 1, w_s, w1)
            o1 = tl.where(k_s == 1, lf_s, o1)
            r2 = tl.where(k_s == 2, row_s, r2)
            w2 = tl.where(k_s == 2, w_s, w2)
            o2 = tl.where(k_s == 2, lf_s, o2)
            r3 = tl.where(k_s == 3, row_s, r3)
            w3 = tl.where(k_s == 3, w_s, w3)
            o3 = tl.where(k_s == 3, lf_s, o3)
            r4 = tl.where(k_s == 4, row_s, r4)
            w4 = tl.where(k_s == 4, w_s, w4)
            o4 = tl.where(k_s == 4, lf_s, o4)
            r5 = tl.where(k_s == 5, row_s, r5)
            w5 = tl.where(k_s == 5, w_s, w5)
            o5 = tl.where(k_s == 5, lf_s, o5)
            r6 = tl.where(k_s == 6, row_s, r6)
            w6 = tl.where(k_s == 6, w_s, w6)
            o6 = tl.where(k_s == 6, lf_s, o6)
            r7 = tl.where(k_s == 7, row_s, r7)
            w7 = tl.where(k_s == 7, w_s, w7)
            o7 = tl.where(k_s == 7, lf_s, o7)
        s += 1

    m0 = r0 >= 0
    b0 = tl.where(m0, r0, 0) * H
    m4 = r4 >= 0
    b4 = tl.where(m4, r4, 0) * H
    m1 = r1 >= 0
    b1 = tl.where(m1, r1, 0) * H
    m5 = r5 >= 0
    b5 = tl.where(m5, r5, 0) * H
    m2 = r2 >= 0
    b2 = tl.where(m2, r2, 0) * H
    m6 = r6 >= 0
    b6 = tl.where(m6, r6, 0) * H
    m3 = r3 >= 0
    b3 = tl.where(m3, r3, 0) * H
    m7 = r7 >= 0
    b7 = tl.where(m7, r7, 0) * H

    same_04 = (o0 == o4) & (o0 >= 0)
    same_15 = (o1 == o5) & (o1 >= 0)
    same_26 = (o2 == o6) & (o2 >= 0)
    same_37 = (o3 == o7) & (o3 >= 0)

    zeros = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for h_tile in range(triton.cdiv(H, BLOCK_H)):
        col = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
        col64 = col.to(tl.int64)
        mask = col < H

        if UNMASKED_H:
            x0 = tl.load(y_src_ptr + b0 + col64, mask=m0, other=0.0, eviction_policy="evict_first")
            x4 = tl.load(y_src_ptr + b4 + col64, mask=m4, other=0.0, eviction_policy="evict_first")
            x1 = tl.load(y_src_ptr + b1 + col64, mask=m1, other=0.0, eviction_policy="evict_first")
            x5 = tl.load(y_src_ptr + b5 + col64, mask=m5, other=0.0, eviction_policy="evict_first")
            x2 = tl.load(y_src_ptr + b2 + col64, mask=m2, other=0.0, eviction_policy="evict_first")
            x6 = tl.load(y_src_ptr + b6 + col64, mask=m6, other=0.0, eviction_policy="evict_first")
            x3 = tl.load(y_src_ptr + b3 + col64, mask=m3, other=0.0, eviction_policy="evict_first")
            x7 = tl.load(y_src_ptr + b7 + col64, mask=m7, other=0.0, eviction_policy="evict_first")
        else:
            x0 = tl.load(y_src_ptr + b0 + col64, mask=mask & m0, other=0.0, eviction_policy="evict_first")
            x4 = tl.load(y_src_ptr + b4 + col64, mask=mask & m4, other=0.0, eviction_policy="evict_first")
            x1 = tl.load(y_src_ptr + b1 + col64, mask=mask & m1, other=0.0, eviction_policy="evict_first")
            x5 = tl.load(y_src_ptr + b5 + col64, mask=mask & m5, other=0.0, eviction_policy="evict_first")
            x2 = tl.load(y_src_ptr + b2 + col64, mask=mask & m2, other=0.0, eviction_policy="evict_first")
            x6 = tl.load(y_src_ptr + b6 + col64, mask=mask & m6, other=0.0, eviction_policy="evict_first")
            x3 = tl.load(y_src_ptr + b3 + col64, mask=mask & m3, other=0.0, eviction_policy="evict_first")
            x7 = tl.load(y_src_ptr + b7 + col64, mask=mask & m7, other=0.0, eviction_policy="evict_first")

        if LEAVES_PER_RANK == 1:
            v0 = x0.to(tl.float32) * w0
            v4 = x4.to(tl.float32) * w4
            s0 = v0 + v4
            v1 = x1.to(tl.float32) * w1
            v5 = x5.to(tl.float32) * w5
            s0 = s0 + (v1 + v5)
            v2 = x2.to(tl.float32) * w2
            v6 = x6.to(tl.float32) * w6
            s0 = s0 + (v2 + v6)
            v3 = x3.to(tl.float32) * w3
            v7 = x7.to(tl.float32) * w7
            s0 = s0 + (v3 + v7)
            s_bf16 = tl.where(s0 == 0, 0.0, s0).to(tl.bfloat16)
            out_off = u * H + col64
            if UNMASKED_H:
                tl.store(out_leaf_ptr + out_off, s_bf16)
            else:
                tl.store(out_leaf_ptr + out_off, s_bf16, mask=mask)
        else:
            v0 = x0.to(tl.float32) * w0
            v4 = x4.to(tl.float32) * w4
            s0 = zeros
            s1 = zeros
            if same_04:
                p = v0 + v4
                if o0 == 0:
                    s0 = p
                else:
                    s1 = p
            else:
                if o0 == 0:
                    s0 = v0
                elif o0 == 1:
                    s1 = v0
                if o4 == 0:
                    s0 = v4
                elif o4 == 1:
                    s1 = v4

            v1 = x1.to(tl.float32) * w1
            v5 = x5.to(tl.float32) * w5
            if same_15:
                p = v1 + v5
                if o1 == 0:
                    s0 = s0 + p
                else:
                    s1 = s1 + p
            else:
                if o1 == 0:
                    s0 = s0 + v1
                elif o1 == 1:
                    s1 = s1 + v1
                if o5 == 0:
                    s0 = s0 + v5
                elif o5 == 1:
                    s1 = s1 + v5

            v2 = x2.to(tl.float32) * w2
            v6 = x6.to(tl.float32) * w6
            if same_26:
                p = v2 + v6
                if o2 == 0:
                    s0 = s0 + p
                else:
                    s1 = s1 + p
            else:
                if o2 == 0:
                    s0 = s0 + v2
                elif o2 == 1:
                    s1 = s1 + v2
                if o6 == 0:
                    s0 = s0 + v6
                elif o6 == 1:
                    s1 = s1 + v6

            v3 = x3.to(tl.float32) * w3
            v7 = x7.to(tl.float32) * w7
            if same_37:
                p = v3 + v7
                if o3 == 0:
                    s0 = s0 + p
                else:
                    s1 = s1 + p
            else:
                if o3 == 0:
                    s0 = s0 + v3
                elif o3 == 1:
                    s1 = s1 + v3
                if o7 == 0:
                    s0 = s0 + v7
                elif o7 == 1:
                    s1 = s1 + v7

            out_b0 = tl.where(s0 == 0, 0.0, s0).to(tl.bfloat16)
            out_b1 = tl.where(s1 == 0, 0.0, s1).to(tl.bfloat16)
            out_off0 = (u * 2 + 0) * H + col64
            out_off1 = (u * 2 + 1) * H + col64
            if UNMASKED_H:
                tl.store(out_leaf_ptr + out_off0, out_b0)
                tl.store(out_leaf_ptr + out_off1, out_b1)
            else:
                tl.store(out_leaf_ptr + out_off0, out_b0, mask=mask)
                tl.store(out_leaf_ptr + out_off1, out_b1, mask=mask)


@triton.jit(do_not_specialize=["tok_offset", "m_shared_total", "m_w"])
def _ep_home_leaf_combine_k10_kernel(
    y_leaf_back_ptr,
    tok_inv_perm_ptr,
    shared_leaves_ptr,
    out_ptr,
    tok_offset,
    m_shared_total,
    m_w,
    H: tl.constexpr,
    EP_SIZE: tl.constexpr,
    VIRTUAL_EP: tl.constexpr,
    LEAVES_PER_RANK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    UNMASKED_H: tl.constexpr,
    MULTI_LEAF_OUT: tl.constexpr = False,
):
    """Exact 0-ULP home-rank binary-tree combine over pre-reduced remote leaves + shared_leaves."""
    tok = tl.program_id(0).to(tl.int64)
    if tok >= m_w:
        return
    tok_off64 = tok_offset + tl.zeros((), dtype=tl.int64)
    plane = (m_shared_total + tl.zeros((), dtype=tl.int64)) * H
    base = tok * EP_SIZE

    p0 = tl.load(tok_inv_perm_ptr + base + 0).to(tl.int64)
    p1 = tl.load(tok_inv_perm_ptr + base + 1).to(tl.int64)
    if EP_SIZE >= 4:
        p2 = tl.load(tok_inv_perm_ptr + base + 2).to(tl.int64)
        p3 = tl.load(tok_inv_perm_ptr + base + 3).to(tl.int64)
    else:
        p2 = tl.full((), -1, tl.int64)
        p3 = tl.full((), -1, tl.int64)
    if EP_SIZE >= 8:
        p4 = tl.load(tok_inv_perm_ptr + base + 4).to(tl.int64)
        p5 = tl.load(tok_inv_perm_ptr + base + 5).to(tl.int64)
        p6 = tl.load(tok_inv_perm_ptr + base + 6).to(tl.int64)
        p7 = tl.load(tok_inv_perm_ptr + base + 7).to(tl.int64)
    else:
        p4 = tl.full((), -1, tl.int64)
        p5 = tl.full((), -1, tl.int64)
        p6 = tl.full((), -1, tl.int64)
        p7 = tl.full((), -1, tl.int64)

    z_bf16 = tl.zeros((BLOCK_H,), dtype=tl.bfloat16)
    for h_tile in range(triton.cdiv(H, BLOCK_H)):
        col = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
        col64 = col.to(tl.int64)
        mask = col < H
        sh_row = (tok_off64 + tok) * H + col64

        # Issue all leaf + shared streaming loads up front to overlap HBM latency before reducing.
        if LEAVES_PER_RANK == 1:
            # VIRTUAL_EP == EP_SIZE (EP4 L=4 or EP8 L=8)
            l0 = z_bf16
            if p0 >= 0:
                l0 = (
                    tl.load(y_leaf_back_ptr + p0 * H + col64, eviction_policy="evict_first")
                    if UNMASKED_H
                    else tl.load(y_leaf_back_ptr + p0 * H + col64, mask=mask, other=0.0, eviction_policy="evict_first")
                )
            l1 = z_bf16
            if p1 >= 0:
                l1 = (
                    tl.load(y_leaf_back_ptr + p1 * H + col64, eviction_policy="evict_first")
                    if UNMASKED_H
                    else tl.load(y_leaf_back_ptr + p1 * H + col64, mask=mask, other=0.0, eviction_policy="evict_first")
                )
            l2 = z_bf16
            if p2 >= 0:
                l2 = (
                    tl.load(y_leaf_back_ptr + p2 * H + col64, eviction_policy="evict_first")
                    if UNMASKED_H
                    else tl.load(y_leaf_back_ptr + p2 * H + col64, mask=mask, other=0.0, eviction_policy="evict_first")
                )
            l3 = z_bf16
            if p3 >= 0:
                l3 = (
                    tl.load(y_leaf_back_ptr + p3 * H + col64, eviction_policy="evict_first")
                    if UNMASKED_H
                    else tl.load(y_leaf_back_ptr + p3 * H + col64, mask=mask, other=0.0, eviction_policy="evict_first")
                )
        else:
            # LEAVES_PER_RANK == 2 (EP2 L=4 or EP4 L=8)
            l0 = z_bf16
            l1 = z_bf16
            if p0 >= 0:
                o_a = (p0 * 2 + 0) * H + col64
                o_b = (p0 * 2 + 1) * H + col64
                if UNMASKED_H:
                    l0 = tl.load(y_leaf_back_ptr + o_a, eviction_policy="evict_first")
                    l1 = tl.load(y_leaf_back_ptr + o_b, eviction_policy="evict_first")
                else:
                    l0 = tl.load(y_leaf_back_ptr + o_a, mask=mask, other=0.0, eviction_policy="evict_first")
                    l1 = tl.load(y_leaf_back_ptr + o_b, mask=mask, other=0.0, eviction_policy="evict_first")
            l2 = z_bf16
            l3 = z_bf16
            if p1 >= 0:
                o_a = (p1 * 2 + 0) * H + col64
                o_b = (p1 * 2 + 1) * H + col64
                if UNMASKED_H:
                    l2 = tl.load(y_leaf_back_ptr + o_a, eviction_policy="evict_first")
                    l3 = tl.load(y_leaf_back_ptr + o_b, eviction_policy="evict_first")
                else:
                    l2 = tl.load(y_leaf_back_ptr + o_a, mask=mask, other=0.0, eviction_policy="evict_first")
                    l3 = tl.load(y_leaf_back_ptr + o_b, mask=mask, other=0.0, eviction_policy="evict_first")

        if VIRTUAL_EP == 8:
            if LEAVES_PER_RANK == 1:
                l4 = z_bf16
                if p4 >= 0:
                    l4 = (
                        tl.load(y_leaf_back_ptr + p4 * H + col64, eviction_policy="evict_first")
                        if UNMASKED_H
                        else tl.load(y_leaf_back_ptr + p4 * H + col64, mask=mask, other=0.0, eviction_policy="evict_first")
                    )
                l5 = z_bf16
                if p5 >= 0:
                    l5 = (
                        tl.load(y_leaf_back_ptr + p5 * H + col64, eviction_policy="evict_first")
                        if UNMASKED_H
                        else tl.load(y_leaf_back_ptr + p5 * H + col64, mask=mask, other=0.0, eviction_policy="evict_first")
                    )
                l6 = z_bf16
                if p6 >= 0:
                    l6 = (
                        tl.load(y_leaf_back_ptr + p6 * H + col64, eviction_policy="evict_first")
                        if UNMASKED_H
                        else tl.load(y_leaf_back_ptr + p6 * H + col64, mask=mask, other=0.0, eviction_policy="evict_first")
                    )
                l7 = z_bf16
                if p7 >= 0:
                    l7 = (
                        tl.load(y_leaf_back_ptr + p7 * H + col64, eviction_policy="evict_first")
                        if UNMASKED_H
                        else tl.load(y_leaf_back_ptr + p7 * H + col64, mask=mask, other=0.0, eviction_policy="evict_first")
                    )
            else:
                l4 = z_bf16
                l5 = z_bf16
                if p2 >= 0:
                    o_a = (p2 * 2 + 0) * H + col64
                    o_b = (p2 * 2 + 1) * H + col64
                    if UNMASKED_H:
                        l4 = tl.load(y_leaf_back_ptr + o_a, eviction_policy="evict_first")
                        l5 = tl.load(y_leaf_back_ptr + o_b, eviction_policy="evict_first")
                    else:
                        l4 = tl.load(y_leaf_back_ptr + o_a, mask=mask, other=0.0, eviction_policy="evict_first")
                        l5 = tl.load(y_leaf_back_ptr + o_b, mask=mask, other=0.0, eviction_policy="evict_first")
                l6 = z_bf16
                l7 = z_bf16
                if p3 >= 0:
                    o_a = (p3 * 2 + 0) * H + col64
                    o_b = (p3 * 2 + 1) * H + col64
                    if UNMASKED_H:
                        l6 = tl.load(y_leaf_back_ptr + o_a, eviction_policy="evict_first")
                        l7 = tl.load(y_leaf_back_ptr + o_b, eviction_policy="evict_first")
                    else:
                        l6 = tl.load(y_leaf_back_ptr + o_a, mask=mask, other=0.0, eviction_policy="evict_first")
                        l7 = tl.load(y_leaf_back_ptr + o_b, mask=mask, other=0.0, eviction_policy="evict_first")

        if MULTI_LEAF_OUT:
            # Write each peer's pre-reduced BF16 leaf verbatim to [m_w, EP_SIZE, H] (0-ULP, zero adds).
            out_row = tok * (EP_SIZE * H) + col64
            if UNMASKED_H:
                tl.store(out_ptr + out_row + 0 * H, l0)
                tl.store(out_ptr + out_row + 1 * H, l1)
                if EP_SIZE >= 4:
                    tl.store(out_ptr + out_row + 2 * H, l2)
                    tl.store(out_ptr + out_row + 3 * H, l3)
                if EP_SIZE >= 8:
                    tl.store(out_ptr + out_row + 4 * H, l4)
                    tl.store(out_ptr + out_row + 5 * H, l5)
                    tl.store(out_ptr + out_row + 6 * H, l6)
                    tl.store(out_ptr + out_row + 7 * H, l7)
            else:
                tl.store(out_ptr + out_row + 0 * H, l0, mask=mask)
                tl.store(out_ptr + out_row + 1 * H, l1, mask=mask)
                if EP_SIZE >= 4:
                    tl.store(out_ptr + out_row + 2 * H, l2, mask=mask)
                    tl.store(out_ptr + out_row + 3 * H, l3, mask=mask)
                if EP_SIZE >= 8:
                    tl.store(out_ptr + out_row + 4 * H, l4, mask=mask)
                    tl.store(out_ptr + out_row + 5 * H, l5, mask=mask)
                    tl.store(out_ptr + out_row + 6 * H, l6, mask=mask)
                    tl.store(out_ptr + out_row + 7 * H, l7, mask=mask)
        else:
            if HAS_SHARED:
                if UNMASKED_H:
                    sh0 = tl.load(shared_leaves_ptr + 0 * plane + sh_row, eviction_policy="evict_first")
                    sh1 = tl.load(shared_leaves_ptr + 1 * plane + sh_row, eviction_policy="evict_first")
                    sh2 = tl.load(shared_leaves_ptr + 2 * plane + sh_row, eviction_policy="evict_first")
                    sh3 = tl.load(shared_leaves_ptr + 3 * plane + sh_row, eviction_policy="evict_first")
                else:
                    sh0 = tl.load(shared_leaves_ptr + 0 * plane + sh_row, mask=mask, other=0.0, eviction_policy="evict_first")
                    sh1 = tl.load(shared_leaves_ptr + 1 * plane + sh_row, mask=mask, other=0.0, eviction_policy="evict_first")
                    sh2 = tl.load(shared_leaves_ptr + 2 * plane + sh_row, mask=mask, other=0.0, eviction_policy="evict_first")
                    sh3 = tl.load(shared_leaves_ptr + 3 * plane + sh_row, mask=mask, other=0.0, eviction_policy="evict_first")
                if VIRTUAL_EP == 8:
                    if UNMASKED_H:
                        sh4 = tl.load(shared_leaves_ptr + 4 * plane + sh_row, eviction_policy="evict_first")
                        sh5 = tl.load(shared_leaves_ptr + 5 * plane + sh_row, eviction_policy="evict_first")
                        sh6 = tl.load(shared_leaves_ptr + 6 * plane + sh_row, eviction_policy="evict_first")
                        sh7 = tl.load(shared_leaves_ptr + 7 * plane + sh_row, eviction_policy="evict_first")
                    else:
                        sh4 = tl.load(shared_leaves_ptr + 4 * plane + sh_row, mask=mask, other=0.0, eviction_policy="evict_first")
                        sh5 = tl.load(shared_leaves_ptr + 5 * plane + sh_row, mask=mask, other=0.0, eviction_policy="evict_first")
                        sh6 = tl.load(shared_leaves_ptr + 6 * plane + sh_row, mask=mask, other=0.0, eviction_policy="evict_first")
                        sh7 = tl.load(shared_leaves_ptr + 7 * plane + sh_row, mask=mask, other=0.0, eviction_policy="evict_first")
                l0 = (l0.to(tl.float32) + sh0.to(tl.float32)).to(tl.bfloat16)
                l1 = (l1.to(tl.float32) + sh1.to(tl.float32)).to(tl.bfloat16)
                l2 = (l2.to(tl.float32) + sh2.to(tl.float32)).to(tl.bfloat16)
                l3 = (l3.to(tl.float32) + sh3.to(tl.float32)).to(tl.bfloat16)

            p01 = (l0.to(tl.float32) + l1.to(tl.float32)).to(tl.bfloat16)
            p23 = (l2.to(tl.float32) + l3.to(tl.float32)).to(tl.bfloat16)
            q03 = (p01.to(tl.float32) + p23.to(tl.float32)).to(tl.bfloat16)

            if VIRTUAL_EP == 8:
                if HAS_SHARED:
                    l4 = (l4.to(tl.float32) + sh4.to(tl.float32)).to(tl.bfloat16)
                    l5 = (l5.to(tl.float32) + sh5.to(tl.float32)).to(tl.bfloat16)
                    l6 = (l6.to(tl.float32) + sh6.to(tl.float32)).to(tl.bfloat16)
                    l7 = (l7.to(tl.float32) + sh7.to(tl.float32)).to(tl.bfloat16)
                p45 = (l4.to(tl.float32) + l5.to(tl.float32)).to(tl.bfloat16)
                p67 = (l6.to(tl.float32) + l7.to(tl.float32)).to(tl.bfloat16)
                q47 = (p45.to(tl.float32) + p67.to(tl.float32)).to(tl.bfloat16)
                res = (q03.to(tl.float32) + q47.to(tl.float32)).to(tl.bfloat16)
            else:
                res = q03

            if UNMASKED_H:
                tl.store(out_ptr + tok * H + col64, res)
            else:
                tl.store(out_ptr + tok * H + col64, res, mask=mask)


@triton.jit
def _ep_p2p_combine_k8_ep_tree_kernel(
    ptrs_dev,
    ids_ptr,
    w_ptr,
    inv_perm_ptr,
    my_send_starts_ptr,
    out_ptr,
    num_tokens,
    H: tl.constexpr,
    E_local: tl.constexpr,
    E_total: tl.constexpr,
    MY_RANK: tl.constexpr,
    COMBINE_OFF: tl.constexpr,
    RECV_STARTS_OFF: tl.constexpr,
    BLOCK_H: tl.constexpr,
    VIRTUAL_EP: tl.constexpr = 4,
):
    """Exact 0-ULP Regime-1 single-shot P2P combine for ``top_k=8, ep_tree_leaves in (4, 8)``."""
    token = tl.program_id(0).to(tl.int64)
    if token >= num_tokens:
        return
    h_blk = tl.program_id(1).to(tl.int64)
    col = h_blk * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    mask = col < H
    base = token * 8

    e0 = tl.load(ids_ptr + base + 0)
    e1 = tl.load(ids_ptr + base + 1)
    e2 = tl.load(ids_ptr + base + 2)
    e3 = tl.load(ids_ptr + base + 3)
    e4 = tl.load(ids_ptr + base + 4)
    e5 = tl.load(ids_ptr + base + 5)
    e6 = tl.load(ids_ptr + base + 6)
    e7 = tl.load(ids_ptr + base + 7)

    i0_raw = tl.load(inv_perm_ptr + base + 0).to(tl.int64)
    i1_raw = tl.load(inv_perm_ptr + base + 1).to(tl.int64)
    i2_raw = tl.load(inv_perm_ptr + base + 2).to(tl.int64)
    i3_raw = tl.load(inv_perm_ptr + base + 3).to(tl.int64)
    i4_raw = tl.load(inv_perm_ptr + base + 4).to(tl.int64)
    i5_raw = tl.load(inv_perm_ptr + base + 5).to(tl.int64)
    i6_raw = tl.load(inv_perm_ptr + base + 6).to(tl.int64)
    i7_raw = tl.load(inv_perm_ptr + base + 7).to(tl.int64)

    vld0 = (e0 >= 0) & (e0 < E_total) & (i0_raw >= 0)
    vld1 = (e1 >= 0) & (e1 < E_total) & (i1_raw >= 0)
    vld2 = (e2 >= 0) & (e2 < E_total) & (i2_raw >= 0)
    vld3 = (e3 >= 0) & (e3 < E_total) & (i3_raw >= 0)
    vld4 = (e4 >= 0) & (e4 < E_total) & (i4_raw >= 0)
    vld5 = (e5 >= 0) & (e5 < E_total) & (i5_raw >= 0)
    vld6 = (e6 >= 0) & (e6 < E_total) & (i6_raw >= 0)
    vld7 = (e7 >= 0) & (e7 < E_total) & (i7_raw >= 0)

    e_per_leaf: tl.constexpr = E_total // VIRTUAL_EP
    l0 = _ep_leaf_bucket(e0, vld0, e_per_leaf)
    l1 = _ep_leaf_bucket(e1, vld1, e_per_leaf)
    l2 = _ep_leaf_bucket(e2, vld2, e_per_leaf)
    l3 = _ep_leaf_bucket(e3, vld3, e_per_leaf)
    l4 = _ep_leaf_bucket(e4, vld4, e_per_leaf)
    l5 = _ep_leaf_bucket(e5, vld5, e_per_leaf)
    l6 = _ep_leaf_bucket(e6, vld6, e_per_leaf)
    l7 = _ep_leaf_bucket(e7, vld7, e_per_leaf)

    d0 = tl.where(vld0, e0 // E_local, 0).to(tl.int64)
    d1 = tl.where(vld1, e1 // E_local, 0).to(tl.int64)
    d2 = tl.where(vld2, e2 // E_local, 0).to(tl.int64)
    d3 = tl.where(vld3, e3 // E_local, 0).to(tl.int64)
    d4 = tl.where(vld4, e4 // E_local, 0).to(tl.int64)
    d5 = tl.where(vld5, e5 // E_local, 0).to(tl.int64)
    d6 = tl.where(vld6, e6 // E_local, 0).to(tl.int64)
    d7 = tl.where(vld7, e7 // E_local, 0).to(tl.int64)

    i0 = tl.where(vld0, i0_raw, 0)
    i1 = tl.where(vld1, i1_raw, 0)
    i2 = tl.where(vld2, i2_raw, 0)
    i3 = tl.where(vld3, i3_raw, 0)
    i4 = tl.where(vld4, i4_raw, 0)
    i5 = tl.where(vld5, i5_raw, 0)
    i6 = tl.where(vld6, i6_raw, 0)
    i7 = tl.where(vld7, i7_raw, 0)

    w0 = tl.where(vld0, tl.load(w_ptr + base + 0).to(tl.float32), 0.0)
    w1 = tl.where(vld1, tl.load(w_ptr + base + 1).to(tl.float32), 0.0)
    w2 = tl.where(vld2, tl.load(w_ptr + base + 2).to(tl.float32), 0.0)
    w3 = tl.where(vld3, tl.load(w_ptr + base + 3).to(tl.float32), 0.0)
    w4 = tl.where(vld4, tl.load(w_ptr + base + 4).to(tl.float32), 0.0)
    w5 = tl.where(vld5, tl.load(w_ptr + base + 5).to(tl.float32), 0.0)
    w6 = tl.where(vld6, tl.load(w_ptr + base + 6).to(tl.float32), 0.0)
    w7 = tl.where(vld7, tl.load(w_ptr + base + 7).to(tl.float32), 0.0)

    u0 = tl.load(ptrs_dev + d0).to(tl.pointer_type(tl.uint8))
    u1 = tl.load(ptrs_dev + d1).to(tl.pointer_type(tl.uint8))
    u2 = tl.load(ptrs_dev + d2).to(tl.pointer_type(tl.uint8))
    u3 = tl.load(ptrs_dev + d3).to(tl.pointer_type(tl.uint8))
    u4 = tl.load(ptrs_dev + d4).to(tl.pointer_type(tl.uint8))
    u5 = tl.load(ptrs_dev + d5).to(tl.pointer_type(tl.uint8))
    u6 = tl.load(ptrs_dev + d6).to(tl.pointer_type(tl.uint8))
    u7 = tl.load(ptrs_dev + d7).to(tl.pointer_type(tl.uint8))

    r0 = tl.where(vld0, tl.load((u0 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i0 - tl.load(my_send_starts_ptr + d0).to(tl.int64)), 0) * H
    r1 = tl.where(vld1, tl.load((u1 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i1 - tl.load(my_send_starts_ptr + d1).to(tl.int64)), 0) * H
    r2 = tl.where(vld2, tl.load((u2 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i2 - tl.load(my_send_starts_ptr + d2).to(tl.int64)), 0) * H
    r3 = tl.where(vld3, tl.load((u3 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i3 - tl.load(my_send_starts_ptr + d3).to(tl.int64)), 0) * H
    r4 = tl.where(vld4, tl.load((u4 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i4 - tl.load(my_send_starts_ptr + d4).to(tl.int64)), 0) * H
    r5 = tl.where(vld5, tl.load((u5 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i5 - tl.load(my_send_starts_ptr + d5).to(tl.int64)), 0) * H
    r6 = tl.where(vld6, tl.load((u6 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i6 - tl.load(my_send_starts_ptr + d6).to(tl.int64)), 0) * H
    r7 = tl.where(vld7, tl.load((u7 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i7 - tl.load(my_send_starts_ptr + d7).to(tl.int64)), 0) * H

    ptr0 = (u0 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    ptr1 = (u1 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    ptr2 = (u2 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    ptr3 = (u3 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    ptr4 = (u4 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    ptr5 = (u5 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    ptr6 = (u6 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    ptr7 = (u7 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))

    x0 = tl.load(ptr0 + r0 + col, mask=mask & vld0, other=0.0).to(tl.float32)
    x1 = tl.load(ptr1 + r1 + col, mask=mask & vld1, other=0.0).to(tl.float32)
    x2 = tl.load(ptr2 + r2 + col, mask=mask & vld2, other=0.0).to(tl.float32)
    x3 = tl.load(ptr3 + r3 + col, mask=mask & vld3, other=0.0).to(tl.float32)
    x4 = tl.load(ptr4 + r4 + col, mask=mask & vld4, other=0.0).to(tl.float32)
    x5 = tl.load(ptr5 + r5 + col, mask=mask & vld5, other=0.0).to(tl.float32)
    x6 = tl.load(ptr6 + r6 + col, mask=mask & vld6, other=0.0).to(tl.float32)
    x7 = tl.load(ptr7 + r7 + col, mask=mask & vld7, other=0.0).to(tl.float32)

    p0 = x0 * w0
    p1 = x1 * w1
    p2 = x2 * w2
    p3 = x3 * w3
    p4 = x4 * w4
    p5 = x5 * w5
    p6 = x6 * w6
    p7 = x7 * w7

    z = tl.zeros((BLOCK_H,), dtype=tl.float32)

    t = tl.where(l0 == 0, p0, z) + tl.where(l4 == 0, p4, z)
    t = t + (tl.where(l1 == 0, p1, z) + tl.where(l5 == 0, p5, z))
    t = t + (tl.where(l2 == 0, p2, z) + tl.where(l6 == 0, p6, z))
    t = t + (tl.where(l3 == 0, p3, z) + tl.where(l7 == 0, p7, z))
    b0 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

    t = tl.where(l0 == 1, p0, z) + tl.where(l4 == 1, p4, z)
    t = t + (tl.where(l1 == 1, p1, z) + tl.where(l5 == 1, p5, z))
    t = t + (tl.where(l2 == 1, p2, z) + tl.where(l6 == 1, p6, z))
    t = t + (tl.where(l3 == 1, p3, z) + tl.where(l7 == 1, p7, z))
    b1 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

    p01 = (b0.to(tl.float32) + b1.to(tl.float32)).to(tl.bfloat16)

    t = tl.where(l0 == 2, p0, z) + tl.where(l4 == 2, p4, z)
    t = t + (tl.where(l1 == 2, p1, z) + tl.where(l5 == 2, p5, z))
    t = t + (tl.where(l2 == 2, p2, z) + tl.where(l6 == 2, p6, z))
    t = t + (tl.where(l3 == 2, p3, z) + tl.where(l7 == 2, p7, z))
    b2 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

    t = tl.where(l0 == 3, p0, z) + tl.where(l4 == 3, p4, z)
    t = t + (tl.where(l1 == 3, p1, z) + tl.where(l5 == 3, p5, z))
    t = t + (tl.where(l2 == 3, p2, z) + tl.where(l6 == 3, p6, z))
    t = t + (tl.where(l3 == 3, p3, z) + tl.where(l7 == 3, p7, z))
    b3 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

    p23 = (b2.to(tl.float32) + b3.to(tl.float32)).to(tl.bfloat16)
    res = (p01.to(tl.float32) + p23.to(tl.float32)).to(tl.bfloat16)

    if VIRTUAL_EP == 8:
        t = tl.where(l0 == 4, p0, z) + tl.where(l4 == 4, p4, z)
        t = t + (tl.where(l1 == 4, p1, z) + tl.where(l5 == 4, p5, z))
        t = t + (tl.where(l2 == 4, p2, z) + tl.where(l6 == 4, p6, z))
        t = t + (tl.where(l3 == 4, p3, z) + tl.where(l7 == 4, p7, z))
        b4 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

        t = tl.where(l0 == 5, p0, z) + tl.where(l4 == 5, p4, z)
        t = t + (tl.where(l1 == 5, p1, z) + tl.where(l5 == 5, p5, z))
        t = t + (tl.where(l2 == 5, p2, z) + tl.where(l6 == 5, p6, z))
        t = t + (tl.where(l3 == 5, p3, z) + tl.where(l7 == 5, p7, z))
        b5 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

        t = tl.where(l0 == 6, p0, z) + tl.where(l4 == 6, p4, z)
        t = t + (tl.where(l1 == 6, p1, z) + tl.where(l5 == 6, p5, z))
        t = t + (tl.where(l2 == 6, p2, z) + tl.where(l6 == 6, p6, z))
        t = t + (tl.where(l3 == 6, p3, z) + tl.where(l7 == 6, p7, z))
        b6 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

        t = tl.where(l0 == 7, p0, z) + tl.where(l4 == 7, p4, z)
        t = t + (tl.where(l1 == 7, p1, z) + tl.where(l5 == 7, p5, z))
        t = t + (tl.where(l2 == 7, p2, z) + tl.where(l6 == 7, p6, z))
        t = t + (tl.where(l3 == 7, p3, z) + tl.where(l7 == 7, p7, z))
        b7 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

        p45 = (b4.to(tl.float32) + b5.to(tl.float32)).to(tl.bfloat16)
        p67 = (b6.to(tl.float32) + b7.to(tl.float32)).to(tl.bfloat16)
        q47 = (p45.to(tl.float32) + p67.to(tl.float32)).to(tl.bfloat16)
        res = (res.to(tl.float32) + q47.to(tl.float32)).to(tl.bfloat16)

    tl.store(out_ptr + token * H + col, res.to(out_ptr.dtype.element_ty), mask=mask)


def _launch_p2p_combine(
    ws: _SymmEPWorkspace,
    comb_slot: int,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    inv_perm: torch.Tensor,
    send_starts_i32: torch.Tensor,
    out_buf: torch.Tensor,
    *,
    m_local: int,
    hidden: int,
    top_k: int,
    local_experts: int,
    ep_size: int,
    combine_off: int,
    use_weight: bool,
    ep_tree_leaves: int = 0,
    shared_leaves: torch.Tensor | None = None,
) -> None:
    if m_local == 0:
        return
    slot_ptrs_dev = ws.slot_ptrs_dev[comb_slot]
    e_total = ep_size * local_experts
    if top_k == 8 and ep_tree_leaves > 0 and use_weight:
        k8_block_h = 512 if hidden >= 512 else min(256, max(16, triton.next_power_of_2(hidden)))
        k8_grid = (m_local, triton.cdiv(hidden, k8_block_h))
        _ep_p2p_combine_k8_ep_tree_kernel[k8_grid](
            slot_ptrs_dev,
            topk_ids.view(-1),
            topk_weights.view(-1),
            inv_perm,
            send_starts_i32,
            out_buf,
            m_local,
            H=hidden,
            E_local=local_experts,
            E_total=e_total,
            MY_RANK=ws.rank,
            COMBINE_OFF=combine_off,
            RECV_STARTS_OFF=_META_RECV_STARTS_OFF,
            BLOCK_H=k8_block_h,
            VIRTUAL_EP=ep_tree_leaves,
            num_warps=4,
            enable_fp_fusion=False,
        )
    elif top_k == 8:
        grid_2d = m_local <= 32
        block_h = 512 if grid_2d else min(1024, max(16, triton.next_power_of_2(hidden)))
        grid = (m_local, triton.cdiv(hidden, block_h)) if grid_2d else (m_local,)
        _ep_p2p_combine_k8_kernel[grid](
            slot_ptrs_dev,
            topk_ids.view(-1),
            topk_weights.view(-1),
            inv_perm,
            send_starts_i32,
            out_buf,
            m_local,
            H=hidden,
            E_local=local_experts,
            E_total=e_total,
            MY_RANK=ws.rank,
            COMBINE_OFF=combine_off,
            RECV_STARTS_OFF=_META_RECV_STARTS_OFF,
            BLOCK_H=block_h,
            GRID_2D=grid_2d,
            USE_WEIGHT=use_weight,
            num_warps=4,
            enable_fp_fusion=False,
        )
    elif top_k == 10 and ep_tree_leaves > 0 and use_weight:
        block_h = min(1024, max(16, triton.next_power_of_2(hidden)))
        ep_block_h, ep_warps, unmasked_h = _ep_tree_1d_launch_cfg(m_local, hidden, block_h, ep_tree_leaves)
        _ep_p2p_combine_k10_ep_tree_kernel[(m_local,)](
            slot_ptrs_dev,
            topk_ids.view(-1),
            topk_weights.view(-1),
            inv_perm,
            send_starts_i32,
            out_buf if shared_leaves is None else shared_leaves,
            out_buf,
            m_local,
            H=hidden,
            E_local=local_experts,
            E_total=e_total,
            MY_RANK=ws.rank,
            COMBINE_OFF=combine_off,
            RECV_STARTS_OFF=_META_RECV_STARTS_OFF,
            BLOCK_H=ep_block_h,
            HAS_SHARED=shared_leaves is not None,
            UNMASKED_H=unmasked_h,
            VIRTUAL_EP=ep_tree_leaves,
            num_warps=ep_warps,
            enable_fp_fusion=False,
        )
    elif top_k == 10:
        grid_2d = m_local <= 32
        block_h = 512 if (grid_2d or hidden % 512 == 0) else min(1024, max(16, triton.next_power_of_2(hidden)))
        grid = (m_local, triton.cdiv(hidden, block_h)) if grid_2d else (m_local,)
        _ep_p2p_combine_k10_kernel[grid](
            slot_ptrs_dev,
            topk_ids.view(-1),
            topk_weights.view(-1),
            inv_perm,
            send_starts_i32,
            out_buf,
            m_local,
            H=hidden,
            E_local=local_experts,
            E_total=e_total,
            MY_RANK=ws.rank,
            COMBINE_OFF=combine_off,
            RECV_STARTS_OFF=_META_RECV_STARTS_OFF,
            BLOCK_H=block_h,
            GRID_2D=grid_2d,
            USE_WEIGHT=use_weight,
            num_warps=4 if grid_2d else 2,
            enable_fp_fusion=False,
        )
    else:
        block_h = min(1024, max(16, triton.next_power_of_2(hidden)))
        _ep_p2p_combine_generic_kernel[(m_local, triton.cdiv(hidden, block_h))](
            slot_ptrs_dev,
            topk_ids.view(-1),
            topk_weights.view(-1),
            inv_perm,
            send_starts_i32,
            out_buf,
            m_local,
            H=hidden,
            K_TOP=top_k,
            E_local=local_experts,
            E_total=e_total,
            MY_RANK=ws.rank,
            COMBINE_OFF=combine_off,
            RECV_STARTS_OFF=_META_RECV_STARTS_OFF,
            BLOCK_H=block_h,
            USE_WEIGHT=use_weight,
            num_warps=4,
            enable_fp_fusion=False,
        )


def _stream_wave_plan(
    m_per_rank: tuple[int, ...],
    rank: int,
    top_k: int,
    *,
    valid_slots_per_rank: tuple[int, ...] | None = None,
    max_wave_slots: int | None = None,
) -> list[tuple[int, int, int]]:
    """Return per-wave ``(lo_local, hi_local, m_wave_total)`` deterministically across ranks."""
    m_total = sum(m_per_rank)
    if m_total == 0:
        return []
    total_slots_est = (
        sum(valid_slots_per_rank)
        if valid_slots_per_rank is not None
        else (m_total * top_k)
    )
    cap_slots = _STREAM_WAVE_MAX_SLOTS if max_wave_slots is None else max(1, int(max_wave_slots))
    num_waves = max(1, (max(1, total_slots_est) + cap_slots - 1) // cap_slots)
    waves: list[tuple[int, int, int]] = []
    for w in range(num_waves):
        m_wave_total = 0
        my_lo = 0
        my_hi = 0
        for p, m_p in enumerate(m_per_rank):
            lo_p = (w * m_p) // num_waves
            hi_p = ((w + 1) * m_p) // num_waves
            m_wave_total += hi_p - lo_p
            if p == rank:
                my_lo = lo_p
                my_hi = hi_p
        if m_wave_total > 0:
            waves.append((my_lo, my_hi, m_wave_total))
    return waves


def _stream_dedup_dispatch_wave(
    ws: _SymmEPWorkspace,
    x_w: torch.Tensor,
    wts_w: torch.Tensor,
    ids_w: torch.Tensor,
    *,
    m_wave_total: int,
    local_experts: int,
    need_weights: bool,
    need_bwd_meta: bool,
    is_capturing: bool,
    exact_recv_bounds: bool = False,
    max_send_slots_hint: int | None = None,
    overlap_mode: bool = False,
    meta_ready_ev: torch.cuda.Event | None = None,
    prealloc_bufs: tuple[Any, ...] | None = None,
    store_slot_k: bool = False,
    prequant_fp8: bool = False,
    ce_h_meta_out: torch.Tensor | None = None,
    ce_meta_d2h_ev: torch.cuda.Event | None = None,
    ce_skip_payload: bool = False,
    ce_out_box: list[Any] | None = None,
    ce_slot_meta_box: list[Any] | None = None,
    ce_send_stage_out: torch.Tensor | None = None,
    ce_send_stage_pre_write_fn: Callable[[], None] | None = None,
    ce_quant_max_ctas: int = 0,
    dedup_pool: list[torch.Tensor | None] | None = None,
    stream_ptr: int = 0,
    cur_stream: torch.cuda.Stream | None = None,
    dev_idx: int = -1,
):
    dev = x_w.device
    if dev_idx < 0:
        dev_idx = -1 if dev.index is None else int(dev.index)
    if cur_stream is None and dev.type == "cuda":
        cur_stream = torch.cuda.current_stream(dev)
    s_ptr = stream_ptr if stream_ptr else (cur_stream.cuda_stream if cur_stream is not None else 0)
    ep_size = ws.ep_size
    dedup_mode: tuple[bool, ...] = (
        (bool(need_weights), bool(need_bwd_meta), bool(store_slot_k), bool(prequant_fp8))
        if (store_slot_k or prequant_fp8)
        else (bool(need_weights), bool(need_bwd_meta))
    )
    is_bwdmeta = bool(need_weights or need_bwd_meta)
    cold_sync = (
        ((not ws.cold_fwd_bwdmeta_synced) if is_bwdmeta else (not ws.cold_fwd_synced))
        or (dedup_mode not in ws.cold_dedup_modes)
    )
    m_w, hidden = int(x_w.shape[0]), int(x_w.shape[1])
    top_k = int(ids_w.shape[1])
    e_total = ep_size * local_experts
    ep_pow2 = max(2, triton.next_power_of_2(ep_size))

    meta_slot = ws.next_stream_meta_slot(is_capturing=is_capturing)
    s_tok_cnt = ws.stream_meta_send_tok_counts[meta_slot]
    s_slot_cnt = ws.stream_meta_send_slot_counts[meta_slot]
    s_tok_st = ws.stream_meta_send_tok_starts[meta_slot]
    s_slot_st = ws.stream_meta_send_slot_starts[meta_slot]

    num_slots_w = m_w * top_k
    send_slot_cap = max(
        1,
        min(num_slots_w, int(max_send_slots_hint)) if max_send_slots_hint is not None else num_slots_w,
    )
    max_send_tok = max(1, min(send_slot_cap, m_w * ep_size))
    if dedup_pool is not None:
        t0 = dedup_pool[0]
        if t0 is None or t0.numel() < num_slots_w or t0.device != dev:
            t0 = torch.empty((max(1, num_slots_w),), dtype=torch.int32, device=dev)
            dedup_pool[0] = t0
        inv_perm = t0[:num_slots_w]
        if need_bwd_meta:
            need_ti = m_w * ep_size
            t1 = dedup_pool[1]
            if t1 is None or t1.numel() < need_ti or t1.device != dev:
                t1 = torch.empty((max(1, need_ti),), dtype=torch.int32, device=dev)
                dedup_pool[1] = t1
            tok_inv_perm = t1[:need_ti]
        else:
            tok_inv_perm = ws.dummy_i32
        t2 = dedup_pool[2]
        if t2 is None or t2.numel() < max_send_tok or t2.device != dev:
            t2 = torch.empty((max_send_tok,), dtype=torch.int32, device=dev)
            dedup_pool[2] = t2
        send_tok_ids = t2[:max_send_tok]
    else:
        inv_perm = torch.empty((num_slots_w,), dtype=torch.int32, device=dev)
        tok_inv_perm = (
            torch.empty((m_w * ep_size,), dtype=torch.int32, device=dev)
            if need_bwd_meta else ws.dummy_i32
        )
        send_tok_ids = torch.empty((max_send_tok,), dtype=torch.int32, device=dev)
    send_slot_meta_i32 = (
        prealloc_bufs[2]
        if prealloc_bufs is not None
        else torch.empty((send_slot_cap, 4), dtype=torch.int32, device=dev)
    )

    pool_cap = getattr(ws.pool, "capacity_bytes", 0)
    use_push_meta = (
        not is_capturing
        and 1 < ep_size <= _PUSH_META_MAX_EP
        and ws.pool is not None
        and ws.sig_ptrs_dev is not None
        and type(pool_cap) is int
        and pool_cap >= _STREAM_PAYLOAD_BYTES + _EP_SIG_BYTES
        and not getattr(ws.pool, "unsupported", False)
    )
    push_epoch = _next_push_meta_epoch(ws, meta_slot) if use_push_meta else 0

    write_all_tok = ce_h_meta_out is not None
    meta_len = 8 * ep_size + 2 + (2 * ep_size * ep_size if write_all_tok else 0)
    if dedup_pool is not None:
        t3 = dedup_pool[3]
        if t3 is None or t3.numel() < meta_len or t3.device != dev:
            t3 = torch.empty((meta_len,), dtype=torch.int32, device=dev)
            dedup_pool[3] = t3
        meta_buf = t3[:meta_len]
    else:
        meta_buf = torch.empty((meta_len,), dtype=torch.int32, device=dev)
    meta_base_off = _SIG_STREAM_META_OFF + meta_slot * _STREAM_META_STRIDE
    used_cuda_dedup = False
    if (
        m_w > 0
        and not cold_sync
        and not is_capturing
        and use_push_meta
        and 1 < ep_size <= 8
        and top_k <= 16
        and ids_w.dtype == torch.int32
        and ids_w.is_contiguous()
        and (not need_weights or (wts_w.dtype == torch.float32 and wts_w.is_contiguous()))
    ):
        dedup_fn = _get_dedup_cuda_lib(dev)
        if dedup_fn is not None:
            tpb = 128
            n_tiles = (m_w + tpb - 1) // tpb
            need_tile = 2 * n_tiles * ep_size
            tbuf = ws.dedup_tile_buf[meta_slot]
            if tbuf is None or tbuf.numel() < need_tile or tbuf.device != dev:
                tbuf = torch.empty((need_tile,), dtype=torch.int32, device=dev)
                ws.dedup_tile_buf[meta_slot] = tbuf
            tile_tok_ptr = tbuf.data_ptr()
            tile_slot_ptr = tile_tok_ptr + (n_tiles * ep_size * 4)
            h_meta_ok = (
                ce_h_meta_out is not None
                and ce_h_meta_out.device.type == "cpu"
                and ce_h_meta_out.dtype == torch.int32
                and ce_h_meta_out.is_contiguous()
                and ce_h_meta_out.is_pinned()
                and ce_h_meta_out.numel() == meta_len
            )
            rc_dedup = int(dedup_fn(
                ids_w.data_ptr(),
                wts_w.data_ptr() if need_weights else 0,
                tile_tok_ptr,
                tile_slot_ptr,
                s_tok_cnt.data_ptr(),
                s_slot_cnt.data_ptr(),
                s_tok_st.data_ptr(),
                s_slot_st.data_ptr(),
                ws.sig_ptrs_dev.data_ptr(),
                send_tok_ids.data_ptr(),
                send_slot_meta_i32.data_ptr(),
                inv_perm.data_ptr(),
                tok_inv_perm.data_ptr(),
                meta_buf.data_ptr(),
                (ce_h_meta_out.data_ptr() if h_meta_ok else 0),
                meta_len * 4,
                m_w,
                n_tiles,
                local_experts,
                e_total,
                top_k,
                ep_size,
                ws.rank,
                push_epoch,
                int(bool(need_weights)),
                int(bool(need_bwd_meta)),
                int(bool(store_slot_k)),
                meta_base_off + _SMETA_SEND_TOK_COUNTS,
                meta_base_off + _SMETA_SEND_SLOT_COUNTS,
                meta_base_off + _SMETA_SEND_TOK_STARTS,
                meta_base_off + _SMETA_SEND_SLOT_STARTS,
                _SIG_PUSH_META_OFF,
                int(bool(write_all_tok)),
                int(s_ptr),
            ))
            if rc_dedup != 0:
                raise RuntimeError(f"ep_dedup_dispatch_push_meta CUDA error rc={rc_dedup}")
            if ce_h_meta_out is not None:
                if not h_meta_ok:
                    ce_h_meta_out.copy_(meta_buf, non_blocking=True)
                if ce_meta_d2h_ev is not None:
                    ce_meta_d2h_ev.record(cur_stream if cur_stream is not None else torch.cuda.current_stream(dev))
            used_cuda_dedup = True

    if used_cuda_dedup:
        pass
    elif m_w == 0:
        if use_push_meta:
            _launch_triton_cached(
                _ep_stream_zero_meta_push_kernel,
                ("zero_meta_push", dev_idx, ws.rank, ep_size, ep_pow2),
                (1,),
                dev,
                (s_tok_cnt, s_slot_cnt, s_tok_st, s_slot_st, ws.sig_ptrs_dev, push_epoch),
                dict(
                    MY_RANK=ws.rank,
                    EP_SIZE=ep_size,
                    EP_POW2=ep_pow2,
                    PUSH_META_BASE_OFF=_SIG_PUSH_META_OFF,
                    num_warps=1,
                ),
                stream_ptr=s_ptr,
            )
        else:
            _ep_stream_zero_meta_kernel[(1,)](
                s_tok_cnt, s_slot_cnt, s_tok_st, s_slot_st,
                ep_size=ep_size, EP_POW2=ep_pow2, num_warps=1,
            )
    else:
        tpb = 128
        n_tiles = triton.cdiv(m_w, tpb)
        tile_tok_counts = torch.empty((n_tiles, ep_size), dtype=torch.int32, device=dev)
        tile_slot_counts = torch.empty((n_tiles, ep_size), dtype=torch.int32, device=dev)
        block_t = min(64, max(2, triton.next_power_of_2(n_tiles)))
        ids_flat = ids_w.view(-1)
        wts_flat = wts_w.view(-1)
        ids_al16 = (ids_flat.data_ptr() & 15) == 0
        wts_al16 = (wts_flat.data_ptr() & 15) == 0
        _launch_triton_cached(
            _ep_dedup_hist_kernel,
            ("dedup_hist", dev_idx, local_experts, e_total, top_k, ep_size, tpb, ids_al16),
            (n_tiles,),
            dev,
            (ids_flat, tile_tok_counts, tile_slot_counts, m_w),
            dict(
                E_local=local_experts,
                E_total=e_total,
                K_TOP=top_k,
                EP_SIZE=ep_size,
                TOKENS_PER_TILE=tpb,
                num_warps=4,
            ),
            stream_ptr=s_ptr,
        )
        scan_nw = 1 if (use_push_meta and ep_pow2 <= 8) else 4
        _launch_triton_cached(
            _ep_dedup_scan_kernel,
            (
                "dedup_scan",
                dev_idx,
                ep_size,
                ep_pow2,
                block_t,
                use_push_meta,
                ws.rank if use_push_meta else 0,
                scan_nw,
            ),
            (1,),
            dev,
            (
                tile_tok_counts,
                tile_slot_counts,
                s_tok_cnt,
                s_slot_cnt,
                s_tok_st,
                s_slot_st,
                n_tiles,
                ws.sig_ptrs_dev,
                push_epoch,
            ),
            dict(
                ep_size=ep_size,
                EP_POW2=ep_pow2,
                BLOCK_T=block_t,
                PUSH_META=use_push_meta,
                MY_RANK=(ws.rank if use_push_meta else 0),
                PUSH_META_BASE_OFF=(_SIG_PUSH_META_OFF if use_push_meta else 0),
                num_warps=scan_nw,
            ),
            stream_ptr=s_ptr,
        )
        _launch_triton_cached(
            _ep_dedup_scatter_kernel,
            (
                "dedup_scat",
                dev_idx,
                local_experts,
                e_total,
                top_k,
                ep_size,
                tpb,
                need_weights,
                need_bwd_meta,
                store_slot_k,
                ids_al16,
                wts_al16,
                wts_w.dtype,
            ),
            (n_tiles,),
            dev,
            (
                ids_flat,
                wts_flat,
                tile_tok_counts,
                tile_slot_counts,
                s_tok_st,
                s_slot_st,
                send_tok_ids,
                send_slot_meta_i32.view(-1),
                send_slot_meta_i32.view(torch.float32).view(-1),
                inv_perm,
                tok_inv_perm,
                m_w,
            ),
            dict(
                E_local=local_experts,
                E_total=e_total,
                K_TOP=top_k,
                EP_SIZE=ep_size,
                TOKENS_PER_TILE=tpb,
                HAS_WEIGHT=need_weights,
                NEED_BWD_META=need_bwd_meta,
                STORE_SLOT_K=store_slot_k,
                K_POW2=max(2, triton.next_power_of_2(top_k)),
                num_warps=8,
            ),
            stream_ptr=s_ptr,
        )
        del tile_tok_counts, tile_slot_counts

    if cold_sync and not is_capturing:
        torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P cuModuleLoadData serialize guard
        ws.shm.exchange(0)

    if not used_cuda_dedup:
        # Pack all 8 metadata vectors + recv_totals (+ optional EPxEP tok & slot matrices for CE) in 1 launch.
        if use_push_meta:
            # 1-hop Push-Meta: peers already pushed counts into local 4-slot ring; skip global barrier.
            _launch_triton_cached(
                _ep_stream_compute_recv_meta_push_kernel,
                ("recv_meta_push", dev_idx, ws.rank, ep_size, ep_pow2, meta_slot, write_all_tok),
                (1,),
                dev,
                (ws.sig_ptrs_dev, meta_buf, push_epoch),
                dict(
                    MY_RANK=ws.rank,
                    EP_SIZE=ep_size,
                    EP_POW2=ep_pow2,
                    TOK_COUNTS_OFF=meta_base_off + _SMETA_SEND_TOK_COUNTS,
                    SLOT_COUNTS_OFF=meta_base_off + _SMETA_SEND_SLOT_COUNTS,
                    TOK_STARTS_OFF=meta_base_off + _SMETA_SEND_TOK_STARTS,
                    SLOT_STARTS_OFF=meta_base_off + _SMETA_SEND_SLOT_STARTS,
                    PUSH_META_BASE_OFF=_SIG_PUSH_META_OFF,
                    WRITE_ALL_TOK=write_all_tok,
                    num_warps=1,
                ),
                stream_ptr=s_ptr,
            )
        else:
            # Single metadata visibility barrier (fallback: capture, ep_size > 8, or undersized pool).
            ws.pool.barrier(channel=meta_slot)
            _launch_triton_cached(
                _ep_stream_compute_recv_meta_kernel,
                ("recv_meta", dev_idx, ws.rank, ep_size, ep_pow2, meta_slot, write_all_tok),
                (1,),
                dev,
                (ws.sig_ptrs_dev, meta_buf),
                dict(
                    MY_RANK=ws.rank,
                    EP_SIZE=ep_size,
                    EP_POW2=ep_pow2,
                    TOK_COUNTS_OFF=meta_base_off + _SMETA_SEND_TOK_COUNTS,
                    SLOT_COUNTS_OFF=meta_base_off + _SMETA_SEND_SLOT_COUNTS,
                    TOK_STARTS_OFF=meta_base_off + _SMETA_SEND_TOK_STARTS,
                    SLOT_STARTS_OFF=meta_base_off + _SMETA_SEND_SLOT_STARTS,
                    WRITE_ALL_TOK=write_all_tok,
                    num_warps=1,
                ),
                stream_ptr=s_ptr,
            )
        if ce_h_meta_out is not None:
            ce_h_meta_out.copy_(meta_buf, non_blocking=True)
            if ce_meta_d2h_ev is not None:
                ce_meta_d2h_ev.record(torch.cuda.current_stream(dev))
    send_tok_counts_l = meta_buf[0 * ep_size : 1 * ep_size]
    send_slot_counts_l = meta_buf[1 * ep_size : 2 * ep_size]
    send_tok_starts_l = meta_buf[2 * ep_size : 3 * ep_size]
    send_slot_starts_l = meta_buf[3 * ep_size : 4 * ep_size]
    recv_tok_counts = meta_buf[4 * ep_size : 5 * ep_size]
    recv_tok_starts = meta_buf[5 * ep_size : 6 * ep_size]
    recv_slot_counts = meta_buf[6 * ep_size : 7 * ep_size]
    recv_slot_starts = meta_buf[7 * ep_size : 8 * ep_size]
    recv_totals = meta_buf[8 * ep_size : 8 * ep_size + 2]

    # Exact mathematical upper bounds (or exact node-dedup bounds in multi-node Level-2):
    if exact_recv_bounds and not is_capturing:  # host-sync-ok: exact node-dedup receive bounds for Level-2
        rt_vals = recv_totals.tolist()
        actual_recv_slot = int(rt_vals[1])
        n_recv_tok_buf = max(1, int(rt_vals[0]))
        n_recv_slot_buf = max(1, actual_recv_slot)
    else:
        actual_recv_slot = -1
        n_recv_tok_buf = max(1, m_wave_total)
        n_recv_slot_buf = max(1, m_wave_total * top_k)

    a1_s_cols_fp8 = 0
    row_bytes_fp8 = 0
    row_i32_fp8 = 0
    x_fp8_packed: torch.Tensor | None = None
    fuse_fp8_ce_stage = False
    if prequant_fp8:
        a1_s_cols_fp8, row_bytes_fp8, row_i32_fp8 = _fp8_packed_row_layout(hidden)
        # Only fuse directly into CE send_stage when caller passes a stage buffer (waves >= 1
        # when solo=False); wave 0 SM-P2P still needs row-indexed x_fp8_packed.
        fuse_fp8_ce_stage = bool(
            ce_skip_payload
            and ce_send_stage_out is not None
            and not cold_sync
            and need_bwd_meta
            and is_sm100(dev)
            and 1 <= ep_size <= 8
            and x_w.dtype == torch.bfloat16
            and x_w.is_contiguous()
            and ce_send_stage_out.dtype == torch.uint8
            and ce_send_stage_out.is_contiguous()
            and hidden > 0
            and (hidden % 128 == 0)
            and (row_bytes_fp8 % 32 == 0)
            and tok_inv_perm.dtype == torch.int32
            and tok_inv_perm.is_contiguous()
            and tok_inv_perm.numel() >= m_w * ep_size
            and (
                m_w == 0
                or (
                    x_w.data_ptr() % 32 == 0
                    and ce_send_stage_out.data_ptr() % 16 == 0
                    and tok_inv_perm.data_ptr() % 4 == 0
                )
            )
            and ce_send_stage_out.numel() >= max_send_tok * row_bytes_fp8
        )
        if prealloc_bufs is not None:
            x_uniq, recv_slot_meta_i32 = prealloc_bufs[0], prealloc_bufs[1]
            if m_w > 0 and not fuse_fp8_ce_stage:
                x_fp8_packed = (
                    prealloc_bufs[3]
                    if (len(prealloc_bufs) >= 4 and prealloc_bufs[3] is not None)
                    else torch.empty((m_w, row_bytes_fp8), dtype=torch.uint8, device=dev)
                )
            else:
                x_fp8_packed = ws.dummy_u8
        else:
            x_uniq = torch.empty((n_recv_tok_buf, row_bytes_fp8), dtype=torch.uint8, device=dev)
            recv_slot_meta_i32 = torch.empty((n_recv_slot_buf, 4), dtype=torch.int32, device=dev)
            x_fp8_packed = (
                torch.empty((m_w, row_bytes_fp8), dtype=torch.uint8, device=dev)
                if (m_w > 0 and not fuse_fp8_ce_stage)
                else ws.dummy_u8
            )
    elif prealloc_bufs is not None:
        x_uniq, recv_slot_meta_i32 = prealloc_bufs[0], prealloc_bufs[1]
    else:
        x_uniq = torch.empty((n_recv_tok_buf, hidden), dtype=torch.bfloat16, device=dev)
        recv_slot_meta_i32 = torch.empty((n_recv_slot_buf, 4), dtype=torch.int32, device=dev)

    def _run_local_fp8_quant_pack() -> None:
        if fuse_fp8_ce_stage:
            if m_w > 0:
                assert ce_send_stage_out is not None
                if ce_send_stage_pre_write_fn is not None:
                    ce_send_stage_pre_write_fn()
                if ce_quant_max_ctas > 0:
                    s_cols_qp = max(1, ((hidden >> 7) + 3) >> 2)
                    grid_qp = max(1, min((m_w + 31) // 32, max(1, int(ce_quant_max_ctas) // s_cols_qp)))
                else:
                    grid_qp = max(1, min((m_w + 31) // 32, 65536))
                with torch.cuda.device(dev):
                    _get_sm100_fp8_ep_quant_scatter_ce_runner()(
                        ws.dummy_u8,
                        x_w.data_ptr(),
                        tok_inv_perm.data_ptr(),
                        ce_send_stage_out.data_ptr(),
                        m_w,
                        ep_size,
                        hidden,
                        row_bytes_fp8,
                        grid_qp,
                    )
            return
        assert x_fp8_packed is not None
        use_cute_qpack = (
            is_sm100(dev)
            and x_w.dtype == torch.bfloat16
            and x_w.is_contiguous()
            and x_fp8_packed.dtype == torch.uint8
            and x_fp8_packed.is_contiguous()
            and hidden > 0
            and (hidden % 128 == 0)
            and (row_bytes_fp8 % 32 == 0)
            and (m_w == 0 or (x_w.data_ptr() % 32 == 0 and x_fp8_packed.data_ptr() % 16 == 0))
        )
        if use_cute_qpack:
            if m_w > 0:
                grid_qp = max(1, min((m_w + 7) // 8, 65536))
                with torch.cuda.device(dev):
                    _get_sm100_fp8_ep_quant_pack_local_runner()(
                        ws.dummy_u8,
                        x_w.data_ptr(),
                        x_fp8_packed.data_ptr(),
                        m_w,
                        hidden,
                        row_bytes_fp8,
                        grid_qp,
                    )
            elif cold_sync and not is_capturing:
                # Load-only 0-row launch so m_w==0 ranks finish AOT module load before cold P2P barrier.
                with torch.cuda.device(dev):
                    _get_sm100_fp8_ep_quant_pack_local_runner()(
                        ws.dummy_u8,
                        ws.dummy_u8.data_ptr(),
                        ws.dummy_u8.data_ptr(),
                        0,
                        hidden,
                        row_bytes_fp8,
                        1,
                    )
            return
        bm_q = 16
        if m_w > 0:
            x_al16 = (x_w.data_ptr() & 15) == 0
            _launch_triton_cached(
                _fp8_ep_quant_pack_local_kernel,
                ("fp8_qpack", dev_idx, hidden, row_bytes_fp8, row_i32_fp8, bm_q, x_w.dtype, x_al16),
                (triton.cdiv(m_w, bm_q), a1_s_cols_fp8),
                dev,
                (x_w, x_fp8_packed.view(torch.float8_e4m3fn), x_fp8_packed.view(torch.int32), m_w),
                dict(
                    H=hidden,
                    ROW_BYTES=row_bytes_fp8,
                    ROW_I32=row_i32_fp8,
                    BLOCK_M=bm_q,
                    num_warps=4,
                    enable_fp_fusion=False,
                ),
                stream_ptr=s_ptr,
            )
        elif cold_sync and not is_capturing:
            # Compile-only 0-row launch so m_w==0 ranks finish Triton JIT before cold P2P barrier.
            _fp8_ep_quant_pack_local_kernel[(1, a1_s_cols_fp8)](
                x_w,
                x_uniq.view(torch.float8_e4m3fn),
                x_uniq.view(torch.int32),
                0,
                H=hidden,
                ROW_BYTES=row_bytes_fp8,
                ROW_I32=row_i32_fp8,
                BLOCK_M=bm_q,
                num_warps=4,
                enable_fp_fusion=False,
            )

    if prequant_fp8 and cold_sync:
        _run_local_fp8_quant_pack()

    if cold_sync and not is_capturing:
        torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P cuModuleLoadData serialize guard
        ws.shm.exchange(0)

    # 1. Stream compact 16B/slot metadata (local_eid, tok_rel, weight, slot_k) -> recv_slot_meta_i32 FIRST
    #    so main_stream can overlap _stream_sort_recv_slots concurrently with x_w -> x_uniq P2P!
    #    When ce_slot_meta_box is supplied on warm CE runs, defer to 0-SM CE slot_meta transfer (no p16 convoy).
    if ce_skip_payload and ce_slot_meta_box is not None and not cold_sync:
        ce_slot_meta_box.append(send_slot_meta_i32)
    else:
        _launch_p2p_stream_transfer(
            ws,
            send_slot_meta_i32,
            recv_slot_meta_i32,
            send_slot_counts_l,
            send_slot_starts_l,
            recv_slot_counts,
            recv_slot_starts,
            row_bytes=16,
            src_idx=None,
            overlap_mode=overlap_mode,
        )
        del send_slot_meta_i32
    if meta_ready_ev is not None:
        meta_ready_ev.record(torch.cuda.current_stream(dev))

    # 2. Quantize local tokens once (when prequant_fp8=True and warm) and stream deduplicated rows!
    if prequant_fp8 and not cold_sync:
        _run_local_fp8_quant_pack()
    if ce_skip_payload:
        if ce_out_box is not None:
            packed_ok = bool(fuse_fp8_ce_stage and m_w > 0)
            ce_src_out = ce_send_stage_out if packed_ok else (x_fp8_packed if prequant_fp8 else x_w)
            ce_out_box.append((ce_src_out, packed_ok))
        return (
            x_uniq,
            recv_slot_meta_i32,
            meta_buf,
            recv_totals,
            send_tok_ids,
            send_tok_counts_l,
            send_tok_starts_l,
            send_slot_counts_l,
            send_slot_starts_l,
            recv_tok_counts,
            recv_tok_starts,
            recv_slot_counts,
            recv_slot_starts,
            inv_perm,
            tok_inv_perm,
            n_recv_tok_buf,
            n_recv_slot_buf,
            actual_recv_slot,
        )
    _launch_p2p_stream_transfer(
        ws,
        (x_fp8_packed if prequant_fp8 else x_w),  # type: ignore[arg-type]
        x_uniq,
        send_tok_counts_l,
        send_tok_starts_l,
        recv_tok_counts,
        recv_tok_starts,
        row_bytes=(row_bytes_fp8 if prequant_fp8 else hidden * 2),
        src_idx=send_tok_ids,
        overlap_mode=overlap_mode,
    )
    del x_fp8_packed
    if cold_sync and not is_capturing:
        torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P cuModuleLoadData serialize guard
        ws.shm.exchange(0)
        ws.cold_dedup_modes.add(dedup_mode)
        if is_bwdmeta:
            ws.cold_fwd_bwdmeta_synced = True

    return (
        x_uniq,
        recv_slot_meta_i32,
        meta_buf,
        recv_totals,
        send_tok_ids,
        send_tok_counts_l,
        send_tok_starts_l,
        send_slot_counts_l,
        send_slot_starts_l,
        recv_tok_counts,
        recv_tok_starts,
        recv_slot_counts,
        recv_slot_starts,
        inv_perm,
        tok_inv_perm,
        n_recv_tok_buf,
        n_recv_slot_buf,
        actual_recv_slot,
    )


def _stream_sort_recv_slots_impl(
    recv_slot_meta_i32: torch.Tensor,
    recv_totals: torch.Tensor,
    recv_slot_counts: torch.Tensor,
    recv_slot_starts: torch.Tensor,
    recv_tok_starts: torch.Tensor,
    *,
    n_recv_tok_buf: int,
    n_recv_slot_buf: int,
    local_experts: int,
    ep_size: int,
    store_scores: bool,
    need_tok_bounds: bool = False,
    fp8_align: int = 0,
    fp8_swq_bm: int = 4,
    store_fp8_padded_tok: bool = False,
    m_padded: int = 0,
    sort_pool: list[torch.Tensor | None] | None = None,
    stream_ptr: int = 0,
    dev_idx: int = -1,
):
    dev = recv_slot_meta_i32.device
    if dev_idx < 0:
        dev_idx = -1 if dev.index is None else int(dev.index)
    s_ptr = stream_ptr if stream_ptr else (torch.cuda.current_stream(dev).cuda_stream if dev.type == "cuda" else 0)
    spb = 512 if n_recv_slot_buf >= 32768 else 256
    n_tiles = triton.cdiv(n_recv_slot_buf, spb)
    e_bins = max(4, triton.next_power_of_2(local_experts + 1))
    e_pow2 = max(2, triton.next_power_of_2(local_experts))
    ep_pow2 = max(2, triton.next_power_of_2(ep_size))

    want_fp8 = fp8_align > 0
    want_padded_tok = bool(want_fp8 and store_fp8_padded_tok)
    store_compact_bwd = (not want_fp8) or store_scores
    store_tok_bounds = store_scores or need_tok_bounds or (want_fp8 and not want_padded_tok)

    if sort_pool is not None:
        n_tc = n_tiles * local_experts
        tc_p = sort_pool[0]
        if tc_p is None or tc_p.numel() < n_tc or tc_p.device != dev:
            tc_p = torch.empty((max(1, n_tc),), dtype=torch.int32, device=dev)
            sort_pool[0] = tc_p
        tile_counts = tc_p[:n_tc].view(n_tiles, local_experts)
        n_cu = local_experts + 1
        cu_p = sort_pool[1]
        if cu_p is None or cu_p.numel() < n_cu or cu_p.device != dev:
            cu_p = torch.empty((n_cu,), dtype=torch.int32, device=dev)
            sort_pool[1] = cu_p
        cu = cu_p[:n_cu]
        rows = torch.empty((n_recv_slot_buf,), dtype=torch.int32, device=dev) if store_compact_bwd else cu
        inverse = torch.empty((n_recv_slot_buf,), dtype=torch.int32, device=dev) if store_compact_bwd else cu
        sorted_scores = (
            torch.empty((n_recv_slot_buf,), dtype=torch.float32, device=dev)
            if store_scores else rows
        )
        if store_tok_bounds:
            n_tb = n_recv_tok_buf * 2
            tb_p = sort_pool[2]
            if tb_p is None or tb_p.numel() < n_tb or tb_p.device != dev:
                tb_p = torch.empty((max(2, n_tb),), dtype=torch.int32, device=dev)
                sort_pool[2] = tb_p
            tok_bounds = tb_p[:n_tb].view(n_recv_tok_buf, 2)
        else:
            tok_bounds = rows
        if want_fp8:
            n_fm = 3 * local_experts + 1
            fm_p = sort_pool[3]
            if fm_p is None or fm_p.numel() < n_fm or fm_p.device != dev:
                fm_p = torch.empty((n_fm,), dtype=torch.int32, device=dev)
                sort_pool[3] = fm_p
            fp8_meta = fm_p[:n_fm]
            ip_p = sort_pool[4]
            if ip_p is None or ip_p.numel() < n_recv_slot_buf or ip_p.device != dev:
                ip_p = torch.empty((max(1, n_recv_slot_buf),), dtype=torch.int32, device=dev)
                sort_pool[4] = ip_p
            inv_padded = ip_p[:n_recv_slot_buf]
        else:
            fp8_meta = cu
            inv_padded = cu
        if want_padded_tok:
            pad_rows = m_padded if m_padded > 0 else _fp8_padded_rows_bound(n_recv_slot_buf, local_experts, fp8_align)
            pt_p = sort_pool[5]
            if pt_p is None or pt_p.numel() < pad_rows or pt_p.device != dev:
                pt_p = torch.empty((max(1, pad_rows),), dtype=torch.int32, device=dev)
                sort_pool[5] = pt_p
            padded_tok = pt_p[:pad_rows]
        else:
            padded_tok = cu
    else:
        tile_counts = torch.empty((n_tiles, local_experts), dtype=torch.int32, device=dev)
        cu = torch.empty((local_experts + 1,), dtype=torch.int32, device=dev)
        rows = torch.empty((n_recv_slot_buf,), dtype=torch.int32, device=dev) if store_compact_bwd else cu
        inverse = torch.empty((n_recv_slot_buf,), dtype=torch.int32, device=dev) if store_compact_bwd else cu
        sorted_scores = (
            torch.empty((n_recv_slot_buf,), dtype=torch.float32, device=dev)
            if store_scores else rows
        )
        tok_bounds = (
            torch.empty((n_recv_tok_buf, 2), dtype=torch.int32, device=dev)
            if store_tok_bounds else rows
        )
        fp8_meta = (
            torch.empty((3 * local_experts + 1,), dtype=torch.int32, device=dev)
            if want_fp8 else cu
        )
        inv_padded = (
            torch.empty((n_recv_slot_buf,), dtype=torch.int32, device=dev)
            if want_fp8 else cu
        )
        if want_padded_tok:
            pad_rows = m_padded if m_padded > 0 else _fp8_padded_rows_bound(n_recv_slot_buf, local_experts, fp8_align)
            padded_tok = torch.empty((pad_rows,), dtype=torch.int32, device=dev)
        else:
            padded_tok = cu

    recv_meta_flat = recv_slot_meta_i32.view(-1)
    _launch_triton_cached(
        _ep_dedup_recv_sort_hist_kernel,
        ("rsort_hist", dev_idx, local_experts, spb, e_bins),
        (n_tiles,),
        dev,
        (recv_meta_flat, recv_totals, tile_counts),
        dict(E_local=local_experts, SLOTS_PER_TILE=spb, E_BINS=e_bins, num_warps=4),
        stream_ptr=s_ptr,
    )
    if n_tiles > 256 and local_experts >= 32:
        counts_e = torch.empty((local_experts,), dtype=torch.int32, device=dev)
        block_e = 16
        _launch_triton_cached(
            _ep_dedup_recv_sort_scan_cols_kernel,
            ("rsort_scols", dev_idx, local_experts, spb, block_e),
            (triton.cdiv(local_experts, block_e),),
            dev,
            (tile_counts, recv_totals, counts_e),
            dict(E_local=local_experts, SLOTS_PER_TILE=spb, BLOCK_E=block_e, BLOCK_T=64, num_warps=4),
            stream_ptr=s_ptr,
        )
        if want_fp8:
            _launch_triton_cached(
                _ep_counts_to_cu_fp8_meta_kernel,
                ("rsort_cu_fp8", dev_idx, local_experts, e_pow2, fp8_align, fp8_swq_bm),
                (1,),
                dev,
                (counts_e, cu, fp8_meta),
                dict(
                    NUM_EXPERTS=local_experts,
                    E_POW2=e_pow2,
                    ALIGN=fp8_align,
                    SWQ_BM=fp8_swq_bm,
                    num_warps=4,
                ),
                stream_ptr=s_ptr,
            )
        else:
            _sort_v2_counts_to_cu_kernel[(1,)](
                counts_e, cu, local_experts, e_pow2, num_warps=4,
            )
        del counts_e
    else:
        max_bt = 16 if e_pow2 >= 512 else 32
        bt = min(max_bt, max(2, triton.next_power_of_2(n_tiles)))
        scan_align = fp8_align if want_fp8 else 128
        scan_nw = 8 if e_pow2 >= 512 else 4
        _launch_triton_cached(
            _ep_dedup_recv_sort_scan_cu_kernel,
            ("rsort_scu", dev_idx, local_experts, e_pow2, spb, bt, want_fp8, scan_align, fp8_swq_bm, scan_nw),
            (1,),
            dev,
            (tile_counts, recv_totals, cu, fp8_meta),
            dict(
                E_local=local_experts,
                E_POW2=e_pow2,
                SLOTS_PER_TILE=spb,
                BLOCK_T=bt,
                COMPUTE_FP8_META=want_fp8,
                ALIGN=scan_align,
                SWQ_BM=fp8_swq_bm,
                num_warps=scan_nw,
            ),
            stream_ptr=s_ptr,
        )
    _launch_triton_cached(
        _ep_dedup_recv_sort_scatter_kernel,
        (
            "rsort_scat",
            dev_idx,
            local_experts,
            ep_size,
            ep_pow2,
            spb,
            store_scores,
            store_tok_bounds,
            store_compact_bwd,
            want_fp8,
            want_padded_tok,
            (recv_slot_counts.data_ptr() & 15) == 0,
            (recv_slot_starts.data_ptr() & 15) == 0,
            (recv_tok_starts.data_ptr() & 15) == 0,
        ),
        (n_tiles,),
        dev,
        (
            recv_meta_flat,
            recv_slot_meta_i32.view(torch.float32).view(-1),
            recv_totals,
            recv_slot_counts,
            recv_slot_starts,
            recv_tok_starts,
            tile_counts,
            cu,
            rows,
            inverse,
            sorted_scores,
            tok_bounds.view(-1),
            fp8_meta,
            inv_padded,
            padded_tok,
            n_recv_slot_buf,
        ),
        dict(
            E_local=local_experts,
            EP_SIZE=ep_size,
            EP_POW2=ep_pow2,
            SLOTS_PER_BLOCK=spb,
            STORE_SCORES=store_scores,
            STORE_TOK_BOUNDS=store_tok_bounds,
            STORE_COMPACT_BWD=store_compact_bwd,
            STORE_FP8_PADDED=want_fp8,
            STORE_FP8_PADDED_TOK=want_padded_tok,
            num_warps=4,
        ),
        stream_ptr=s_ptr,
    )
    del tile_counts
    return (
        cu,
        (rows if store_compact_bwd else None),
        (inverse if store_compact_bwd else None),
        (sorted_scores if store_scores else None),
        (tok_bounds if store_tok_bounds else None),
        (fp8_meta if want_fp8 else None),
        (inv_padded if want_fp8 else None),
        (padded_tok if want_padded_tok else None),
    )


def _stream_sort_recv_slots_fp8(
    recv_slot_meta_i32: torch.Tensor,
    recv_totals: torch.Tensor,
    recv_slot_counts: torch.Tensor,
    recv_slot_starts: torch.Tensor,
    recv_tok_starts: torch.Tensor,
    *,
    n_recv_tok_buf: int,
    n_recv_slot_buf: int,
    local_experts: int,
    ep_size: int,
    store_scores: bool,
    need_tok_bounds: bool = False,
    fp8_align: int,
    fp8_swq_bm: int = 4,
    store_fp8_padded_tok: bool = False,
    m_padded: int = 0,
    sort_pool: list[torch.Tensor | None] | None = None,
    stream_ptr: int = 0,
    dev_idx: int = -1,
):
    return _stream_sort_recv_slots_impl(
        recv_slot_meta_i32,
        recv_totals,
        recv_slot_counts,
        recv_slot_starts,
        recv_tok_starts,
        n_recv_tok_buf=n_recv_tok_buf,
        n_recv_slot_buf=n_recv_slot_buf,
        local_experts=local_experts,
        ep_size=ep_size,
        store_scores=store_scores,
        need_tok_bounds=need_tok_bounds,
        fp8_align=fp8_align,
        fp8_swq_bm=fp8_swq_bm,
        store_fp8_padded_tok=store_fp8_padded_tok,
        m_padded=m_padded,
        sort_pool=sort_pool,
        stream_ptr=stream_ptr,
        dev_idx=dev_idx,
    )


def _select_fp8_ep_alignment(
    est_local_slots: int,
    local_experts: int,
    device: torch.device | None = None,
) -> int:
    """Select DeepGEMM M-alignment minimizing padding bloat vs MMA occupancy for EP FP8 MoE."""
    avg_per_expert = est_local_slots / max(1, local_experts)
    if avg_per_expert <= 18.0:
        return 16
    if avg_per_expert <= 36.0:
        return 32
    if avg_per_expert <= 72.0 or (local_experts >= 256 and avg_per_expert <= 180.0):
        return 64
    if avg_per_expert >= 1024.0 and device is not None and is_sm103(device):
        return 256
    return 128


def _stream_local_moe_forward_sorted(
    x_uniq: torch.Tensor | None,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    recv_slot_meta_i32: torch.Tensor | None,
    recv_totals: torch.Tensor,
    recv_slot_counts: torch.Tensor,
    recv_slot_starts: torch.Tensor,
    recv_tok_starts: torch.Tensor,
    *,
    n_recv_tok_buf: int,
    n_recv_slot_buf: int,
    ep_size: int,
    store_scores: bool,
    need_tok_bounds: bool = False,
    empty_local_recv: bool = False,
    precomputed_sort: tuple[Any, ...] | None = None,
    sorted_out_buf: torch.Tensor | None = None,
    sorted_out_pool_box: list[torch.Tensor | None] | None = None,
    sorted_out_pool_rows: int = 0,
    wait_before_w2_ev: torch.cuda.Event | None = None,
    fp8_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | list[torch.Tensor | None] | None = None,
    fp8_use_ue8m0: bool = True,
    fp8_align: int = 0,
    fp8_swq_bm: int = 0,
    fp8_prequant_x: bool = False,
    hidden_override: int = 0,
    x_uniq_box: list[torch.Tensor | None] | None = None,
    release_fp8_weights: bool = False,
    overlap_dg_sms: int = 0,
    overlap_dg_w2_sms: int = 0,
    stream_ptr: int = 0,
    dev_idx: int = -1,
    scale_ws_box: list[torch.Tensor | None] | None = None,
):
    if x_uniq is None:
        assert x_uniq_box is not None and x_uniq_box[0] is not None
        x_uniq = x_uniq_box[0]
    dev = x_uniq.device
    hidden = hidden_override if hidden_override > 0 else int(x_uniq.shape[1])
    out_dtype = torch.bfloat16 if fp8_prequant_x else x_uniq.dtype
    local_experts = int(gate_up_weight.shape[0])
    inter = int(down_weight.shape[2])

    use_quack = _can_use_direct_quack_dedup(
        dev, hidden, inter, local_experts,
    )
    if empty_local_recv:
        empty_y = torch.empty((1, hidden), dtype=out_dtype, device=dev)
        if use_quack:
            dummy_i = torch.zeros((1,), dtype=torch.int32, device=dev)
            dummy_cu = torch.zeros((local_experts + 1,), dtype=torch.int32, device=dev)
            dummy_sc = torch.zeros((1,), dtype=torch.float32, device=dev) if store_scores else dummy_i
            want_tb = store_scores or need_tok_bounds
            dummy_tb = torch.zeros((1, 2), dtype=torch.int32, device=dev) if want_tb else dummy_i
            return (
                empty_y,
                dummy_i,
                dummy_i,
                True,
                (dummy_cu, dummy_i, (dummy_sc if store_scores else None), (dummy_tb if want_tb else None)),
            )
        dummy_x = torch.empty((1, hidden), dtype=torch.bfloat16, device=dev)
        dummy_e = torch.full((1,), -1, dtype=torch.int32, device=dev)
        dummy_w = torch.zeros((1,), dtype=torch.float32, device=dev) if store_scores else None
        return empty_y, None, None, False, (dummy_x, dummy_e, dummy_w)

    if use_quack and fp8_weights is not None:
        get_dg_api, _ = _get_fp8_moe_grouped_ops()
        est_local = max(1, n_recv_slot_buf // ep_size)
        align = fp8_align if fp8_align > 0 else _select_fp8_ep_alignment(est_local, local_experts, dev)
        swq_bm = fp8_swq_bm if fp8_swq_bm > 0 else _select_fp8_swq_bm(est_local)
        m_padded = _fp8_padded_rows_bound(n_recv_slot_buf, local_experts, align)
        if precomputed_sort is not None:
            cu, rows, inverse, sorted_scores, tok_bounds, fp8_meta, inv_padded, padded_tok = precomputed_sort
        else:
            assert recv_slot_meta_i32 is not None
            need_padded_tok_sort = bool(
                fp8_prequant_x
                and not (
                    _can_use_sm100_fp8_prequant_gather(dev, hidden)
                    and x_uniq.dtype == torch.uint8
                    and x_uniq.is_contiguous()
                    and x_uniq.data_ptr() % 32 == 0
                )
            )
            cu, rows, inverse, sorted_scores, tok_bounds, fp8_meta, inv_padded, padded_tok = (
                _stream_sort_recv_slots_fp8(
                    recv_slot_meta_i32,
                    recv_totals,
                    recv_slot_counts,
                    recv_slot_starts,
                    recv_tok_starts,
                    n_recv_tok_buf=n_recv_tok_buf,
                    n_recv_slot_buf=n_recv_slot_buf,
                    local_experts=local_experts,
                    ep_size=ep_size,
                    store_scores=store_scores,
                    need_tok_bounds=need_tok_bounds,
                    fp8_align=align,
                    fp8_swq_bm=swq_bm,
                    store_fp8_padded_tok=need_padded_tok_sort,
                    m_padded=m_padded,
                )
            )
        assert fp8_meta is not None and inv_padded is not None

        w13_fp8, w13_scale, w2_fp8, w2_scale = fp8_weights
        assert (
            w13_fp8 is not None
            and w13_scale is not None
            and w2_fp8 is not None
            and w2_scale is not None
        )
        a1_s_cols = (hidden + 511) >> 9
        a2_s_cols = (inter + 511) >> 9
        num_sms = int(sm_count(dev))
        max_active = min(local_experts, max(n_recv_slot_buf, 1))
        e_steps = max(1, (local_experts - 1).bit_length())

        need_sw = (a1_s_cols + a2_s_cols) * m_padded
        if scale_ws_box is not None:
            sw_p = scale_ws_box[0]
            if sw_p is None or sw_p.numel() < need_sw or sw_p.device != dev:
                sw_p = torch.empty((max(1, need_sw),), dtype=torch.int32, device=dev)
                scale_ws_box[0] = sw_p
            scale_ws = sw_p[:need_sw].view(a1_s_cols + a2_s_cols, m_padded)
        else:
            scale_ws = torch.empty((a1_s_cols + a2_s_cols, m_padded), dtype=torch.int32, device=dev)
        a1_scale_buf = scale_ws[:a1_s_cols]
        a2_scale_buf = scale_ws[a1_s_cols:]
        # Disjoint half-aliasing inside out2 when 4*I <= H (e.g. Qwen3.8 H=2560,I=640; Qwen3.5
        # H=2048,I=512) and out2 is not live on comm_stream: a1_fp8 ([0, m*H)) and gate_up
        # ([m*H, m*(H+4*I))) occupy disjoint halves of out2 (m*2*H bytes), eliminating the
        # separate multi-GiB a1_fp8 allocation completely (-2.4 to -2.8 GiB peak HBM at 32K).
        a1_nbytes = m_padded * hidden
        alias_a1_gu_in_out2 = (
            (4 * inter <= hidden)
            and wait_before_w2_ev is None
            and out_dtype == torch.bfloat16
            and (a1_nbytes % 256 == 0)
        )
        alias_gu_in_out2 = (
            (not alias_a1_gu_in_out2)
            and (2 * inter <= hidden)
            and wait_before_w2_ev is None
            and sorted_out_buf is None
            and sorted_out_pool_box is None
        )
        if alias_a1_gu_in_out2:
            if sorted_out_buf is not None:
                out2: torch.Tensor | None = sorted_out_buf[:m_padded]
            elif sorted_out_pool_box is not None:
                if sorted_out_pool_box[0] is None:
                    sorted_out_pool_box[0] = torch.empty(
                        (max(m_padded, int(sorted_out_pool_rows)), hidden),
                        dtype=out_dtype,
                        device=dev,
                    )
                out2 = sorted_out_pool_box[0][:m_padded]
            else:
                out2 = torch.empty((m_padded, hidden), dtype=out_dtype, device=dev)
            out2_u8 = out2.view(torch.uint8).view(-1)
            gu_nbytes = m_padded * 2 * inter * 2
            a1_fp8 = out2_u8[:a1_nbytes].view(torch.float8_e4m3fn).view(m_padded, hidden)
            gate_up = out2_u8[a1_nbytes : a1_nbytes + gu_nbytes].view(torch.bfloat16).view(m_padded, 2 * inter)
            del out2_u8
            a2_fp8: torch.Tensor | None = None
        else:
            a1_fp8 = torch.empty((m_padded, hidden), dtype=torch.float8_e4m3fn, device=dev)
            if alias_gu_in_out2:
                out2 = torch.empty((m_padded, hidden), dtype=out_dtype, device=dev)
                gate_up = out2.view(-1)[: m_padded * 2 * inter].view(m_padded, 2 * inter)
            else:
                out2 = None
                gate_up = torch.empty((m_padded, 2 * inter), dtype=torch.bfloat16, device=dev)
            if inter <= hidden:
                a2_fp8 = a1_fp8.view(-1)[: m_padded * inter].view(m_padded, inter)
            else:
                a2_fp8 = torch.empty((m_padded, inter), dtype=torch.float8_e4m3fn, device=dev)

        # 1. Populate aligned DeepGEMM A1 (either coalesced gather from pre-quantized FP8+scale rows
        #    or single-pass unique-token 1x128 UE8M0 quant+scatter when BF16 x_uniq is saved for bwd).
        if dev_idx < 0:
            dev_idx = -1 if dev.index is None else int(dev.index)
        s_ptr = stream_ptr if stream_ptr else (torch.cuda.current_stream(dev).cuda_stream if dev.type == "cuda" else 0)
        if fp8_prequant_x:
            _, row_bytes_fp8, row_i32_fp8 = _fp8_packed_row_layout(hidden)
            if (
                _can_use_sm100_fp8_prequant_gather(dev, hidden)
                and tok_bounds is not None
                and x_uniq.dtype == torch.uint8
                and a1_fp8.dtype == torch.float8_e4m3fn
                and x_uniq.is_contiguous()
                and tok_bounds.is_contiguous()
                and inv_padded.is_contiguous()
                and recv_totals.is_contiguous()
                and a1_fp8.is_contiguous()
                and a1_scale_buf.is_contiguous()
                and x_uniq.data_ptr() % 32 == 0
                and a1_fp8.data_ptr() % 32 == 0
                and row_bytes_fp8 % 32 == 0
            ):
                grid_preq_cute = max(1, min((n_recv_tok_buf + 7) // 8, 65536))
                with torch.cuda.device(dev):
                    _get_sm100_fp8_ep_gather_prequant_a1_runner()(
                        x_uniq.data_ptr(),
                        tok_bounds.data_ptr(),
                        inv_padded.data_ptr(),
                        recv_totals,
                        a1_fp8.data_ptr(),
                        a1_scale_buf.data_ptr(),
                        hidden,
                        row_bytes_fp8,
                        m_padded,
                        grid_preq_cute,
                    )
            else:
                assert padded_tok is not None
                grid_g = max(1, min(n_recv_slot_buf // swq_bm + max_active, 16 * num_sms))
                _launch_triton_cached(
                    _fp8_ep_gather_prequant_a1_kernel,
                    ("fp8_ga1", dev_idx, local_experts, e_steps, hidden // 4, row_i32_fp8, swq_bm, hidden % 512 == 0),
                    (grid_g, a1_s_cols),
                    dev,
                    (x_uniq.view(torch.int32), padded_tok, fp8_meta, a1_fp8.view(torch.int32), a1_scale_buf, m_padded),
                    dict(
                        NUM_EXPERTS=local_experts,
                        E_STEPS=e_steps,
                        H_I32=hidden // 4,
                        ROW_I32=row_i32_fp8,
                        BM=swq_bm,
                        UNMASKED_K=(hidden % 512 == 0),
                        num_warps=4,
                    ),
                    stream_ptr=s_ptr,
                )
            del padded_tok
        else:
            assert tok_bounds is not None
            if (
                is_sm100(dev)
                and x_uniq.dtype == torch.bfloat16
                and a1_fp8.dtype == torch.float8_e4m3fn
                and x_uniq.is_contiguous()
                and tok_bounds.is_contiguous()
                and inv_padded.is_contiguous()
                and recv_totals.is_contiguous()
                and a1_fp8.is_contiguous()
                and a1_scale_buf.is_contiguous()
                and hidden > 0
                and hidden % 128 == 0
                and x_uniq.data_ptr() % 32 == 0
                and a1_fp8.data_ptr() % 16 == 0
            ):
                grid_tok_cute = max(1, min((n_recv_tok_buf + 7) // 8, 65536))
                with torch.cuda.device(dev):
                    _get_sm100_fp8_ep_quant_scatter_a1_runner()(
                        x_uniq.data_ptr(),
                        tok_bounds.data_ptr(),
                        inv_padded.data_ptr(),
                        recv_totals,
                        a1_fp8.data_ptr(),
                        a1_scale_buf.data_ptr(),
                        hidden,
                        m_padded,
                        grid_tok_cute,
                    )
            else:
                grid_tok = max(1, min(n_recv_tok_buf, 65536))
                _launch_triton_cached(
                    _fp8_ep_quant_scatter_a1_kernel,
                    ("fp8_qsa1", dev_idx, hidden, hidden % 512 == 0, x_uniq.dtype),
                    (grid_tok, a1_s_cols),
                    dev,
                    (x_uniq, tok_bounds.view(-1), inv_padded, recv_totals, a1_fp8, a1_scale_buf, m_padded),
                    dict(
                        H=hidden,
                        UNMASKED_K=(hidden % 512 == 0),
                        num_warps=1,
                        enable_fp_fusion=False,
                    ),
                    stream_ptr=s_ptr,
                )

        if x_uniq_box is not None:
            x_uniq_box[0] = None
        del x_uniq

        expert_ends = fp8_meta[local_experts : 2 * local_experts]
        a1_scale = a1_scale_buf.transpose(0, 1)
        a2_scale = a2_scale_buf.transpose(0, 1)
        ensure_zero_padding = align <= 16

        dg_grouped_gemm, dg_get_align, dg_set_align, dg_get_pdl, dg_set_pdl = get_dg_api()
        sms_ops = (
            _get_fp8_moe_num_sms_ops()
            if (overlap_dg_sms > 0 or overlap_dg_w2_sms > 0)
            else None
        )
        prev_align = dg_get_align()
        prev_pdl = dg_get_pdl()
        prev_sms = sms_ops[0]() if sms_ops is not None else 0
        cur_sms = prev_sms
        if prev_align != align:
            dg_set_align(align)
        if not prev_pdl:
            dg_set_pdl(True)
        try:
            # 2. GEMM1: [m_padded, H] x [E_local, 2I, H]^T -> [m_padded, 2I] BF16.
            if sms_ops is not None and overlap_dg_sms > 0 and cur_sms != overlap_dg_sms:
                sms_ops[1](overlap_dg_sms)
                cur_sms = overlap_dg_sms
            dg_grouped_gemm(
                (a1_fp8, a1_scale),
                (w13_fp8, w13_scale),
                gate_up,
                expert_ends,
                compiled_dims="nk",
                disable_ue8m0_cast=False,
                use_psum_layout=True,
                ensure_zero_padding=ensure_zero_padding,
            )
            del a1_fp8, w13_fp8, w13_scale
            if release_fp8_weights and isinstance(fp8_weights, list):
                fp8_weights[0] = None
                fp8_weights[1] = None
            if a2_fp8 is None:
                a2_fp8 = torch.empty((m_padded, inter), dtype=torch.float8_e4m3fn, device=dev)
            # 3. Exact 0-ULP SwiGLU + packed UE8M0 quant -> (a2_fp8, a2_scale).
            if (
                is_sm100(dev)
                and gate_up.dtype == torch.bfloat16
                and a2_fp8.dtype == torch.float8_e4m3fn
                and gate_up.is_contiguous()
                and a2_fp8.is_contiguous()
                and a2_scale_buf.is_contiguous()
                and fp8_meta.is_contiguous()
                and inter > 0
                and inter % 128 == 0
                and gate_up.data_ptr() % 16 == 0
                and a2_fp8.data_ptr() % 16 == 0
            ):
                grid_swq_cute = max(1, min(n_recv_slot_buf // swq_bm + max_active, 64 * num_sms))
                with torch.cuda.device(dev):
                    _get_sm100_fp8_ep_swiglu_quant_runner()(
                        gate_up.data_ptr(),
                        fp8_meta,
                        a2_fp8.data_ptr(),
                        a2_scale_buf.data_ptr(),
                        inter,
                        local_experts,
                        swq_bm,
                        m_padded,
                        grid_swq_cute,
                    )
            else:
                grid_swq = max(1, min(n_recv_slot_buf // swq_bm + max_active, 16 * num_sms))
                _launch_triton_cached(
                    _fp8_ep_swiglu_quant_kernel,
                    ("fp8_swq", dev_idx, local_experts, e_steps, inter, swq_bm, gate_up.dtype),
                    (grid_swq, a2_s_cols),
                    dev,
                    (gate_up, fp8_meta, a2_fp8, a2_scale_buf, m_padded),
                    dict(
                        NUM_EXPERTS=local_experts,
                        E_STEPS=e_steps,
                        I=inter,
                        SWQ_BM=swq_bm,
                        num_warps=4,
                        enable_fp_fusion=False,
                    ),
                    stream_ptr=s_ptr,
                )
            del gate_up
            if wait_before_w2_ev is not None:
                torch.cuda.current_stream(dev).wait_event(wait_before_w2_ev)
            if out2 is None:
                if sorted_out_buf is not None:
                    out2 = sorted_out_buf[:m_padded]
                elif sorted_out_pool_box is not None:
                    if sorted_out_pool_box[0] is None:
                        sorted_out_pool_box[0] = torch.empty(
                            (max(m_padded, int(sorted_out_pool_rows)), hidden),
                            dtype=out_dtype,
                            device=dev,
                        )
                    out2 = sorted_out_pool_box[0][:m_padded]
                else:
                    out2 = torch.empty((m_padded, hidden), dtype=out_dtype, device=dev)
            # 4. GEMM2: [m_padded, I] x [E_local, H, I]^T -> [m_padded, H] BF16.
            if sms_ops is not None:
                target_w2_sms = overlap_dg_w2_sms if overlap_dg_w2_sms > 0 else prev_sms
                if cur_sms != target_w2_sms:
                    sms_ops[1](target_w2_sms)
                    cur_sms = target_w2_sms
            dg_grouped_gemm(
                (a2_fp8, a2_scale),
                (w2_fp8, w2_scale),
                out2,
                expert_ends,
                compiled_dims="nk",
                disable_ue8m0_cast=False,
                use_psum_layout=True,
                ensure_zero_padding=ensure_zero_padding,
            )
        finally:
            if sms_ops is not None and cur_sms != prev_sms:
                sms_ops[1](prev_sms)
            if prev_align != align:
                dg_set_align(prev_align)
            if not prev_pdl:
                dg_set_pdl(prev_pdl)

        del a2_fp8, scale_ws, fp8_meta, w2_fp8, w2_scale
        if release_fp8_weights and isinstance(fp8_weights, list):
            fp8_weights[2] = None
            fp8_weights[3] = None
        return out2, inv_padded, inverse, True, (cu, rows, sorted_scores, tok_bounds)

    if use_quack:
        if precomputed_sort is not None:
            cu, rows, inverse, sorted_scores, tok_bounds = precomputed_sort
        else:
            assert recv_slot_meta_i32 is not None
            cu, rows, inverse, sorted_scores, tok_bounds = _stream_sort_recv_slots(
                recv_slot_meta_i32,
                recv_totals,
                recv_slot_counts,
                recv_slot_starts,
                recv_tok_starts,
                n_recv_tok_buf=n_recv_tok_buf,
                n_recv_slot_buf=n_recv_slot_buf,
                local_experts=local_experts,
                ep_size=ep_size,
                store_scores=store_scores,
                need_tok_bounds=need_tok_bounds,
            )
        _patch_quack_sm100()
        geom = infer_geometry(gate_up_weight, down_weight, 1)
        m_cfg = max(1, (n_recv_slot_buf // ep_size) // 8)
        postact = torch.empty((n_recv_slot_buf, inter), dtype=x_uniq.dtype, device=dev)
        _quack_gi.gemm_act(
            x_uniq,
            gate_up_weight.transpose(-2, -1),
            activation="swiglu",
            preact_out=None,
            postact_out=postact,
            store_preact=False,
            cu_seqlens_m=cu,
            A_idx=rows,
            concat_layout=("B",),
            tuned=False,
            config=_quack_sm100_config("w13", m_cfg, geom),
        )
        if wait_before_w2_ev is not None:
            torch.cuda.current_stream(dev).wait_event(wait_before_w2_ev)
        if sorted_out_buf is not None:
            sorted_out = sorted_out_buf[:n_recv_slot_buf]
        elif sorted_out_pool_box is not None:
            if sorted_out_pool_box[0] is None:
                sorted_out_pool_box[0] = torch.empty(
                    (max(n_recv_slot_buf, int(sorted_out_pool_rows)), hidden),
                    dtype=x_uniq.dtype,
                    device=dev,
                )
            sorted_out = sorted_out_pool_box[0][:n_recv_slot_buf]
        else:
            sorted_out = torch.empty((n_recv_slot_buf, hidden), dtype=x_uniq.dtype, device=dev)
        w2_cfg = _quack_sm100_config("w2", m_cfg, geom)
        # On over-provisioned zero-host-sync varlen_m output buffers (>=320K rows),
        # static persistent scheduling avoids CLC empty-tile spinning (up to 3.8x faster, 0-ULP).
        if w2_cfg is not None and n_recv_slot_buf >= 327680 and w2_cfg.is_dynamic_persistent:
            w2_cfg = replace(w2_cfg, is_dynamic_persistent=False)
        _quack_gi.gemm_tuned.fn(
            postact,
            down_weight.transpose(-2, -1),
            sorted_out,
            cu_seqlens_m=cu,
            config=w2_cfg,
        )
        del postact
        return sorted_out, inverse, inverse, True, (cu, rows, sorted_scores, tok_bounds)

    # Non-QuACK-eligible geometry fallback: expand x_uniq and call sm100_swiglu_moe_forward_routed.
    ep_pow2 = max(2, triton.next_power_of_2(ep_size))
    block_h = min(1024, max(16, triton.next_power_of_2(hidden)))
    grid_h = triton.cdiv(hidden, block_h)
    x_exp = torch.empty((n_recv_slot_buf, hidden), dtype=torch.bfloat16, device=dev)
    eids_exp = torch.empty((n_recv_slot_buf,), dtype=torch.int32, device=dev)
    w_exp = torch.empty((n_recv_slot_buf,), dtype=torch.float32, device=dev) if store_scores else eids_exp
    _ep_expand_x_uniq_for_fallback_kernel[(n_recv_slot_buf, grid_h)](
        x_uniq,
        recv_slot_meta_i32.view(-1),
        recv_slot_meta_i32.view(torch.float32).view(-1),
        recv_totals,
        recv_slot_starts,
        recv_tok_starts,
        x_exp,
        eids_exp,
        w_exp,
        n_recv_slot_buf,
        H=hidden,
        EP_SIZE=ep_size,
        EP_POW2=ep_pow2,
        BLOCK_H=block_h,
        HAS_WEIGHT=store_scores,
        num_warps=4,
    )
    if fp8_weights is not None:
        _, _, fp8_routed_fn = _get_fp8_moe_ops()
        w13_fp8, w13_scale, w2_fp8, w2_scale = fp8_weights
        y_exp = fp8_routed_fn(
            x_exp,
            w13_fp8,
            w13_scale,
            w2_fp8,
            w2_scale,
            eids_exp.view(n_recv_slot_buf, 1),
            use_ue8m0=fp8_use_ue8m0,
            mask_invalid=False,
        ).view(n_recv_slot_buf, hidden)
    else:
        y_exp = sm100_swiglu_moe_forward_routed(
            x_exp, gate_up_weight, down_weight, eids_exp.view(n_recv_slot_buf, 1), mask_invalid=False,
        ).view(n_recv_slot_buf, hidden)
    return y_exp, None, None, False, (x_exp, eids_exp, (w_exp if store_scores else None))


def _run_remote_leaf_reduce_k10(
    y_src: torch.Tensor,
    y_src_idx: torch.Tensor,
    recv_slot_meta_i32: torch.Tensor,
    tok_bounds: torch.Tensor,
    recv_totals: torch.Tensor,
    *,
    n_recv_tok_buf: int,
    hidden: int,
    local_experts: int,
    leaves_per_rank: int,
    empty_local_recv: bool = False,
    cold_sync: bool = False,
    out_buf: torch.Tensor | None = None,
    u_lo: int = 0,
    u_hi: int = -1,
    on_split_done: Callable[[torch.Tensor], None] | None = None,
    u_split: int = 0,
) -> torch.Tensor:
    dev = y_src.device
    y_leaf = (
        torch.empty((max(1, n_recv_tok_buf), leaves_per_rank, hidden), dtype=torch.bfloat16, device=dev)
        if out_buf is None
        else out_buf
    )
    empty = bool(empty_local_recv or n_recv_tok_buf <= 0)
    if empty and not cold_sync:
        return y_leaf
    if (
        is_sm100(dev)
        and leaves_per_rank in (1, 2)
        and y_src.dtype == torch.bfloat16
        and y_leaf.dtype == torch.bfloat16
        and y_src.is_contiguous()
        and y_src_idx.is_contiguous()
        and recv_slot_meta_i32.is_contiguous()
        and tok_bounds.is_contiguous()
        and recv_totals.is_contiguous()
        and y_leaf.is_contiguous()
        and hidden > 0
        and hidden % 8 == 0
        and local_experts > 0
        and local_experts % leaves_per_rank == 0
        and y_src.data_ptr() % 16 == 0
        and y_leaf.data_ptr() % 16 == 0
        and recv_slot_meta_i32.data_ptr() % 16 == 0
    ):
        wpc = 2 if leaves_per_rank == 1 else 1
        runner = _get_sm100_ep_remote_leaf_reduce_k10_runner(leaves_per_rank)
        if on_split_done is not None and not empty and 0 < u_split < n_recv_tok_buf:
            grid_a = max(1, min((u_split + wpc - 1) // wpc, 65536))
            grid_b = max(1, min((n_recv_tok_buf - u_split + wpc - 1) // wpc, 65536))
            with torch.cuda.device(dev):
                runner(
                    y_src.data_ptr(), y_src_idx.data_ptr(), recv_slot_meta_i32.data_ptr(),
                    tok_bounds.data_ptr(), recv_totals, y_leaf.data_ptr(),
                    hidden, local_experts, grid_a, 0, u_split,
                )
            on_split_done(y_leaf)
            with torch.cuda.device(dev):
                runner(
                    y_src.data_ptr(), y_src_idx.data_ptr(), recv_slot_meta_i32.data_ptr(),
                    tok_bounds.data_ptr(), recv_totals, y_leaf.data_ptr(),
                    hidden, local_experts, grid_b, u_split, -1,
                )
            return y_leaf
        span = n_recv_tok_buf - u_lo if u_hi < 0 else max(0, min(u_hi, n_recv_tok_buf) - u_lo)
        grid_ctas = 1 if empty else max(1, min((span + wpc - 1) // wpc, 65536))
        with torch.cuda.device(dev):
            runner(
                y_src.data_ptr(),
                y_src_idx.data_ptr(),
                recv_slot_meta_i32.data_ptr(),
                tok_bounds.data_ptr(),
                recv_totals,
                y_leaf.data_ptr(),
                hidden,
                local_experts,
                grid_ctas,
                u_lo,
                u_hi,
            )
        return y_leaf
    if leaves_per_rank == 1 and hidden % 128 == 0:
        block_h = 128
        nw = 1
    elif hidden % 256 == 0:
        block_h = 256
        nw = 1
    else:
        block_h = min(256, max(16, triton.next_power_of_2(hidden)))
        nw = 2
    dev_idx = -1 if dev.index is None else int(dev.index)
    grid_n = 1 if empty else n_recv_tok_buf
    _launch_triton_cached(
        _ep_remote_leaf_reduce_k10_kernel,
        ("rleaf_k10", dev_idx, hidden, local_experts, leaves_per_rank, block_h, nw, y_src.dtype),
        (grid_n,),
        dev,
        (
            y_src,
            y_src_idx,
            recv_slot_meta_i32.view(-1),
            recv_slot_meta_i32.view(torch.float32).view(-1),
            tok_bounds.view(-1),
            recv_totals,
            y_leaf,
        ),
        dict(
            H=hidden,
            E_LOCAL=local_experts,
            LEAVES_PER_RANK=leaves_per_rank,
            BLOCK_H=block_h,
            UNMASKED_H=(hidden % block_h == 0),
            num_warps=nw,
            enable_fp_fusion=False,
        ),
    )
    return y_leaf


def _run_remote_leaf_reduce_k8(
    y_src: torch.Tensor,
    y_src_idx: torch.Tensor,
    recv_slot_meta_i32: torch.Tensor,
    tok_bounds: torch.Tensor,
    recv_totals: torch.Tensor,
    *,
    n_recv_tok_buf: int,
    hidden: int,
    local_experts: int,
    leaves_per_rank: int,
    empty_local_recv: bool = False,
    cold_sync: bool = False,
) -> torch.Tensor:
    dev = y_src.device
    y_leaf = torch.empty((max(1, n_recv_tok_buf), leaves_per_rank, hidden), dtype=torch.bfloat16, device=dev)
    empty = bool(empty_local_recv or n_recv_tok_buf <= 0)
    if empty and not cold_sync:
        return y_leaf
    if (
        is_sm100(dev)
        and leaves_per_rank in (1, 2)
        and y_src.dtype == torch.bfloat16
        and y_leaf.dtype == torch.bfloat16
        and y_src.is_contiguous()
        and y_src_idx.is_contiguous()
        and recv_slot_meta_i32.is_contiguous()
        and tok_bounds.is_contiguous()
        and recv_totals.is_contiguous()
        and y_leaf.is_contiguous()
        and hidden > 0
        and hidden % 8 == 0
        and local_experts > 0
        and local_experts % leaves_per_rank == 0
        and y_src.data_ptr() % 16 == 0
        and y_leaf.data_ptr() % 16 == 0
        and recv_slot_meta_i32.data_ptr() % 16 == 0
    ):
        wpc = 2 if leaves_per_rank == 1 else 1
        grid_ctas = 1 if empty else max(1, min((n_recv_tok_buf + wpc - 1) // wpc, 65536))
        with torch.cuda.device(dev):
            _get_sm100_ep_remote_leaf_reduce_k8_runner(leaves_per_rank)(
                y_src.data_ptr(),
                y_src_idx.data_ptr(),
                recv_slot_meta_i32.data_ptr(),
                tok_bounds.data_ptr(),
                recv_totals,
                y_leaf.data_ptr(),
                hidden,
                local_experts,
                grid_ctas,
            )
        return y_leaf
    if leaves_per_rank == 1 and hidden % 128 == 0:
        block_h = 128
        nw = 1
    elif hidden % 256 == 0:
        block_h = 256
        nw = 1
    else:
        block_h = min(256, max(16, triton.next_power_of_2(hidden)))
        nw = 2
    dev_idx = -1 if dev.index is None else int(dev.index)
    grid_n = 1 if empty else n_recv_tok_buf
    _launch_triton_cached(
        _ep_remote_leaf_reduce_k8_kernel,
        ("rleaf_k8", dev_idx, hidden, local_experts, leaves_per_rank, block_h, nw, y_src.dtype),
        (grid_n,),
        dev,
        (
            y_src,
            y_src_idx,
            recv_slot_meta_i32.view(-1),
            recv_slot_meta_i32.view(torch.float32).view(-1),
            tok_bounds.view(-1),
            recv_totals,
            y_leaf,
        ),
        dict(
            H=hidden,
            E_LOCAL=local_experts,
            LEAVES_PER_RANK=leaves_per_rank,
            BLOCK_H=block_h,
            UNMASKED_H=(hidden % block_h == 0),
            num_warps=nw,
            enable_fp_fusion=False,
        ),
    )
    return y_leaf


def _run_home_leaf_combine_k10(
    y_leaf_back: torch.Tensor,
    tok_inv_perm: torch.Tensor,
    shared_leaves: torch.Tensor | None,
    out_w: torch.Tensor,
    *,
    lo: int,
    m_w: int,
    m_local: int,
    hidden: int,
    ep_size: int,
    ep_tree_leaves: int,
    leaves_per_rank: int,
    cold_sync: bool = False,
    multi_leaf_out: bool = False,
    stream_ptr: int = 0,
    dev_idx: int = -1,
) -> None:
    empty = m_w <= 0
    if empty and not cold_sync:
        return
    if shared_leaves is not None and not shared_leaves.is_contiguous():
        shared_leaves = shared_leaves.contiguous()
    block_h = (
        _HLEAF_K10_BLOCK_H
        if hidden % _HLEAF_K10_BLOCK_H == 0
        else min(_HLEAF_K10_BLOCK_H, max(16, triton.next_power_of_2(hidden)))
    )
    has_shared = shared_leaves is not None
    sh_ptr = shared_leaves if shared_leaves is not None else y_leaf_back
    dev = y_leaf_back.device
    if dev_idx < 0:
        dev_idx = -1 if dev.index is None else int(dev.index)
    nw = _HLEAF_K10_NUM_WARPS if hidden % block_h == 0 else 4
    grid_m = 1 if empty else m_w
    _launch_triton_cached(
        _ep_home_leaf_combine_k10_kernel,
        (
            "hleaf_k10",
            dev_idx,
            hidden,
            ep_size,
            ep_tree_leaves,
            leaves_per_rank,
            block_h,
            has_shared,
            nw,
            sh_ptr.dtype,
            (sh_ptr.data_ptr() & 15) == 0,
            out_w.dtype,
            (out_w.data_ptr() & 15) == 0,
            bool(multi_leaf_out),
        ),
        (grid_m,),
        dev,
        (y_leaf_back, tok_inv_perm, sh_ptr, out_w, lo, m_local, max(0, int(m_w))),
        dict(
            H=hidden,
            EP_SIZE=ep_size,
            VIRTUAL_EP=ep_tree_leaves,
            LEAVES_PER_RANK=leaves_per_rank,
            BLOCK_H=block_h,
            HAS_SHARED=has_shared,
            UNMASKED_H=(hidden % block_h == 0),
            MULTI_LEAF_OUT=bool(multi_leaf_out),
            num_warps=nw,
            enable_fp_fusion=False,
        ),
        stream_ptr=stream_ptr,
    )


def _parse_ce_meta_matrix(
    m_vals: list[int],
    ep: int,
    rk: int,
    rb_d: int,
    rb_c: int,
) -> tuple[list[int], list[int], int, list[int], int, int, int, int, list[int], list[int], int, list[int], int, int, int]:
    """Derive zero-sync 1-hop dispatch/combine CE schedules from EPxEP dedup token matrix."""
    off = 8 * ep + 2
    d_sc = [0] * ep
    d_ss = [0] * ep
    d_peer_off = [0] * ep
    d_recv_tot = [0] * ep
    c_sc = [0] * ep
    c_ss = [0] * ep
    c_peer_off = [0] * ep
    c_recv_tot = [0] * ep
    max_s_tok = 0
    for q in range(ep):
        base = off + q * ep
        row_sum = 0
        is_lt = q < rk
        is_rk = q == rk
        for p in range(ep):
            v = m_vals[base + p]
            row_sum += v
            d_recv_tot[p] += v
            if is_lt:
                d_peer_off[p] += v
            if is_rk:
                d_sc[p] = v
            if p == rk:
                c_sc[q] = v
            if p < rk:
                c_peer_off[q] += v
        c_recv_tot[q] = row_sum
        if row_sum > max_s_tok:
            max_s_tok = row_sum
    acc_d = 0
    acc_c = 0
    max_d_tok = 0
    max_c_tok = 0
    for p in range(ep):
        d_ss[p] = acc_d
        acc_d += d_sc[p]
        d_peer_off[p] *= rb_d
        dt = d_recv_tot[p]
        if dt > max_d_tok:
            max_d_tok = dt
        c_ss[p] = acc_c
        acc_c += c_sc[p]
        c_peer_off[p] *= rb_c
        ct = c_recv_tot[p]
        if ct > max_c_tok:
            max_c_tok = ct
    return (
        d_sc, d_ss, acc_d, d_peer_off, d_peer_off[rk], d_recv_tot[rk],
        max_d_tok * rb_d, max_s_tok * rb_d,
        c_sc, c_ss, acc_c, c_peer_off, c_peer_off[rk], c_recv_tot[rk],
        max_c_tok * rb_c,
    )


def _parse_ce_slot_meta_matrix(
    m_vals: list[int],
    ep: int,
    rk: int,
) -> tuple[list[int], list[int], int, list[int], int, int, int]:
    """Derive zero-sync 1-hop 16B/slot metadata CE schedule from EPxEP dedup slot matrix."""
    off = 8 * ep + 2 + ep * ep
    m_sc = [0] * ep
    m_ss = [0] * ep
    m_peer_off = [0] * ep
    m_recv_tot = [0] * ep
    for q in range(ep):
        base = off + q * ep
        is_lt = q < rk
        is_rk = q == rk
        for p in range(ep):
            v = m_vals[base + p]
            m_recv_tot[p] += v
            if is_lt:
                m_peer_off[p] += v
            if is_rk:
                m_sc[p] = v
    acc_m = 0
    max_m_tok = 0
    for p in range(ep):
        m_ss[p] = acc_m
        acc_m += m_sc[p]
        m_peer_off[p] <<= 4
        mt = m_recv_tot[p]
        if mt > max_m_tok:
            max_m_tok = mt
    return m_sc, m_ss, acc_m, m_peer_off, m_peer_off[rk], m_recv_tot[rk], max_m_tok << 4


def _run_blackwell_vmm_ce_forward(
    ws: _SymmEPWorkspace,
    ce: _BlackwellVmmCeEngine,
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    out_buf: torch.Tensor,
    *,
    waves: list[tuple[int, int, int]],
    m_local: int,
    hidden: int,
    top_k: int,
    local_experts: int,
    ep_size: int,
    e_total: int,
    ep_tree_leaves: int,
    leaves_per_rank: int,
    shared_leaves: torch.Tensor | None,
    shared_leaves_fn: Callable[[], torch.Tensor] | None,
    shared_overlap_ctx: tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event] | None,
    max_send_slots_hint: int | None,
    fp8_w8a8: bool,
    fp8_use_ue8m0: bool,
    fp8_align: int,
    fp8_swq_bm: int,
    use_prequant_dispatch: bool,
    disp_need_weights: bool,
    disp_need_bwd_meta: bool,
    disp_store_slot_k: bool,
    shared_mlp_fn: Callable[[], Any] | None,
    shared_mlp_saved_out: list[torch.Tensor] | None,
    bw_ce_shape_key: tuple[Any, ...],
    max_send_tok_global: int | None = None,
    multi_leaf_out: bool = False,
    on_wave_out_done: Callable[[int, int], None] | None = None,
) -> torch.Tensor:
    """Execute Route B multi-wave forward via 0-SM VMM CE_1S + M->C + full SM DeepGEMM/QuACK."""
    dev = hidden_states.device
    dev_idx = _resolve_dev_idx_safe(dev)
    n_sms_ce = max(1, int(sm_count(dev)))
    main_stream = torch.cuda.current_stream(dev)
    main_s_ptr = main_stream.cuda_stream
    nw = len(waves)
    rk = ws.rank
    sort_pool = ws.bw_ce_sort_bufs
    scale_ws_box = ws.bw_ce_scale_ws
    rb_disp = _fp8_packed_row_layout(hidden)[1] if use_prequant_dispatch else (hidden * 2)
    rb_comb = leaves_per_rank * hidden * 2
    row_i32_disp = rb_disp >> 2
    block_c_disp = 512 if row_i32_disp >= 512 else max(32, triton.next_power_of_2(row_i32_disp))
    if max_send_tok_global is not None and max_send_tok_global > 0:
        max_send_tok_all = int(max_send_tok_global)
    else:
        max_send_tok_all = max(
            1,
            max(
                min(
                    (hi - lo) * ep_size,
                    min((hi - lo) * top_k, int(max_send_slots_hint))
                    if max_send_slots_hint is not None
                    else (hi - lo) * top_k,
                )
                for lo, hi, _ in waves
            ),
        )
    max_recv_slot_all = max(1, max(w[2] * top_k for w in waves))
    max_sorted_out_rows = (
        _fp8_padded_rows_bound(max_recv_slot_all, local_experts, fp8_align)
        if fp8_w8a8 else max_recv_slot_all
    )
    gather_grid = (min(max_send_tok_all, 256),)
    remote_leaf_fn = _run_remote_leaf_reduce_k8 if top_k == 8 else _run_remote_leaf_reduce_k10
    fp8_weights: list[torch.Tensor | None] | None = None
    sorted_out_pool_box: list[torch.Tensor | None] = [None]
    pending_ce_y_by_slot: list[list[torch.Tensor]] = [[] for _ in range(_BW_CE_MAX_COMB_SLOTS)]
    pending_ce_meta_by_slot: list[list[torch.Tensor]] = [[] for _ in range(_BW_CE_MAX_META_SLOTS)]
    pending_ce_stage_by_slot: list[list[torch.Tensor]] = [[] for _ in range(_BW_CE_MAX_SEND_STAGES)]
    shared_pending = False
    shared_mlp_applied = False
    ce_used = False
    w0_comm_stream = getattr(ws, "comm_stream", None)
    w0_comm_s_ptr = w0_comm_stream.cuda_stream if w0_comm_stream is not None else 0
    w0_comm_ev: torch.cuda.Event | None = None
    w0_comm_keep: list[Any] = []

    def _acquire_send_stage(s_idx: int) -> torch.Tensor:
        cur_st = torch.cuda.current_stream(dev)
        if ce._send_stage_used[s_idx]:
            cur_st.wait_event(ce.ev_send_stage_done[s_idx])
            ce._send_stage_used[s_idx] = False
        pending_ce_stage_by_slot[s_idx].clear()
        stage_buf = ce.send_stage[s_idx]
        assert stage_buf is not None
        return stage_buf

    def _prep_meta(w_idx: int, s_idx: int = -1, *, use_stream: torch.cuda.Stream | None = None, use_s_ptr: int = 0) -> dict[str, Any]:
        lo, hi, m_wt = waves[w_idx]
        m_w = hi - lo
        is_full = (lo == 0 and hi == m_local)
        x_w = hidden_states if is_full else hidden_states[lo:hi].contiguous()
        wts_w = topk_weights if is_full else topk_weights[lo:hi].contiguous()
        ids_w = topk_ids if is_full else topk_ids[lo:hi].contiguous()
        out_w = out_buf if is_full else out_buf[lo:hi]
        w_cap = None if max_send_slots_hint is None else min(m_w * top_k, int(max_send_slots_hint))
        n_slot_b = max(1, m_wt * top_k)
        # Reuse pooled (r_meta, s_meta) per wave index (zero aliasing across nw>=3 waves; drained before return).
        while len(ws.bw_ce_r_meta) <= w_idx:
            ws.bw_ce_r_meta.append(None)
            ws.bw_ce_s_meta.append(None)
        while len(ws.bw_ce_dedup_bufs) <= w_idx:
            ws.bw_ce_dedup_bufs.append([None, None, None, None])
        dedup_pool = ws.bw_ce_dedup_bufs[w_idx]
        rm_buf = ws.bw_ce_r_meta[w_idx]
        if rm_buf is None or rm_buf.shape[0] < n_slot_b or rm_buf.device != dev:
            rm_buf = torch.empty((n_slot_b, 4), dtype=torch.int32, device=dev)
            ws.bw_ce_r_meta[w_idx] = rm_buf
        r_meta = rm_buf[:n_slot_b]
        send_slot_cap = max(1, w_cap if w_cap is not None else m_w * top_k)
        sm_buf = ws.bw_ce_s_meta[w_idx]
        if sm_buf is None or sm_buf.shape[0] < send_slot_cap or sm_buf.device != dev:
            sm_buf = torch.empty((send_slot_cap, 4), dtype=torch.int32, device=dev)
            ws.bw_ce_s_meta[w_idx] = sm_buf
        s_meta = sm_buf[:send_slot_cap]
        stage_cand = ce.send_stage[s_idx] if (s_idx >= 0 and use_prequant_dispatch) else None
        pre_write_fn = (
            (lambda _si=s_idx: _acquire_send_stage(_si))
            if stage_cand is not None
            else None
        )
        # Skip x_fp8_packed prealloc when fusing into CE send_stage; fallback allocates on demand.
        x_fp8_p = (
            None
            if stage_cand is not None
            else (
                torch.empty((m_w, rb_disp), dtype=torch.uint8, device=dev)
                if (use_prequant_dispatch and m_w > 0)
                else (ws.dummy_u8 if use_prequant_dispatch else None)
            )
        )
        ms = w_idx & 1
        ce_box: list[Any] = []
        # R16NOSM proved R11 p16/p8 overlap + R16 Latin-square CE stagger beats slot_meta_push
        # on B200, NVL72, and 4xGB300 EP4 across all 4 modes (0-ULP=0, zero slot_meta race surface).
        use_cute_slot_meta = False
        ce_meta_box: list[Any] | None = [] if use_cute_slot_meta else None
        d_tup = _stream_dedup_dispatch_wave(
            ws, x_w, wts_w, ids_w,
            m_wave_total=m_wt,
            local_experts=local_experts,
            need_weights=disp_need_weights,
            need_bwd_meta=disp_need_bwd_meta,
            is_capturing=False,
            exact_recv_bounds=False,
            max_send_slots_hint=w_cap,
            overlap_mode=False,
            prealloc_bufs=(ws.dummy_u8, r_meta, s_meta, x_fp8_p),
            store_slot_k=disp_store_slot_k,
            prequant_fp8=use_prequant_dispatch,
            ce_h_meta_out=ce.h_meta[ms],
            ce_meta_d2h_ev=ce.ev_meta_d2h[ms],
            ce_skip_payload=True,
            ce_out_box=ce_box,
            ce_slot_meta_box=ce_meta_box,
            ce_send_stage_out=stage_cand,
            ce_send_stage_pre_write_fn=pre_write_fn,
            ce_quant_max_ctas=(
                16
                if (
                    ep_size >= 8
                    and w0_comm_stream is not None
                    and nw >= 3
                    and fp8_w8a8
                    and n_sms_ce >= 48
                    and w_idx >= 1
                    and not is_sm103(dev)
                )
                else 0
            ),
            dedup_pool=dedup_pool,
            stream_ptr=(use_s_ptr if use_s_ptr else main_s_ptr),
            cur_stream=(use_stream if use_stream is not None else main_stream),
            dev_idx=dev_idx,
        )
        ce_src, packed_in_stage = ce_box[0]
        send_meta_src = ce_meta_box[0] if ce_meta_box else None
        meta_via_ce = False
        m_slot = -1
        m_epoch = 0
        m_slot_cand = _BW_CE_MAX_PAYLOAD_SLOTS + ms
        if (
            send_meta_src is not None
            and use_cute_slot_meta
            and ce.n_meta_slots >= _BW_CE_MAX_META_SLOTS
            and (m_wt * top_k * 16) <= ce.meta_cap
            and ce.peer_slot_ptrs_dev[m_slot_cand] is not None
            and ce.peer_sig_ptrs_dev is not None
            and ce.local_sig_i32 is not None
            and ce.epochs[m_slot_cand] < _CE_MAX_SAFE_EPOCH
        ):
            # Guard self CTA from overwriting ce.slot_u8[m_slot] while prior wave's remote_leaf reads it.
            cur_st_m = torch.cuda.current_stream(dev)
            if ce._cons_done_rec[m_slot_cand]:
                cur_st_m.wait_event(ce.ev_cons_done[m_slot_cand])
            # Fire 1-CTA/peer 1-hop slot_meta push immediately on the prep stream (reads smat on GPU),
            # overlapping completely with W13(w-1) / w_quant so _ce_wait_all finishes in ~2us.
            p_dst_m = ce.peer_slot_ptrs_dev[m_slot_cand]
            p_sig_m = ce.peer_sig_ptrs_dev
            assert p_dst_m is not None and p_sig_m is not None
            prev_ack_m = ce.ack_target[m_slot_cand]
            ce.epochs[m_slot_cand] += 1
            ev_val_m = ce.epochs[m_slot_cand]
            ce.ack_target[m_slot_cand] = ev_val_m
            with torch.cuda.device(dev):
                _get_sm100_ep_1hop_slot_meta_push_runner(ep_size)(
                    int(send_meta_src.data_ptr()),
                    int(d_tup[2].data_ptr()),
                    p_dst_m, p_sig_m, rk,
                    ce._sig_off_for_slot(m_slot_cand),
                    ce._ack_off_for_slot(m_slot_cand),
                    prev_ack_m, ev_val_m,
                )
            nonlocal ce_used
            ce_used = True
            meta_via_ce = True
            m_slot = m_slot_cand
            m_epoch = ev_val_m
        return {
            "w": w_idx, "lo": lo, "hi": hi, "m_w": m_w, "m_wt": m_wt,
            "out_w": out_w, "w_cap": w_cap, "ms": ms, "d": d_tup,
            "disp_src": (None if packed_in_stage else ce_src),
            "stage_buf": (ce_src if packed_in_stage else None),
            "packed_in_stage": bool(packed_in_stage),
            "s_idx": (s_idx if packed_in_stage else -1),
            "disp_via_ce": False, "d_slot": -1, "d_idx": -1, "sched": None, "x_uniq_fb": None,
            "meta_via_ce": meta_via_ce, "m_slot": m_slot, "m_epoch": m_epoch,
            "send_meta_src": send_meta_src, "meta_sched": None,
        }

    def _pack_send_stage(rec: dict[str, Any], wait_ev: torch.cuda.Event | None, s_idx: int = -1) -> None:
        cur_st = torch.cuda.current_stream(dev)
        if rec["m_w"] <= 0 or rec["packed_in_stage"]:
            if wait_ev is not None:
                wait_ev.record(cur_st)
            return
        use_s_idx = s_idx if s_idx >= 0 else (rec["s_idx"] if rec["s_idx"] >= 0 else (rec["w"] % ce.n_send_stages))
        stage_buf = _acquire_send_stage(use_s_idx)
        d = rec["d"]
        disp_src = rec["disp_src"]
        assert disp_src is not None
        tip = d[14]
        rec_send_cap = min(rec["w_cap"] if rec["w_cap"] is not None else rec["m_w"] * top_k, rec["m_w"] * ep_size)
        use_cute_pack = (
            is_sm100(dev)
            and 1 <= ep_size <= 8
            and rb_disp > 0
            and (rb_disp & 15) == 0
            and (disp_src.data_ptr() & 15) == 0
            and (stage_buf.data_ptr() & 15) == 0
            and tip.dtype == torch.int32
            and tip.is_contiguous()
            and tip.numel() >= rec["m_w"] * ep_size
            and stage_buf.numel() >= rec_send_cap * rb_disp
        )
        if use_cute_pack:
            grid_pk = max(1, min((rec["m_w"] + 7) // 8, n_sms_ce * 8))
            with torch.cuda.device(dev):
                _get_sm100_ce_pack_tok_scatter_runner()(
                    ws.dummy_u8,
                    disp_src.data_ptr(),
                    tip.data_ptr(),
                    stage_buf.data_ptr(),
                    rec["m_w"],
                    ep_size,
                    rb_disp,
                    grid_pk,
                )
        else:
            src_i32 = disp_src.view(torch.uint8).view(-1).view(torch.int32)
            dst_i32 = stage_buf.view(torch.int32)
            _launch_triton_cached(
                _ep_ce_gather_rows_kernel,
                ("ce_gather", dev_idx, ep_size, row_i32_disp, block_c_disp),
                gather_grid,
                dev,
                (src_i32, d[4], dst_i32, d[5], d[6]),
                dict(EP_SIZE=ep_size, ROW_I32=row_i32_disp, BLOCK_C=block_c_disp, num_warps=4),
                stream_ptr=int(cur_st.cuda_stream),
            )
        rec["s_idx"] = use_s_idx
        rec["stage_buf"] = stage_buf
        rec["packed_in_stage"] = True
        if wait_ev is not None:
            wait_ev.record(cur_st)

    def _sync_sched(rec: dict[str, Any]) -> tuple[Any, ...]:
        ms = rec["ms"]
        ce.ev_meta_d2h[ms].synchronize()  # host-sync-ok: tiny pinned EPxEP matrix hidden behind compute
        m_vals = ce.h_meta[ms].tolist()  # host-sync-ok: pinned CPU list after ev_meta_d2h sync
        sched = _parse_ce_meta_matrix(m_vals, ep_size, rk, rb_disp, rb_comb)
        rec["sched"] = sched
        rec["meta_sched"] = _parse_ce_slot_meta_matrix(m_vals, ep_size, rk)
        return sched

    def _launch_ce_slot_meta(rec: dict[str, Any]) -> None:
        nonlocal ce_used
        # If early GPU-meta push already fired and ce.ensure_buffers did not relayout (epoch unchanged), keep it.
        if rec["meta_via_ce"] and ce.epochs[rec["m_slot"]] == rec["m_epoch"] and rec["m_epoch"] > 0:
            rec["send_meta_src"] = None
            return
        if rec["send_meta_src"] is None:
            return
        ms = rec["ms"]
        m_slot = _BW_CE_MAX_PAYLOAD_SLOTS + ms
        p_dst_dev = ce.peer_slot_ptrs_dev[m_slot]
        p_sig_dev = ce.peer_sig_ptrs_dev
        if (
            ep_size not in (4, 8)
            or not is_sm100(dev)
            or p_dst_dev is None
            or p_sig_dev is None
            or ce.local_sig_i32 is None
            or ce.epochs[m_slot] >= _CE_MAX_SAFE_EPOCH
        ):
            rec["meta_via_ce"] = False
            _fallback_sm_slot_meta(rec)
            return
        prev_ack_m = ce.ack_target[m_slot]
        ce.epochs[m_slot] += 1
        ev_val_m = ce.epochs[m_slot]
        ce.ack_target[m_slot] = ev_val_m
        src_t = rec["send_meta_src"]
        src_t.record_stream(main_stream)
        _get_sm100_ep_1hop_slot_meta_push_runner(ep_size)(
            int(src_t.data_ptr()),
            int(rec["d"][2].data_ptr()),
            p_dst_dev, p_sig_dev, rk,
            ce._sig_off_for_slot(m_slot),
            ce._ack_off_for_slot(m_slot),
            prev_ack_m, ev_val_m,
        )
        ce_used = True
        rec["meta_via_ce"] = True
        rec["m_slot"] = m_slot
        rec["m_epoch"] = ev_val_m
        rec["send_meta_src"] = None

    def _fallback_sm_slot_meta(rec: dict[str, Any]) -> None:
        src_t = rec["send_meta_src"]
        if rec["meta_via_ce"] or src_t is None:
            return
        d = rec["d"]
        _launch_p2p_stream_transfer(
            ws, src_t, d[1], d[7], d[8], d[11], d[12],
            row_bytes=16, src_idx=None, overlap_mode=False,
        )
        rec["send_meta_src"] = None

    def _sort_wave(rec: dict[str, Any]) -> tuple[Any, ...]:
        d = rec["d"]
        if rec["meta_via_ce"]:
            m_slot = rec["m_slot"]
            assert ce.local_sig_i32 is not None
            _launch_triton_cached(
                _ce_wait_all_kernel,
                ("ce_wait_all", dev_idx, rk, ep_size),
                (1,),
                dev,
                (ce.local_sig_i32, ce._sig_off_for_slot(m_slot) >> 2, int(ce.ack_target[m_slot])),  # host-sync-ok: CPU list element
                dict(RANK=rk, EP_SIZE=ep_size, num_warps=1),
                stream_ptr=main_s_ptr,
            )
            m_recv_rk = int(rec["meta_sched"][5])  # host-sync-ok: CPU tuple element
            n_rs = max(1, m_recv_rk)
            u8_m = ce.slot_u8[m_slot]
            assert u8_m is not None
            r_meta_ce = u8_m[: n_rs * 16].view(torch.int32).view(n_rs, 4)
            d_list = list(d)
            d_list[1] = r_meta_ce
            d_list[16] = n_rs
            d = tuple(d_list)
            rec["d"] = d
        if fp8_w8a8:
            m_pad_w = _fp8_padded_rows_bound(d[16], local_experts, fp8_align)
            return _stream_sort_recv_slots_fp8(
                d[1], d[3], d[11], d[12], d[10],
                n_recv_tok_buf=d[15], n_recv_slot_buf=d[16],
                local_experts=local_experts, ep_size=ep_size,
                store_scores=False, need_tok_bounds=True,
                fp8_align=fp8_align, fp8_swq_bm=fp8_swq_bm,
                store_fp8_padded_tok=bool(
                    use_prequant_dispatch and not _can_use_sm100_fp8_prequant_gather(dev, hidden)
                ),
                m_padded=m_pad_w,
                sort_pool=sort_pool,
                stream_ptr=main_s_ptr,
                dev_idx=dev_idx,
            )
        return _stream_sort_recv_slots(
            d[1], d[3], d[11], d[12], d[10],
            n_recv_tok_buf=d[15], n_recv_slot_buf=d[16],
            local_experts=local_experts, ep_size=ep_size,
            store_scores=False, need_tok_bounds=True,
        )

    def _sm_disp_payload(rec: dict[str, Any]) -> None:
        d = rec["d"]
        n_rt = max(1, rec["m_wt"])
        x_u = (
            torch.empty((n_rt, rb_disp), dtype=torch.uint8, device=dev)
            if use_prequant_dispatch
            else torch.empty((n_rt, hidden), dtype=torch.bfloat16, device=dev)
        )
        if rec["packed_in_stage"] and rec["stage_buf"] is not None:
            _launch_p2p_stream_transfer(
                ws, rec["stage_buf"], x_u, d[5], d[6], d[9], d[10],
                row_bytes=rb_disp, src_idx=None, overlap_mode=False,
            )
            rec["stage_buf"] = None
        else:
            _launch_p2p_stream_transfer(
                ws, rec["disp_src"], x_u, d[5], d[6], d[9], d[10],
                row_bytes=rb_disp, src_idx=d[4], overlap_mode=False,
            )
        rec["x_uniq_fb"] = x_u
        rec["disp_src"] = None

    def _launch_ce_disp(rec: dict[str, Any], wait_ev: torch.cuda.Event | None) -> None:
        nonlocal ce_used
        sched = rec["sched"]
        assert sched is not None
        d_sc, d_ss, acc_d, d_peer_off, d_self_off = sched[0], sched[1], sched[2], sched[3], sched[4]
        d_idx = rec["w"] % ce.n_disp_slots
        d_slot = d_idx
        rec["d_idx"] = d_idx
        rec["d_slot"] = d_slot
        rec["disp_via_ce"] = True
        s_idx = rec["s_idx"]
        stage_buf = rec["stage_buf"]
        assert stage_buf is not None or acc_d == 0
        src_ptr = int(stage_buf.data_ptr()) if acc_d > 0 else int(ws.dummy_u8.data_ptr())
        send_done_ev = ce.ev_send_stage_done[s_idx] if (acc_d > 0 and s_idx >= 0) else None
        ce.launch_1hop(
            slot=d_slot,
            src_ptr=src_ptr,
            sc=d_sc, ss=d_ss,
            peer_off_bytes=d_peer_off, self_dst_off_bytes=d_self_off,
            row_bytes=rb_disp,
            wait_ev=wait_ev,
            send_done_ev=send_done_ev,
            extra_send_done_ev=ce.ev_disp_send_done[d_idx],
            done_ev=ce.ev_disp_done[d_idx],
        )
        if acc_d > 0 and s_idx >= 0:
            ce._send_stage_used[s_idx] = True
            pending_ce_stage_by_slot[s_idx].append(stage_buf)
        rec["stage_buf"] = None
        ce_used = True
        rec["disp_src"] = None

    def _run_home_combine(rec: dict[str, Any], y_back: torch.Tensor) -> None:
        nonlocal shared_pending
        if rec["m_w"] > 0:
            if shared_pending:
                _join_deferred_shared_leaves(shared_leaves, shared_overlap_ctx, main_stream)
                shared_pending = False
            _run_home_leaf_combine_k10(
                y_back, rec["d"][14], shared_leaves, rec["out_w"],
                lo=rec["lo"], m_w=rec["m_w"], m_local=m_local,
                hidden=hidden, ep_size=ep_size,
                ep_tree_leaves=ep_tree_leaves, leaves_per_rank=leaves_per_rank,
                multi_leaf_out=multi_leaf_out,
                stream_ptr=main_s_ptr,
                dev_idx=dev_idx,
            )
        if on_wave_out_done is not None:
            on_wave_out_done(rec["lo"], rec["hi"])

    def _finish_prev_comb(p_comb: dict[str, Any]) -> None:
        c_idx = p_comb["c_idx"]
        c_slot = p_comb["c_slot"]
        main_stream.wait_event(ce.ev_comb_done[c_idx])
        pending_ce_y_by_slot[c_idx].clear()
        p_rec = p_comb["rec"]
        n_rc = max(1, p_comb["n_recv_comb"])
        if p_rec["m_w"] > 0:
            u8_c = ce.slot_u8[c_slot]
            assert u8_c is not None
            yb = u8_c[: n_rc * rb_comb].view(torch.bfloat16).view(n_rc, leaves_per_rank, hidden)
            _run_home_combine(p_rec, yb)
        elif on_wave_out_done is not None:
            on_wave_out_done(p_rec["lo"], p_rec["hi"])
        ce.release_slot(c_slot, main_stream)

    def _gemm_and_leaf(
        rec: dict[str, Any],
        sort_state: tuple[Any, ...],
        rel_w: bool,
        ovl_w13_sms: int = 0,
        tail_on_split_done: Callable[[torch.Tensor], None] | None = None,
        tail_u_split: int = 0,
        tail_split_resolve_fn: Callable[[], tuple[Callable[[torch.Tensor], None] | None, int]] | None = None,
    ) -> torch.Tensor:
        nonlocal fp8_weights
        d = rec["d"]
        sched = rec["sched"]
        assert sched is not None
        d_recv_rk = int(sched[5])  # host-sync-ok: CPU tuple element
        if rec["disp_via_ce"]:
            d_slot = rec["d_slot"]
            main_stream.wait_event(ce.ev_disp_done[rec["d_idx"]])
            n_rt = max(1, d_recv_rk)
            u8_d = ce.slot_u8[d_slot]
            assert u8_d is not None
            if use_prequant_dispatch:
                x_u = u8_d[: n_rt * rb_disp].view(n_rt, rb_disp)
            else:
                x_u = u8_d[: n_rt * rb_disp].view(torch.bfloat16).view(n_rt, hidden)
        else:
            n_rt = d[15]
            x_u = rec["x_uniq_fb"]
            rec["x_uniq_fb"] = None
        empty_recv = (d_recv_rk == 0)
        cur_pool = sorted_out_pool_box[0]
        need_out_rows = (
            _fp8_padded_rows_bound(d[16], local_experts, fp8_align)
            if fp8_w8a8 else d[16]
        )
        x_box: list[torch.Tensor | None] | None = None
        if fp8_w8a8 and not empty_recv:
            x_box = [x_u]
            x_u = None  # type: ignore[assignment]
        ys, ysi, bi, _, lm = _stream_local_moe_forward_sorted(
            x_u, gate_up_weight, down_weight, None,
            d[3], d[11], d[12], d[10],
            n_recv_tok_buf=n_rt, n_recv_slot_buf=d[16], ep_size=ep_size,
            store_scores=False, need_tok_bounds=True, empty_local_recv=empty_recv,
            precomputed_sort=(None if empty_recv else sort_state),
            sorted_out_buf=(
                cur_pool if (cur_pool is not None and cur_pool.shape[0] >= need_out_rows) else None
            ),
            sorted_out_pool_box=(sorted_out_pool_box if cur_pool is None else None),
            sorted_out_pool_rows=max_sorted_out_rows,
            fp8_weights=fp8_weights, fp8_use_ue8m0=fp8_use_ue8m0,
            fp8_align=fp8_align, fp8_swq_bm=fp8_swq_bm,
            fp8_prequant_x=use_prequant_dispatch, hidden_override=hidden,
            x_uniq_box=x_box, release_fp8_weights=rel_w,
            overlap_dg_sms=ovl_w13_sms, overlap_dg_w2_sms=ovl_w13_sms,
            stream_ptr=main_s_ptr,
            dev_idx=dev_idx,
            scale_ws_box=scale_ws_box,
        )
        del x_box, cur_pool
        if rel_w:
            fp8_weights = None
        if tail_split_resolve_fn is not None:
            # Run cross-rank consensus AFTER W13+QA2+W2 are queued (~980us GPU work hides TCP RTT on NVL72).
            tail_on_split_done, tail_u_split = tail_split_resolve_fn()
        if empty_recv:
            del ys, ysi, bi
            return torch.zeros((1, leaves_per_rank, hidden), dtype=torch.bfloat16, device=dev)
        yl = remote_leaf_fn(
            ys, ysi, d[1], lm[3], d[3],
            n_recv_tok_buf=n_rt, hidden=hidden, local_experts=local_experts,
            leaves_per_rank=leaves_per_rank, empty_local_recv=False,
            on_split_done=tail_on_split_done, u_split=tail_u_split,
        )
        del ys, ysi, bi
        return yl

    def _sm_combine(rec: dict[str, Any], yl: torch.Tensor) -> None:
        d = rec["d"]
        m_w = rec["m_w"]
        n_st = max(1, min(m_w * ep_size, rec["w_cap"] if rec["w_cap"] is not None else m_w * top_k))
        yb = torch.empty((n_st, leaves_per_rank, hidden), dtype=torch.bfloat16, device=dev)
        _launch_p2p_stream_transfer(
            ws, yl, yb, d[9], d[10], d[5], d[6],
            row_bytes=rb_comb, src_idx=None, overlap_mode=False,
        )
        _run_home_combine(rec, yb)

    try:
        # Wave 0 prologue: for single-node BF16 (no w13_q+w2_q, fast intra-node s0 D2H), use 128-CTA 1-hop
        # direct SM P2P disp(0) with src_idx gather. On cross-host FABRIC or FP8, keep 94-CTA SM_disp(0).
        cand_sm1hop_disp0 = (
            ep_size == 8
            and not fp8_w8a8
            and not getattr(ws.pool, "is_cross_host", False)
            and is_sm100(dev)
            and ce.ready()
            and ce.n_disp_slots >= 1
            and w0_comm_stream is not None
            and (rb_disp & 31) == 0
            and ce.peer_slot_ptrs_dev[0] is not None
            and ce.peer_sig_ptrs_dev is not None
            and ce.slot_u8[0] is not None
            and ce.sm1hop_epoch < _CE_MAX_SAFE_EPOCH
            and ce.epochs[0] < _CE_MAX_SAFE_EPOCH
        )
        s0: tuple[Any, ...] | None = None
        ce_pool_ok = True
        used_sm1hop_disp0 = False
        cur_rec = _prep_meta(0)
        if cand_sm1hop_disp0:
            src_t = cur_rec["disp_src"]
            disp0_al32 = (src_t is None) or ((int(src_t.data_ptr()) & 31) == 0)
            if not all(v == 1 for v in ws.shm.exchange(1 if disp0_al32 else 0)):
                cand_sm1hop_disp0 = False
        if cand_sm1hop_disp0:
            # Record ev_w0_go before s0 D2H sync so intra-node BF16 SM_1HOP_DISP(0) fires immediately.
            ev_w0_go_pre = ce.ev_w0_go
            ev_w0_go_pre.record(main_stream)
            s0 = _sync_sched(cur_rec)
            max_d0, max_s0, max_c0 = int(s0[6]), int(s0[7]), int(s0[14])  # host-sync-ok: CPU tuple elements
            max_m0 = int(cur_rec["meta_sched"][6])  # host-sync-ok: CPU tuple element
            send_need_0 = max(max_s0, max_send_tok_all * rb_disp)
            ce_pool_ok = ce.ensure_buffers(max_d0, max_c0, send_need_0, max_m0)
            if (
                ce_pool_ok
                and max_d0 <= ce.disp_cap
                and ce.n_disp_slots >= 1
                and ce.peer_slot_ptrs_dev[0] is not None
                and ce.peer_sig_ptrs_dev is not None
                and ce.slot_u8[0] is not None
                and ce.sm1hop_epoch < _CE_MAX_SAFE_EPOCH
                and ce.epochs[0] < _CE_MAX_SAFE_EPOCH
            ):
                if ce.n_meta_slots >= _BW_CE_MAX_META_SLOTS and max_m0 <= ce.meta_cap:
                    _launch_ce_slot_meta(cur_rec)
                else:
                    _fallback_sm_slot_meta(cur_rec)
                d0 = cur_rec["d"]
                d_sc, d_ss, acc_d = s0[0], s0[1], s0[2]
                d_po = list(s0[3])
                d_po[rk] = s0[4]
                prev_ack_d = ce.ack_target[0]
                ce.epochs[0] += 1
                ev_val_d = ce.epochs[0]
                ce.sm1hop_epoch += 1
                sh_ep_d = ce.sm1hop_epoch
                ack_slot_off_d = _BW_CE_ACK_BASE_OFF
                p_dst_dev_d = ce.peer_slot_ptrs_dev[0]
                p_sig_dev_d = ce.peer_sig_ptrs_dev
                assert p_dst_dev_d is not None and p_sig_dev_d is not None
                src_t = cur_rec["disp_src"]
                src_ptr_d = int(src_t.data_ptr()) if (acc_d > 0 and src_t is not None) else int(ws.dummy_u8.data_ptr())
                w0_comm_ev = ce.ev_disp_done[0]
                for _t in (src_t, d0[4], p_dst_dev_d, p_sig_dev_d):
                    if isinstance(_t, torch.Tensor) and _t.is_cuda:
                        w0_comm_keep.append(_t)
                w0_comm_stream.wait_event(ev_w0_go_pre)
                try:
                    with torch.cuda.stream(w0_comm_stream):
                        idx_ptr_d = int(d0[4].data_ptr()) if acc_d > 0 else int(ws.dummy_i32.data_ptr())
                        _get_sm100_ep_1hop_disp_src_idx_ep8_runner()(
                            src_ptr_d, idx_ptr_d, p_dst_dev_d, p_sig_dev_d, rk, rb_disp,
                            ack_slot_off_d, prev_ack_d, sh_ep_d, d_sc, d_ss, d_po,
                        )
                finally:
                    w0_comm_ev.record(w0_comm_stream)
                ce.ack_target[0] = ev_val_d
                ce_used = True
                cur_rec["disp_via_ce"] = True
                cur_rec["d_slot"] = 0
                cur_rec["d_idx"] = 0
                cur_rec["stage_buf"] = None
                cur_rec["disp_src"] = None
                used_sm1hop_disp0 = True
        if not used_sm1hop_disp0:
            if ep_size in (4, 8) and w0_comm_stream is not None and (fp8_w8a8 or shared_leaves_fn is not None):
                ev_w0_go = ce.ev_w0_go
                ev_w0_go.record(main_stream)
                w0_comm_ev = ce.ev_w0_comm
                d0 = cur_rec["d"]
                src0 = cur_rec["disp_src"] if not cur_rec["packed_in_stage"] else cur_rec["stage_buf"]
                for _t in (src0, d0[4], d0[5], d0[6], d0[9], d0[10]):
                    if isinstance(_t, torch.Tensor) and _t.is_cuda:
                        w0_comm_keep.append(_t)
                w0_comm_stream.wait_event(ev_w0_go)
                try:
                    with torch.cuda.stream(w0_comm_stream):
                        _sm_disp_payload(cur_rec)
                        if cur_rec["x_uniq_fb"] is not None:
                            w0_comm_keep.append(cur_rec["x_uniq_fb"])
                finally:
                    w0_comm_ev.record(w0_comm_stream)
            else:
                _sm_disp_payload(cur_rec)
            if fp8_w8a8 and fp8_weights is None:
                w13_f, w13_s = _prepare_single_fp8_weight(gate_up_weight, use_ue8m0=fp8_use_ue8m0)
                w2_f, w2_s = _prepare_single_fp8_weight(down_weight, use_ue8m0=fp8_use_ue8m0)
                fp8_weights = [w13_f, w13_s, w2_f, w2_s]
                del w13_f, w13_s, w2_f, w2_s
            if s0 is None:
                s0 = _sync_sched(cur_rec)
                max_d0, max_s0, max_c0 = int(s0[6]), int(s0[7]), int(s0[14])  # host-sync-ok: CPU tuple elements
                max_m0 = int(cur_rec["meta_sched"][6])  # host-sync-ok: CPU tuple element
                send_need_0 = max(max_s0, max_send_tok_all * rb_disp)
                ce_pool_ok = ce.ensure_buffers(max_d0, max_c0, send_need_0, max_m0)
            if ce_pool_ok and ce.n_meta_slots >= _BW_CE_MAX_META_SLOTS and int(cur_rec["meta_sched"][6]) <= ce.meta_cap:  # host-sync-ok: CPU tuple element
                _launch_ce_slot_meta(cur_rec)
            else:
                _fallback_sm_slot_meta(cur_rec)
        if not ce_pool_ok:
            if w0_comm_ev is not None:
                main_stream.wait_event(w0_comm_ev)
                w0_comm_ev = None
                w0_comm_keep.clear()
            if len(ws.bw_ce_skip_shapes) < _BW_CE_SKIP_SHAPES_CAP:
                ws.bw_ce_skip_shapes.add(bw_ce_shape_key)
            if shared_leaves is None and shared_leaves_fn is not None and m_local > 0:
                shared_leaves, shared_pending = _launch_deferred_shared_leaves(
                    shared_leaves_fn, shared_overlap_ctx, main_stream,
                )
            for w in range(nw):
                s_st = _sort_wave(cur_rec)
                yl_w = _gemm_and_leaf(cur_rec, s_st, rel_w=(w == nw - 1))
                del s_st
                _sm_combine(cur_rec, yl_w)
                del yl_w
                cur_rec["d"] = None
                if w + 1 < nw:
                    cur_rec = _prep_meta(w + 1)
                    _sync_sched(cur_rec)
                    _sm_disp_payload(cur_rec)
            if shared_mlp_fn is not None:
                sh_out, sh_saved = _unpack_shared_mlp_result(shared_mlp_fn())
                if m_local > 0:
                    out_buf.add_(sh_out)
                if shared_mlp_saved_out is not None and sh_saved:
                    shared_mlp_saved_out.extend(sh_saved)
            return out_buf

        if shared_leaves is None and shared_leaves_fn is not None and m_local > 0:
            shared_leaves, shared_pending = _launch_deferred_shared_leaves(
                shared_leaves_fn, shared_overlap_ctx, main_stream,
            )
            _validate_ep_tree_args(
                ep_tree_leaves, shared_leaves,
                m_local=m_local, hidden=hidden, top_k=top_k,
                e_total=e_total, device=dev, dtype=hidden_states.dtype,
            )
        cur_sort = _sort_wave(cur_rec)
        if w0_comm_ev is not None:
            main_stream.wait_event(w0_comm_ev)
            w0_comm_ev = None
            w0_comm_keep.clear()
        prev_comb_rec: dict[str, Any] | None = None
        async_prep = bool(ep_size >= 4 and w0_comm_stream is not None and nw >= 2 and fp8_w8a8)
        ev_prep_done: torch.cuda.Event | None = None
        if async_prep:
            ev_in_ready = ce.ev_in_ready
            ev_in_ready.record(main_stream)
            w0_comm_stream.wait_event(ev_in_ready)
            for _t in (hidden_states, topk_weights, topk_ids):
                if isinstance(_t, torch.Tensor) and _t.is_cuda:
                    w0_comm_keep.append(_t)

        for w in range(nw):
            next_rec: dict[str, Any] | None = None
            ev_go_next: torch.cuda.Event | None = None
            next_s_idx = -1
            s_next: tuple[Any, ...] | None = None

            def _launch_next_prep() -> None:
                nonlocal next_rec, ev_go_next, next_s_idx, ev_prep_done
                if w + 1 >= nw:
                    return
                next_s_idx = (w + 1) % ce.n_send_stages
                ev_go_next = ce.ev_go_slot[(w + 1) % ce.n_disp_slots]
                if async_prep:
                    assert w0_comm_stream is not None
                    ev_prep_done = ce.ev_prep_done[(w + 1) & 1]
                    try:
                        with torch.cuda.stream(w0_comm_stream):
                            next_rec = _prep_meta(w + 1, s_idx=next_s_idx, use_stream=w0_comm_stream, use_s_ptr=w0_comm_s_ptr)
                            _pack_send_stage(next_rec, ev_go_next, s_idx=next_s_idx)
                    finally:
                        ev_prep_done.record(w0_comm_stream)
                else:
                    next_rec = _prep_meta(w + 1, s_idx=next_s_idx, use_stream=main_stream, use_s_ptr=main_s_ptr)
                    _pack_send_stage(next_rec, ev_go_next, s_idx=next_s_idx)

            def _wait_next_prep() -> None:
                nonlocal ev_prep_done
                if ev_prep_done is None:
                    return
                main_stream.wait_event(ev_prep_done)
                ev_prep_done = None
                if next_rec is not None:
                    d_nxt = next_rec.get("d")
                    if isinstance(d_nxt, (tuple, list)):
                        for _t in d_nxt:
                            if isinstance(_t, torch.Tensor) and _t.is_cuda:
                                w0_comm_keep.append(_t)
                    for _k in ("disp_src", "out_w", "send_meta_src"):
                        _t = next_rec.get(_k)
                        if isinstance(_t, torch.Tensor) and _t.is_cuda:
                            w0_comm_keep.append(_t)

            def _dispatch_next(allow_resize: bool) -> bool:
                nonlocal prev_comb_rec, s_next
                if next_rec is None:
                    return False
                if s_next is None:
                    s_next = _sync_sched(next_rec)
                max_d_n, max_s_n, max_c_n = int(s_next[6]), int(s_next[7]), int(s_next[14])  # host-sync-ok: CPU tuple elements
                max_m_n = int(next_rec["meta_sched"][6])  # host-sync-ok: CPU tuple element
                if (
                    max_d_n > ce.disp_cap
                    or max_c_n > ce.comb_cap
                    or max_s_n > ce.send_stage_cap
                    or max_m_n > ce.meta_cap
                    or ce.n_meta_slots < _BW_CE_MAX_META_SLOTS
                ):
                    if not allow_resize:
                        return True
                    _wait_next_prep()
                    if prev_comb_rec is not None:
                        _finish_prev_comb(prev_comb_rec)
                        prev_comb_rec = None
                    if ce.ensure_buffers(max_d_n, max_c_n, max(max_s_n, max_send_tok_all * rb_disp), max_m_n):
                        if ce.n_meta_slots >= _BW_CE_MAX_META_SLOTS and max_m_n <= ce.meta_cap:
                            _launch_ce_slot_meta(next_rec)
                        else:
                            _fallback_sm_slot_meta(next_rec)
                        if not next_rec["packed_in_stage"]:
                            _pack_send_stage(next_rec, ev_go_next, s_idx=(w + 1) % ce.n_send_stages)
                        _launch_ce_disp(next_rec, ev_go_next)
                    else:
                        _fallback_sm_slot_meta(next_rec)
                        _sm_disp_payload(next_rec)
                else:
                    _launch_ce_slot_meta(next_rec)
                    _launch_ce_disp(next_rec, ev_go_next)
                return False

            if not async_prep or (w == 0 and nw >= 3):
                _launch_next_prep()

            # Reserve 16 SMs on W13/W2 when async prep's STREAM_R(g=16) runs concurrently (fixes 20/20
            # DG_GEMM >480us preemption spikes from 148-CTA 2-CTA-cluster vs STREAM_R on B200 nw>=3).
            ovl_w13_sms = (
                max(16, (n_sms_ce - 16) & ~3)
                if (
                    async_prep
                    and n_sms_ce >= 48
                    and ((nw == 2 and w == 0) or (nw >= 3 and w < nw - 2 and not is_sm103(dev)))
                )
                else 0
            )
            # R7/R12: On tail wave (nw-1), split RLEAF into [0, u_split) -> 0-SM CE_comb(2a)
            # overlapped with RLEAF(2b) + hleaf(nw-2), then wide SM_1HOP_comb(2b) sends peers >= split_p.
            # NVL72 cross-host puts all 4 intra-node peers on CE (split_p=4); B200 keeps 3; EP4 uses 2.
            sched_pre = cur_rec["sched"]
            tail_split_p = 2 if ep_size == 4 else (4 if getattr(ws.pool, "is_cross_host", False) else 3)
            tail_c_idx = w % ce.n_comb_slots if ce.n_comb_slots > 0 else 0
            tail_c_slot = _BW_CE_MAX_DISP_SLOTS + tail_c_idx
            cand_tail_split = (
                w == nw - 1
                and nw >= 2
                and ep_size in (4, 8)
                and top_k == 10
                and leaves_per_rank == 1
                and (fp8_w8a8 or not getattr(ws.pool, "is_cross_host", False))
                and not (ep_size == 4 and shared_mlp_fn is not None)
                and ce.ready()
                and ce.n_comb_slots >= 2
                and is_sm100(dev)
                and w0_comm_stream is not None
                and sched_pre is not None
                and int(sched_pre[14]) <= ce.comb_cap  # host-sync-ok: CPU tuple element
                and (rb_comb & 31) == 0
                and ce.peer_slot_ptrs_dev[tail_c_slot] is not None
                and ce.peer_sig_ptrs_dev is not None
                and ce.slot_u8[tail_c_slot] is not None
                and ce.sm1hop_epoch < _CE_MAX_SAFE_EPOCH
                and ce.epochs[tail_c_slot] < _CE_MAX_SAFE_EPOCH
                and ce.comb_stream is not None
                and ce.comb_stream is not main_stream
            )
            do_tail_split = False
            tail_split_state: dict[str, Any] = {"launched": False, "prev_ack": 0, "ce_used_slot": False}

            def _fire_tail_ce_prefix(y_leaf_t: torch.Tensor) -> None:
                nonlocal ce_used
                if tail_split_state["launched"]:
                    return
                assert sched_pre is not None
                c_sc_p, c_ss_p = sched_pre[8], sched_pre[9]
                c_peer_p, c_self_p = sched_pre[11], sched_pre[12]
                sc_a = [c_sc_p[p] if p < tail_split_p else 0 for p in range(ep_size)]
                tail_split_state["prev_ack"] = ce.ack_target[tail_c_slot]
                tail_split_state["launched"] = True
                tail_split_state["ce_used_slot"] = True
                ev_go_a = ce.ev_go_slot[tail_c_slot]
                ev_go_a.record(main_stream)
                any_a = any(x > 0 for x in sc_a)
                if any_a:
                    pending_ce_y_by_slot[tail_c_idx].append(y_leaf_t)
                ce.launch_1hop(
                    slot=tail_c_slot,
                    src_ptr=(int(y_leaf_t.data_ptr()) if any_a else int(ws.dummy_u8.data_ptr())),
                    sc=sc_a, ss=c_ss_p,
                    peer_off_bytes=c_peer_p, self_dst_off_bytes=c_self_p,
                    row_bytes=rb_comb,
                    wait_ev=ev_go_a,
                    send_done_ev=ce.ev_comb_send_done[tail_c_idx],
                    done_ev=ce.ev_comb_done[tail_c_idx],
                )
                ce_used = True

            def _resolve_tail_split() -> tuple[Callable[[torch.Tensor], None] | None, int]:
                nonlocal do_tail_split
                # All cand_tail_split conditions are symmetric across ranks when CE buffers are ready.
                do_tail_split = bool(cand_tail_split)
                if not do_tail_split:
                    return None, 0
                u_sp = int(sched_pre[9][tail_split_p]) if sched_pre is not None else 0  # host-sync-ok: CPU tuple element
                return _fire_tail_ce_prefix, u_sp

            use_late_tail_resolve = (w == nw - 1 and ep_size in (4, 8) and nw >= 2)
            yl_w = _gemm_and_leaf(
                cur_rec, cur_sort, rel_w=(w == nw - 1), ovl_w13_sms=ovl_w13_sms,
                tail_split_resolve_fn=(_resolve_tail_split if use_late_tail_resolve else None),
            )
            if do_tail_split and not tail_split_state["launched"]:
                _fire_tail_ce_prefix(yl_w)
            cur_sort = None  # type: ignore[assignment]
            if async_prep and (w > 0 or nw == 2):
                _launch_next_prep()
            cur_d_slot = cur_rec["d_slot"]
            cur_disp_ce = cur_rec["disp_via_ce"]
            cur_m_slot = cur_rec["m_slot"]
            cur_meta_ce = cur_rec["meta_via_ce"]

            if next_rec is not None:
                _dispatch_next(allow_resize=True)

            if cur_disp_ce and ce.ready():
                ce.release_slot(cur_d_slot, main_stream)
            if cur_meta_ce and ce.peer_sig_ptrs_dev is not None:
                ce.ev_cons_done[cur_m_slot].record(main_stream)
                ce._cons_done_rec[cur_m_slot] = True
                _get_sm100_ep_ce_ack_all_runner(ep_size)(
                    ce.peer_sig_ptrs_dev, rk, ce._ack_off_for_slot(cur_m_slot), int(ce.ack_target[cur_m_slot]),  # host-sync-ok: CPU list element
                )

            # Queue combine[w] (zero-gather direct send of y_leaf_uniq!).
            # On EP4 with shared_mlp_fn, tail 0-SM CE_comb(nw-1) lets shared_mlp_fn use all 152 SMs.
            use_comb_ce = (w < nw - 1) or (ep_size == 4 and shared_mlp_fn is not None)
            sched_cur = cur_rec["sched"]
            assert sched_cur is not None
            if use_comb_ce and ce.ready() and int(sched_cur[14]) <= ce.comb_cap:  # host-sync-ok: CPU tuple element
                if prev_comb_rec is not None and ce.n_comb_slots < 2:
                    _finish_prev_comb(prev_comb_rec)
                    prev_comb_rec = None
                c_idx = w % ce.n_comb_slots
                c_slot = _BW_CE_MAX_DISP_SLOTS + c_idx
                c_sc, c_ss, acc_c = sched_cur[8], sched_cur[9], sched_cur[10]
                c_peer_off, c_self_off, n_rc = sched_cur[11], sched_cur[12], sched_cur[13]
                ev_go_c = ce.ev_go_slot[c_slot]
                ev_go_c.record(main_stream)
                # Always wait for full ev_disp_done (not local send_done): cuStreamWaitValue32
                # on shared CE otherwise lets CE_comb(w) starve CE_disp(w+1) (+652us d2 stall on B200).
                disp_prio_ev = (
                    ce.ev_disp_done[next_rec["d_idx"]]
                    if (
                        next_rec is not None
                        and next_rec["disp_via_ce"]
                        and ce.n_disp_slots >= 2
                        and ce.disp_stream is not ce.comb_stream
                    )
                    else None
                )
                ce.launch_1hop(
                    slot=c_slot,
                    src_ptr=(int(yl_w.data_ptr()) if acc_c > 0 else int(ws.dummy_u8.data_ptr())),
                    sc=c_sc, ss=c_ss,
                    peer_off_bytes=c_peer_off, self_dst_off_bytes=c_self_off,
                    row_bytes=rb_comb,
                    wait_ev=ev_go_c,
                    wait_ev2=disp_prio_ev,
                    send_done_ev=ce.ev_comb_send_done[c_idx],
                    done_ev=ce.ev_comb_done[c_idx],
                )
                if acc_c > 0:
                    pending_ce_y_by_slot[c_idx].append(yl_w)
                del yl_w
                # Overlap CE_comb[w] with home[w-1] when 2 comb slots are active.
                if prev_comb_rec is not None:
                    _finish_prev_comb(prev_comb_rec)
                    prev_comb_rec = None
                prev_comb_rec = {
                    "rec": cur_rec, "c_idx": c_idx, "c_slot": c_slot, "n_recv_comb": int(n_rc),
                }
            else:
                c_idx_tail = w % ce.n_comb_slots if ce.n_comb_slots > 0 else 0
                c_slot_tail = _BW_CE_MAX_DISP_SLOTS + c_idx_tail
                use_sm1hop_tail = (
                    w == nw - 1
                    and ep_size in (4, 8)
                    and not (ep_size == 4 and shared_mlp_fn is not None)
                    and ce.ready()
                    and ce.n_comb_slots >= 2
                    and is_sm100(dev)
                    and w0_comm_stream is not None
                    and int(sched_cur[14]) <= ce.comb_cap  # host-sync-ok: CPU tuple element
                    and (rb_comb & 31) == 0
                    and ce.peer_slot_ptrs_dev[c_slot_tail] is not None
                    and ce.peer_sig_ptrs_dev is not None
                    and ce.slot_u8[c_slot_tail] is not None
                    and ce.sm1hop_epoch < _CE_MAX_SAFE_EPOCH
                    and ce.epochs[c_slot_tail] < _CE_MAX_SAFE_EPOCH
                )
                if do_tail_split:
                    use_sm1hop_tail = True
                elif use_sm1hop_tail:
                    yl_al32 = (int(yl_w.data_ptr()) & 31) == 0
                    use_sm1hop_tail = all(v == 1 for v in ws.shm.exchange(1 if yl_al32 else 0))
                if use_sm1hop_tail:
                    # Drain CE_comb(nw-2)+hleaf(nw-2) first so 16384-CTA hleaf (~80us solo)
                    # never contends with full-SM (148/152 CTA) SM_1HOP_comb (blew hleaf 80->436us on NVL72).
                    # With do_tail_split, CE_comb(2a) overlaps BOTH RLEAF(2b) AND hleaf(nw-2) at 0 SM!
                    if (nw >= 3 or do_tail_split or ep_size == 4) and prev_comb_rec is not None:
                        _finish_prev_comb(prev_comb_rec)
                        prev_comb_rec = None
                    pending_prev_comb = prev_comb_rec
                    prev_comb_rec = None
                    c_sc, c_ss, acc_c = sched_cur[8], sched_cur[9], sched_cur[10]
                    c_peer_off, n_rc = sched_cur[11], int(sched_cur[13])  # host-sync-ok: CPU tuple element
                    if do_tail_split:
                        c_sc_sm = [c_sc[p] if p >= tail_split_p else 0 for p in range(ep_size)]
                        prev_ack = int(tail_split_state["prev_ack"])  # host-sync-ok: CPU dict int
                        ev_val = ce.ack_target[c_slot_tail]
                        # Leave 1 SM free so ce_wait_all never stalls behind SM_1HOP; when an async
                        # rail combine callback is active, also reserve 18 SMs for NCCL SendRecv CTAs.
                        n_dst_sm = ep_size - tail_split_p
                        tail_sm_res = 19 if (on_wave_out_done is not None and n_sms_ce >= 64) else 1
                        tail_sm_budget = n_sms_ce - tail_sm_res
                        k_pp_tail = max(16, min(64, tail_sm_budget // n_dst_sm))
                        self_tail = max(15, tail_sm_budget - (n_dst_sm - 1) * k_pp_tail)
                        sm_split_arg = tail_split_p
                    elif ep_size == 4:
                        c_sc_sm = c_sc
                        prev_ack = ce.ack_target[c_slot_tail]
                        ce.epochs[c_slot_tail] += 1
                        ev_val = ce.epochs[c_slot_tail]
                        k_pp_tail = max(16, min(64, (n_sms_ce - 26) // 3))
                        self_tail = max(16, n_sms_ce - 3 * k_pp_tail)
                        sm_split_arg = 0
                    else:
                        c_sc_sm = c_sc
                        prev_ack = ce.ack_target[c_slot_tail]
                        ce.epochs[c_slot_tail] += 1
                        ev_val = ce.epochs[c_slot_tail]
                        k_pp_tail = max(16, min(64, (n_sms_ce - 16) // 7))
                        self_tail = max(16, n_sms_ce - 7 * k_pp_tail)
                        sm_split_arg = 0
                    ce.sm1hop_epoch += 1
                    sh_ep = ce.sm1hop_epoch
                    ack_slot_off = _BW_CE_ACK_BASE_OFF + c_slot_tail * _BW_CE_SIG_SLOT_STRIDE
                    p_dst_dev = ce.peer_slot_ptrs_dev[c_slot_tail]
                    p_sig_dev = ce.peer_sig_ptrs_dev
                    u8_c = ce.slot_u8[c_slot_tail]
                    assert p_dst_dev is not None and p_sig_dev is not None and u8_c is not None
                    ev_c_go = ce.ev_c_go
                    ev_c_go.record(main_stream)
                    ev_c_done = ce.ev_c_done
                    for _t in (yl_w, p_dst_dev, p_sig_dev):
                        if isinstance(_t, torch.Tensor) and _t.is_cuda:
                            w0_comm_keep.append(_t)
                    w0_comm_stream.wait_event(ev_c_go)
                    # Wait for CE_comb(nw-2) to drain on all ranks so 128-CTA SM_1HOP never starves it on NVLink5.
                    if pending_prev_comb is not None:
                        w0_comm_stream.wait_event(ce.ev_comb_done[pending_prev_comb["c_idx"]])
                    sh_out_t: torch.Tensor | None = None
                    sh_saved_t: list[torch.Tensor] | None = None
                    src_ptr_c = int(yl_w.data_ptr()) if acc_c > 0 else int(ws.dummy_u8.data_ptr())
                    ev_c_rec = False
                    try:
                        with torch.cuda.stream(w0_comm_stream):
                            if ep_size == 4:
                                _get_sm100_ep_1hop_all2all_ep4_runner(k_pp_tail, self_tail, sm_split_arg)(
                                    src_ptr_c, p_dst_dev, p_sig_dev, rk, rb_comb,
                                    ack_slot_off, prev_ack, sh_ep, c_sc_sm, c_ss, c_peer_off,
                                )
                            else:
                                _get_sm100_ep_1hop_all2all_ep8_runner(k_pp_tail, self_tail, sm_split_arg)(
                                    src_ptr_c, p_dst_dev, p_sig_dev, rk, rb_comb,
                                    ack_slot_off, prev_ack, sh_ep, c_sc_sm, c_ss, c_peer_off,
                                )
                        ev_c_done.record(w0_comm_stream)
                        ev_c_rec = True
                        ce.ack_target[c_slot_tail] = ev_val
                        ce_used = True
                        if pending_prev_comb is not None:
                            _finish_prev_comb(pending_prev_comb)
                            pending_prev_comb = None
                        if shared_mlp_fn is not None:
                            sh_out_t, sh_saved_t = _unpack_shared_mlp_result(shared_mlp_fn())
                    finally:
                        if not ev_c_rec:
                            ev_c_done.record(w0_comm_stream)
                        main_stream.wait_event(ev_c_done)
                        if do_tail_split and tail_split_state["ce_used_slot"]:
                            main_stream.wait_event(ce.ev_comb_done[c_idx_tail])
                            pending_ce_y_by_slot[c_idx_tail].clear()
                        w0_comm_keep.clear()
                    if cur_rec["m_w"] > 0:
                        n_rc_safe = max(1, n_rc)
                        yb_c = u8_c[: n_rc_safe * rb_comb].view(torch.bfloat16).view(n_rc_safe, leaves_per_rank, hidden)
                        _run_home_combine(cur_rec, yb_c)
                    elif on_wave_out_done is not None:
                        on_wave_out_done(cur_rec["lo"], cur_rec["hi"])
                    ce.release_slot(c_slot_tail, main_stream)
                    if shared_mlp_fn is not None and sh_out_t is not None:
                        if m_local > 0:
                            out_buf.add_(sh_out_t)
                        del sh_out_t
                        if shared_mlp_saved_out is not None and sh_saved_t:
                            shared_mlp_saved_out.extend(sh_saved_t)
                        shared_mlp_applied = True
                elif (
                    w == nw - 1
                    and ep_size >= 8
                    and w0_comm_stream is not None
                    and (shared_mlp_fn is not None or prev_comb_rec is not None)
                ):
                    # Overlap tail 94-CTA SM-P2P combine(nw-1) on comm_stream with hleaf(nw-2) + shared_mlp_fn on main_stream.
                    pending_prev_comb = prev_comb_rec
                    prev_comb_rec = None
                    d_c = cur_rec["d"]
                    m_wc = cur_rec["m_w"]
                    n_stc = max(
                        1,
                        min(m_wc * ep_size, cur_rec["w_cap"] if cur_rec["w_cap"] is not None else m_wc * top_k),
                    )
                    yb_c = torch.empty((n_stc, leaves_per_rank, hidden), dtype=torch.bfloat16, device=dev)
                    ev_c_go = ce.ev_c_go
                    ev_c_go.record(main_stream)
                    ev_c_done = ce.ev_c_done
                    for _t in (yl_w, yb_c, d_c[9], d_c[10], d_c[5], d_c[6]):
                        if isinstance(_t, torch.Tensor) and _t.is_cuda:
                            w0_comm_keep.append(_t)
                    w0_comm_stream.wait_event(ev_c_go)
                    # Wait for CE_comb(nw-2) to drain on all ranks so fallback 94-CTA SM_comb never starves it on NVLink5.
                    if pending_prev_comb is not None:
                        w0_comm_stream.wait_event(ce.ev_comb_done[pending_prev_comb["c_idx"]])
                    sh_out_t: torch.Tensor | None = None
                    sh_saved_t: list[torch.Tensor] | None = None
                    ev_c_rec = False
                    try:
                        with torch.cuda.stream(w0_comm_stream):
                            _launch_p2p_stream_transfer(
                                ws, yl_w, yb_c, d_c[9], d_c[10], d_c[5], d_c[6],
                                row_bytes=rb_comb, src_idx=None, overlap_mode=False,
                            )
                        ev_c_done.record(w0_comm_stream)
                        ev_c_rec = True
                        if pending_prev_comb is not None:
                            _finish_prev_comb(pending_prev_comb)
                            pending_prev_comb = None
                        if shared_mlp_fn is not None:
                            sh_out_t, sh_saved_t = _unpack_shared_mlp_result(shared_mlp_fn())
                    finally:
                        if not ev_c_rec:
                            ev_c_done.record(w0_comm_stream)
                        main_stream.wait_event(ev_c_done)
                        w0_comm_keep.clear()
                    _run_home_combine(cur_rec, yb_c)
                    del yb_c
                    if shared_mlp_fn is not None and sh_out_t is not None:
                        if m_local > 0:
                            out_buf.add_(sh_out_t)
                        del sh_out_t
                        if shared_mlp_saved_out is not None and sh_saved_t:
                            shared_mlp_saved_out.extend(sh_saved_t)
                        shared_mlp_applied = True
                else:
                    if prev_comb_rec is not None:
                        _finish_prev_comb(prev_comb_rec)
                        prev_comb_rec = None
                    _sm_combine(cur_rec, yl_w)
                del yl_w

            if next_rec is not None:
                _wait_next_prep()
                cur_rec = next_rec
                cur_sort = _sort_wave(cur_rec)

        if prev_comb_rec is not None:
            if shared_mlp_fn is not None:
                sh_out, sh_saved = _unpack_shared_mlp_result(shared_mlp_fn())
                _finish_prev_comb(prev_comb_rec)
                prev_comb_rec = None
                if m_local > 0:
                    out_buf.add_(sh_out)
                del sh_out
                if shared_mlp_saved_out is not None and sh_saved:
                    shared_mlp_saved_out.extend(sh_saved)
                shared_mlp_applied = True
            else:
                _finish_prev_comb(prev_comb_rec)
                prev_comb_rec = None
        if shared_mlp_fn is not None and not shared_mlp_applied:
            sh_out, sh_saved = _unpack_shared_mlp_result(shared_mlp_fn())
            if m_local > 0:
                out_buf.add_(sh_out)
            del sh_out
            if shared_mlp_saved_out is not None and sh_saved:
                shared_mlp_saved_out.extend(sh_saved)
        return out_buf
    finally:
        if ev_prep_done is not None:
            main_stream.wait_event(ev_prep_done)
        if w0_comm_ev is not None:
            main_stream.wait_event(w0_comm_ev)
            w0_comm_ev = None
        w0_comm_keep.clear()
        if ce_used:
            for _di, _ce_st in enumerate((ce.disp_stream, ce.comb_stream)):
                drain_ev = ce.ev_drain[_di]
                drain_ev.record(_ce_st)
                main_stream.wait_event(drain_ev)
        for lst in pending_ce_y_by_slot:
            lst.clear()
        for lst in pending_ce_meta_by_slot:
            lst.clear()
        for lst in pending_ce_stage_by_slot:
            lst.clear()
        sorted_out_pool_box.clear()
        if shared_pending:
            _join_deferred_shared_leaves(shared_leaves, shared_overlap_ctx, main_stream)


def _p2p_stream_forward_waves(
    ws: _SymmEPWorkspace,
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    m_per_rank: tuple[int, ...],
    ep_tree_leaves: int,
    shared_leaves: torch.Tensor | None,
    out: torch.Tensor | None,
    save_state_for_bwd: bool,
    is_capturing: bool,
    exact_recv_bounds: bool = False,
    max_send_slots_hint: int | None = None,
    valid_slots_per_rank: tuple[int, ...] | None = None,
    multi_leaf_count: int = 0,
    raw_slot_out: torch.Tensor | None = None,
    raw_slot_dest: torch.Tensor | None = None,
    shared_leaves_fn: Callable[[], torch.Tensor] | None = None,
    shared_overlap_ctx: tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event] | None = None,
    fp8_w8a8: bool = False,
    fp8_use_ue8m0: bool = True,
    combine_fn: Callable[..., torch.Tensor] | None = None,
    shared_mlp_fn: Callable[[], Any] | None = None,
    shared_mlp_saved_out: list[torch.Tensor] | None = None,
    on_wave_out_done: Callable[[int, int], None] | None = None,
):
    dev = hidden_states.device
    m_local, hidden = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    top_k = int(topk_ids.shape[1])
    local_experts = int(gate_up_weight.shape[0])
    ep_size = ws.ep_size
    e_total = ep_size * local_experts

    ws.ensure_mode(2)
    if out is not None:
        out_buf = out
    elif multi_leaf_count in (2, 4):
        out_buf = torch.empty((m_local, multi_leaf_count, hidden), dtype=torch.bfloat16, device=dev)
    else:
        out_buf = torch.empty((m_local, hidden), dtype=torch.bfloat16, device=dev)

    inter = int(down_weight.shape[2])
    fp8_weights: list[torch.Tensor | None] | None = None
    if fp8_w8a8:
        _validate_ep_fp8_args(fp8_w8a8, fp8_use_ue8m0, hidden, inter)

    use_quack_fwd = _can_use_direct_quack_dedup(
        dev, hidden, inter, local_experts,
    )
    leaves_per_rank = (ep_tree_leaves // ep_size) if ep_size > 0 else 0
    multi_leaf_remote_ok = (
        multi_leaf_count == ep_size
        and ep_size in (2, 4, 8)
        and ep_tree_leaves == ep_size
        and top_k == 10
        and not save_state_for_bwd
        and shared_leaves is None
        and shared_leaves_fn is None
    )
    use_remote_leaf_combine = (
        top_k in (8, 10)
        and ep_tree_leaves in (4, 8)
        and ep_tree_leaves >= ep_size
        and (ep_tree_leaves % ep_size == 0)
        and leaves_per_rank in (1, 2)
        and (local_experts % leaves_per_rank == 0)
        and (multi_leaf_count == 0 or multi_leaf_remote_ok)
        and raw_slot_out is None
        and combine_fn is None
        and use_quack_fwd
    )
    multi_leaf_out_ce = bool(use_remote_leaf_combine and multi_leaf_remote_ok)
    use_prequant_dispatch = bool(fp8_w8a8 and use_quack_fwd and not save_state_for_bwd)
    disp_need_weights = bool(save_state_for_bwd or use_remote_leaf_combine)
    disp_need_bwd_meta = bool(save_state_for_bwd or use_remote_leaf_combine)
    disp_store_slot_k = bool(use_remote_leaf_combine)
    # Rank-invariant flag for cold leaf-combine JIT tracking (even if a rank has m_local == 0).
    has_shared_leaves = (shared_leaves is not None) or (shared_leaves_fn is not None)

    bw_ce_shape_key = (m_per_rank, hidden, int(fp8_w8a8), int(ep_tree_leaves), int(multi_leaf_count))
    bw_ce_eligible = bool(
        not is_capturing
        and not exact_recv_bounds
        and not save_state_for_bwd
        and 1 < ep_size <= 8
        and (is_sm100(dev) or is_sm103(dev))
        and (not getattr(ws.pool, "is_cross_host", False) or _ENABLE_BW_CE_CROSS_HOST)
        and not getattr(ws, "bw_ce_failed", False)
        and bw_ce_shape_key not in getattr(ws, "bw_ce_skip_shapes", ())
        and ((hidden * 2) & 3) == 0
        and use_quack_fwd
        and use_remote_leaf_combine
        and _load_ce_cuda_drv() is not None
    )
    use_bw_ce_cap = bool(bw_ce_eligible and ep_size in (4, 8))
    # On SM100 FP8 EP>=8, DeepGEMM respects num_sms partitioning (102/46), so halving wave
    # size (655360 slots -> 4 waves @ M=32K) hides 100% of comm behind compute (5.92 -> 5.58 ms, 0-ULP).
    orig_fp8_wave_cap = (
        min(_STREAM_WAVE_MAX_SLOTS, 655360)
        if (fp8_w8a8 and ep_size >= 8 and not is_capturing and not exact_recv_bounds and not save_state_for_bwd)
        else None
    )
    if use_bw_ce_cap:
        # 0-SM VMM CE optimal forward-only wave caps (measured via ABBA across B200, GB300, NVL72):
        # - EP4 SM103 (GB300): 655360 (BF16 4.48ms -286us, FP8 4.07ms -187us)
        # - EP8 BF16 (B200 & NVL72): 983040 (B200 6.46ms -391us, NVL72 6.83ms -349us)
        # - EP8 FP8: 1310720 on SM103 NVL72 (5.52ms -901us), 983040 on SM100 B200 (5.50ms -194us)
        if ep_size == 4 and (is_sm103(dev) or is_sm100(dev)):
            bw_ce_cap = min(_STREAM_WAVE_MAX_SLOTS, _BW_CE_WAVE_CAP_EP4_SM103)
        elif ep_size == 8 and fp8_w8a8 and is_sm103(dev):
            bw_ce_cap = _STREAM_WAVE_MAX_SLOTS
        elif ep_size == 8:
            bw_ce_cap = min(_STREAM_WAVE_MAX_SLOTS, 983040)
        else:
            bw_ce_cap = orig_fp8_wave_cap
        fp8_wave_cap = bw_ce_cap
    else:
        fp8_wave_cap = orig_fp8_wave_cap
    waves = _stream_wave_plan(
        m_per_rank,
        ws.rank,
        top_k,
        valid_slots_per_rank=valid_slots_per_rank,
        max_wave_slots=fp8_wave_cap,
    )
    bw_ce_cand = bool(bw_ce_eligible and len(waves) >= 2)
    saved_waves: list[Any] | None = [] if save_state_for_bwd else None
    shared_pending = False
    main_stream = torch.cuda.current_stream(dev)

    fp8_align = 0
    fp8_swq_bm = 4
    sort0_on_comm = False
    ovl_dg_sms = 0
    fp8_cold_key: tuple[int, ...] | None = None
    if fp8_w8a8 and use_quack_fwd and len(waves) > 0:
        max_wave_slots = max(1, max(w[2] * top_k for w in waves))
        est_local_slots = max(1, max_wave_slots // ep_size) if not exact_recv_bounds else max_wave_slots
        fp8_align = _select_fp8_ep_alignment(est_local_slots, local_experts, dev)
        fp8_swq_bm = _select_fp8_swq_bm(est_local_slots)
        if not is_capturing and not exact_recv_bounds:
            w0_m_total = waves[0][2]
            prequant_w = hasattr(gate_up_weight, "qdata") and hasattr(down_weight, "qdata")
            w_total_us_est = (
                0.0 if prequant_w else (local_experts * (3 * inter) * hidden * 3) / 5.5e6
            )
            x_row_b = _fp8_packed_row_layout(hidden)[1] if use_prequant_dispatch else (hidden * 2)
            disp0_us_est = 70.0 + (w0_m_total * x_row_b) / 3.0e5
            sort0_on_comm = w_total_us_est > disp0_us_est
            if len(waves) > 1 and not bw_ce_cand:
                ovl_dg_sms = _compute_overlap_dg_sms(ep_size, dev, x_row_b)
        fp8_cold_key = (
            hidden,
            inter,
            local_experts,
            fp8_align,
            fp8_swq_bm,
            int(use_prequant_dispatch),
            ovl_dg_sms,
        )

    leaf_cold_key: tuple[int, int, int, int, int, bool] | None = (
        (top_k, hidden, local_experts, ep_size, ep_tree_leaves, has_shared_leaves)
        if (use_remote_leaf_combine and len(waves) > 0)
        else None
    )
    combine_cold_key: tuple[bool, bool, int, int, int] | None = (
        (combine_fn is not None, shared_mlp_fn is not None, hidden, ep_tree_leaves, local_experts)
        if ((combine_fn is not None or shared_mlp_fn is not None) and len(waves) > 0)
        else None
    )
    need_cold_fp8_sync = bool(
        fp8_cold_key is not None and (fp8_cold_key not in ws.cold_fp8_keys)
    )
    need_cold_leaf_sync = bool(
        leaf_cold_key is not None and (leaf_cold_key not in ws.cold_leaf_keys)
    )
    need_cold_combine_sync = bool(
        combine_cold_key is not None and (combine_cold_key not in ws.cold_combine_keys)
    )
    dedup_mode: tuple[bool, ...] = (
        (disp_need_weights, disp_need_bwd_meta, disp_store_slot_k, use_prequant_dispatch)
        if (disp_store_slot_k or use_prequant_dispatch)
        else (disp_need_weights, disp_need_bwd_meta)
    )
    is_cold_fwd = (
        (not ws.cold_fwd_synced)
        or ((disp_need_weights or disp_need_bwd_meta) and not ws.cold_fwd_bwdmeta_synced)
        or (dedup_mode not in ws.cold_dedup_modes)
        or need_cold_fp8_sync
        or need_cold_leaf_sync
        or need_cold_combine_sync
    )
    if bw_ce_cand and not is_cold_fwd:
        ce_eng = _get_or_init_bw_ce(ws)
        if ce_eng is not None:
            plan_ck = (m_per_rank, top_k, valid_slots_per_rank, fp8_wave_cap, max_send_slots_hint)
            cached_plan = ws.bw_ce_plan_cache.get(plan_ck)
            if cached_plan is None:
                max_send_tok_global = max(
                    1,
                    max(
                        min(
                            (r_hi - r_lo) * ep_size,
                            min((r_hi - r_lo) * top_k, int(max_send_slots_hint))
                            if max_send_slots_hint is not None
                            else (r_hi - r_lo) * top_k,
                        )
                        for r in range(ep_size)
                        for r_lo, r_hi, _ in _stream_wave_plan(
                            m_per_rank, r, top_k,
                            valid_slots_per_rank=valid_slots_per_rank,
                            max_wave_slots=fp8_wave_cap,
                        )
                    ),
                )
                if len(ws.bw_ce_plan_cache) >= 64:
                    ws.bw_ce_plan_cache.clear()
                ws.bw_ce_plan_cache[plan_ck] = (waves, max_send_tok_global)
            else:
                _, max_send_tok_global = cached_plan
            return (
                _run_blackwell_vmm_ce_forward(
                    ws, ce_eng,
                    hidden_states, gate_up_weight, down_weight,
                    topk_weights, topk_ids, out_buf,
                    waves=waves, m_local=m_local, hidden=hidden, top_k=top_k,
                    local_experts=local_experts, ep_size=ep_size, e_total=e_total,
                    ep_tree_leaves=ep_tree_leaves, leaves_per_rank=leaves_per_rank,
                    shared_leaves=shared_leaves, shared_leaves_fn=shared_leaves_fn,
                    shared_overlap_ctx=shared_overlap_ctx,
                    max_send_slots_hint=max_send_slots_hint,
                    fp8_w8a8=fp8_w8a8, fp8_use_ue8m0=fp8_use_ue8m0,
                    fp8_align=fp8_align, fp8_swq_bm=fp8_swq_bm,
                    use_prequant_dispatch=use_prequant_dispatch,
                    disp_need_weights=disp_need_weights,
                    disp_need_bwd_meta=disp_need_bwd_meta,
                    disp_store_slot_k=disp_store_slot_k,
                    shared_mlp_fn=shared_mlp_fn,
                    shared_mlp_saved_out=shared_mlp_saved_out,
                    bw_ce_shape_key=bw_ce_shape_key,
                    max_send_tok_global=max_send_tok_global,
                    multi_leaf_out=multi_leaf_out_ce,
                    on_wave_out_done=on_wave_out_done,
                ),
                saved_waves,
            )
        # Unanimous fallback to SM-P2P: restore original wave_cap & overlap SM budget.
        bw_ce_cand = False
        if use_bw_ce_cap and orig_fp8_wave_cap != fp8_wave_cap:
            waves = _stream_wave_plan(
                m_per_rank, ws.rank, top_k,
                valid_slots_per_rank=valid_slots_per_rank,
                max_wave_slots=orig_fp8_wave_cap,
            )
            fp8_wave_cap = orig_fp8_wave_cap
        if fp8_w8a8 and use_quack_fwd and len(waves) > 1 and not is_capturing and not exact_recv_bounds:
            x_row_b = _fp8_packed_row_layout(hidden)[1] if use_prequant_dispatch else (hidden * 2)
            ovl_dg_sms = _compute_overlap_dg_sms(ep_size, dev, x_row_b)
            fp8_cold_key = (
                hidden, inter, local_experts, fp8_align, fp8_swq_bm,
                int(use_prequant_dispatch), ovl_dg_sms,
            )
            need_cold_fp8_sync = bool(fp8_cold_key not in ws.cold_fp8_keys)
            is_cold_fwd = is_cold_fwd or need_cold_fp8_sync
    comm_stream = getattr(ws, "comm_stream", None)
    comm_start_ev = getattr(ws, "comm_start_ev", None)
    comm_done_ev = getattr(ws, "comm_done_ev", None)
    use_comm_overlap = (
        not is_capturing
        and not exact_recv_bounds
        and not is_cold_fwd
        and use_quack_fwd
        and comm_stream is not None
        and comm_start_ev is not None
        and comm_done_ev is not None
        and len(waves) > 0
        and (len(waves) > 1 or fp8_w8a8 or shared_mlp_fn is not None)
    )
    if use_comm_overlap:
        assert comm_stream is not None and comm_start_ev is not None and comm_done_ev is not None
        num_waves = len(waves)
        evs = ws.ensure_comm_events(5 * num_waves + 3)
        ev_meta = evs[0:num_waves]
        ev_x = evs[num_waves : 2 * num_waves]
        ev_y_ready = evs[2 * num_waves : 3 * num_waves]
        ev_alloc = evs[3 * num_waves : 4 * num_waves]
        ev_y_p2p_done = evs[4 * num_waves : 5 * num_waves]
        ev_shared_sync = evs[5 * num_waves]
        ev_tail_alloc = evs[5 * num_waves + 1]
        ev_sort0_done = evs[5 * num_waves + 2]

        # Single reusable sorted_out_pool (6.4 GiB at 1.31M slots) and y_back_pool shared across
        # multi-wave runs. When use_remote_leaf_combine=True, y_leaf_uniq is pre-reduced on
        # main_stream immediately after W2[w], freeing sorted_out_pool immediately (0 wait_w2_ev!)
        # and cutting y_back_pool & NVLink traffic by 2.5x-2.65x.
        max_recv_slot_buf = max(1, max(w[2] * top_k for w in waves))
        max_sorted_out_rows = (
            _fp8_padded_rows_bound(max_recv_slot_buf, local_experts, fp8_align)
            if fp8_w8a8 else max_recv_slot_buf
        )
        max_send_slot_buf = max(
            1,
            max(
                (
                    min((hi - lo) * top_k, int(max_send_slots_hint))
                    if max_send_slots_hint is not None
                    else (hi - lo) * top_k
                )
                for lo, hi, _ in waves
            ),
        )
        max_send_tok_pool = max(
            1,
            max(
                min(
                    (hi - lo) * ep_size,
                    min((hi - lo) * top_k, int(max_send_slots_hint))
                    if max_send_slots_hint is not None
                    else (hi - lo) * top_k,
                )
                for lo, hi, _ in waves
            ),
        )
        sorted_out_pool_box: list[torch.Tensor | None] = [None]
        y_back_pool: torch.Tensor | None = None
        # Keep transient main_stream-allocated scratch buffers used on comm_stream alive until
        # AFTER main_stream.wait_event(comm_done_ev) in finally (PyTorch FSDP2 wait_event-before-free
        # pattern: 100% GPU-safe with zero record_stream limbo-block Reserved HBM bloat!).
        pending_comm_bufs: list[torch.Tensor] = []
        pending_leaf_bufs: list[torch.Tensor] = []
        row_bytes_fp8_preq = _fp8_packed_row_layout(hidden)[1] if use_prequant_dispatch else 0

        comm_used = False
        comm_joined = False
        shared_joined_on_comm = False
        shared_mlp_applied = False
        try:
            hidden_states.record_stream(comm_stream)
            topk_weights.record_stream(comm_stream)
            topk_ids.record_stream(comm_stream)
            if num_waves > 1 or shared_mlp_fn is not None:
                out_buf.record_stream(comm_stream)
                if shared_leaves is not None:
                    shared_leaves.record_stream(comm_stream)
                if raw_slot_out is not None:
                    raw_slot_out.record_stream(comm_stream)
                if raw_slot_dest is not None:
                    raw_slot_dest.record_stream(comm_stream)

            def _alloc_dispatch_main_stream(w_idx: int) -> tuple[Any, ...]:
                # Allocate large dispatch buffers on main_stream so PyTorch's caching allocator
                # keeps a single unified segment pool (eliminates multi-GiB comm_stream Reserved HBM).
                lo_i, hi_i, m_wt_i = waves[w_idx]
                m_wi = hi_i - lo_i
                num_slots_w = m_wi * top_k
                send_slot_cap = max(
                    1,
                    min(num_slots_w, int(max_send_slots_hint))
                    if max_send_slots_hint is not None
                    else num_slots_w,
                )
                n_tok_b = max(1, m_wt_i)
                n_slot_b = max(1, m_wt_i * top_k)
                if use_prequant_dispatch:
                    x_u = torch.empty((n_tok_b, row_bytes_fp8_preq), dtype=torch.uint8, device=dev)
                    x_fp8_p: torch.Tensor | None = (
                        torch.empty((m_wi, row_bytes_fp8_preq), dtype=torch.uint8, device=dev)
                        if m_wi > 0
                        else ws.dummy_u8
                    )
                    if m_wi > 0:
                        pending_comm_bufs.append(x_fp8_p)
                else:
                    x_u = torch.empty((n_tok_b, hidden), dtype=torch.bfloat16, device=dev)
                    x_fp8_p = None
                r_meta = torch.empty((n_slot_b, 4), dtype=torch.int32, device=dev)
                s_meta = torch.empty((send_slot_cap, 4), dtype=torch.int32, device=dev)
                pending_comm_bufs.append(s_meta)
                return x_u, r_meta, s_meta, x_fp8_p

            def _enqueue_dispatch_on_cur_stream(
                w_idx: int,
                *,
                overlap_p2p: bool,
                prealloc: tuple[Any, ...],
            ) -> dict[str, Any]:
                lo_i, hi_i, m_wt_i = waves[w_idx]
                m_wi = hi_i - lo_i
                is_full_i = lo_i == 0 and hi_i == m_local
                x_wi = hidden_states if is_full_i else hidden_states[lo_i:hi_i].contiguous()
                wts_wi = topk_weights if is_full_i else topk_weights[lo_i:hi_i].contiguous()
                ids_wi = topk_ids if is_full_i else topk_ids[lo_i:hi_i].contiguous()
                out_wi = out_buf if is_full_i else out_buf[lo_i:hi_i]
                w_cap_i = (
                    None
                    if max_send_slots_hint is None
                    else min(m_wi * top_k, int(max_send_slots_hint))
                )
                disp_tup = _stream_dedup_dispatch_wave(
                    ws,
                    x_wi,
                    wts_wi,
                    ids_wi,
                    m_wave_total=m_wt_i,
                    local_experts=local_experts,
                    need_weights=disp_need_weights,
                    need_bwd_meta=disp_need_bwd_meta,
                    is_capturing=False,
                    exact_recv_bounds=False,
                    max_send_slots_hint=w_cap_i,
                    overlap_mode=overlap_p2p,
                    meta_ready_ev=ev_meta[w_idx],
                    prealloc_bufs=prealloc,
                    store_slot_k=disp_store_slot_k,
                    prequant_fp8=use_prequant_dispatch,
                )
                ev_x[w_idx].record(comm_stream)
                # Mark tensors read on main_stream / saved for backward.
                disp_tup[2].record_stream(main_stream)  # meta_buf
                if save_state_for_bwd or num_waves == 1:
                    disp_tup[4].record_stream(main_stream)   # send_tok_ids
                    disp_tup[13].record_stream(main_stream)  # inv_perm
                    if save_state_for_bwd or use_remote_leaf_combine:
                        disp_tup[14].record_stream(main_stream)  # tok_inv_perm
                return {
                    "lo": lo_i,
                    "hi": hi_i,
                    "m_w": m_wi,
                    "m_wave_total": m_wt_i,
                    "is_full_slice": is_full_i,
                    "wts_w": wts_wi,
                    "ids_w": ids_wi,
                    "out_w": out_wi,
                    "wave_send_cap": w_cap_i,
                    "disp": disp_tup,
                }

            def _get_y_back_view(comb_bundle: dict[str, Any]) -> torch.Tensor:
                nonlocal y_back_pool
                if use_remote_leaf_combine:
                    if y_back_pool is None:
                        y_back_pool = torch.empty(
                            (max_send_tok_pool, leaves_per_rank, hidden),
                            dtype=torch.bfloat16,
                            device=dev,
                        )
                    m_wc = comb_bundle["m_w"]
                    n_send_tok_b = max(
                        1,
                        min(
                            m_wc * ep_size,
                            comb_bundle["wave_send_cap"]
                            if comb_bundle["wave_send_cap"] is not None
                            else m_wc * top_k,
                        ),
                    )
                    return y_back_pool[:n_send_tok_b]
                if y_back_pool is None:
                    y_back_pool = torch.empty((max_send_slot_buf, hidden), dtype=torch.bfloat16, device=dev)
                n_send_slot_buf = max(
                    1,
                    comb_bundle["wave_send_cap"]
                    if comb_bundle["wave_send_cap"] is not None
                    else comb_bundle["m_w"] * top_k,
                )
                return y_back_pool[:n_send_slot_buf]

            def _enqueue_combine_on_cur_stream(
                comb_bundle: dict[str, Any],
                y_back: torch.Tensor,
                *,
                overlap_p2p: bool,
                record_p2p_done_ev: torch.cuda.Event | None = None,
            ) -> None:
                nonlocal shared_joined_on_comm
                comm_stream.wait_event(comb_bundle["ev_y_ready"])
                y_src_cur = comb_bundle["y_src"]
                if use_remote_leaf_combine:
                    _launch_p2p_stream_transfer(
                        ws,
                        y_src_cur,
                        y_back,
                        comb_bundle["recv_tok_counts"],
                        comb_bundle["recv_tok_starts"],
                        comb_bundle["send_tok_counts_l"],
                        comb_bundle["send_tok_starts_l"],
                        row_bytes=leaves_per_rank * hidden * 2,
                        src_idx=None,
                        overlap_mode=overlap_p2p,
                    )
                    if record_p2p_done_ev is not None:
                        record_p2p_done_ev.record(comm_stream)
                    if y_src_cur is not None:
                        pending_leaf_bufs.append(y_src_cur)
                    comb_bundle["y_src"] = None
                else:
                    _launch_p2p_stream_transfer(
                        ws,
                        y_src_cur,
                        y_back,
                        comb_bundle["recv_slot_counts"],
                        comb_bundle["recv_slot_starts"],
                        comb_bundle["send_slot_counts_l"],
                        comb_bundle["send_slot_starts_l"],
                        row_bytes=hidden * 2,
                        src_idx=comb_bundle["y_src_idx"],
                        overlap_mode=overlap_p2p,
                    )
                    if record_p2p_done_ev is not None:
                        record_p2p_done_ev.record(comm_stream)
                    if y_src_cur is not None and sorted_out_pool_box[0] is None:
                        y_src_cur.record_stream(comm_stream)
                        pending_comm_bufs.append(y_src_cur)
                    comb_bundle["y_src"] = None
                if not shared_joined_on_comm and shared_leaves is not None:
                    if shared_pending:
                        if shared_overlap_ctx is not None:
                            comm_stream.wait_event(shared_overlap_ctx[2])
                    elif shared_leaves_fn is not None:
                        comm_stream.wait_event(ev_shared_sync)
                    if shared_leaves.is_cuda:
                        shared_leaves.record_stream(comm_stream)
                    shared_joined_on_comm = True
                if use_remote_leaf_combine:
                    _run_home_leaf_combine_k10(
                        y_back,
                        comb_bundle["tok_inv_perm"],
                        shared_leaves,
                        comb_bundle["out_w"],
                        lo=comb_bundle["lo"],
                        m_w=comb_bundle["m_w"],
                        m_local=m_local,
                        hidden=hidden,
                        ep_size=ep_size,
                        ep_tree_leaves=ep_tree_leaves,
                        leaves_per_rank=leaves_per_rank,
                        multi_leaf_out=multi_leaf_out_ce,
                    )
                else:
                    _run_stream_wave_combine(
                        y_back,
                        comb_bundle["wts_w"],
                        comb_bundle["ids_w"],
                        comb_bundle["inv_perm"],
                        comb_bundle["out_w"],
                        lo=comb_bundle["lo"],
                        m_w=comb_bundle["m_w"],
                        m_local=m_local,
                        is_full_slice=comb_bundle["is_full_slice"],
                        hidden=hidden,
                        top_k=top_k,
                        e_total=e_total,
                        ep_tree_leaves=ep_tree_leaves,
                        shared_leaves=shared_leaves,
                        multi_leaf_count=multi_leaf_count,
                        raw_slot_out=raw_slot_out,
                        raw_slot_dest=raw_slot_dest,
                        combine_fn=combine_fn,
                    )

            # Opt B (C -> M launch order on Wave 0): enqueue Wave 0 dispatch (+ optional sort0)
            # on high-priority comm_stream FIRST so dedup/barrier/P2P CTAs claim SMs cleanly
            # with zero straggler skew or persistent-CTA starvation, then launch FP8 expert
            # weight quantizations (w13_q + w2_q) on main_stream onto the remaining SMs.
            sort0_state: tuple[Any, ...] | None = None
            pre_0 = _alloc_dispatch_main_stream(0)
            comm_start_ev.record(main_stream)
            with torch.cuda.stream(comm_stream):
                comm_used = True
                comm_stream.wait_event(comm_start_ev)
                cur_bundle = _enqueue_dispatch_on_cur_stream(
                    0,
                    overlap_p2p=bool(
                        (
                            fp8_w8a8
                            or (shared_leaves_fn is not None and not getattr(ws.pool, "is_cross_host", False))
                        )
                        and num_waves > 1
                    ),
                    prealloc=pre_0,
                )
                if sort0_on_comm:
                    d0 = cur_bundle["disp"]
                    m_pad0 = _fp8_padded_rows_bound(d0[16], local_experts, fp8_align)
                    sort0_state = _stream_sort_recv_slots_fp8(
                        d0[1],
                        d0[3],
                        d0[11],
                        d0[12],
                        d0[10],
                        n_recv_tok_buf=d0[15],
                        n_recv_slot_buf=d0[16],
                        local_experts=local_experts,
                        ep_size=ep_size,
                        store_scores=save_state_for_bwd,
                        need_tok_bounds=use_remote_leaf_combine,
                        fp8_align=fp8_align,
                        fp8_swq_bm=fp8_swq_bm,
                        store_fp8_padded_tok=bool(
                            use_prequant_dispatch and not _can_use_sm100_fp8_prequant_gather(dev, hidden)
                        ),
                        m_padded=m_pad0,
                    )
                    for st_t in sort0_state:
                        if st_t is not None:
                            st_t.record_stream(main_stream)
                    ev_sort0_done.record(comm_stream)
            del pre_0

            if fp8_w8a8:
                w13_fp8, w13_scale = _prepare_single_fp8_weight(
                    gate_up_weight, use_ue8m0=fp8_use_ue8m0,
                )
                w2_fp8, w2_scale = _prepare_single_fp8_weight(
                    down_weight, use_ue8m0=fp8_use_ue8m0,
                )
                fp8_weights = [w13_fp8, w13_scale, w2_fp8, w2_scale]
                del w13_fp8, w13_scale, w2_fp8, w2_scale

            # Launch deferred shared_leaves_fn AFTER dispatch[0] is queued on GPU so dispatch[0]
            # starts immediately with zero CPU launch delay or barrier skew across ranks!
            if shared_leaves is None and shared_leaves_fn is not None and m_local > 0:
                shared_leaves, shared_pending = _launch_deferred_shared_leaves(
                    shared_leaves_fn,
                    shared_overlap_ctx,
                    main_stream,
                )
                if not shared_pending and num_waves > 1:
                    ev_shared_sync.record(main_stream)
                _validate_ep_tree_args(
                    ep_tree_leaves,
                    shared_leaves,
                    m_local=m_local,
                    hidden=hidden,
                    top_k=top_k,
                    e_total=e_total,
                    device=dev,
                    dtype=hidden_states.dtype,
                )

            prev_comb: dict[str, Any] | None = None
            for w_idx in range(num_waves):
                if w_idx > 1 and pending_leaf_bufs:
                    main_stream.wait_event(ev_y_p2p_done[w_idx - 2])
                    pending_leaf_bufs.clear()
                (
                    x_uniq,
                    recv_slot_meta_i32,
                    meta_buf,
                    recv_totals,
                    send_tok_ids,
                    send_tok_counts_l,
                    send_tok_starts_l,
                    send_slot_counts_l,
                    send_slot_starts_l,
                    recv_tok_counts,
                    recv_tok_starts,
                    recv_slot_counts,
                    recv_slot_starts,
                    inv_perm,
                    tok_inv_perm,
                    n_recv_tok_buf,
                    n_recv_slot_buf,
                    actual_recv_slot,
                ) = cur_bundle["disp"]

                if w_idx == 0 and sort0_on_comm:
                    assert sort0_state is not None
                    main_stream.wait_event(ev_sort0_done)
                    sort_state: tuple[Any, ...] = sort0_state
                    sort0_state = None
                    if not use_remote_leaf_combine:
                        del recv_slot_meta_i32
                        recv_slot_meta_i32 = None  # type: ignore[assignment]
                    cur_bundle["disp"] = None
                else:
                    # Opt A: overlap recv sort (+ FP8 padded meta) on main_stream with P2P_x_uniq on comm_stream!
                    main_stream.wait_event(ev_meta[w_idx])
                    if fp8_w8a8:
                        m_pad_w = _fp8_padded_rows_bound(n_recv_slot_buf, local_experts, fp8_align)
                        sort_state = _stream_sort_recv_slots_fp8(
                            recv_slot_meta_i32,
                            recv_totals,
                            recv_slot_counts,
                            recv_slot_starts,
                            recv_tok_starts,
                            n_recv_tok_buf=n_recv_tok_buf,
                            n_recv_slot_buf=n_recv_slot_buf,
                            local_experts=local_experts,
                            ep_size=ep_size,
                            store_scores=save_state_for_bwd,
                            need_tok_bounds=use_remote_leaf_combine,
                            fp8_align=fp8_align,
                            fp8_swq_bm=fp8_swq_bm,
                            store_fp8_padded_tok=bool(
                                use_prequant_dispatch
                                and not _can_use_sm100_fp8_prequant_gather(dev, hidden)
                            ),
                            m_padded=m_pad_w,
                        )
                    else:
                        sort_state = _stream_sort_recv_slots(
                            recv_slot_meta_i32,
                            recv_totals,
                            recv_slot_counts,
                            recv_slot_starts,
                            recv_tok_starts,
                            n_recv_tok_buf=n_recv_tok_buf,
                            n_recv_slot_buf=n_recv_slot_buf,
                            local_experts=local_experts,
                            ep_size=ep_size,
                            store_scores=save_state_for_bwd,
                            need_tok_bounds=use_remote_leaf_combine,
                        )
                    if not use_remote_leaf_combine:
                        del recv_slot_meta_i32
                        recv_slot_meta_i32 = None  # type: ignore[assignment]
                    cur_bundle["disp"] = None
                    main_stream.wait_event(ev_x[w_idx])
                if num_waves == 1:
                    # Wave 0 dispatch on comm_stream has completed; release s_meta / x_fp8_packed eagerly!
                    comm_joined = True
                    pending_comm_bufs.clear()

                # Opt B (C -> M launch order): enqueue prev combine + next dispatch on comm_stream
                # BEFORE launching W13+W2 on main_stream so comm CTAs claim ~30% SMs!
                next_bundle: dict[str, Any] | None = None
                wait_w2_ev: torch.cuda.Event | None = None
                if prev_comb is not None or (w_idx + 1 < num_waves):
                    y_b_prev = _get_y_back_view(prev_comb) if prev_comb is not None else None
                    pre_next = _alloc_dispatch_main_stream(w_idx + 1) if (w_idx + 1 < num_waves) else None
                    # Guard main_stream-reused blocks (e.g. just-freed recv_slot_meta_i32) until
                    # sort[w_idx] completes on main_stream before comm_stream writes into them!
                    ev_alloc[w_idx].record(main_stream)
                    with torch.cuda.stream(comm_stream):
                        comm_stream.wait_event(ev_alloc[w_idx])
                        if prev_comb is not None:
                            assert y_b_prev is not None
                            p2p_done_ev = ev_y_p2p_done[w_idx - 1]
                            if not use_remote_leaf_combine:
                                wait_w2_ev = p2p_done_ev
                            _enqueue_combine_on_cur_stream(
                                prev_comb,
                                y_b_prev,
                                overlap_p2p=True,
                                record_p2p_done_ev=p2p_done_ev,
                            )
                            prev_comb = None
                        if pre_next is not None:
                            next_bundle = _enqueue_dispatch_on_cur_stream(
                                w_idx + 1, overlap_p2p=True, prealloc=pre_next,
                            )
                    del y_b_prev, pre_next

                # Pass sorted_out_pool_box only for multi-wave runs; 1-wave runs free y_src directly.
                cur_pool = sorted_out_pool_box[0] if num_waves > 1 else None
                need_out_rows = (
                    _fp8_padded_rows_bound(n_recv_slot_buf, local_experts, fp8_align)
                    if fp8_w8a8 else n_recv_slot_buf
                )
                x_uniq_box: list[torch.Tensor | None] | None = None
                if fp8_w8a8 and saved_waves is None:
                    x_uniq_box = [x_uniq]
                    x_uniq = None  # type: ignore[assignment]
                y_src, y_src_idx, bwd_inverse, used_quack, local_meta = _stream_local_moe_forward_sorted(
                    x_uniq,
                    gate_up_weight,
                    down_weight,
                    None,
                    recv_totals,
                    recv_slot_counts,
                    recv_slot_starts,
                    recv_tok_starts,
                    n_recv_tok_buf=n_recv_tok_buf,
                    n_recv_slot_buf=n_recv_slot_buf,
                    ep_size=ep_size,
                    store_scores=save_state_for_bwd,
                    need_tok_bounds=use_remote_leaf_combine,
                    empty_local_recv=False,
                    precomputed_sort=sort_state,
                    sorted_out_buf=(
                        cur_pool
                        if (cur_pool is not None and cur_pool.shape[0] >= need_out_rows)
                        else None
                    ),
                    sorted_out_pool_box=(
                        sorted_out_pool_box if (num_waves > 1 and cur_pool is None) else None
                    ),
                    sorted_out_pool_rows=max_sorted_out_rows,
                    wait_before_w2_ev=wait_w2_ev,
                    fp8_weights=fp8_weights,
                    fp8_use_ue8m0=fp8_use_ue8m0,
                    fp8_align=fp8_align,
                    fp8_swq_bm=fp8_swq_bm,
                    fp8_prequant_x=use_prequant_dispatch,
                    hidden_override=hidden,
                    x_uniq_box=x_uniq_box,
                    release_fp8_weights=(w_idx == num_waves - 1),
                    overlap_dg_sms=(ovl_dg_sms if num_waves > 1 else 0),
                    overlap_dg_w2_sms=(ovl_dg_sms if (w_idx + 1 < num_waves) else 0),
                )
                del cur_pool, sort_state, x_uniq_box
                if w_idx == num_waves - 1:
                    fp8_weights = None

                y_leaf_uniq: torch.Tensor | None = None
                if use_remote_leaf_combine:
                    assert recv_slot_meta_i32 is not None and y_src_idx is not None
                    tb_leaf = local_meta[3]
                    assert tb_leaf is not None
                    remote_leaf_fn = (
                        _run_remote_leaf_reduce_k8 if top_k == 8 else _run_remote_leaf_reduce_k10
                    )
                    y_leaf_uniq = remote_leaf_fn(
                        y_src,
                        y_src_idx,
                        recv_slot_meta_i32,
                        tb_leaf,
                        recv_totals,
                        n_recv_tok_buf=n_recv_tok_buf,
                        hidden=hidden,
                        local_experts=local_experts,
                        leaves_per_rank=leaves_per_rank,
                        empty_local_recv=False,
                        cold_sync=bool(need_cold_leaf_sync and not is_capturing),
                    )
                    del y_src, recv_slot_meta_i32
                    if y_src_idx is not bwd_inverse:
                        del y_src_idx
                    y_src_idx = None

                if num_waves == 1:
                    # Single-wave FP8: comm_stream is idle -> overlap with shared_mlp_fn when present,
                    # otherwise run combine directly on main_stream (zero stream-switch latency).
                    if use_remote_leaf_combine:
                        assert y_leaf_uniq is not None
                        m_w0 = cur_bundle["m_w"]
                        n_send_tok_0 = max(
                            1,
                            min(
                                m_w0 * ep_size,
                                cur_bundle["wave_send_cap"]
                                if cur_bundle["wave_send_cap"] is not None
                                else m_w0 * top_k,
                            ),
                        )
                        y_leaf_back = torch.empty(
                            (n_send_tok_0, leaves_per_rank, hidden),
                            dtype=torch.bfloat16,
                            device=dev,
                        )
                        if shared_mlp_fn is not None:
                            pending_comm_bufs.append(y_leaf_back)
                            pending_leaf_bufs.append(y_leaf_uniq)
                            ev_y_ready[0].record(main_stream)
                            with torch.cuda.stream(comm_stream):
                                comm_used = True
                                comm_joined = False
                                comm_stream.wait_event(ev_y_ready[0])
                                _launch_p2p_stream_transfer(
                                    ws,
                                    y_leaf_uniq,
                                    y_leaf_back,
                                    recv_tok_counts,
                                    recv_tok_starts,
                                    send_tok_counts_l,
                                    send_tok_starts_l,
                                    row_bytes=leaves_per_rank * hidden * 2,
                                    src_idx=None,
                                    overlap_mode=True,
                                )
                                if m_w0 > 0:
                                    _run_home_leaf_combine_k10(
                                        y_leaf_back,
                                        tok_inv_perm,
                                        shared_leaves,
                                        cur_bundle["out_w"],
                                        lo=cur_bundle["lo"],
                                        m_w=m_w0,
                                        m_local=m_local,
                                        hidden=hidden,
                                        ep_size=ep_size,
                                        ep_tree_leaves=ep_tree_leaves,
                                        leaves_per_rank=leaves_per_rank,
                                        multi_leaf_out=multi_leaf_out_ce,
                                    )
                                comm_done_ev.record(comm_stream)
                            del y_leaf_uniq, y_leaf_back
                            sh_out, sh_saved = _unpack_shared_mlp_result(shared_mlp_fn())
                            main_stream.wait_event(comm_done_ev)
                            comm_joined = True
                            pending_comm_bufs.clear()
                            pending_leaf_bufs.clear()
                            if m_local > 0:
                                out_buf.add_(sh_out)
                            del sh_out
                            if shared_mlp_saved_out is not None and sh_saved:
                                shared_mlp_saved_out.extend(sh_saved)
                            shared_mlp_applied = True
                        else:
                            _launch_p2p_stream_transfer(
                                ws,
                                y_leaf_uniq,
                                y_leaf_back,
                                recv_tok_counts,
                                recv_tok_starts,
                                send_tok_counts_l,
                                send_tok_starts_l,
                                row_bytes=leaves_per_rank * hidden * 2,
                                src_idx=None,
                                overlap_mode=False,
                            )
                            del y_leaf_uniq
                            if m_w0 > 0:
                                if shared_pending:
                                    _join_deferred_shared_leaves(shared_leaves, shared_overlap_ctx, main_stream)
                                    shared_pending = False
                                _run_home_leaf_combine_k10(
                                    y_leaf_back,
                                    tok_inv_perm,
                                    shared_leaves,
                                    cur_bundle["out_w"],
                                    lo=cur_bundle["lo"],
                                    m_w=m_w0,
                                    m_local=m_local,
                                    hidden=hidden,
                                    ep_size=ep_size,
                                    ep_tree_leaves=ep_tree_leaves,
                                    leaves_per_rank=leaves_per_rank,
                                    cold_sync=bool(need_cold_leaf_sync and not is_capturing),
                                    multi_leaf_out=multi_leaf_out_ce,
                                )
                            elif need_cold_leaf_sync and not is_capturing:
                                _run_home_leaf_combine_k10(
                                    y_leaf_back,
                                    tok_inv_perm,
                                    shared_leaves,
                                    cur_bundle["out_w"],
                                    lo=cur_bundle["lo"],
                                    m_w=0,
                                    m_local=m_local,
                                    hidden=hidden,
                                    ep_size=ep_size,
                                    ep_tree_leaves=ep_tree_leaves,
                                    leaves_per_rank=leaves_per_rank,
                                    cold_sync=True,
                                    multi_leaf_out=multi_leaf_out_ce,
                                )
                            del y_leaf_back
                    else:
                        n_send_slot_buf = max(
                            1,
                            cur_bundle["wave_send_cap"]
                            if cur_bundle["wave_send_cap"] is not None
                            else cur_bundle["m_w"] * top_k,
                        )
                        y_back = torch.empty((n_send_slot_buf, hidden), dtype=torch.bfloat16, device=dev)
                        if shared_mlp_fn is not None:
                            pending_comm_bufs.append(y_back)
                            if y_src is not None:
                                pending_comm_bufs.append(y_src)
                            if y_src_idx is not None:
                                if y_src_idx is not bwd_inverse:
                                    pending_comm_bufs.append(y_src_idx)
                                else:
                                    y_src_idx.record_stream(comm_stream)
                            ev_y_ready[0].record(main_stream)
                            with torch.cuda.stream(comm_stream):
                                comm_used = True
                                comm_joined = False
                                comm_stream.wait_event(ev_y_ready[0])
                                _launch_p2p_stream_transfer(
                                    ws,
                                    y_src,
                                    y_back,
                                    recv_slot_counts,
                                    recv_slot_starts,
                                    send_slot_counts_l,
                                    send_slot_starts_l,
                                    row_bytes=hidden * 2,
                                    src_idx=y_src_idx,
                                    overlap_mode=True,
                                )
                                if cur_bundle["m_w"] > 0:
                                    _run_stream_wave_combine(
                                        y_back,
                                        cur_bundle["wts_w"],
                                        cur_bundle["ids_w"],
                                        inv_perm,
                                        cur_bundle["out_w"],
                                        lo=cur_bundle["lo"],
                                        m_w=cur_bundle["m_w"],
                                        m_local=m_local,
                                        is_full_slice=cur_bundle["is_full_slice"],
                                        hidden=hidden,
                                        top_k=top_k,
                                        e_total=e_total,
                                        ep_tree_leaves=ep_tree_leaves,
                                        shared_leaves=shared_leaves,
                                        multi_leaf_count=multi_leaf_count,
                                        raw_slot_out=raw_slot_out,
                                        raw_slot_dest=raw_slot_dest,
                                        combine_fn=combine_fn,
                                    )
                                comm_done_ev.record(comm_stream)
                            del y_src, y_back
                            if y_src_idx is not bwd_inverse:
                                del y_src_idx
                            sh_out, sh_saved = _unpack_shared_mlp_result(shared_mlp_fn())
                            main_stream.wait_event(comm_done_ev)
                            comm_joined = True
                            pending_comm_bufs.clear()
                            if m_local > 0:
                                out_buf.add_(sh_out)
                            del sh_out
                            if shared_mlp_saved_out is not None and sh_saved:
                                shared_mlp_saved_out.extend(sh_saved)
                            shared_mlp_applied = True
                        else:
                            _launch_p2p_stream_transfer(
                                ws,
                                y_src,
                                y_back,
                                recv_slot_counts,
                                recv_slot_starts,
                                send_slot_counts_l,
                                send_slot_starts_l,
                                row_bytes=hidden * 2,
                                src_idx=y_src_idx,
                                overlap_mode=False,
                            )
                            del y_src
                            if y_src_idx is not bwd_inverse:
                                del y_src_idx
                            if cur_bundle["m_w"] > 0:
                                if shared_pending:
                                    _join_deferred_shared_leaves(shared_leaves, shared_overlap_ctx, main_stream)
                                    shared_pending = False
                                _run_stream_wave_combine(
                                    y_back,
                                    cur_bundle["wts_w"],
                                    cur_bundle["ids_w"],
                                    inv_perm,
                                    cur_bundle["out_w"],
                                    lo=cur_bundle["lo"],
                                    m_w=cur_bundle["m_w"],
                                    m_local=m_local,
                                    is_full_slice=cur_bundle["is_full_slice"],
                                    hidden=hidden,
                                    top_k=top_k,
                                    e_total=e_total,
                                    ep_tree_leaves=ep_tree_leaves,
                                    shared_leaves=shared_leaves,
                                    multi_leaf_count=multi_leaf_count,
                                    raw_slot_out=raw_slot_out,
                                    raw_slot_dest=raw_slot_dest,
                                    combine_fn=combine_fn,
                                )
                            del y_back
                else:
                    if not use_remote_leaf_combine and y_src_idx is not None:
                        if y_src_idx is not bwd_inverse:
                            pending_comm_bufs.append(y_src_idx)
                        else:
                            y_src_idx.record_stream(comm_stream)
                    ev_y_ready[w_idx].record(main_stream)
                    prev_comb = {
                        "lo": cur_bundle["lo"],
                        "m_w": cur_bundle["m_w"],
                        "is_full_slice": cur_bundle["is_full_slice"],
                        "wts_w": cur_bundle["wts_w"],
                        "ids_w": cur_bundle["ids_w"],
                        "out_w": cur_bundle["out_w"],
                        "wave_send_cap": cur_bundle["wave_send_cap"],
                        "y_src": (y_leaf_uniq if use_remote_leaf_combine else y_src),
                        "y_src_idx": (None if use_remote_leaf_combine else y_src_idx),
                        "recv_tok_counts": recv_tok_counts,
                        "recv_tok_starts": recv_tok_starts,
                        "send_tok_counts_l": send_tok_counts_l,
                        "send_tok_starts_l": send_tok_starts_l,
                        "recv_slot_counts": recv_slot_counts,
                        "recv_slot_starts": recv_slot_starts,
                        "send_slot_counts_l": send_slot_counts_l,
                        "send_slot_starts_l": send_slot_starts_l,
                        "inv_perm": inv_perm,
                        "tok_inv_perm": tok_inv_perm,
                        "meta_buf": meta_buf,
                        "ev_y_ready": ev_y_ready[w_idx],
                    }
                    if use_remote_leaf_combine:
                        del y_leaf_uniq
                    else:
                        del y_src

                if saved_waves is not None:
                    saved_waves.append(
                        (
                            cur_bundle["lo"],
                            cur_bundle["hi"],
                            cur_bundle["m_wave_total"],
                            used_quack,
                            n_recv_tok_buf,
                            n_recv_slot_buf,
                            actual_recv_slot,
                            x_uniq,
                            bwd_inverse,
                            local_meta,
                            meta_buf,
                            send_tok_ids,
                            inv_perm,
                            tok_inv_perm,
                        )
                    )
                else:
                    del x_uniq, bwd_inverse, local_meta, send_tok_ids, tok_inv_perm
                if next_bundle is not None:
                    cur_bundle = next_bundle

            # Tail combine (last wave gets full solo CTA grid on comm_stream, or overlaps shared_mlp_fn).
            if prev_comb is not None:
                y_b_tail = _get_y_back_view(prev_comb)
                ev_tail_alloc.record(main_stream)
                with torch.cuda.stream(comm_stream):
                    comm_stream.wait_event(ev_tail_alloc)
                    _enqueue_combine_on_cur_stream(
                        prev_comb,
                        y_b_tail,
                        overlap_p2p=(shared_mlp_fn is not None and not shared_mlp_applied),
                    )
                    if shared_mlp_fn is not None and not shared_mlp_applied:
                        comm_done_ev.record(comm_stream)
                del y_b_tail
                if shared_mlp_fn is not None and not shared_mlp_applied:
                    sh_out, sh_saved = _unpack_shared_mlp_result(shared_mlp_fn())
                    main_stream.wait_event(comm_done_ev)
                    comm_joined = True
                    prev_comb = None
                    if m_local > 0:
                        out_buf.add_(sh_out)
                    del sh_out
                    if shared_mlp_saved_out is not None and sh_saved:
                        shared_mlp_saved_out.extend(sh_saved)
                    shared_mlp_applied = True
                else:
                    prev_comb = None
        finally:
            if comm_used and not comm_joined:
                comm_done_ev.record(comm_stream)
                main_stream.wait_event(comm_done_ev)
            pending_leaf_bufs.clear()
            pending_comm_bufs.clear()
            sorted_out_pool_box.clear()
            del y_back_pool
            if shared_pending:
                _join_deferred_shared_leaves(shared_leaves, shared_overlap_ctx, main_stream)
                shared_pending = False
        if shared_mlp_fn is not None and not shared_mlp_applied:
            sh_out, sh_saved = _unpack_shared_mlp_result(shared_mlp_fn())
            if m_local > 0:
                out_buf.add_(sh_out)
            del sh_out
            if shared_mlp_saved_out is not None and sh_saved:
                shared_mlp_saved_out.extend(sh_saved)
        return out_buf, saved_waves

    if fp8_w8a8 and len(waves) > 0:
        prepare_fn, _, _ = _get_fp8_moe_ops()
        (w13_fp8, w13_scale), (w2_fp8, w2_scale) = prepare_fn(
            gate_up_weight, down_weight, use_ue8m0=fp8_use_ue8m0,
        )
        fp8_weights = [w13_fp8, w13_scale, w2_fp8, w2_scale]
        del w13_fp8, w13_scale, w2_fp8, w2_scale

    need_cold_any = bool(
        not ws.cold_fwd_synced or need_cold_fp8_sync or need_cold_leaf_sync or need_cold_combine_sync
    )
    try:
      for w_idx, (lo, hi, m_wave_total) in enumerate(waves):
        m_w = hi - lo
        is_full_slice = lo == 0 and hi == m_local
        x_w = hidden_states if is_full_slice else hidden_states[lo:hi].contiguous()
        wts_w = topk_weights if is_full_slice else topk_weights[lo:hi].contiguous()
        ids_w = topk_ids if is_full_slice else topk_ids[lo:hi].contiguous()
        out_w = out_buf if is_full_slice else out_buf[lo:hi]
        wave_send_cap = (
            None
            if max_send_slots_hint is None
            else min(m_w * top_k, int(max_send_slots_hint))
        )

        (
            x_uniq,
            recv_slot_meta_i32,
            meta_buf,
            recv_totals,
            send_tok_ids,
            send_tok_counts_l,
            send_tok_starts_l,
            send_slot_counts_l,
            send_slot_starts_l,
            recv_tok_counts,
            recv_tok_starts,
            recv_slot_counts,
            recv_slot_starts,
            inv_perm,
            tok_inv_perm,
            n_recv_tok_buf,
            n_recv_slot_buf,
            actual_recv_slot,
        ) = _stream_dedup_dispatch_wave(
            ws,
            x_w,
            wts_w,
            ids_w,
            m_wave_total=m_wave_total,
            local_experts=local_experts,
            need_weights=disp_need_weights,
            need_bwd_meta=disp_need_bwd_meta,
            is_capturing=is_capturing,
            exact_recv_bounds=exact_recv_bounds,
            max_send_slots_hint=wave_send_cap,
            overlap_mode=False,
            store_slot_k=disp_store_slot_k,
            prequant_fp8=use_prequant_dispatch,
        )

        wave_fp8_align = fp8_align
        wave_fp8_swq_bm = fp8_swq_bm
        if fp8_w8a8 and use_quack_fwd and exact_recv_bounds:
            wave_fp8_align = _select_fp8_ep_alignment(n_recv_slot_buf, local_experts, dev)
            wave_fp8_swq_bm = _select_fp8_swq_bm(n_recv_slot_buf)

        empty_recv = actual_recv_slot == 0
        x_uniq_box_s: list[torch.Tensor | None] | None = None
        if fp8_w8a8 and saved_waves is None and not empty_recv:
            x_uniq_box_s = [x_uniq]
            x_uniq = None  # type: ignore[assignment]
        y_src, y_src_idx, bwd_inverse, used_quack, local_meta = _stream_local_moe_forward_sorted(
            x_uniq,
            gate_up_weight,
            down_weight,
            recv_slot_meta_i32,
            recv_totals,
            recv_slot_counts,
            recv_slot_starts,
            recv_tok_starts,
            n_recv_tok_buf=n_recv_tok_buf,
            n_recv_slot_buf=n_recv_slot_buf,
            ep_size=ep_size,
            store_scores=save_state_for_bwd,
            need_tok_bounds=use_remote_leaf_combine,
            empty_local_recv=empty_recv,
            fp8_weights=fp8_weights,
            fp8_use_ue8m0=fp8_use_ue8m0,
            fp8_align=wave_fp8_align,
            fp8_swq_bm=wave_fp8_swq_bm,
            fp8_prequant_x=use_prequant_dispatch,
            hidden_override=hidden,
            x_uniq_box=x_uniq_box_s,
            release_fp8_weights=(w_idx == len(waves) - 1),
            # Warm the complementary overlapped DeepGEMM SM budget on Wave 1 of the cold sync
            # pass so subsequent overlapped waves hit cached cubins with zero cold JIT skew.
            overlap_dg_sms=(ovl_dg_sms if (ovl_dg_sms > 0 and w_idx == 1) else 0),
            overlap_dg_w2_sms=(ovl_dg_sms if (ovl_dg_sms > 0 and w_idx == 1) else 0),
        )
        del x_uniq_box_s
        if w_idx == len(waves) - 1:
            fp8_weights = None
        if use_remote_leaf_combine:
            assert y_src_idx is not None
            tb_leaf = local_meta[3]
            assert tb_leaf is not None
            remote_leaf_fn = (
                _run_remote_leaf_reduce_k8 if top_k == 8 else _run_remote_leaf_reduce_k10
            )
            y_leaf_uniq = remote_leaf_fn(
                y_src,
                y_src_idx,
                recv_slot_meta_i32,
                tb_leaf,
                recv_totals,
                n_recv_tok_buf=n_recv_tok_buf,
                hidden=hidden,
                local_experts=local_experts,
                leaves_per_rank=leaves_per_rank,
                empty_local_recv=empty_recv,
                cold_sync=bool(need_cold_leaf_sync and not is_capturing),
            )
            del y_src, recv_slot_meta_i32
            if y_src_idx is not bwd_inverse:
                del y_src_idx
        else:
            del recv_slot_meta_i32

        # Stream y back to home ranks (either compact leaf-reduced rows or sorted_out[inverse]).
        if use_remote_leaf_combine:
            n_send_tok_buf = max(
                1,
                min(m_w * ep_size, wave_send_cap if wave_send_cap is not None else m_w * top_k),
            )
            y_back = torch.empty(
                (n_send_tok_buf, leaves_per_rank, hidden), dtype=torch.bfloat16, device=dev,
            )
        else:
            n_send_slot_buf = max(1, wave_send_cap if wave_send_cap is not None else m_w * top_k)
            y_back = torch.empty((n_send_slot_buf, hidden), dtype=torch.bfloat16, device=dev)
        if need_cold_any and not is_capturing:
            torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P/FP8 cuModuleLoadData serialize guard
            ws.shm.exchange(0)
        launch_shared_now = (
            shared_leaves is None
            and shared_leaves_fn is not None
            and m_local > 0
        )
        if launch_shared_now and shared_overlap_ctx is not None:
            shared_overlap_ctx[1].record(main_stream)
        if use_remote_leaf_combine:
            _launch_p2p_stream_transfer(
                ws,
                y_leaf_uniq,
                y_back,
                recv_tok_counts,
                recv_tok_starts,
                send_tok_counts_l,
                send_tok_starts_l,
                row_bytes=leaves_per_rank * hidden * 2,
                src_idx=None,
                overlap_mode=False,
            )
            del y_leaf_uniq
        else:
            _launch_p2p_stream_transfer(
                ws,
                y_src,
                y_back,
                recv_slot_counts,
                recv_slot_starts,
                send_slot_counts_l,
                send_slot_starts_l,
                row_bytes=hidden * 2,
                src_idx=y_src_idx,
                overlap_mode=False,
            )
            del y_src
            if y_src_idx is not bwd_inverse:
                del y_src_idx
        if launch_shared_now:
            assert shared_leaves_fn is not None
            shared_leaves, shared_pending = _launch_deferred_shared_leaves(
                shared_leaves_fn,
                shared_overlap_ctx,
                main_stream,
                start_ev_recorded=(shared_overlap_ctx is not None),
            )
            _validate_ep_tree_args(
                ep_tree_leaves,
                shared_leaves,
                m_local=m_local,
                hidden=hidden,
                top_k=top_k,
                e_total=e_total,
                device=dev,
                dtype=hidden_states.dtype,
            )
        if need_cold_any and not is_capturing:
            torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P/FP8 cuModuleLoadData serialize guard
            ws.shm.exchange(0)

        if m_w > 0:
            if shared_pending:
                _join_deferred_shared_leaves(shared_leaves, shared_overlap_ctx, main_stream)
                shared_pending = False
            if use_remote_leaf_combine:
                _run_home_leaf_combine_k10(
                    y_back,
                    tok_inv_perm,
                    shared_leaves,
                    out_w,
                    lo=lo,
                    m_w=m_w,
                    m_local=m_local,
                    hidden=hidden,
                    ep_size=ep_size,
                    ep_tree_leaves=ep_tree_leaves,
                    leaves_per_rank=leaves_per_rank,
                    cold_sync=bool(need_cold_leaf_sync and not is_capturing),
                    multi_leaf_out=multi_leaf_out_ce,
                )
            else:
                _run_stream_wave_combine(
                    y_back,
                    wts_w,
                    ids_w,
                    inv_perm,
                    out_w,
                    lo=lo,
                    m_w=m_w,
                    m_local=m_local,
                    is_full_slice=is_full_slice,
                    hidden=hidden,
                    top_k=top_k,
                    e_total=e_total,
                    ep_tree_leaves=ep_tree_leaves,
                    shared_leaves=shared_leaves,
                    multi_leaf_count=multi_leaf_count,
                    raw_slot_out=raw_slot_out,
                    raw_slot_dest=raw_slot_dest,
                    combine_fn=combine_fn,
                )
        elif use_remote_leaf_combine and need_cold_leaf_sync and not is_capturing:
            _run_home_leaf_combine_k10(
                y_back,
                tok_inv_perm,
                shared_leaves,
                out_w,
                lo=lo,
                m_w=0,
                m_local=m_local,
                hidden=hidden,
                ep_size=ep_size,
                ep_tree_leaves=ep_tree_leaves,
                leaves_per_rank=leaves_per_rank,
                cold_sync=True,
                multi_leaf_out=multi_leaf_out_ce,
            )
        del y_back

        if saved_waves is not None:
            saved_waves.append(
                (
                    lo,
                    hi,
                    m_wave_total,
                    used_quack,
                    n_recv_tok_buf,
                    n_recv_slot_buf,
                    actual_recv_slot,
                    x_uniq,
                    bwd_inverse,
                    local_meta,
                    meta_buf,
                    send_tok_ids,
                    inv_perm,
                    tok_inv_perm,
                )
            )
        else:
            del x_uniq, bwd_inverse, local_meta, meta_buf
            del recv_totals, send_tok_ids, send_tok_counts_l, send_tok_starts_l
            del send_slot_counts_l, send_slot_starts_l, recv_tok_counts, recv_tok_starts
            del recv_slot_counts, recv_slot_starts, inv_perm, tok_inv_perm
    finally:
        if shared_pending:
            _join_deferred_shared_leaves(shared_leaves, shared_overlap_ctx, main_stream)
            shared_pending = False

    if shared_mlp_fn is not None:
        sh_out, sh_saved = _unpack_shared_mlp_result(shared_mlp_fn())
        if m_local > 0:
            out_buf.add_(sh_out)
        del sh_out
        if shared_mlp_saved_out is not None and sh_saved:
            shared_mlp_saved_out.extend(sh_saved)

    if need_cold_any and not is_capturing:
        torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P/FP8 cuModuleLoadData serialize guard
        ws.shm.exchange(0)
        ws.cold_fwd_synced = True
        if fp8_cold_key is not None:
            ws.cold_fp8_keys.add(fp8_cold_key)
        if leaf_cold_key is not None:
            ws.cold_leaf_keys.add(leaf_cold_key)
        if combine_cold_key is not None:
            ws.cold_combine_keys.add(combine_cold_key)
    if is_capturing:
        ws.pool.barrier(channel=2)
    return out_buf, saved_waves


def create_cross_host_m_exchange(
    pool: Any,
    ep_group: Any,
    ep_size: int,
    rank: int,
) -> Any:
    """Create cross-host m_local exchange for NVL72 FABRIC pools (TCP -> Store)."""
    if getattr(pool, "is_cross_host", False):
        tcp_ex = _CpuTcpMExchange.create(ep_group, pool, ep_size, rank)
        if tcp_ex is not None:
            return tcp_ex
        return _CpuStoreMExchange.create(ep_group, pool, ep_size, rank)
    return None
