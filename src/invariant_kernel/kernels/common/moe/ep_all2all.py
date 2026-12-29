# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Topology-invariant All-to-All Expert Parallelism for SM100 SwiGLU MoE.

Guarantees exact 0-ULP bitwise forward invariance across any EP world size
(``EP=1 == EP=2 == EP=4 == EP=8 == ...``) by separating communication from
floating-point reduction:

1. **Zero-Host-Sync Bounded-VRAM (``<= 128 MiB``) NVLink P2P Fast Path**
   (intra-node ``torch.distributed._symmetric_memory``):
   - Uses a single fixed ``<= 128 MiB`` :class:`SymmP2PPool` + :class:`SymmSlotRing`
     per ``(ep_group, device)`` (126 MiB L2-resident payload, zero growth, zero leak,
     safe with FSDP ``param_offload`` and vLLM sleep/wake), paired with a 2-page
     intra-node CPU shared-memory ``m_local`` exchange so all ranks deterministically
     agree on arbitrary ragged ``m_per_rank`` (including ``M_local == 0`` on some ranks
     and ``M_local = 45,000+`` on others) with **zero CUDA-to-host syncs**.
   - **Regime 1 (Single-Shot Fast Path, ``M_total * K <= max_single_slots``):**
     3-slot single-purpose ring (dispatch slot -> combine slot, 100% CUDA-Graph
     capturable), zero-copy direct output into symmetric combine buffer, fused
     P2P canonical combine (``ep_tree_leaves in {0, 4, 8}`` + ``shared_leaves``).
   - **Regime 2 (Streaming Deduplicated P2P Path, up to ``320K`` tokens):**
     Partitions global tokens proportionally across balanced waves so ordinary
     HBM stays bounded even at ``320K`` and under 100% routing skew. Within each
     wave, deduplicates tokens per destination rank (cutting ``x``, ``dy``, and
     remote-reduced ``dx`` NVLink traffic by ``2.65x`` at EP=4 / ``1.70x`` at EP=8),
     streams payloads through dual-die interleaved 2-CTAs/SM per-CTA-pair 2-slot
     NVLink mailboxes (strictly inside the ``<= 128 MiB`` L2-resident symmetric
     pool, monotonic per-link epochs, zero global barriers inside transfers),
     derives backward token-slot bounds locally on receiver (zero ``tok_meta``
     P2P transfer), runs QuACK grouped GEMM directly on deduplicated ``x_uniq``
     via ``A_idx``, fuses sorted-output gather directly into the P2P combine
     pusher, and combines multi-wave ``shared_leaves`` zero-copy.
2. **Automatic NCCL ``dist.all_to_all_single`` Fallback** (multi-node EP or
   explicit ``use_symm_p2p=False``):
   - Uses packed byte-exact ``dist.all_to_all_single`` + ``sm100_swiglu_moe_combine_slots``.
3. **Autograd Backward**:
   - Uses symmetric NVLink P2P grad dispatch & canonical home-rank ``dx`` / ``droute``
     combine across both single-shot and streaming regimes, with automatic NCCL
     fallback.
"""

from __future__ import annotations

import contextlib
import ctypes
from dataclasses import dataclass, field, replace
import functools
import math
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

from ..arch import cute_compile_options, is_sm100, sm_count
from ..checkpoint_frame import active_checkpoint_frame, detect_checkpoint_phase
from ..cute_aot_cache import load_or_compile_cute_aot
from ..degradation import record_degradation
from ..dist_p2p import (
    SYMM_NUM_SLOTS,
    SymmP2PPool,
    SymmSlotRing,
    _collective_all_ok,
    align_up,
)
from ..triton_ptx_math import tl_ex2_noftz, tl_rcp_approx
from .gather_combine import _gather_combine_k8_1d
from .sm100_swiglu import (
    _HAS_QUACK_SM100,
    W13_ACTIVATION_GEGLU,
    W13_ACTIVATION_SITU,
    W13_ACTIVATION_SWIGLU,
    _ep_leaf_bucket,
    _ep_tree_1d_launch_cfg,
    _ep_tree_k10_compact_reduce,
    _patch_quack_sm100,
    _quack_gi,
    _quack_sm100_config,
    _resolve_w13_activation,
    _situ_interleaved_bf16_kernel,
    _situ_quack_exact_bf16,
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
    _resolve_bwd_activation,
    _select_dsitu_epi,
    _select_dswiglu_epi,
    _sm100_gemm_config,
    sm100_swiglu_moe_backward,
)
from .triton_sort import _fwd_keyed_add, _sort_v2_counts_to_cu_kernel


# ---------------------------------------------------------------------------
# Bounded <= 128 MiB L2-Resident Symmetric Pool & Streaming Constants
# ---------------------------------------------------------------------------
# Keep dist_p2p.DEFAULT_SYMM_MAX_BYTES (40 MiB) untouched for TP; EP streaming
# uses its own bounded 128 MiB static pool (126 MiB payload fits inside B200's
# 126 MiB L2 cache while giving 3.23x larger per-CTA mailboxes at EP=4/EP=8).

_EP_SYMM_MAX_BYTES = 128 * 1024 * 1024  # 128 MiB hard ceiling per rank (<0.07% of 180 GiB HBM)
_EP_SIG_BYTES = 16384  # 16 KiB dedicated signal + streaming-metadata pad at end of pool
_EP_SLOT_BYTES = 42 * 1024 * 1024  # 42 MiB/slot -> 3 * 42 MiB + 16 KiB = 126.016 MiB <= 128 MiB
_STREAM_PAYLOAD_BYTES = SYMM_NUM_SLOTS * _EP_SLOT_BYTES  # 126 MiB contiguous L2-resident payload
_STREAM_MAX_CTAS_PER_PEER = 64
_MAX_P2P_EP_SIZE = 16

# Single-shot slot header offsets (all 16B / 4KB aligned inside each 42 MiB slot).
_META_SEND_COUNTS_OFF = 0
_META_SEND_STARTS_OFF = 128
_META_RECV_STARTS_OFF = 256
_WS_DISPATCH_OFF = 4096

# Signal-pad offsets (relative to pool_base + _STREAM_PAYLOAD_BYTES).
_SIG_PROD_OFF = 0  # int32[16, 64] = 4096 B
_SIG_CONS_OFF = 4096  # int32[16, 64] = 4096 B
_SIG_STREAM_META_OFF = 8192  # 2 ping-pong meta slots * 512 B = 1024 B
_STREAM_META_STRIDE = 512
_SMETA_SEND_TOK_COUNTS = 0
_SMETA_SEND_SLOT_COUNTS = 64
_SMETA_SEND_TOK_STARTS = 128
_SMETA_SEND_SLOT_STARTS = 192
_SMETA_RECV_TOK_STARTS = 256
_SMETA_RECV_SLOT_STARTS = 320

# Streaming wave sizing & backward saved-state caps (bounds ordinary HBM up to 320K+).
# 1,310,720 slots/wave keeps 4xB200 16K/32K in 1 wave (zero multi-wave dw2/dw13 split tax,
# overlapped via intra-wave droute||dw2 and dx_back||dw13), splits 8xB200 32K SFT (2.62M slots)
# into 2 pipelined waves overlapping P2P comm on comm_stream with QuACK GEMMs, and partitions
# GLM-5.3 8xB200 M=65536 K=8 (4.19M slots) into 4 pipelined waves (-24.9 GiB Reserved HBM vs
# 2-wave for 744B SFT FP8 cache & RL ppo_max_tok=69632 safety).
_DEFAULT_STREAM_WAVE_MAX_SLOTS = 1310720
_STREAM_WAVE_MAX_SLOTS = _DEFAULT_STREAM_WAVE_MAX_SLOTS
# 81920 * 8 = 655360 covers 32G/64G RL (configs/rl/models/glm5.yaml ppo_max_token_len_per_gpu
# <= 81920 at EP=8) so RL stays on the fast save_x_uniq=True + async fc1_end_w path without
# 12 GiB sorted_dx OOM.
_DEFAULT_STREAM_MAX_SAVE_UNIQ_TOKENS = 655360
_STREAM_MAX_SAVE_UNIQ_TOKENS = _DEFAULT_STREAM_MAX_SAVE_UNIQ_TOKENS
# 131072 * 8 = 1048576 covers 8xB200 131K/GPU Pure-FP8 SFT for K<=6 (DeepSeek-V4.1, 5 waves,
# ~2.84 GiB FP8 packed x_uniq + 11.5 GiB capped fc1_saved freed per checkpointed layer) on
# >=140 GiB HBM devices without relaxing BF16 or K>6 (GLM-5.3/Inkling-2) memory bounds.
_STREAM_MAX_SAVE_UNIQ_TOKENS_FP8_K6 = 1048576
_STREAM_SAVE_UNIQ_FP8_K6_MIN_HBM_BYTES = 140 * (1024 ** 3)
_STREAM_THREADS = 1024
_STREAM_WARPS = _STREAM_THREADS // 32


def _effective_stream_wave_max_slots(device: torch.device | None = None) -> int:
    """Return deterministic, rank-invariant per-wave slot cap."""
    del device
    return max(1, int(_STREAM_WAVE_MAX_SLOTS))


def _stream_save_x_uniq_bytes_per_token(
    *,
    hidden: int,
    top_k: int,
    ep_size: int,
    fp8_w8a8: bool,
    exact_recv_bounds: bool = False,
) -> float:
    """Return physical retained bytes per aggregate token ``m_total`` for ``save_x_uniq``.

    When ``exact_recv_bounds=False`` (zero-sync streaming EP default), each wave physically
    allocates and retains:
    - ``x_uniq`` ``[m_wave_total, row_bytes]`` + ``tok_bounds`` ``[m_wave_total, 2] * 4B``
    - ``bwd_inverse`` + ``rows`` + ``sorted_scores`` ``[m_wave_total * top_k] * 4B`` each (``12 * K`` B)
    - home-rank ``send_tok_ids`` + ``tok_inv_perm`` (``<= 8B``) + ``inv_perm`` (``4 * K / ep`` B).

    Occupancy compaction (``p_hit * 1.25``) applies only when ``exact_recv_bounds=True``
    actually shrinks the allocated ``x_uniq`` and slot receive buffers.
    """
    ep = max(1, int(ep_size))
    k = max(1, int(top_k))
    h = max(1, int(hidden))
    row_bytes = _fp8_packed_row_layout(h)[1] if fp8_w8a8 else (h * 2)
    if exact_recv_bounds:
        p_hit = 1.0 - (1.0 - 1.0 / ep) ** k
        tok_factor = min(1.0, p_hit * 1.25)
        return (tok_factor * (row_bytes + 8.0)) + 8.0 + (16.0 * k / ep)
    return float(row_bytes + 16 + 12 * k) + (4.0 * k / ep)


def _estimate_stream_save_x_uniq_bytes(
    m_total: int,
    *,
    hidden: int,
    top_k: int,
    ep_size: int,
    fp8_w8a8: bool,
    exact_recv_bounds: bool = False,
) -> int:
    """Rank-invariant physical byte estimate of retained ``x_uniq`` + wave metadata buffers."""
    m = max(0, int(m_total))
    if m == 0:
        return 0
    bytes_per_tok = _stream_save_x_uniq_bytes_per_token(
        hidden=hidden,
        top_k=top_k,
        ep_size=ep_size,
        fp8_w8a8=fp8_w8a8,
        exact_recv_bounds=exact_recv_bounds,
    )
    return int(math.ceil(m * bytes_per_tok))


def _effective_stream_max_save_uniq_tokens(
    *,
    fp8_w8a8: bool,
    fp8_backward: bool,
    top_k: int,
    hidden: int | None = None,
    ep_size: int | None = None,
    device: torch.device | None = None,
    total_memory_bytes: int | None = None,
    exact_recv_bounds: bool = False,
) -> int:
    """Return deterministic, rank-invariant ``m_total`` cap for ``save_x_uniq``.

    When ``hidden`` and ``ep_size`` are provided (live EP streaming dispatch) and
    total device HBM is known (group-wide MIN across EP ranks via
    ``ws.group_total_memory_bytes``), derives the token cap from actual physically
    allocated ``x_uniq`` + metadata capacities under a rank-invariant HBM byte
    budget (``4.5%`` HBM for Pure-FP8 fwd+bwd, ``7.0%`` for BF16/STE) instead of
    a static magic token count or optimistic occupancy-only estimate. Any explicit
    monkeypatch of ``_STREAM_MAX_SAVE_UNIQ_TOKENS`` always takes precedence for
    unit tests.
    """
    base = max(0, int(_STREAM_MAX_SAVE_UNIQ_TOKENS))
    if base != _DEFAULT_STREAM_MAX_SAVE_UNIQ_TOKENS:
        return base
    if total_memory_bytes is None:
        if device is not None and device.type == "cuda" and torch.cuda.is_available():
            total_memory_bytes = int(torch.cuda.get_device_properties(device).total_memory)
    if hidden is not None and ep_size is not None and total_memory_bytes is not None and int(total_memory_bytes) > 0:
        bytes_per_m_total = _stream_save_x_uniq_bytes_per_token(
            hidden=int(hidden),
            top_k=int(top_k),
            ep_size=int(ep_size),
            fp8_w8a8=bool(fp8_w8a8),
            exact_recv_bounds=bool(exact_recv_bounds),
        )
        budget_num, budget_den = (9, 200) if (fp8_w8a8 and fp8_backward) else (7, 100)
        save_budget_bytes = (int(total_memory_bytes) * budget_num) // budget_den
        return max(0, int(save_budget_bytes // max(1.0, bytes_per_m_total)))
    if not (fp8_w8a8 and fp8_backward and int(top_k) <= 6):
        return base
    if total_memory_bytes is None:
        return base
    if int(total_memory_bytes) >= _STREAM_SAVE_UNIQ_FP8_K6_MIN_HBM_BYTES:
        return _STREAM_MAX_SAVE_UNIQ_TOKENS_FP8_K6
    return base


def _max_single_shot_slots(hidden: int) -> int:
    packed_stride_bf16 = ((int(hidden) + 7) // 8) * 8 + 8
    usable = _EP_SLOT_BYTES - _WS_DISPATCH_OFF - 256
    return max(0, usable // (packed_stride_bf16 * 2))


_STREAM_CTA_LAYOUT_CACHE: dict[tuple[int, int, int, bool], tuple[int, int, int, int, int, int, int]] = {}


def _fp8_packed_row_layout(hidden: int) -> tuple[int, int, int]:
    """Return ``(a1_s_cols, row_bytes_fp8, row_i32)`` for 32B-aligned packed FP8+UE8M0 token rows."""
    a1_s_cols = (int(hidden) + 511) >> 9
    scale_bytes = align_up(a1_s_cols * 4, 32)
    row_bytes_fp8 = int(hidden) + scale_bytes
    return a1_s_cols, row_bytes_fp8, row_bytes_fp8 >> 2


def _fp8_dx_packed_row_layout(hidden: int) -> tuple[int, int, int]:
    """Return ``(s_blocks, row_bytes_dx, row_bf16)`` for 32B-aligned 1x64 INT8 + BF16-scale ``dx`` rows."""
    s_blocks = int(hidden) >> 6
    scale_bytes = align_up(s_blocks * 2, 32)
    row_bytes_dx = int(hidden) + scale_bytes
    return s_blocks, row_bytes_dx, row_bytes_dx >> 1


def _compute_stream_cta_layout(
    ep_size: int,
    device: torch.device,
    row_bytes: int,
    *,
    overlap_mode: bool = False,
) -> tuple[int, int, int, int, int, int, int]:
    """Return ``(active_k, active_local, peer_stride, cta_stride, half_slot_bytes, chunk_rows, mb_row_bytes)``.

    ``(peer_stride, cta_stride, half_slot_bytes)`` depend only on ``(ep_size, device)``
    (never ``row_bytes`` or ``overlap_mode``) so every ``(src, dst, k_idx)`` link owns a
    permanently disjoint mailbox slice across consecutive heterogeneous-width and
    solo/overlapped transfers.
    """
    dev_idx = -1 if device.index is None else int(device.index)
    cache_key = (int(ep_size), dev_idx, int(row_bytes), bool(overlap_mode))
    cached = _STREAM_CTA_LAYOUT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    n_peers = ep_size - 1
    n_sms = max(2 * n_peers + 1, int(sm_count(device)))
    # 1024-thread CTAs saturate NVLink 5 (~620 GB/s solo, ~553 GB/s overlapped) in a compact
    # CTA grid (<= 1 CTA/SM), yielding 2x-3.5x larger L2 mailboxes while leaving 70%+ of SMs
    # free for concurrent QuACK Tensor Core GEMMs and shared_expert when overlap_mode=True.
    if n_peers == 1:
        local_ctas_base = min(32, max(16, (n_sms + 3) // 4))
        local_ctas_base = max(2, (local_ctas_base // 2) * 2)
        sm_headroom = min(16, max(4, n_sms // 9))
        target_remote_ctas = max(2, min(64, n_sms - local_ctas_base - sm_headroom))
    else:
        local_ctas_base = min(24, max(8, (n_sms + 2 * ep_size - 1) // (2 * ep_size)))
        local_ctas_base = max(2, (local_ctas_base // 2) * 2)
        sm_headroom = min(16, max(4, n_sms // 12))
        # At EP=8, k_base=6 yields 1.50 MiB L2-resident half-slots (128 rows/step at H=6144 vs 96),
        # improving overlapped k=3 NVLink bandwidth while keeping solo 94 CTAs near full roofline.
        cap_pct = 64 if ep_size == 8 else (66 if ep_size <= 4 else 82)
        target_remote_ctas = max(
            2 * n_peers,
            min(n_sms - local_ctas_base - sm_headroom, (n_sms * cap_pct) // 100),
        )
    max_k = min(_STREAM_MAX_CTAS_PER_PEER, max(1, target_remote_ctas // (2 * n_peers)))
    peer_stride = ((_STREAM_PAYLOAD_BYTES // n_peers) // 4096) * 4096
    rb = max(4, int(row_bytes))
    mb_row_bytes = 4 if rb == 4 else align_up(rb, 16)
    k_base = max_k
    while k_base > 1:
        cta_stride = ((peer_stride // k_base) // 512) * 512
        half_slot_bytes = ((cta_stride // 2) // 256) * 256
        if half_slot_bytes >= max(mb_row_bytes, 16384):
            break
        k_base //= 2
    cta_stride = ((peer_stride // k_base) // 512) * 512
    half_slot_bytes = ((cta_stride // 2) // 256) * 256
    chunk_rows = half_slot_bytes // mb_row_bytes
    if chunk_rows < 1:
        raise RuntimeError(
            f"EP streaming mailbox too small for row_bytes={row_bytes} at ep_size={ep_size}"
        )
    # Small metadata / scalar transfers (<= 16 B/row) use 1 link/peer + 2 local CTAs (even grid
    # for SM100 2-CTA cluster packing, matching solo latency at 3.75x lower SM footprint).
    if rb <= 16:
        active_k = 1
        active_local = 2
    elif overlap_mode:
        # Compact overlapped P2P CTA grids on narrow/medium rows (< 12288 B, e.g. pre-quantized
        # FP8 x/dy, INT8 dx, and Inkling-2 BF16 y_back) free 10-22 additional SM100 SMs for
        # concurrent static-persistent DeepGEMM while keeping wide rows (>= 12288 B, GLM-5.3)
        # at ~31-33% SMs (46 CTAs / 102 DG SMs on 148-SM B200). Always even local_ctas & grid.
        if rb <= 6656:
            ovl_pct = 24 if ep_size == 2 else (20 if ep_size <= 4 else 22)
        elif rb < 12288:
            ovl_pct = 26
        else:
            ovl_pct = 31 if ep_size <= 4 else 33
        ovl_budget = max(2 * n_peers + 2, (n_sms * ovl_pct) // 100)
        active_local = max(2, (min(local_ctas_base, ovl_budget // (ep_size + 1)) // 2) * 2)
        active_k = max(1, min(k_base, (ovl_budget - active_local) // (2 * n_peers)))
    else:
        active_k = k_base
        active_local = local_ctas_base
    res = (active_k, active_local, peer_stride, cta_stride, half_slot_bytes, chunk_rows, mb_row_bytes)
    _STREAM_CTA_LAYOUT_CACHE[cache_key] = res
    return res


def _compute_overlap_dg_sms(ep_size: int, device: torch.device, row_bytes: int) -> int:
    """Return even DeepGEMM SM budget complementary to overlapped 2-CTA-clustered P2P."""
    if ep_size <= 1 or not is_sm100(device):
        return 0
    n_sms = int(sm_count(device))
    k_ovl, loc_ovl, *_ = _compute_stream_cta_layout(
        ep_size, device, max(32, int(row_bytes)), overlap_mode=True,
    )
    grid_comm = 2 * (ep_size - 1) * k_ovl + loc_ovl
    free_sms = ((n_sms - grid_comm) // 2) * 2
    if free_sms < 32 or free_sms >= n_sms:
        return 0
    return free_sms


# ---------------------------------------------------------------------------
# Zero-CUDA-Sync Intra-Node CPU Shared-Memory m_local Exchange
# ---------------------------------------------------------------------------

_CPU_SHM_BYTES = 8192
_CPU_SHM_MAGIC_OFF = 4096


def _close_shm_mmap(mm: mmap.mmap) -> None:
    try:
        mm.close()
    except Exception:
        pass


class _CpuShmMExchange:
    """Lock-free 2-page POSIX shm exchange for ``m_local`` (zero CUDA sync)."""

    def __init__(self, ep_size: int, rank: int, mm: mmap.mmap) -> None:
        self.ep_size = int(ep_size)
        self.rank = int(rank)
        self._mm = mm
        self._arr = (ctypes.c_int64 * (_CPU_SHM_BYTES // 8)).from_buffer(mm)
        self._epoch = 0
        self._finalizer = weakref.finalize(self, _close_shm_mmap, mm)

    @classmethod
    def create(cls, pool: Any, ep_size: int, rank: int) -> "_CpuShmMExchange | None":
        if pool is None or ep_size <= 0 or not (0 <= rank < ep_size):
            return None
        if not pool.ensure_capacity(1024):
            return None

        peer_u8 = pool.peer_u8
        if len(peer_u8) < ep_size:
            return None
        local_buf = peer_u8[rank]

        shm_path: str | None = None
        magic = 0
        if rank == 0:
            shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else tempfile.gettempdir()
            try:
                fd, shm_path = tempfile.mkstemp(prefix="invrl_ep_m_", dir=shm_dir)
                try:
                    os.ftruncate(fd, _CPU_SHM_BYTES)
                    magic = secrets.randbits(62) + 1
                    mm0 = mmap.mmap(fd, _CPU_SHM_BYTES)
                    try:
                        arr0 = (ctypes.c_int64 * (_CPU_SHM_BYTES // 8)).from_buffer(mm0)
                        arr0[_CPU_SHM_MAGIC_OFF // 8] = magic
                        del arr0
                    finally:
                        mm0.close()
                finally:
                    os.close(fd)
            except OSError:
                if shm_path is not None:
                    try:
                        os.unlink(shm_path)
                    except OSError:
                        pass
                shm_path = None
                magic = 0

            hdr = torch.zeros(512, dtype=torch.uint8)
            path_bytes = shm_path.encode("utf-8") if isinstance(shm_path, str) else b""
            if path_bytes and len(path_bytes) <= 496 and magic > 0:
                hdr[:8].view(torch.int64)[0] = magic
                hdr[8:16].view(torch.int64)[0] = len(path_bytes)
                hdr[16 : 16 + len(path_bytes)] = torch.frombuffer(bytearray(path_bytes), dtype=torch.uint8)
            elif shm_path is not None:
                try:
                    os.unlink(shm_path)
                except OSError:
                    pass
                shm_path = None
                magic = 0
            local_buf[:512].copy_(hdr)

        pool.barrier(channel=0)

        hdr_cpu = peer_u8[0][:512].detach().cpu()
        bcast_magic = int(hdr_cpu[:8].view(torch.int64)[0].item())
        path_len = int(hdr_cpu[8:16].view(torch.int64)[0].item())
        bcast_path: str | None = None
        if bcast_magic > 0 and 0 < path_len <= 496:
            try:
                bcast_path = bytes(hdr_cpu[16 : 16 + path_len].tolist()).decode("utf-8")
            except UnicodeDecodeError:
                bcast_path = None

        mm: mmap.mmap | None = None
        local_ok = False
        if isinstance(bcast_path, str) and bcast_magic > 0:
            try:
                fd = os.open(bcast_path, os.O_RDWR)
                try:
                    mm = mmap.mmap(fd, _CPU_SHM_BYTES)
                finally:
                    os.close(fd)
                arr = (ctypes.c_int64 * (_CPU_SHM_BYTES // 8)).from_buffer(mm)
                if int(arr[_CPU_SHM_MAGIC_OFF // 8]) == bcast_magic:
                    local_ok = True
                del arr
            except OSError:
                local_ok = False

        local_buf[512].fill_(1 if local_ok else 0)
        pool.barrier(channel=1)

        all_ok = all(int(peer_u8[peer][512].item()) == 1 for peer in range(ep_size))

        pool.barrier(channel=0)
        if local_buf.device.type == "cuda":
            torch.cuda.current_stream(local_buf.device).synchronize()
        if rank == 0 and isinstance(shm_path, str):
            try:
                os.unlink(shm_path)
            except OSError:
                pass
        local_buf[:1024].zero_()
        pool.barrier(channel=1)
        if local_buf.device.type == "cuda":
            torch.cuda.current_stream(local_buf.device).synchronize()

        if not all_ok or mm is None:
            if mm is not None:
                _close_shm_mmap(mm)
            return None
        return cls(ep_size, rank, mm)

    def exchange(self, m_local: int) -> tuple[int, ...]:
        """Exchange Python ``int`` ``m_local`` across all EP ranks with zero CUDA sync."""
        self._epoch += 1
        ep = self._epoch
        slot_base = (ep & 3) * 128  # 4 slots * 1024 B (128 int64)
        arr = self._arr
        my_idx = slot_base + self.rank * 8  # 64 B (8 int64) per rank cache line
        arr[my_idx] = int(m_local)
        arr[my_idx + 1] = ep

        out = [0] * self.ep_size
        for peer in range(self.ep_size):
            p_idx = slot_base + peer * 8
            spins = 0
            while arr[p_idx + 1] < ep:
                spins += 1
                if (spins & 0x3FF) == 0:
                    time.sleep(0)
            out[peer] = int(arr[p_idx])
        return tuple(out)


# ---------------------------------------------------------------------------
# Workspace Pool (Single Fixed <= 128 MiB L2-Resident SymmP2PPool per (ep_group, device))
# ---------------------------------------------------------------------------


@dataclass
class _SymmEPWorkspace:
    ep_size: int
    rank: int
    device: torch.device
    pool: SymmP2PPool
    ring: SymmSlotRing
    shm: _CpuShmMExchange
    generation: int
    slot_ptrs_dev: tuple[torch.Tensor, ...]
    send_counts_i32: tuple[torch.Tensor, ...]
    send_starts_i32: tuple[torch.Tensor, ...]
    recv_starts_symm_i32: tuple[torch.Tensor, ...]
    payload_u8: tuple[torch.Tensor, ...]
    pool_ptrs_dev: torch.Tensor
    sig_ptrs_dev: torch.Tensor
    stream_meta_send_tok_counts: tuple[torch.Tensor, ...]
    stream_meta_send_slot_counts: tuple[torch.Tensor, ...]
    stream_meta_send_tok_starts: tuple[torch.Tensor, ...]
    stream_meta_send_slot_starts: tuple[torch.Tensor, ...]
    stream_meta_recv_tok_starts: tuple[torch.Tensor, ...]
    stream_meta_recv_slot_starts: tuple[torch.Tensor, ...]
    prod_epoch_dev: torch.Tensor
    cons_epoch_dev: torch.Tensor
    n_send_dev: torch.Tensor
    dummy_u8: torch.Tensor
    dummy_i32: torch.Tensor
    single_inv_perm: torch.Tensor
    single_send_slots: torch.Tensor
    single_x_recv_flat: torch.Tensor
    single_eids_recv: torch.Tensor
    single_w_recv: torch.Tensor
    eager_slot: int = 0
    stream_meta_idx: int = 0
    last_mode: int = 0  # 0=init, 1=single_shot, 2=streaming, 3=graph
    cold_fwd_synced: bool = False
    cold_fwd_bwdmeta_synced: bool = False
    cold_bwd_synced: bool = False
    cold_bwd_fp8_synced: bool = False
    cold_bwd_dequant_synced: bool = False
    cold_dedup_modes: set[tuple[bool, ...]] = field(default_factory=set)
    cold_fp8_keys: set[tuple[int, ...]] = field(default_factory=set)
    cold_leaf_keys: set[tuple[Any, ...]] = field(default_factory=set)
    cold_combine_keys: set[tuple[bool, bool, int, int, int]] = field(default_factory=set)
    comm_stream: torch.cuda.Stream | None = None
    comm_start_ev: torch.cuda.Event | None = None
    comm_done_ev: torch.cuda.Event | None = None
    comm_ev_pool: list[torch.cuda.Event] = field(default_factory=list)
    admit_dev: torch.Tensor | None = None
    admit_seq: int = 0
    bwd_meta_host_ring: torch.Tensor | None = None
    bwd_meta_events: list[torch.cuda.Event] = field(default_factory=list)
    bwd_meta_gens: list[int] = field(default_factory=list)
    bwd_meta_ring_cursor: int = 0
    bwd_meta_gen_counter: int = 0
    group_total_memory_bytes: int = 0
    bw_ce: Any = None
    bw_ce_failed: bool = False
    bw_ce_skip_shapes: set[tuple[Any, ...]] = field(default_factory=set)
    bw_ce_plan_cache: dict[tuple[Any, ...], tuple[Any, int]] = field(default_factory=dict)
    bw_ce_r_meta: list[torch.Tensor | None] = field(default_factory=lambda: [None, None])
    bw_ce_s_meta: list[torch.Tensor | None] = field(default_factory=lambda: [None, None])
    bw_ce_dedup_bufs: list[list[torch.Tensor | None]] = field(default_factory=list)
    bw_ce_sort_bufs: list[torch.Tensor | None] = field(default_factory=lambda: [None, None, None, None, None, None])
    bw_ce_scale_ws: list[torch.Tensor | None] = field(default_factory=lambda: [None])
    dedup_tile_buf: list[torch.Tensor | None] = field(default_factory=lambda: [None, None])
    mex_cuda: Any | None = None

    def alloc_bwd_meta_slot(self) -> tuple[torch.Tensor, torch.cuda.Event, torch.Tensor]:
        """Allocate a pinned 1-element int32 host slot + CUDA event + immutable ``[slot, gen]`` token.

        The immutable 2-element CPU ``int64`` token is saved in ``ctx.save_for_backward`` so
        ``torch.utils.checkpoint(..., use_reentrant=False)`` swaps Pass-2's real token into
        Pass-1's autograd context, and wrap-around reuse is detected via ``bwd_meta_gens[slot]``.
        """
        ring_size = 1024
        if self.bwd_meta_host_ring is None:
            self.bwd_meta_host_ring = torch.full((ring_size,), -1, dtype=torch.int32, pin_memory=True)
            self.bwd_meta_events = [torch.cuda.Event(enable_timing=False) for _ in range(ring_size)]
            self.bwd_meta_gens = [0] * ring_size
        slot = self.bwd_meta_ring_cursor
        self.bwd_meta_ring_cursor = (slot + 1) % ring_size
        self.bwd_meta_gen_counter += 1
        gen = self.bwd_meta_gen_counter
        self.bwd_meta_gens[slot] = gen
        view = self.bwd_meta_host_ring[slot : slot + 1]
        meta_tok = torch.tensor([slot, gen], dtype=torch.int64)
        return view, self.bwd_meta_events[slot], meta_tok

    def resolve_bwd_meta_end(self, meta_tok: torch.Tensor | None) -> int | None:
        """Synchronize the async 4B D2H event (recorded in forward sort) and return ``end_row``.

        Returns ``None`` if the ring slot was overwritten by a later wrap-around allocation
        (``self.bwd_meta_gens[slot] != expected_gen``), forcing safe full-bound fallback.
        """
        if meta_tok is None or meta_tok.numel() < 2:
            return None
        slot = int(meta_tok[0].item())
        if slot == -2:
            return 0
        expected_gen = int(meta_tok[1].item())
        if (
            slot < 0
            or expected_gen <= 0
            or self.bwd_meta_host_ring is None
            or slot >= len(self.bwd_meta_gens)
            or self.bwd_meta_gens[slot] != expected_gen
        ):
            return None
        self.bwd_meta_events[slot].synchronize()  # host-sync-ok: async 4B D2H recorded in forward sort before GEMM1/GEMM2/combine
        if self.bwd_meta_gens[slot] != expected_gen:
            return None
        val = int(self.bwd_meta_host_ring[slot].item())  # host-sync-ok: reading already-synced 1-element pinned CPU int32
        return val if val >= 0 else None

    def next_admit_target(self, grid_ctas: int) -> int:
        nxt = (self.admit_seq + int(grid_ctas)) & 0xFFFFFFFF
        self.admit_seq = nxt
        return nxt - 0x100000000 if nxt >= 0x80000000 else nxt

    def ensure_comm_events(self, count: int) -> list[torch.cuda.Event]:
        while len(self.comm_ev_pool) < count:
            self.comm_ev_pool.append(torch.cuda.Event())
        return self.comm_ev_pool

    def next_single_slot(self) -> int:
        s = self.eager_slot
        self.eager_slot = (s + 1) % SYMM_NUM_SLOTS
        return s

    def next_stream_meta_slot(self, *, is_capturing: bool) -> int:
        if is_capturing:
            return 0
        s = self.stream_meta_idx
        self.stream_meta_idx ^= 1
        return s

    def ensure_mode(self, mode: int) -> None:
        if self.last_mode != 0 and self.last_mode != mode:
            self.pool.barrier(channel=0)
        self.last_mode = mode

    def ensure_single_scratch(self, n_slots: int, hidden: int) -> None:
        if self.single_inv_perm.numel() < n_slots:
            self.single_inv_perm = torch.empty((n_slots,), dtype=torch.int32, device=self.device)
            self.single_send_slots = torch.empty((n_slots,), dtype=torch.int32, device=self.device)
        if self.single_eids_recv.numel() < n_slots:
            self.single_eids_recv = torch.empty((n_slots,), dtype=torch.int32, device=self.device)
            self.single_w_recv = torch.empty((n_slots,), dtype=torch.float32, device=self.device)
        need_elems = n_slots * hidden
        if self.single_x_recv_flat.numel() < need_elems:
            self.single_x_recv_flat = torch.empty((need_elems,), dtype=torch.bfloat16, device=self.device)


_EP_WS_CACHE: dict[int, _SymmEPWorkspace] = {}
_EP_WS_UNSUPPORTED: set[int] = set()


def _get_or_init_symm_workspace(
    ep_group: dist.ProcessGroup,
    device: torch.device,
    ep_size: int,
    rank: int,
    hidden: int = 2560,
) -> _SymmEPWorkspace | None:
    del hidden
    if ep_size <= 1 or ep_size > _MAX_P2P_EP_SIZE:
        return None
    total_bytes = _STREAM_PAYLOAD_BYTES + _EP_SIG_BYTES
    assert total_bytes <= _EP_SYMM_MAX_BYTES
    pool = SymmP2PPool.get_or_create(
        ep_group,
        device,
        total_bytes,
        expected_world_size=ep_size,
        tag="ep_all2all",
        max_bytes=_EP_SYMM_MAX_BYTES,
    )
    if pool is None or pool.rank != rank:
        return None

    pid = id(pool)
    if pid in _EP_WS_UNSUPPORTED:
        return None
    ws = _EP_WS_CACHE.get(pid)
    if ws is not None and ws.pool is pool and ws.generation == pool.generation:
        return ws

    if getattr(pool, "is_cross_host", False):
        from ._ep_blackwell_ce import create_cross_host_m_exchange

        shm = create_cross_host_m_exchange(pool, ep_group, ep_size, rank)
    else:
        shm = _CpuShmMExchange.create(pool, ep_size, rank)
    if shm is None:
        _EP_WS_UNSUPPORTED.add(pid)
        return None

    ring = SymmSlotRing(
        pool,
        slot_bytes=_EP_SLOT_BYTES,
        sig_bytes=_EP_SIG_BYTES,
        num_slots=SYMM_NUM_SLOTS,
        max_bytes=_EP_SYMM_MAX_BYTES,
    )
    # Zero the entire 16 KiB signal/meta pad cleanly across all ranks before first use,
    # and synchronize group-wide minimum GPU HBM capacity so heterogeneous/MIG EP ranks
    # always compute identical collective scheduling thresholds (e.g. save_x_uniq).
    local_sig_u8 = pool.peer_u8[rank][_STREAM_PAYLOAD_BYTES : _STREAM_PAYLOAD_BYTES + _EP_SIG_BYTES]
    if device.type == "cuda":  # host-sync-ok: one-time workspace setup before first EP collective
        torch.cuda.current_stream(device).synchronize()
    local_total_mem = (
        int(torch.cuda.get_device_properties(device).total_memory)
        if (device.type == "cuda" and torch.cuda.is_available())
        else 0
    )
    local_total_mib = local_total_mem // (1024 * 1024)
    min_total_mib = min(shm.exchange(local_total_mib))
    group_total_memory_bytes = (
        int(min_total_mib) * (1024 * 1024) if min_total_mib > 0 else local_total_mem
    )
    local_sig_u8.zero_()
    if device.type == "cuda":  # host-sync-ok: one-time workspace setup before first EP collective
        torch.cuda.current_stream(device).synchronize()
    shm.exchange(0)

    slot_ptrs_dev = tuple(ring.slot_ptrs_dev(s) for s in range(SYMM_NUM_SLOTS))
    send_counts_i32 = tuple(
        ring.local_view(s, (16,), torch.int32, byte_offset=_META_SEND_COUNTS_OFF)
        for s in range(SYMM_NUM_SLOTS)
    )
    send_starts_i32 = tuple(
        ring.local_view(s, (16,), torch.int32, byte_offset=_META_SEND_STARTS_OFF)
        for s in range(SYMM_NUM_SLOTS)
    )
    recv_starts_symm_i32 = tuple(
        ring.local_view(s, (16,), torch.int32, byte_offset=_META_RECV_STARTS_OFF)
        for s in range(SYMM_NUM_SLOTS)
    )
    payload_bytes = _EP_SLOT_BYTES - _WS_DISPATCH_OFF
    payload_u8 = tuple(
        ring.local_view(s, (payload_bytes,), torch.uint8, byte_offset=_WS_DISPATCH_OFF)
        for s in range(SYMM_NUM_SLOTS)
    )

    def _smeta_views(field_off: int) -> tuple[torch.Tensor, ...]:
        out_views = []
        for ms in range(2):
            off = _SIG_STREAM_META_OFF + ms * _STREAM_META_STRIDE + field_off
            out_views.append(local_sig_u8[off : off + 64].view(torch.int32))
        return tuple(out_views)

    ws = _SymmEPWorkspace(
        ep_size=ep_size,
        rank=rank,
        device=device,
        pool=pool,
        ring=ring,
        shm=shm,
        generation=pool.generation,
        slot_ptrs_dev=slot_ptrs_dev,
        send_counts_i32=send_counts_i32,
        send_starts_i32=send_starts_i32,
        recv_starts_symm_i32=recv_starts_symm_i32,
        payload_u8=payload_u8,
        pool_ptrs_dev=pool.ptrs_dev,
        sig_ptrs_dev=pool.ptrs_dev + _STREAM_PAYLOAD_BYTES,
        stream_meta_send_tok_counts=_smeta_views(_SMETA_SEND_TOK_COUNTS),
        stream_meta_send_slot_counts=_smeta_views(_SMETA_SEND_SLOT_COUNTS),
        stream_meta_send_tok_starts=_smeta_views(_SMETA_SEND_TOK_STARTS),
        stream_meta_send_slot_starts=_smeta_views(_SMETA_SEND_SLOT_STARTS),
        stream_meta_recv_tok_starts=_smeta_views(_SMETA_RECV_TOK_STARTS),
        stream_meta_recv_slot_starts=_smeta_views(_SMETA_RECV_SLOT_STARTS),
        prod_epoch_dev=torch.zeros((ep_size * _STREAM_MAX_CTAS_PER_PEER,), dtype=torch.int64, device=device),
        cons_epoch_dev=torch.zeros((ep_size * _STREAM_MAX_CTAS_PER_PEER,), dtype=torch.int64, device=device),
        n_send_dev=torch.empty((1,), dtype=torch.int32, device=device),
        dummy_u8=torch.zeros((16,), dtype=torch.uint8, device=device),
        dummy_i32=torch.zeros((16,), dtype=torch.int32, device=device),
        single_inv_perm=torch.empty((1,), dtype=torch.int32, device=device),
        single_send_slots=torch.empty((1,), dtype=torch.int32, device=device),
        single_x_recv_flat=torch.empty((1,), dtype=torch.bfloat16, device=device),
        single_eids_recv=torch.empty((1,), dtype=torch.int32, device=device),
        single_w_recv=torch.empty((1,), dtype=torch.float32, device=device),
        comm_stream=torch.cuda.Stream(device=device, priority=-1) if device.type == "cuda" else None,
        comm_start_ev=torch.cuda.Event() if device.type == "cuda" else None,
        comm_done_ev=torch.cuda.Event() if device.type == "cuda" else None,
        admit_dev=torch.zeros((1,), dtype=torch.int32, device=device) if device.type == "cuda" else None,
        group_total_memory_bytes=group_total_memory_bytes,
    )
    _preload_symm_ep_modules(ws)
    _EP_WS_CACHE[pid] = ws
    return ws


def _preload_symm_ep_modules(ws: _SymmEPWorkspace) -> None:
    """Preload P2P CUDA/Triton modules on idle GPUs before any multi-GPU barrier/spin-wait."""
    if ws.device.type != "cuda" or torch.cuda.is_current_stream_capturing():
        return
    with torch.cuda.device(ws.device):  # host-sync-ok: one-time SymmP2P module preload before runtime step
        torch.cuda.current_stream(ws.device).synchronize()
        ep_pow2 = max(2, triton.next_power_of_2(ws.ep_size))
        dummy_zero_vec = torch.zeros((max(1, ws.ep_size),), dtype=torch.int32, device=ws.device)
        dummy_meta_buf = torch.empty((12 * ws.ep_size + 2,), dtype=torch.int32, device=ws.device)
        _ep_stream_zero_meta_kernel[(1,)](
            dummy_zero_vec,
            dummy_zero_vec,
            dummy_zero_vec,
            dummy_zero_vec,
            ep_size=ws.ep_size,
            EP_POW2=ep_pow2,
            num_warps=1,
        )
        for meta_slot in (0, 1):
            meta_base_off = _SIG_STREAM_META_OFF + meta_slot * _STREAM_META_STRIDE
            _ep_stream_compute_recv_meta_kernel[(1,)](
                ws.sig_ptrs_dev,
                dummy_meta_buf,
                MY_RANK=ws.rank,
                EP_SIZE=ws.ep_size,
                EP_POW2=ep_pow2,
                TOK_COUNTS_OFF=meta_base_off + _SMETA_SEND_TOK_COUNTS,
                SLOT_COUNTS_OFF=meta_base_off + _SMETA_SEND_SLOT_COUNTS,
                TOK_STARTS_OFF=meta_base_off + _SMETA_SEND_TOK_STARTS,
                SLOT_STARTS_OFF=meta_base_off + _SMETA_SEND_SLOT_STARTS,
                num_warps=1,
            )
        for has_idx in (True, False):
            runner = _get_sm100_ep_stream_runner(has_idx)
            runner(
                ws.dummy_u8.data_ptr(),
                ws.dummy_i32.data_ptr(),
                ws.dummy_u8.data_ptr(),
                ws.pool_ptrs_dev,
                ws.sig_ptrs_dev,
                dummy_zero_vec,
                dummy_zero_vec,
                dummy_zero_vec,
                dummy_zero_vec,
                ws.prod_epoch_dev,
                ws.cons_epoch_dev,
                1,
                0,
                1,
                2,
                16,
                16,
                16,
                16,
                16,
                1,
                2,
            )
        if ws.admit_dev is not None and is_sm100(ws.device):
            _get_sm100_ep_wait_admit_runner()(ws.admit_dev, 0)
        dummy_f32_vec = torch.zeros((max(1, ws.ep_size),), dtype=torch.float32, device=ws.device)
        _ep_droute_gather_pack_wave_kernel[(1,)](
            dummy_f32_vec,
            dummy_zero_vec,
            dummy_zero_vec,
            dummy_zero_vec,
            dummy_zero_vec,
            dummy_zero_vec,
            dummy_f32_vec,
            EP_SIZE=ws.ep_size,
            BLOCK=256,
            num_warps=4,
        )
        _ep_droute_scatter_unpack_wave_kernel[(1,)](
            dummy_f32_vec,
            dummy_zero_vec,
            dummy_zero_vec,
            dummy_zero_vec,
            dummy_zero_vec,
            dummy_zero_vec,
            dummy_f32_vec,
            0,
            EP_SIZE=ws.ep_size,
            BLOCK=256,
            num_warps=4,
        )
        torch.cuda.current_stream(ws.device).synchronize()
        # Pure CPU /dev/shm barrier across intra-node EP ranks so NO rank launches an
        # on-GPU NVLink spin-wait kernel (pool.barrier or P2P streamer) while a peer
        # is still executing cuModuleLoadData on CUDA 590.
        ws.shm.exchange(0)


# ---------------------------------------------------------------------------
# SM100 CuTe Persistent Per-CTA-Pair 2-Slot Streaming NVLink P2P Engine
# ---------------------------------------------------------------------------

_SM100_EP_STREAM_LOCK = threading.Lock()


def _sm100_ep_stream_cache() -> dict[bool, Callable[..., None]]:
    cache = getattr(_sm100_ep_stream_cache, "_cache", None)
    if cache is None:
        cache = {}
        setattr(_sm100_ep_stream_cache, "_cache", cache)
    return cache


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
            wait_acquire_sys_global_u32_backoff as _ep_stream_wait_acq_sys_u32,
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
                                            _ep_stream_wait_acq_sys_u32(my_cons_sig, cutlass.Int32(gstep - cutlass.Int64(1)))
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
                                        _ep_stream_wait_acq_sys_u32(my_prod_sig, wire_sig)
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
            options="--enable-tvm-ffi",
        )

    compiled = load_or_compile_cute_aot(
        key_parts=("sm100_ep_stream_p2p_v6", int(bool(has_src_idx))),
        source_files=(Path(__file__), Path(__file__).resolve().parents[1] / "cute_ptx_mem.py"),
        compile_options="--enable-tvm-ffi",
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


def _get_sm100_ep_stream_runner(has_src_idx: bool) -> Callable[..., None]:
    key = bool(has_src_idx)
    cache = _sm100_ep_stream_cache()
    runner = cache.get(key)
    if runner is not None:
        return runner
    with _SM100_EP_STREAM_LOCK:
        runner = cache.get(key)
        if runner is not None:
            return runner
        runner = _compile_sm100_ep_stream_runner(key)
        cache[key] = runner
    if not key:
        _get_sm100_ep_wait_admit_runner()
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
            options="--enable-tvm-ffi",
        )

    compiled = load_or_compile_cute_aot(
        key_parts=("sm100_ep_wait_admit_v1",),
        source_files=(Path(__file__), Path(__file__).resolve().parents[1] / "cute_ptx_mem.py"),
        compile_options="--enable-tvm-ffi",
        enable_tvm_ffi=True,
        build_fn=_build,
    )

    def _run(admit_dev: torch.Tensor, target: int) -> None:
        compiled(admit_dev, int(target))

    return _run


def _get_sm100_ep_wait_admit_runner() -> Callable[[torch.Tensor, int], None]:
    key = ("ep_wait_admit",)
    cache = _sm100_ep_cute_cache()
    runner = cache.get(key)
    if runner is not None:
        return runner
    with _SM100_EP_STREAM_LOCK:
        runner = cache.get(key)
        if runner is not None:
            return runner
        runner = _compile_sm100_ep_wait_admit_runner()
        cache[key] = runner
        return runner


# ---------------------------------------------------------------------------
# SM100 CuTe PDL Kernels for FP8 EP SwiGLU+Quant, Quant+Scatter A1, and K=10 Leaf Reduce
# ---------------------------------------------------------------------------

_SM100_EP_CUTE_LOCK = threading.Lock()


def _sm100_ep_cute_cache() -> dict[tuple[Any, ...], Callable[..., None]]:
    cache = getattr(_sm100_ep_cute_cache, "_cache", None)
    if cache is None:
        cache = {}
        setattr(_sm100_ep_cute_cache, "_cache", cache)
    return cache


def _compile_sm100_fp8_ep_swiglu_quant_runner(
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_limit: float = 0.0,
) -> Callable[..., None]:
    """Compile and AOT-cache an SM100 CuTe PDL 0-ULP BF16 SwiGLU/SiTU + 1x128 UE8M0 quant kernel.

    Precondition: reads ``mMeta`` before ``griddepcontrol_wait()``, so callers must
    only launch it after a non-PDL metadata producer or an already-completed barrier
    (GEMM1 never writes ``mMeta``).
    """
    gc = float(gate_softcap)
    uc = float(up_softcap)
    lim = float(swiglu_limit)
    use_situ = bool(gc > 0.0 or uc > 0.0)
    use_limit = bool(lim > 0.0)
    if use_situ and use_limit:
        raise ValueError(
            f"SM100 FP8 EP SwiGLU+quant: swiglu_limit={lim} is mutually exclusive with SiTU softcaps "
            f"(gate_softcap={gc}, up_softcap={uc})"
        )

    def _build() -> Any:
        import cutlass
        import cutlass.cute as cute
        from cutlass import Float32, Int32, Int64, Uint32
        from quack.compile_utils import make_fake_stream

        from ..cute_ptx_math import (
            add_rn as _add_rn,
            ex2_noftz as _ex2_noftz,
            fp8_quant16_bf16_qwarp_ue8m0 as _fp8_quant16_qwarp,
            mul_rn as _mul_rn,
            pack_bf16x2 as _pack_bf16x2,
            rcp_approx_noftz_f32 as _rcp_approx,
            round_bf16_f32 as _round_bf16,
            unpack_bf16x2 as _unpack_bf16x2,
        )
        from ..cute_ptx_mem import (
            ld_global_s32 as _ld_s32,
            ld_global_v4_u64_u32x8 as _ld_v4_u64_u32x8,
            st_global_u32 as _st_u32,
            st_global_v4_u32 as _st_v4_u32,
        )

        if use_situ:
            from ..fp8.moe import build_situ_bf16_x8 as _build_fp8_situ_bf16_x8

            _fp8_situ_bf16_x8 = _build_fp8_situ_bf16_x8()

            @cute.jit
            def _swiglu_pack_x8(gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3):
                y0, y1, y2, y3, y4, y5, y6, y7 = _fp8_situ_bf16_x8(
                    gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3, gc, uc
                )
                return (
                    _pack_bf16x2(y0, y1),
                    _pack_bf16x2(y2, y3),
                    _pack_bf16x2(y4, y5),
                    _pack_bf16x2(y6, y7),
                )
        elif use_limit:
            from ..fp8.moe import build_swiglu_limit_bf16_x8 as _build_fp8_swiglu_limit_bf16_x8

            _fp8_swiglu_limit_bf16_x8 = _build_fp8_swiglu_limit_bf16_x8()

            @cute.jit
            def _swiglu_pack_x8(gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3):
                y0, y1, y2, y3, y4, y5, y6, y7 = _fp8_swiglu_limit_bf16_x8(
                    gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3, lim
                )
                return (
                    _pack_bf16x2(y0, y1),
                    _pack_bf16x2(y2, y3),
                    _pack_bf16x2(y4, y5),
                    _pack_bf16x2(y6, y7),
                )
        else:

            @cute.jit
            def _swiglu_pack_x8(gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3):
                neg_log2_e = Float32(-1.4426950408889634)
                one_f = Float32(1.0)
                g0, g1 = _unpack_bf16x2(gw0)
                g2, g3 = _unpack_bf16x2(gw1)
                g4, g5 = _unpack_bf16x2(gw2)
                g6, g7 = _unpack_bf16x2(gw3)
                u0, u1 = _unpack_bf16x2(uw0)
                u2, u3 = _unpack_bf16x2(uw1)
                u4, u5 = _unpack_bf16x2(uw2)
                u6, u7 = _unpack_bf16x2(uw3)
                s0 = _round_bf16(_mul_rn(g0, _rcp_approx(_add_rn(one_f, _ex2_noftz(_mul_rn(g0, neg_log2_e))))))
                s1 = _round_bf16(_mul_rn(g1, _rcp_approx(_add_rn(one_f, _ex2_noftz(_mul_rn(g1, neg_log2_e))))))
                s2 = _round_bf16(_mul_rn(g2, _rcp_approx(_add_rn(one_f, _ex2_noftz(_mul_rn(g2, neg_log2_e))))))
                s3 = _round_bf16(_mul_rn(g3, _rcp_approx(_add_rn(one_f, _ex2_noftz(_mul_rn(g3, neg_log2_e))))))
                s4 = _round_bf16(_mul_rn(g4, _rcp_approx(_add_rn(one_f, _ex2_noftz(_mul_rn(g4, neg_log2_e))))))
                s5 = _round_bf16(_mul_rn(g5, _rcp_approx(_add_rn(one_f, _ex2_noftz(_mul_rn(g5, neg_log2_e))))))
                s6 = _round_bf16(_mul_rn(g6, _rcp_approx(_add_rn(one_f, _ex2_noftz(_mul_rn(g6, neg_log2_e))))))
                s7 = _round_bf16(_mul_rn(g7, _rcp_approx(_add_rn(one_f, _ex2_noftz(_mul_rn(g7, neg_log2_e))))))
                return (
                    _pack_bf16x2(_mul_rn(s0, u0), _mul_rn(s1, u1)),
                    _pack_bf16x2(_mul_rn(s2, u2), _mul_rn(s3, u3)),
                    _pack_bf16x2(_mul_rn(s4, u4), _mul_rn(s5, u5)),
                    _pack_bf16x2(_mul_rn(s6, u6), _mul_rn(s7, u7)),
                )

        class _Sm100Fp8EpSwiGLUQuantKernel:
            """1-warp (4 quarter-warps) 2D PDL 0-ULP BF16 SwiGLU + 1x128 UE8M0 quant."""

            @cute.jit
            def __call__(
                self,
                gu_ptr,
                mMeta,
                a2_ptr,
                a2s_ptr,
                intermediate,
                num_experts,
                swq_bm,
                stride_ask,
                grid_ctas,
                stream,
            ):
                s_cols = ((intermediate >> Int32(7)) + Int32(3)) >> Int32(2)
                self.kernel(
                    gu_ptr,
                    mMeta,
                    a2_ptr,
                    a2s_ptr,
                    intermediate,
                    num_experts,
                    swq_bm,
                    stride_ask,
                ).launch(
                    grid=(grid_ctas, s_cols, 1),
                    block=(32, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )

            @cute.kernel
            def kernel(
                self,
                gu_ptr,
                mMeta,
                a2_ptr,
                a2s_ptr,
                intermediate,
                num_experts,
                swq_bm,
                stride_ask,
            ):
                bidx, bidy, _ = cute.arch.block_idx()
                grid_x, _, _ = cute.arch.grid_dim()
                tidx, _, _ = cute.arch.thread_idx()
                qw_id = tidx >> Int32(3)
                sl = tidx & Int32(7)

                meta_ptr = mMeta.iterator.toint()
                total_tiles = cute.arch.make_warp_uniform(
                    _ld_s32(meta_ptr + Int64(Int32(3) * num_experts) * Int64(4))
                )
                inter_blocks = intermediate >> Int32(7)
                inter64 = Int64(intermediate)
                gu_row_bytes = inter64 * Int64(4)
                up_byte_off = inter64 * Int64(2)
                sl_bf16_off = Int64(sl * Int32(32))
                sl_fp8_off = Int64(sl * Int32(16))
                cu_off = Int32(2) * num_experts
                k_b0 = bidy * Int32(4)
                s_col_byte = Int64(bidy) * stride_ask * Int64(4)
                sub_end = inter_blocks - k_b0
                if sub_end > Int32(4):
                    sub_end = Int32(4)
                r_lim = (swq_bm + Int32(3)) & Int32(-4)
                zero_u = Uint32(0)

                waited = Int32(0)
                tile = bidx
                while tile < total_tiles:
                    lo = Int32(0)
                    hi = num_experts
                    while lo + Int32(1) < hi:
                        mid = (lo + hi) >> Int32(1)
                        c_mid = cute.arch.make_warp_uniform(
                            _ld_s32(meta_ptr + Int64(cu_off + mid) * Int64(4))
                        )
                        if c_mid <= tile:
                            lo = mid
                        else:
                            hi = mid
                    e_start = cute.arch.make_warp_uniform(_ld_s32(meta_ptr + Int64(lo) * Int64(4)))
                    e_end = cute.arch.make_warp_uniform(
                        _ld_s32(meta_ptr + Int64(num_experts + lo) * Int64(4))
                    )
                    e_tile0 = cute.arch.make_warp_uniform(
                        _ld_s32(meta_ptr + Int64(cu_off + lo) * Int64(4))
                    )
                    # Hide first meta binary search behind GEMM1 tail via SM100 PDL.
                    if waited == Int32(0):
                        cute.arch.griddepcontrol_wait()
                        waited = Int32(1)
                    base_row = Int64(e_start) + Int64((tile - e_tile0) * swq_bm)
                    e_end64 = Int64(e_end)
                    r = qw_id
                    while r < r_lim:
                        row = base_row + Int64(r)
                        row_valid = (r < swq_bm) and (row < e_end64)
                        gu_row = gu_ptr + row * gu_row_bytes
                        q_row = a2_ptr + row * inter64
                        packed = zero_u
                        sub = Int32(0)
                        while sub < sub_end:
                            k_blk = k_b0 + sub
                            p0, p1, p2, p3 = zero_u, zero_u, zero_u, zero_u
                            p4, p5, p6, p7 = zero_u, zero_u, zero_u, zero_u
                            if row_valid:
                                g_off = Int64(k_blk * Int32(256)) + sl_bf16_off
                                ga0, ga1, ga2, ga3, gb0, gb1, gb2, gb3 = _ld_v4_u64_u32x8(gu_row + g_off)
                                ua0, ua1, ua2, ua3, ub0, ub1, ub2, ub3 = _ld_v4_u64_u32x8(gu_row + up_byte_off + g_off)
                                p0, p1, p2, p3 = _swiglu_pack_x8(ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3)
                                p4, p5, p6, p7 = _swiglu_pack_x8(gb0, gb1, gb2, gb3, ub0, ub1, ub2, ub3)
                            q0, q1, q2, q3, eb = _fp8_quant16_qwarp(p0, p1, p2, p3, p4, p5, p6, p7)
                            if row_valid:
                                _st_v4_u32(q_row + Int64(k_blk * Int32(128)) + sl_fp8_off, q0, q1, q2, q3)
                            packed = packed | (eb << Uint32(sub * Int32(8)))
                            sub = sub + Int32(1)
                        if row_valid and (sl == Int32(0)):
                            _st_u32(a2s_ptr + s_col_byte + row * Int64(4), packed)
                        r = r + Int32(4)
                    tile = tile + grid_x
                cute.arch.griddepcontrol_launch_dependents()

        sym_meta = cute.sym_int()
        m_meta = cute.runtime.make_fake_tensor(Int32, (sym_meta,), stride=(1,), assumed_align=4)
        return cute.compile(
            _Sm100Fp8EpSwiGLUQuantKernel(),
            Int64(0),
            m_meta,
            Int64(0),
            Int64(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int64(0),
            Int32(0),
            make_fake_stream(),
            options="--enable-tvm-ffi",
        )

    key_parts: tuple[Any, ...] = (
        ("sm100_fp8_ep_situ_quant_v1", f"{gc:.8g}", f"{uc:.8g}")
        if use_situ
        else (
            ("sm100_fp8_ep_swiglu_limit_quant_v1", f"{lim:.8g}")
            if use_limit
            else ("sm100_fp8_ep_swiglu_quant_v1",)
        )
    )
    src_files = (
        (
            Path(__file__),
            Path(__file__).resolve().parents[1] / "cute_ptx_math.py",
            Path(__file__).resolve().parents[1] / "cute_ptx_mem.py",
            Path(__file__).resolve().parents[1] / "fp8" / "moe.py",
        )
        if (use_situ or use_limit)
        else (
            Path(__file__),
            Path(__file__).resolve().parents[1] / "cute_ptx_math.py",
            Path(__file__).resolve().parents[1] / "cute_ptx_mem.py",
        )
    )
    compiled = load_or_compile_cute_aot(
        key_parts=key_parts,
        source_files=src_files,
        compile_options="--enable-tvm-ffi",
        enable_tvm_ffi=True,
        build_fn=_build,
    )

    def _run(
        gu_ptr: int,
        fp8_meta: torch.Tensor,
        a2_ptr: int,
        a2s_ptr: int,
        intermediate: int,
        num_experts: int,
        swq_bm: int,
        stride_ask: int,
        grid_ctas: int,
    ) -> None:
        compiled(
            int(gu_ptr),
            fp8_meta,
            int(a2_ptr),
            int(a2s_ptr),
            int(intermediate),
            int(num_experts),
            int(swq_bm),
            int(stride_ask),
            int(grid_ctas),
        )

    return _run


def _get_sm100_fp8_ep_swiglu_quant_runner(
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_limit: float = 0.0,
) -> Callable[..., None]:
    gc = float(gate_softcap)
    uc = float(up_softcap)
    lim = float(swiglu_limit)
    key: tuple[Any, ...] = (
        ("fp8_ep_situ_quant", gc, uc)
        if (gc > 0.0 or uc > 0.0)
        else (("fp8_ep_swiglu_limit_quant", lim) if lim > 0.0 else ("fp8_ep_swiglu_quant",))
    )
    cache = _sm100_ep_cute_cache()
    runner = cache.get(key)
    if runner is not None:
        return runner
    with _SM100_EP_CUTE_LOCK:
        runner = cache.get(key)
        if runner is not None:
            return runner
        runner = _compile_sm100_fp8_ep_swiglu_quant_runner(gc, uc, lim)
        cache[key] = runner
        return runner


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
            options="--enable-tvm-ffi",
        )

    compiled = load_or_compile_cute_aot(
        key_parts=("sm100_fp8_ep_quant_scatter_a1_v1",),
        source_files=(
            Path(__file__),
            Path(__file__).resolve().parents[1] / "cute_ptx_math.py",
            Path(__file__).resolve().parents[1] / "cute_ptx_mem.py",
        ),
        compile_options="--enable-tvm-ffi",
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


def _get_sm100_fp8_ep_quant_scatter_a1_runner() -> Callable[..., None]:
    key = ("fp8_ep_quant_scatter_a1",)
    cache = _sm100_ep_cute_cache()
    runner = cache.get(key)
    if runner is not None:
        return runner
    with _SM100_EP_CUTE_LOCK:
        runner = cache.get(key)
        if runner is not None:
            return runner
        runner = _compile_sm100_fp8_ep_quant_scatter_a1_runner()
        cache[key] = runner
        return runner


_FP8_EP_FWD_AMAX_FLOOR: float = 1e-4
_FP8_EP_BWD_AMAX_FLOOR: float = 1e-12


def _compile_sm100_fp8_ep_quant_pack_local_runner(
    amax_floor: float = _FP8_EP_FWD_AMAX_FLOOR,
) -> Callable[..., None]:
    """Compile and AOT-cache SM100 CuTe PDL 0-ULP local 1x128 UE8M0 quant + 32B-aligned pack."""
    floor_f = float(amax_floor)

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
            ld_global_v4_u64_u32x8 as _ld_v8_u32,
            st_global_u32 as _st_u32,
            st_global_v4_u32 as _st_v4_u32,
        )

        class _Sm100Fp8EpQuantPackLocalKernel:
            """8-warp 2D PDL quarter-warp UE8M0 quant into 32B-aligned packed FP8+scale rows."""

            @cute.jit
            def __call__(
                self,
                mDev,
                x_ptr,
                out_ptr,
                m_tokens,
                hidden,
                row_bytes,
                grid_ctas,
                stream,
            ):
                s_cols = ((hidden >> Int32(7)) + Int32(3)) >> Int32(2)
                self.kernel(
                    x_ptr,
                    out_ptr,
                    m_tokens,
                    hidden,
                    row_bytes,
                ).launch(
                    grid=(grid_ctas, s_cols, 1),
                    block=(256, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )

            @cute.kernel
            def kernel(
                self,
                x_ptr,
                out_ptr,
                m_tokens,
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
                tok_stride = Int64(grid_x) * Int64(8)
                zero_u = Uint32(0)

                k_blk = bidy * Int32(4) + qw
                k_valid = k_blk < k_blocks
                x_col_off = Int64(k_blk * Int32(256) + sl * Int32(32))
                q_col_off = Int64(k_blk * Int32(128) + sl * Int32(16))
                sc_off = hidden64 + Int64(bidy) * Int64(4)

                tok = Int64(bidx) * Int64(8) + Int64(warp_id)
                while tok < m_tokens:
                    x_row = x_ptr + tok * row_bytes_x
                    out_row = out_ptr + tok * row_bytes64
                    u0, u1, u2, u3 = zero_u, zero_u, zero_u, zero_u
                    u4, u5, u6, u7 = zero_u, zero_u, zero_u, zero_u
                    if k_valid:
                        u0, u1, u2, u3, u4, u5, u6, u7 = _ld_v8_u32(x_row + x_col_off)
                    q0, q1, q2, q3, e_raw = _fp8_quant16_qwarp(
                        u0, u1, u2, u3, u4, u5, u6, u7, amax_floor=floor_f
                    )
                    if k_valid:
                        _st_v4_u32(out_row + q_col_off, q0, q1, q2, q3)
                    e_valid = e_raw if k_valid else zero_u
                    packed = _fp8_pack_qwarp_exps(e_valid)
                    if lane_id == Int32(0):
                        _st_u32(out_row + sc_off, packed)
                    tok = tok + tok_stride
                cute.arch.griddepcontrol_launch_dependents()

        sym_dev = cute.sym_int()
        m_dev = cute.runtime.make_fake_tensor(Uint8, (sym_dev,), stride=(1,), assumed_align=1)
        return cute.compile(
            _Sm100Fp8EpQuantPackLocalKernel(),
            m_dev,
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(0),
            Int32(0),
            Int32(0),
            make_fake_stream(),
            options="--enable-tvm-ffi",
        )

    key_parts: tuple[Any, ...] = (
        ("sm100_fp8_ep_quant_pack_local_v1",)
        if floor_f == _FP8_EP_FWD_AMAX_FLOOR
        else ("sm100_fp8_ep_quant_pack_local_v2", f"{floor_f:.6e}")
    )
    compiled = load_or_compile_cute_aot(
        key_parts=key_parts,
        source_files=(
            Path(__file__),
            Path(__file__).resolve().parents[1] / "cute_ptx_math.py",
            Path(__file__).resolve().parents[1] / "cute_ptx_mem.py",
        ),
        compile_options="--enable-tvm-ffi",
        enable_tvm_ffi=True,
        build_fn=_build,
    )

    def _run(
        dev_anchor: torch.Tensor,
        x_ptr: int,
        out_ptr: int,
        m_tokens: int,
        hidden: int,
        row_bytes: int,
        grid_ctas: int,
    ) -> None:
        compiled(
            dev_anchor,
            int(x_ptr),
            int(out_ptr),
            int(m_tokens),
            int(hidden),
            int(row_bytes),
            int(grid_ctas),
        )

    return _run


def _get_sm100_fp8_ep_quant_pack_local_runner(
    amax_floor: float = _FP8_EP_FWD_AMAX_FLOOR,
) -> Callable[..., None]:
    floor_f = float(amax_floor)
    key: tuple[Any, ...] = (
        ("fp8_ep_quant_pack_local",)
        if floor_f == _FP8_EP_FWD_AMAX_FLOOR
        else ("fp8_ep_quant_pack_local", floor_f)
    )
    cache = _sm100_ep_cute_cache()
    runner = cache.get(key)
    if runner is not None:
        return runner
    with _SM100_EP_CUTE_LOCK:
        runner = cache.get(key)
        if runner is not None:
            return runner
        runner = _compile_sm100_fp8_ep_quant_pack_local_runner(amax_floor=floor_f)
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
            options="--enable-tvm-ffi",
        )

    compiled = load_or_compile_cute_aot(
        key_parts=("sm100_fp8_ep_gather_prequant_a1_v1",),
        source_files=(
            Path(__file__),
            Path(__file__).resolve().parents[1] / "cute_ptx_math.py",
            Path(__file__).resolve().parents[1] / "cute_ptx_mem.py",
        ),
        compile_options="--enable-tvm-ffi",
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


def _get_sm100_fp8_ep_gather_prequant_a1_runner() -> Callable[..., None]:
    key = ("fp8_ep_gather_prequant_a1",)
    cache = _sm100_ep_cute_cache()
    runner = cache.get(key)
    if runner is not None:
        return runner
    with _SM100_EP_CUTE_LOCK:
        runner = cache.get(key)
        if runner is not None:
            return runner
        runner = _compile_sm100_fp8_ep_gather_prequant_a1_runner()
        cache[key] = runner
        return runner


def _can_use_sm100_fp8_prequant_gather(dev: torch.device, hidden: int) -> bool:
    """Return True when SM100 CuTe 1x-read prequant scatter handles ``(dev, hidden)``."""
    return is_sm100(dev) and hidden > 0 and (hidden % 128 == 0) and hidden <= 16384


def _compile_sm100_ep_remote_leaf_reduce_runner(
    leaves_per_rank: int,
    *,
    top_k: int = 10,
) -> Callable[..., None]:
    """Compile and AOT-cache an SM100 CuTe PDL 0-ULP remote leaf K={8,10} pre-reduction kernel (LPR in {1, 2}).

    Precondition: reads ``mRecvTotals``, ``tb_ptr``, ``y_idx_ptr``, and ``meta_ptr``
    before ``griddepcontrol_wait()`` so metadata gather hides behind GEMM2 tail;
    callers must ensure those metadata buffers were finalized by a non-PDL producer.
    """
    lpr = int(leaves_per_rank)
    tk = int(top_k)
    if lpr not in (1, 2):
        raise ValueError(f"Unsupported leaves_per_rank={lpr} for SM100 CuTe K={tk} leaf reduce")
    if tk not in (6, 8, 10):
        raise ValueError(f"Unsupported top_k={tk} for SM100 CuTe remote leaf reduce")
    warps_per_cta = 2 if lpr == 1 else 1

    def _build() -> Any:
        import cutlass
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
            ld_global_v4_u64_u32x8 as _ld_v4_u64_u32x8,
            ld_shared_f32 as _ld_sh_f32,
            ld_shared_s32 as _ld_sh_s32,
            st_global_v4_u32 as _st_v4_u32,
            st_global_v4_u64 as _st_v4_u64,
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

        @cute.jit
        def _pair_smem_lpr1(yc, s_r, s_w, ka, kb, row_bytes, col_valid):
            ra = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(ka * 4)))
            rb = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(kb * 4)))
            wa = _ld_sh_f32(s_w + Uint32(ka * 4))
            wb = _ld_sh_f32(s_w + Uint32(kb * 4))
            zero_u = Uint32(0)
            zero_f = Float32(0.0)
            a0, a1, a2, a3 = zero_u, zero_u, zero_u, zero_u
            b0, b1, b2, b3 = zero_u, zero_u, zero_u, zero_u
            if col_valid and (ra >= Int32(0)):
                a0, a1, a2, a3 = _ld_cs_v4_u32(yc + Int64(ra) * row_bytes)
            if col_valid and (rb >= Int32(0)):
                b0, b1, b2, b3 = _ld_cs_v4_u32(yc + Int64(rb) * row_bytes)
            p0, p1, p2, p3 = zero_f, zero_f, zero_f, zero_f
            p4, p5, p6, p7 = zero_f, zero_f, zero_f, zero_f
            if (ra >= Int32(0)) and (rb >= Int32(0)):
                p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(a0, a1, a2, a3, wa, b0, b1, b2, b3, wb)
            elif ra >= Int32(0):
                p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(a0, a1, a2, a3, wa)
            else:
                p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(b0, b1, b2, b3, wb)
            return p0, p1, p2, p3, p4, p5, p6, p7

        @cute.jit
        def _pair_ptr_lpr1_x16(c_byte, ra, rb, pa, pb, wa, wb, col_valid):
            zero_u = Uint32(0)
            zero_f = Float32(0.0)
            a0, a1, a2, a3, a4, a5, a6, a7 = (
                zero_u, zero_u, zero_u, zero_u, zero_u, zero_u, zero_u, zero_u,
            )
            b0, b1, b2, b3, b4, b5, b6, b7 = (
                zero_u, zero_u, zero_u, zero_u, zero_u, zero_u, zero_u, zero_u,
            )
            if col_valid and (ra >= Int32(0)):
                a0, a1, a2, a3, a4, a5, a6, a7 = _ld_v4_u64_u32x8(pa + c_byte)
            if col_valid and (rb >= Int32(0)):
                b0, b1, b2, b3, b4, b5, b6, b7 = _ld_v4_u64_u32x8(pb + c_byte)
            t0, t1, t2, t3 = zero_f, zero_f, zero_f, zero_f
            t4, t5, t6, t7 = zero_f, zero_f, zero_f, zero_f
            u0, u1, u2, u3 = zero_f, zero_f, zero_f, zero_f
            u4, u5, u6, u7 = zero_f, zero_f, zero_f, zero_f
            if (ra >= Int32(0)) and (rb >= Int32(0)):
                t0, t1, t2, t3, t4, t5, t6, t7 = _pair_wsum_x8(a0, a1, a2, a3, wa, b0, b1, b2, b3, wb)
                u0, u1, u2, u3, u4, u5, u6, u7 = _pair_wsum_x8(a4, a5, a6, a7, wa, b4, b5, b6, b7, wb)
            elif ra >= Int32(0):
                t0, t1, t2, t3, t4, t5, t6, t7 = _mul_x8(a0, a1, a2, a3, wa)
                u0, u1, u2, u3, u4, u5, u6, u7 = _mul_x8(a4, a5, a6, a7, wa)
            elif rb >= Int32(0):
                t0, t1, t2, t3, t4, t5, t6, t7 = _mul_x8(b0, b1, b2, b3, wb)
                u0, u1, u2, u3, u4, u5, u6, u7 = _mul_x8(b4, b5, b6, b7, wb)
            return (
                t0, t1, t2, t3, t4, t5, t6, t7,
                u0, u1, u2, u3, u4, u5, u6, u7,
            )

        @cute.jit
        def _quad_ptr_lpr1_x16(c_byte, r0, r4, r1, r5, p0, p4, p1, p5, w0, w4, w1, w5, col_valid):
            zero_u = Uint32(0)
            zero_f = Float32(0.0)
            a0, a1, a2, a3, a4, a5, a6, a7 = (
                zero_u, zero_u, zero_u, zero_u, zero_u, zero_u, zero_u, zero_u,
            )
            b0, b1, b2, b3, b4, b5, b6, b7 = (
                zero_u, zero_u, zero_u, zero_u, zero_u, zero_u, zero_u, zero_u,
            )
            c0, c1, c2, c3, c4, c5, c6, c7 = (
                zero_u, zero_u, zero_u, zero_u, zero_u, zero_u, zero_u, zero_u,
            )
            d0, d1, d2, d3, d4, d5, d6, d7 = (
                zero_u, zero_u, zero_u, zero_u, zero_u, zero_u, zero_u, zero_u,
            )
            if col_valid and (r0 >= Int32(0)):
                a0, a1, a2, a3, a4, a5, a6, a7 = _ld_v4_u64_u32x8(p0 + c_byte)
            if col_valid and (r4 >= Int32(0)):
                b0, b1, b2, b3, b4, b5, b6, b7 = _ld_v4_u64_u32x8(p4 + c_byte)
            if col_valid and (r1 >= Int32(0)):
                c0, c1, c2, c3, c4, c5, c6, c7 = _ld_v4_u64_u32x8(p1 + c_byte)
            if col_valid and (r5 >= Int32(0)):
                d0, d1, d2, d3, d4, d5, d6, d7 = _ld_v4_u64_u32x8(p5 + c_byte)

            t0, t1, t2, t3 = zero_f, zero_f, zero_f, zero_f
            t4, t5, t6, t7 = zero_f, zero_f, zero_f, zero_f
            u0, u1, u2, u3 = zero_f, zero_f, zero_f, zero_f
            u4, u5, u6, u7 = zero_f, zero_f, zero_f, zero_f
            has04 = (r0 >= Int32(0)) or (r4 >= Int32(0))
            if (r0 >= Int32(0)) and (r4 >= Int32(0)):
                t0, t1, t2, t3, t4, t5, t6, t7 = _pair_wsum_x8(a0, a1, a2, a3, w0, b0, b1, b2, b3, w4)
                u0, u1, u2, u3, u4, u5, u6, u7 = _pair_wsum_x8(a4, a5, a6, a7, w0, b4, b5, b6, b7, w4)
            elif r0 >= Int32(0):
                t0, t1, t2, t3, t4, t5, t6, t7 = _mul_x8(a0, a1, a2, a3, w0)
                u0, u1, u2, u3, u4, u5, u6, u7 = _mul_x8(a4, a5, a6, a7, w0)
            elif r4 >= Int32(0):
                t0, t1, t2, t3, t4, t5, t6, t7 = _mul_x8(b0, b1, b2, b3, w4)
                u0, u1, u2, u3, u4, u5, u6, u7 = _mul_x8(b4, b5, b6, b7, w4)

            if (r1 >= Int32(0)) or (r5 >= Int32(0)):
                q0, q1, q2, q3 = zero_f, zero_f, zero_f, zero_f
                q4, q5, q6, q7 = zero_f, zero_f, zero_f, zero_f
                v0, v1, v2, v3 = zero_f, zero_f, zero_f, zero_f
                v4, v5, v6, v7 = zero_f, zero_f, zero_f, zero_f
                if (r1 >= Int32(0)) and (r5 >= Int32(0)):
                    q0, q1, q2, q3, q4, q5, q6, q7 = _pair_wsum_x8(c0, c1, c2, c3, w1, d0, d1, d2, d3, w5)
                    v0, v1, v2, v3, v4, v5, v6, v7 = _pair_wsum_x8(c4, c5, c6, c7, w1, d4, d5, d6, d7, w5)
                elif r1 >= Int32(0):
                    q0, q1, q2, q3, q4, q5, q6, q7 = _mul_x8(c0, c1, c2, c3, w1)
                    v0, v1, v2, v3, v4, v5, v6, v7 = _mul_x8(c4, c5, c6, c7, w1)
                else:
                    q0, q1, q2, q3, q4, q5, q6, q7 = _mul_x8(d0, d1, d2, d3, w5)
                    v0, v1, v2, v3, v4, v5, v6, v7 = _mul_x8(d4, d5, d6, d7, w5)
                if has04:
                    t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(
                        t0, t1, t2, t3, t4, t5, t6, t7, q0, q1, q2, q3, q4, q5, q6, q7
                    )
                    u0, u1, u2, u3, u4, u5, u6, u7 = _add_x8(
                        u0, u1, u2, u3, u4, u5, u6, u7, v0, v1, v2, v3, v4, v5, v6, v7
                    )
                else:
                    t0, t1, t2, t3, t4, t5, t6, t7 = q0, q1, q2, q3, q4, q5, q6, q7
                    u0, u1, u2, u3, u4, u5, u6, u7 = v0, v1, v2, v3, v4, v5, v6, v7
            return (
                t0, t1, t2, t3, t4, t5, t6, t7,
                u0, u1, u2, u3, u4, u5, u6, u7,
            )

        @cute.jit
        def _pack_u32x2_to_i64(lo_u, hi_u):
            mask32 = Int64(0xFFFFFFFF)
            return (Int64(hi_u) << Int64(32)) | (Int64(lo_u) & mask32)

        class _Sm100EpRemoteLeafReduceK10Kernel:
            """1-warp-per-token SMEM + LDG.E.EF.128 PDL 0-ULP K={8,10} remote leaf pre-reduction."""

            def __init__(self, leaves_per_rank: int, wpc: int, top_k_val: int = 10):
                self.leaves_per_rank = int(leaves_per_rank)
                self.warps_per_cta = int(wpc)
                self.top_k = int(top_k_val)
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

                # 128B per warp: s_r[10] (0..39), s_w[10] (40..79), s_o[10] (80..119), s_m[1] (120..123).
                smem_ptr = cute.arch.alloc_smem(Uint8, self.warps_per_cta * 128, alignment=128)
                s_tok_base = Uint32(smem_ptr.toint()) + Uint32(warp_id * Int32(128))
                s_r = s_tok_base
                s_w = s_tok_base + Uint32(40)
                s_o = s_tok_base + Uint32(80)
                s_m = s_tok_base + Uint32(120)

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
                    if lane_id < Int32(self.top_k):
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
                                if (k_s >= Int32(0)) and (k_s < Int32(self.top_k)):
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
                                    if (k_s >= Int32(0)) and (k_s < Int32(self.top_k)):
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
                        fast_256 = (
                            ((hidden & Int32(15)) == Int32(0))
                            and (((y_src_ptr | out_ptr) & Int64(31)) == Int64(0))
                        )
                        out_row = out_ptr + u * row_bytes
                        if act_mask != Int32(0):
                            if fast_256:
                                # Hoist uniform slot row pointers & routing weights once per token
                                # and stream 32B/lane (1024B/warp) LDG.256 + STG.256 across hidden.
                                r0 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(0)))
                                r1 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(4)))
                                r2 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(8)))
                                r3 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(12)))
                                r4 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(16)))
                                r5 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(20)))
                                w0 = _ld_sh_f32(s_w + Uint32(0))
                                w1 = _ld_sh_f32(s_w + Uint32(4))
                                w2 = _ld_sh_f32(s_w + Uint32(8))
                                w3 = _ld_sh_f32(s_w + Uint32(12))
                                w4 = _ld_sh_f32(s_w + Uint32(16))
                                w5 = _ld_sh_f32(s_w + Uint32(20))
                                p0 = y_src_ptr + Int64(r0) * row_bytes
                                p1 = y_src_ptr + Int64(r1) * row_bytes
                                p2 = y_src_ptr + Int64(r2) * row_bytes
                                p3 = y_src_ptr + Int64(r3) * row_bytes
                                p4 = y_src_ptr + Int64(r4) * row_bytes
                                p5 = y_src_ptr + Int64(r5) * row_bytes
                                r6 = Int32(-1)
                                r7 = Int32(-1)
                                w6 = zero_f
                                w7 = zero_f
                                p6 = y_src_ptr
                                p7 = y_src_ptr
                                if const_expr(self.top_k >= 8):
                                    r6 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(24)))
                                    r7 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(28)))
                                    w6 = _ld_sh_f32(s_w + Uint32(24))
                                    w7 = _ld_sh_f32(s_w + Uint32(28))
                                    p6 = y_src_ptr + Int64(r6) * row_bytes
                                    p7 = y_src_ptr + Int64(r7) * row_bytes
                                r8 = Int32(-1)
                                r9 = Int32(-1)
                                w8 = zero_f
                                w9 = zero_f
                                p8 = y_src_ptr
                                p9 = y_src_ptr
                                if const_expr(self.top_k == 10):
                                    r8 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(32)))
                                    r9 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(36)))
                                    w8 = _ld_sh_f32(s_w + Uint32(32))
                                    w9 = _ld_sh_f32(s_w + Uint32(36))
                                    p8 = y_src_ptr + Int64(r8) * row_bytes
                                    p9 = y_src_ptr + Int64(r9) * row_bytes
                                while col_base < hidden:
                                    col = col_base + lane_id * Int32(16)
                                    col_valid = col < hidden
                                    c_byte = Int64(col) * Int64(2)
                                    t0, t1, t2, t3 = zero_f, zero_f, zero_f, zero_f
                                    t4, t5, t6, t7 = zero_f, zero_f, zero_f, zero_f
                                    u0, u1, u2, u3 = zero_f, zero_f, zero_f, zero_f
                                    u4, u5, u6, u7 = zero_f, zero_f, zero_f, zero_f
                                    if const_expr(self.top_k == 6):
                                        # Exact canonical K=6 order: ((p0 + p1) + (p2 + p3)) + (p4 + p5)
                                        if (act_mask & Int32(0x0F)) != Int32(0):
                                            (
                                                t0, t1, t2, t3, t4, t5, t6, t7,
                                                u0, u1, u2, u3, u4, u5, u6, u7,
                                            ) = _quad_ptr_lpr1_x16(
                                                c_byte, r0, r1, r2, r3, p0, p1, p2, p3, w0, w1, w2, w3, col_valid
                                            )
                                        if (act_mask & Int32(0x30)) != Int32(0):
                                            (
                                                q0, q1, q2, q3, q4, q5, q6, q7,
                                                v0, v1, v2, v3, v4, v5, v6, v7,
                                            ) = _pair_ptr_lpr1_x16(c_byte, r4, r5, p4, p5, w4, w5, col_valid)
                                            if (act_mask & Int32(0x0F)) != Int32(0):
                                                t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(
                                                    t0, t1, t2, t3, t4, t5, t6, t7,
                                                    q0, q1, q2, q3, q4, q5, q6, q7,
                                                )
                                                u0, u1, u2, u3, u4, u5, u6, u7 = _add_x8(
                                                    u0, u1, u2, u3, u4, u5, u6, u7,
                                                    v0, v1, v2, v3, v4, v5, v6, v7,
                                                )
                                            else:
                                                t0, t1, t2, t3, t4, t5, t6, t7 = (
                                                    q0, q1, q2, q3, q4, q5, q6, q7
                                                )
                                                u0, u1, u2, u3, u4, u5, u6, u7 = (
                                                    v0, v1, v2, v3, v4, v5, v6, v7
                                                )
                                    else:
                                        if (act_mask & Int32(0x33)) != Int32(0):
                                            (
                                                t0, t1, t2, t3, t4, t5, t6, t7,
                                                u0, u1, u2, u3, u4, u5, u6, u7,
                                            ) = _quad_ptr_lpr1_x16(
                                                c_byte, r0, r4, r1, r5, p0, p4, p1, p5, w0, w4, w1, w5, col_valid
                                            )
                                        if const_expr(self.top_k == 8):
                                            if (act_mask & Int32(0x44)) != Int32(0):
                                                (
                                                    q0, q1, q2, q3, q4, q5, q6, q7,
                                                    v0, v1, v2, v3, v4, v5, v6, v7,
                                                ) = _pair_ptr_lpr1_x16(c_byte, r2, r6, p2, p6, w2, w6, col_valid)
                                                if (act_mask & Int32(0x33)) != Int32(0):
                                                    t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(
                                                        t0, t1, t2, t3, t4, t5, t6, t7,
                                                        q0, q1, q2, q3, q4, q5, q6, q7,
                                                    )
                                                    u0, u1, u2, u3, u4, u5, u6, u7 = _add_x8(
                                                        u0, u1, u2, u3, u4, u5, u6, u7,
                                                        v0, v1, v2, v3, v4, v5, v6, v7,
                                                    )
                                                else:
                                                    t0, t1, t2, t3, t4, t5, t6, t7 = (
                                                        q0, q1, q2, q3, q4, q5, q6, q7
                                                    )
                                                    u0, u1, u2, u3, u4, u5, u6, u7 = (
                                                        v0, v1, v2, v3, v4, v5, v6, v7
                                                    )
                                            if (act_mask & Int32(0x88)) != Int32(0):
                                                (
                                                    q0, q1, q2, q3, q4, q5, q6, q7,
                                                    v0, v1, v2, v3, v4, v5, v6, v7,
                                                ) = _pair_ptr_lpr1_x16(c_byte, r3, r7, p3, p7, w3, w7, col_valid)
                                                if (act_mask & Int32(0x77)) != Int32(0):
                                                    t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(
                                                        t0, t1, t2, t3, t4, t5, t6, t7,
                                                        q0, q1, q2, q3, q4, q5, q6, q7,
                                                    )
                                                    u0, u1, u2, u3, u4, u5, u6, u7 = _add_x8(
                                                        u0, u1, u2, u3, u4, u5, u6, u7,
                                                        v0, v1, v2, v3, v4, v5, v6, v7,
                                                    )
                                                else:
                                                    t0, t1, t2, t3, t4, t5, t6, t7 = (
                                                        q0, q1, q2, q3, q4, q5, q6, q7
                                                    )
                                                    u0, u1, u2, u3, u4, u5, u6, u7 = (
                                                        v0, v1, v2, v3, v4, v5, v6, v7
                                                    )
                                        else:
                                            if (act_mask & Int32(0xCC)) != Int32(0):
                                                (
                                                    q0, q1, q2, q3, q4, q5, q6, q7,
                                                    v0, v1, v2, v3, v4, v5, v6, v7,
                                                ) = _quad_ptr_lpr1_x16(
                                                    c_byte, r2, r6, r3, r7, p2, p6, p3, p7, w2, w6, w3, w7, col_valid
                                                )
                                                t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(
                                                    t0, t1, t2, t3, t4, t5, t6, t7,
                                                    q0, q1, q2, q3, q4, q5, q6, q7,
                                                )
                                                u0, u1, u2, u3, u4, u5, u6, u7 = _add_x8(
                                                    u0, u1, u2, u3, u4, u5, u6, u7,
                                                    v0, v1, v2, v3, v4, v5, v6, v7,
                                                )
                                            if (act_mask & Int32(0x300)) != Int32(0):
                                                (
                                                    q0, q1, q2, q3, q4, q5, q6, q7,
                                                    v0, v1, v2, v3, v4, v5, v6, v7,
                                                ) = _pair_ptr_lpr1_x16(c_byte, r8, r9, p8, p9, w8, w9, col_valid)
                                                t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(
                                                    t0, t1, t2, t3, t4, t5, t6, t7,
                                                    q0, q1, q2, q3, q4, q5, q6, q7,
                                                )
                                                u0, u1, u2, u3, u4, u5, u6, u7 = _add_x8(
                                                    u0, u1, u2, u3, u4, u5, u6, u7,
                                                    v0, v1, v2, v3, v4, v5, v6, v7,
                                                )
                                    if col_valid:
                                        o0 = _pack_bf16x2(_add_rn(t0, zero_f), _add_rn(t1, zero_f))
                                        o1 = _pack_bf16x2(_add_rn(t2, zero_f), _add_rn(t3, zero_f))
                                        o2 = _pack_bf16x2(_add_rn(t4, zero_f), _add_rn(t5, zero_f))
                                        o3 = _pack_bf16x2(_add_rn(t6, zero_f), _add_rn(t7, zero_f))
                                        o4 = _pack_bf16x2(_add_rn(u0, zero_f), _add_rn(u1, zero_f))
                                        o5 = _pack_bf16x2(_add_rn(u2, zero_f), _add_rn(u3, zero_f))
                                        o6 = _pack_bf16x2(_add_rn(u4, zero_f), _add_rn(u5, zero_f))
                                        o7 = _pack_bf16x2(_add_rn(u6, zero_f), _add_rn(u7, zero_f))
                                        _st_v4_u64(
                                            out_row + c_byte,
                                            _pack_u32x2_to_i64(o0, o1),
                                            _pack_u32x2_to_i64(o2, o3),
                                            _pack_u32x2_to_i64(o4, o5),
                                            _pack_u32x2_to_i64(o6, o7),
                                        )
                                    col_base = col_base + Int32(512)
                            else:
                                while col_base < hidden:
                                    col = col_base + lane_id * Int32(8)
                                    col_valid = col < hidden
                                    c_byte = Int64(col) * Int64(2)
                                    yc = y_src_ptr + c_byte
                                    t0, t1, t2, t3 = zero_f, zero_f, zero_f, zero_f
                                    t4, t5, t6, t7 = zero_f, zero_f, zero_f, zero_f
                                    if const_expr(self.top_k == 6):
                                        if (act_mask & Int32(0x0F)) != Int32(0):
                                            t0, t1, t2, t3, t4, t5, t6, t7 = _quad_smem_lpr1(
                                                yc, s_r, s_w, 0, 1, 2, 3, row_bytes, col_valid
                                            )
                                        if (act_mask & Int32(0x30)) != Int32(0):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _pair_smem_lpr1(
                                                yc, s_r, s_w, 4, 5, row_bytes, col_valid
                                            )
                                            if (act_mask & Int32(0x0F)) != Int32(0):
                                                t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(
                                                    t0, t1, t2, t3, t4, t5, t6, t7,
                                                    p0, p1, p2, p3, p4, p5, p6, p7,
                                                )
                                            else:
                                                t0, t1, t2, t3, t4, t5, t6, t7 = (
                                                    p0, p1, p2, p3, p4, p5, p6, p7
                                                )
                                    else:
                                        if (act_mask & Int32(0x33)) != Int32(0):
                                            t0, t1, t2, t3, t4, t5, t6, t7 = _quad_smem_lpr1(
                                                yc, s_r, s_w, 0, 4, 1, 5, row_bytes, col_valid
                                            )
                                        if const_expr(self.top_k == 8):
                                            # Exact left-associative pairwise order of _ep_remote_leaf_reduce_k8_kernel:
                                            # (((p0 + p4) + (p1 + p5)) + (p2 + p6)) + (p3 + p7)
                                            if (act_mask & Int32(0x44)) != Int32(0):
                                                p0, p1, p2, p3, p4, p5, p6, p7 = _pair_smem_lpr1(
                                                    yc, s_r, s_w, 2, 6, row_bytes, col_valid
                                                )
                                                if (act_mask & Int32(0x33)) != Int32(0):
                                                    t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(
                                                        t0, t1, t2, t3, t4, t5, t6, t7,
                                                        p0, p1, p2, p3, p4, p5, p6, p7,
                                                    )
                                                else:
                                                    t0, t1, t2, t3, t4, t5, t6, t7 = (
                                                        p0, p1, p2, p3, p4, p5, p6, p7
                                                    )
                                            if (act_mask & Int32(0x88)) != Int32(0):
                                                p0, p1, p2, p3, p4, p5, p6, p7 = _pair_smem_lpr1(
                                                    yc, s_r, s_w, 3, 7, row_bytes, col_valid
                                                )
                                                if (act_mask & Int32(0x77)) != Int32(0):
                                                    t0, t1, t2, t3, t4, t5, t6, t7 = _add_x8(
                                                        t0, t1, t2, t3, t4, t5, t6, t7,
                                                        p0, p1, p2, p3, p4, p5, p6, p7,
                                                    )
                                                else:
                                                    t0, t1, t2, t3, t4, t5, t6, t7 = (
                                                        p0, p1, p2, p3, p4, p5, p6, p7
                                                    )
                                        else:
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
                                                    u8_0, u8_1, u8_2, u8_3 = _ld_cs_v4_u32(yc + Int64(r8) * row_bytes)
                                                if col_valid and (r9 >= Int32(0)):
                                                    u9_0, u9_1, u9_2, u9_3 = _ld_cs_v4_u32(yc + Int64(r9) * row_bytes)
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
                                        _st_v4_u32(
                                            out_row + c_byte,
                                            _pack_bf16x2(_add_rn(t0, zero_f), _add_rn(t1, zero_f)),
                                            _pack_bf16x2(_add_rn(t2, zero_f), _add_rn(t3, zero_f)),
                                            _pack_bf16x2(_add_rn(t4, zero_f), _add_rn(t5, zero_f)),
                                            _pack_bf16x2(_add_rn(t6, zero_f), _add_rn(t7, zero_f)),
                                        )
                                    col_base = col_base + Int32(256)
                        else:
                            if fast_256:
                                z64 = Int64(0)
                                while col_base < hidden:
                                    col = col_base + lane_id * Int32(16)
                                    if col < hidden:
                                        _st_v4_u64(
                                            out_row + Int64(col) * Int64(2),
                                            z64, z64, z64, z64,
                                        )
                                    col_base = col_base + Int32(512)
                            else:
                                while col_base < hidden:
                                    col = col_base + lane_id * Int32(8)
                                    if col < hidden:
                                        _st_v4_u32(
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

                                if const_expr(self.top_k == 6):
                                    if (act_mask & Int32(0x0F)) != Int32(0):
                                        o0 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(0)))
                                        o1 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(4)))
                                        o2 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(8)))
                                        o3 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(12)))
                                        r0 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(0)))
                                        r1 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(4)))
                                        r2 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(8)))
                                        r3 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(12)))
                                        w0 = _ld_sh_f32(s_w + Uint32(0))
                                        w1 = _ld_sh_f32(s_w + Uint32(4))
                                        w2 = _ld_sh_f32(s_w + Uint32(8))
                                        w3 = _ld_sh_f32(s_w + Uint32(12))
                                        a0, a1, a2, a3 = zero_u, zero_u, zero_u, zero_u
                                        b0, b1, b2, b3 = zero_u, zero_u, zero_u, zero_u
                                        c0, c1, c2, c3 = zero_u, zero_u, zero_u, zero_u
                                        d0, d1, d2, d3 = zero_u, zero_u, zero_u, zero_u
                                        if col_valid and (o0 >= Int32(0)):
                                            a0, a1, a2, a3 = _ld_cs_v4_u32(yc + Int64(r0) * row_bytes)
                                        if col_valid and (o1 >= Int32(0)):
                                            b0, b1, b2, b3 = _ld_cs_v4_u32(yc + Int64(r1) * row_bytes)
                                        if col_valid and (o2 >= Int32(0)):
                                            c0, c1, c2, c3 = _ld_cs_v4_u32(yc + Int64(r2) * row_bytes)
                                        if col_valid and (o3 >= Int32(0)):
                                            d0, d1, d2, d3 = _ld_cs_v4_u32(yc + Int64(r3) * row_bytes)
                                        if (o0 == o1) and (o0 >= Int32(0)):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(
                                                a0, a1, a2, a3, w0, b0, b1, b2, b3, w1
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
                                            if o1 == Int32(0):
                                                s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _mul_x8(
                                                    b0, b1, b2, b3, w1
                                                )
                                            elif o1 == Int32(1):
                                                s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _mul_x8(
                                                    b0, b1, b2, b3, w1
                                                )
                                        if (o2 == o3) and (o2 >= Int32(0)):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(
                                                c0, c1, c2, c3, w2, d0, d1, d2, d3, w3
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
                                                p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(c0, c1, c2, c3, w2)
                                                s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _add_x8(
                                                    s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7,
                                                    p0, p1, p2, p3, p4, p5, p6, p7,
                                                )
                                            elif o2 == Int32(1):
                                                p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(c0, c1, c2, c3, w2)
                                                s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _add_x8(
                                                    s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7,
                                                    p0, p1, p2, p3, p4, p5, p6, p7,
                                                )
                                            if o3 == Int32(0):
                                                p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(d0, d1, d2, d3, w3)
                                                s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _add_x8(
                                                    s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7,
                                                    p0, p1, p2, p3, p4, p5, p6, p7,
                                                )
                                            elif o3 == Int32(1):
                                                p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(d0, d1, d2, d3, w3)
                                                s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _add_x8(
                                                    s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7,
                                                    p0, p1, p2, p3, p4, p5, p6, p7,
                                                )
                                    if (act_mask & Int32(0x30)) != Int32(0):
                                        o4 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(16)))
                                        o5 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(20)))
                                        r4 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(16)))
                                        r5 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(20)))
                                        w4 = _ld_sh_f32(s_w + Uint32(16))
                                        w5 = _ld_sh_f32(s_w + Uint32(20))
                                        u4_0, u4_1, u4_2, u4_3 = zero_u, zero_u, zero_u, zero_u
                                        u5_0, u5_1, u5_2, u5_3 = zero_u, zero_u, zero_u, zero_u
                                        if col_valid and (o4 >= Int32(0)):
                                            u4_0, u4_1, u4_2, u4_3 = _ld_cs_v4_u32(yc + Int64(r4) * row_bytes)
                                        if col_valid and (o5 >= Int32(0)):
                                            u5_0, u5_1, u5_2, u5_3 = _ld_cs_v4_u32(yc + Int64(r5) * row_bytes)
                                        if (o4 == o5) and (o4 >= Int32(0)):
                                            p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(
                                                u4_0, u4_1, u4_2, u4_3, w4, u5_0, u5_1, u5_2, u5_3, w5
                                            )
                                            if o4 == Int32(0):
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
                                            if o4 == Int32(0):
                                                p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(u4_0, u4_1, u4_2, u4_3, w4)
                                                s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _add_x8(
                                                    s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7,
                                                    p0, p1, p2, p3, p4, p5, p6, p7,
                                                )
                                            elif o4 == Int32(1):
                                                p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(u4_0, u4_1, u4_2, u4_3, w4)
                                                s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _add_x8(
                                                    s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7,
                                                    p0, p1, p2, p3, p4, p5, p6, p7,
                                                )
                                            if o5 == Int32(0):
                                                p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(u5_0, u5_1, u5_2, u5_3, w5)
                                                s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _add_x8(
                                                    s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7,
                                                    p0, p1, p2, p3, p4, p5, p6, p7,
                                                )
                                            elif o5 == Int32(1):
                                                p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(u5_0, u5_1, u5_2, u5_3, w5)
                                                s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _add_x8(
                                                    s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7,
                                                    p0, p1, p2, p3, p4, p5, p6, p7,
                                                )
                                if const_expr(self.top_k != 6) and ((act_mask & Int32(0x33)) != Int32(0)):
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

                                if const_expr(self.top_k != 6) and ((act_mask & Int32(0xCC)) != Int32(0)):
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
                                    for lf in cutlass.range_constexpr(2):
                                        lf_i = Int32(lf)
                                        m2 = o2 == lf_i
                                        m6 = o6 == lf_i
                                        m3 = o3 == lf_i
                                        m7 = o7 == lf_i
                                        if const_expr(self.top_k == 8):
                                            if m2 or m6:
                                                q0, q1, q2, q3 = zero_f, zero_f, zero_f, zero_f
                                                q4, q5, q6, q7 = zero_f, zero_f, zero_f, zero_f
                                                if m2 and m6:
                                                    q0, q1, q2, q3, q4, q5, q6, q7 = _pair_wsum_x8(
                                                        a0, a1, a2, a3, w2, b0, b1, b2, b3, w6
                                                    )
                                                elif m2:
                                                    q0, q1, q2, q3, q4, q5, q6, q7 = _mul_x8(a0, a1, a2, a3, w2)
                                                else:
                                                    q0, q1, q2, q3, q4, q5, q6, q7 = _mul_x8(b0, b1, b2, b3, w6)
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
                                            if m3 or m7:
                                                p0, p1, p2, p3 = zero_f, zero_f, zero_f, zero_f
                                                p4, p5, p6, p7 = zero_f, zero_f, zero_f, zero_f
                                                if m3 and m7:
                                                    p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(
                                                        c0, c1, c2, c3, w3, d0, d1, d2, d3, w7
                                                    )
                                                elif m3:
                                                    p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(c0, c1, c2, c3, w3)
                                                else:
                                                    p0, p1, p2, p3, p4, p5, p6, p7 = _mul_x8(d0, d1, d2, d3, w7)
                                                if const_expr(lf == 0):
                                                    s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7 = _add_x8(
                                                        s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7,
                                                        p0, p1, p2, p3, p4, p5, p6, p7,
                                                    )
                                                else:
                                                    s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7 = _add_x8(
                                                        s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7,
                                                        p0, p1, p2, p3, p4, p5, p6, p7,
                                                    )
                                        elif m2 or m6 or m3 or m7:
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

                                if const_expr(self.top_k == 10) and ((act_mask & Int32(0x300)) != Int32(0)):
                                    o8 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(32)))
                                    o9 = cute.arch.make_warp_uniform(_ld_sh_s32(s_o + Uint32(36)))
                                    r8 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(32)))
                                    r9 = cute.arch.make_warp_uniform(_ld_sh_s32(s_r + Uint32(36)))
                                    w8 = _ld_sh_f32(s_w + Uint32(32))
                                    w9 = _ld_sh_f32(s_w + Uint32(36))
                                    u8_0, u8_1, u8_2, u8_3 = zero_u, zero_u, zero_u, zero_u
                                    u9_0, u9_1, u9_2, u9_3 = zero_u, zero_u, zero_u, zero_u
                                    if col_valid and (o8 >= Int32(0)):
                                        u8_0, u8_1, u8_2, u8_3 = _ld_cs_v4_u32(yc + Int64(r8) * row_bytes)
                                    if col_valid and (o9 >= Int32(0)):
                                        u9_0, u9_1, u9_2, u9_3 = _ld_cs_v4_u32(yc + Int64(r9) * row_bytes)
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
            _Sm100EpRemoteLeafReduceK10Kernel(lpr, warps_per_cta, tk),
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
            options="--enable-tvm-ffi",
        )

    aot_key = (
        ("sm100_ep_remote_leaf_reduce_k10_v2", lpr)
        if tk == 10
        else (
            ("sm100_ep_remote_leaf_reduce_k8_v1", lpr)
            if tk == 8
            else ("sm100_ep_remote_leaf_reduce_k6_v1", lpr)
        )
    )
    compiled = load_or_compile_cute_aot(
        key_parts=aot_key,
        source_files=(
            Path(__file__),
            Path(__file__).resolve().parents[1] / "cute_ptx_math.py",
            Path(__file__).resolve().parents[1] / "cute_ptx_mem.py",
        ),
        compile_options="--enable-tvm-ffi",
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


def _compile_sm100_ep_remote_leaf_reduce_k10_runner(leaves_per_rank: int) -> Callable[..., None]:
    return _compile_sm100_ep_remote_leaf_reduce_runner(leaves_per_rank, top_k=10)


def _get_sm100_ep_remote_leaf_reduce_k10_runner(leaves_per_rank: int) -> Callable[..., None]:
    lpr = int(leaves_per_rank)
    key = ("ep_remote_leaf_reduce_k10", lpr)
    cache = _sm100_ep_cute_cache()
    runner = cache.get(key)
    if runner is not None:
        return runner
    with _SM100_EP_CUTE_LOCK:
        runner = cache.get(key)
        if runner is not None:
            return runner
        runner = _compile_sm100_ep_remote_leaf_reduce_runner(lpr, top_k=10)
        cache[key] = runner
        return runner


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
        runner = _compile_sm100_ep_remote_leaf_reduce_runner(lpr, top_k=8)
        cache[key] = runner
        return runner


def _get_sm100_ep_remote_leaf_reduce_k6_runner(leaves_per_rank: int) -> Callable[..., None]:
    lpr = int(leaves_per_rank)
    key = ("ep_remote_leaf_reduce_k6", lpr)
    cache = _sm100_ep_cute_cache()
    runner = cache.get(key)
    if runner is not None:
        return runner
    with _SM100_EP_CUTE_LOCK:
        runner = cache.get(key)
        if runner is not None:
            return runner
        runner = _compile_sm100_ep_remote_leaf_reduce_runner(lpr, top_k=6)
        cache[key] = runner
        return runner


def _launch_p2p_stream_transfer(
    ws: _SymmEPWorkspace,
    src: torch.Tensor,
    dst: torch.Tensor,
    send_counts: torch.Tensor,
    send_starts: torch.Tensor,
    recv_counts: torch.Tensor,
    recv_starts: torch.Tensor,
    *,
    row_bytes: int,
    src_idx: torch.Tensor | None = None,
    overlap_mode: bool = False,
    record_admit: bool = False,
) -> int | None:
    has_idx = src_idx is not None
    runner = _get_sm100_ep_stream_runner(has_idx)
    k_ctas, local_ctas, peer_stride, cta_stride, half_slot_bytes, chunk_rows, mb_row_bytes = (
        _compute_stream_cta_layout(ws.ep_size, ws.device, row_bytes, overlap_mode=overlap_mode)
    )
    grid_ctas = 2 * (ws.ep_size - 1) * k_ctas + local_ctas
    # Align effective chunk_rows down to _STREAM_WARPS (32) for vector row transfers so every
    # full streaming step utilizes all 32 warps without tail-warp idle waste at CTA barriers.
    eff_chunk_rows = (
        (chunk_rows // _STREAM_WARPS) * _STREAM_WARPS
        if (row_bytes >= 64 and chunk_rows >= _STREAM_WARPS)
        else chunk_rows
    )
    # Pass raw 64-bit data_ptr directly so TVM-FFI skips ATen view churn and supports > 2 GiB buffers.
    src_ptr = ws.dummy_u8.data_ptr() if src.numel() == 0 else src.data_ptr()
    dst_ptr = ws.dummy_u8.data_ptr() if dst.numel() == 0 else dst.data_ptr()
    idx_ptr = (
        ws.dummy_i32.data_ptr()
        if (src_idx is None or src_idx.numel() == 0)
        else src_idx.data_ptr()
    )
    admit_target: int | None = None
    admit_ptr = 0
    if record_admit and ws.admit_dev is not None:
        admit_ptr = ws.admit_dev.data_ptr()
        admit_target = ws.next_admit_target(grid_ctas)
    runner(
        src_ptr,
        idx_ptr,
        dst_ptr,
        ws.pool_ptrs_dev,
        ws.sig_ptrs_dev,
        send_counts,
        send_starts,
        recv_counts,
        recv_starts,
        ws.prod_epoch_dev,
        ws.cons_epoch_dev,
        ws.ep_size,
        ws.rank,
        k_ctas,
        local_ctas,
        row_bytes,
        mb_row_bytes,
        peer_stride,
        cta_stride,
        half_slot_bytes,
        eff_chunk_rows,
        grid_ctas,
        admit_ptr=admit_ptr,
    )
    return admit_target


# ---------------------------------------------------------------------------
# Zero-Host-Sync 1-Hop Direct VMM-P2P Engine (SM100/SM103 Training Fast Path)
# ---------------------------------------------------------------------------

_TRAIN_1HOP_MAX_POOL_BYTES = 1536 * 1024 * 1024  # 1.5 GiB hard VMM cap (<0.85% of 180 GiB HBM)
_TRAIN_1HOP_SIG_BYTES = 16384  # 2 * 128B ready + 2 * 4096B done = 8448B <= 16 KiB
_TRAIN_1HOP_ALIGN_BYTES = 32 * 1024 * 1024  # 32 MiB granularity avoids +1 canary resizes


class _Train1HopVmmPool:
    """Two-slot direct VMM-P2P pool (slot 0: y_back/dx_back, slot 1: dy_uniq) with zero host sync."""

    def __init__(self, ws: _SymmEPWorkspace, ep_group: dist.ProcessGroup) -> None:
        self.ep_group = ep_group
        self.ep_size = int(ws.ep_size)
        self.rank = int(ws.rank)
        self.device = ws.device
        self.pool: SymmP2PPool | None = None
        self.slot_caps: list[int] = [0, 0]
        self.slot_u8: list[torch.Tensor | None] = [None, None]
        self.peer_slot_ptrs_dev: list[torch.Tensor | None] = [None, None]
        self.peer_sig_ptrs_dev: torch.Tensor | None = None
        self.slot_epochs: list[int] = [0, 0]
        self.failed: bool = False

    def ensure_slots(self, need0: int, need1: int) -> bool:
        if self.failed:
            return False
        want0 = align_up(max(4096, int(need0)), _TRAIN_1HOP_ALIGN_BYTES)
        want1 = align_up(max(4096, int(need1)), _TRAIN_1HOP_ALIGN_BYTES)
        if (
            self.pool is not None
            and self.slot_caps[0] >= want0
            and self.slot_caps[1] >= want1
            and self.slot_u8[0] is not None
            and self.slot_u8[1] is not None
        ):
            return True
        cur0 = max(self.slot_caps[0], want0)
        cur1 = max(self.slot_caps[1], want1)
        sig_base = align_up(cur0 + cur1, 4096)
        pool_need = sig_base + _TRAIN_1HOP_SIG_BYTES
        if pool_need > _TRAIN_1HOP_MAX_POOL_BYTES:
            return False
        try:
            free_b, _ = torch.cuda.mem_get_info(self.device)
        except Exception:
            free_b = 0
        delta_need = pool_need if (self.pool is None or self.pool.capacity_bytes < pool_need) else 0
        local_ok = bool(free_b >= 4 * delta_need)
        if not _collective_all_ok(self.ep_group, self.device, local_ok):
            return False
        if self.pool is not None:
            torch.cuda.synchronize(self.device)  # host-sync-ok: one-time VMM pool resize quiesce
            dist.barrier(group=self.ep_group)
            self.slot_u8[0] = None
            self.slot_u8[1] = None
        if self.pool is None:
            pool = SymmP2PPool.get_or_create(
                self.ep_group,
                self.device,
                pool_need,
                expected_world_size=self.ep_size,
                tag="ep_train_1hop",
                max_bytes=_TRAIN_1HOP_MAX_POOL_BYTES,
                prefer_vmm=True,
            )
            if pool is None or pool.rank != self.rank:
                self.failed = True
                return False
            self.pool = pool
        elif self.pool.capacity_bytes < pool_need:
            if not self.pool.ensure_capacity(
                pool_need,
                max_bytes=_TRAIN_1HOP_MAX_POOL_BYTES,
                prefer_vmm=True,
            ):
                self.failed = True
                return False
        peer_u8 = self.pool.peer_u8
        local_u8 = peer_u8[self.rank]
        offs = (0, cur0)
        caps = (cur0, cur1)
        for s in (0, 1):
            self.slot_u8[s] = local_u8[offs[s] : offs[s] + caps[s]]
            ptrs_s = [int(peer_u8[p].data_ptr()) + offs[s] for p in range(self.ep_size)]
            self.peer_slot_ptrs_dev[s] = torch.tensor(ptrs_s, dtype=torch.int64, device=self.device)
        sig_ptrs = [int(peer_u8[p].data_ptr()) + sig_base for p in range(self.ep_size)]
        self.peer_sig_ptrs_dev = torch.tensor(sig_ptrs, dtype=torch.int64, device=self.device)
        local_u8[sig_base : sig_base + _TRAIN_1HOP_SIG_BYTES].zero_()
        torch.cuda.synchronize(self.device)  # host-sync-ok: one-time publish zeroed 1-hop sig pad
        dist.barrier(group=self.ep_group)
        self.slot_caps = [cur0, cur1]
        self.slot_epochs = [0, 0]
        return True


def _get_or_init_train_1hop_vmm(
    ws: _SymmEPWorkspace,
    need0: int,
    need1: int,
) -> _Train1HopVmmPool | None:
    # Zero-host-sync 1-hop direct VMM-P2P is the preferred training transport on both SM100
    # (B200 1x8: 6319 -> 6220 us) and SM103 (GB300 2x4 MNNVL: 7154 -> 5814 us) at Qwen3.8 EP8 F+B.
    if ws.ep_size not in (2, 4, 8) or not is_sm100(ws.device):
        return None
    vmm: _Train1HopVmmPool | None = getattr(ws, "_train_1hop_vmm", None)
    if vmm is None:
        pg_ref = getattr(ws.pool, "_pg_ref", None)
        ep_group = pg_ref() if callable(pg_ref) else None
        if ep_group is None:
            return None
        vmm = _Train1HopVmmPool(ws, ep_group)
        ws._train_1hop_vmm = vmm  # type: ignore[attr-defined]
    if not vmm.ensure_slots(need0, need1):
        return None
    return vmm


def _train_1hop_grid_cfg(ep_size: int, overlap_mode: bool) -> tuple[int, int]:
    if overlap_mode:
        if ep_size == 8:
            k_env = int(os.environ.get("EP_1HOP_OVL_KPP", "2"))
            return k_env, k_env  # default 2,2 -> 16 CTAs total, leaves 132/136 SMs for GEMMs
        if ep_size == 4:
            return 4, 4  # 16 CTAs total
        return 8, 8  # 16 CTAs total
    if ep_size == 8:
        return 18, 22  # 148 CTAs total (full B200 / 97% GB300)
    if ep_size == 4:
        return 36, 40  # 148 CTAs total
    return 64, 64  # 128 CTAs total


def _train_1hop_overlap_dg_sms(ep_size: int, device: torch.device) -> int:
    if ep_size not in (2, 4, 8) or not is_sm100(device):
        return 0
    k_pp, self_c = _train_1hop_grid_cfg(ep_size, True)
    grid_comm = (ep_size - 1) * k_pp + self_c
    n_sms = int(sm_count(device))
    free_sms = ((n_sms - grid_comm) // 2) * 2
    return free_sms if (32 <= free_sms < n_sms) else 0


def _compile_sm100_ep_1hop_gpu_driven_runner(
    ep_size: int,
    has_src_idx: bool,
    k_per_peer: int,
    self_ctas: int,
) -> Callable[..., None]:
    """Compile AOT-cached GPU-driven 1-hop direct VMM-P2P kernel (zero host sync, ILP=4 256-bit)."""
    ep_c = int(ep_size)
    has_idx_c = bool(has_src_idx)
    k_pp_c = int(k_per_peer)
    self_c = int(self_ctas)
    n_grid = (ep_c - 1) * k_pp_c + self_c

    def _build() -> Any:
        import cutlass.cute as cute
        from cutlass import Int32, Int64, const_expr
        from cutlass._mlir.dialects import llvm
        from cutlass.cutlass_dsl import dsl_user_op
        from quack.compile_utils import make_fake_stream
        from ..cute_ptx_mem import wait_acquire_sys_global_u32_backoff

        @dsl_user_op
        def _ld_u64(addr, *, loc=None, ip=None):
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
        def _ld_nc_v2_u64(addr, *, loc=None, ip=None):
            ty = Int64.mlir_type
            st = llvm.StructType.get_literal([ty] * 2)
            res = llvm.inline_asm(
                st,
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.nc.v2.u64 {$0, $1}, [$2];",
                "=l,=l,l",
                has_side_effects=True,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
            return tuple(Int64(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(2))

        @dsl_user_op
        def _st_cs_v2_u64(addr, v0, v1, *, loc=None, ip=None):
            llvm.inline_asm(
                None,
                [
                    Int64(addr).ir_value(loc=loc, ip=ip),
                    Int64(v0).ir_value(loc=loc, ip=ip),
                    Int64(v1).ir_value(loc=loc, ip=ip),
                ],
                "st.global.cs.v2.u64 [$0], {$1, $2};",
                "l,l,l",
                has_side_effects=True,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def _st_cs_u64(addr, val, *, loc=None, ip=None):
            llvm.inline_asm(
                None,
                [Int64(addr).ir_value(loc=loc, ip=ip), Int64(val).ir_value(loc=loc, ip=ip)],
                "st.global.cs.u64 [$0], $1;",
                "l,l",
                has_side_effects=True,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def _ld_i32(addr, *, loc=None, ip=None):
            return Int32(
                llvm.inline_asm(
                    Int32.mlir_type,
                    [Int64(addr).ir_value(loc=loc, ip=ip)],
                    "ld.global.s32 $0, [$1];",
                    "=r,l",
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
        def _ld_acq_sys(addr, *, loc=None, ip=None):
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
        def _atom_add_rel_gpu(addr, val, *, loc=None, ip=None):
            return Int32(
                llvm.inline_asm(
                    Int32.mlir_type,
                    [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
                    "atom.add.release.gpu.global.u32 $0, [$1], $2;",
                    "=r,l,r",
                    has_side_effects=True,
                    is_align_stack=False,
                    loc=loc,
                    ip=ip,
                )
            )

        @dsl_user_op
        def _bar(*, loc=None, ip=None):
            llvm.inline_asm(
                None,
                [],
                "bar.sync 0;",
                "",
                has_side_effects=True,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )

        class _Sm100Ep1HopGpuDrivenKernel:
            @cute.jit
            def __call__(
                self,
                src_p,
                idx_p,
                p_dst_tbl,
                p_sig_tbl,
                sc_p,
                ss_p,
                ds_p,
                my_rank,
                row_bytes,
                slot_id,
                epoch,
                admit_p,
                stream,
            ):
                self._kernel(
                    src_p,
                    idx_p,
                    p_dst_tbl,
                    p_sig_tbl,
                    sc_p,
                    ss_p,
                    ds_p,
                    my_rank,
                    row_bytes,
                    slot_id,
                    epoch,
                    admit_p,
                ).launch(grid=[n_grid, 1, 1], block=[512, 1, 1], stream=stream)

            @cute.kernel
            def _kernel(
                self,
                src_p,
                idx_p,
                p_dst_tbl,
                p_sig_tbl,
                sc_p,
                ss_p,
                ds_p,
                my_rank,
                row_bytes,
                slot_id,
                epoch,
                admit_p,
            ):
                bid, _, _ = cute.arch.block_idx()
                tid_i32, _, _ = cute.arch.thread_idx()
                tid = Int64(tid_i32)
                if admit_p != Int64(0) and tid == Int64(0):
                    _atom_add_rel_gpu(admit_p, Int32(1))

                dst_tbl_p = p_dst_tbl.iterator.toint()
                sig_tbl_p = p_sig_tbl.iterator.toint()
                rk = Int64(my_rank)
                rb = Int64(row_bytes)
                rdy_off = Int64(slot_id) * Int64(128)
                done_off = Int64(256) + Int64(slot_id) * Int64(4096)
                n_rem = Int32((ep_c - 1) * k_pp_c)
                dst_rk = rk
                k_idx = Int64(0)
                is_rem = Int32(0)
                if bid < n_rem:
                    peer_slot = Int64(bid // Int32(k_pp_c))
                    k_idx = Int64(bid % Int32(k_pp_c))
                    dst_rk = (rk + Int64(1) + peer_slot) % Int64(ep_c)
                    is_rem = Int32(1)
                else:
                    dst_rk = rk
                    k_idx = Int64(bid - n_rem)
                    is_rem = Int32(0)

                dst_sig_base = _ld_u64(sig_tbl_p + dst_rk * Int64(8))
                my_sig_base = _ld_u64(sig_tbl_p + rk * Int64(8))
                dst_buf_base = _ld_u64(dst_tbl_p + dst_rk * Int64(8))

                if is_rem != Int32(0):
                    if tid == Int64(0):
                        if k_idx == Int64(0):
                            _st_rel_sys(dst_sig_base + rdy_off + rk * Int64(4), epoch)
                        m_rdy = my_sig_base + rdy_off + dst_rk * Int64(4)
                        wait_acquire_sys_global_u32_backoff(m_rdy, epoch)
                    _bar()

                cnt = Int64(_ld_i32(sc_p + dst_rk * Int64(4)))
                s_st = Int64(_ld_i32(ss_p + dst_rk * Int64(4)))
                d_st = Int64(_ld_i32(ds_p + dst_rk * Int64(4)))
                denom = Int64(k_pp_c) if (is_rem != Int32(0)) else Int64(self_c)

                if const_expr(not has_idx_c):
                    tot_b = cnt * rb
                    if tot_b > Int64(0):
                        d_base = dst_buf_base + d_st * rb
                        s_base = src_p + s_st * rb
                        # Use 32B v4.u64 only when both bases are 32B-aligned; odd 16B metadata offsets use 16B v2.u64.
                        if ((d_base | s_base) & Int64(31)) == Int64(0):
                            n_v8 = tot_b >> Int64(5)
                            if n_v8 > Int64(0):
                                per = n_v8 // denom
                                rem = n_v8 % denom
                                lo = k_idx * per + (k_idx if k_idx < rem else rem)
                                hi = lo + per + (Int64(1) if k_idx < rem else Int64(0))
                                v = lo + tid
                                while v + Int64(1536) < hi:
                                    b0 = v << Int64(5)
                                    b1 = (v + Int64(512)) << Int64(5)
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
                                    v = v + Int64(512)
                            if k_idx == Int64(0) and tid == Int64(0) and ((tot_b & Int64(16)) != Int64(0)):
                                t_off = tot_b - Int64(16)
                                a0, a1 = _ld_nc_v2_u64(s_base + t_off)
                                _st_cs_v2_u64(d_base + t_off, a0, a1)
                        else:
                            n_v4 = tot_b >> Int64(4)
                            if n_v4 > Int64(0):
                                per = n_v4 // denom
                                rem = n_v4 % denom
                                lo = k_idx * per + (k_idx if k_idx < rem else rem)
                                hi = lo + per + (Int64(1) if k_idx < rem else Int64(0))
                                v = lo + tid
                                while v + Int64(1536) < hi:
                                    b0 = v << Int64(4)
                                    b1 = (v + Int64(512)) << Int64(4)
                                    b2 = (v + Int64(1024)) << Int64(4)
                                    b3 = (v + Int64(1536)) << Int64(4)
                                    x0, x1 = _ld_nc_v2_u64(s_base + b0)
                                    y0, y1 = _ld_nc_v2_u64(s_base + b1)
                                    z0, z1 = _ld_nc_v2_u64(s_base + b2)
                                    w0, w1 = _ld_nc_v2_u64(s_base + b3)
                                    _st_cs_v2_u64(d_base + b0, x0, x1)
                                    _st_cs_v2_u64(d_base + b1, y0, y1)
                                    _st_cs_v2_u64(d_base + b2, z0, z1)
                                    _st_cs_v2_u64(d_base + b3, w0, w1)
                                    v = v + Int64(2048)
                                while v < hi:
                                    b0 = v << Int64(4)
                                    x0, x1 = _ld_nc_v2_u64(s_base + b0)
                                    _st_cs_v2_u64(d_base + b0, x0, x1)
                                    v = v + Int64(512)
                else:
                    if cnt > Int64(0):
                        d_base = dst_buf_base + d_st * rb
                        per = cnt // denom
                        rem = cnt % denom
                        r_lo = k_idx * per + (k_idx if k_idx < rem else rem)
                        r_hi = r_lo + per + (Int64(1) if k_idx < rem else Int64(0))
                        warp_id = tid >> Int64(5)
                        lane = tid & Int64(31)
                        n_v8_row = rb >> Int64(5)
                        r = r_lo + warp_id
                        while r < r_hi:
                            src_row = Int64(_ld_i32(idx_p + (s_st + r) * Int64(4)))
                            s_r = src_p + src_row * rb
                            d_r = d_base + r * rb
                            v = lane
                            while v + Int64(96) < n_v8_row:
                                b0 = v << Int64(5)
                                b1 = (v + Int64(32)) << Int64(5)
                                b2 = (v + Int64(64)) << Int64(5)
                                b3 = (v + Int64(96)) << Int64(5)
                                x0, x1, x2, x3 = _ld_nc_v4_u64(s_r + b0)
                                y0, y1, y2, y3 = _ld_nc_v4_u64(s_r + b1)
                                z0, z1, z2, z3 = _ld_nc_v4_u64(s_r + b2)
                                w0, w1, w2, w3 = _ld_nc_v4_u64(s_r + b3)
                                _st_cs_v4_u64(d_r + b0, x0, x1, x2, x3)
                                _st_cs_v4_u64(d_r + b1, y0, y1, y2, y3)
                                _st_cs_v4_u64(d_r + b2, z0, z1, z2, z3)
                                _st_cs_v4_u64(d_r + b3, w0, w1, w2, w3)
                                v = v + Int64(128)
                            while v + Int64(32) < n_v8_row:
                                b0 = v << Int64(5)
                                b1 = (v + Int64(32)) << Int64(5)
                                x0, x1, x2, x3 = _ld_nc_v4_u64(s_r + b0)
                                y0, y1, y2, y3 = _ld_nc_v4_u64(s_r + b1)
                                _st_cs_v4_u64(d_r + b0, x0, x1, x2, x3)
                                _st_cs_v4_u64(d_r + b1, y0, y1, y2, y3)
                                v = v + Int64(64)
                            while v < n_v8_row:
                                b0 = v << Int64(5)
                                x0, x1, x2, x3 = _ld_nc_v4_u64(s_r + b0)
                                _st_cs_v4_u64(d_r + b0, x0, x1, x2, x3)
                                v = v + Int64(32)
                            r = r + Int64(16)

                if is_rem != Int32(0):
                    _bar()
                    if tid == Int64(0):
                        _st_rel_sys(dst_sig_base + done_off + (rk * Int64(64) + k_idx) * Int64(4), epoch)
                        m_sig = my_sig_base + done_off + (dst_rk * Int64(64) + k_idx) * Int64(4)
                        wait_acquire_sys_global_u32_backoff(m_sig, epoch)

        m1 = cute.runtime.make_fake_tensor(Int64, (ep_c,), stride=(1,), assumed_align=8)
        m2 = cute.runtime.make_fake_tensor(Int64, (ep_c,), stride=(1,), assumed_align=8)
        return cute.compile(
            _Sm100Ep1HopGpuDrivenKernel(),
            Int64(0),
            Int64(0),
            m1,
            m2,
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int64(0),
            make_fake_stream(),
            options=cute_compile_options("--enable-tvm-ffi"),
        )

    compiled = load_or_compile_cute_aot(
        key_parts=("sm100_ep_1hop_gpu_driven_v5", ep_c, int(has_idx_c), k_pp_c, self_c),
        source_files=(Path(__file__),),
        compile_options=cute_compile_options("--enable-tvm-ffi"),
        enable_tvm_ffi=True,
        build_fn=_build,
    )

    def _run(
        src_ptr: int,
        idx_ptr: int,
        peer_dst_ptrs_dev: torch.Tensor,
        peer_sig_ptrs_dev: torch.Tensor,
        send_counts: torch.Tensor,
        send_starts: torch.Tensor,
        peer_dst_starts: torch.Tensor,
        my_rank: int,
        row_bytes: int,
        slot_id: int,
        epoch: int,
        admit_ptr: int = 0,
    ) -> None:
        compiled(
            int(src_ptr),
            int(idx_ptr),
            peer_dst_ptrs_dev,
            peer_sig_ptrs_dev,
            int(send_counts.data_ptr()),
            int(send_starts.data_ptr()),
            int(peer_dst_starts.data_ptr()),
            int(my_rank),
            int(row_bytes),
            int(slot_id),
            int(epoch),
            int(admit_ptr),
        )

    return _run


def _get_sm100_ep_1hop_gpu_driven_runner(
    ep_size: int,
    has_src_idx: bool,
    overlap_mode: bool,
) -> tuple[Callable[..., None], int]:
    k_pp, self_c = _train_1hop_grid_cfg(ep_size, overlap_mode)
    grid_ctas = (ep_size - 1) * k_pp + self_c
    key = ("ep_1hop_gpu_driven", int(ep_size), bool(has_src_idx), k_pp, self_c)
    cache = _sm100_ep_cute_cache()
    runner = cache.get(key)
    if runner is not None:
        return runner, grid_ctas
    with _SM100_EP_CUTE_LOCK:
        runner = cache.get(key)
        if runner is None:
            runner = _compile_sm100_ep_1hop_gpu_driven_runner(ep_size, has_src_idx, k_pp, self_c)
            cache[key] = runner
        return runner, grid_ctas


def _launch_p2p_1hop_vmm_transfer(
    ws: _SymmEPWorkspace,
    vmm: _Train1HopVmmPool,
    slot_id: int,
    src: torch.Tensor,
    send_counts: torch.Tensor,
    send_starts: torch.Tensor,
    peer_dst_starts: torch.Tensor,
    *,
    row_bytes: int,
    src_idx: torch.Tensor | None = None,
    overlap_mode: bool = False,
    record_admit: bool = False,
) -> int | None:
    has_idx = src_idx is not None
    runner, grid_ctas = _get_sm100_ep_1hop_gpu_driven_runner(ws.ep_size, has_idx, overlap_mode)
    vmm.slot_epochs[slot_id] += 1
    epoch = vmm.slot_epochs[slot_id]
    p_dst = vmm.peer_slot_ptrs_dev[slot_id]
    p_sig = vmm.peer_sig_ptrs_dev
    assert p_dst is not None and p_sig is not None
    src_ptr = ws.dummy_u8.data_ptr() if src.numel() == 0 else src.data_ptr()
    idx_ptr = (
        ws.dummy_i32.data_ptr()
        if (src_idx is None or src_idx.numel() == 0)
        else src_idx.data_ptr()
    )
    admit_target: int | None = None
    admit_ptr = 0
    if record_admit and ws.admit_dev is not None:
        admit_ptr = ws.admit_dev.data_ptr()
        admit_target = ws.next_admit_target(grid_ctas)
    runner(
        src_ptr,
        idx_ptr,
        p_dst,
        p_sig,
        send_counts,
        send_starts,
        peer_dst_starts,
        ws.rank,
        row_bytes,
        slot_id,
        epoch,
        admit_ptr,
    )
    return admit_target


# ---------------------------------------------------------------------------
# Streaming Token-Deduplication, Receive-Sort & Remote-dx-Reduce Kernels
# ---------------------------------------------------------------------------

_TRITON_FAST_LAUNCH_CACHE: dict[
    tuple[Any, ...],
    tuple[Any, Any, Any, Any, int, tuple[tuple[str | None, Any], ...]],
] = {}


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
    """Invoke a compiled Triton kernel via cached CudaLauncher (~6 us vs ~35 us JITFunction dispatch)."""
    if dev.type == "cuda":
        entry = _TRITON_FAST_LAUNCH_CACHE.get(cache_key)
        if entry is not None and entry[3] is kernel and entry[4] == len(args):
            run_fn, fn_h, pmeta, _, _, extra_params = entry
            gx = grid[0]
            gy = grid[1] if len(grid) > 1 else 1
            gz = grid[2] if len(grid) > 2 else 1
            s_ptr = stream_ptr if stream_ptr else torch.cuda.current_stream(dev).cuda_stream
            try:
                if extra_params:
                    run_args = (
                        *args,
                        *(dflt if nm is None else kwargs.get(nm, dflt) for nm, dflt in extra_params),
                    )
                    run_fn(gx, gy, gz, s_ptr, fn_h, pmeta, None, None, None, *run_args)
                else:
                    run_fn(gx, gy, gz, s_ptr, fn_h, pmeta, None, None, None, *args)
                return
            except TypeError:
                if extra_params and all(nm is None for nm, _ in extra_params):
                    try:
                        run_fn(gx, gy, gz, s_ptr, fn_h, pmeta, None, None, None, *args)
                        _TRITON_FAST_LAUNCH_CACHE[cache_key] = (
                            run_fn,
                            fn_h,
                            pmeta,
                            kernel,
                            len(args),
                            (),
                        )
                        return
                    except TypeError:
                        pass
                _TRITON_FAST_LAUNCH_CACHE.pop(cache_key, None)
    compiled = kernel[grid](*args, **kwargs)
    if (
        dev.type == "cuda"
        and hasattr(compiled, "run")
        and hasattr(compiled, "function")
        and hasattr(compiled, "packed_metadata")
    ):
        compiled._init_handles()
        params = tuple(getattr(kernel, "params", ()))
        n_pos = len(args)
        tail = params[n_pos:]
        # In Triton 3.6 and 3.8, CudaLauncher expects ALL kernel.params slots
        # (including trailing tl.constexpr slots) in exact parameter order.
        if tail:
            const_vals: dict[str, Any] = {}
            src_obj = getattr(compiled, "src", None)
            raw_consts = getattr(src_obj, "constants", None) if src_obj is not None else None
            if isinstance(raw_consts, dict):
                for k, v in raw_consts.items():
                    if isinstance(k, str):
                        const_vals[k] = v
                    elif (
                        isinstance(k, tuple)
                        and len(k) == 1
                        and isinstance(k[0], int)
                        and 0 <= k[0] < len(params)
                    ):
                        const_vals[params[k[0]].name] = v
            extra_slots: list[tuple[str | None, Any]] = []
            for p in tail:
                if p.is_constexpr:
                    if p.name in const_vals:
                        cval = const_vals[p.name]
                    elif p.name in kwargs:
                        cval = kwargs[p.name]
                    else:
                        cval = p.default
                    extra_slots.append((None, cval))
                else:
                    extra_slots.append((p.name, p.default))
            extra_params: tuple[tuple[str | None, Any], ...] = tuple(extra_slots)
        else:
            extra_params = ()
        _TRITON_FAST_LAUNCH_CACHE[cache_key] = (
            compiled.run,
            compiled.function,
            compiled.packed_metadata,
            kernel,
            n_pos,
            extra_params,
        )


@triton.jit
def _ep_stream_zero_meta_kernel(
    send_tok_counts_ptr,
    send_slot_counts_ptr,
    send_tok_starts_ptr,
    send_slot_starts_ptr,
    ep_size: tl.constexpr,
    EP_POW2: tl.constexpr,
):
    offs = tl.arange(0, EP_POW2).to(tl.int64)
    mask = offs < ep_size
    z = tl.zeros((EP_POW2,), dtype=tl.int32)
    tl.store(send_tok_counts_ptr + offs, z, mask=mask)
    tl.store(send_slot_counts_ptr + offs, z, mask=mask)
    tl.store(send_tok_starts_ptr + offs, z, mask=mask)
    tl.store(send_slot_starts_ptr + offs, z, mask=mask)


@triton.jit(do_not_specialize=["m_tokens"])
def _ep_dedup_hist_kernel(
    ids_ptr,
    tile_tok_counts_ptr,
    tile_slot_counts_ptr,
    m_tokens,
    E_local: tl.constexpr,
    E_total: tl.constexpr,
    K_TOP: tl.constexpr,
    EP_SIZE: tl.constexpr,
    TOKENS_PER_TILE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    t_offs = pid * TOKENS_PER_TILE + tl.arange(0, TOKENS_PER_TILE).to(tl.int64)
    t_mask = t_offs < m_tokens
    base = t_offs * K_TOP
    for d in tl.static_range(EP_SIZE):
        cnt_d = tl.zeros((TOKENS_PER_TILE,), dtype=tl.int32)
        for k in tl.static_range(K_TOP):
            eid = tl.load(ids_ptr + base + k, mask=t_mask, other=-1)
            if d == 0:
                tl.device_assert(
                    ((eid >= 0) & (eid < E_total)) | (eid == -1),
                    "ep_dedup_hist: expert id out of bounds",
                    mask=t_mask,
                )
            hit = t_mask & (eid >= 0) & (eid < E_total) & ((eid // E_local) == d)
            cnt_d += hit.to(tl.int32)
        tok_hit = (cnt_d > 0).to(tl.int32)
        tl.store(tile_tok_counts_ptr + pid * EP_SIZE + d, tl.sum(tok_hit, axis=0))
        tl.store(tile_slot_counts_ptr + pid * EP_SIZE + d, tl.sum(cnt_d, axis=0))


@triton.jit(do_not_specialize=["n_tiles"])
def _ep_dedup_scan_kernel(
    tile_tok_counts_ptr,
    tile_slot_counts_ptr,
    send_tok_counts_ptr,
    send_slot_counts_ptr,
    send_tok_starts_ptr,
    send_slot_starts_ptr,
    n_tiles,
    ep_size: tl.constexpr,
    EP_POW2: tl.constexpr,
    BLOCK_T: tl.constexpr,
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
):
    pid = tl.program_id(0).to(tl.int64)
    t_offs = pid * TOKENS_PER_TILE + tl.arange(0, TOKENS_PER_TILE).to(tl.int64)
    t_mask = t_offs < m_tokens
    base = t_offs * K_TOP

    # Initialize invalid slots to -1 up front so padded (-1) slots stay -1.
    neg1 = tl.full((TOKENS_PER_TILE,), -1, dtype=tl.int32)
    for k in tl.static_range(K_TOP):
        tl.store(inv_perm_ptr + base + k, neg1, mask=t_mask)
    if NEED_BWD_META:
        t_ep_base = t_offs * EP_SIZE
        for d in tl.static_range(EP_SIZE):
            tl.store(tok_inv_perm_ptr + t_ep_base + d, neg1, mask=t_mask)

    for d in tl.static_range(EP_SIZE):
        cnt_d = tl.zeros((TOKENS_PER_TILE,), dtype=tl.int32)
        for k in tl.static_range(K_TOP):
            eid = tl.load(ids_ptr + base + k, mask=t_mask, other=-1)
            if d == 0:
                tl.device_assert(
                    ((eid >= 0) & (eid < E_total)) | (eid == -1),
                    "ep_dedup_scatter: expert id out of bounds",
                    mask=t_mask,
                )
            hit = t_mask & (eid >= 0) & (eid < E_total) & ((eid // E_local) == d)
            cnt_d += hit.to(tl.int32)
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

        run_k = tl.zeros((TOKENS_PER_TILE,), dtype=tl.int32)
        for k in tl.static_range(K_TOP):
            eid = tl.load(ids_ptr + base + k, mask=t_mask, other=-1)
            hit = t_mask & (eid >= 0) & (eid < E_total) & ((eid // E_local) == d)
            s_dst = (slot_rank_start + slot_rel_start + run_k).to(tl.int64)
            tl.store(inv_perm_ptr + base + k, s_dst.to(tl.int32), mask=hit)
            tl.store(send_slot_meta_i32_ptr + s_dst * 4 + 0, (eid % E_local).to(tl.int32), mask=hit)
            tl.store(send_slot_meta_i32_ptr + s_dst * 4 + 1, tok_rel, mask=hit)
            if HAS_WEIGHT:
                w_val = tl.load(w_ptr + base + k, mask=hit, other=0.0).to(tl.float32)
                tl.store(send_slot_meta_f32_ptr + s_dst * 4 + 2, w_val, mask=hit)
            if STORE_SLOT_K:
                tl.store(
                    send_slot_meta_i32_ptr + s_dst * 4 + 3,
                    tl.full((TOKENS_PER_TILE,), k, dtype=tl.int32),
                    mask=hit,
                )
            run_k += hit.to(tl.int32)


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

    # 1-hop direct VMM peer destination offsets (zero extra barrier, zero host sync):
    # - peer_recv_{tok,slot}_starts[d] = sum_{q < MY_RANK} sig[q].send_{tok,slot}_counts[d]
    # - peer_send_{tok,slot}_starts[h] = sig[h].send_{tok,slot}_starts[MY_RANK]
    q_lt_mask = p_offs[:, None] < MY_RANK
    qd_mask = q_lt_mask & (p_offs[None, :] < EP_SIZE)
    q_tok_cnts = tl.load(
        (peer_u8[:, None] + TOK_COUNTS_OFF).to(tl.pointer_type(tl.int32)) + p_offs[None, :],
        mask=qd_mask,
        other=0,
    )
    q_slot_cnts = tl.load(
        (peer_u8[:, None] + SLOT_COUNTS_OFF).to(tl.pointer_type(tl.int32)) + p_offs[None, :],
        mask=qd_mask,
        other=0,
    )
    peer_recv_tok_st = tl.sum(q_tok_cnts, axis=0)
    peer_recv_slot_st = tl.sum(q_slot_cnts, axis=0)
    peer_send_tok_st = tl.load(
        (peer_u8 + TOK_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK,
        mask=p_mask,
        other=0,
    )
    peer_send_slot_st = tl.load(
        (peer_u8 + SLOT_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK,
        mask=p_mask,
        other=0,
    )
    base_1hop = 8 * EP_SIZE + 2
    tl.store(meta_out_ptr + base_1hop + 0 * EP_SIZE + p_offs, peer_recv_tok_st, mask=p_mask)
    tl.store(meta_out_ptr + base_1hop + 1 * EP_SIZE + p_offs, peer_recv_slot_st, mask=p_mask)
    tl.store(meta_out_ptr + base_1hop + 2 * EP_SIZE + p_offs, peer_send_tok_st, mask=p_mask)
    tl.store(meta_out_ptr + base_1hop + 3 * EP_SIZE + p_offs, peer_send_slot_st, mask=p_mask)


@triton.jit
def _ep_dedup_recv_sort_hist_kernel(
    recv_meta_i32_ptr,
    recv_totals_ptr,
    tile_counts_ptr,
    E_local: tl.constexpr,
    SLOTS_PER_TILE: tl.constexpr,
    E_BINS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    n_recv_slot = tl.load(recv_totals_ptr + 1).to(tl.int64)
    e_offs = tl.arange(0, E_BINS).to(tl.int64)
    if pid * SLOTS_PER_TILE >= n_recv_slot:
        tl.store(tile_counts_ptr + pid * E_local + e_offs, tl.zeros((E_BINS,), dtype=tl.int32), mask=e_offs < E_local)
        return
    offs = pid * SLOTS_PER_TILE + tl.arange(0, SLOTS_PER_TILE).to(tl.int64)
    in_mask = offs < n_recv_slot
    eids = tl.load(recv_meta_i32_ptr + offs * 4 + 0, mask=in_mask, other=-1)
    valid = in_mask & (eids >= 0) & (eids < E_local)
    binned = tl.where(valid, eids, E_local)
    hist = tl.histogram(binned, E_BINS)
    tl.store(tile_counts_ptr + pid * E_local + e_offs, hist, mask=e_offs < E_local)


@triton.jit
def _ep_dedup_recv_sort_scan_cu_kernel(
    tile_counts_ptr,
    recv_totals_ptr,
    cu_ptr,
    fp8_meta_ptr,
    E_local: tl.constexpr,
    E_POW2: tl.constexpr,
    SLOTS_PER_TILE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    COMPUTE_FP8_META: tl.constexpr = False,
    ALIGN: tl.constexpr = 128,
    SWQ_BM: tl.constexpr = 16,
):
    """Single-CTA exclusive tile scan + cu_seqlens (+ optional fused DeepGEMM fp8_meta)."""
    n_recv_slot = tl.load(recv_totals_ptr + 1)
    active_tiles = (n_recv_slot + SLOTS_PER_TILE - 1) // SLOTS_PER_TILE
    e_offs = tl.arange(0, E_POW2).to(tl.int64)
    e_mask = e_offs < E_local
    t_offs = tl.arange(0, BLOCK_T).to(tl.int64)
    running = tl.zeros([E_POW2], dtype=tl.int32)
    t0 = 0
    while t0 < active_tiles:
        ts = t0 + t_offs
        mask = (ts[:, None] < active_tiles) & e_mask[None, :]
        ptrs = tile_counts_ptr + ts[:, None] * E_local + e_offs[None, :]
        vals = tl.load(ptrs, mask=mask, other=0)
        excl = tl.cumsum(vals, axis=0) - vals + running[None, :]
        running += tl.sum(vals, axis=0)
        tl.store(ptrs, excl, mask=mask)
        t0 += BLOCK_T
    cu_vals = tl.cumsum(running, axis=0)
    tl.store(cu_ptr + 0, 0)
    tl.store(cu_ptr + 1 + e_offs, cu_vals, mask=e_mask)

    if COMPUTE_FP8_META:
        counts = tl.where(e_mask, running.to(tl.int64), 0)
        padded_counts = tl.where(e_mask, ((counts + ALIGN - 1) // ALIGN) * ALIGN, 0)
        padded_ends = tl.cumsum(padded_counts, axis=0)
        padded_starts = padded_ends - padded_counts
        expert_ends = padded_starts + counts

        swq_tiles = tl.where(e_mask, (counts + SWQ_BM - 1) // SWQ_BM, 0)
        swq_ends = tl.cumsum(swq_tiles, axis=0)
        swq_starts = swq_ends - swq_tiles
        total_swq_tiles = tl.sum(swq_tiles, axis=0)

        e64 = E_local + tl.zeros((), dtype=tl.int64)
        tl.store(fp8_meta_ptr + e_offs, padded_starts.to(tl.int32), mask=e_mask)
        tl.store(fp8_meta_ptr + e64 + e_offs, expert_ends.to(tl.int32), mask=e_mask)
        tl.store(fp8_meta_ptr + (2 * e64) + e_offs, swq_starts.to(tl.int32), mask=e_mask)
        tl.store(fp8_meta_ptr + (3 * e64), total_swq_tiles.to(tl.int32))


@triton.jit
def _ep_counts_to_cu_fp8_meta_kernel(
    counts_ptr,
    cu_ptr,
    fp8_meta_ptr,
    NUM_EXPERTS: tl.constexpr,
    E_POW2: tl.constexpr,
    ALIGN: tl.constexpr,
    SWQ_BM: tl.constexpr,
):
    """Fused 1-CTA conversion from ``counts[E]`` to both ``cu[E + 1]`` and DeepGEMM ``fp8_meta[3*E + 1]``."""
    e_offs = tl.arange(0, E_POW2).to(tl.int64)
    mask = e_offs < NUM_EXPERTS
    cnt_i32 = tl.load(counts_ptr + e_offs, mask=mask, other=0)
    cu_vals = tl.cumsum(cnt_i32, axis=0)
    tl.store(cu_ptr + 0, 0)
    tl.store(cu_ptr + 1 + e_offs, cu_vals, mask=mask)

    counts = tl.where(mask, cnt_i32.to(tl.int64), 0)
    padded_counts = tl.where(mask, ((counts + ALIGN - 1) // ALIGN) * ALIGN, 0)
    padded_ends = tl.cumsum(padded_counts, axis=0)
    padded_starts = padded_ends - padded_counts
    expert_ends = padded_starts + counts

    swq_tiles = tl.where(mask, (counts + SWQ_BM - 1) // SWQ_BM, 0)
    swq_ends = tl.cumsum(swq_tiles, axis=0)
    swq_starts = swq_ends - swq_tiles
    total_swq_tiles = tl.sum(swq_tiles, axis=0)

    e64 = NUM_EXPERTS + tl.zeros((), dtype=tl.int64)
    tl.store(fp8_meta_ptr + e_offs, padded_starts.to(tl.int32), mask=mask)
    tl.store(fp8_meta_ptr + e64 + e_offs, expert_ends.to(tl.int32), mask=mask)
    tl.store(fp8_meta_ptr + (2 * e64) + e_offs, swq_starts.to(tl.int32), mask=mask)
    tl.store(fp8_meta_ptr + (3 * e64), total_swq_tiles.to(tl.int32))


@triton.jit
def _ep_dedup_recv_sort_scan_cols_kernel(
    tile_counts_ptr,
    recv_totals_ptr,
    counts_ptr,
    E_local: tl.constexpr,
    SLOTS_PER_TILE: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Multi-CTA expert-striped tile scan bounded on-device by actual ``recv_totals[1]``."""
    pid_e = tl.program_id(0).to(tl.int64)
    n_recv_slot = tl.load(recv_totals_ptr + 1)
    active_tiles = (n_recv_slot + SLOTS_PER_TILE - 1) // SLOTS_PER_TILE
    e_offs = (pid_e * BLOCK_E + tl.arange(0, BLOCK_E)).to(tl.int64)
    e_mask = e_offs < E_local
    t_offs = tl.arange(0, BLOCK_T).to(tl.int64)
    running = tl.zeros([BLOCK_E], dtype=tl.int32)
    t0 = 0
    while t0 < active_tiles:
        ts = t0 + t_offs
        mask = (ts[:, None] < active_tiles) & e_mask[None, :]
        ptrs = tile_counts_ptr + ts[:, None] * E_local + e_offs[None, :]
        vals = tl.load(ptrs, mask=mask, other=0)
        excl = tl.cumsum(vals, axis=0) - vals + running[None, :]
        running += tl.sum(vals, axis=0)
        tl.store(ptrs, excl, mask=mask)
        t0 += BLOCK_T
    tl.store(counts_ptr + e_offs, running, mask=e_mask)


@triton.jit(do_not_specialize=["n_slot_buf", "max_pad_rows"])
def _ep_dedup_recv_sort_scatter_kernel(
    recv_meta_i32_ptr,
    recv_meta_f32_ptr,
    recv_totals_ptr,
    recv_slot_counts_ptr,
    recv_slot_starts_ptr,
    recv_tok_starts_ptr,
    tile_counts_ptr,
    cu_ptr,
    rows_ptr,
    inverse_ptr,
    sorted_scores_ptr,
    tok_bounds_ptr,
    padded_starts_ptr,
    inv_padded_ptr,
    padded_tok_ptr,
    n_slot_buf,
    E_local: tl.constexpr,
    EP_SIZE: tl.constexpr,
    EP_POW2: tl.constexpr,
    SLOTS_PER_BLOCK: tl.constexpr,
    STORE_SCORES: tl.constexpr,
    STORE_TOK_BOUNDS: tl.constexpr = False,
    STORE_COMPACT_BWD: tl.constexpr = True,
    STORE_FP8_PADDED: tl.constexpr = False,
    STORE_FP8_PADDED_TOK: tl.constexpr = False,
    max_pad_rows=-1,
):
    pid = tl.program_id(0).to(tl.int64)
    n_recv_slot = tl.load(recv_totals_ptr + 1).to(tl.int64)
    if pid * SLOTS_PER_BLOCK >= n_recv_slot:
        return
    offs_local = tl.arange(0, SLOTS_PER_BLOCK)
    offs_global = pid * SLOTS_PER_BLOCK + offs_local.to(tl.int64)
    in_mask = offs_global < n_recv_slot

    p_offs = tl.arange(0, EP_POW2).to(tl.int64)
    p_mask = p_offs < EP_SIZE
    r_slot_starts = tl.load(recv_slot_starts_ptr + p_offs, mask=p_mask, other=0).to(tl.int64)
    r_tok_starts = tl.load(recv_tok_starts_ptr + p_offs, mask=p_mask, other=0)

    # Derive per-unique-token slot bounds [s_start, s_end) directly on receiver from
    # contiguous per-peer tok_rel runs, eliminating the tok_meta P2P transfer completely.
    if STORE_SCORES or STORE_TOK_BOUNDS:
        r_slot_counts = tl.load(recv_slot_counts_ptr + p_offs, mask=p_mask, other=0).to(tl.int64)
        tok_rel_in = tl.load(recv_meta_i32_ptr + offs_global * 4 + 1, mask=in_mask, other=-1)
        src_in = tl.sum(
            tl.where(p_mask[None, :] & (r_slot_starts[None, :] <= offs_global[:, None]), 1, 0),
            axis=1,
        ) - 1
        p_start_in = tl.sum(
            tl.where(p_offs[None, :] == src_in[:, None], r_slot_starts[None, :], 0),
            axis=1,
        )
        p_cnt_in = tl.sum(
            tl.where(p_offs[None, :] == src_in[:, None], r_slot_counts[None, :], 0),
            axis=1,
        )
        tok_base_in = tl.sum(
            tl.where(p_offs[None, :] == src_in[:, None], r_tok_starts[None, :], 0),
            axis=1,
        )
        u_in = (tok_base_in + tok_rel_in).to(tl.int64)

        has_prev = in_mask & (offs_global > p_start_in)
        prev_idx = tl.where(has_prev, offs_global - 1, 0)
        prev_tok_rel = tl.load(recv_meta_i32_ptr + prev_idx * 4 + 1, mask=has_prev, other=-2)
        is_first = in_mask & ((offs_global == p_start_in) | (prev_tok_rel != tok_rel_in))

        p_end_in = p_start_in + p_cnt_in
        has_next = in_mask & (offs_global + 1 < p_end_in)
        next_idx = tl.where(has_next, offs_global + 1, 0)
        next_tok_rel = tl.load(recv_meta_i32_ptr + next_idx * 4 + 1, mask=has_next, other=-2)
        is_last = in_mask & ((offs_global + 1 == p_end_in) | (next_tok_rel != tok_rel_in))

        tl.store(tok_bounds_ptr + u_in * 2 + 0, offs_global.to(tl.int32), mask=is_first)
        tl.store(tok_bounds_ptr + u_in * 2 + 1, (offs_global + 1).to(tl.int32), mask=is_last)

    eids = tl.load(recv_meta_i32_ptr + offs_global * 4 + 0, mask=in_mask, other=-1)
    eid_in_bounds = (eids >= 0) & (eids < E_local)
    tl.device_assert(
        eid_in_bounds | (eids == -1),
        "ep_dedup_recv_sort_scatter: local expert id out of bounds",
        mask=in_mask,
    )
    valid_in = in_mask & eid_in_bounds
    eid_u32 = tl.where(valid_in, eids, 0xFFFF).to(tl.uint32)
    kv = tl.sort(((eid_u32 << 16) | offs_local.to(tl.uint32)).to(tl.uint32), 0)
    expert = (kv >> 16).to(tl.int64)
    mask = expert != 0xFFFF
    scan_in = (kv & 0xFFFF0000) | 0x00000001
    incl = tl.associative_scan(scan_in, 0, _fwd_keyed_add)
    local_rank = ((incl - 1) & 0xFFFF).to(tl.int32)
    in_expert_pos = tl.load(tile_counts_ptr + pid * E_local + expert, mask=mask, other=0) + local_rank
    presort_offs = (kv & 0xFFFF).to(tl.int64)
    slot_idx = pid * SLOTS_PER_BLOCK + presort_offs

    if STORE_COMPACT_BWD or STORE_FP8_PADDED_TOK:
        src = tl.sum(tl.where(p_mask[None, :] & (r_slot_starts[None, :] <= slot_idx[:, None]), 1, 0), axis=1) - 1
        tok_base = tl.sum(tl.where(p_offs[None, :] == src[:, None], r_tok_starts[None, :], 0), axis=1)
        tok_rel = tl.load(recv_meta_i32_ptr + slot_idx * 4 + 1, mask=mask, other=0)
        tok_u = tok_base + tok_rel

    if STORE_COMPACT_BWD:
        c_base = tl.load(cu_ptr + expert, mask=mask, other=0)
        dst = (c_base + in_expert_pos).to(tl.int64)
        dst_ok = (dst >= 0) & (dst < n_slot_buf)
        tl.device_assert(
            dst_ok,
            "ep_dedup_recv_sort_scatter: sorted dst out of bounds",
            mask=mask,
        )
        dst_mask = mask & dst_ok
        safe_dst = tl.where(dst_mask, dst, 0)
        tl.store(inverse_ptr + slot_idx, tl.where(dst_mask, dst.to(tl.int32), -1), mask=slot_idx < n_slot_buf)
        tl.store(rows_ptr + safe_dst, tok_u, mask=dst_mask)
        if STORE_SCORES:
            w = tl.load(recv_meta_f32_ptr + slot_idx * 4 + 2, mask=dst_mask, other=0.0)
            tl.store(sorted_scores_ptr + safe_dst, w, mask=dst_mask)

    if STORE_FP8_PADDED:
        p_base = tl.load(padded_starts_ptr + expert, mask=mask, other=0)
        p_dst = (p_base + in_expert_pos).to(tl.int64)
        if STORE_FP8_PADDED_TOK:
            eff_pad = tl.where(
                max_pad_rows >= 0,
                max_pad_rows + tl.zeros((), dtype=tl.int64),
                (1 << 62) + tl.zeros((), dtype=tl.int64),
            )
            p_dst_ok = (p_dst >= 0) & (p_dst < eff_pad)
            tl.device_assert(
                p_dst_ok,
                "ep_dedup_recv_sort_scatter: padded_tok dst out of bounds",
                mask=mask,
            )
            p_dst_mask = mask & p_dst_ok
            safe_p_dst = tl.where(p_dst_mask, p_dst, 0)
            tl.store(
                inv_padded_ptr + slot_idx,
                tl.where(p_dst_mask, p_dst.to(tl.int32), -1),
                mask=slot_idx < n_slot_buf,
            )
            tl.store(padded_tok_ptr + safe_p_dst, tok_u, mask=p_dst_mask)
        else:
            tl.store(
                inv_padded_ptr + slot_idx,
                tl.where(mask, p_dst.to(tl.int32), -1),
                mask=slot_idx < n_slot_buf,
            )


@triton.jit(do_not_specialize=["m_tokens"])
def _fp8_ep_quant_pack_local_kernel(
    x_ptr,
    out_fp8_ptr,
    out_i32_ptr,
    m_tokens,
    H: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    ROW_I32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    AMAX_FLOOR: tl.constexpr = 1e-4,
):
    """Quantize local BF16 tokens ONCE (1x128 UE8M0) into packed 32B-aligned FP8+scale rows."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k4 = tl.program_id(1).to(tl.int64)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    m_mask = m_offs < m_tokens

    scale_i32_off = (H // 4) + pid_k4
    packed = tl.zeros([BLOCK_M], dtype=tl.uint32)
    for sub in tl.static_range(4):
        k_blk = pid_k4 * 4 + sub
        if k_blk * 128 < H:
            cols = k_blk * 128 + tl.arange(0, 128).to(tl.int64)
            vals = tl.load(
                x_ptr + m_offs[:, None] * H + cols[None, :],
                mask=m_mask[:, None],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(vals), axis=1), AMAX_FLOOR)
            scale_raw = tl.div_rn(amax, 448.0)
            exp_bits = (scale_raw.to(tl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000
            inv_scale = (0x7F000000 - exp_bits).to(tl.float32, bitcast=True)
            q_vals = tl.clamp(vals * inv_scale[:, None], -448.0, 448.0).to(
                out_fp8_ptr.dtype.element_ty
            )
            tl.store(
                out_fp8_ptr + m_offs[:, None] * ROW_BYTES + cols[None, :],
                q_vals,
                mask=m_mask[:, None],
            )
            eb = ((exp_bits >> 23) & 0xFF).to(tl.uint32)
            packed = packed | (eb << (sub * 8))
    tl.store(
        out_i32_ptr + m_offs * ROW_I32 + scale_i32_off,
        packed.to(tl.int32, bitcast=True),
        mask=m_mask,
    )


@triton.jit
def _fp8_ep_dequant_packed_to_bf16_kernel(
    x_fp8_ptr,
    x_i32_ptr,
    recv_totals_ptr,
    out_bf16_ptr,
    H: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    ROW_I32: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Dequantize active received packed 1x128 UE8M0 FP8+scale rows back to BF16 (BF16 STE fallback)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k4 = tl.program_id(1).to(tl.int64)
    n_recv_tok = tl.load(recv_totals_ptr + 0).to(tl.int64)
    row_start = pid_m * BLOCK_M
    if row_start >= n_recv_tok:
        return
    m_offs = row_start + tl.arange(0, BLOCK_M).to(tl.int64)
    m_mask = m_offs < n_recv_tok

    scale_i32_off = (H // 4) + pid_k4
    packed = tl.load(
        x_i32_ptr + m_offs * ROW_I32 + scale_i32_off,
        mask=m_mask,
        other=0,
    ).to(tl.uint32, bitcast=True)
    for sub in tl.static_range(4):
        k_blk = pid_k4 * 4 + sub
        if k_blk * 128 < H:
            cols = k_blk * 128 + tl.arange(0, 128).to(tl.int64)
            eb = (packed >> (sub * 8)) & 0xFF
            scale = (eb << 23).to(tl.int32, bitcast=True).to(tl.float32, bitcast=True)
            q_vals = tl.load(
                x_fp8_ptr + m_offs[:, None] * ROW_BYTES + cols[None, :],
                mask=m_mask[:, None],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            out_vals = (q_vals * scale[:, None]).to(tl.bfloat16)
            tl.store(
                out_bf16_ptr + m_offs[:, None] * H + cols[None, :],
                out_vals,
                mask=m_mask[:, None],
            )


@triton.jit(do_not_specialize=["m_padded", "max_src_rows"])
def _fp8_ep_gather_prequant_a1_kernel(
    x_packed_i32_ptr,
    padded_tok_ptr,
    meta_ptr,
    a1_i32_ptr,
    a1_scale_buf_ptr,
    m_padded,
    NUM_EXPERTS: tl.constexpr,
    E_STEPS: tl.constexpr,
    H_I32: tl.constexpr,
    ROW_I32: tl.constexpr,
    BM: tl.constexpr,
    UNMASKED_K: tl.constexpr,
    max_src_rows=-1,
):
    """Coalesced 2D gather from L2-resident packed FP8+scale rows into aligned DeepGEMM A1."""
    pid = tl.program_id(0).to(tl.int64)
    grid_x = tl.num_programs(0).to(tl.int64)
    pid_k4 = tl.program_id(1).to(tl.int64)
    e64 = NUM_EXPERTS + tl.zeros((), dtype=tl.int64)
    total_tiles = tl.load(meta_ptr + 3 * e64).to(tl.int64)
    if pid >= total_tiles:
        return

    m_pad64 = m_padded + tl.zeros((), dtype=tl.int64)
    eff_src = tl.where(
        max_src_rows >= 0,
        max_src_rows + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )
    cu_off = 2 * e64
    r_offs = tl.arange(0, BM).to(tl.int64)
    w_offs = pid_k4 * 128 + tl.arange(0, 128).to(tl.int64)
    w_mask = w_offs < H_I32
    sc_col = pid_k4 * m_pad64
    s_off = H_I32 + pid_k4

    tile = pid
    while tile < total_tiles:
        lo = 0
        hi = NUM_EXPERTS
        for _ in tl.static_range(E_STEPS):
            if lo + 1 < hi:
                mid = (lo + hi) >> 1
                c_mid = tl.load(meta_ptr + cu_off + mid)
                lo = tl.where(c_mid <= tile, mid, lo)
                hi = tl.where(c_mid <= tile, hi, mid)
        e_start = tl.load(meta_ptr + lo).to(tl.int64)
        e_end = tl.load(meta_ptr + e64 + lo).to(tl.int64)
        e_tile0 = tl.load(meta_ptr + cu_off + lo).to(tl.int64)

        row_offs = e_start + (tile - e_tile0) * BM + r_offs
        row_mask = row_offs < e_end
        raw_toks = tl.load(padded_tok_ptr + row_offs, mask=row_mask, other=-1).to(tl.int64)
        tok_in_bounds = (raw_toks >= 0) & (raw_toks < eff_src)
        tl.device_assert(
            tok_in_bounds | (raw_toks == -1),
            "fp8_ep_gather_prequant_a1: padded_tok out of bounds",
            mask=row_mask,
        )
        tok_valid = row_mask & tok_in_bounds
        toks = tl.where(tok_valid, raw_toks, 0)

        if UNMASKED_K:
            q_words = tl.load(
                x_packed_i32_ptr + toks[:, None] * ROW_I32 + w_offs[None, :],
                mask=tok_valid[:, None],
                other=0,
                eviction_policy="evict_last",
            )
            tl.store(
                a1_i32_ptr + row_offs[:, None] * H_I32 + w_offs[None, :],
                q_words,
                mask=row_mask[:, None],
                eviction_policy="evict_first",
            )
        else:
            load_cmask = tok_valid[:, None] & w_mask[None, :]
            store_cmask = row_mask[:, None] & w_mask[None, :]
            q_words = tl.load(
                x_packed_i32_ptr + toks[:, None] * ROW_I32 + w_offs[None, :],
                mask=load_cmask,
                other=0,
                eviction_policy="evict_last",
            )
            tl.store(
                a1_i32_ptr + row_offs[:, None] * H_I32 + w_offs[None, :],
                q_words,
                mask=store_cmask,
                eviction_policy="evict_first",
            )
        sc = tl.load(x_packed_i32_ptr + toks * ROW_I32 + s_off, mask=tok_valid, other=0)
        tl.store(a1_scale_buf_ptr + sc_col + row_offs, sc, mask=row_mask)
        tile += grid_x


@triton.jit
def _ep_remote_leaf_reduce_k10_kernel(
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
    """Exact 0-ULP remote leaf pre-reduction for ``top_k=10`` (cuts ``y_back`` P2P by 2.5x-2.65x)."""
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
    r8 = tl.full((), -1, tl.int64)
    r9 = tl.full((), -1, tl.int64)

    w0 = tl.full((), 0.0, tl.float32)
    w1 = tl.full((), 0.0, tl.float32)
    w2 = tl.full((), 0.0, tl.float32)
    w3 = tl.full((), 0.0, tl.float32)
    w4 = tl.full((), 0.0, tl.float32)
    w5 = tl.full((), 0.0, tl.float32)
    w6 = tl.full((), 0.0, tl.float32)
    w7 = tl.full((), 0.0, tl.float32)
    w8 = tl.full((), 0.0, tl.float32)
    w9 = tl.full((), 0.0, tl.float32)

    o0 = tl.full((), -1, tl.int32)
    o1 = tl.full((), -1, tl.int32)
    o2 = tl.full((), -1, tl.int32)
    o3 = tl.full((), -1, tl.int32)
    o4 = tl.full((), -1, tl.int32)
    o5 = tl.full((), -1, tl.int32)
    o6 = tl.full((), -1, tl.int32)
    o7 = tl.full((), -1, tl.int32)
    o8 = tl.full((), -1, tl.int32)
    o9 = tl.full((), -1, tl.int32)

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
            r8 = tl.where(k_s == 8, row_s, r8)
            w8 = tl.where(k_s == 8, w_s, w8)
            o8 = tl.where(k_s == 8, lf_s, o8)
            r9 = tl.where(k_s == 9, row_s, r9)
            w9 = tl.where(k_s == 9, w_s, w9)
            o9 = tl.where(k_s == 9, lf_s, o9)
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
    m8 = r8 >= 0
    b8 = tl.where(m8, r8, 0) * H
    m9 = r9 >= 0
    b9 = tl.where(m9, r9, 0) * H

    same_04 = (o0 == o4) & (o0 >= 0)
    same_15 = (o1 == o5) & (o1 >= 0)
    same_26 = (o2 == o6) & (o2 >= 0)
    same_37 = (o3 == o7) & (o3 >= 0)
    same_89 = (o8 == o9) & (o8 >= 0)
    a_own = o2
    b_own = tl.where(same_26, -1, o6)

    zeros = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for h_tile in range(triton.cdiv(H, BLOCK_H)):
        col = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
        col64 = col.to(tl.int64)
        mask = col < H

        # Issue predicated BF16 loads together (branchless MLP + evict_first on single-use y_src).
        if UNMASKED_H:
            x0 = tl.load(y_src_ptr + b0 + col64, mask=m0, other=0.0, eviction_policy="evict_first")
            x4 = tl.load(y_src_ptr + b4 + col64, mask=m4, other=0.0, eviction_policy="evict_first")
            x1 = tl.load(y_src_ptr + b1 + col64, mask=m1, other=0.0, eviction_policy="evict_first")
            x5 = tl.load(y_src_ptr + b5 + col64, mask=m5, other=0.0, eviction_policy="evict_first")
            x2 = tl.load(y_src_ptr + b2 + col64, mask=m2, other=0.0, eviction_policy="evict_first")
            x6 = tl.load(y_src_ptr + b6 + col64, mask=m6, other=0.0, eviction_policy="evict_first")
            x3 = tl.load(y_src_ptr + b3 + col64, mask=m3, other=0.0, eviction_policy="evict_first")
            x7 = tl.load(y_src_ptr + b7 + col64, mask=m7, other=0.0, eviction_policy="evict_first")
            x8 = tl.load(y_src_ptr + b8 + col64, mask=m8, other=0.0, eviction_policy="evict_first")
            x9 = tl.load(y_src_ptr + b9 + col64, mask=m9, other=0.0, eviction_policy="evict_first")
        else:
            x0 = tl.load(y_src_ptr + b0 + col64, mask=mask & m0, other=0.0, eviction_policy="evict_first")
            x4 = tl.load(y_src_ptr + b4 + col64, mask=mask & m4, other=0.0, eviction_policy="evict_first")
            x1 = tl.load(y_src_ptr + b1 + col64, mask=mask & m1, other=0.0, eviction_policy="evict_first")
            x5 = tl.load(y_src_ptr + b5 + col64, mask=mask & m5, other=0.0, eviction_policy="evict_first")
            x2 = tl.load(y_src_ptr + b2 + col64, mask=mask & m2, other=0.0, eviction_policy="evict_first")
            x6 = tl.load(y_src_ptr + b6 + col64, mask=mask & m6, other=0.0, eviction_policy="evict_first")
            x3 = tl.load(y_src_ptr + b3 + col64, mask=mask & m3, other=0.0, eviction_policy="evict_first")
            x7 = tl.load(y_src_ptr + b7 + col64, mask=mask & m7, other=0.0, eviction_policy="evict_first")
            x8 = tl.load(y_src_ptr + b8 + col64, mask=mask & m8, other=0.0, eviction_policy="evict_first")
            x9 = tl.load(y_src_ptr + b9 + col64, mask=mask & m9, other=0.0, eviction_policy="evict_first")

        if LEAVES_PER_RANK == 1:
            v0 = x0.to(tl.float32) * w0
            v4 = x4.to(tl.float32) * w4
            s0 = v0 + v4
            v1 = x1.to(tl.float32) * w1
            v5 = x5.to(tl.float32) * w5
            s0 = s0 + (v1 + v5)
            v2 = x2.to(tl.float32) * w2
            v6 = x6.to(tl.float32) * w6
            v3 = x3.to(tl.float32) * w3
            v7 = x7.to(tl.float32) * w7
            s0 = s0 + ((v2 + v6) + (v3 + v7))
            v8 = x8.to(tl.float32) * w8
            v9 = x9.to(tl.float32) * w9
            s0 = s0 + (v8 + v9)
            s_bf16 = tl.where(s0 == 0, 0.0, s0).to(tl.bfloat16)
            out_off = u * H + col64
            if UNMASKED_H:
                tl.store(out_leaf_ptr + out_off, s_bf16)
            else:
                tl.store(out_leaf_ptr + out_off, s_bf16, mask=mask)
        else:
            # Scalar owner branching matching _ep4_k10_compact_reduce (exact 0-ULP, 0 vector selects).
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
            a_val = v2 + v6 if same_26 else v2
            b_val = v6

            v3 = x3.to(tl.float32) * w3
            v7 = x7.to(tl.float32) * w7
            if same_37:
                p = v3 + v7
                if o3 == a_own:
                    a_val = a_val + p
                elif o3 == b_own:
                    b_val = b_val + p
                elif o3 == 0:
                    s0 = s0 + p
                else:
                    s1 = s1 + p
            else:
                if o3 >= 0:
                    if o3 == a_own:
                        a_val = a_val + v3
                    elif o3 == b_own:
                        b_val = b_val + v3
                    elif o3 == 0:
                        s0 = s0 + v3
                    else:
                        s1 = s1 + v3
                if o7 >= 0:
                    if o7 == a_own:
                        a_val = a_val + v7
                    elif o7 == b_own:
                        b_val = b_val + v7
                    elif o7 == 0:
                        s0 = s0 + v7
                    else:
                        s1 = s1 + v7

            if a_own == 0:
                s0 = s0 + a_val
            elif a_own == 1:
                s1 = s1 + a_val
            if b_own == 0:
                s0 = s0 + b_val
            elif b_own == 1:
                s1 = s1 + b_val

            v8 = x8.to(tl.float32) * w8
            v9 = x9.to(tl.float32) * w9
            if same_89:
                p = v8 + v9
                if o8 == 0:
                    s0 = s0 + p
                else:
                    s1 = s1 + p
            else:
                if o8 == 0:
                    s0 = s0 + v8
                elif o8 == 1:
                    s1 = s1 + v8
                if o9 == 0:
                    s0 = s0 + v9
                elif o9 == 1:
                    s1 = s1 + v9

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


@triton.jit
def _ep_remote_leaf_reduce_k6_kernel(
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
    """Exact 0-ULP remote leaf pre-reduction for ``top_k=6`` matching ``_wcomb_k6_ep_tree_kernel``."""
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

    w0 = tl.full((), 0.0, tl.float32)
    w1 = tl.full((), 0.0, tl.float32)
    w2 = tl.full((), 0.0, tl.float32)
    w3 = tl.full((), 0.0, tl.float32)
    w4 = tl.full((), 0.0, tl.float32)
    w5 = tl.full((), 0.0, tl.float32)

    o0 = tl.full((), -1, tl.int32)
    o1 = tl.full((), -1, tl.int32)
    o2 = tl.full((), -1, tl.int32)
    o3 = tl.full((), -1, tl.int32)
    o4 = tl.full((), -1, tl.int32)
    o5 = tl.full((), -1, tl.int32)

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
        s += 1

    m0 = r0 >= 0
    b0 = tl.where(m0, r0, 0) * H
    m1 = r1 >= 0
    b1 = tl.where(m1, r1, 0) * H
    m2 = r2 >= 0
    b2 = tl.where(m2, r2, 0) * H
    m3 = r3 >= 0
    b3 = tl.where(m3, r3, 0) * H
    m4 = r4 >= 0
    b4 = tl.where(m4, r4, 0) * H
    m5 = r5 >= 0
    b5 = tl.where(m5, r5, 0) * H

    zeros = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for h_tile in range(triton.cdiv(H, BLOCK_H)):
        col = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
        col64 = col.to(tl.int64)
        mask = col < H

        if UNMASKED_H:
            x0 = tl.load(y_src_ptr + b0 + col64, mask=m0, other=0.0, eviction_policy="evict_first")
            x1 = tl.load(y_src_ptr + b1 + col64, mask=m1, other=0.0, eviction_policy="evict_first")
            x2 = tl.load(y_src_ptr + b2 + col64, mask=m2, other=0.0, eviction_policy="evict_first")
            x3 = tl.load(y_src_ptr + b3 + col64, mask=m3, other=0.0, eviction_policy="evict_first")
            x4 = tl.load(y_src_ptr + b4 + col64, mask=m4, other=0.0, eviction_policy="evict_first")
            x5 = tl.load(y_src_ptr + b5 + col64, mask=m5, other=0.0, eviction_policy="evict_first")
        else:
            x0 = tl.load(y_src_ptr + b0 + col64, mask=mask & m0, other=0.0, eviction_policy="evict_first")
            x1 = tl.load(y_src_ptr + b1 + col64, mask=mask & m1, other=0.0, eviction_policy="evict_first")
            x2 = tl.load(y_src_ptr + b2 + col64, mask=mask & m2, other=0.0, eviction_policy="evict_first")
            x3 = tl.load(y_src_ptr + b3 + col64, mask=mask & m3, other=0.0, eviction_policy="evict_first")
            x4 = tl.load(y_src_ptr + b4 + col64, mask=mask & m4, other=0.0, eviction_policy="evict_first")
            x5 = tl.load(y_src_ptr + b5 + col64, mask=mask & m5, other=0.0, eviction_policy="evict_first")

        v0 = x0.to(tl.float32) * w0
        v1 = x1.to(tl.float32) * w1
        v2 = x2.to(tl.float32) * w2
        v3 = x3.to(tl.float32) * w3
        v4 = x4.to(tl.float32) * w4
        v5 = x5.to(tl.float32) * w5

        if LEAVES_PER_RANK == 1:
            t = (v0 + v1) + (v2 + v3)
            t = t + (v4 + v5)
            s_bf16 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)
            out_off = u * H + col64
            if UNMASKED_H:
                tl.store(out_leaf_ptr + out_off, s_bf16)
            else:
                tl.store(out_leaf_ptr + out_off, s_bf16, mask=mask)
        else:
            t0 = (tl.where(o0 == 0, v0, zeros) + tl.where(o1 == 0, v1, zeros)) + (
                tl.where(o2 == 0, v2, zeros) + tl.where(o3 == 0, v3, zeros)
            )
            t0 = t0 + (tl.where(o4 == 0, v4, zeros) + tl.where(o5 == 0, v5, zeros))
            out_b0 = tl.where(t0 == 0.0, 0.0, t0).to(tl.bfloat16)

            t1 = (tl.where(o0 == 1, v0, zeros) + tl.where(o1 == 1, v1, zeros)) + (
                tl.where(o2 == 1, v2, zeros) + tl.where(o3 == 1, v3, zeros)
            )
            t1 = t1 + (tl.where(o4 == 1, v4, zeros) + tl.where(o5 == 1, v5, zeros))
            out_b1 = tl.where(t1 == 0.0, 0.0, t1).to(tl.bfloat16)

            out_off0 = (u * 2 + 0) * H + col64
            out_off1 = (u * 2 + 1) * H + col64
            if UNMASKED_H:
                tl.store(out_leaf_ptr + out_off0, out_b0)
                tl.store(out_leaf_ptr + out_off1, out_b1)
            else:
                tl.store(out_leaf_ptr + out_off0, out_b0, mask=mask)
                tl.store(out_leaf_ptr + out_off1, out_b1, mask=mask)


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
    """Exact 0-ULP remote leaf pre-reduction for ``top_k=8`` matching ``_wcomb_k8_ep_tree_kernel``."""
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

        v0 = x0.to(tl.float32) * w0
        v4 = x4.to(tl.float32) * w4
        v1 = x1.to(tl.float32) * w1
        v5 = x5.to(tl.float32) * w5
        v2 = x2.to(tl.float32) * w2
        v6 = x6.to(tl.float32) * w6
        v3 = x3.to(tl.float32) * w3
        v7 = x7.to(tl.float32) * w7

        if LEAVES_PER_RANK == 1:
            # Exact left-associative pairwise order of sm100_swiglu._wcomb_k8_ep_tree_kernel:
            # (((p0 + p4) + (p1 + p5)) + (p2 + p6)) + (p3 + p7)
            t = v0 + v4
            t = t + (v1 + v5)
            t = t + (v2 + v6)
            t = t + (v3 + v7)
            s_bf16 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)
            out_off = u * H + col64
            if UNMASKED_H:
                tl.store(out_leaf_ptr + out_off, s_bf16)
            else:
                tl.store(out_leaf_ptr + out_off, s_bf16, mask=mask)
        else:
            t0 = tl.where(o0 == 0, v0, zeros) + tl.where(o4 == 0, v4, zeros)
            t0 = t0 + (tl.where(o1 == 0, v1, zeros) + tl.where(o5 == 0, v5, zeros))
            t0 = t0 + (tl.where(o2 == 0, v2, zeros) + tl.where(o6 == 0, v6, zeros))
            t0 = t0 + (tl.where(o3 == 0, v3, zeros) + tl.where(o7 == 0, v7, zeros))
            out_b0 = tl.where(t0 == 0.0, 0.0, t0).to(tl.bfloat16)

            t1 = tl.where(o0 == 1, v0, zeros) + tl.where(o4 == 1, v4, zeros)
            t1 = t1 + (tl.where(o1 == 1, v1, zeros) + tl.where(o5 == 1, v5, zeros))
            t1 = t1 + (tl.where(o2 == 1, v2, zeros) + tl.where(o6 == 1, v6, zeros))
            t1 = t1 + (tl.where(o3 == 1, v3, zeros) + tl.where(o7 == 1, v7, zeros))
            out_b1 = tl.where(t1 == 0.0, 0.0, t1).to(tl.bfloat16)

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

        if LEAVES_PER_RANK == 1:
            # VIRTUAL_EP == EP_SIZE (EP2 L=2, EP4 L=4, or EP8 L=8)
            l0 = z_bf16
            if p0 >= 0:
                l0 = tl.load(y_leaf_back_ptr + p0 * H + col64) if UNMASKED_H else tl.load(y_leaf_back_ptr + p0 * H + col64, mask=mask, other=0.0)
            l1 = z_bf16
            if p1 >= 0:
                l1 = tl.load(y_leaf_back_ptr + p1 * H + col64) if UNMASKED_H else tl.load(y_leaf_back_ptr + p1 * H + col64, mask=mask, other=0.0)
            l2 = z_bf16
            l3 = z_bf16
            if VIRTUAL_EP >= 4:
                if p2 >= 0:
                    l2 = tl.load(y_leaf_back_ptr + p2 * H + col64) if UNMASKED_H else tl.load(y_leaf_back_ptr + p2 * H + col64, mask=mask, other=0.0)
                if p3 >= 0:
                    l3 = tl.load(y_leaf_back_ptr + p3 * H + col64) if UNMASKED_H else tl.load(y_leaf_back_ptr + p3 * H + col64, mask=mask, other=0.0)
        else:
            # LEAVES_PER_RANK == 2 (EP2 L=4 or EP4 L=8)
            l0 = z_bf16
            l1 = z_bf16
            if p0 >= 0:
                o_a = (p0 * 2 + 0) * H + col64
                o_b = (p0 * 2 + 1) * H + col64
                if UNMASKED_H:
                    l0 = tl.load(y_leaf_back_ptr + o_a)
                    l1 = tl.load(y_leaf_back_ptr + o_b)
                else:
                    l0 = tl.load(y_leaf_back_ptr + o_a, mask=mask, other=0.0)
                    l1 = tl.load(y_leaf_back_ptr + o_b, mask=mask, other=0.0)
            l2 = z_bf16
            l3 = z_bf16
            if p1 >= 0:
                o_a = (p1 * 2 + 0) * H + col64
                o_b = (p1 * 2 + 1) * H + col64
                if UNMASKED_H:
                    l2 = tl.load(y_leaf_back_ptr + o_a)
                    l3 = tl.load(y_leaf_back_ptr + o_b)
                else:
                    l2 = tl.load(y_leaf_back_ptr + o_a, mask=mask, other=0.0)
                    l3 = tl.load(y_leaf_back_ptr + o_b, mask=mask, other=0.0)

        if HAS_SHARED:
            if UNMASKED_H:
                sh0 = tl.load(shared_leaves_ptr + 0 * plane + sh_row).to(tl.float32)
                sh1 = tl.load(shared_leaves_ptr + 1 * plane + sh_row).to(tl.float32)
            else:
                sh0 = tl.load(shared_leaves_ptr + 0 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
                sh1 = tl.load(shared_leaves_ptr + 1 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
            l0 = (l0.to(tl.float32) + sh0).to(tl.bfloat16)
            l1 = (l1.to(tl.float32) + sh1).to(tl.bfloat16)
            if VIRTUAL_EP >= 4:
                if UNMASKED_H:
                    sh2 = tl.load(shared_leaves_ptr + 2 * plane + sh_row).to(tl.float32)
                    sh3 = tl.load(shared_leaves_ptr + 3 * plane + sh_row).to(tl.float32)
                else:
                    sh2 = tl.load(shared_leaves_ptr + 2 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
                    sh3 = tl.load(shared_leaves_ptr + 3 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
                l2 = (l2.to(tl.float32) + sh2).to(tl.bfloat16)
                l3 = (l3.to(tl.float32) + sh3).to(tl.bfloat16)

        p01 = (l0.to(tl.float32) + l1.to(tl.float32)).to(tl.bfloat16)
        if VIRTUAL_EP == 2:
            q03 = p01
        else:
            p23 = (l2.to(tl.float32) + l3.to(tl.float32)).to(tl.bfloat16)
            q03 = (p01.to(tl.float32) + p23.to(tl.float32)).to(tl.bfloat16)

        if VIRTUAL_EP == 8:
            if LEAVES_PER_RANK == 1:
                l4 = z_bf16
                if p4 >= 0:
                    l4 = tl.load(y_leaf_back_ptr + p4 * H + col64) if UNMASKED_H else tl.load(y_leaf_back_ptr + p4 * H + col64, mask=mask, other=0.0)
                l5 = z_bf16
                if p5 >= 0:
                    l5 = tl.load(y_leaf_back_ptr + p5 * H + col64) if UNMASKED_H else tl.load(y_leaf_back_ptr + p5 * H + col64, mask=mask, other=0.0)
                l6 = z_bf16
                if p6 >= 0:
                    l6 = tl.load(y_leaf_back_ptr + p6 * H + col64) if UNMASKED_H else tl.load(y_leaf_back_ptr + p6 * H + col64, mask=mask, other=0.0)
                l7 = z_bf16
                if p7 >= 0:
                    l7 = tl.load(y_leaf_back_ptr + p7 * H + col64) if UNMASKED_H else tl.load(y_leaf_back_ptr + p7 * H + col64, mask=mask, other=0.0)
            else:
                l4 = z_bf16
                l5 = z_bf16
                if p2 >= 0:
                    o_a = (p2 * 2 + 0) * H + col64
                    o_b = (p2 * 2 + 1) * H + col64
                    if UNMASKED_H:
                        l4 = tl.load(y_leaf_back_ptr + o_a)
                        l5 = tl.load(y_leaf_back_ptr + o_b)
                    else:
                        l4 = tl.load(y_leaf_back_ptr + o_a, mask=mask, other=0.0)
                        l5 = tl.load(y_leaf_back_ptr + o_b, mask=mask, other=0.0)
                l6 = z_bf16
                l7 = z_bf16
                if p3 >= 0:
                    o_a = (p3 * 2 + 0) * H + col64
                    o_b = (p3 * 2 + 1) * H + col64
                    if UNMASKED_H:
                        l6 = tl.load(y_leaf_back_ptr + o_a)
                        l7 = tl.load(y_leaf_back_ptr + o_b)
                    else:
                        l6 = tl.load(y_leaf_back_ptr + o_a, mask=mask, other=0.0)
                        l7 = tl.load(y_leaf_back_ptr + o_b, mask=mask, other=0.0)
            if HAS_SHARED:
                if UNMASKED_H:
                    sh4 = tl.load(shared_leaves_ptr + 4 * plane + sh_row).to(tl.float32)
                    sh5 = tl.load(shared_leaves_ptr + 5 * plane + sh_row).to(tl.float32)
                    sh6 = tl.load(shared_leaves_ptr + 6 * plane + sh_row).to(tl.float32)
                    sh7 = tl.load(shared_leaves_ptr + 7 * plane + sh_row).to(tl.float32)
                else:
                    sh4 = tl.load(shared_leaves_ptr + 4 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
                    sh5 = tl.load(shared_leaves_ptr + 5 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
                    sh6 = tl.load(shared_leaves_ptr + 6 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
                    sh7 = tl.load(shared_leaves_ptr + 7 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
                l4 = (l4.to(tl.float32) + sh4).to(tl.bfloat16)
                l5 = (l5.to(tl.float32) + sh5).to(tl.bfloat16)
                l6 = (l6.to(tl.float32) + sh6).to(tl.bfloat16)
                l7 = (l7.to(tl.float32) + sh7).to(tl.bfloat16)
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


@triton.jit(do_not_specialize=["m_padded"])
def _fp8_ep_quant_scatter_a1_kernel(
    x_uniq_ptr,
    tok_bounds_ptr,
    inv_padded_ptr,
    recv_totals_ptr,
    a1_fp8_ptr,
    a1_scale_buf_ptr,
    m_padded,
    H: tl.constexpr,
    UNMASKED_K: tl.constexpr,
):
    """Quantize each received unique token ONCE (1x128 UE8M0) and scatter to aligned DeepGEMM rows."""
    pid_tok = tl.program_id(0).to(tl.int64)
    grid_tok = tl.num_programs(0).to(tl.int64)
    pid_k4 = tl.program_id(1).to(tl.int64)

    n_recv_tok = tl.load(recv_totals_ptr + 0).to(tl.int64)
    if pid_tok >= n_recv_tok:
        return

    m_pad64 = m_padded + tl.zeros((), dtype=tl.int64)
    sub = tl.arange(0, 4)
    k_blk = pid_k4 * 4 + sub.to(tl.int64)
    k_valid = (k_blk * 128) < H
    k_offs = k_blk[:, None] * 128 + tl.arange(0, 128)[None, :].to(tl.int64)
    k_mask = k_offs < H
    scale_col_base = pid_k4 * m_pad64
    sub_shifts = (sub * 8).to(tl.uint32)

    tok = pid_tok
    while tok < n_recv_tok:
        s_start = tl.load(tok_bounds_ptr + tok * 2 + 0).to(tl.int64)
        s_end = tl.load(tok_bounds_ptr + tok * 2 + 1).to(tl.int64)
        if s_start < s_end:
            x_row = x_uniq_ptr + tok * H + k_offs
            if UNMASKED_K:
                vals = tl.load(x_row, eviction_policy="evict_first").to(tl.float32)
            else:
                vals = tl.load(x_row, mask=k_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

            amax = tl.maximum(tl.max(tl.abs(vals), axis=1), 1e-4)
            scale_raw = tl.div_rn(amax, 448.0)
            exp_bits = (scale_raw.to(tl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000
            inv_scale = (0x7F000000 - exp_bits).to(tl.float32, bitcast=True)
            q_vals = tl.clamp(vals * inv_scale[:, None], -448.0, 448.0).to(
                a1_fp8_ptr.dtype.element_ty
            )
            exp_byte = tl.where(k_valid, (exp_bits >> 23) & 0xFF, 0).to(tl.uint32)
            packed = tl.sum(exp_byte << sub_shifts, axis=0).to(tl.int32, bitcast=True)

            s = s_start
            while s < s_end:
                dst = tl.load(inv_padded_ptr + s).to(tl.int64)
                dst_valid = (dst >= 0) & (dst < m_pad64)
                tl.device_assert(
                    dst_valid | (dst == -1),
                    "fp8_ep_quant_scatter_a1: inv_padded index out of bounds",
                )
                if dst_valid:
                    a1_row = a1_fp8_ptr + dst * H + k_offs
                    if UNMASKED_K:
                        tl.store(a1_row, q_vals)
                    else:
                        tl.store(a1_row, q_vals, mask=k_mask)
                    tl.store(a1_scale_buf_ptr + scale_col_base + dst, packed)
                s += 1
        tok += grid_tok


@triton.jit(do_not_specialize=["m_padded"])
def _fp8_ep_swiglu_quant_kernel(
    gu_ptr,
    meta_ptr,
    a2_ptr,
    a2s_ptr,
    m_padded,
    NUM_EXPERTS: tl.constexpr,
    E_STEPS: tl.constexpr,
    I: tl.constexpr,
    SWQ_BM: tl.constexpr,
    ACTIVATION: tl.constexpr = 0,
    GATE_SOFTCAP: tl.constexpr = 0.0,
    UP_SOFTCAP: tl.constexpr = 0.0,
    SWIGLU_LIMIT: tl.constexpr = 0.0,
):
    """Exact 0-ULP BF16 SwiGLU + 1x128 UE8M0 quant on active expert rows (zero wasted tail blocks)."""
    pid = tl.program_id(0).to(tl.int64)
    grid_x = tl.num_programs(0).to(tl.int64)
    pid_k4 = tl.program_id(1).to(tl.int64)
    e64 = NUM_EXPERTS + tl.zeros((), dtype=tl.int64)
    total_tiles = tl.load(meta_ptr + 3 * e64).to(tl.int64)
    if pid >= total_tiles:
        return

    m_pad64 = m_padded + tl.zeros((), dtype=tl.int64)
    cu_off = 2 * e64
    scale_col_base = pid_k4 * m_pad64
    neg_log2_e = -1.4426950408889634
    tile = pid
    while tile < total_tiles:
        lo = 0
        hi = NUM_EXPERTS
        for _ in tl.static_range(E_STEPS):
            if lo + 1 < hi:
                mid = (lo + hi) >> 1
                c_mid = tl.load(meta_ptr + cu_off + mid)
                lo = tl.where(c_mid <= tile, mid, lo)
                hi = tl.where(c_mid <= tile, hi, mid)
        e_start = tl.load(meta_ptr + lo).to(tl.int64)
        e_end = tl.load(meta_ptr + e64 + lo).to(tl.int64)
        e_tile0 = tl.load(meta_ptr + cu_off + lo).to(tl.int64)

        row_offs = e_start + (tile - e_tile0) * SWQ_BM + tl.arange(0, SWQ_BM).to(tl.int64)
        row_mask = row_offs < e_end

        packed = tl.zeros([SWQ_BM], dtype=tl.uint32)
        for sub in tl.static_range(4):
            k_blk = pid_k4 * 4 + sub
            if k_blk * 128 < I:
                cols = k_blk * 128 + tl.arange(0, 128).to(tl.int64)
                g = tl.load(
                    gu_ptr + row_offs[:, None] * (2 * I) + cols[None, :],
                    mask=row_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                u = tl.load(
                    gu_ptr + row_offs[:, None] * (2 * I) + I + cols[None, :],
                    mask=row_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                if ACTIVATION == 2:
                    y = _situ_quack_exact_bf16(
                        g,
                        u,
                        tl.bfloat16,
                        GATE_SOFTCAP,
                        UP_SOFTCAP,
                    ).to(tl.float32)
                else:
                    # Exact inline PTX matching fp8/moe.py:_swiglu_bf16_x8 (no-ftz ex2 + rcp).
                    if SWIGLU_LIMIT > 0.0:
                        g = tl.minimum(g, SWIGLU_LIMIT)
                        u = tl.clamp(u, -SWIGLU_LIMIT, SWIGLU_LIMIT)
                    e_val = tl_ex2_noftz(g * neg_log2_e)
                    rcp_val = tl_rcp_approx(1.0 + e_val)
                    s_bf16 = (g * rcp_val).to(tl.bfloat16).to(tl.float32)
                    y = (s_bf16 * u).to(tl.bfloat16).to(tl.float32)
                amax = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-4)
                sc_raw = tl.div_rn(amax, 448.0)
                exp_bits = (sc_raw.to(tl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000
                inv_sc = (0x7F000000 - exp_bits).to(tl.float32, bitcast=True)
                q = tl.clamp(y * inv_sc[:, None], -448.0, 448.0).to(a2_ptr.dtype.element_ty)
                tl.store(
                    a2_ptr + row_offs[:, None] * I + cols[None, :],
                    q,
                    mask=row_mask[:, None],
                )
                eb = ((exp_bits >> 23) & 0xFF).to(tl.uint32)
                packed = packed | (eb << (sub * 8))
        tl.store(
            a2s_ptr + scale_col_base + row_offs,
            packed.to(tl.int32, bitcast=True),
            mask=row_mask,
        )
        tile += grid_x


def _fc1_fp8_packed_row_bytes(inter: int) -> int:
    s_cols = (inter + 511) >> 9
    return ((2 * inter + 2 * s_cols * 4 + 31) // 32) * 32


@triton.jit(do_not_specialize=["m_padded"])
def _fp8_ep_swiglu_quant_compact_fp8_kernel(
    gu_ptr,
    meta_ptr,
    cu_ptr,
    a2_ptr,
    a2s_ptr,
    fc1_u8_ptr,
    m_padded,
    NUM_EXPERTS: tl.constexpr,
    E_STEPS: tl.constexpr,
    I: tl.constexpr,
    SWQ_BM: tl.constexpr,
    RB_BYTES: tl.constexpr,
    S_COLS: tl.constexpr,
):
    """Exact 0-ULP SwiGLU + 1x128 UE8M0 quant while saving compact FP8 ``(gate, up)`` + UE8M0 scales."""
    pid = tl.program_id(0).to(tl.int64)
    grid_x = tl.num_programs(0).to(tl.int64)
    pid_k4 = tl.program_id(1).to(tl.int64)
    e64 = NUM_EXPERTS + tl.zeros((), dtype=tl.int64)
    total_tiles = tl.load(meta_ptr + 3 * e64).to(tl.int64)
    if pid >= total_tiles:
        return
    m_pad64 = m_padded + tl.zeros((), dtype=tl.int64)
    cu_off = 2 * e64
    scale_col_base = pid_k4 * m_pad64
    neg_log2_e = -1.4426950408889634
    tile = pid
    while tile < total_tiles:
        lo = 0
        hi = NUM_EXPERTS
        for _ in tl.static_range(E_STEPS):
            if lo + 1 < hi:
                mid = (lo + hi) >> 1
                c_mid = tl.load(meta_ptr + cu_off + mid)
                lo = tl.where(c_mid <= tile, mid, lo)
                hi = tl.where(c_mid <= tile, hi, mid)
        e_start = tl.load(meta_ptr + lo).to(tl.int64)
        e_end = tl.load(meta_ptr + e64 + lo).to(tl.int64)
        e_tile0 = tl.load(meta_ptr + cu_off + lo).to(tl.int64)
        c_start = tl.load(cu_ptr + lo).to(tl.int64)
        local_r = (tile - e_tile0) * SWQ_BM + tl.arange(0, SWQ_BM).to(tl.int64)
        row_offs = e_start + local_r
        cmp_offs = c_start + local_r
        row_mask = row_offs < e_end

        packed = tl.zeros([SWQ_BM], dtype=tl.uint32)
        g_pk = tl.zeros([SWQ_BM], dtype=tl.uint32)
        u_pk = tl.zeros([SWQ_BM], dtype=tl.uint32)
        for sub in tl.static_range(4):
            k_blk = pid_k4 * 4 + sub
            if k_blk * 128 < I:
                cols = k_blk * 128 + tl.arange(0, 128).to(tl.int64)
                g_bf16 = tl.load(
                    gu_ptr + row_offs[:, None] * (2 * I) + cols[None, :],
                    mask=row_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                )
                u_bf16 = tl.load(
                    gu_ptr + row_offs[:, None] * (2 * I) + I + cols[None, :],
                    mask=row_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                )
                g = g_bf16.to(tl.float32)
                u = u_bf16.to(tl.float32)

                ga = tl.maximum(tl.max(tl.abs(g), axis=1), 1e-12)
                ua = tl.maximum(tl.max(tl.abs(u), axis=1), 1e-12)
                gsr = tl.div_rn(ga, 448.0)
                usr = tl.div_rn(ua, 448.0)
                geb = tl.minimum(
                    tl.maximum((((gsr.to(tl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000) >> 23), 1),
                    254,
                )
                ueb = tl.minimum(
                    tl.maximum((((usr.to(tl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000) >> 23), 1),
                    254,
                )
                ginv = ((254 - geb) << 23).to(tl.float32, bitcast=True)
                uinv = ((254 - ueb) << 23).to(tl.float32, bitcast=True)
                gq = tl.clamp(g * ginv[:, None], -448.0, 448.0).to(tl.float8e4nv)
                uq = tl.clamp(u * uinv[:, None], -448.0, 448.0).to(tl.float8e4nv)
                g_pk = g_pk | (geb.to(tl.uint32) << (sub * 8))
                u_pk = u_pk | (ueb.to(tl.uint32) << (sub * 8))
                tl.store(
                    fc1_u8_ptr + cmp_offs[:, None] * RB_BYTES + cols[None, :],
                    gq.to(tl.uint8, bitcast=True),
                    mask=row_mask[:, None],
                )
                tl.store(
                    fc1_u8_ptr + cmp_offs[:, None] * RB_BYTES + I + cols[None, :],
                    uq.to(tl.uint8, bitcast=True),
                    mask=row_mask[:, None],
                )

                e_val = tl_ex2_noftz(g * neg_log2_e)
                rcp_val = tl_rcp_approx(1.0 + e_val)
                s_bf16 = (g * rcp_val).to(tl.bfloat16).to(tl.float32)
                y = (s_bf16 * u).to(tl.bfloat16).to(tl.float32)
                amax = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-4)
                sc_raw = tl.div_rn(amax, 448.0)
                exp_bits = (sc_raw.to(tl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000
                inv_sc = (0x7F000000 - exp_bits).to(tl.float32, bitcast=True)
                q = tl.clamp(y * inv_sc[:, None], -448.0, 448.0).to(a2_ptr.dtype.element_ty)
                tl.store(
                    a2_ptr + row_offs[:, None] * I + cols[None, :],
                    q,
                    mask=row_mask[:, None],
                )
                eb = ((exp_bits >> 23) & 0xFF).to(tl.uint32)
                packed = packed | (eb << (sub * 8))
        tl.store(
            a2s_ptr + scale_col_base + row_offs,
            packed.to(tl.int32, bitcast=True),
            mask=row_mask,
        )
        s_off_g = 2 * I + pid_k4 * 4
        s_off_u = 2 * I + S_COLS * 4 + pid_k4 * 4
        tl.store(
            (fc1_u8_ptr + cmp_offs * RB_BYTES + s_off_g).to(tl.pointer_type(tl.uint32)),
            g_pk,
            mask=row_mask,
        )
        tl.store(
            (fc1_u8_ptr + cmp_offs * RB_BYTES + s_off_u).to(tl.pointer_type(tl.uint32)),
            u_pk,
            mask=row_mask,
        )
        tile += grid_x


@triton.jit(do_not_specialize=["n_rows"])
def _dequant_fc1_fp8_to_interleaved_bf16_kernel(
    fc1_u8_ptr,
    out_i32_ptr,
    n_rows,
    I: tl.constexpr,
    RB_BYTES: tl.constexpr,
    S_COLS: tl.constexpr,
    DEQ_BM: tl.constexpr,
):
    """Dequantize compact FP8 ``(gate, up)`` rows directly into QuACK pair-interleaved BF16 ``fc1``."""
    pid = tl.program_id(0).to(tl.int64)
    grid_x = tl.num_programs(0).to(tl.int64)
    pid_k4 = tl.program_id(1).to(tl.int64)
    n64 = n_rows + tl.zeros((), dtype=tl.int64)
    r0 = pid * DEQ_BM
    step = grid_x * DEQ_BM
    while r0 < n64:
        rows = r0 + tl.arange(0, DEQ_BM).to(tl.int64)
        rmask = rows < n64
        base_u8 = fc1_u8_ptr + rows * RB_BYTES
        g_pk = tl.load(
            (base_u8 + 2 * I + pid_k4 * 4).to(tl.pointer_type(tl.uint32)),
            mask=rmask,
            other=0,
        )
        u_pk = tl.load(
            (base_u8 + 2 * I + S_COLS * 4 + pid_k4 * 4).to(tl.pointer_type(tl.uint32)),
            mask=rmask,
            other=0,
        )
        for sub in tl.static_range(4):
            k_blk = pid_k4 * 4 + sub
            if k_blk * 128 < I:
                cols = k_blk * 128 + tl.arange(0, 128).to(tl.int64)
                gq = tl.load(
                    base_u8[:, None] + cols[None, :],
                    mask=rmask[:, None],
                    other=0,
                ).to(tl.float8e4nv, bitcast=True).to(tl.float32)
                uq = tl.load(
                    base_u8[:, None] + I + cols[None, :],
                    mask=rmask[:, None],
                    other=0,
                ).to(tl.float8e4nv, bitcast=True).to(tl.float32)
                geb = (g_pk >> (sub * 8)) & 0xFF
                ueb = (u_pk >> (sub * 8)) & 0xFF
                g_sc = (geb << 23).to(tl.float32, bitcast=True)
                u_sc = (ueb << 23).to(tl.float32, bitcast=True)
                g_u32 = (gq * g_sc[:, None]).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
                u_u32 = (uq * u_sc[:, None]).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
                tl.store(
                    out_i32_ptr + rows[:, None] * I + cols[None, :],
                    (g_u32 | (u_u32 << 16)).to(tl.int32, bitcast=True),
                    mask=rmask[:, None],
                )
        r0 += step


@triton.jit(do_not_specialize=["tok_offset", "m_shared_total", "max_routed_rows"])
def _ep_stream_combine_k10_ep_tree_wave_kernel(
    routed_ptr,
    w_ptr,
    ids_ptr,
    inv_perm_ptr,
    shared_leaves_ptr,
    out_ptr,
    tok_offset,
    m_shared_total,
    H: tl.constexpr,
    E_total: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNMASKED_H: tl.constexpr,
    VIRTUAL_EP: tl.constexpr = 4,
    max_routed_rows=-1,
):
    """Zero-copy wave combine for [VIRTUAL_EP, M_total, H] shared_leaves (0-ULP vs contiguous)."""
    token = tl.program_id(0).to(tl.int64)
    base = token * 10
    tok_off64 = tok_offset + tl.zeros((), dtype=tl.int64)
    eff_routed = tl.where(
        max_routed_rows >= 0,
        max_routed_rows + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )

    e0 = tl.load(ids_ptr + base + 0)
    e4 = tl.load(ids_ptr + base + 4)
    e1 = tl.load(ids_ptr + base + 1)
    e5 = tl.load(ids_ptr + base + 5)
    e2 = tl.load(ids_ptr + base + 2)
    e6 = tl.load(ids_ptr + base + 6)
    e3 = tl.load(ids_ptr + base + 3)
    e7 = tl.load(ids_ptr + base + 7)
    e8 = tl.load(ids_ptr + base + 8)
    e9 = tl.load(ids_ptr + base + 9)

    i0 = tl.load(inv_perm_ptr + base + 0).to(tl.int64)
    i4 = tl.load(inv_perm_ptr + base + 4).to(tl.int64)
    i1 = tl.load(inv_perm_ptr + base + 1).to(tl.int64)
    i5 = tl.load(inv_perm_ptr + base + 5).to(tl.int64)
    i2 = tl.load(inv_perm_ptr + base + 2).to(tl.int64)
    i6 = tl.load(inv_perm_ptr + base + 6).to(tl.int64)
    i3 = tl.load(inv_perm_ptr + base + 3).to(tl.int64)
    i7 = tl.load(inv_perm_ptr + base + 7).to(tl.int64)
    i8 = tl.load(inv_perm_ptr + base + 8).to(tl.int64)
    i9 = tl.load(inv_perm_ptr + base + 9).to(tl.int64)

    tl.device_assert(
        (((e0 >= 0) & (e0 < E_total)) | (e0 == -1))
        & (((e1 >= 0) & (e1 < E_total)) | (e1 == -1))
        & (((e2 >= 0) & (e2 < E_total)) | (e2 == -1))
        & (((e3 >= 0) & (e3 < E_total)) | (e3 == -1))
        & (((e4 >= 0) & (e4 < E_total)) | (e4 == -1))
        & (((e5 >= 0) & (e5 < E_total)) | (e5 == -1))
        & (((e6 >= 0) & (e6 < E_total)) | (e6 == -1))
        & (((e7 >= 0) & (e7 < E_total)) | (e7 == -1))
        & (((e8 >= 0) & (e8 < E_total)) | (e8 == -1))
        & (((e9 >= 0) & (e9 < E_total)) | (e9 == -1)),
        "ep_stream_combine_k10_ep_tree_wave: expert id out of bounds",
    )
    tl.device_assert(
        (((i0 >= 0) & (i0 < eff_routed)) | (i0 == -1))
        & (((i1 >= 0) & (i1 < eff_routed)) | (i1 == -1))
        & (((i2 >= 0) & (i2 < eff_routed)) | (i2 == -1))
        & (((i3 >= 0) & (i3 < eff_routed)) | (i3 == -1))
        & (((i4 >= 0) & (i4 < eff_routed)) | (i4 == -1))
        & (((i5 >= 0) & (i5 < eff_routed)) | (i5 == -1))
        & (((i6 >= 0) & (i6 < eff_routed)) | (i6 == -1))
        & (((i7 >= 0) & (i7 < eff_routed)) | (i7 == -1))
        & (((i8 >= 0) & (i8 < eff_routed)) | (i8 == -1))
        & (((i9 >= 0) & (i9 < eff_routed)) | (i9 == -1)),
        "ep_stream_combine_k10_ep_tree_wave: inv_perm out of bounds",
    )

    vld0 = (e0 >= 0) & (e0 < E_total) & (i0 >= 0) & (i0 < eff_routed)
    vld4 = (e4 >= 0) & (e4 < E_total) & (i4 >= 0) & (i4 < eff_routed)
    vld1 = (e1 >= 0) & (e1 < E_total) & (i1 >= 0) & (i1 < eff_routed)
    vld5 = (e5 >= 0) & (e5 < E_total) & (i5 >= 0) & (i5 < eff_routed)
    vld2 = (e2 >= 0) & (e2 < E_total) & (i2 >= 0) & (i2 < eff_routed)
    vld6 = (e6 >= 0) & (e6 < E_total) & (i6 >= 0) & (i6 < eff_routed)
    vld3 = (e3 >= 0) & (e3 < E_total) & (i3 >= 0) & (i3 < eff_routed)
    vld7 = (e7 >= 0) & (e7 < E_total) & (i7 >= 0) & (i7 < eff_routed)
    vld8 = (e8 >= 0) & (e8 < E_total) & (i8 >= 0) & (i8 < eff_routed)
    vld9 = (e9 >= 0) & (e9 < E_total) & (i9 >= 0) & (i9 < eff_routed)

    experts_per_leaf = E_total // VIRTUAL_EP
    o0 = _ep_leaf_bucket(e0, vld0, experts_per_leaf)
    o4 = _ep_leaf_bucket(e4, vld4, experts_per_leaf)
    o1 = _ep_leaf_bucket(e1, vld1, experts_per_leaf)
    o5 = _ep_leaf_bucket(e5, vld5, experts_per_leaf)
    o2 = _ep_leaf_bucket(e2, vld2, experts_per_leaf)
    o6 = _ep_leaf_bucket(e6, vld6, experts_per_leaf)
    o3 = _ep_leaf_bucket(e3, vld3, experts_per_leaf)
    o7 = _ep_leaf_bucket(e7, vld7, experts_per_leaf)
    o8 = _ep_leaf_bucket(e8, vld8, experts_per_leaf)
    o9 = _ep_leaf_bucket(e9, vld9, experts_per_leaf)

    r0 = tl.where(vld0, i0, 0) * H
    r4 = tl.where(vld4, i4, 0) * H
    r1 = tl.where(vld1, i1, 0) * H
    r5 = tl.where(vld5, i5, 0) * H
    r2 = tl.where(vld2, i2, 0) * H
    r6 = tl.where(vld6, i6, 0) * H
    r3 = tl.where(vld3, i3, 0) * H
    r7 = tl.where(vld7, i7, 0) * H
    r8 = tl.where(vld8, i8, 0) * H
    r9 = tl.where(vld9, i9, 0) * H

    w0 = tl.load(w_ptr + base + 0).to(tl.float32)
    w4 = tl.load(w_ptr + base + 4).to(tl.float32)
    w1 = tl.load(w_ptr + base + 1).to(tl.float32)
    w5 = tl.load(w_ptr + base + 5).to(tl.float32)
    w2 = tl.load(w_ptr + base + 2).to(tl.float32)
    w6 = tl.load(w_ptr + base + 6).to(tl.float32)
    w3 = tl.load(w_ptr + base + 3).to(tl.float32)
    w7 = tl.load(w_ptr + base + 7).to(tl.float32)
    w8 = tl.load(w_ptr + base + 8).to(tl.float32)
    w9 = tl.load(w_ptr + base + 9).to(tl.float32)

    same_04 = (o0 == o4) & (o0 >= 0)
    same_15 = (o1 == o5) & (o1 >= 0)
    same_26 = (o2 == o6) & (o2 >= 0)
    same_37 = (o3 == o7) & (o3 >= 0)
    same_89 = (o8 == o9) & (o8 >= 0)
    a_own = o2
    b_own = tl.where(same_26, -1, o6)

    for h_tile in range(triton.cdiv(H, BLOCK_H)):
        col = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
        col64 = col.to(tl.int64)
        out_off = token * H + col64
        shared_off = (tok_off64 + token) * H + col64
        mask = col < H
        if UNMASKED_H:
            x0 = tl.load(routed_ptr + r0 + col64, mask=o0 >= 0, other=0.0)
            x4 = tl.load(routed_ptr + r4 + col64, mask=o4 >= 0, other=0.0)
            x1 = tl.load(routed_ptr + r1 + col64, mask=o1 >= 0, other=0.0)
            x5 = tl.load(routed_ptr + r5 + col64, mask=o5 >= 0, other=0.0)
            x2 = tl.load(routed_ptr + r2 + col64, mask=o2 >= 0, other=0.0)
            x6 = tl.load(routed_ptr + r6 + col64, mask=o6 >= 0, other=0.0)
            x3 = tl.load(routed_ptr + r3 + col64, mask=o3 >= 0, other=0.0)
            x7 = tl.load(routed_ptr + r7 + col64, mask=o7 >= 0, other=0.0)
            x8 = tl.load(routed_ptr + r8 + col64, mask=o8 >= 0, other=0.0)
            x9 = tl.load(routed_ptr + r9 + col64, mask=o9 >= 0, other=0.0)
        else:
            x0 = tl.load(routed_ptr + r0 + col64, mask=mask & (o0 >= 0), other=0.0)
            x4 = tl.load(routed_ptr + r4 + col64, mask=mask & (o4 >= 0), other=0.0)
            x1 = tl.load(routed_ptr + r1 + col64, mask=mask & (o1 >= 0), other=0.0)
            x5 = tl.load(routed_ptr + r5 + col64, mask=mask & (o5 >= 0), other=0.0)
            x2 = tl.load(routed_ptr + r2 + col64, mask=mask & (o2 >= 0), other=0.0)
            x6 = tl.load(routed_ptr + r6 + col64, mask=mask & (o6 >= 0), other=0.0)
            x3 = tl.load(routed_ptr + r3 + col64, mask=mask & (o3 >= 0), other=0.0)
            x7 = tl.load(routed_ptr + r7 + col64, mask=mask & (o7 >= 0), other=0.0)
            x8 = tl.load(routed_ptr + r8 + col64, mask=mask & (o8 >= 0), other=0.0)
            x9 = tl.load(routed_ptr + r9 + col64, mask=mask & (o9 >= 0), other=0.0)
        res = _ep_tree_k10_compact_reduce(
            x0, x4, x1, x5, x2, x6, x3, x7, x8, x9,
            w0, w4, w1, w5, w2, w6, w3, w7, w8, w9,
            o0, o4, o1, o5, o2, o6, o3, o7, o8, o9,
            same_04, same_15, same_26, same_37, same_89, a_own, b_own,
            shared_leaves_ptr, shared_off, mask, m_shared_total, H, BLOCK_H, True, UNMASKED_H,
            VIRTUAL_EP=VIRTUAL_EP,
        )
        if UNMASKED_H:
            tl.store(out_ptr + out_off, res.to(out_ptr.dtype.element_ty))
        else:
            tl.store(out_ptr + out_off, res.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _ep_broadcast_shared_grad_kernel(
    src_ptr,
    dst_ptr,
    m_tokens,
    H: tl.constexpr,
    LEAVES: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNMASKED_H: tl.constexpr,
):
    """Vectorized 64-bit broadcast ``[M, H] -> [LEAVES, M, H]`` (5.8x faster than expand().contiguous())."""
    tok = tl.program_id(0).to(tl.int64)
    h_pid = tl.program_id(1).to(tl.int64)
    cols = h_pid * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    if UNMASKED_H:
        vals = tl.load(src_ptr + tok * H + cols)
    else:
        mask = cols < H
        vals = tl.load(src_ptr + tok * H + cols, mask=mask, other=0.0)
    m64 = m_tokens + tl.zeros((), dtype=tl.int64)
    stride_l = m64 * H
    base = tok * H + cols
    for leaf in tl.static_range(LEAVES):
        if UNMASKED_H:
            tl.store(dst_ptr + leaf * stride_l + base, vals)
        else:
            tl.store(dst_ptr + leaf * stride_l + base, vals, mask=cols < H)


def _broadcast_shared_grad(
    grad_output: torch.Tensor,
    leaves: int,
    m_local: int,
    hidden: int,
) -> torch.Tensor:
    g2d = grad_output.reshape(m_local, hidden)
    if m_local == 0:
        return torch.empty((leaves, 0, hidden), dtype=g2d.dtype, device=g2d.device)
    if g2d.is_cuda and leaves in (4, 8):
        if not g2d.is_contiguous():
            g2d = g2d.contiguous()
        out = torch.empty((leaves, m_local, hidden), dtype=g2d.dtype, device=g2d.device)
        block_h = 512 if hidden % 512 == 0 else min(512, max(16, triton.next_power_of_2(hidden)))
        _ep_broadcast_shared_grad_kernel[(m_local, triton.cdiv(hidden, block_h))](
            g2d,
            out,
            m_local,
            H=hidden,
            LEAVES=leaves,
            BLOCK_H=block_h,
            UNMASKED_H=(hidden % block_h == 0),
            num_warps=8 if (hidden % 512 == 0 and m_local >= 32768) else 4,
        )
        return out
    return g2d.unsqueeze(0).expand(leaves, -1, -1).contiguous()


@triton.jit(do_not_specialize=["max_routed_rows"])
def _wcomb_k10_multi_leaf_kernel(
    routed_ptr,
    w_ptr,
    ids_ptr,
    inv_perm_ptr,
    out_ptr,
    H: tl.constexpr,
    E_node: tl.constexpr,
    NUM_LEAVES: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNMASKED_H: tl.constexpr = False,
    max_routed_rows=-1,
):
    """Pre-reduce slots into [M, NUM_LEAVES, H] BF16 leaves with exact 0-ULP FP32 order."""
    token = tl.program_id(0).to(tl.int64)
    base = token * 10
    experts_per_leaf = E_node // NUM_LEAVES
    eff_routed = tl.where(
        max_routed_rows >= 0,
        max_routed_rows + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )

    e0 = tl.load(ids_ptr + base + 0)
    e4 = tl.load(ids_ptr + base + 4)
    e1 = tl.load(ids_ptr + base + 1)
    e5 = tl.load(ids_ptr + base + 5)
    e2 = tl.load(ids_ptr + base + 2)
    e6 = tl.load(ids_ptr + base + 6)
    e3 = tl.load(ids_ptr + base + 3)
    e7 = tl.load(ids_ptr + base + 7)
    e8 = tl.load(ids_ptr + base + 8)
    e9 = tl.load(ids_ptr + base + 9)

    i0 = tl.load(inv_perm_ptr + base + 0).to(tl.int64)
    i4 = tl.load(inv_perm_ptr + base + 4).to(tl.int64)
    i1 = tl.load(inv_perm_ptr + base + 1).to(tl.int64)
    i5 = tl.load(inv_perm_ptr + base + 5).to(tl.int64)
    i2 = tl.load(inv_perm_ptr + base + 2).to(tl.int64)
    i6 = tl.load(inv_perm_ptr + base + 6).to(tl.int64)
    i3 = tl.load(inv_perm_ptr + base + 3).to(tl.int64)
    i7 = tl.load(inv_perm_ptr + base + 7).to(tl.int64)
    i8 = tl.load(inv_perm_ptr + base + 8).to(tl.int64)
    i9 = tl.load(inv_perm_ptr + base + 9).to(tl.int64)

    tl.device_assert(
        (((e0 >= 0) & (e0 < E_node)) | (e0 == -1))
        & (((e1 >= 0) & (e1 < E_node)) | (e1 == -1))
        & (((e2 >= 0) & (e2 < E_node)) | (e2 == -1))
        & (((e3 >= 0) & (e3 < E_node)) | (e3 == -1))
        & (((e4 >= 0) & (e4 < E_node)) | (e4 == -1))
        & (((e5 >= 0) & (e5 < E_node)) | (e5 == -1))
        & (((e6 >= 0) & (e6 < E_node)) | (e6 == -1))
        & (((e7 >= 0) & (e7 < E_node)) | (e7 == -1))
        & (((e8 >= 0) & (e8 < E_node)) | (e8 == -1))
        & (((e9 >= 0) & (e9 < E_node)) | (e9 == -1)),
        "wcomb_k10_multi_leaf: expert id out of bounds",
    )
    tl.device_assert(
        (((i0 >= 0) & (i0 < eff_routed)) | (i0 == -1))
        & (((i1 >= 0) & (i1 < eff_routed)) | (i1 == -1))
        & (((i2 >= 0) & (i2 < eff_routed)) | (i2 == -1))
        & (((i3 >= 0) & (i3 < eff_routed)) | (i3 == -1))
        & (((i4 >= 0) & (i4 < eff_routed)) | (i4 == -1))
        & (((i5 >= 0) & (i5 < eff_routed)) | (i5 == -1))
        & (((i6 >= 0) & (i6 < eff_routed)) | (i6 == -1))
        & (((i7 >= 0) & (i7 < eff_routed)) | (i7 == -1))
        & (((i8 >= 0) & (i8 < eff_routed)) | (i8 == -1))
        & (((i9 >= 0) & (i9 < eff_routed)) | (i9 == -1)),
        "wcomb_k10_multi_leaf: inv_perm out of bounds",
    )

    vld0 = (e0 >= 0) & (e0 < E_node) & (i0 >= 0) & (i0 < eff_routed)
    vld4 = (e4 >= 0) & (e4 < E_node) & (i4 >= 0) & (i4 < eff_routed)
    vld1 = (e1 >= 0) & (e1 < E_node) & (i1 >= 0) & (i1 < eff_routed)
    vld5 = (e5 >= 0) & (e5 < E_node) & (i5 >= 0) & (i5 < eff_routed)
    vld2 = (e2 >= 0) & (e2 < E_node) & (i2 >= 0) & (i2 < eff_routed)
    vld6 = (e6 >= 0) & (e6 < E_node) & (i6 >= 0) & (i6 < eff_routed)
    vld3 = (e3 >= 0) & (e3 < E_node) & (i3 >= 0) & (i3 < eff_routed)
    vld7 = (e7 >= 0) & (e7 < E_node) & (i7 >= 0) & (i7 < eff_routed)
    vld8 = (e8 >= 0) & (e8 < E_node) & (i8 >= 0) & (i8 < eff_routed)
    vld9 = (e9 >= 0) & (e9 < E_node) & (i9 >= 0) & (i9 < eff_routed)

    o0 = _ep_leaf_bucket(e0, vld0, experts_per_leaf)
    o4 = _ep_leaf_bucket(e4, vld4, experts_per_leaf)
    o1 = _ep_leaf_bucket(e1, vld1, experts_per_leaf)
    o5 = _ep_leaf_bucket(e5, vld5, experts_per_leaf)
    o2 = _ep_leaf_bucket(e2, vld2, experts_per_leaf)
    o6 = _ep_leaf_bucket(e6, vld6, experts_per_leaf)
    o3 = _ep_leaf_bucket(e3, vld3, experts_per_leaf)
    o7 = _ep_leaf_bucket(e7, vld7, experts_per_leaf)
    o8 = _ep_leaf_bucket(e8, vld8, experts_per_leaf)
    o9 = _ep_leaf_bucket(e9, vld9, experts_per_leaf)

    r0 = tl.where(vld0, i0, 0) * H
    r4 = tl.where(vld4, i4, 0) * H
    r1 = tl.where(vld1, i1, 0) * H
    r5 = tl.where(vld5, i5, 0) * H
    r2 = tl.where(vld2, i2, 0) * H
    r6 = tl.where(vld6, i6, 0) * H
    r3 = tl.where(vld3, i3, 0) * H
    r7 = tl.where(vld7, i7, 0) * H
    r8 = tl.where(vld8, i8, 0) * H
    r9 = tl.where(vld9, i9, 0) * H

    w0 = tl.load(w_ptr + base + 0).to(tl.float32)
    w4 = tl.load(w_ptr + base + 4).to(tl.float32)
    w1 = tl.load(w_ptr + base + 1).to(tl.float32)
    w5 = tl.load(w_ptr + base + 5).to(tl.float32)
    w2 = tl.load(w_ptr + base + 2).to(tl.float32)
    w6 = tl.load(w_ptr + base + 6).to(tl.float32)
    w3 = tl.load(w_ptr + base + 3).to(tl.float32)
    w7 = tl.load(w_ptr + base + 7).to(tl.float32)
    w8 = tl.load(w_ptr + base + 8).to(tl.float32)
    w9 = tl.load(w_ptr + base + 9).to(tl.float32)

    for h_tile in range(triton.cdiv(H, BLOCK_H)):
        col = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
        col64 = col.to(tl.int64)
        mask = col < H
        if UNMASKED_H:
            x0 = tl.load(routed_ptr + r0 + col64, mask=o0 >= 0, other=0.0).to(tl.float32) * w0
            x4 = tl.load(routed_ptr + r4 + col64, mask=o4 >= 0, other=0.0).to(tl.float32) * w4
            x1 = tl.load(routed_ptr + r1 + col64, mask=o1 >= 0, other=0.0).to(tl.float32) * w1
            x5 = tl.load(routed_ptr + r5 + col64, mask=o5 >= 0, other=0.0).to(tl.float32) * w5
            x2 = tl.load(routed_ptr + r2 + col64, mask=o2 >= 0, other=0.0).to(tl.float32) * w2
            x6 = tl.load(routed_ptr + r6 + col64, mask=o6 >= 0, other=0.0).to(tl.float32) * w6
            x3 = tl.load(routed_ptr + r3 + col64, mask=o3 >= 0, other=0.0).to(tl.float32) * w3
            x7 = tl.load(routed_ptr + r7 + col64, mask=o7 >= 0, other=0.0).to(tl.float32) * w7
            x8 = tl.load(routed_ptr + r8 + col64, mask=o8 >= 0, other=0.0).to(tl.float32) * w8
            x9 = tl.load(routed_ptr + r9 + col64, mask=o9 >= 0, other=0.0).to(tl.float32) * w9
        else:
            x0 = tl.load(routed_ptr + r0 + col64, mask=mask & (o0 >= 0), other=0.0).to(tl.float32) * w0
            x4 = tl.load(routed_ptr + r4 + col64, mask=mask & (o4 >= 0), other=0.0).to(tl.float32) * w4
            x1 = tl.load(routed_ptr + r1 + col64, mask=mask & (o1 >= 0), other=0.0).to(tl.float32) * w1
            x5 = tl.load(routed_ptr + r5 + col64, mask=mask & (o5 >= 0), other=0.0).to(tl.float32) * w5
            x2 = tl.load(routed_ptr + r2 + col64, mask=mask & (o2 >= 0), other=0.0).to(tl.float32) * w2
            x6 = tl.load(routed_ptr + r6 + col64, mask=mask & (o6 >= 0), other=0.0).to(tl.float32) * w6
            x3 = tl.load(routed_ptr + r3 + col64, mask=mask & (o3 >= 0), other=0.0).to(tl.float32) * w3
            x7 = tl.load(routed_ptr + r7 + col64, mask=mask & (o7 >= 0), other=0.0).to(tl.float32) * w7
            x8 = tl.load(routed_ptr + r8 + col64, mask=mask & (o8 >= 0), other=0.0).to(tl.float32) * w8
            x9 = tl.load(routed_ptr + r9 + col64, mask=mask & (o9 >= 0), other=0.0).to(tl.float32) * w9

        for leaf in tl.static_range(NUM_LEAVES):
            m0 = tl.where(o0 == leaf, x0, 0.0)
            m4 = tl.where(o4 == leaf, x4, 0.0)
            m1 = tl.where(o1 == leaf, x1, 0.0)
            m5 = tl.where(o5 == leaf, x5, 0.0)
            m2 = tl.where(o2 == leaf, x2, 0.0)
            m6 = tl.where(o6 == leaf, x6, 0.0)
            m3 = tl.where(o3 == leaf, x3, 0.0)
            m7 = tl.where(o7 == leaf, x7, 0.0)
            m8 = tl.where(o8 == leaf, x8, 0.0)
            m9 = tl.where(o9 == leaf, x9, 0.0)
            s_val = (((m0 + m4) + (m1 + m5)) + ((m2 + m6) + (m3 + m7))) + (m8 + m9)
            s_bf16 = tl.where(s_val == 0, 0.0, s_val).to(tl.bfloat16)
            out_off = (token * NUM_LEAVES + leaf) * H + col64
            if UNMASKED_H:
                tl.store(out_ptr + out_off, s_bf16)
            else:
                tl.store(out_ptr + out_off, s_bf16, mask=mask)


@triton.jit(do_not_specialize=["max_src_rows", "max_dst_rows"])
def _ep_scatter_raw_slots_kernel(
    y_src_ptr,
    inv_perm_ptr,
    slot_dest_ptr,
    out_ptr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNMASKED_H: tl.constexpr = False,
    max_src_rows=-1,
    max_dst_rows=-1,
):
    pid = tl.program_id(0).to(tl.int64)
    eff_dst = tl.where(
        max_dst_rows >= 0,
        max_dst_rows + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )
    dst_idx = tl.load(slot_dest_ptr + pid).to(tl.int64)
    dst_valid = (dst_idx >= 0) & (dst_idx < eff_dst)
    tl.device_assert(
        dst_valid | (dst_idx == -1),
        "ep_scatter_raw_slots: slot_dest out of bounds",
    )
    if not dst_valid:
        return
    eff_src = tl.where(
        max_src_rows >= 0,
        max_src_rows + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )
    src_idx = tl.load(inv_perm_ptr + pid).to(tl.int64)
    src_valid = (src_idx >= 0) & (src_idx < eff_src)
    tl.device_assert(
        src_valid | (src_idx == -1),
        "ep_scatter_raw_slots: inv_perm out of bounds",
    )
    if not src_valid:
        return
    src_base = src_idx * H
    dst_base = dst_idx * H
    for h_tile in range(triton.cdiv(H, BLOCK_H)):
        col = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
        col64 = col.to(tl.int64)
        if UNMASKED_H:
            v = tl.load(y_src_ptr + src_base + col64)
            tl.store(out_ptr + dst_base + col64, v)
        else:
            mask = col < H
            v = tl.load(y_src_ptr + src_base + col64, mask=mask, other=0.0)
            tl.store(out_ptr + dst_base + col64, v, mask=mask)


@triton.jit
def _ep_expand_x_uniq_for_fallback_kernel(
    x_uniq_ptr,
    recv_meta_i32_ptr,
    recv_meta_f32_ptr,
    recv_totals_ptr,
    recv_slot_starts_ptr,
    recv_tok_starts_ptr,
    x_exp_ptr,
    eids_exp_ptr,
    w_exp_ptr,
    n_slot_buf,
    H: tl.constexpr,
    EP_SIZE: tl.constexpr,
    EP_POW2: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
):
    slot = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    if slot >= n_slot_buf:
        return
    n_recv_slot = tl.load(recv_totals_ptr + 1).to(tl.int64)
    if slot >= n_recv_slot:
        if pid_h == 0:
            tl.store(eids_exp_ptr + slot, -1)
        return
    p_offs = tl.arange(0, EP_POW2).to(tl.int64)
    p_mask = p_offs < EP_SIZE
    r_slot_starts = tl.load(recv_slot_starts_ptr + p_offs, mask=p_mask, other=0).to(tl.int64)
    r_tok_starts = tl.load(recv_tok_starts_ptr + p_offs, mask=p_mask, other=0).to(tl.int64)
    src = tl.sum(tl.where(p_mask & (r_slot_starts <= slot), 1, 0), axis=0) - 1
    tok_base = tl.sum(tl.where(p_offs == src, r_tok_starts, 0), axis=0)
    tok_rel = tl.load(recv_meta_i32_ptr + slot * 4 + 1).to(tl.int64)
    u = tok_base + tok_rel
    cols = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    mask = cols < H
    vals = tl.load(x_uniq_ptr + u * H + cols, mask=mask, other=0.0)
    tl.store(x_exp_ptr + slot * H + cols, vals, mask=mask)
    if pid_h == 0:
        tl.store(eids_exp_ptr + slot, tl.load(recv_meta_i32_ptr + slot * 4 + 0))
        if HAS_WEIGHT:
            tl.store(w_exp_ptr + slot, tl.load(recv_meta_f32_ptr + slot * 4 + 2))


@triton.jit(do_not_specialize=["max_sorted_rows"])
def _ep_reduce_dedup_dx_kernel(
    sorted_dx_ptr,
    inverse_ptr,
    tok_bounds_ptr,
    recv_totals_ptr,
    dx_uniq_ptr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNMASKED_H: tl.constexpr,
    max_sorted_rows=-1,
):
    u = tl.program_id(0).to(tl.int64)
    n_recv_tok = tl.load(recv_totals_ptr + 0).to(tl.int64)
    if u >= n_recv_tok:
        return
    s_start = tl.load(tok_bounds_ptr + u * 2 + 0).to(tl.int64)
    s_end = tl.load(tok_bounds_ptr + u * 2 + 1).to(tl.int64)
    eff_sorted = tl.where(
        max_sorted_rows >= 0,
        max_sorted_rows + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )

    for h_tile in range(triton.cdiv(H, BLOCK_H)):
        col = (h_tile * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
        mask = col < H
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for s in range(s_start, s_end):
            inv_row = tl.load(inverse_ptr + s).to(tl.int64)
            inv_valid = (inv_row >= 0) & (inv_row < eff_sorted)
            tl.device_assert(
                inv_valid | (inv_row == -1),
                "ep_reduce_dedup_dx: inverse index out of bounds",
            )
            if inv_valid:
                if UNMASKED_H:
                    v = tl.load(sorted_dx_ptr + inv_row * H + col).to(tl.float32)
                else:
                    v = tl.load(sorted_dx_ptr + inv_row * H + col, mask=mask, other=0.0).to(tl.float32)
                acc += v
        acc = tl.where(acc == 0, 0.0, acc)
        if UNMASKED_H:
            tl.store(dx_uniq_ptr + u * H + col, acc.to(dx_uniq_ptr.dtype.element_ty))
        else:
            tl.store(dx_uniq_ptr + u * H + col, acc.to(dx_uniq_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["max_dx_rows"])
def _ep_combine_home_dx_dedup_kernel(
    dx_tok_back_ptr,
    tok_inv_perm_ptr,
    dx_out_ptr,
    H: tl.constexpr,
    EP_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNMASKED_H: tl.constexpr,
    max_dx_rows=-1,
):
    tok = tl.program_id(0).to(tl.int64)
    base = tok * EP_SIZE
    eff_dx = tl.where(
        max_dx_rows >= 0,
        max_dx_rows + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )
    for h_tile in range(triton.cdiv(H, BLOCK_H)):
        col = (h_tile * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
        mask = col < H
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for d in tl.static_range(EP_SIZE):
            idx = tl.load(tok_inv_perm_ptr + base + d).to(tl.int64)
            idx_valid = (idx >= 0) & (idx < eff_dx)
            tl.device_assert(
                idx_valid | (idx == -1),
                "ep_combine_home_dx_dedup: tok_inv_perm out of bounds",
            )
            if idx_valid:
                if UNMASKED_H:
                    v = tl.load(dx_tok_back_ptr + idx * H + col).to(tl.float32)
                else:
                    v = tl.load(dx_tok_back_ptr + idx * H + col, mask=mask, other=0.0).to(tl.float32)
                acc += v
        acc = tl.where(acc == 0, 0.0, acc)
        if UNMASKED_H:
            tl.store(dx_out_ptr + tok * H + col, acc.to(dx_out_ptr.dtype.element_ty))
        else:
            tl.store(dx_out_ptr + tok * H + col, acc.to(dx_out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _fp8_ep_quant_pack_dx_active_kernel(
    dx_ptr,
    recv_totals_ptr,
    out_i8_ptr,
    out_bf16_ptr,
    H: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    ROW_BF16: tl.constexpr,
    BLOCK_M: tl.constexpr,
    N_BLK64: tl.constexpr = 8,
):
    """Quantize active reduced ``dx_uniq`` rows (1x64 symmetric INT8 + BF16 scale) into 32B-aligned 1B/elem rows."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k8 = tl.program_id(1).to(tl.int64)
    n_recv_tok = tl.load(recv_totals_ptr + 0).to(tl.int64)
    row_start = pid_m * BLOCK_M
    if row_start >= n_recv_tok:
        return
    m_offs = row_start + tl.arange(0, BLOCK_M).to(tl.int64)
    m_mask = m_offs < n_recv_tok
    h64 = H + tl.zeros((), dtype=tl.int64)
    rb64 = ROW_BYTES + tl.zeros((), dtype=tl.int64)
    rbf64 = ROW_BF16 + tl.zeros((), dtype=tl.int64)
    s_base = h64 >> 1
    k_blk0 = pid_k8 * N_BLK64
    if (pid_k8 + 1) * (N_BLK64 * 64) <= H:
        c8 = tl.arange(0, N_BLK64).to(tl.int64)
        c64 = tl.arange(0, 64).to(tl.int64)
        cols_3d = (k_blk0 + c8[:, None]) * 64 + c64[None, :]  # [N_BLK64, 64]
        vals = tl.load(
            dx_ptr + m_offs[:, None, None] * h64 + cols_3d[None, :, :],
            mask=m_mask[:, None, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        pos_inf = tl.full([BLOCK_M, N_BLK64], 0x7F800000, dtype=tl.int32).to(tl.float32, bitcast=True)
        qnan = tl.full([BLOCK_M, N_BLK64], 0x7FC00000, dtype=tl.int32).to(tl.float32, bitcast=True)
        has_nan = tl.sum((vals != vals).to(tl.int32), axis=2) > 0
        amax = tl.max(tl.abs(vals), axis=2)
        raw_bf16 = (amax * (1.0 / 127.0)).to(tl.bfloat16)
        raw_f32 = raw_bf16.to(tl.float32)
        is_inf = (amax == pos_inf) | (raw_f32 == pos_inf)
        is_finite = (~has_nan) & (~is_inf)
        valid = is_finite & (raw_f32 > 1e-35)
        safe_scale = tl.where(valid, raw_f32, 1.0)
        inv_scale = tl.where(valid, 1.0 / safe_scale, 0.0)
        scale_f32 = tl.where(
            has_nan,
            qnan,
            tl.where(is_inf, pos_inf, tl.where(valid, raw_f32, 0.0)),
        )
        scale_bf16 = scale_f32.to(tl.bfloat16)
        safe_vals = tl.where(valid[:, :, None], vals, 0.0)
        q_finite = tl.clamp(
            tl.extra.cuda.libdevice.rint(safe_vals * inv_scale[:, :, None]),
            -127.0,
            127.0,
        ).to(tl.int8)
        q_nonfinite = tl.where(vals < 0.0, -1, 1).to(tl.int8)
        q_vals = tl.where(is_finite[:, :, None], q_finite, q_nonfinite)
        tl.store(
            out_i8_ptr + m_offs[:, None, None] * rb64 + cols_3d[None, :, :],
            q_vals,
            mask=m_mask[:, None, None],
            eviction_policy="evict_first",
        )
        tl.store(
            out_bf16_ptr + m_offs[:, None] * rbf64 + s_base + (k_blk0 + c8[None, :]),
            scale_bf16,
            mask=m_mask[:, None],
            eviction_policy="evict_first",
        )
    else:
        for sub in tl.static_range(N_BLK64):
            k_blk = k_blk0 + sub
            if k_blk * 64 < H:
                cols = k_blk * 64 + tl.arange(0, 64).to(tl.int64)
                vals = tl.load(
                    dx_ptr + m_offs[:, None] * h64 + cols[None, :],
                    mask=m_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                pos_inf = tl.full([BLOCK_M], 0x7F800000, dtype=tl.int32).to(tl.float32, bitcast=True)
                qnan = tl.full([BLOCK_M], 0x7FC00000, dtype=tl.int32).to(tl.float32, bitcast=True)
                has_nan = tl.sum((vals != vals).to(tl.int32), axis=1) > 0
                amax = tl.max(tl.abs(vals), axis=1)
                raw_bf16 = (amax * (1.0 / 127.0)).to(tl.bfloat16)
                raw_f32 = raw_bf16.to(tl.float32)
                is_inf = (amax == pos_inf) | (raw_f32 == pos_inf)
                is_finite = (~has_nan) & (~is_inf)
                valid = is_finite & (raw_f32 > 1e-35)
                safe_scale = tl.where(valid, raw_f32, 1.0)
                inv_scale = tl.where(valid, 1.0 / safe_scale, 0.0)
                # Normal finite blocks keep exact 1x64 INT8 + BF16 scale; subnormal/zero finite blocks
                # map cleanly to 0; non-finite blocks propagate NaN / signed +-Inf without 0*Inf->NaN
                # or silently zeroing a genuine non-finite gradient.
                scale_f32 = tl.where(
                    has_nan,
                    qnan,
                    tl.where(is_inf, pos_inf, tl.where(valid, raw_f32, 0.0)),
                )
                scale_bf16 = scale_f32.to(tl.bfloat16)
                safe_vals = tl.where(valid[:, None], vals, 0.0)
                q_finite = tl.clamp(
                    tl.extra.cuda.libdevice.rint(safe_vals * inv_scale[:, None]),
                    -127.0,
                    127.0,
                ).to(tl.int8)
                q_nonfinite = tl.where(vals < 0.0, -1, 1).to(tl.int8)
                q_vals = tl.where(is_finite[:, None], q_finite, q_nonfinite)
                tl.store(
                    out_i8_ptr + m_offs[:, None] * rb64 + cols[None, :],
                    q_vals,
                    mask=m_mask[:, None],
                )
                tl.store(
                    out_bf16_ptr + m_offs * rbf64 + s_base + k_blk,
                    scale_bf16,
                    mask=m_mask,
                )


@triton.jit(do_not_specialize=["max_dx_rows"])
def _ep_combine_home_dx_dedup_fp8_kernel(
    dx_i8_ptr,
    dx_bf16_ptr,
    tok_inv_perm_ptr,
    dx_out_ptr,
    H: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    ROW_BF16: tl.constexpr,
    EP_SIZE: tl.constexpr,
    max_dx_rows=-1,
    N_BLK64: tl.constexpr = 8,
):
    """Fuse 1x64 symmetric INT8 + BF16-scale dequant + FP32 sum across EP ranks -> BF16 ``dx_out``."""
    tok = tl.program_id(0).to(tl.int64)
    pid_k8 = tl.program_id(1).to(tl.int64)
    h64 = H + tl.zeros((), dtype=tl.int64)
    rb64 = ROW_BYTES + tl.zeros((), dtype=tl.int64)
    rbf64 = ROW_BF16 + tl.zeros((), dtype=tl.int64)
    eff_dx = tl.where(
        max_dx_rows >= 0,
        max_dx_rows + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )
    s_base = h64 >> 1
    base = tok * EP_SIZE
    k_blk0 = pid_k8 * N_BLK64
    if (pid_k8 + 1) * (N_BLK64 * 64) <= H:
        c8 = tl.arange(0, N_BLK64).to(tl.int64)
        c64 = tl.arange(0, 64).to(tl.int64)
        cols_2d = (k_blk0 + c8[:, None]) * 64 + c64[None, :]
        sc_offs = s_base + k_blk0 + c8
        acc = tl.zeros((N_BLK64, 64), dtype=tl.float32)
        for d in tl.static_range(EP_SIZE):
            idx = tl.load(tok_inv_perm_ptr + base + d).to(tl.int64)
            idx_valid = (idx >= 0) & (idx < eff_dx)
            tl.device_assert(
                idx_valid | (idx == -1),
                "ep_combine_home_dx_dedup_fp8: tok_inv_perm out of bounds",
            )
            if idx_valid:
                sc = tl.load(dx_bf16_ptr + idx * rbf64 + sc_offs).to(tl.float32)
                q = tl.load(dx_i8_ptr + idx * rb64 + cols_2d).to(tl.float32)
                acc += q * sc[:, None]
        acc = tl.where(acc == 0, 0.0, acc)
        tl.store(dx_out_ptr + tok * h64 + cols_2d, acc.to(dx_out_ptr.dtype.element_ty))
    else:
        for sub in tl.static_range(N_BLK64):
            k_blk = k_blk0 + sub
            if k_blk * 64 < H:
                cols = k_blk * 64 + tl.arange(0, 64).to(tl.int64)
                acc1 = tl.zeros((64,), dtype=tl.float32)
                for d in tl.static_range(EP_SIZE):
                    idx = tl.load(tok_inv_perm_ptr + base + d).to(tl.int64)
                    idx_valid = (idx >= 0) & (idx < eff_dx)
                    tl.device_assert(
                        idx_valid | (idx == -1),
                        "ep_combine_home_dx_dedup_fp8: tok_inv_perm out of bounds",
                    )
                    if idx_valid:
                        sc = tl.load(dx_bf16_ptr + idx * rbf64 + s_base + k_blk).to(tl.float32)
                        q = tl.load(dx_i8_ptr + idx * rb64 + cols).to(tl.float32)
                        acc1 += q * sc
                acc1 = tl.where(acc1 == 0, 0.0, acc1)
                tl.store(dx_out_ptr + tok * h64 + cols, acc1.to(dx_out_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["max_ds_rows"])
def _ep_droute_gather_pack_wave_kernel(
    ds_f32_ptr,
    inv_d_ptr,
    r_sc_ptr,
    r_ss_ptr,
    fused_r_ss_ptr,
    r_w_off_ptr,
    fused_send_ptr,
    EP_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    max_ds_rows=-1,
):
    """Gather one wave's active ``dscore`` slots into a fused multi-wave peer-contiguous send buffer."""
    pid = tl.program_id(0).to(tl.int64)
    total_recv = (
        tl.load(r_ss_ptr + (EP_SIZE - 1)).to(tl.int64)
        + tl.load(r_sc_ptr + (EP_SIZE - 1)).to(tl.int64)
    )
    if pid * BLOCK >= total_recv:
        return
    eff_ds = tl.where(
        max_ds_rows >= 0,
        max_ds_rows + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < total_recv
    dst = tl.zeros((BLOCK,), dtype=tl.int64)
    for p in tl.static_range(EP_SIZE):
        st = tl.load(r_ss_ptr + p).to(tl.int64)
        cnt = tl.load(r_sc_ptr + p).to(tl.int64)
        in_p = (offs >= st) & (offs < st + cnt)
        f_st = tl.load(fused_r_ss_ptr + p).to(tl.int64)
        w_off = tl.load(r_w_off_ptr + p).to(tl.int64)
        dst = tl.where(in_p, f_st + w_off + (offs - st), dst)
    raw_src = tl.load(inv_d_ptr + offs, mask=mask, other=-1).to(tl.int64)
    src_in_bounds = (raw_src >= 0) & (raw_src < eff_ds)
    tl.device_assert(
        src_in_bounds | (raw_src == -1),
        "ep_droute_gather_pack_wave: inv_d out of bounds",
        mask=mask,
    )
    src_valid = mask & src_in_bounds
    src_idx = tl.where(src_valid, raw_src, 0)
    val = tl.load(ds_f32_ptr + src_idx, mask=src_valid, other=0.0)
    tl.store(fused_send_ptr + dst, val, mask=mask)


@triton.jit(do_not_specialize=["num_slots", "max_back_rows"])
def _ep_droute_scatter_unpack_wave_kernel(
    fused_back_ptr,
    inv_p_ptr,
    s_sc_ptr,
    s_ss_ptr,
    fused_s_ss_ptr,
    s_w_off_ptr,
    dr_out_ptr,
    num_slots,
    EP_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    max_back_rows=-1,
):
    """Scatter one wave's ``droute`` values out of a fused multi-wave peer-contiguous receive buffer."""
    pid = tl.program_id(0).to(tl.int64)
    eff_back = tl.where(
        max_back_rows >= 0,
        max_back_rows + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < num_slots
    inv_p = tl.load(inv_p_ptr + offs, mask=mask, other=-1).to(tl.int64)
    valid = mask & (inv_p >= 0)
    src = tl.zeros((BLOCK,), dtype=tl.int64)
    for p in tl.static_range(EP_SIZE):
        st = tl.load(s_ss_ptr + p).to(tl.int64)
        cnt = tl.load(s_sc_ptr + p).to(tl.int64)
        in_p = valid & (inv_p >= st) & (inv_p < st + cnt)
        f_st = tl.load(fused_s_ss_ptr + p).to(tl.int64)
        w_off = tl.load(s_w_off_ptr + p).to(tl.int64)
        src = tl.where(in_p, f_st + w_off + (inv_p - st), src)
    src_in_bounds = (src >= 0) & (src < eff_back)
    tl.device_assert(
        src_in_bounds,
        "ep_droute_scatter_unpack_wave: fused_back src out of bounds",
        mask=valid,
    )
    src_valid = valid & src_in_bounds
    safe_src = tl.where(src_valid, src, 0)
    val = tl.load(fused_back_ptr + safe_src, mask=src_valid, other=0.0)
    tl.store(dr_out_ptr + offs, val.to(dr_out_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# Single-Shot & NCCL Bucketizing / Packing / Combine Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _ep_bucket_single_tile_kernel(
    ids_ptr,
    send_counts_ptr,
    inv_perm_ptr,
    send_slots_ptr,
    num_slots,
    E_local: tl.constexpr,
    E_total: tl.constexpr,
    ep_size: tl.constexpr,
    SLOTS_POW2: tl.constexpr,
    EP_BINS: tl.constexpr,
):
    offs = tl.arange(0, SLOTS_POW2)
    in_mask = offs < num_slots
    eids = tl.load(ids_ptr + offs.to(tl.int64), mask=in_mask, other=-1)
    valid = in_mask & (eids >= 0) & (eids < E_total)
    dest_u32 = tl.where(valid, eids // E_local, 0xFFFF).to(tl.uint32)
    kv = tl.sort(((dest_u32 << 16) | offs.to(tl.uint32)).to(tl.uint32), 0)
    dest = kv >> 16
    mask = dest != 0xFFFF
    dst = offs.to(tl.int64)
    presort_offs = (kv & 0xFFFF).to(tl.int64)
    tl.store(inv_perm_ptr + presort_offs, tl.where(mask, dst.to(tl.int32), -1), mask=presort_offs < num_slots)
    tl.store(send_slots_ptr + dst, presort_offs.to(tl.int32), mask=mask)
    binned = tl.where(valid, eids // E_local, ep_size)
    hist = tl.histogram(binned, EP_BINS)
    r_offs = tl.arange(0, EP_BINS).to(tl.int64)
    tl.store(send_counts_ptr + r_offs, hist.to(tl.int64), mask=r_offs < ep_size)


@triton.jit
def _ep_p2p_bucket_single_i32_kernel(
    ids_ptr,
    send_counts_ptr,
    send_starts_ptr,
    n_send_ptr,
    inv_perm_ptr,
    num_slots,
    E_local: tl.constexpr,
    E_total: tl.constexpr,
    ep_size: tl.constexpr,
    SLOTS_POW2: tl.constexpr,
    EP_BINS: tl.constexpr,
):
    offs = tl.arange(0, SLOTS_POW2)
    in_mask = offs < num_slots
    eids = tl.load(ids_ptr + offs.to(tl.int64), mask=in_mask, other=-1)
    valid = in_mask & (eids >= 0) & (eids < E_total)
    dest_u32 = tl.where(valid, eids // E_local, 0xFFFF).to(tl.uint32)
    kv = tl.sort(((dest_u32 << 16) | offs.to(tl.uint32)).to(tl.uint32), 0)
    dest = kv >> 16
    mask = dest != 0xFFFF
    dst = offs.to(tl.int32)
    presort_offs = (kv & 0xFFFF).to(tl.int64)
    tl.store(inv_perm_ptr + presort_offs, tl.where(mask, dst, -1), mask=presort_offs < num_slots)
    binned = tl.where(valid, eids // E_local, ep_size)
    hist = tl.histogram(binned, EP_BINS)
    r_offs = tl.arange(0, EP_BINS)
    r_mask = r_offs < ep_size
    hist_valid = tl.where(r_mask, hist, 0)
    total_send = tl.sum(hist_valid, axis=0)
    starts = tl.cumsum(hist_valid, axis=0) - hist_valid
    tl.store(send_counts_ptr + r_offs.to(tl.int64), hist_valid.to(tl.int32), mask=r_mask)
    tl.store(send_starts_ptr + r_offs.to(tl.int64), starts.to(tl.int32), mask=r_mask)
    tl.store(n_send_ptr, total_send.to(tl.int32))


@triton.jit
def _ep_p2p_tiny_bucket_and_pack_m1_kernel(
    x_ptr,
    ids_ptr,
    w_ptr,
    send_counts_ptr,
    send_starts_ptr,
    inv_perm_ptr,
    packed_bf16_ptr,
    packed_i32_ptr,
    packed_f32_ptr,
    num_slots,
    H: tl.constexpr,
    K_TOP: tl.constexpr,
    E_local: tl.constexpr,
    E_total: tl.constexpr,
    ep_size: tl.constexpr,
    PACKED_STRIDE_BF16: tl.constexpr,
    PACKED_STRIDE_32B: tl.constexpr,
    SLOTS_POW2: tl.constexpr,
    EP_BINS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
):
    offs = tl.arange(0, SLOTS_POW2)
    in_mask = offs < num_slots
    eids = tl.load(ids_ptr + offs.to(tl.int64), mask=in_mask, other=-1)
    valid = in_mask & (eids >= 0) & (eids < E_total)
    dest_u32 = tl.where(valid, eids // E_local, 0xFFFF).to(tl.uint32)
    kv = tl.sort(((dest_u32 << 16) | offs.to(tl.uint32)).to(tl.uint32), 0)
    dest = kv >> 16
    mask = dest != 0xFFFF
    dst = offs.to(tl.int64)
    presort_offs = (kv & 0xFFFF).to(tl.int64)
    tl.store(inv_perm_ptr + presort_offs, tl.where(mask, dst.to(tl.int32), -1), mask=presort_offs < num_slots)
    binned = tl.where(valid, eids // E_local, ep_size)
    hist = tl.histogram(binned, EP_BINS)
    r_offs = tl.arange(0, EP_BINS)
    r_mask = r_offs < ep_size
    hist_valid = tl.where(r_mask, hist, 0)
    starts = tl.cumsum(hist_valid, axis=0) - hist_valid
    tl.store(send_counts_ptr + r_offs.to(tl.int64), hist_valid.to(tl.int32), mask=r_mask)
    tl.store(send_starts_ptr + r_offs.to(tl.int64), starts.to(tl.int32), mask=r_mask)

    local_eids = (tl.load(ids_ptr + presort_offs, mask=mask, other=0) % E_local).to(tl.int32)
    tl.store(packed_i32_ptr + dst * PACKED_STRIDE_32B + (H // 2), local_eids, mask=mask)
    if HAS_WEIGHT:
        w_vals = tl.load(w_ptr + presort_offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(packed_f32_ptr + dst * PACKED_STRIDE_32B + (H // 2) + 1, w_vals, mask=mask)
    n_s = tl.sum(tl.where(mask, 1, 0), axis=0)
    for h0 in range(0, H, BLOCK_H):
        cols = h0 + tl.arange(0, BLOCK_H).to(tl.int64)
        cmask = cols < H
        x_val = tl.load(x_ptr + cols, mask=cmask, other=0.0)
        for row in range(0, K_TOP):
            if row < n_s:
                tl.store(packed_bf16_ptr + row * PACKED_STRIDE_BF16 + cols, x_val, mask=cmask)


@triton.jit
def _ep_bucket_hist_kernel(
    ids_ptr,
    tile_counts_ptr,
    num_slots,
    E_local: tl.constexpr,
    E_total: tl.constexpr,
    ep_size: tl.constexpr,
    SLOTS_PER_TILE: tl.constexpr,
    EP_BINS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * SLOTS_PER_TILE + tl.arange(0, SLOTS_PER_TILE).to(tl.int64)
    mask = offs < num_slots
    eids = tl.load(ids_ptr + offs, mask=mask, other=-1)
    valid = mask & (eids >= 0) & (eids < E_total)
    dest = tl.where(valid, eids // E_local, ep_size)
    hist = tl.histogram(dest, EP_BINS)
    r_offs = tl.arange(0, EP_BINS).to(tl.int64)
    tl.store(tile_counts_ptr + pid * ep_size + r_offs, hist, mask=r_offs < ep_size)


@triton.jit
def _ep_bucket_scan_kernel(
    tile_counts_ptr,
    rank_starts_ptr,
    send_counts_ptr,
    n_tiles,
    ep_size: tl.constexpr,
    EP_POW2: tl.constexpr,
    BLOCK_T: tl.constexpr,
    COUNTS_I32: tl.constexpr = False,
):
    r_offs = tl.arange(0, EP_POW2).to(tl.int64)
    r_mask = r_offs < ep_size
    t_offs = tl.arange(0, BLOCK_T).to(tl.int64)
    running = tl.zeros([EP_POW2], dtype=tl.int32)
    for t0 in range(0, n_tiles, BLOCK_T):
        ts = t0 + t_offs
        mask = (ts[:, None] < n_tiles) & r_mask[None, :]
        ptrs = tile_counts_ptr + ts[:, None] * ep_size + r_offs[None, :]
        vals = tl.load(ptrs, mask=mask, other=0)
        excl = tl.cumsum(vals, axis=0) - vals + running[None, :]
        running += tl.sum(vals, axis=0)
        tl.store(ptrs, excl, mask=mask)
    if COUNTS_I32:
        tl.store(send_counts_ptr + r_offs, running.to(tl.int32), mask=r_mask)
    else:
        tl.store(send_counts_ptr + r_offs, running.to(tl.int64), mask=r_mask)
    starts = tl.cumsum(running, axis=0) - running
    tl.store(rank_starts_ptr + r_offs, starts, mask=r_mask)


@triton.jit
def _ep_bucket_scatter_kernel(
    ids_ptr,
    tile_counts_ptr,
    rank_starts_ptr,
    inv_perm_ptr,
    send_slots_ptr,
    num_slots,
    E_local: tl.constexpr,
    E_total: tl.constexpr,
    ep_size: tl.constexpr,
    SLOTS_PER_BLOCK: tl.constexpr,
    STORE_SEND_SLOTS: tl.constexpr = True,
):
    pid = tl.program_id(0).to(tl.int64)
    offs_local = tl.arange(0, SLOTS_PER_BLOCK)
    offs_global = pid * SLOTS_PER_BLOCK + offs_local.to(tl.int64)
    in_mask = offs_global < num_slots
    eids = tl.load(ids_ptr + offs_global, mask=in_mask, other=-1)
    valid_in = in_mask & (eids >= 0) & (eids < E_total)
    dest_u32 = tl.where(valid_in, eids // E_local, 0xFFFF).to(tl.uint32)
    kv = tl.sort(((dest_u32 << 16) | offs_local.to(tl.uint32)).to(tl.uint32), 0)
    dest = (kv >> 16).to(tl.int64)
    mask = dest != 0xFFFF
    scan_in = (kv & 0xFFFF0000) | 0x00000001
    incl = tl.associative_scan(scan_in, 0, _fwd_keyed_add)
    local_rank = ((incl - 1) & 0xFFFF).to(tl.int32)
    base = tl.load(tile_counts_ptr + pid * ep_size + dest, mask=mask, other=0)
    base += tl.load(rank_starts_ptr + dest, mask=mask, other=0)
    dst = (base + local_rank).to(tl.int64)
    presort_offs = (kv & 0xFFFF).to(tl.int64)
    slot_idx = pid * SLOTS_PER_BLOCK + presort_offs
    tl.store(inv_perm_ptr + slot_idx, tl.where(mask, dst.to(tl.int32), -1), mask=slot_idx < num_slots)
    if STORE_SEND_SLOTS:
        tl.store(send_slots_ptr + dst, slot_idx.to(tl.int32), mask=mask)


@triton.jit
def _ep_p2p_pack_from_inv_kernel(
    x_ptr,
    ids_ptr,
    w_ptr,
    inv_perm_ptr,
    packed_bf16_ptr,
    packed_i32_ptr,
    packed_f32_ptr,
    num_tokens,
    H: tl.constexpr,
    K_TOP: tl.constexpr,
    E_local: tl.constexpr,
    PACKED_STRIDE_BF16: tl.constexpr,
    PACKED_STRIDE_32B: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_META: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    if tok >= num_tokens:
        return
    cols = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    mask = cols < H
    vals = tl.load(x_ptr + tok * H + cols, mask=mask, other=0.0)
    base_slot = tok * K_TOP
    for k in tl.static_range(K_TOP):
        slot = base_slot + k
        dst_row = tl.load(inv_perm_ptr + slot).to(tl.int64)
        if dst_row >= 0:
            tl.store(packed_bf16_ptr + dst_row * PACKED_STRIDE_BF16 + cols, vals, mask=mask)
            if HAS_META and pid_h == 0:
                local_eid = (tl.load(ids_ptr + slot) % E_local).to(tl.int32)
                meta_base = dst_row * PACKED_STRIDE_32B + (H // 2)
                tl.store(packed_i32_ptr + meta_base, local_eid)
                if HAS_WEIGHT:
                    w_val = tl.load(w_ptr + slot).to(tl.float32)
                    tl.store(packed_f32_ptr + meta_base + 1, w_val)


@triton.jit
def _ep_p2p_zero_meta_kernel(send_counts_ptr, send_starts_ptr, ep_size: tl.constexpr, EP_POW2: tl.constexpr):
    offs = tl.arange(0, EP_POW2).to(tl.int64)
    mask = offs < ep_size
    zeros = tl.zeros((EP_POW2,), dtype=tl.int32)
    tl.store(send_counts_ptr + offs, zeros, mask=mask)
    tl.store(send_starts_ptr + offs, zeros, mask=mask)


@triton.jit
def _ep_p2p_gather_dispatch_kernel(
    disp_ptrs_dev,
    comb_recv_starts_out_ptr,
    eids_recv_ptr,
    x_recv_ptr,
    w_recv_ptr,
    N_buf,
    H: tl.constexpr,
    MY_RANK: tl.constexpr,
    EP_SIZE: tl.constexpr,
    EP_POW2: tl.constexpr,
    SEND_COUNTS_OFF: tl.constexpr,
    SEND_STARTS_OFF: tl.constexpr,
    DISPATCH_OFF: tl.constexpr,
    PACKED_STRIDE_BF16: tl.constexpr,
    PACKED_STRIDE_32B: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNPACK_META: tl.constexpr,
    UNPACK_WEIGHT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    if row >= N_buf:
        return
    p_offs = tl.arange(0, EP_POW2).to(tl.int64)
    p_mask = p_offs < EP_SIZE
    peer_u8_vec = tl.load(disp_ptrs_dev + p_offs, mask=p_mask, other=0).to(tl.pointer_type(tl.uint8))
    cnts = tl.load((peer_u8_vec + SEND_COUNTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK, mask=p_mask, other=0)
    recv_starts = tl.cumsum(cnts, axis=0) - cnts
    n_recv = tl.sum(cnts, axis=0).to(tl.int64)
    if row == 0 and pid_h == 0:
        tl.store(comb_recv_starts_out_ptr + p_offs, recv_starts, mask=p_mask)
    if row >= n_recv:
        if UNPACK_META and pid_h == 0:
            tl.store(eids_recv_ptr + row, -1)
        return

    peer = tl.sum(tl.where(p_mask & (recv_starts.to(tl.int64) <= row), 1, 0), axis=0) - 1
    peer_u8 = tl.load(disp_ptrs_dev + peer).to(tl.pointer_type(tl.uint8))
    r_base = tl.sum(tl.where(p_offs == peer, recv_starts, 0), axis=0).to(tl.int64)
    s_base = tl.load((peer_u8 + SEND_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64)
    remote_row = s_base + (row - r_base)

    remote_bf16 = (peer_u8 + DISPATCH_OFF).to(tl.pointer_type(tl.bfloat16))
    cols = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    mask = cols < H
    vals = tl.load(remote_bf16 + remote_row * PACKED_STRIDE_BF16 + cols, mask=mask, other=0.0)
    tl.store(x_recv_ptr + row * H + cols, vals, mask=mask)
    if UNPACK_META and pid_h == 0:
        remote_i32 = (peer_u8 + DISPATCH_OFF).to(tl.pointer_type(tl.int32))
        meta_base = remote_row * PACKED_STRIDE_32B + (H // 2)
        tl.store(eids_recv_ptr + row, tl.load(remote_i32 + meta_base))
        if UNPACK_WEIGHT:
            remote_f32 = (peer_u8 + DISPATCH_OFF).to(tl.pointer_type(tl.float32))
            tl.store(w_recv_ptr + row, tl.load(remote_f32 + meta_base + 1))


@triton.jit
def _ep_p2p_combine_k6_kernel(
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
    GRID_2D: tl.constexpr,
    USE_WEIGHT: tl.constexpr,
):
    """Exact K=6 P2P flat combine matching ``((v0 + v1) + (v2 + v3)) + (v4 + v5)`` at 0-ULP."""
    token = tl.program_id(0).to(tl.int64)
    if token >= num_tokens:
        return
    base = token * 6

    e0 = tl.load(ids_ptr + base + 0)
    e1 = tl.load(ids_ptr + base + 1)
    e2 = tl.load(ids_ptr + base + 2)
    e3 = tl.load(ids_ptr + base + 3)
    e4 = tl.load(ids_ptr + base + 4)
    e5 = tl.load(ids_ptr + base + 5)

    vld0 = (e0 >= 0) & (e0 < E_total)
    vld1 = (e1 >= 0) & (e1 < E_total)
    vld2 = (e2 >= 0) & (e2 < E_total)
    vld3 = (e3 >= 0) & (e3 < E_total)
    vld4 = (e4 >= 0) & (e4 < E_total)
    vld5 = (e5 >= 0) & (e5 < E_total)

    d0 = tl.where(vld0, e0 // E_local, 0).to(tl.int64)
    d1 = tl.where(vld1, e1 // E_local, 0).to(tl.int64)
    d2 = tl.where(vld2, e2 // E_local, 0).to(tl.int64)
    d3 = tl.where(vld3, e3 // E_local, 0).to(tl.int64)
    d4 = tl.where(vld4, e4 // E_local, 0).to(tl.int64)
    d5 = tl.where(vld5, e5 // E_local, 0).to(tl.int64)

    i0 = tl.where(vld0, tl.load(inv_perm_ptr + base + 0).to(tl.int64), 0)
    i1 = tl.where(vld1, tl.load(inv_perm_ptr + base + 1).to(tl.int64), 0)
    i2 = tl.where(vld2, tl.load(inv_perm_ptr + base + 2).to(tl.int64), 0)
    i3 = tl.where(vld3, tl.load(inv_perm_ptr + base + 3).to(tl.int64), 0)
    i4 = tl.where(vld4, tl.load(inv_perm_ptr + base + 4).to(tl.int64), 0)
    i5 = tl.where(vld5, tl.load(inv_perm_ptr + base + 5).to(tl.int64), 0)

    if USE_WEIGHT:
        w0 = tl.load(w_ptr + base + 0).to(tl.float32)
        w1 = tl.load(w_ptr + base + 1).to(tl.float32)
        w2 = tl.load(w_ptr + base + 2).to(tl.float32)
        w3 = tl.load(w_ptr + base + 3).to(tl.float32)
        w4 = tl.load(w_ptr + base + 4).to(tl.float32)
        w5 = tl.load(w_ptr + base + 5).to(tl.float32)
    else:
        w0 = 1.0
        w1 = 1.0
        w2 = 1.0
        w3 = 1.0
        w4 = 1.0
        w5 = 1.0

    u0 = tl.load(ptrs_dev + d0).to(tl.pointer_type(tl.uint8))
    u1 = tl.load(ptrs_dev + d1).to(tl.pointer_type(tl.uint8))
    u2 = tl.load(ptrs_dev + d2).to(tl.pointer_type(tl.uint8))
    u3 = tl.load(ptrs_dev + d3).to(tl.pointer_type(tl.uint8))
    u4 = tl.load(ptrs_dev + d4).to(tl.pointer_type(tl.uint8))
    u5 = tl.load(ptrs_dev + d5).to(tl.pointer_type(tl.uint8))

    r0 = tl.where(vld0, tl.load((u0 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i0 - tl.load(my_send_starts_ptr + d0).to(tl.int64)), 0) * H
    r1 = tl.where(vld1, tl.load((u1 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i1 - tl.load(my_send_starts_ptr + d1).to(tl.int64)), 0) * H
    r2 = tl.where(vld2, tl.load((u2 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i2 - tl.load(my_send_starts_ptr + d2).to(tl.int64)), 0) * H
    r3 = tl.where(vld3, tl.load((u3 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i3 - tl.load(my_send_starts_ptr + d3).to(tl.int64)), 0) * H
    r4 = tl.where(vld4, tl.load((u4 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i4 - tl.load(my_send_starts_ptr + d4).to(tl.int64)), 0) * H
    r5 = tl.where(vld5, tl.load((u5 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i5 - tl.load(my_send_starts_ptr + d5).to(tl.int64)), 0) * H

    p0 = (u0 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p1 = (u1 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p2 = (u2 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p3 = (u3 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p4 = (u4 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p5 = (u5 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))

    if GRID_2D:
        col = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        mask = col < H
        v0 = tl.load(p0 + r0 + col, mask=mask & vld0, other=0.0).to(tl.float32) * w0
        v1 = tl.load(p1 + r1 + col, mask=mask & vld1, other=0.0).to(tl.float32) * w1
        v2 = tl.load(p2 + r2 + col, mask=mask & vld2, other=0.0).to(tl.float32) * w2
        v3 = tl.load(p3 + r3 + col, mask=mask & vld3, other=0.0).to(tl.float32) * w3
        v4 = tl.load(p4 + r4 + col, mask=mask & vld4, other=0.0).to(tl.float32) * w4
        v5 = tl.load(p5 + r5 + col, mask=mask & vld5, other=0.0).to(tl.float32) * w5
        total = ((v0 + v1) + (v2 + v3)) + (v4 + v5)
        total = tl.where(total == 0, 0.0, total)
        tl.store(out_ptr + token * H + col, total.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        for h_tile in tl.static_range(triton.cdiv(H, BLOCK_H)):
            col = (h_tile * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
            mask = col < H
            v0 = tl.load(p0 + r0 + col, mask=mask & vld0, other=0.0).to(tl.float32) * w0
            v1 = tl.load(p1 + r1 + col, mask=mask & vld1, other=0.0).to(tl.float32) * w1
            v2 = tl.load(p2 + r2 + col, mask=mask & vld2, other=0.0).to(tl.float32) * w2
            v3 = tl.load(p3 + r3 + col, mask=mask & vld3, other=0.0).to(tl.float32) * w3
            v4 = tl.load(p4 + r4 + col, mask=mask & vld4, other=0.0).to(tl.float32) * w4
            v5 = tl.load(p5 + r5 + col, mask=mask & vld5, other=0.0).to(tl.float32) * w5
            total = ((v0 + v1) + (v2 + v3)) + (v4 + v5)
            total = tl.where(total == 0, 0.0, total)
            tl.store(out_ptr + token * H + col, total.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _ep_p2p_combine_k6_ep_tree_kernel(
    ptrs_dev,
    ids_ptr,
    w_ptr,
    inv_perm_ptr,
    my_send_starts_ptr,
    shared_leaves_ptr,
    out_ptr,
    num_tokens,
    H: tl.constexpr,
    E_local: tl.constexpr,
    E_total: tl.constexpr,
    MY_RANK: tl.constexpr,
    COMBINE_OFF: tl.constexpr,
    RECV_STARTS_OFF: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    VIRTUAL_EP: tl.constexpr = 8,
):
    """Exact K=6 P2P virtual-EP leaf combine matching ``_wcomb_k6_ep_tree_kernel`` at 0-ULP."""
    token = tl.program_id(0).to(tl.int64)
    if token >= num_tokens:
        return
    h_blk = tl.program_id(1).to(tl.int64)
    col = h_blk * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    mask = col < H
    base = token * 6

    e0 = tl.load(ids_ptr + base + 0)
    e1 = tl.load(ids_ptr + base + 1)
    e2 = tl.load(ids_ptr + base + 2)
    e3 = tl.load(ids_ptr + base + 3)
    e4 = tl.load(ids_ptr + base + 4)
    e5 = tl.load(ids_ptr + base + 5)

    i0_raw = tl.load(inv_perm_ptr + base + 0).to(tl.int64)
    i1_raw = tl.load(inv_perm_ptr + base + 1).to(tl.int64)
    i2_raw = tl.load(inv_perm_ptr + base + 2).to(tl.int64)
    i3_raw = tl.load(inv_perm_ptr + base + 3).to(tl.int64)
    i4_raw = tl.load(inv_perm_ptr + base + 4).to(tl.int64)
    i5_raw = tl.load(inv_perm_ptr + base + 5).to(tl.int64)

    vld0 = (e0 >= 0) & (e0 < E_total) & (i0_raw >= 0)
    vld1 = (e1 >= 0) & (e1 < E_total) & (i1_raw >= 0)
    vld2 = (e2 >= 0) & (e2 < E_total) & (i2_raw >= 0)
    vld3 = (e3 >= 0) & (e3 < E_total) & (i3_raw >= 0)
    vld4 = (e4 >= 0) & (e4 < E_total) & (i4_raw >= 0)
    vld5 = (e5 >= 0) & (e5 < E_total) & (i5_raw >= 0)

    e_per_leaf: tl.constexpr = E_total // VIRTUAL_EP
    l0 = _ep_leaf_bucket(e0, vld0, e_per_leaf)
    l1 = _ep_leaf_bucket(e1, vld1, e_per_leaf)
    l2 = _ep_leaf_bucket(e2, vld2, e_per_leaf)
    l3 = _ep_leaf_bucket(e3, vld3, e_per_leaf)
    l4 = _ep_leaf_bucket(e4, vld4, e_per_leaf)
    l5 = _ep_leaf_bucket(e5, vld5, e_per_leaf)

    d0 = tl.where(vld0, e0 // E_local, 0).to(tl.int64)
    d1 = tl.where(vld1, e1 // E_local, 0).to(tl.int64)
    d2 = tl.where(vld2, e2 // E_local, 0).to(tl.int64)
    d3 = tl.where(vld3, e3 // E_local, 0).to(tl.int64)
    d4 = tl.where(vld4, e4 // E_local, 0).to(tl.int64)
    d5 = tl.where(vld5, e5 // E_local, 0).to(tl.int64)

    i0 = tl.where(vld0, i0_raw, 0)
    i1 = tl.where(vld1, i1_raw, 0)
    i2 = tl.where(vld2, i2_raw, 0)
    i3 = tl.where(vld3, i3_raw, 0)
    i4 = tl.where(vld4, i4_raw, 0)
    i5 = tl.where(vld5, i5_raw, 0)

    w0 = tl.where(vld0, tl.load(w_ptr + base + 0).to(tl.float32), 0.0)
    w1 = tl.where(vld1, tl.load(w_ptr + base + 1).to(tl.float32), 0.0)
    w2 = tl.where(vld2, tl.load(w_ptr + base + 2).to(tl.float32), 0.0)
    w3 = tl.where(vld3, tl.load(w_ptr + base + 3).to(tl.float32), 0.0)
    w4 = tl.where(vld4, tl.load(w_ptr + base + 4).to(tl.float32), 0.0)
    w5 = tl.where(vld5, tl.load(w_ptr + base + 5).to(tl.float32), 0.0)

    u0 = tl.load(ptrs_dev + d0).to(tl.pointer_type(tl.uint8))
    u1 = tl.load(ptrs_dev + d1).to(tl.pointer_type(tl.uint8))
    u2 = tl.load(ptrs_dev + d2).to(tl.pointer_type(tl.uint8))
    u3 = tl.load(ptrs_dev + d3).to(tl.pointer_type(tl.uint8))
    u4 = tl.load(ptrs_dev + d4).to(tl.pointer_type(tl.uint8))
    u5 = tl.load(ptrs_dev + d5).to(tl.pointer_type(tl.uint8))

    r0 = tl.where(vld0, tl.load((u0 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i0 - tl.load(my_send_starts_ptr + d0).to(tl.int64)), 0) * H
    r1 = tl.where(vld1, tl.load((u1 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i1 - tl.load(my_send_starts_ptr + d1).to(tl.int64)), 0) * H
    r2 = tl.where(vld2, tl.load((u2 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i2 - tl.load(my_send_starts_ptr + d2).to(tl.int64)), 0) * H
    r3 = tl.where(vld3, tl.load((u3 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i3 - tl.load(my_send_starts_ptr + d3).to(tl.int64)), 0) * H
    r4 = tl.where(vld4, tl.load((u4 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i4 - tl.load(my_send_starts_ptr + d4).to(tl.int64)), 0) * H
    r5 = tl.where(vld5, tl.load((u5 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i5 - tl.load(my_send_starts_ptr + d5).to(tl.int64)), 0) * H

    ptr0 = (u0 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    ptr1 = (u1 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    ptr2 = (u2 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    ptr3 = (u3 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    ptr4 = (u4 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    ptr5 = (u5 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))

    p0 = tl.load(ptr0 + r0 + col, mask=mask & vld0, other=0.0).to(tl.float32) * w0
    p1 = tl.load(ptr1 + r1 + col, mask=mask & vld1, other=0.0).to(tl.float32) * w1
    p2 = tl.load(ptr2 + r2 + col, mask=mask & vld2, other=0.0).to(tl.float32) * w2
    p3 = tl.load(ptr3 + r3 + col, mask=mask & vld3, other=0.0).to(tl.float32) * w3
    p4 = tl.load(ptr4 + r4 + col, mask=mask & vld4, other=0.0).to(tl.float32) * w4
    p5 = tl.load(ptr5 + r5 + col, mask=mask & vld5, other=0.0).to(tl.float32) * w5

    z = tl.zeros((BLOCK_H,), dtype=tl.float32)
    plane = (num_tokens + tl.zeros((), dtype=tl.int64)) * H
    sh_row = token * H + col

    # Leaf 0
    t = (tl.where(l0 == 0, p0, z) + tl.where(l1 == 0, p1, z)) + (
        tl.where(l2 == 0, p2, z) + tl.where(l3 == 0, p3, z)
    )
    t = t + (tl.where(l4 == 0, p4, z) + tl.where(l5 == 0, p5, z))
    b0 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)
    if HAS_SHARED:
        sh0 = tl.load(shared_leaves_ptr + 0 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
        b0 = (b0.to(tl.float32) + sh0).to(tl.bfloat16)

    # Leaf 1
    t = (tl.where(l0 == 1, p0, z) + tl.where(l1 == 1, p1, z)) + (
        tl.where(l2 == 1, p2, z) + tl.where(l3 == 1, p3, z)
    )
    t = t + (tl.where(l4 == 1, p4, z) + tl.where(l5 == 1, p5, z))
    b1 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)
    if HAS_SHARED:
        sh1 = tl.load(shared_leaves_ptr + 1 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
        b1 = (b1.to(tl.float32) + sh1).to(tl.bfloat16)

    res = (b0.to(tl.float32) + b1.to(tl.float32)).to(tl.bfloat16)

    if VIRTUAL_EP >= 4:
        # Leaf 2
        t = (tl.where(l0 == 2, p0, z) + tl.where(l1 == 2, p1, z)) + (
            tl.where(l2 == 2, p2, z) + tl.where(l3 == 2, p3, z)
        )
        t = t + (tl.where(l4 == 2, p4, z) + tl.where(l5 == 2, p5, z))
        b2 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)
        if HAS_SHARED:
            sh2 = tl.load(shared_leaves_ptr + 2 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
            b2 = (b2.to(tl.float32) + sh2).to(tl.bfloat16)

        # Leaf 3
        t = (tl.where(l0 == 3, p0, z) + tl.where(l1 == 3, p1, z)) + (
            tl.where(l2 == 3, p2, z) + tl.where(l3 == 3, p3, z)
        )
        t = t + (tl.where(l4 == 3, p4, z) + tl.where(l5 == 3, p5, z))
        b3 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)
        if HAS_SHARED:
            sh3 = tl.load(shared_leaves_ptr + 3 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
            b3 = (b3.to(tl.float32) + sh3).to(tl.bfloat16)

        p23 = (b2.to(tl.float32) + b3.to(tl.float32)).to(tl.bfloat16)
        res = (res.to(tl.float32) + p23.to(tl.float32)).to(tl.bfloat16)

    if VIRTUAL_EP == 8:
        # Leaf 4
        t = (tl.where(l0 == 4, p0, z) + tl.where(l1 == 4, p1, z)) + (
            tl.where(l2 == 4, p2, z) + tl.where(l3 == 4, p3, z)
        )
        t = t + (tl.where(l4 == 4, p4, z) + tl.where(l5 == 4, p5, z))
        b4 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)
        if HAS_SHARED:
            sh4 = tl.load(shared_leaves_ptr + 4 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
            b4 = (b4.to(tl.float32) + sh4).to(tl.bfloat16)

        # Leaf 5
        t = (tl.where(l0 == 5, p0, z) + tl.where(l1 == 5, p1, z)) + (
            tl.where(l2 == 5, p2, z) + tl.where(l3 == 5, p3, z)
        )
        t = t + (tl.where(l4 == 5, p4, z) + tl.where(l5 == 5, p5, z))
        b5 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)
        if HAS_SHARED:
            sh5 = tl.load(shared_leaves_ptr + 5 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
            b5 = (b5.to(tl.float32) + sh5).to(tl.bfloat16)

        # Leaf 6
        t = (tl.where(l0 == 6, p0, z) + tl.where(l1 == 6, p1, z)) + (
            tl.where(l2 == 6, p2, z) + tl.where(l3 == 6, p3, z)
        )
        t = t + (tl.where(l4 == 6, p4, z) + tl.where(l5 == 6, p5, z))
        b6 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)
        if HAS_SHARED:
            sh6 = tl.load(shared_leaves_ptr + 6 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
            b6 = (b6.to(tl.float32) + sh6).to(tl.bfloat16)

        # Leaf 7
        t = (tl.where(l0 == 7, p0, z) + tl.where(l1 == 7, p1, z)) + (
            tl.where(l2 == 7, p2, z) + tl.where(l3 == 7, p3, z)
        )
        t = t + (tl.where(l4 == 7, p4, z) + tl.where(l5 == 7, p5, z))
        b7 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)
        if HAS_SHARED:
            sh7 = tl.load(shared_leaves_ptr + 7 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
            b7 = (b7.to(tl.float32) + sh7).to(tl.bfloat16)

        p45 = (b4.to(tl.float32) + b5.to(tl.float32)).to(tl.bfloat16)
        p67 = (b6.to(tl.float32) + b7.to(tl.float32)).to(tl.bfloat16)
        hi = (p45.to(tl.float32) + p67.to(tl.float32)).to(tl.bfloat16)
        res = (res.to(tl.float32) + hi.to(tl.float32)).to(tl.bfloat16)

    tl.store(out_ptr + token * H + col, res.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _ep_p2p_combine_k8_kernel(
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
    GRID_2D: tl.constexpr,
    USE_WEIGHT: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    if token >= num_tokens:
        return
    base = token * 8

    e0 = tl.load(ids_ptr + base + 0)
    e1 = tl.load(ids_ptr + base + 1)
    e2 = tl.load(ids_ptr + base + 2)
    e3 = tl.load(ids_ptr + base + 3)
    e4 = tl.load(ids_ptr + base + 4)
    e5 = tl.load(ids_ptr + base + 5)
    e6 = tl.load(ids_ptr + base + 6)
    e7 = tl.load(ids_ptr + base + 7)

    vld0 = (e0 >= 0) & (e0 < E_total)
    vld1 = (e1 >= 0) & (e1 < E_total)
    vld2 = (e2 >= 0) & (e2 < E_total)
    vld3 = (e3 >= 0) & (e3 < E_total)
    vld4 = (e4 >= 0) & (e4 < E_total)
    vld5 = (e5 >= 0) & (e5 < E_total)
    vld6 = (e6 >= 0) & (e6 < E_total)
    vld7 = (e7 >= 0) & (e7 < E_total)

    d0 = tl.where(vld0, e0 // E_local, 0).to(tl.int64)
    d1 = tl.where(vld1, e1 // E_local, 0).to(tl.int64)
    d2 = tl.where(vld2, e2 // E_local, 0).to(tl.int64)
    d3 = tl.where(vld3, e3 // E_local, 0).to(tl.int64)
    d4 = tl.where(vld4, e4 // E_local, 0).to(tl.int64)
    d5 = tl.where(vld5, e5 // E_local, 0).to(tl.int64)
    d6 = tl.where(vld6, e6 // E_local, 0).to(tl.int64)
    d7 = tl.where(vld7, e7 // E_local, 0).to(tl.int64)

    i0 = tl.where(vld0, tl.load(inv_perm_ptr + base + 0).to(tl.int64), 0)
    i1 = tl.where(vld1, tl.load(inv_perm_ptr + base + 1).to(tl.int64), 0)
    i2 = tl.where(vld2, tl.load(inv_perm_ptr + base + 2).to(tl.int64), 0)
    i3 = tl.where(vld3, tl.load(inv_perm_ptr + base + 3).to(tl.int64), 0)
    i4 = tl.where(vld4, tl.load(inv_perm_ptr + base + 4).to(tl.int64), 0)
    i5 = tl.where(vld5, tl.load(inv_perm_ptr + base + 5).to(tl.int64), 0)
    i6 = tl.where(vld6, tl.load(inv_perm_ptr + base + 6).to(tl.int64), 0)
    i7 = tl.where(vld7, tl.load(inv_perm_ptr + base + 7).to(tl.int64), 0)

    if USE_WEIGHT:
        w0 = tl.load(w_ptr + base + 0).to(tl.float32)
        w1 = tl.load(w_ptr + base + 1).to(tl.float32)
        w2 = tl.load(w_ptr + base + 2).to(tl.float32)
        w3 = tl.load(w_ptr + base + 3).to(tl.float32)
        w4 = tl.load(w_ptr + base + 4).to(tl.float32)
        w5 = tl.load(w_ptr + base + 5).to(tl.float32)
        w6 = tl.load(w_ptr + base + 6).to(tl.float32)
        w7 = tl.load(w_ptr + base + 7).to(tl.float32)
    else:
        w0 = 1.0
        w1 = 1.0
        w2 = 1.0
        w3 = 1.0
        w4 = 1.0
        w5 = 1.0
        w6 = 1.0
        w7 = 1.0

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

    p0 = (u0 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p1 = (u1 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p2 = (u2 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p3 = (u3 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p4 = (u4 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p5 = (u5 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p6 = (u6 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p7 = (u7 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))

    if GRID_2D:
        col = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        mask = col < H
        v0 = tl.load(p0 + r0 + col, mask=mask & vld0, other=0.0).to(tl.float32) * w0
        v4 = tl.load(p4 + r4 + col, mask=mask & vld4, other=0.0).to(tl.float32) * w4
        v1 = tl.load(p1 + r1 + col, mask=mask & vld1, other=0.0).to(tl.float32) * w1
        v5 = tl.load(p5 + r5 + col, mask=mask & vld5, other=0.0).to(tl.float32) * w5
        v2 = tl.load(p2 + r2 + col, mask=mask & vld2, other=0.0).to(tl.float32) * w2
        v6 = tl.load(p6 + r6 + col, mask=mask & vld6, other=0.0).to(tl.float32) * w6
        v3 = tl.load(p3 + r3 + col, mask=mask & vld3, other=0.0).to(tl.float32) * w3
        v7 = tl.load(p7 + r7 + col, mask=mask & vld7, other=0.0).to(tl.float32) * w7
        if USE_WEIGHT:
            total = (((v0 + v4) + (v1 + v5)) + (v2 + v6)) + (v3 + v7)
        else:
            s = (v0 + v4) + (v1 + v5)
            q = (v2 + v6) + (v3 + v7)
            total = s + q
        total = tl.where(total == 0, 0.0, total)
        tl.store(out_ptr + token * H + col, total.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        for h_tile in tl.static_range(triton.cdiv(H, BLOCK_H)):
            col = (h_tile * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
            mask = col < H
            v0 = tl.load(p0 + r0 + col, mask=mask & vld0, other=0.0).to(tl.float32) * w0
            v4 = tl.load(p4 + r4 + col, mask=mask & vld4, other=0.0).to(tl.float32) * w4
            v1 = tl.load(p1 + r1 + col, mask=mask & vld1, other=0.0).to(tl.float32) * w1
            v5 = tl.load(p5 + r5 + col, mask=mask & vld5, other=0.0).to(tl.float32) * w5
            v2 = tl.load(p2 + r2 + col, mask=mask & vld2, other=0.0).to(tl.float32) * w2
            v6 = tl.load(p6 + r6 + col, mask=mask & vld6, other=0.0).to(tl.float32) * w6
            v3 = tl.load(p3 + r3 + col, mask=mask & vld3, other=0.0).to(tl.float32) * w3
            v7 = tl.load(p7 + r7 + col, mask=mask & vld7, other=0.0).to(tl.float32) * w7
            if USE_WEIGHT:
                total = (((v0 + v4) + (v1 + v5)) + (v2 + v6)) + (v3 + v7)
            else:
                s = (v0 + v4) + (v1 + v5)
                q = (v2 + v6) + (v3 + v7)
                total = s + q
            total = tl.where(total == 0, 0.0, total)
            tl.store(out_ptr + token * H + col, total.to(out_ptr.dtype.element_ty), mask=mask)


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
    VIRTUAL_EP: tl.constexpr = 8,
):
    """Exact K=8 P2P virtual-EP leaf combine matching ``_wcomb_k8_ep_tree_kernel`` at 0-ULP."""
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

    p0 = tl.load(ptr0 + r0 + col, mask=mask & vld0, other=0.0).to(tl.float32) * w0
    p1 = tl.load(ptr1 + r1 + col, mask=mask & vld1, other=0.0).to(tl.float32) * w1
    p2 = tl.load(ptr2 + r2 + col, mask=mask & vld2, other=0.0).to(tl.float32) * w2
    p3 = tl.load(ptr3 + r3 + col, mask=mask & vld3, other=0.0).to(tl.float32) * w3
    p4 = tl.load(ptr4 + r4 + col, mask=mask & vld4, other=0.0).to(tl.float32) * w4
    p5 = tl.load(ptr5 + r5 + col, mask=mask & vld5, other=0.0).to(tl.float32) * w5
    p6 = tl.load(ptr6 + r6 + col, mask=mask & vld6, other=0.0).to(tl.float32) * w6
    p7 = tl.load(ptr7 + r7 + col, mask=mask & vld7, other=0.0).to(tl.float32) * w7

    z = tl.zeros((BLOCK_H,), dtype=tl.float32)

    # Leaf 0
    t = tl.where(l0 == 0, p0, z) + tl.where(l4 == 0, p4, z)
    t = t + (tl.where(l1 == 0, p1, z) + tl.where(l5 == 0, p5, z))
    t = t + (tl.where(l2 == 0, p2, z) + tl.where(l6 == 0, p6, z))
    t = t + (tl.where(l3 == 0, p3, z) + tl.where(l7 == 0, p7, z))
    b0 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

    # Leaf 1
    t = tl.where(l0 == 1, p0, z) + tl.where(l4 == 1, p4, z)
    t = t + (tl.where(l1 == 1, p1, z) + tl.where(l5 == 1, p5, z))
    t = t + (tl.where(l2 == 1, p2, z) + tl.where(l6 == 1, p6, z))
    t = t + (tl.where(l3 == 1, p3, z) + tl.where(l7 == 1, p7, z))
    b1 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

    res = (b0 + b1).to(tl.bfloat16)

    if VIRTUAL_EP >= 4:
        # Leaf 2
        t = tl.where(l0 == 2, p0, z) + tl.where(l4 == 2, p4, z)
        t = t + (tl.where(l1 == 2, p1, z) + tl.where(l5 == 2, p5, z))
        t = t + (tl.where(l2 == 2, p2, z) + tl.where(l6 == 2, p6, z))
        t = t + (tl.where(l3 == 2, p3, z) + tl.where(l7 == 2, p7, z))
        b2 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

        # Leaf 3
        t = tl.where(l0 == 3, p0, z) + tl.where(l4 == 3, p4, z)
        t = t + (tl.where(l1 == 3, p1, z) + tl.where(l5 == 3, p5, z))
        t = t + (tl.where(l2 == 3, p2, z) + tl.where(l6 == 3, p6, z))
        t = t + (tl.where(l3 == 3, p3, z) + tl.where(l7 == 3, p7, z))
        b3 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

        res = (res + (b2 + b3).to(tl.bfloat16)).to(tl.bfloat16)

    if VIRTUAL_EP == 8:
        # Leaf 4
        t = tl.where(l0 == 4, p0, z) + tl.where(l4 == 4, p4, z)
        t = t + (tl.where(l1 == 4, p1, z) + tl.where(l5 == 4, p5, z))
        t = t + (tl.where(l2 == 4, p2, z) + tl.where(l6 == 4, p6, z))
        t = t + (tl.where(l3 == 4, p3, z) + tl.where(l7 == 4, p7, z))
        b4 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

        # Leaf 5
        t = tl.where(l0 == 5, p0, z) + tl.where(l4 == 5, p4, z)
        t = t + (tl.where(l1 == 5, p1, z) + tl.where(l5 == 5, p5, z))
        t = t + (tl.where(l2 == 5, p2, z) + tl.where(l6 == 5, p6, z))
        t = t + (tl.where(l3 == 5, p3, z) + tl.where(l7 == 5, p7, z))
        b5 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

        # Leaf 6
        t = tl.where(l0 == 6, p0, z) + tl.where(l4 == 6, p4, z)
        t = t + (tl.where(l1 == 6, p1, z) + tl.where(l5 == 6, p5, z))
        t = t + (tl.where(l2 == 6, p2, z) + tl.where(l6 == 6, p6, z))
        t = t + (tl.where(l3 == 6, p3, z) + tl.where(l7 == 6, p7, z))
        b6 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

        # Leaf 7
        t = tl.where(l0 == 7, p0, z) + tl.where(l4 == 7, p4, z)
        t = t + (tl.where(l1 == 7, p1, z) + tl.where(l5 == 7, p5, z))
        t = t + (tl.where(l2 == 7, p2, z) + tl.where(l6 == 7, p6, z))
        t = t + (tl.where(l3 == 7, p3, z) + tl.where(l7 == 7, p7, z))
        b7 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

        hi = ((b4 + b5).to(tl.bfloat16) + (b6 + b7).to(tl.bfloat16)).to(tl.bfloat16)
        res = (res + hi).to(tl.bfloat16)

    tl.store(out_ptr + token * H + col, res.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _ep_p2p_combine_k10_kernel(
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
    GRID_2D: tl.constexpr,
    USE_WEIGHT: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    if token >= num_tokens:
        return
    base = token * 10

    e0 = tl.load(ids_ptr + base + 0)
    e1 = tl.load(ids_ptr + base + 1)
    e2 = tl.load(ids_ptr + base + 2)
    e3 = tl.load(ids_ptr + base + 3)
    e4 = tl.load(ids_ptr + base + 4)
    e5 = tl.load(ids_ptr + base + 5)
    e6 = tl.load(ids_ptr + base + 6)
    e7 = tl.load(ids_ptr + base + 7)
    e8 = tl.load(ids_ptr + base + 8)
    e9 = tl.load(ids_ptr + base + 9)

    vld0 = (e0 >= 0) & (e0 < E_total)
    vld1 = (e1 >= 0) & (e1 < E_total)
    vld2 = (e2 >= 0) & (e2 < E_total)
    vld3 = (e3 >= 0) & (e3 < E_total)
    vld4 = (e4 >= 0) & (e4 < E_total)
    vld5 = (e5 >= 0) & (e5 < E_total)
    vld6 = (e6 >= 0) & (e6 < E_total)
    vld7 = (e7 >= 0) & (e7 < E_total)
    vld8 = (e8 >= 0) & (e8 < E_total)
    vld9 = (e9 >= 0) & (e9 < E_total)

    d0 = tl.where(vld0, e0 // E_local, 0).to(tl.int64)
    d1 = tl.where(vld1, e1 // E_local, 0).to(tl.int64)
    d2 = tl.where(vld2, e2 // E_local, 0).to(tl.int64)
    d3 = tl.where(vld3, e3 // E_local, 0).to(tl.int64)
    d4 = tl.where(vld4, e4 // E_local, 0).to(tl.int64)
    d5 = tl.where(vld5, e5 // E_local, 0).to(tl.int64)
    d6 = tl.where(vld6, e6 // E_local, 0).to(tl.int64)
    d7 = tl.where(vld7, e7 // E_local, 0).to(tl.int64)
    d8 = tl.where(vld8, e8 // E_local, 0).to(tl.int64)
    d9 = tl.where(vld9, e9 // E_local, 0).to(tl.int64)

    i0 = tl.where(vld0, tl.load(inv_perm_ptr + base + 0).to(tl.int64), 0)
    i1 = tl.where(vld1, tl.load(inv_perm_ptr + base + 1).to(tl.int64), 0)
    i2 = tl.where(vld2, tl.load(inv_perm_ptr + base + 2).to(tl.int64), 0)
    i3 = tl.where(vld3, tl.load(inv_perm_ptr + base + 3).to(tl.int64), 0)
    i4 = tl.where(vld4, tl.load(inv_perm_ptr + base + 4).to(tl.int64), 0)
    i5 = tl.where(vld5, tl.load(inv_perm_ptr + base + 5).to(tl.int64), 0)
    i6 = tl.where(vld6, tl.load(inv_perm_ptr + base + 6).to(tl.int64), 0)
    i7 = tl.where(vld7, tl.load(inv_perm_ptr + base + 7).to(tl.int64), 0)
    i8 = tl.where(vld8, tl.load(inv_perm_ptr + base + 8).to(tl.int64), 0)
    i9 = tl.where(vld9, tl.load(inv_perm_ptr + base + 9).to(tl.int64), 0)

    if USE_WEIGHT:
        w0 = tl.load(w_ptr + base + 0).to(tl.float32)
        w1 = tl.load(w_ptr + base + 1).to(tl.float32)
        w2 = tl.load(w_ptr + base + 2).to(tl.float32)
        w3 = tl.load(w_ptr + base + 3).to(tl.float32)
        w4 = tl.load(w_ptr + base + 4).to(tl.float32)
        w5 = tl.load(w_ptr + base + 5).to(tl.float32)
        w6 = tl.load(w_ptr + base + 6).to(tl.float32)
        w7 = tl.load(w_ptr + base + 7).to(tl.float32)
        w8 = tl.load(w_ptr + base + 8).to(tl.float32)
        w9 = tl.load(w_ptr + base + 9).to(tl.float32)
    else:
        w0 = 1.0
        w1 = 1.0
        w2 = 1.0
        w3 = 1.0
        w4 = 1.0
        w5 = 1.0
        w6 = 1.0
        w7 = 1.0
        w8 = 1.0
        w9 = 1.0

    u0 = tl.load(ptrs_dev + d0).to(tl.pointer_type(tl.uint8))
    u1 = tl.load(ptrs_dev + d1).to(tl.pointer_type(tl.uint8))
    u2 = tl.load(ptrs_dev + d2).to(tl.pointer_type(tl.uint8))
    u3 = tl.load(ptrs_dev + d3).to(tl.pointer_type(tl.uint8))
    u4 = tl.load(ptrs_dev + d4).to(tl.pointer_type(tl.uint8))
    u5 = tl.load(ptrs_dev + d5).to(tl.pointer_type(tl.uint8))
    u6 = tl.load(ptrs_dev + d6).to(tl.pointer_type(tl.uint8))
    u7 = tl.load(ptrs_dev + d7).to(tl.pointer_type(tl.uint8))
    u8 = tl.load(ptrs_dev + d8).to(tl.pointer_type(tl.uint8))
    u9 = tl.load(ptrs_dev + d9).to(tl.pointer_type(tl.uint8))

    r0 = tl.where(vld0, tl.load((u0 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i0 - tl.load(my_send_starts_ptr + d0).to(tl.int64)), 0) * H
    r1 = tl.where(vld1, tl.load((u1 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i1 - tl.load(my_send_starts_ptr + d1).to(tl.int64)), 0) * H
    r2 = tl.where(vld2, tl.load((u2 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i2 - tl.load(my_send_starts_ptr + d2).to(tl.int64)), 0) * H
    r3 = tl.where(vld3, tl.load((u3 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i3 - tl.load(my_send_starts_ptr + d3).to(tl.int64)), 0) * H
    r4 = tl.where(vld4, tl.load((u4 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i4 - tl.load(my_send_starts_ptr + d4).to(tl.int64)), 0) * H
    r5 = tl.where(vld5, tl.load((u5 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i5 - tl.load(my_send_starts_ptr + d5).to(tl.int64)), 0) * H
    r6 = tl.where(vld6, tl.load((u6 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i6 - tl.load(my_send_starts_ptr + d6).to(tl.int64)), 0) * H
    r7 = tl.where(vld7, tl.load((u7 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i7 - tl.load(my_send_starts_ptr + d7).to(tl.int64)), 0) * H
    r8 = tl.where(vld8, tl.load((u8 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i8 - tl.load(my_send_starts_ptr + d8).to(tl.int64)), 0) * H
    r9 = tl.where(vld9, tl.load((u9 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i9 - tl.load(my_send_starts_ptr + d9).to(tl.int64)), 0) * H

    p0 = (u0 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p1 = (u1 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p2 = (u2 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p3 = (u3 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p4 = (u4 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p5 = (u5 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p6 = (u6 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p7 = (u7 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p8 = (u8 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p9 = (u9 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))

    if GRID_2D:
        col = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        mask = col < H
        v0 = tl.load(p0 + r0 + col, mask=mask & vld0, other=0.0).to(tl.float32) * w0
        v4 = tl.load(p4 + r4 + col, mask=mask & vld4, other=0.0).to(tl.float32) * w4
        v1 = tl.load(p1 + r1 + col, mask=mask & vld1, other=0.0).to(tl.float32) * w1
        v5 = tl.load(p5 + r5 + col, mask=mask & vld5, other=0.0).to(tl.float32) * w5
        v2 = tl.load(p2 + r2 + col, mask=mask & vld2, other=0.0).to(tl.float32) * w2
        v6 = tl.load(p6 + r6 + col, mask=mask & vld6, other=0.0).to(tl.float32) * w6
        v3 = tl.load(p3 + r3 + col, mask=mask & vld3, other=0.0).to(tl.float32) * w3
        v7 = tl.load(p7 + r7 + col, mask=mask & vld7, other=0.0).to(tl.float32) * w7
        v8 = tl.load(p8 + r8 + col, mask=mask & vld8, other=0.0).to(tl.float32) * w8
        v9 = tl.load(p9 + r9 + col, mask=mask & vld9, other=0.0).to(tl.float32) * w9
        if USE_WEIGHT:
            total = (((v0 + v4) + (v1 + v5)) + ((v2 + v6) + (v3 + v7))) + (v8 + v9)
        else:
            s = (v0 + v4) + (v1 + v5)
            q = (v2 + v6) + (v3 + v7)
            total = (s + q) + (v8 + v9)
        total = tl.where(total == 0, 0.0, total)
        tl.store(out_ptr + token * H + col, total.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        for h_tile in tl.static_range(triton.cdiv(H, BLOCK_H)):
            col = (h_tile * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
            mask = col < H
            v0 = tl.load(p0 + r0 + col, mask=mask & vld0, other=0.0).to(tl.float32) * w0
            v4 = tl.load(p4 + r4 + col, mask=mask & vld4, other=0.0).to(tl.float32) * w4
            v1 = tl.load(p1 + r1 + col, mask=mask & vld1, other=0.0).to(tl.float32) * w1
            v5 = tl.load(p5 + r5 + col, mask=mask & vld5, other=0.0).to(tl.float32) * w5
            v2 = tl.load(p2 + r2 + col, mask=mask & vld2, other=0.0).to(tl.float32) * w2
            v6 = tl.load(p6 + r6 + col, mask=mask & vld6, other=0.0).to(tl.float32) * w6
            v3 = tl.load(p3 + r3 + col, mask=mask & vld3, other=0.0).to(tl.float32) * w3
            v7 = tl.load(p7 + r7 + col, mask=mask & vld7, other=0.0).to(tl.float32) * w7
            v8 = tl.load(p8 + r8 + col, mask=mask & vld8, other=0.0).to(tl.float32) * w8
            v9 = tl.load(p9 + r9 + col, mask=mask & vld9, other=0.0).to(tl.float32) * w9
            if USE_WEIGHT:
                total = (((v0 + v4) + (v1 + v5)) + ((v2 + v6) + (v3 + v7))) + (v8 + v9)
            else:
                s = (v0 + v4) + (v1 + v5)
                q = (v2 + v6) + (v3 + v7)
                total = (s + q) + (v8 + v9)
            total = tl.where(total == 0, 0.0, total)
            tl.store(out_ptr + token * H + col, total.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _ep_p2p_combine_k10_ep_tree_kernel(
    ptrs_dev,
    ids_ptr,
    w_ptr,
    inv_perm_ptr,
    my_send_starts_ptr,
    shared_leaves_ptr,
    out_ptr,
    num_tokens,
    H: tl.constexpr,
    E_local: tl.constexpr,
    E_total: tl.constexpr,
    MY_RANK: tl.constexpr,
    COMBINE_OFF: tl.constexpr,
    RECV_STARTS_OFF: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    UNMASKED_H: tl.constexpr,
    VIRTUAL_EP: tl.constexpr = 4,
):
    token = tl.program_id(0).to(tl.int64)
    if token >= num_tokens:
        return
    base = token * 10

    e0 = tl.load(ids_ptr + base + 0)
    e4 = tl.load(ids_ptr + base + 4)
    e1 = tl.load(ids_ptr + base + 1)
    e5 = tl.load(ids_ptr + base + 5)
    e2 = tl.load(ids_ptr + base + 2)
    e6 = tl.load(ids_ptr + base + 6)
    e3 = tl.load(ids_ptr + base + 3)
    e7 = tl.load(ids_ptr + base + 7)
    e8 = tl.load(ids_ptr + base + 8)
    e9 = tl.load(ids_ptr + base + 9)

    i0_raw = tl.load(inv_perm_ptr + base + 0).to(tl.int64)
    i4_raw = tl.load(inv_perm_ptr + base + 4).to(tl.int64)
    i1_raw = tl.load(inv_perm_ptr + base + 1).to(tl.int64)
    i5_raw = tl.load(inv_perm_ptr + base + 5).to(tl.int64)
    i2_raw = tl.load(inv_perm_ptr + base + 2).to(tl.int64)
    i6_raw = tl.load(inv_perm_ptr + base + 6).to(tl.int64)
    i3_raw = tl.load(inv_perm_ptr + base + 3).to(tl.int64)
    i7_raw = tl.load(inv_perm_ptr + base + 7).to(tl.int64)
    i8_raw = tl.load(inv_perm_ptr + base + 8).to(tl.int64)
    i9_raw = tl.load(inv_perm_ptr + base + 9).to(tl.int64)

    vld0 = (e0 >= 0) & (e0 < E_total) & (i0_raw >= 0)
    vld4 = (e4 >= 0) & (e4 < E_total) & (i4_raw >= 0)
    vld1 = (e1 >= 0) & (e1 < E_total) & (i1_raw >= 0)
    vld5 = (e5 >= 0) & (e5 < E_total) & (i5_raw >= 0)
    vld2 = (e2 >= 0) & (e2 < E_total) & (i2_raw >= 0)
    vld6 = (e6 >= 0) & (e6 < E_total) & (i6_raw >= 0)
    vld3 = (e3 >= 0) & (e3 < E_total) & (i3_raw >= 0)
    vld7 = (e7 >= 0) & (e7 < E_total) & (i7_raw >= 0)
    vld8 = (e8 >= 0) & (e8 < E_total) & (i8_raw >= 0)
    vld9 = (e9 >= 0) & (e9 < E_total) & (i9_raw >= 0)

    experts_per_leaf = E_total // VIRTUAL_EP
    o0 = _ep_leaf_bucket(e0, vld0, experts_per_leaf)
    o4 = _ep_leaf_bucket(e4, vld4, experts_per_leaf)
    o1 = _ep_leaf_bucket(e1, vld1, experts_per_leaf)
    o5 = _ep_leaf_bucket(e5, vld5, experts_per_leaf)
    o2 = _ep_leaf_bucket(e2, vld2, experts_per_leaf)
    o6 = _ep_leaf_bucket(e6, vld6, experts_per_leaf)
    o3 = _ep_leaf_bucket(e3, vld3, experts_per_leaf)
    o7 = _ep_leaf_bucket(e7, vld7, experts_per_leaf)
    o8 = _ep_leaf_bucket(e8, vld8, experts_per_leaf)
    o9 = _ep_leaf_bucket(e9, vld9, experts_per_leaf)

    d0 = tl.where(vld0, e0 // E_local, 0).to(tl.int64)
    d4 = tl.where(vld4, e4 // E_local, 0).to(tl.int64)
    d1 = tl.where(vld1, e1 // E_local, 0).to(tl.int64)
    d5 = tl.where(vld5, e5 // E_local, 0).to(tl.int64)
    d2 = tl.where(vld2, e2 // E_local, 0).to(tl.int64)
    d6 = tl.where(vld6, e6 // E_local, 0).to(tl.int64)
    d3 = tl.where(vld3, e3 // E_local, 0).to(tl.int64)
    d7 = tl.where(vld7, e7 // E_local, 0).to(tl.int64)
    d8 = tl.where(vld8, e8 // E_local, 0).to(tl.int64)
    d9 = tl.where(vld9, e9 // E_local, 0).to(tl.int64)

    i0 = tl.where(vld0, i0_raw, 0)
    i4 = tl.where(vld4, i4_raw, 0)
    i1 = tl.where(vld1, i1_raw, 0)
    i5 = tl.where(vld5, i5_raw, 0)
    i2 = tl.where(vld2, i2_raw, 0)
    i6 = tl.where(vld6, i6_raw, 0)
    i3 = tl.where(vld3, i3_raw, 0)
    i7 = tl.where(vld7, i7_raw, 0)
    i8 = tl.where(vld8, i8_raw, 0)
    i9 = tl.where(vld9, i9_raw, 0)

    w0 = tl.load(w_ptr + base + 0).to(tl.float32)
    w4 = tl.load(w_ptr + base + 4).to(tl.float32)
    w1 = tl.load(w_ptr + base + 1).to(tl.float32)
    w5 = tl.load(w_ptr + base + 5).to(tl.float32)
    w2 = tl.load(w_ptr + base + 2).to(tl.float32)
    w6 = tl.load(w_ptr + base + 6).to(tl.float32)
    w3 = tl.load(w_ptr + base + 3).to(tl.float32)
    w7 = tl.load(w_ptr + base + 7).to(tl.float32)
    w8 = tl.load(w_ptr + base + 8).to(tl.float32)
    w9 = tl.load(w_ptr + base + 9).to(tl.float32)

    u0 = tl.load(ptrs_dev + d0).to(tl.pointer_type(tl.uint8))
    u4 = tl.load(ptrs_dev + d4).to(tl.pointer_type(tl.uint8))
    u1 = tl.load(ptrs_dev + d1).to(tl.pointer_type(tl.uint8))
    u5 = tl.load(ptrs_dev + d5).to(tl.pointer_type(tl.uint8))
    u2 = tl.load(ptrs_dev + d2).to(tl.pointer_type(tl.uint8))
    u6 = tl.load(ptrs_dev + d6).to(tl.pointer_type(tl.uint8))
    u3 = tl.load(ptrs_dev + d3).to(tl.pointer_type(tl.uint8))
    u7 = tl.load(ptrs_dev + d7).to(tl.pointer_type(tl.uint8))
    u8 = tl.load(ptrs_dev + d8).to(tl.pointer_type(tl.uint8))
    u9 = tl.load(ptrs_dev + d9).to(tl.pointer_type(tl.uint8))

    r0 = tl.where(vld0, tl.load((u0 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i0 - tl.load(my_send_starts_ptr + d0).to(tl.int64)), 0) * H
    r4 = tl.where(vld4, tl.load((u4 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i4 - tl.load(my_send_starts_ptr + d4).to(tl.int64)), 0) * H
    r1 = tl.where(vld1, tl.load((u1 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i1 - tl.load(my_send_starts_ptr + d1).to(tl.int64)), 0) * H
    r5 = tl.where(vld5, tl.load((u5 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i5 - tl.load(my_send_starts_ptr + d5).to(tl.int64)), 0) * H
    r2 = tl.where(vld2, tl.load((u2 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i2 - tl.load(my_send_starts_ptr + d2).to(tl.int64)), 0) * H
    r6 = tl.where(vld6, tl.load((u6 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i6 - tl.load(my_send_starts_ptr + d6).to(tl.int64)), 0) * H
    r3 = tl.where(vld3, tl.load((u3 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i3 - tl.load(my_send_starts_ptr + d3).to(tl.int64)), 0) * H
    r7 = tl.where(vld7, tl.load((u7 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i7 - tl.load(my_send_starts_ptr + d7).to(tl.int64)), 0) * H
    r8 = tl.where(vld8, tl.load((u8 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i8 - tl.load(my_send_starts_ptr + d8).to(tl.int64)), 0) * H
    r9 = tl.where(vld9, tl.load((u9 + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64) + (i9 - tl.load(my_send_starts_ptr + d9).to(tl.int64)), 0) * H

    p0 = (u0 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p4 = (u4 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p1 = (u1 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p5 = (u5 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p2 = (u2 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p6 = (u6 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p3 = (u3 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p7 = (u7 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p8 = (u8 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
    p9 = (u9 + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))

    same_04 = (o0 == o4) & (o0 >= 0)
    same_15 = (o1 == o5) & (o1 >= 0)
    same_26 = (o2 == o6) & (o2 >= 0)
    same_37 = (o3 == o7) & (o3 >= 0)
    same_89 = (o8 == o9) & (o8 >= 0)
    a_own = o2
    b_own = tl.where(same_26, -1, o6)

    for h_tile in range(triton.cdiv(H, BLOCK_H)):
        col = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
        col64 = col.to(tl.int64)
        row_off = token * H + col64
        mask = col < H
        if UNMASKED_H:
            x0 = tl.load(p0 + r0 + col64, mask=o0 >= 0, other=0.0)
            x4 = tl.load(p4 + r4 + col64, mask=o4 >= 0, other=0.0)
            x1 = tl.load(p1 + r1 + col64, mask=o1 >= 0, other=0.0)
            x5 = tl.load(p5 + r5 + col64, mask=o5 >= 0, other=0.0)
            x2 = tl.load(p2 + r2 + col64, mask=o2 >= 0, other=0.0)
            x6 = tl.load(p6 + r6 + col64, mask=o6 >= 0, other=0.0)
            x3 = tl.load(p3 + r3 + col64, mask=o3 >= 0, other=0.0)
            x7 = tl.load(p7 + r7 + col64, mask=o7 >= 0, other=0.0)
            x8 = tl.load(p8 + r8 + col64, mask=o8 >= 0, other=0.0)
            x9 = tl.load(p9 + r9 + col64, mask=o9 >= 0, other=0.0)
        else:
            x0 = tl.load(p0 + r0 + col64, mask=mask & (o0 >= 0), other=0.0)
            x4 = tl.load(p4 + r4 + col64, mask=mask & (o4 >= 0), other=0.0)
            x1 = tl.load(p1 + r1 + col64, mask=mask & (o1 >= 0), other=0.0)
            x5 = tl.load(p5 + r5 + col64, mask=mask & (o5 >= 0), other=0.0)
            x2 = tl.load(p2 + r2 + col64, mask=mask & (o2 >= 0), other=0.0)
            x6 = tl.load(p6 + r6 + col64, mask=mask & (o6 >= 0), other=0.0)
            x3 = tl.load(p3 + r3 + col64, mask=mask & (o3 >= 0), other=0.0)
            x7 = tl.load(p7 + r7 + col64, mask=mask & (o7 >= 0), other=0.0)
            x8 = tl.load(p8 + r8 + col64, mask=mask & (o8 >= 0), other=0.0)
            x9 = tl.load(p9 + r9 + col64, mask=mask & (o9 >= 0), other=0.0)
        res = _ep_tree_k10_compact_reduce(
            x0, x4, x1, x5, x2, x6, x3, x7, x8, x9,
            w0, w4, w1, w5, w2, w6, w3, w7, w8, w9,
            o0, o4, o1, o5, o2, o6, o3, o7, o8, o9,
            same_04, same_15, same_26, same_37, same_89, a_own, b_own,
            shared_leaves_ptr, row_off, mask, num_tokens, H, BLOCK_H, HAS_SHARED, UNMASKED_H,
            VIRTUAL_EP=VIRTUAL_EP,
        )
        if UNMASKED_H:
            tl.store(out_ptr + row_off, res.to(out_ptr.dtype.element_ty))
        else:
            tl.store(out_ptr + row_off, res.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _ep_p2p_combine_generic_kernel(
    ptrs_dev,
    ids_ptr,
    w_ptr,
    inv_perm_ptr,
    my_send_starts_ptr,
    out_ptr,
    num_tokens,
    H: tl.constexpr,
    K_TOP: tl.constexpr,
    E_local: tl.constexpr,
    E_total: tl.constexpr,
    MY_RANK: tl.constexpr,
    COMBINE_OFF: tl.constexpr,
    RECV_STARTS_OFF: tl.constexpr,
    BLOCK_H: tl.constexpr,
    USE_WEIGHT: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    if token >= num_tokens:
        return
    col = (tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
    mask = col < H
    total = tl.zeros((BLOCK_H,), dtype=tl.float32)
    base = token * K_TOP
    for k in tl.static_range(K_TOP):
        eid = tl.load(ids_ptr + base + k)
        vld = (eid >= 0) & (eid < E_total)
        d = tl.where(vld, eid // E_local, 0).to(tl.int64)
        inv = tl.where(vld, tl.load(inv_perm_ptr + base + k).to(tl.int64), 0)
        w = tl.load(w_ptr + base + k).to(tl.float32) if USE_WEIGHT else 1.0
        u = tl.load(ptrs_dev + d).to(tl.pointer_type(tl.uint8))
        rs = tl.load((u + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK).to(tl.int64)
        ss = tl.load(my_send_starts_ptr + d).to(tl.int64)
        r = tl.where(vld, rs + (inv - ss), 0) * H
        p = (u + COMBINE_OFF).to(tl.pointer_type(tl.bfloat16))
        v = tl.load(p + r + col, mask=mask & vld, other=0.0).to(tl.float32) * w
        total += v
    total = tl.where(total == 0, 0.0, total)
    tl.store(out_ptr + token * H + col, total.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _ep_p2p_gather_droute_kernel(
    ptrs_dev,
    ids_ptr,
    inv_perm_ptr,
    my_send_starts_ptr,
    droute_out_ptr,
    num_slots,
    droute_off,
    E_local: tl.constexpr,
    E_total: tl.constexpr,
    MY_RANK: tl.constexpr,
    RECV_STARTS_OFF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    slot = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = slot < num_slots
    eid = tl.load(ids_ptr + slot, mask=mask, other=-1)
    vld = mask & (eid >= 0) & (eid < E_total)
    d = tl.where(vld, eid // E_local, 0).to(tl.int64)
    inv = tl.load(inv_perm_ptr + slot, mask=vld, other=0).to(tl.int64)
    u = tl.load(ptrs_dev + d, mask=vld, other=0).to(tl.pointer_type(tl.uint8))
    rs = tl.load((u + RECV_STARTS_OFF).to(tl.pointer_type(tl.int32)) + MY_RANK, mask=vld, other=0).to(tl.int64)
    ss = tl.load(my_send_starts_ptr + d, mask=vld, other=0).to(tl.int64)
    r = tl.where(vld, rs + (inv - ss), 0)
    off64 = droute_off + tl.zeros((), dtype=tl.int64)
    p = (u + off64).to(tl.pointer_type(tl.float32))
    val = tl.load(p + r, mask=vld, other=0.0)
    tl.store(droute_out_ptr + slot, val.to(droute_out_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# NCCL Fallback Pack / Unpack / Combine Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _ep_pack_dispatch_kernel(
    x_ptr,
    ids_ptr,
    w_ptr,
    send_slots_ptr,
    packed_bf16_ptr,
    packed_i32_ptr,
    packed_f32_ptr,
    n_send,
    H: tl.constexpr,
    K_TOP: tl.constexpr,
    E_local: tl.constexpr,
    PACKED_STRIDE_BF16: tl.constexpr,
    PACKED_STRIDE_32B: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    if row >= n_send:
        return
    slot = tl.load(send_slots_ptr + row).to(tl.int64)
    tok = slot // K_TOP
    cols = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    mask = cols < H
    vals = tl.load(x_ptr + tok * H + cols, mask=mask, other=0.0)
    tl.store(packed_bf16_ptr + row * PACKED_STRIDE_BF16 + cols, vals, mask=mask)
    if pid_h == 0:
        local_eid = (tl.load(ids_ptr + slot) % E_local).to(tl.int32)
        meta_base = row * PACKED_STRIDE_32B + (H // 2)
        tl.store(packed_i32_ptr + meta_base, local_eid)
        if HAS_WEIGHT:
            w_val = tl.load(w_ptr + slot).to(tl.float32)
            tl.store(packed_f32_ptr + meta_base + 1, w_val)


@triton.jit
def _ep_unpack_dispatch_kernel(
    packed_bf16_ptr,
    packed_i32_ptr,
    packed_f32_ptr,
    x_recv_ptr,
    eids_recv_ptr,
    w_recv_ptr,
    n_recv,
    H: tl.constexpr,
    PACKED_STRIDE_BF16: tl.constexpr,
    PACKED_STRIDE_32B: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNPACK_WEIGHT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    if row >= n_recv:
        return
    cols = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    mask = cols < H
    vals = tl.load(packed_bf16_ptr + row * PACKED_STRIDE_BF16 + cols, mask=mask, other=0.0)
    tl.store(x_recv_ptr + row * H + cols, vals, mask=mask)
    if pid_h == 0:
        meta_base = row * PACKED_STRIDE_32B + (H // 2)
        tl.store(eids_recv_ptr + row, tl.load(packed_i32_ptr + meta_base))
        if UNPACK_WEIGHT:
            tl.store(w_recv_ptr + row, tl.load(packed_f32_ptr + meta_base + 1))


@triton.jit
def _ep_gather_rows_by_slot_kernel(
    src_ptr,
    send_slots_ptr,
    dst_ptr,
    n_send,
    H: tl.constexpr,
    K_TOP: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    if row >= n_send:
        return
    tok = tl.load(send_slots_ptr + row).to(tl.int64) // K_TOP
    cols = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    mask = cols < H
    vals = tl.load(src_ptr + tok * H + cols, mask=mask, other=0.0)
    tl.store(dst_ptr + row * H + cols, vals, mask=mask)


@triton.jit
def _ep_pack_bwd_kernel(
    dx_ptr,
    droute_ptr,
    packed_bf16_ptr,
    packed_f32_ptr,
    n_recv,
    H: tl.constexpr,
    PACKED_STRIDE_BF16: tl.constexpr,
    PACKED_STRIDE_32B: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    if row >= n_recv:
        return
    cols = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    mask = cols < H
    vals = tl.load(dx_ptr + row * H + cols, mask=mask, other=0.0)
    tl.store(packed_bf16_ptr + row * PACKED_STRIDE_BF16 + cols, vals, mask=mask)
    if pid_h == 0:
        tl.store(
            packed_f32_ptr + row * PACKED_STRIDE_32B + (H // 2),
            tl.load(droute_ptr + row).to(tl.float32),
        )


@triton.jit
def _ep_unpack_bwd_kernel(
    packed_bf16_ptr,
    packed_f32_ptr,
    dx_back_ptr,
    droute_back_ptr,
    n_send,
    H: tl.constexpr,
    PACKED_STRIDE_BF16: tl.constexpr,
    PACKED_STRIDE_32B: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    if row >= n_send:
        return
    cols = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    mask = cols < H
    vals = tl.load(packed_bf16_ptr + row * PACKED_STRIDE_BF16 + cols, mask=mask, other=0.0)
    tl.store(dx_back_ptr + row * H + cols, vals, mask=mask)
    if pid_h == 0:
        tl.store(
            droute_back_ptr + row,
            tl.load(packed_f32_ptr + row * PACKED_STRIDE_32B + (H // 2)),
        )


@triton.jit(do_not_specialize=["num_slots", "max_back_rows"])
def _ep_scatter_droute_kernel(
    droute_back_ptr,
    inv_perm_ptr,
    droute_out_ptr,
    num_slots,
    BLOCK: tl.constexpr,
    max_back_rows=-1,
):
    slot = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = slot < num_slots
    eff_back = tl.where(
        max_back_rows >= 0,
        max_back_rows + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )
    idx = tl.load(inv_perm_ptr + slot, mask=mask, other=-1).to(tl.int64)
    in_bounds = (idx >= 0) & (idx < eff_back)
    tl.device_assert(
        in_bounds | (idx == -1),
        "ep_scatter_droute: inv_perm out of bounds",
        mask=mask,
    )
    valid = mask & in_bounds
    safe_idx = tl.where(valid, idx, 0)
    val = tl.load(droute_back_ptr + safe_idx, mask=valid, other=0.0)
    tl.store(droute_out_ptr + slot, val.to(droute_out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["max_back_rows"])
def _ep_combine_dx_generic_kernel(
    dx_back_ptr,
    inv_perm_ptr,
    dx_out_ptr,
    H: tl.constexpr,
    K_TOP: tl.constexpr,
    BLOCK_H: tl.constexpr,
    max_back_rows=-1,
):
    token = tl.program_id(0).to(tl.int64)
    col = (tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
    mask = col < H
    eff_back = tl.where(
        max_back_rows >= 0,
        max_back_rows + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )
    total = tl.zeros((BLOCK_H,), dtype=tl.float32)
    base = token * K_TOP
    for k in tl.static_range(K_TOP):
        idx = tl.load(inv_perm_ptr + base + k).to(tl.int64)
        valid = (idx >= 0) & (idx < eff_back)
        tl.device_assert(
            valid | (idx == -1),
            "ep_combine_dx_generic: inv_perm out of bounds",
        )
        safe_idx = tl.where(valid, idx, 0)
        total += tl.load(dx_back_ptr + safe_idx * H + col, mask=mask & valid, other=0.0).to(tl.float32)
    tl.store(dx_out_ptr + token * H + col, total.to(dx_out_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# Validation & Dispatch Helpers
# ---------------------------------------------------------------------------


def _resolve_ep_rank_world(ep_group: dist.ProcessGroup | None) -> tuple[int, int]:
    if ep_group is None:
        return 0, 1
    return dist.get_rank(ep_group), dist.get_world_size(ep_group)


from ..fp8.quant import (
    extract_fp8_weight_for_deepgemm as _extract_fp8_weight_for_deepgemm,
    is_fp8_weight_carrier as _is_fp8_weight_wrapper,
)


def _weight_grad_dtype(weight: Any) -> torch.dtype:
    """Return gradient dtype for a BF16/FP32 tensor or FP8 weight wrapper."""
    if _is_fp8_weight_wrapper(weight):
        dt = getattr(weight, "grad_dtype", getattr(weight, "dtype", torch.bfloat16))
        return torch.bfloat16 if dt in (torch.float8_e4m3fn, torch.uint8) else dt
    return weight.dtype


def _zero_weight_grad(weight: Any, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Allocate a zero weight gradient without invoking unsupported ``zeros_like`` on FP8 wrappers."""
    dt = _weight_grad_dtype(weight) if dtype is None else dtype
    dev = weight.qdata.device if _is_fp8_weight_wrapper(weight) else weight.device
    return torch.zeros(tuple(weight.shape), dtype=dt, device=dev)


def _extract_k8_ep_tree_leaves_from_combine_fn(
    combine_fn: Callable[..., torch.Tensor] | None,
) -> int:
    """Detect canonical ``K=8`` EP-tree combine partials (e.g. ``partial(*_combine_k8_ep_tree, ep_tree_leaves=L)``)."""
    if combine_fn is None or not isinstance(combine_fn, functools.partial):
        return 0
    fn_name = getattr(combine_fn.func, "__name__", "")
    kw = combine_fn.keywords or {}
    if (
        (fn_name == "combine_k8_ep_tree" or fn_name.endswith("_combine_k8_ep_tree"))
        and not combine_fn.args
        and set(kw.keys()) == {"ep_tree_leaves"}
    ):
        leaves = kw["ep_tree_leaves"]
        if isinstance(leaves, int) and not isinstance(leaves, bool) and leaves in (2, 4, 8):
            return int(leaves)
    return 0


def _extract_k6_ep_tree_leaves_from_combine_fn(
    combine_fn: Callable[..., torch.Tensor] | None,
) -> int:
    """Detect canonical ``K=6`` EP-tree combine partials (e.g. ``partial(*_combine_k6_ep_tree, ep_tree_leaves=L)``)."""
    if combine_fn is None or not isinstance(combine_fn, functools.partial):
        return 0
    fn_name = getattr(combine_fn.func, "__name__", "")
    kw = combine_fn.keywords or {}
    if (
        (fn_name == "combine_k6_ep_tree" or fn_name.endswith("_combine_k6_ep_tree"))
        and not combine_fn.args
        and set(kw.keys()) == {"ep_tree_leaves"}
    ):
        leaves = kw["ep_tree_leaves"]
        if isinstance(leaves, int) and not isinstance(leaves, bool) and leaves in (2, 4, 8):
            return int(leaves)
    return 0


def _validate_ep_inputs(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    allow_fp8_weights: bool = False,
) -> tuple[int, int, int, int, int, torch.Tensor]:
    if hidden_states.ndim != 2 or topk_ids.ndim != 2 or topk_weights.shape != topk_ids.shape:
        raise ValueError("EP All-to-All MoE requires [M, H] hidden_states and matching [M, K] routes")
    m_local, hidden = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    top_k = int(topk_ids.shape[1])
    if hidden % 2 != 0:
        raise ValueError("EP All-to-All MoE requires even hidden dimension")
    if gate_up_weight.ndim != 3 or down_weight.ndim != 3:
        raise ValueError("EP All-to-All MoE requires 3D expert weight tensors")
    local_experts = int(gate_up_weight.shape[0])
    inter = int(down_weight.shape[2])
    if (
        gate_up_weight.shape != (local_experts, 2 * inter, hidden)
        or down_weight.shape != (local_experts, hidden, inter)
    ):
        raise ValueError("EP All-to-All MoE weight geometry mismatch")
    if hidden_states.dtype != torch.bfloat16 or not hidden_states.is_cuda or not hidden_states.is_contiguous():
        raise ValueError("EP All-to-All MoE requires contiguous CUDA BF16 hidden/weight tensors")
    for weight in (gate_up_weight, down_weight):
        if _is_fp8_weight_wrapper(weight):
            if not allow_fp8_weights:
                raise ValueError("FP8 expert weight wrappers require fp8_w8a8=True")
            qdata = weight.qdata
            if not qdata.is_cuda or not qdata.is_contiguous():
                raise ValueError("FP8 expert weight wrappers require contiguous CUDA qdata")
        elif weight.dtype != torch.bfloat16 or not weight.is_cuda or not weight.is_contiguous():
            raise ValueError("EP All-to-All MoE requires contiguous CUDA BF16 hidden/weight tensors")
    dev = hidden_states.device
    if (
        not topk_weights.is_cuda
        or not topk_weights.is_contiguous()
        or topk_weights.device != dev
        or topk_weights.dtype not in (torch.float32, torch.bfloat16)
        or not topk_ids.is_cuda
        or not topk_ids.is_contiguous()
        or topk_ids.device != dev
        or topk_ids.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("EP All-to-All MoE requires contiguous CUDA route tensors on matching device")
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    return m_local, hidden, inter, local_experts, top_k, topk_ids


def _validate_ep_tree_args(
    ep_tree_leaves: int,
    shared_leaves: torch.Tensor | None,
    *,
    m_local: int,
    hidden: int,
    top_k: int,
    e_total: int,
    device: torch.device,
    dtype: torch.dtype,
) -> int:
    if top_k == 6 and shared_leaves is not None:
        leaves = _validate_ep_tree_combine_args(
            ep_tree_leaves,
            None,
            m=m_local,
            hidden=hidden,
            top_k=top_k,
            num_experts=e_total,
            expert_offset=0,
            device=device,
            dtype=dtype,
            require_cuda=False,
            supported_top_k=(6, 8, 10),
        )
        if leaves == 0:
            raise ValueError("shared_leaves requires ep_tree_leaves in (2, 4, 8)")
        if (
            shared_leaves.shape != (leaves, m_local, hidden)
            or shared_leaves.dtype != dtype
            or shared_leaves.device != device
            or not shared_leaves.is_contiguous()
        ):
            raise ValueError(
                f"shared_leaves must be a contiguous [{leaves}, M, H] tensor matching routed"
            )
        return leaves
    return _validate_ep_tree_combine_args(
        ep_tree_leaves,
        shared_leaves,
        m=m_local,
        hidden=hidden,
        top_k=top_k,
        num_experts=e_total,
        expert_offset=0,
        device=device,
        dtype=dtype,
        require_cuda=False,
        supported_top_k=(6, 8, 10),
    )


def _can_use_direct_quack_dedup(
    device: torch.device,
    hidden: int,
    inter: int,
    local_experts: int,
) -> bool:
    return (
        _HAS_QUACK_SM100
        and _HAS_QUACK_BWD
        and is_sm100(device)
        and hidden >= 512
        and inter >= 256
        and hidden % 8 == 0
        and inter % 8 == 0
        and local_experts <= 512
    )


# ---------------------------------------------------------------------------
# Regime 1: Single-Shot P2P Helpers (Zero Host Sync, CUDA-Graph Capturable)
# ---------------------------------------------------------------------------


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
    if top_k == 6 and ep_tree_leaves > 0 and use_weight:
        k6_block_h = 512 if hidden >= 512 else min(256, max(16, triton.next_power_of_2(hidden)))
        k6_grid = (m_local, triton.cdiv(hidden, k6_block_h))
        sh_buf = shared_leaves if shared_leaves is not None else _get_dummy_bf16_1(out_buf.device)
        _ep_p2p_combine_k6_ep_tree_kernel[k6_grid](
            slot_ptrs_dev,
            topk_ids.view(-1),
            topk_weights.view(-1),
            inv_perm,
            send_starts_i32,
            sh_buf,
            out_buf,
            m_local,
            H=hidden,
            E_local=local_experts,
            E_total=e_total,
            MY_RANK=ws.rank,
            COMBINE_OFF=combine_off,
            RECV_STARTS_OFF=_META_RECV_STARTS_OFF,
            BLOCK_H=k6_block_h,
            HAS_SHARED=(shared_leaves is not None),
            VIRTUAL_EP=ep_tree_leaves,
            num_warps=4,
            enable_fp_fusion=False,
        )
    elif top_k == 6:
        grid_2d = m_local <= 32
        block_h = 512 if grid_2d else min(1024, max(16, triton.next_power_of_2(hidden)))
        grid = (m_local, triton.cdiv(hidden, block_h)) if grid_2d else (m_local,)
        _ep_p2p_combine_k6_kernel[grid](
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
    elif top_k == 8 and ep_tree_leaves > 0 and use_weight:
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


def _p2p_single_dispatch_forward(
    ws: _SymmEPWorkspace,
    disp_slot: int,
    comb_slot: int,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    local_experts: int,
    ep_size: int,
    need_weights: bool,
    n_buf: int,
    own_outputs: bool,
):
    dev = hidden_states.device
    m_local, hidden = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    top_k = int(topk_ids.shape[1])
    num_slots = m_local * top_k
    e_total = ep_size * local_experts
    packed_stride_bf16 = ((hidden + 7) // 8) * 8 + 8
    packed_stride_32b = packed_stride_bf16 // 2
    block_h = min(1024, max(16, triton.next_power_of_2(hidden)))
    grid_h = triton.cdiv(hidden, block_h)
    ep_bins = max(4, triton.next_power_of_2(ep_size + 1))
    ep_pow2 = max(2, triton.next_power_of_2(ep_size))

    if not own_outputs:
        ws.ensure_single_scratch(max(1, num_slots, n_buf), hidden)

    inv_perm = (
        torch.empty((num_slots,), dtype=torch.int32, device=dev)
        if own_outputs else ws.single_inv_perm[:num_slots]
    )
    disp_bytes = max(1, num_slots) * packed_stride_bf16 * 2
    disp_bf16 = ws.payload_u8[disp_slot][:disp_bytes].view(torch.bfloat16).view(max(1, num_slots), packed_stride_bf16)
    disp_i32 = disp_bf16.view(torch.int32)
    disp_f32 = disp_bf16.view(torch.float32)
    send_counts_i32 = ws.send_counts_i32[disp_slot]
    send_starts_i32 = ws.send_starts_i32[disp_slot]
    disp_ptrs_dev = ws.slot_ptrs_dev[disp_slot]

    if num_slots == 0:
        _ep_p2p_zero_meta_kernel[(1,)](
            send_counts_i32, send_starts_i32, ep_size=ep_size, EP_POW2=ep_pow2, num_warps=1,
        )
    elif m_local == 1 and num_slots <= 64:
        slots_pow2 = max(64, triton.next_power_of_2(num_slots))
        _ep_p2p_tiny_bucket_and_pack_m1_kernel[(1,)](
            hidden_states,
            topk_ids.view(-1),
            topk_weights.view(-1),
            send_counts_i32,
            send_starts_i32,
            inv_perm,
            disp_bf16,
            disp_i32,
            disp_f32,
            num_slots,
            H=hidden,
            K_TOP=top_k,
            E_local=local_experts,
            E_total=e_total,
            ep_size=ep_size,
            PACKED_STRIDE_BF16=packed_stride_bf16,
            PACKED_STRIDE_32B=packed_stride_32b,
            SLOTS_POW2=slots_pow2,
            EP_BINS=ep_bins,
            BLOCK_H=block_h,
            HAS_WEIGHT=need_weights,
            num_warps=4,
        )
    elif num_slots <= 1024:
        slots_pow2 = max(64, triton.next_power_of_2(num_slots))
        _ep_p2p_bucket_single_i32_kernel[(1,)](
            topk_ids.view(-1),
            send_counts_i32,
            send_starts_i32,
            ws.n_send_dev,
            inv_perm,
            num_slots,
            E_local=local_experts,
            E_total=e_total,
            ep_size=ep_size,
            SLOTS_POW2=slots_pow2,
            EP_BINS=ep_bins,
            num_warps=4,
        )
        _ep_p2p_pack_from_inv_kernel[(m_local, grid_h)](
            hidden_states,
            topk_ids.view(-1),
            topk_weights.view(-1),
            inv_perm,
            disp_bf16,
            disp_i32,
            disp_f32,
            m_local,
            H=hidden,
            K_TOP=top_k,
            E_local=local_experts,
            PACKED_STRIDE_BF16=packed_stride_bf16,
            PACKED_STRIDE_32B=packed_stride_32b,
            BLOCK_H=block_h,
            HAS_META=True,
            HAS_WEIGHT=need_weights,
            num_warps=4,
        )
    else:
        spb = 256 if num_slots <= 16384 else 512
        n_tiles = triton.cdiv(num_slots, spb)
        tile_counts = torch.empty((n_tiles, ep_size), dtype=torch.int32, device=dev)
        block_t = min(64, max(2, triton.next_power_of_2(n_tiles)))
        _ep_bucket_hist_kernel[(n_tiles,)](
            topk_ids.view(-1), tile_counts, num_slots,
            E_local=local_experts, E_total=e_total, ep_size=ep_size,
            SLOTS_PER_TILE=spb, EP_BINS=ep_bins,
        )
        _ep_bucket_scan_kernel[(1,)](
            tile_counts, send_starts_i32, send_counts_i32, n_tiles,
            ep_size=ep_size, EP_POW2=ep_pow2, BLOCK_T=block_t,
            COUNTS_I32=True, num_warps=4,
        )
        _ep_bucket_scatter_kernel[(n_tiles,)](
            topk_ids.view(-1), tile_counts, send_starts_i32, inv_perm, ws.single_send_slots,
            num_slots, E_local=local_experts, E_total=e_total, ep_size=ep_size,
            SLOTS_PER_BLOCK=spb, STORE_SEND_SLOTS=False,
        )
        del tile_counts
        _ep_p2p_pack_from_inv_kernel[(m_local, grid_h)](
            hidden_states,
            topk_ids.view(-1),
            topk_weights.view(-1),
            inv_perm,
            disp_bf16,
            disp_i32,
            disp_f32,
            m_local,
            H=hidden,
            K_TOP=top_k,
            E_local=local_experts,
            PACKED_STRIDE_BF16=packed_stride_bf16,
            PACKED_STRIDE_32B=packed_stride_32b,
            BLOCK_H=block_h,
            HAS_META=True,
            HAS_WEIGHT=need_weights,
            num_warps=4,
        )

    ws.pool.barrier(channel=0)

    if own_outputs:
        x_recv = torch.empty((n_buf, hidden), dtype=torch.bfloat16, device=dev)
        eids_recv = torch.empty((n_buf,), dtype=torch.int32, device=dev)
        w_recv = torch.empty((n_buf,), dtype=torch.float32, device=dev) if need_weights else None
    else:
        x_recv = ws.single_x_recv_flat[: n_buf * hidden].view(n_buf, hidden)
        eids_recv = ws.single_eids_recv[:n_buf]
        w_recv = ws.single_w_recv[:n_buf] if need_weights else None

    if n_buf > 0:
        _ep_p2p_gather_dispatch_kernel[(n_buf, grid_h)](
            disp_ptrs_dev,
            ws.recv_starts_symm_i32[comb_slot],
            eids_recv,
            x_recv,
            w_recv if w_recv is not None else eids_recv,
            n_buf,
            H=hidden,
            MY_RANK=ws.rank,
            EP_SIZE=ep_size,
            EP_POW2=ep_pow2,
            SEND_COUNTS_OFF=_META_SEND_COUNTS_OFF,
            SEND_STARTS_OFF=_META_SEND_STARTS_OFF,
            DISPATCH_OFF=_WS_DISPATCH_OFF,
            PACKED_STRIDE_BF16=packed_stride_bf16,
            PACKED_STRIDE_32B=packed_stride_32b,
            BLOCK_H=block_h,
            UNPACK_META=True,
            UNPACK_WEIGHT=need_weights,
            num_warps=4,
        )

    return x_recv, eids_recv, w_recv, inv_perm


# ---------------------------------------------------------------------------
# Regime 2: Streaming Deduplicated P2P Wave Helpers (Zero Host Sync, <=40 MiB)
# ---------------------------------------------------------------------------


def _stream_wave_plan(
    m_per_rank: tuple[int, ...],
    rank: int,
    top_k: int,
    *,
    valid_slots_per_rank: tuple[int, ...] | None = None,
    device: torch.device | None = None,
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
    wave_max_slots = _effective_stream_wave_max_slots(device)
    num_waves = max(1, (max(1, total_slots_est) + wave_max_slots - 1) // wave_max_slots)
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


def _quant_pack_local_fp8_rows(
    ws: _SymmEPWorkspace,
    src_bf16: torch.Tensor,
    dst_packed_u8: torch.Tensor,
    *,
    m_w: int,
    hidden: int,
    row_bytes_fp8: int,
    row_i32_fp8: int,
    a1_s_cols_fp8: int,
    cold_sync: bool,
    is_capturing: bool,
    fallback_compile_dst: torch.Tensor | None = None,
    amax_floor: float = _FP8_EP_FWD_AMAX_FLOOR,
) -> None:
    """Quantize local BF16 rows (1x128 UE8M0) once into 32B-aligned packed FP8+scale rows."""
    dev = src_bf16.device
    dev_idx = -1 if dev.index is None else int(dev.index)
    s_ptr = torch.cuda.current_stream(dev).cuda_stream if dev.type == "cuda" else 0
    floor_f = float(amax_floor)
    use_cute_qpack = (
        is_sm100(dev)
        and src_bf16.dtype == torch.bfloat16
        and src_bf16.is_contiguous()
        and dst_packed_u8.dtype == torch.uint8
        and dst_packed_u8.is_contiguous()
        and hidden > 0
        and (hidden % 128 == 0)
        and (row_bytes_fp8 % 32 == 0)
        and (m_w == 0 or (src_bf16.data_ptr() % 32 == 0 and dst_packed_u8.data_ptr() % 16 == 0))
    )
    if use_cute_qpack:
        if m_w > 0:
            grid_qp = max(1, min((m_w + 7) // 8, 65536))
            with torch.cuda.device(dev):
                _get_sm100_fp8_ep_quant_pack_local_runner(amax_floor=floor_f)(
                    ws.dummy_u8,
                    src_bf16.data_ptr(),
                    dst_packed_u8.data_ptr(),
                    m_w,
                    hidden,
                    row_bytes_fp8,
                    grid_qp,
                )
        elif cold_sync and not is_capturing:
            # Load-only 0-row launch so m_w==0 ranks finish AOT module load before cold P2P barrier.
            with torch.cuda.device(dev):
                _get_sm100_fp8_ep_quant_pack_local_runner(amax_floor=floor_f)(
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
        x_al16 = (src_bf16.data_ptr() & 15) == 0
        _launch_triton_cached(
            _fp8_ep_quant_pack_local_kernel,
            ("fp8_qpack", dev_idx, hidden, row_bytes_fp8, row_i32_fp8, bm_q, src_bf16.dtype, x_al16, floor_f),
            (triton.cdiv(m_w, bm_q), a1_s_cols_fp8),
            dev,
            (src_bf16, dst_packed_u8.view(torch.float8_e4m3fn), dst_packed_u8.view(torch.int32), m_w),
            dict(
                H=hidden,
                ROW_BYTES=row_bytes_fp8,
                ROW_I32=row_i32_fp8,
                BLOCK_M=bm_q,
                AMAX_FLOOR=floor_f,
                num_warps=4,
                enable_fp_fusion=False,
            ),
            stream_ptr=s_ptr,
        )
    elif cold_sync and not is_capturing:
        dst_c = fallback_compile_dst if fallback_compile_dst is not None else dst_packed_u8
        _fp8_ep_quant_pack_local_kernel[(1, a1_s_cols_fp8)](
            src_bf16,
            dst_c.view(torch.float8_e4m3fn),
            dst_c.view(torch.int32),
            0,
            H=hidden,
            ROW_BYTES=row_bytes_fp8,
            ROW_I32=row_i32_fp8,
            BLOCK_M=bm_q,
            AMAX_FLOOR=floor_f,
            num_warps=4,
            enable_fp_fusion=False,
        )


def _dequant_packed_fp8_to_bf16(
    x_packed: torch.Tensor,
    recv_totals: torch.Tensor,
    *,
    n_recv_tok_buf: int,
    hidden: int,
    empty_local_recv: bool = False,
    cold_sync: bool = False,
) -> torch.Tensor:
    """Dequantize packed 1x128 UE8M0 FP8+scale rows to BF16 (only active ``recv_totals[0]`` rows)."""
    dev = x_packed.device
    out_bf16 = torch.empty((max(1, n_recv_tok_buf), hidden), dtype=torch.bfloat16, device=dev)
    empty = bool(empty_local_recv or n_recv_tok_buf <= 0)
    if empty and not cold_sync:
        return out_bf16
    a1_s_cols, row_bytes_fp8, row_i32_fp8 = _fp8_packed_row_layout(hidden)
    bm = 16
    dev_idx = -1 if dev.index is None else int(dev.index)
    s_ptr = torch.cuda.current_stream(dev).cuda_stream if dev.type == "cuda" else 0
    grid_m = 1 if empty else triton.cdiv(n_recv_tok_buf, bm)
    _launch_triton_cached(
        _fp8_ep_dequant_packed_to_bf16_kernel,
        ("fp8_deq_bf16", dev_idx, hidden, row_bytes_fp8, row_i32_fp8, bm),
        (grid_m, a1_s_cols),
        dev,
        (
            x_packed.view(torch.float8_e4m3fn),
            x_packed.view(torch.int32),
            recv_totals,
            out_bf16,
        ),
        dict(
            H=hidden,
            ROW_BYTES=row_bytes_fp8,
            ROW_I32=row_i32_fp8,
            BLOCK_M=bm,
            num_warps=4,
        ),
        stream_ptr=s_ptr,
    )
    return out_bf16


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
    record_admit_box: list[int | None] | None = None,
    vmm_disp: _Train1HopVmmPool | None = None,
    async_x_copy_box: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
):
    dev = x_w.device
    dev_idx = -1 if dev.index is None else int(dev.index)
    s_ptr = torch.cuda.current_stream(dev).cuda_stream if dev.type == "cuda" else 0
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
    max_send_tok = min(send_slot_cap, m_w * ep_size)
    inv_perm = torch.empty((num_slots_w,), dtype=torch.int32, device=dev)
    tok_inv_perm = (
        torch.empty((m_w * ep_size,), dtype=torch.int32, device=dev)
        if need_bwd_meta else ws.dummy_i32
    )
    send_tok_ids = torch.empty((max(1, max_send_tok),), dtype=torch.int32, device=dev)
    send_slot_meta_i32 = (
        prealloc_bufs[2]
        if prealloc_bufs is not None
        else torch.empty((send_slot_cap, 4), dtype=torch.int32, device=dev)
    )

    if m_w == 0:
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
        _launch_triton_cached(
            _ep_dedup_scan_kernel,
            ("dedup_scan", dev_idx, ep_size, ep_pow2, block_t),
            (1,),
            dev,
            (tile_tok_counts, tile_slot_counts, s_tok_cnt, s_slot_cnt, s_tok_st, s_slot_st, n_tiles),
            dict(ep_size=ep_size, EP_POW2=ep_pow2, BLOCK_T=block_t, num_warps=4),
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
                num_warps=4,
            ),
            stream_ptr=s_ptr,
        )
        del tile_tok_counts, tile_slot_counts

    if cold_sync and not is_capturing:
        torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P cuModuleLoadData serialize guard
        ws.shm.exchange(0)

    # Single metadata visibility barrier (only barrier in the entire wave!).
    ws.pool.barrier(channel=meta_slot)

    # Pack all 8 metadata vectors + recv_totals into one allocation populated in 1 kernel launch.
    meta_buf = torch.empty((12 * ep_size + 2,), dtype=torch.int32, device=dev)
    meta_base_off = _SIG_STREAM_META_OFF + meta_slot * _STREAM_META_STRIDE
    _launch_triton_cached(
        _ep_stream_compute_recv_meta_kernel,
        ("recv_meta", dev_idx, ws.rank, ep_size, ep_pow2, meta_slot),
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
            num_warps=1,
        ),
        stream_ptr=s_ptr,
    )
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
    if prequant_fp8:
        a1_s_cols_fp8, row_bytes_fp8, row_i32_fp8 = _fp8_packed_row_layout(hidden)
        if prealloc_bufs is not None:
            x_uniq, recv_slot_meta_i32 = prealloc_bufs[0], prealloc_bufs[1]
            if m_w > 0:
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
                if m_w > 0
                else ws.dummy_u8
            )
    elif prealloc_bufs is not None:
        x_uniq, recv_slot_meta_i32 = prealloc_bufs[0], prealloc_bufs[1]
    else:
        x_uniq = torch.empty((n_recv_tok_buf, hidden), dtype=torch.bfloat16, device=dev)
        recv_slot_meta_i32 = torch.empty((n_recv_slot_buf, 4), dtype=torch.int32, device=dev)

    def _run_local_fp8_quant_pack() -> None:
        assert x_fp8_packed is not None
        _quant_pack_local_fp8_rows(
            ws,
            x_w,
            x_fp8_packed,
            m_w=m_w,
            hidden=hidden,
            row_bytes_fp8=row_bytes_fp8,
            row_i32_fp8=row_i32_fp8,
            a1_s_cols_fp8=a1_s_cols_fp8,
            cold_sync=cold_sync,
            is_capturing=is_capturing,
            fallback_compile_dst=x_uniq,
        )

    if prequant_fp8 and cold_sync:
        _run_local_fp8_quant_pack()

    if cold_sync and not is_capturing:
        torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P cuModuleLoadData serialize guard
        ws.shm.exchange(0)

    # 1. Stream compact 16B/slot metadata (local_eid, tok_rel, weight, slot_k) -> recv_slot_meta_i32 FIRST
    #    so main_stream can overlap _stream_sort_recv_slots concurrently with x_w -> x_uniq P2P!
    #    (tok_slot_bounds for backward dx / remote leaf pre-reduction is derived locally from tok_rel in sort.)
    n_meta_b = n_recv_slot_buf * 16
    if (
        vmm_disp is not None
        and os.environ.get("EP_1HOP_META", "0") != "0"
        and not cold_sync
        and not is_capturing
        and not exact_recv_bounds
        and vmm_disp.slot_u8[0] is not None
        and vmm_disp.slot_caps[0] >= n_meta_b
    ):
        peer_rs_st_disp = meta_buf[9 * ep_size + 2 : 10 * ep_size + 2]
        _launch_p2p_1hop_vmm_transfer(
            ws,
            vmm_disp,
            0,
            send_slot_meta_i32,
            send_slot_counts_l,
            send_slot_starts_l,
            peer_rs_st_disp,
            row_bytes=16,
            src_idx=None,
            overlap_mode=overlap_mode,
        )
        if n_meta_b > 0:
            recv_slot_meta_i32.view(torch.uint8).view(-1)[:n_meta_b].copy_(vmm_disp.slot_u8[0][:n_meta_b])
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
    x_src_disp = x_fp8_packed if prequant_fp8 else x_w  # type: ignore[assignment]
    rb_disp = row_bytes_fp8 if prequant_fp8 else hidden * 2
    used_1hop_disp = False
    if (
        vmm_disp is not None
        and os.environ.get("EP_1HOP_DISP", "0") != "0"
        and not cold_sync
        and not is_capturing
        and not exact_recv_bounds
        and vmm_disp.slot_u8[1] is not None
        and (rb_disp % 32 == 0)
        and vmm_disp.slot_caps[1] >= n_recv_tok_buf * rb_disp
    ):
        # Collective-invariant gate: clone rare unaligned local slice instead of diverging ranks.
        if x_src_disp.numel() > 0 and (x_src_disp.data_ptr() & 31) != 0:
            x_src_disp = x_src_disp.clone()
        peer_rt_st_disp = meta_buf[8 * ep_size + 2 : 9 * ep_size + 2]
        admit_t_x = _launch_p2p_1hop_vmm_transfer(
            ws,
            vmm_disp,
            1,
            x_src_disp,  # type: ignore[arg-type]
            send_tok_counts_l,
            send_tok_starts_l,
            peer_rt_st_disp,
            row_bytes=rb_disp,
            src_idx=send_tok_ids,
            overlap_mode=overlap_mode,
            record_admit=bool(record_admit_box is not None),
        )
        n_copy_b = n_recv_tok_buf * rb_disp
        if n_copy_b > 0:
            vmm_x_view = vmm_disp.slot_u8[1][:n_copy_b]
            dst_x_view = x_uniq.view(torch.uint8).view(-1)[:n_copy_b]
            if async_x_copy_box is not None and os.environ.get("EP_1HOP_DISP_ASYNC", "0") != "0":
                # Defer HBM copy until after ev_x[0] / ev_sort0_done so W13 reads slot_u8[1] immediately
                # while comm_stream copies saved x_uniq in the background during W13+SwiGLU+W2.
                async_x_copy_box[0] = (vmm_x_view, dst_x_view)
            else:
                dst_x_view.copy_(vmm_x_view)
        used_1hop_disp = True
    if not used_1hop_disp:
        admit_t_x = _launch_p2p_stream_transfer(
            ws,
            x_src_disp,  # type: ignore[arg-type]
            x_uniq,
            send_tok_counts_l,
            send_tok_starts_l,
            recv_tok_counts,
            recv_tok_starts,
            row_bytes=rb_disp,
            src_idx=send_tok_ids,
            overlap_mode=overlap_mode,
            record_admit=bool(record_admit_box is not None),
        )
    if record_admit_box is not None:
        record_admit_box[0] = admit_t_x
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
):
    dev = recv_slot_meta_i32.device
    dev_idx = -1 if dev.index is None else int(dev.index)
    s_ptr = torch.cuda.current_stream(dev).cuda_stream if dev.type == "cuda" else 0
    spb = 512 if n_recv_slot_buf >= 32768 else 256
    n_tiles = triton.cdiv(n_recv_slot_buf, spb)
    e_bins = max(4, triton.next_power_of_2(local_experts + 1))
    e_pow2 = max(2, triton.next_power_of_2(local_experts))
    ep_pow2 = max(2, triton.next_power_of_2(ep_size))

    want_fp8 = fp8_align > 0
    want_padded_tok = bool(want_fp8 and store_fp8_padded_tok)
    store_compact_bwd = (not want_fp8) or store_scores
    store_tok_bounds = store_scores or need_tok_bounds or (want_fp8 and not want_padded_tok)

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
            max_pad_rows=(int(padded_tok.shape[0]) if want_padded_tok else -1),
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


def _stream_sort_recv_slots(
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
):
    cu, rows, inverse, sorted_scores, tok_bounds, _, _, _ = _stream_sort_recv_slots_impl(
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
        fp8_align=0,
    )
    assert rows is not None and inverse is not None
    return cu, rows, inverse, sorted_scores, tok_bounds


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
    )


def _select_fp8_ep_alignment(est_local_slots: int, local_experts: int) -> int:
    """Select DeepGEMM M-alignment minimizing padding bloat vs MMA occupancy for EP FP8 MoE."""
    avg_per_expert = est_local_slots / max(1, local_experts)
    if avg_per_expert <= 18.0:
        return 16
    if avg_per_expert <= 36.0:
        return 32
    if avg_per_expert <= 72.0 or (local_experts >= 256 and avg_per_expert <= 180.0):
        return 64
    return 128


def _select_fp8_swq_bm(est_slots: int) -> int:
    """Select tile M for FP8 SwiGLU+quant and pre-quantized A1 gather kernels."""
    return 16 if est_slots >= 4096 else 4


_FP8_WEIGHT_OPS_CACHE: tuple[Any, Any] | None = None
_FP8_MOE_OPS_CACHE: tuple[Any, Any, Any] | None = None
_FP8_MOE_GROUPED_OPS_CACHE: tuple[Any, Any] | None = None
_FP8_MOE_NUM_SMS_OPS_CACHE: tuple[Any, Any] | None = None
_FP8_MOE_BWD_DEDUP_FN: Any = None
_FP8_MOE_BWD_EP1_FN: Any = None
_FP8_COMBINE_K6_FN: Any = None


def _get_fp8_combine_k6_ep_tree() -> Any:
    """Lazily import shared SM100 K=6 EP-tree combine helper."""
    global _FP8_COMBINE_K6_FN
    fn = _FP8_COMBINE_K6_FN
    if fn is None:
        from ..fp8.moe import sm100_fp8_combine_k6_ep_tree

        fn = sm100_fp8_combine_k6_ep_tree
        _FP8_COMBINE_K6_FN = fn
    return fn


def _validate_ep_swiglu_limit(
    swiglu_limit: float,
    *,
    fp8_w8a8: bool,
    activation: int,
    gate_softcap: float,
    up_softcap: float,
    fp8_backward: bool | None = None,
) -> float:
    lim = float(swiglu_limit)
    if not math.isfinite(lim) or lim < 0.0:
        raise ValueError(f"ep_all2all_moe: swiglu_limit must be finite and >= 0.0, got {swiglu_limit!r}")
    if lim > 0.0:
        if activation != W13_ACTIVATION_SWIGLU or float(gate_softcap) > 0.0 or float(up_softcap) > 0.0:
            raise ValueError(
                f"ep_all2all_moe: swiglu_limit={lim} is mutually exclusive with non-SwiGLU activations/softcaps "
                f"(activation={activation}, gate_softcap={gate_softcap}, up_softcap={up_softcap})"
            )
        if not fp8_w8a8:
            raise ValueError("ep_all2all_moe: swiglu_limit > 0 requires fp8_w8a8=True")
        if fp8_backward is False:
            raise ValueError("ep_all2all_moe: swiglu_limit > 0 with autograd requires fp8_backward=True")
    return lim


_DG_KGROUPED_I32_OK: dict[int, bool] = {}


def _dg_supports_kgrouped_int32_ue8m0(device: torch.device) -> bool:
    """Return True if the loaded DeepGEMM build supports k_grouped TN with packed int32 UE8M0 psum layout."""
    if device.type != "cuda":
        return False
    dev_idx = -1 if device.index is None else int(device.index)
    cached = _DG_KGROUPED_I32_OK.get(dev_idx)
    if cached is not None:
        return cached
    ok = False
    try:
        from ..fp8.quant import _load_fp8_deep_gemm

        dg = _load_fp8_deep_gemm()
        fn = getattr(dg, "k_grouped_fp8_gemm_tn_contiguous", None)
        if fn is not None:
            with torch.cuda.device(device):
                a = torch.zeros((128, 128), dtype=torch.float8_e4m3fn, device=device)
                b = torch.zeros((128, 128), dtype=torch.float8_e4m3fn, device=device)
                sa = torch.zeros((1, 128), dtype=torch.int32, device=device)
                sb = torch.zeros((1, 128), dtype=torch.int32, device=device)
                d = torch.zeros((1, 128, 128), dtype=torch.bfloat16, device=device)
                ps = torch.tensor([128], dtype=torch.int32, device=device)
                fn(
                    (a, sa),
                    (b, sb),
                    d,
                    None,
                    ps,
                    c=d,
                    recipe=(1, 1, 128),
                    compiled_dims="mn",
                    use_psum_layout=True,
                )
            ok = True
    except Exception:
        ok = False
    _DG_KGROUPED_I32_OK[dev_idx] = ok
    return ok


def _get_fp8_moe_backward_dedup() -> Any:
    """Lazily import SM100 FP8 deduplicated MoE backward (zero overhead when fp8_backward=False)."""
    global _FP8_MOE_BWD_DEDUP_FN
    fn = _FP8_MOE_BWD_DEDUP_FN
    if fn is None:
        from ..fp8.moe_backward import sm100_fp8_moe_backward_dedup

        fn = sm100_fp8_moe_backward_dedup
        _FP8_MOE_BWD_DEDUP_FN = fn
    return fn


def _get_fp8_moe_backward_ep1() -> Any | None:
    """Lazily import SM100 FP8 EP=1/flat MoE backward when available."""
    global _FP8_MOE_BWD_EP1_FN
    fn = _FP8_MOE_BWD_EP1_FN
    if fn is None:
        try:
            from ..fp8.moe_backward import sm100_fp8_swiglu_moe_backward
        except (ImportError, AttributeError):
            return None
        fn = sm100_fp8_swiglu_moe_backward
        _FP8_MOE_BWD_EP1_FN = fn
    return fn


def _prepare_single_fp8_weight(
    weight: Any,
    *,
    use_ue8m0: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize (or adapt VeOmni ``FP8ExpertWeight`` / ``Glm5Fp8Weight``) a 3D expert weight for DeepGEMM."""
    return _extract_fp8_weight_for_deepgemm(weight, use_ue8m0=use_ue8m0, weight_label="expert")


def _get_fp8_moe_ops() -> tuple[Any, Any, Any]:
    """Lazily import shared SM100 FP8 MoE helpers (zero overhead when fp8_w8a8=False)."""
    global _FP8_MOE_OPS_CACHE
    ops = _FP8_MOE_OPS_CACHE
    if ops is None:
        from ..fp8.moe import (
            fp8_moe_prepare_expert_weights,
            sm100_fp8_swiglu_moe_forward,
            sm100_fp8_swiglu_moe_forward_routed,
        )

        ops = (
            fp8_moe_prepare_expert_weights,
            sm100_fp8_swiglu_moe_forward,
            sm100_fp8_swiglu_moe_forward_routed,
        )
        _FP8_MOE_OPS_CACHE = ops
    return ops


def _get_fp8_moe_grouped_ops() -> tuple[Any, Any]:
    """Lazily import shared SM100 FP8 DeepGEMM grouped MoE helpers."""
    global _FP8_MOE_GROUPED_OPS_CACHE
    ops = _FP8_MOE_GROUPED_OPS_CACHE
    if ops is None:
        from ..fp8.moe import (
            _get_deep_gemm_api,
            _select_fp8_moe_alignment,
        )

        ops = (_get_deep_gemm_api, _select_fp8_moe_alignment)
        _FP8_MOE_GROUPED_OPS_CACHE = ops
    return ops


def _get_fp8_moe_num_sms_ops() -> tuple[Any, Any] | None:
    """Lazily return DeepGEMM ``(get_num_sms, set_num_sms)`` helpers when supported."""
    global _FP8_MOE_NUM_SMS_OPS_CACHE
    ops = _FP8_MOE_NUM_SMS_OPS_CACHE
    if ops is None:
        from ..fp8.moe import _load_fp8_deep_gemm

        dg = _load_fp8_deep_gemm()
        get_sms = getattr(dg, "get_num_sms", None)
        set_sms = getattr(dg, "set_num_sms", None)
        if get_sms is None or set_sms is None:
            return None
        ops = (get_sms, set_sms)
        _FP8_MOE_NUM_SMS_OPS_CACHE = ops
    return ops


@contextlib.contextmanager
def _scoped_dg_num_sms(dg_sms: int):
    """Temporarily cap DeepGEMM SM budget and unconditionally restore in ``finally``."""
    if dg_sms <= 0:
        yield
        return
    sms_ops = _get_fp8_moe_num_sms_ops()
    if sms_ops is None:
        yield
        return
    prev_sms = sms_ops[0]()
    if prev_sms == dg_sms:
        yield
        return
    try:
        sms_ops[1](int(dg_sms))
        yield
    finally:
        sms_ops[1](prev_sms)


def _quant_pack_dx_fp8_active(
    dx_uniq_bf16: torch.Tensor,
    recv_totals: torch.Tensor,
    *,
    n_recv_tok_buf: int,
    hidden: int,
    empty_local_recv: bool = False,
    cold_sync: bool = False,
    out_u8: torch.Tensor | None = None,
) -> torch.Tensor:
    """Quantize active ``dx_uniq`` rows (1x64 symmetric INT8 + BF16 scale) into 1B/elem P2P buffer."""
    dev = dx_uniq_bf16.device
    _, row_bytes_dx, row_bf16_dx = _fp8_dx_packed_row_layout(hidden)
    if out_u8 is None:
        out_u8 = torch.empty((max(1, n_recv_tok_buf), row_bytes_dx), dtype=torch.uint8, device=dev)
    empty = bool(empty_local_recv or n_recv_tok_buf <= 0)
    if empty and not cold_sync:
        return out_u8
    if (hidden % 256) == 0 and hidden >= 512:
        bm, n_blk64 = 16, 4
    else:
        bm, n_blk64 = (8 if (hidden >= 512) else 16), 8
    s_cols = triton.cdiv(hidden, n_blk64 * 64)
    dev_idx = -1 if dev.index is None else int(dev.index)
    s_ptr = torch.cuda.current_stream(dev).cuda_stream if dev.type == "cuda" else 0
    grid_m = 1 if empty else triton.cdiv(n_recv_tok_buf, bm)
    _launch_triton_cached(
        _fp8_ep_quant_pack_dx_active_kernel,
        ("i8_qdx_act", dev_idx, hidden, row_bytes_dx, row_bf16_dx, bm, n_blk64, dx_uniq_bf16.dtype),
        (grid_m, s_cols),
        dev,
        (
            dx_uniq_bf16,
            recv_totals,
            out_u8.view(torch.int8),
            out_u8.view(torch.bfloat16),
        ),
        dict(
            H=hidden,
            ROW_BYTES=row_bytes_dx,
            ROW_BF16=row_bf16_dx,
            BLOCK_M=bm,
            N_BLK64=n_blk64,
            num_warps=4,
            enable_fp_fusion=False,
        ),
        stream_ptr=s_ptr,
    )
    return out_u8


def _combine_home_dx_dedup_fp8(
    dx_tok_back_u8: torch.Tensor,
    tok_inv_perm: torch.Tensor,
    dx_w_out: torch.Tensor,
    *,
    m_wi: int,
    hidden: int,
    ep_size: int,
) -> None:
    """Fuse 1x64 symmetric INT8 + BF16-scale dequant + FP32 sum across EP ranks into ``dx_w_out``."""
    if m_wi <= 0:
        return
    dev = dx_tok_back_u8.device
    _, row_bytes_dx, row_bf16_dx = _fp8_dx_packed_row_layout(hidden)
    n_blk64 = 16 if ((hidden % 1024) == 0 and hidden >= 1024) else 8
    s_cols = triton.cdiv(hidden, n_blk64 * 64)
    dev_idx = -1 if dev.index is None else int(dev.index)
    s_ptr = torch.cuda.current_stream(dev).cuda_stream if dev.type == "cuda" else 0
    _launch_triton_cached(
        _ep_combine_home_dx_dedup_fp8_kernel,
        ("i8_comb_dx", dev_idx, hidden, row_bytes_dx, row_bf16_dx, n_blk64, ep_size, dx_w_out.dtype),
        (m_wi, s_cols),
        dev,
        (
            dx_tok_back_u8.view(torch.int8),
            dx_tok_back_u8.view(torch.bfloat16),
            tok_inv_perm,
            dx_w_out,
        ),
        dict(
            H=hidden,
            ROW_BYTES=row_bytes_dx,
            ROW_BF16=row_bf16_dx,
            EP_SIZE=ep_size,
            max_dx_rows=int(dx_tok_back_u8.shape[0]),
            N_BLK64=n_blk64,
            num_warps=2,
            enable_fp_fusion=False,
        ),
        stream_ptr=s_ptr,
    )


def _flush_deferred_droute_p2p(
    ws: _SymmEPWorkspace,
    deferred_droute: list[tuple[Any, ...]],
    *,
    droute_back_pool: torch.Tensor | None,
    overlap_mode: bool,
) -> None:
    """Flush deferred ``droute`` waves in 1 fused P2P call when ``len > 1`` (else single transfer)."""
    if not deferred_droute:
        return
    ep_size = ws.ep_size
    if len(deferred_droute) == 1:
        (
            ds_f32, inv_d, r_sc_d, r_ss_d, s_sc_d, s_ss_d,
            inv_p_d, dr_w_out, n_send_slot_d, num_slots_w,
        ) = deferred_droute[0]
        dr_b = (
            droute_back_pool[:n_send_slot_d]
            if (droute_back_pool is not None and droute_back_pool.numel() >= n_send_slot_d)
            else torch.empty((max(1, n_send_slot_d),), dtype=torch.float32, device=ws.device)
        )
        _launch_p2p_stream_transfer(
            ws,
            ds_f32,
            dr_b,
            r_sc_d,
            r_ss_d,
            s_sc_d,
            s_ss_d,
            row_bytes=4,
            src_idx=inv_d,
            overlap_mode=overlap_mode,
        )
        if num_slots_w > 0:
            _ep_scatter_droute_kernel[(triton.cdiv(num_slots_w, 256),)](
                dr_b,
                inv_p_d,
                dr_w_out.view(-1),
                num_slots_w,
                BLOCK=256,
                max_back_rows=int(dr_b.numel()),
            )
        return

    dev = ws.device
    dev_idx = -1 if dev.index is None else int(dev.index)
    s_ptr = torch.cuda.current_stream(dev).cuda_stream if dev.type == "cuda" else 0
    r_sc_mat = torch.stack([e[2] for e in deferred_droute], dim=0)
    s_sc_mat = torch.stack([e[4] for e in deferred_droute], dim=0)
    fused_r_sc = r_sc_mat.sum(dim=0, dtype=torch.int32)
    fused_s_sc = s_sc_mat.sum(dim=0, dtype=torch.int32)
    fused_r_ss = torch.cumsum(fused_r_sc, dim=0, dtype=torch.int32) - fused_r_sc
    fused_s_ss = torch.cumsum(fused_s_sc, dim=0, dtype=torch.int32) - fused_s_sc
    r_w_off = torch.cumsum(r_sc_mat, dim=0, dtype=torch.int32) - r_sc_mat
    s_w_off = torch.cumsum(s_sc_mat, dim=0, dtype=torch.int32) - s_sc_mat

    total_recv_cap = max(1, sum(int(e[1].numel()) for e in deferred_droute))
    total_send_cap = max(1, sum(int(e[8]) for e in deferred_droute))
    fused_send = torch.empty((total_recv_cap,), dtype=torch.float32, device=dev)
    fused_back = (
        droute_back_pool[:total_send_cap]
        if (droute_back_pool is not None and droute_back_pool.numel() >= total_send_cap)
        else torch.empty((total_send_cap,), dtype=torch.float32, device=dev)
    )
    for w_i, (ds_f32, inv_d, r_sc_d, r_ss_d, _s_sc_d, _s_ss_d, _inv_p_d, _dr_w_out, _ns, _nsw) in enumerate(
        deferred_droute
    ):
        n_inv = int(inv_d.numel())
        if n_inv > 0:
            _launch_triton_cached(
                _ep_droute_gather_pack_wave_kernel,
                ("droute_fpack", dev_idx, ep_size, 256),
                (triton.cdiv(n_inv, 256),),
                dev,
                (ds_f32, inv_d, r_sc_d, r_ss_d, fused_r_ss, r_w_off[w_i], fused_send),
                dict(EP_SIZE=ep_size, BLOCK=256, max_ds_rows=int(ds_f32.numel()), num_warps=4),
                stream_ptr=s_ptr,
            )
    _launch_p2p_stream_transfer(
        ws,
        fused_send,
        fused_back,
        fused_r_sc,
        fused_r_ss,
        fused_s_sc,
        fused_s_ss,
        row_bytes=4,
        src_idx=None,
        overlap_mode=overlap_mode,
    )
    for w_i, (_ds, _inv_d, _r_sc, _r_ss, s_sc_d, s_ss_d, inv_p_d, dr_w_out, _ns, num_slots_w) in enumerate(
        deferred_droute
    ):
        if num_slots_w > 0:
            _launch_triton_cached(
                _ep_droute_scatter_unpack_wave_kernel,
                ("droute_funpack", dev_idx, ep_size, 256, dr_w_out.dtype),
                (triton.cdiv(num_slots_w, 256),),
                dev,
                (fused_back, inv_p_d, s_sc_d, s_ss_d, fused_s_ss, s_w_off[w_i], dr_w_out.view(-1), num_slots_w),
                dict(EP_SIZE=ep_size, BLOCK=256, max_back_rows=int(fused_back.numel()), num_warps=4),
                stream_ptr=s_ptr,
            )


@triton.jit(do_not_specialize=["fc1_cap"])
def _copy_active_fc1_rows_kernel(
    src_i64_ptr,
    dst_i64_ptr,
    fp8_meta_ptr,
    fc1_cap,
    NUM_EXPERTS: tl.constexpr,
    ROW_I64: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Copy active ``[0 : end_row)`` BF16 ``gate_up`` rows into compact ``fc1_save`` when ``end_row <= fc1_cap``."""
    end_row = tl.load(fp8_meta_ptr + (2 * NUM_EXPERTS - 1)).to(tl.int64)
    if end_row <= 0 or end_row > fc1_cap:
        return
    pid = tl.program_id(0).to(tl.int64)
    grid_x = tl.num_programs(0).to(tl.int64)
    row_s64 = ROW_I64 + tl.zeros((), dtype=tl.int64)
    r = pid
    while r < end_row:
        base = r * row_s64
        for c0 in tl.static_range(0, ROW_I64, BLOCK_C):
            offs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            mask = offs < row_s64
            v = tl.load(src_i64_ptr + base + offs, mask=mask)
            tl.store(dst_i64_ptr + base + offs, v, mask=mask)
        r += grid_x


_CPU_NEG1_META_I64: torch.Tensor = torch.tensor([-1, 0], dtype=torch.int64)
_CPU_ZERO_META_I64: torch.Tensor = torch.tensor([-2, 0], dtype=torch.int64)
_DUMMY_BF16_1_CACHE: dict[int, torch.Tensor] = {}


def _get_dummy_bf16_1(device: torch.device) -> torch.Tensor:
    dev_idx = -1 if device.index is None else int(device.index)
    t = _DUMMY_BF16_1_CACHE.get(dev_idx)
    if t is None:
        t = torch.zeros((1,), dtype=torch.bfloat16, device=device)
        _DUMMY_BF16_1_CACHE[dev_idx] = t
    return t


def _detect_checkpoint_fc1_mode() -> int:
    """Detect PyTorch activation-checkpoint phase for bounded FP8 ``fc1`` reuse.

    Returns:
        0: normal forward (do not retain ``fc1`` across layers to prevent multi-layer OOM).
        1: non-reentrant checkpoint Pass 1 (``_checkpoint_hook``; emit 2-byte metadata placeholder).
        2: checkpoint recompute Pass 2 (``_recomputation_hook`` or reentrant backward task; save real ``fc1``).
    """
    return detect_checkpoint_phase(include_reentrant_graph_task=True)


def _inspect_recompute_remaining_saves() -> int | None:
    """Return remaining saved-tensor slots in an active non-reentrant ``early_stop`` checkpoint frame.

    When ``remaining`` equals the exact tensor count this autograd ``Function`` saves via
    ``ctx.save_for_backward(...)``, PyTorch's ``_recomputation_hook`` raises
    ``_StopRecomputationError`` on the final saved tensor before returning the recomputed
    output to the caller — proving the output tensor is never read by any downstream op.
    """
    try:
        hooks = torch._C._autograd._top_saved_tensors_default_hooks(True)
    except Exception:
        return None
    if hooks is None:
        return None
    pack_hook = hooks[0]
    if getattr(pack_hook, "__module__", "") != "torch.utils.checkpoint":
        return None
    if "_recomputation_hook" not in getattr(pack_hook, "__qualname__", ""):
        return None
    fn = pack_hook
    seen: set[int] = set()
    while hasattr(fn, "__wrapped__") and id(fn) not in seen:
        seen.add(id(fn))
        fn = fn.__wrapped__
    closure = getattr(fn, "__closure__", None)
    code = getattr(fn, "__code__", None)
    if closure is None or code is None:
        return None
    freevars = code.co_freevars
    if len(freevars) != len(closure):
        return None
    frame_ref = None
    gid = None
    for name, cell in zip(freevars, closure):
        if name == "target_frame_ref":
            frame_ref = cell.cell_contents
        elif name == "gid":
            gid = cell.cell_contents
    if frame_ref is None or gid is None:
        return None
    frame = frame_ref()
    if frame is None:
        return None
    if not getattr(frame, "early_stop", False) or not getattr(frame, "forward_completed", False):
        return None
    weak_holders = getattr(frame, "weak_holders", None)
    recomp_counter = getattr(frame, "recomp_counter", None)
    if weak_holders is None or recomp_counter is None:
        return None
    cur_cnt = recomp_counter.get(gid, 0)
    return len(weak_holders) - cur_cnt


@dataclass
class _EpCkptFc1Box:
    """Per-invocation Pass-1 -> Pass-2 FC1 side-channel bound to ``(frame, ordinal, gid)``."""

    ordinal: int
    num_waves: int
    saved_start_idx: int | None = None
    any_gid: bool = False
    by_gid: dict[int | None, list[torch.Tensor | None]] = field(default_factory=dict)


_EP_CKPT_FRAME_FC1_BOXES: weakref.WeakKeyDictionary[Any, list[_EpCkptFc1Box]] = (
    weakref.WeakKeyDictionary()
)
_EP_CKPT_FRAME_FC1_P2_CURSOR: weakref.WeakKeyDictionary[Any, dict[int, int]] = (
    weakref.WeakKeyDictionary()
)


def _current_ep_autograd_gid() -> int:
    try:
        return int(torch._C._current_graph_task_id())  # type: ignore[attr-defined]
    except Exception:
        return -1


def _ep_ckpt_fc1_register_pass1(
    ckpt_frame: Any,
    *,
    num_waves: int,
) -> _EpCkptFc1Box:
    """Register an EP invocation in Pass 1 keyed by ``(ckpt_frame, ordinal)`` and saved-slot offset."""
    boxes = _EP_CKPT_FRAME_FC1_BOXES.setdefault(ckpt_frame, [])
    weak_holders = getattr(ckpt_frame, "weak_holders", None)
    saved_start_idx = len(weak_holders) if weak_holders is not None else None
    box = _EpCkptFc1Box(
        ordinal=len(boxes),
        num_waves=int(num_waves),
        saved_start_idx=saved_start_idx,
    )
    boxes.append(box)
    return box


def _ep_ckpt_fc1_deliver_pass2(
    ckpt_frame: Any,
    fc1_side_list: list[torch.Tensor | None],
    *,
    gid: int | None = None,
) -> bool:
    """Deliver Pass-2 ``fc1_save`` to the exact ``(ckpt_frame, ordinal, gid)`` box.

    Always advances the per-``(ckpt_frame, gid)`` invocation cursor unconditionally so
    selective or repeated ``retain_graph=True`` recomputations never stall on an unconsumed
    box or deposit tensors into a sibling layer's box. Raises ``RuntimeError`` on identity
    or wave-count mismatch.
    """
    boxes = _EP_CKPT_FRAME_FC1_BOXES.get(ckpt_frame)
    if not boxes:
        return False
    eff_gid = _current_ep_autograd_gid() if gid is None else int(gid)
    cursor_by_gid = _EP_CKPT_FRAME_FC1_P2_CURSOR.setdefault(ckpt_frame, {})
    p2_idx = cursor_by_gid.get(eff_gid, 0)
    cursor_by_gid[eff_gid] = p2_idx + 1

    if p2_idx < 0 or p2_idx >= len(boxes):
        raise RuntimeError(
            f"EP checkpoint FC1 Pass-2 invocation ordinal {p2_idx} out of range for "
            f"{len(boxes)} Pass-1 boxes (gid={eff_gid})."
        )
    box = boxes[p2_idx]
    if box.ordinal != p2_idx:
        raise RuntimeError(
            f"EP checkpoint FC1 ordinal mismatch: expected {box.ordinal}, got {p2_idx} (gid={eff_gid})."
        )
    recomp_counter = getattr(ckpt_frame, "recomp_counter", None)
    if box.saved_start_idx is not None and recomp_counter is not None:
        recomp_start = int(recomp_counter.get(eff_gid, 0))
        if recomp_start != box.saved_start_idx:
            raise RuntimeError(
                f"EP checkpoint FC1 saved-slot mismatch at ordinal {p2_idx}: "
                f"Pass-1 start={box.saved_start_idx} vs Pass-2 start={recomp_start} (gid={eff_gid})."
            )
    if len(fc1_side_list) != box.num_waves:
        raise RuntimeError(
            f"EP checkpoint FC1 wave-count mismatch at ordinal {p2_idx}: "
            f"Pass-1 waves={box.num_waves} vs Pass-2 waves={len(fc1_side_list)} (gid={eff_gid})."
        )
    # Evict superseded graph-task payloads before binding this generation so unconsumed
    # selective-backward tensors never accumulate in GPU memory.
    box.by_gid.clear()
    box.by_gid[eff_gid] = fc1_side_list
    return True


def _ep_ckpt_fc1_consume_backward(
    fc1_side_box: _EpCkptFc1Box | None,
    *,
    expected_waves: int,
    gid: int | None = None,
) -> list[torch.Tensor | None] | None:
    """Consume Pass-2 ``fc1_save`` strictly matching ``(box, gid, expected_waves)``."""
    if fc1_side_box is None:
        return None
    if fc1_side_box.num_waves != int(expected_waves):
        raise RuntimeError(
            f"EP checkpoint FC1 backward wave-count mismatch at ordinal {fc1_side_box.ordinal}: "
            f"box waves={fc1_side_box.num_waves} vs saved_waves={expected_waves}."
        )
    key: int | None = None if fc1_side_box.any_gid else (
        _current_ep_autograd_gid() if gid is None else int(gid)
    )
    payload = fc1_side_box.by_gid.pop(key, None)
    if payload is not None and len(payload) != int(expected_waves):
        raise RuntimeError(
            f"EP checkpoint FC1 payload wave-count mismatch at ordinal {fc1_side_box.ordinal}: "
            f"payload waves={len(payload)} vs saved_waves={expected_waves}."
        )
    return payload


def _query_available_hbm_bytes(device: torch.device | None) -> int | None:
    """Return usable HBM headroom (CUDA driver free + caching-allocator cached-free), zero stream sync."""
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return None
    try:
        free_driver, _total = torch.cuda.mem_get_info(device)
        cached_free = max(
            0,
            int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device)),
        )
        return max(0, int(free_driver) + cached_free)
    except Exception:
        return None


def _maybe_record_fc1_save_degradation(
    fc1_cap: int,
    *,
    n_recv_slot_buf: int,
    local_experts: int,
    ep_size: int,
    inter: int,
    num_waves: int,
    path: str = "overlap",
) -> bool:
    """Emit structured degradation telemetry symmetrically whenever FP8 ``fc1_save`` is disabled or tight."""
    est_loc_fc1 = (n_recv_slot_buf + max(1, ep_size) - 1) // max(1, ep_size)
    need_1p4x = _fp8_padded_rows_bound((est_loc_fc1 * 7) // 5, local_experts, 128)
    target_rows = min(_fp8_padded_rows_bound(n_recv_slot_buf, local_experts, 128), need_1p4x)
    if fc1_cap <= 0 or fc1_cap < target_rows:
        record_degradation(
            "ep",
            "fc1_save_disabled_or_tight",
            (
                f"EP FP8 fc1_save cap={fc1_cap} below 1.4x skew target ({need_1p4x}) "
                f"(path={path}, I={inter}, ep={ep_size}, waves={num_waves}, "
                f"wave_slots={n_recv_slot_buf})."
            ),
            bucket=f"ep{ep_size}_i{inter}_w{num_waves}",
            severity="warning",
            fc1_cap=int(fc1_cap),
            target_rows=int(need_1p4x),
            inter=int(inter),
            ep_size=int(ep_size),
            num_waves=int(num_waves),
            path=str(path),
        )
        return True
    return False


def _compute_fc1_save_cap(
    n_recv_slot_buf: int,
    local_experts: int,
    ep_size: int,
    inter: int,
    num_waves: int,
    *,
    device: torch.device | None = None,
    total_memory_bytes: int | None = None,
    available_memory_bytes: int | None = None,
) -> int:
    """Deterministic, rank-invariant per-wave ``fc1`` save row capacity covering >= 1.5x-2.5x rank skew."""
    m_padded = _fp8_padded_rows_bound(n_recv_slot_buf, local_experts, 128)
    row_bytes = max(1, 2 * inter * 2)
    hbm_bytes = total_memory_bytes
    if hbm_bytes is None and device is not None and device.type == "cuda" and torch.cuda.is_available():
        hbm_bytes = int(torch.cuda.get_device_properties(device).total_memory)
    # Keep legacy CPU-default ceiling (8.5 GiB for I<=2048, 11.5 GiB for I>=2304) when total HBM
    # is unspecified. On real GPUs (or explicit total_memory_bytes), scale proportionally below
    # B200 (178 GiB) and widen multi-wave (>=4 waves for I>=2304, >=5 waves for I<=2048) so
    # 65K-131K x EP=8 multimodal DeepSeek-V4.1/Inkling-2 retain up to 3.2x bias_vl routing skew
    # without spilling fc1_save (recomputing GEMM1 in backward).
    if row_bytes >= 9216:
        if hbm_bytes is not None and num_waves >= 5:
            base_gib = 14.5
        elif hbm_bytes is not None and num_waves == 4:
            base_gib = 12.5
        else:
            base_gib = 11.5
        base_bytes = int(base_gib * (1024 ** 3))
        skew_num, skew_den = 16, 5
    else:
        base_bytes = int((13.5 if (hbm_bytes is not None and num_waves >= 5) else 8.5) * (1024 ** 3))
        skew_num, skew_den = 2, 1
    b200_ref_bytes = 178 * (1024 ** 3)
    if hbm_bytes is not None and int(hbm_bytes) > 0 and int(hbm_bytes) < b200_ref_bytes:
        base_max_total_bytes = int(base_bytes * (int(hbm_bytes) / float(b200_ref_bytes)))
    else:
        base_max_total_bytes = base_bytes
    max_total_bytes = base_max_total_bytes
    # When live rank-synchronized HBM headroom is plentiful (e.g. shallow 4-6L sweeps with
    # ~140 GiB free on B200), expand transient Pass-2 fc1_save smoothly up to 35% of headroom
    # above a max(16 GiB, 10% total HBM) safety reserve so 131K -> 262K -> 327K never collapses to 0.
    if available_memory_bytes is not None and int(available_memory_bytes) > 0:
        ref_total = int(hbm_bytes) if (hbm_bytes is not None and int(hbm_bytes) > 0) else b200_ref_bytes
        safety_reserve = max(16 * (1024 ** 3), ref_total // 10)
        excess_avail = max(0, int(available_memory_bytes) - safety_reserve)
        headroom_budget = min((excess_avail * 7) // 20, (ref_total * 7) // 20)
        max_total_bytes = max(base_max_total_bytes, headroom_budget)
    per_wave_row_budget = ((max_total_bytes // max(1, num_waves)) // row_bytes // 128) * 128
    if per_wave_row_budget <= 0:
        return 0
    if m_padded <= per_wave_row_budget:
        return m_padded
    est_local_slots = (n_recv_slot_buf + max(1, ep_size) - 1) // max(1, ep_size)
    cap_slots = min(n_recv_slot_buf, max((est_local_slots * skew_num) // skew_den, est_local_slots + 4096))
    cap_rows = min(m_padded, _fp8_padded_rows_bound(cap_slots, local_experts, 128))
    min_floor = min(m_padded, _fp8_padded_rows_bound(est_local_slots + 4096, local_experts, 128))
    if per_wave_row_budget < min_floor:
        return 0
    return min(cap_rows, per_wave_row_budget)


def _should_use_pingpong_sorted_out(
    device: torch.device | None,
    *,
    num_waves: int,
    recompute_skip_output: bool,
    use_remote_leaf_combine: bool,
    fp8_w8a8: bool,
    max_sorted_out_rows: int,
    hidden: int,
    inter: int,
    total_memory_bytes: int | None = None,
    emit_telemetry: bool = False,
) -> bool:
    """Decide whether to allocate two alternating ``sorted_out_pool`` slots.

    Deterministic, rank-invariant, and continuous (zero step cliff at ``num_waves=4->5``):
    scales the ``5.5%`` HBM ceiling smoothly by ``min(1, 2 * inter / hidden) * (4 / max(4, num_waves))``
    so ``65K`` ``2*I == H`` runs (Inkling-2 ``w=4``, ``9.05 GiB <= 9.81 GiB`` on B200) retain
    zero-stall ping-pong overlap while wide-hidden (GLM-5.3 ``12.07 GiB > 6.54 GiB``) and
    long-context multi-wave runs (``131K`` ``w=6..8``) stay single-slot without surprise OOM.
    """
    if not (
        num_waves > 1
        and not recompute_skip_output
        and not use_remote_leaf_combine
        and fp8_w8a8
        and (2 * inter <= hidden)
    ):
        return False
    if total_memory_bytes is None:
        if device is None or device.type != "cuda":
            return False
        total_memory_bytes = int(torch.cuda.get_device_properties(device).total_memory)
    if total_memory_bytes <= 0:
        return False
    extra_pool_bytes = int(max_sorted_out_rows) * int(hidden) * 2
    budget_bytes = (
        int(total_memory_bytes) * 11 * min(int(hidden), 2 * int(inter)) * 4
    ) // (200 * max(1, int(hidden)) * max(4, int(num_waves)))
    if extra_pool_bytes > budget_bytes:
        if emit_telemetry:
            record_degradation(
                "ep",
                "pingpong_disabled",
                (
                    f"EP ping-pong sorted_out_pool disabled (single-slot HBM guard): "
                    f"extra={extra_pool_bytes / (1024**3):.2f} GiB > "
                    f"budget={budget_bytes / (1024**3):.2f} GiB "
                    f"(H={hidden}, I={inter}, waves={num_waves})."
                ),
                bucket=f"h{hidden}_i{inter}_w{num_waves}",
                severity="info",
                extra_pool_bytes=extra_pool_bytes,
                budget_bytes=budget_bytes,
                hidden=hidden,
                inter=inter,
                num_waves=num_waves,
            )
        return False
    return True


def _fp8_padded_rows_bound(n_slots: int, local_experts: int, align: int) -> int:
    """Exact worst-case DeepGEMM aligned row count for ``n_slots`` across ``local_experts``."""
    max_active = min(local_experts, max(n_slots, 1))
    raw = max(n_slots + max_active * (align - 1), align)
    return ((raw + align - 1) // align) * align


def _resolve_fp8_bwd_t_pad_cap_override(
    end_row: int | None,
    *,
    is_capturing: bool,
    actual_recv_slot: int | None,
    recv_totals: torch.Tensor | None,
    local_experts: int,
    n_recv_slot_buf: int,
    fwd_align: int = 128,
) -> int | None:
    """Resolve tight 128-aligned ``t_pad_cap_override`` for FP8 MoE backward without graph syncs.

    Priority:
      1. CUDA Graph capture (``is_capturing=True``) -> ``None`` (100% host-sync-free).
      2. Exact forward-sort ``end_row`` from ``ws.resolve_bwd_meta_end(...)`` ->
         ``align128(end_row)`` when ``fwd_align == 128``, or the exact tight upper bound
         ``min(max_t_pad, align128(end_row + min(E, end_row // fwd_align) * (128 - fwd_align)))``
         when ``fwd_align in (16, 32, 64)`` (zero host sync even on narrow/ragged RL batches).
      3. Host-known ``actual_recv_slot >= 0`` (e.g. ``exact_recv_bounds=True``) -> tight bound.
      4. Rare fallback when async ``bwd_meta_end`` is unavailable (e.g. ``m_total > save_uniq_cap``
         or ring wrap-around): read 4-byte ``recv_totals[1]`` (received slot count), record
         degradation telemetry, and bound via ``_fp8_padded_rows_bound(actual_slots, E, 128)``.
    """
    if is_capturing:
        return None
    if end_row is not None:
        er = max(0, int(end_row))
        if er == 0:
            return 0
        align = int(fwd_align)
        if align <= 0 or align >= 128:
            return ((er + 127) // 128) * 128
        max_active = min(max(1, int(local_experts)), max(1, er // align))
        upper = er + max_active * (128 - align)
        max_t_pad = _fp8_padded_rows_bound(n_recv_slot_buf, local_experts, 128)
        return min(max_t_pad, ((upper + 127) // 128) * 128)
    if n_recv_slot_buf <= 0:
        return 0
    if actual_recv_slot is not None and int(actual_recv_slot) >= 0:
        actual_slots = int(actual_recv_slot)
    elif recv_totals is not None and recv_totals.numel() >= 2:
        record_degradation(
            "ep",
            "bwd_meta_sync_fallback",
            (
                f"EP FP8 backward async bwd_meta_end unavailable; falling back to blocking "
                f"recv_totals[1].item() CUDA host sync (E_local={local_experts}, "
                f"n_recv_slot_buf={n_recv_slot_buf})."
            ),
            bucket=f"e{local_experts}",
            severity="warning",
            local_experts=local_experts,
            n_recv_slot_buf=n_recv_slot_buf,
        )
        actual_slots = int(recv_totals[1].item())  # host-sync-ok: rare fallback when async bwd_meta_end unavailable; prevents 8x worst-case 12 GiB sorted_dx OOM
    else:
        return None
    if actual_slots <= 0:
        return 0
    max_t_pad = _fp8_padded_rows_bound(n_recv_slot_buf, local_experts, 128)
    return min(max_t_pad, _fp8_padded_rows_bound(actual_slots, local_experts, 128))


def _validate_ep_fp8_args(
    fp8_w8a8: bool,
    fp8_use_ue8m0: bool,
    hidden: int,
    inter: int,
) -> None:
    if not fp8_w8a8:
        return
    if not fp8_use_ue8m0:
        raise ValueError(
            "SM100 DeepGEMM FP8 W8A8 MoE requires UE8M0 hardware scales (fp8_use_ue8m0=True); "
            "unpacked FP32 scales are unsupported on SM100"
        )
    if hidden % 128 != 0 or inter % 128 != 0:
        raise ValueError(
            f"EP FP8 W8A8 MoE requires H and I multiples of 128, got H={hidden}, I={inter}"
        )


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
    a1_pool_box: list[torch.Tensor | None] | None = None,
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
    activation: int = W13_ACTIVATION_SWIGLU,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_limit: float = 0.0,
    save_fc1_mode: int = 0,
    fc1_save_cap: int = 0,
    fc1_out_box: list[torch.Tensor | None] | None = None,
    fc1_end_host_slot: tuple[torch.Tensor, torch.cuda.Event] | None = None,
    skip_w2: bool = False,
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
        if save_fc1_mode in (1, 2) and fc1_save_cap > 0 and fc1_out_box is not None:
            fc1_out_box[0] = _get_dummy_bf16_1(dev).expand(fc1_save_cap, 2 * inter)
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
        align = fp8_align if fp8_align > 0 else _select_fp8_ep_alignment(est_local, local_experts)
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

        if fc1_end_host_slot is not None:
            host_t, host_ev = fc1_end_host_slot
            host_t.copy_(fp8_meta[2 * local_experts - 1 : 2 * local_experts], non_blocking=True)
            host_ev.record(torch.cuda.current_stream(dev))

        keep_gu_direct = bool(save_fc1_mode == 2 and fc1_save_cap == m_padded and align == 128 and fc1_out_box is not None)
        copy_gu_compact = bool(
            save_fc1_mode == 2 and 0 < fc1_save_cap < m_padded and align == 128 and fc1_out_box is not None
        )
        if save_fc1_mode == 1 and fc1_save_cap > 0 and align == 128 and fc1_out_box is not None:
            fc1_out_box[0] = _get_dummy_bf16_1(dev).expand(fc1_save_cap, 2 * inter)

        if skip_w2 and not (keep_gu_direct or copy_gu_compact):
            if x_uniq_box is not None:
                x_uniq_box[0] = None
            del x_uniq, fp8_meta, inv_padded, padded_tok
            if release_fp8_weights and isinstance(fp8_weights, list):
                fp8_weights[0] = None
                fp8_weights[1] = None
                fp8_weights[2] = None
                fp8_weights[3] = None
            return None, None, inverse, True, (cu, rows, sorted_scores, tok_bounds)

        w13_fp8, w13_scale, w2_fp8, w2_scale = fp8_weights
        assert w13_fp8 is not None and w13_scale is not None
        if not skip_w2:
            assert w2_fp8 is not None and w2_scale is not None
        a1_s_cols = (hidden + 511) >> 9
        a2_s_cols = (inter + 511) >> 9
        num_sms = int(sm_count(dev))
        max_active = min(local_experts, max(n_recv_slot_buf, 1))
        e_steps = max(1, (local_experts - 1).bit_length())

        scale_ws = torch.empty(
            ((a1_s_cols if skip_w2 else (a1_s_cols + a2_s_cols)), m_padded),
            dtype=torch.int32,
            device=dev,
        )
        a1_scale_buf = scale_ws[:a1_s_cols]
        a2_scale_buf = scale_ws[:1] if skip_w2 else scale_ws[a1_s_cols:]
        # Disjoint half-aliasing inside out2 when 4*I <= H (e.g. Qwen3.8 H=2560,I=640; Qwen3.5
        # H=2048,I=512) and out2 is not live on comm_stream: a1_fp8 ([0, m*H)) and gate_up
        # ([m*H, m*(H+4*I))) occupy disjoint halves of out2 (m*2*H bytes), eliminating the
        # separate multi-GiB a1_fp8 allocation completely (-2.4 to -2.8 GiB peak HBM at 32K).
        a1_nbytes = m_padded * hidden
        alias_a1_gu_in_out2 = (
            (not skip_w2)
            and (not keep_gu_direct)
            and (4 * inter <= hidden)
            and wait_before_w2_ev is None
            and out_dtype == torch.bfloat16
            and (a1_nbytes % 256 == 0)
        )
        alias_gu_in_out2 = (
            ((not skip_w2) or (sorted_out_buf is not None or sorted_out_pool_box is not None))
            and (not keep_gu_direct)
            and (not alias_a1_gu_in_out2)
            and (2 * inter <= hidden)
            and (
                wait_before_w2_ev is None
                or sorted_out_buf is not None
                or sorted_out_pool_box is not None
            )
            and out_dtype == torch.bfloat16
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
            if a1_pool_box is not None:
                if a1_pool_box[0] is None or int(a1_pool_box[0].shape[0]) < m_padded:
                    a1_pool_box[0] = torch.empty(
                        (max(m_padded, int(sorted_out_pool_rows)), hidden),
                        dtype=torch.float8_e4m3fn,
                        device=dev,
                    )
                a1_fp8 = a1_pool_box[0][:m_padded]
            else:
                a1_fp8 = torch.empty((m_padded, hidden), dtype=torch.float8_e4m3fn, device=dev)
            if alias_gu_in_out2:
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
                gate_up = out2.view(-1)[: m_padded * 2 * inter].view(m_padded, 2 * inter)
            else:
                out2 = None
                gate_up = torch.empty((m_padded, 2 * inter), dtype=torch.bfloat16, device=dev)
            if skip_w2:
                a2_fp8 = None
            elif inter == hidden or (inter < hidden and out2 is not None and not copy_gu_compact):
                a2_fp8 = a1_fp8.view(-1)[: m_padded * inter].view(m_padded, inter)
            elif inter < hidden:
                # Release larger a1_fp8 right after GEMM1 before allocating smaller a2_fp8 / out2.
                a2_fp8 = None
            else:
                a2_fp8 = torch.empty((m_padded, inter), dtype=torch.float8_e4m3fn, device=dev)

        # 1. Populate aligned DeepGEMM A1 (either coalesced gather from pre-quantized FP8+scale rows
        #    or single-pass unique-token 1x128 UE8M0 quant+scatter when BF16 x_uniq is saved for bwd).
        dev_idx = -1 if dev.index is None else int(dev.index)
        s_ptr = torch.cuda.current_stream(dev).cuda_stream if dev.type == "cuda" else 0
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
                        max_src_rows=int(x_uniq.shape[0]),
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
            # When reusing a single-slot sorted_out_pool across multi-wave forward/recompute
            # (use_pingpong_sorted_out=False, wait_before_w2_ev != None), Step 1 (a1_fp8 gather)
            # overlaps safely with prev-wave combine on comm_stream because a1_fp8 lives in
            # a1_pool_box; wait on wait_before_w2_ev right before W13 overwrites aliased gate_up
            # in sorted_out_pool_box[0] (saves ~10.1 GiB gate_up + ~2.5 GiB a2_fp8 per wave).
            if alias_gu_in_out2 and wait_before_w2_ev is not None:
                torch.cuda.current_stream(dev).wait_event(wait_before_w2_ev)
                wait_before_w2_ev = None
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
            if release_fp8_weights and a1_pool_box is not None:
                a1_pool_box[0] = None
            if release_fp8_weights and isinstance(fp8_weights, list):
                fp8_weights[0] = None
                fp8_weights[1] = None
            if not skip_w2:
                if a2_fp8 is None:
                    a2_fp8 = torch.empty((m_padded, inter), dtype=torch.float8_e4m3fn, device=dev)
                # 3. Exact 0-ULP SwiGLU/SiTU + packed UE8M0 quant -> (a2_fp8, a2_scale).
                save_fc1_interleaved = bool(
                    save_fc1_mode == 3
                    and fc1_out_box is not None
                    and n_recv_slot_buf > 0
                    and is_sm100(dev)
                    and gate_up.dtype == torch.bfloat16
                    and a2_fp8.dtype == torch.float8_e4m3fn
                    and gate_up.is_contiguous()
                    and a2_fp8.is_contiguous()
                    and a2_scale_buf.is_contiguous()
                    and fp8_meta.is_contiguous()
                    and cu.is_contiguous()
                    and inter > 0
                    and inter % 128 == 0
                    and activation == W13_ACTIVATION_SWIGLU
                    and float(gate_softcap) == 0.0
                    and float(up_softcap) == 0.0
                    and float(swiglu_limit) == 0.0
                )
                if save_fc1_interleaved:
                    assert fc1_out_box is not None
                    rb_fc1 = _fc1_fp8_packed_row_bytes(inter)
                    fc1_saved_fp8 = torch.empty((n_recv_slot_buf, rb_fc1), dtype=torch.uint8, device=dev)
                    grid_swq_ci = max(1, min(n_recv_slot_buf // swq_bm + max_active, 32 * num_sms))
                    _launch_triton_cached(
                        _fp8_ep_swiglu_quant_compact_fp8_kernel,
                        ("fp8_swq_cfp8", dev_idx, local_experts, e_steps, inter, swq_bm, rb_fc1, a2_fp8.dtype),
                        (grid_swq_ci, a2_s_cols),
                        dev,
                        (gate_up, fp8_meta, cu, a2_fp8, a2_scale_buf, fc1_saved_fp8, m_padded),
                        dict(
                            NUM_EXPERTS=local_experts,
                            E_STEPS=e_steps,
                            I=inter,
                            SWQ_BM=swq_bm,
                            RB_BYTES=rb_fc1,
                            S_COLS=a2_s_cols,
                            num_warps=(2 if swq_bm <= 4 else 4),
                            enable_fp_fusion=False,
                        ),
                        stream_ptr=s_ptr,
                    )
                    fc1_out_box[0] = fc1_saved_fp8
                elif (
                    is_sm100(dev)
                    and gate_up.dtype == torch.bfloat16
                    and a2_fp8.dtype == torch.float8_e4m3fn
                    and gate_up.is_contiguous()
                    and a2_fp8.is_contiguous()
                    and a2_scale_buf.is_contiguous()
                    and fp8_meta.is_contiguous()
                    and inter > 0
                    and inter % 128 == 0
                    and gate_up.data_ptr() % 32 == 0
                    and a2_fp8.data_ptr() % 16 == 0
                ):
                    grid_swq_cute = max(1, min(n_recv_slot_buf // swq_bm + max_active, 64 * num_sms))
                    with torch.cuda.device(dev):
                        swq_runner = (
                            _get_sm100_fp8_ep_swiglu_quant_runner(gate_softcap, up_softcap)
                            if activation == W13_ACTIVATION_SITU
                            else (
                                _get_sm100_fp8_ep_swiglu_quant_runner(swiglu_limit=swiglu_limit)
                                if swiglu_limit > 0.0
                                else _get_sm100_fp8_ep_swiglu_quant_runner()
                            )
                        )
                        swq_runner(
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
                    swq_key: tuple[Any, ...] = (
                        ("fp8_swq", dev_idx, local_experts, e_steps, inter, swq_bm, gate_up.dtype, activation, gate_softcap, up_softcap)
                        if activation != W13_ACTIVATION_SWIGLU
                        else (
                            ("fp8_swq", dev_idx, local_experts, e_steps, inter, swq_bm, gate_up.dtype, "lim", float(swiglu_limit))
                            if swiglu_limit > 0.0
                            else ("fp8_swq", dev_idx, local_experts, e_steps, inter, swq_bm, gate_up.dtype)
                        )
                    )
                    swq_meta_kw: dict[str, Any] = dict(
                        NUM_EXPERTS=local_experts,
                        E_STEPS=e_steps,
                        I=inter,
                        SWQ_BM=swq_bm,
                        num_warps=4,
                        enable_fp_fusion=False,
                    )
                    if activation != W13_ACTIVATION_SWIGLU:
                        swq_meta_kw["ACTIVATION"] = activation
                        swq_meta_kw["GATE_SOFTCAP"] = gate_softcap
                        swq_meta_kw["UP_SOFTCAP"] = up_softcap
                    elif swiglu_limit > 0.0:
                        swq_meta_kw["SWIGLU_LIMIT"] = float(swiglu_limit)
                    _launch_triton_cached(
                        _fp8_ep_swiglu_quant_kernel,
                        swq_key,
                        (grid_swq, a2_s_cols),
                        dev,
                        (gate_up, fp8_meta, a2_fp8, a2_scale_buf, m_padded),
                        swq_meta_kw,
                        stream_ptr=s_ptr,
                    )
            if keep_gu_direct:
                assert fc1_out_box is not None
                fc1_out_box[0] = gate_up
            elif copy_gu_compact:
                assert fc1_out_box is not None
                fc1_saved = torch.empty((fc1_save_cap, 2 * inter), dtype=torch.bfloat16, device=dev)
                row_i64 = (2 * inter * 2) >> 3
                block_c = 1024 if row_i64 >= 1024 else min(1024, max(64, triton.next_power_of_2(row_i64)))
                grid_cp = min(fc1_save_cap, max(1, 32 * num_sms))
                src_i64 = torch.empty(0, dtype=torch.int64, device=dev).set_(
                    gate_up.untyped_storage(), gate_up.storage_offset() // 4, (m_padded * row_i64,)
                )
                dst_i64 = torch.empty(0, dtype=torch.int64, device=dev).set_(
                    fc1_saved.untyped_storage(), 0, (fc1_save_cap * row_i64,)
                )
                _launch_triton_cached(
                    _copy_active_fc1_rows_kernel,
                    ("fp8_cpfc1", dev_idx, local_experts, row_i64, block_c),
                    (grid_cp,),
                    dev,
                    (src_i64, dst_i64, fp8_meta, fc1_save_cap),
                    dict(NUM_EXPERTS=local_experts, ROW_I64=row_i64, BLOCK_C=block_c, num_warps=8),
                    stream_ptr=s_ptr,
                )
                del src_i64, dst_i64
                fc1_out_box[0] = fc1_saved
            del gate_up
            if not skip_w2:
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
        if skip_w2:
            del inv_padded
            return None, None, inverse, True, (cu, rows, sorted_scores, tok_bounds)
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
        if skip_w2:
            return None, None, inverse, True, (cu, rows, sorted_scores, tok_bounds)
        _patch_quack_sm100()
        geom = infer_geometry(gate_up_weight, down_weight, 1)
        m_cfg = max(1, (n_recv_slot_buf // ep_size) // 8)
        postact = torch.empty((n_recv_slot_buf, inter), dtype=x_uniq.dtype, device=dev)
        if activation == W13_ACTIVATION_SITU:
            fc1_interleaved = torch.empty((n_recv_slot_buf, 2 * inter), dtype=x_uniq.dtype, device=dev)
            _quack_gi.gemm_tuned.fn(
                x_uniq,
                gate_up_weight.transpose(-2, -1),
                fc1_interleaved,
                cu_seqlens_m=cu,
                A_idx=rows,
                concat_layout=("B",),
                config=_quack_sm100_config("w13", m_cfg, geom),
            )
            block_i = 256 if (inter % 256 == 0) else 128
            with torch.cuda.device(dev):
                _situ_interleaved_bf16_kernel[(n_recv_slot_buf, triton.cdiv(inter, block_i))](
                    fc1_interleaved,
                    postact,
                    n_recv_slot_buf,
                    INTER=inter,
                    BLOCK_I=block_i,
                    GATE_SOFTCAP=gate_softcap,
                    UP_SOFTCAP=up_softcap,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            del fc1_interleaved
        else:
            quack_act = "geglu" if activation == W13_ACTIVATION_GEGLU else "swiglu"
            _quack_gi.gemm_act(
                x_uniq,
                gate_up_weight.transpose(-2, -1),
                activation=quack_act,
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
    act_kw: dict[str, Any] = (
        dict(activation=activation, gate_softcap=gate_softcap, up_softcap=up_softcap)
        if activation != W13_ACTIVATION_SWIGLU
        else {}
    )
    if fp8_weights is not None:
        _, _, fp8_routed_fn = _get_fp8_moe_ops()
        w13_fp8, w13_scale, w2_fp8, w2_scale = fp8_weights
        fp8_routed_kw = dict(act_kw, swiglu_limit=swiglu_limit) if swiglu_limit > 0.0 else act_kw
        y_exp = fp8_routed_fn(
            x_exp,
            w13_fp8,
            w13_scale,
            w2_fp8,
            w2_scale,
            eids_exp.view(n_recv_slot_buf, 1),
            use_ue8m0=fp8_use_ue8m0,
            mask_invalid=False,
            **fp8_routed_kw,
        ).view(n_recv_slot_buf, hidden)
    else:
        y_exp = sm100_swiglu_moe_forward_routed(
            x_exp,
            gate_up_weight,
            down_weight,
            eids_exp.view(n_recv_slot_buf, 1),
            mask_invalid=False,
            **act_kw,
        ).view(n_recv_slot_buf, hidden)
    return y_exp, None, None, False, (x_exp, eids_exp, (w_exp if store_scores else None))


def _stream_local_moe_backward_dedup(
    x_uniq_box: list[torch.Tensor | None],
    dy_uniq_box: list[torch.Tensor | None],
    w13: torch.Tensor,
    w2: torch.Tensor,
    cu: torch.Tensor,
    rows: torch.Tensor,
    inverse: torch.Tensor,
    sorted_scores: torch.Tensor,
    tok_bounds: torch.Tensor,
    recv_totals: torch.Tensor,
    *,
    n_recv_tok_buf: int,
    n_recv_slot_buf: int,
    ep_size: int,
    top_k: int,
    needs: tuple[bool, bool, bool, bool],
    dw13_acc: torch.Tensor | None,
    dw2_acc: torch.Tensor | None,
    overwrite_acc: bool,
    dw13_dtype: torch.dtype,
    dw2_dtype: torch.dtype,
    wait_before_epi_ev: torch.cuda.Event | None = None,
    on_dscore_ready: Callable[[torch.Tensor], None] | None = None,
    on_dx_ready: Callable[[torch.Tensor], None] | None = None,
    act: str = "swiglu",
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    n_recv_slot_is_exact: bool = False,
    precomputed_fc1: torch.Tensor | None = None,
):
    x_uniq = x_uniq_box[0]
    dy_uniq = dy_uniq_box[0]
    assert x_uniq is not None and dy_uniq is not None
    dev = x_uniq.device
    x_dtype = x_uniq.dtype
    hidden = int(x_uniq.shape[1])
    local_experts = int(w13.shape[0])
    inter = int(w2.shape[2])
    # When exact_recv_bounds=True, n_recv_slot_buf is already the per-rank received slot count.
    m_cfg = (
        max(1, n_recv_slot_buf // max(1, top_k))
        if n_recv_slot_is_exact
        else max(1, (n_recv_slot_buf // ep_size) // max(1, top_k))
    )
    # Pass total expert scale when selecting calibrated Q38 dw13 schedules so
    # single-wave BF16 dw13 avoids the slow pingpong+use_tma_gather branch.
    cfg_experts = ep_size * local_experts

    _patch_quack_sm100()
    w13_b, w2_b = sm100_cast_expert_weights_bf16(w13, w2)

    rb_fc1_expected = _fc1_fp8_packed_row_bytes(inter) if (inter > 0 and inter % 128 == 0) else -1
    if (
        precomputed_fc1 is not None
        and precomputed_fc1.dtype == torch.uint8
        and x_dtype == torch.bfloat16
        and rb_fc1_expected > 0
        and precomputed_fc1.is_contiguous()
        and tuple(precomputed_fc1.shape) == (n_recv_slot_buf, rb_fc1_expected)
    ):
        fc1 = torch.empty((n_recv_slot_buf, 2 * inter), dtype=x_dtype, device=dev)
        if n_recv_slot_buf > 0:
            fc1_i32 = torch.empty(0, dtype=torch.int32, device=dev).set_(
                fc1.untyped_storage(), 0, (n_recv_slot_buf * inter,)
            )
            deq_bm = 4
            s_cols_fc1 = (inter + 511) >> 9
            dev_idx = -1 if dev.index is None else int(dev.index)
            grid_deq = max(1, min(triton.cdiv(n_recv_slot_buf, deq_bm), 32 * int(sm_count(dev))))
            s_ptr_bwd = torch.cuda.current_stream(dev).cuda_stream if dev.type == "cuda" else 0
            _launch_triton_cached(
                _dequant_fc1_fp8_to_interleaved_bf16_kernel,
                ("fc1_fp8_deq", dev_idx, inter, rb_fc1_expected, s_cols_fc1, deq_bm),
                (grid_deq, s_cols_fc1),
                dev,
                (precomputed_fc1, fc1_i32, n_recv_slot_buf),
                dict(I=inter, RB_BYTES=rb_fc1_expected, S_COLS=s_cols_fc1, DEQ_BM=deq_bm, num_warps=4),
                stream_ptr=s_ptr_bwd,
            )
            del fc1_i32
    elif (
        precomputed_fc1 is not None
        and precomputed_fc1.dtype == x_dtype
        and tuple(precomputed_fc1.shape) == (n_recv_slot_buf, 2 * inter)
    ):
        fc1 = precomputed_fc1
    else:
        fc1_cfg = _sm100_gemm_config("fc1", m_cfg, hidden, num_experts=local_experts)
        if (
            n_recv_slot_is_exact
            and fc1_cfg is not None
            and is_sm100(dev)
            and hidden == 4096
            and 2048 < m_cfg <= 8192
        ):
            fc1_cfg = replace(
                fc1_cfg,
                tile_m=256,
                tile_n=512,
                cluster_m=2,
                cluster_n=1,
                is_dynamic_persistent=True,
                max_swizzle_size=8,
                use_tma_gather=True,
            )
        fc1 = torch.empty((n_recv_slot_buf, 2 * inter), dtype=x_dtype, device=dev)
        _quack_gemm_tuned.fn(
            x_uniq,
            w13_b.transpose(1, 2),
            fc1,
            cu_seqlens_m=cu,
            A_idx=rows,
            concat_layout=("B",),
            config=fc1_cfg,
        )

    if wait_before_epi_ev is not None:
        torch.cuda.current_stream(dev).wait_event(wait_before_epi_ev)

    dfc1 = torch.empty_like(fc1)
    out_map: dict[str, torch.Tensor] = {"D": dfc1}
    postact = None
    if needs[2]:
        postact = torch.empty((n_recv_slot_buf, inter), dtype=x_dtype, device=dev)
        out_map["postact"] = postact

    epi_fn = (
        _select_dsitu_epi(needs[2], needs[3], gate_softcap, up_softcap)
        if act == "situ"
        else _select_dswiglu_epi(needs[2], needs[3])
    )
    epi_cfg = _sm100_gemm_config("epi", m_cfg, hidden, num_experts=local_experts)
    if (
        n_recv_slot_is_exact
        and epi_cfg is not None
        and is_sm100(dev)
        and hidden == 4096
        and 2048 < m_cfg <= 8192
    ):
        epi_cfg = replace(epi_cfg, cluster_m=2, cluster_n=1)
    epi_res = epi_fn(
        dy_uniq,
        w2_b,
        fc1,
        out=out_map,
        score=sorted_scores,
        cu_seqlens_m=cu,
        A_idx=rows,
        tuned=False,
        config=epi_cfg,
    )
    del fc1, w2_b
    dscore_sorted = epi_res["dscore"] if needs[3] else None
    del epi_res
    if dscore_sorted is not None and on_dscore_ready is not None:
        on_dscore_ready(dscore_sorted)
        dscore_sorted = None

    dw2_out = dw2_acc
    if needs[2]:
        assert postact is not None
        if dw2_out is None:
            dw2_out = torch.empty((local_experts, hidden, inter), dtype=dw2_dtype, device=dev)
            add_to_out = False
        else:
            add_to_out = not overwrite_acc
        dw2_cfg = _sm100_gemm_config(
            "dw2", m_cfg, hidden, dw2_out.dtype == torch.float32, num_experts=local_experts,
        )
        if (
            n_recv_slot_is_exact
            and dw2_cfg is not None
            and dw2_out.dtype != torch.float32
            and is_sm100(dev)
            and hidden == 4096
            and 2048 < m_cfg <= 8192
        ):
            dw2_cfg = replace(dw2_cfg, max_swizzle_size=16)
        _quack_gemm_tuned.fn(
            dy_uniq.T,
            postact,
            dw2_out,
            add_to_output=add_to_out,
            cu_seqlens_k=cu,
            A_idx=rows,
            config=dw2_cfg,
        )
        del postact
    # Release dy_uniq immediately after dw2 before allocating dw13_out / sorted_dx.
    dy_uniq_box[0] = None
    del dy_uniq

    # Allocate persistent dw13_out (w13.grad, 800 MiB) from freed postact/fc1 BEFORE allocating
    # transient sorted_dx (6.4 GiB), so w13.grad NEVER carves out of and pins a 6.4 GiB sorted_dx
    # allocator segment across layers. For bounded exact-recv waves (<=64K slots), deferring
    # dw13_out until after sorted_dx frees keeps peak HBM ~1.00x when fc1 is reused.
    dw13_out = dw13_acc
    dw13_add_to_out = False
    defer_dw13_alloc = bool(n_recv_slot_is_exact and n_recv_slot_buf <= 65536 and dw13_out is None)
    if needs[1]:
        if dw13_out is None:
            dw13_add_to_out = False
            if not defer_dw13_alloc:
                dw13_out = torch.empty((local_experts, 2 * inter, hidden), dtype=dw13_dtype, device=dev)
        else:
            dw13_add_to_out = not overwrite_acc

    dx_uniq = None
    if needs[0]:
        sorted_dx = torch.empty((n_recv_slot_buf, hidden), dtype=x_dtype, device=dev)
        dx_cfg = _sm100_gemm_config("dx", m_cfg, hidden, num_experts=local_experts)
        # On over-provisioned zero-host-sync varlen_m output buffers (>=320K rows),
        # static persistent scheduling avoids CLC empty-tile spinning (2.1-3.2x faster, 0-ULP).
        if dx_cfg is not None and n_recv_slot_buf >= 327680 and dx_cfg.is_dynamic_persistent:
            dx_cfg = replace(dx_cfg, is_dynamic_persistent=False)
        elif (
            n_recv_slot_is_exact
            and dx_cfg is not None
            and is_sm100(dev)
            and hidden == 4096
            and 2048 < m_cfg <= 8192
        ):
            dx_cfg = replace(dx_cfg, is_dynamic_persistent=True, max_swizzle_size=8)
        _quack_gemm_tuned.fn(
            dfc1,
            w13_b,
            sorted_dx,
            cu_seqlens_m=cu,
            concat_layout=("B",),
            config=dx_cfg,
        )
        del w13_b
        dx_uniq = torch.empty((n_recv_tok_buf, hidden), dtype=x_dtype, device=dev)
        block_h = 512 if hidden % 512 == 0 else min(512, max(16, triton.next_power_of_2(hidden)))
        _ep_reduce_dedup_dx_kernel[(n_recv_tok_buf,)](
            sorted_dx,
            inverse,
            tok_bounds.view(-1),
            recv_totals,
            dx_uniq,
            H=hidden,
            BLOCK_H=block_h,
            UNMASKED_H=(hidden % block_h == 0),
            max_sorted_rows=int(sorted_dx.shape[0]),
            num_warps=2 if hidden % 512 == 0 else 4,
            enable_fp_fusion=False,
        )
        del sorted_dx
        if on_dx_ready is not None:
            on_dx_ready(dx_uniq)
            dx_uniq = None
    else:
        del w13_b

    if needs[1]:
        if dw13_out is None:
            dw13_out = torch.empty((local_experts, 2 * inter, hidden), dtype=dw13_dtype, device=dev)
        dw13_cfg = _sm100_gemm_config(
            "dw13", m_cfg, hidden, dw13_out.dtype == torch.float32, num_experts=cfg_experts,
        )
        if (
            n_recv_slot_is_exact
            and dw13_cfg is not None
            and dw13_out.dtype != torch.float32
            and is_sm100(dev)
            and hidden == 4096
            and 2048 < m_cfg <= 8192
        ):
            dw13_cfg = replace(dw13_cfg, max_swizzle_size=16)
        _quack_gemm_tuned.fn(
            x_uniq.T,
            dfc1,
            dw13_out.transpose(-2, -1),
            add_to_output=dw13_add_to_out,
            cu_seqlens_k=cu,
            A_idx=rows,
            concat_layout=("out",),
            config=dw13_cfg,
        )
    del dfc1
    x_uniq_box[0] = None
    del x_uniq
    return dx_uniq, dw13_out, dw2_out, dscore_sorted


def _launch_deferred_shared_leaves(
    shared_leaves_fn: Callable[[], torch.Tensor],
    shared_overlap_ctx: tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event] | None,
    main_stream: torch.cuda.Stream,
    *,
    start_ev_recorded: bool = False,
) -> tuple[torch.Tensor, bool]:
    """Launch deferred ``shared_leaves_fn`` on ``shared_overlap_ctx`` stream (or sync fallback)."""
    if shared_overlap_ctx is None:
        return shared_leaves_fn(), False
    sh_stream, start_ev, done_ev = shared_overlap_ctx
    if not start_ev_recorded:
        start_ev.record(main_stream)
    succeeded = False
    try:
        with torch.cuda.stream(sh_stream):
            sh_stream.wait_event(start_ev)
            leaves_t = shared_leaves_fn()
            succeeded = True
    finally:
        done_ev.record(sh_stream)
        if not succeeded:
            main_stream.wait_event(done_ev)
    return leaves_t, True


def _join_deferred_shared_leaves(
    shared_leaves: torch.Tensor | None,
    shared_overlap_ctx: tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event] | None,
    main_stream: torch.cuda.Stream,
) -> None:
    """Synchronize deferred ``shared_leaves`` onto ``main_stream`` before combine reads it."""
    if shared_overlap_ctx is None:
        return
    _, _, done_ev = shared_overlap_ctx
    main_stream.wait_event(done_ev)
    if shared_leaves is not None and shared_leaves.is_cuda:
        shared_leaves.record_stream(main_stream)


def _unpack_shared_mlp_result(
    result: Any,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Unpack ``shared_mlp_fn()`` returning either ``sh_out`` or ``(sh_out, saved_tensors)``."""
    if isinstance(result, tuple):
        if len(result) != 2:
            raise ValueError(
                f"shared_mlp_fn tuple result must be (output, saved_tensors), got len={len(result)}"
            )
        out_t, saved = result
        return out_t, tuple(saved)
    return result, ()


def _run_stream_wave_combine(
    y_back: torch.Tensor,
    wts_w: torch.Tensor,
    ids_w: torch.Tensor,
    inv_perm: torch.Tensor,
    out_w: torch.Tensor,
    *,
    lo: int,
    m_w: int,
    m_local: int,
    is_full_slice: bool,
    hidden: int,
    top_k: int,
    e_total: int,
    ep_tree_leaves: int,
    shared_leaves: torch.Tensor | None,
    multi_leaf_count: int,
    raw_slot_out: torch.Tensor | None,
    raw_slot_dest: torch.Tensor | None,
    combine_fn: Callable[..., torch.Tensor] | None = None,
) -> None:
    if m_w <= 0:
        return
    if combine_fn is not None:
        combine_fn(
            y_back,
            inv_perm,
            ids_w,
            wts_w,
            out_w,
            num_experts=e_total,
        )
        return
    if raw_slot_out is not None and raw_slot_dest is not None:
        bh = 512 if hidden % 512 == 0 else min(512, max(16, triton.next_power_of_2(hidden)))
        slot_dest_w = raw_slot_dest[lo * top_k : (lo + m_w) * top_k]
        _ep_scatter_raw_slots_kernel[(m_w * top_k,)](
            y_back,
            inv_perm,
            slot_dest_w,
            raw_slot_out,
            H=hidden,
            BLOCK_H=bh,
            UNMASKED_H=(hidden % bh == 0),
            max_src_rows=int(y_back.shape[0]),
            max_dst_rows=int(raw_slot_out.shape[0]),
            num_warps=2 if hidden % 512 == 0 else 4,
        )
    elif multi_leaf_count in (2, 4) and top_k == 10:
        block_h = min(1024, max(16, triton.next_power_of_2(hidden)))
        ep_block_h, ep_warps, unmasked_h = _ep_tree_1d_launch_cfg(
            m_w, hidden, block_h, 4 if multi_leaf_count <= 2 else 8,
        )
        _wcomb_k10_multi_leaf_kernel[(m_w,)](
            y_back,
            wts_w.view(-1),
            ids_w.view(-1),
            inv_perm,
            out_w,
            H=hidden,
            E_node=e_total,
            NUM_LEAVES=multi_leaf_count,
            BLOCK_H=ep_block_h,
            UNMASKED_H=unmasked_h,
            max_routed_rows=int(y_back.shape[0]),
            num_warps=ep_warps,
            enable_fp_fusion=False,
        )
    elif shared_leaves is not None and not is_full_slice and top_k == 10 and ep_tree_leaves in (4, 8):
        # Zero-copy strided wave combine directly over full [ep_tree_leaves, m_local, H] shared_leaves.
        block_h = min(1024, max(16, triton.next_power_of_2(hidden)))
        ep_block_h, ep_warps, unmasked_h = _ep_tree_1d_launch_cfg(m_w, hidden, block_h, ep_tree_leaves)
        _ep_stream_combine_k10_ep_tree_wave_kernel[(m_w,)](
            y_back,
            wts_w.view(-1),
            ids_w.view(-1),
            inv_perm,
            shared_leaves,
            out_w,
            lo,
            m_local,
            H=hidden,
            E_total=e_total,
            BLOCK_H=ep_block_h,
            UNMASKED_H=unmasked_h,
            VIRTUAL_EP=ep_tree_leaves,
            max_routed_rows=int(y_back.shape[0]),
            num_warps=ep_warps,
            enable_fp_fusion=False,
        )
    elif top_k == 6:
        sh_w = (
            None
            if shared_leaves is None
            else (shared_leaves if is_full_slice else shared_leaves[:, lo : lo + m_w, :].contiguous())
        )
        _get_fp8_combine_k6_ep_tree()(
            y_back,
            inv_perm,
            ids_w,
            wts_w,
            out_w,
            num_experts=e_total,
            ep_tree_leaves=ep_tree_leaves,
            shared_leaves=sh_w,
        )
    else:
        sh_w = (
            None
            if shared_leaves is None
            else (shared_leaves if is_full_slice else shared_leaves[:, lo : lo + m_w, :].contiguous())
        )
        sm100_swiglu_moe_combine_slots(
            y_back,
            wts_w,
            ids_w,
            e_total,
            inverse=inv_perm,
            out=out_w,
            ep_tree_leaves=ep_tree_leaves,
            shared_leaves=sh_w,
        )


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
            _get_sm100_ep_remote_leaf_reduce_k10_runner(leaves_per_rank)(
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
    if leaves_per_rank == 1 and hidden % 512 == 0:
        block_h = 512
        nw = 4
    elif hidden % 256 == 0:
        block_h = 256
        nw = 2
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


def _run_remote_leaf_reduce_k6(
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
            _get_sm100_ep_remote_leaf_reduce_k6_runner(leaves_per_rank)(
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
    if leaves_per_rank == 1 and hidden % 512 == 0:
        block_h = 512
        nw = 4
    elif hidden % 256 == 0:
        block_h = 256
        nw = 2
    else:
        block_h = min(256, max(16, triton.next_power_of_2(hidden)))
        nw = 2
    dev_idx = -1 if dev.index is None else int(dev.index)
    grid_n = 1 if empty else n_recv_tok_buf
    _launch_triton_cached(
        _ep_remote_leaf_reduce_k6_kernel,
        ("rleaf_k6", dev_idx, hidden, local_experts, leaves_per_rank, block_h, nw, y_src.dtype),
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


def _run_remote_leaf_reduce(
    y_src: torch.Tensor,
    y_src_idx: torch.Tensor,
    recv_slot_meta_i32: torch.Tensor,
    tok_bounds: torch.Tensor,
    recv_totals: torch.Tensor,
    *,
    top_k: int,
    n_recv_tok_buf: int,
    hidden: int,
    local_experts: int,
    leaves_per_rank: int,
    empty_local_recv: bool = False,
    cold_sync: bool = False,
) -> torch.Tensor:
    if top_k == 6:
        return _run_remote_leaf_reduce_k6(
            y_src,
            y_src_idx,
            recv_slot_meta_i32,
            tok_bounds,
            recv_totals,
            n_recv_tok_buf=n_recv_tok_buf,
            hidden=hidden,
            local_experts=local_experts,
            leaves_per_rank=leaves_per_rank,
            empty_local_recv=empty_local_recv,
            cold_sync=cold_sync,
        )
    if top_k == 8:
        return _run_remote_leaf_reduce_k8(
            y_src,
            y_src_idx,
            recv_slot_meta_i32,
            tok_bounds,
            recv_totals,
            n_recv_tok_buf=n_recv_tok_buf,
            hidden=hidden,
            local_experts=local_experts,
            leaves_per_rank=leaves_per_rank,
            empty_local_recv=empty_local_recv,
            cold_sync=cold_sync,
        )
    return _run_remote_leaf_reduce_k10(
        y_src,
        y_src_idx,
        recv_slot_meta_i32,
        tok_bounds,
        recv_totals,
        n_recv_tok_buf=n_recv_tok_buf,
        hidden=hidden,
        local_experts=local_experts,
        leaves_per_rank=leaves_per_rank,
        empty_local_recv=empty_local_recv,
        cold_sync=cold_sync,
    )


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
) -> None:
    empty = m_w <= 0
    if empty and not cold_sync:
        return
    if shared_leaves is not None and not shared_leaves.is_contiguous():
        shared_leaves = shared_leaves.contiguous()
    block_h = 512 if hidden % 512 == 0 else min(512, max(16, triton.next_power_of_2(hidden)))
    has_shared = shared_leaves is not None
    sh_ptr = shared_leaves if shared_leaves is not None else y_leaf_back
    dev = y_leaf_back.device
    dev_idx = -1 if dev.index is None else int(dev.index)
    nw = 2 if hidden % 512 == 0 else 4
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
            num_warps=nw,
            enable_fp_fusion=False,
        ),
    )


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
    activation: int = W13_ACTIVATION_SWIGLU,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_limit: float = 0.0,
    fp8_backward: bool = False,
    fc1_save_mode: int = 0,
    recompute_remaining_saves: int | None = None,
    n_shared_tail_base: int = 0,
    on_wave_out_done: Callable[[int, int], None] | None = None,
):
    if (
        not save_state_for_bwd
        and not fp8_backward
        and activation == W13_ACTIVATION_SWIGLU
        and gate_softcap == 0.0
        and up_softcap == 0.0
        and swiglu_limit == 0.0
        and int(topk_ids.shape[1]) in (8, 10)
        and is_sm100(hidden_states.device)
    ):
        from ._ep_blackwell_ce import _p2p_stream_forward_waves as _bw3d_fwd_waves

        return _bw3d_fwd_waves(
            ws,
            hidden_states,
            gate_up_weight,
            down_weight,
            topk_weights,
            topk_ids,
            m_per_rank=m_per_rank,
            ep_tree_leaves=ep_tree_leaves,
            shared_leaves=shared_leaves,
            out=out,
            save_state_for_bwd=False,
            is_capturing=is_capturing,
            exact_recv_bounds=exact_recv_bounds,
            max_send_slots_hint=max_send_slots_hint,
            valid_slots_per_rank=valid_slots_per_rank,
            multi_leaf_count=multi_leaf_count,
            raw_slot_out=raw_slot_out,
            raw_slot_dest=raw_slot_dest,
            shared_leaves_fn=shared_leaves_fn,
            shared_overlap_ctx=shared_overlap_ctx,
            fp8_w8a8=fp8_w8a8,
            fp8_use_ue8m0=fp8_use_ue8m0,
            combine_fn=combine_fn,
            shared_mlp_fn=shared_mlp_fn,
            shared_mlp_saved_out=shared_mlp_saved_out,
            on_wave_out_done=on_wave_out_done,
        )

    dev = hidden_states.device
    m_local, hidden = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    top_k = int(topk_ids.shape[1])
    local_experts = int(gate_up_weight.shape[0])
    ep_size = ws.ep_size
    e_total = ep_size * local_experts

    ws.ensure_mode(2)
    out_buf: torch.Tensor | None
    if out is not None:
        out_buf = out
    elif multi_leaf_count in (2, 4):
        out_buf = torch.empty((m_local, multi_leaf_count, hidden), dtype=torch.bfloat16, device=dev)
    else:
        out_buf = None
    waves = _stream_wave_plan(
        m_per_rank, ws.rank, top_k, valid_slots_per_rank=valid_slots_per_rank, device=dev,
    )
    saved_waves: list[Any] | None = [] if save_state_for_bwd else None
    shared_pending = False
    main_stream = torch.cuda.current_stream(dev)

    inter = int(down_weight.shape[2])
    fp8_weights: list[torch.Tensor | None] | None = None
    if fp8_w8a8:
        _validate_ep_fp8_args(fp8_w8a8, fp8_use_ue8m0, hidden, inter)

    use_quack_fwd = _can_use_direct_quack_dedup(
        dev, hidden, inter, local_experts,
    )
    k8_combine_fn_leaves = (
        _extract_k8_ep_tree_leaves_from_combine_fn(combine_fn)
        if (top_k == 8 and ep_tree_leaves == 0 and shared_leaves is None and shared_leaves_fn is None)
        else 0
    )
    k6_combine_fn_leaves = (
        _extract_k6_ep_tree_leaves_from_combine_fn(combine_fn)
        if (top_k == 6 and ep_tree_leaves == 0 and shared_leaves is None and shared_leaves_fn is None)
        else 0
    )
    eff_leaf_tree = (
        k8_combine_fn_leaves
        if k8_combine_fn_leaves > 0
        else (k6_combine_fn_leaves if k6_combine_fn_leaves > 0 else ep_tree_leaves)
    )
    leaves_per_rank = (eff_leaf_tree // ep_size) if ep_size > 0 else 0
    use_remote_leaf_combine = (
        (
            (top_k == 10 and ep_tree_leaves in (4, 8) and combine_fn is None)
            or (
                top_k == 8
                and eff_leaf_tree in (2, 4, 8)
                and (combine_fn is None or k8_combine_fn_leaves > 0)
            )
            or (
                top_k == 6
                and eff_leaf_tree in (2, 4, 8)
                and (combine_fn is None or k6_combine_fn_leaves > 0)
            )
        )
        and eff_leaf_tree >= ep_size
        and (eff_leaf_tree % ep_size == 0)
        and leaves_per_rank in (1, 2)
        and (local_experts % leaves_per_rank == 0)
        and multi_leaf_count == 0
        and raw_slot_out is None
        and use_quack_fwd
    )
    use_prequant_dispatch = bool(fp8_w8a8 and use_quack_fwd)
    disp_need_weights = bool(save_state_for_bwd or use_remote_leaf_combine)
    disp_need_bwd_meta = bool(save_state_for_bwd or use_remote_leaf_combine)
    disp_store_slot_k = bool(use_remote_leaf_combine)
    # Rank-invariant flag for cold leaf-combine JIT tracking (even if a rank has m_local == 0).
    has_shared_leaves = (shared_leaves is not None) or (shared_leaves_fn is not None)

    fp8_align = 0
    fp8_swq_bm = 4
    sort0_on_comm = False
    ovl_dg_sms = 0
    ovl_dg_comb_sms = 0
    prequant_w = False
    fp8_cold_key: tuple[int, ...] | None = None
    if fp8_w8a8 and use_quack_fwd and len(waves) > 0:
        max_wave_slots = max(1, max(w[2] * top_k for w in waves))
        est_local_slots = max(1, max_wave_slots // ep_size) if not exact_recv_bounds else max_wave_slots
        fp8_align = _select_fp8_ep_alignment(est_local_slots, local_experts)
        fp8_swq_bm = _select_fp8_swq_bm(est_local_slots)
        prequant_w = _is_fp8_weight_wrapper(gate_up_weight) and _is_fp8_weight_wrapper(down_weight)
        if not is_capturing and not exact_recv_bounds:
            w0_m_total = waves[0][2]
            w_total_us_est = (
                0.0 if prequant_w else (local_experts * (3 * inter) * hidden * 3) / 5.5e6
            )
            x_row_b = _fp8_packed_row_layout(hidden)[1] if use_prequant_dispatch else (hidden * 2)
            disp0_us_est = 70.0 + (w0_m_total * x_row_b) / 3.0e5
            sort0_on_comm = w_total_us_est > disp0_us_est
            if len(waves) > 1:
                ovl_dg_sms = _compute_overlap_dg_sms(ep_size, dev, x_row_b)
                comb_row_b = leaves_per_rank * hidden * 2 if use_remote_leaf_combine else hidden * 2
                comb_dg_sms = _compute_overlap_dg_sms(ep_size, dev, comb_row_b)
                ovl_dg_comb_sms = (
                    min(ovl_dg_sms, comb_dg_sms)
                    if (ovl_dg_sms > 0 and comb_dg_sms > 0)
                    else (ovl_dg_sms or comb_dg_sms)
                )
        fp8_cold_key: tuple[Any, ...] | None = (
            (
                hidden,
                inter,
                local_experts,
                fp8_align,
                fp8_swq_bm,
                int(use_prequant_dispatch),
                ovl_dg_sms,
                ovl_dg_comb_sms,
                float(swiglu_limit),
            )
            if swiglu_limit > 0.0
            else (
                hidden,
                inter,
                local_experts,
                fp8_align,
                fp8_swq_bm,
                int(use_prequant_dispatch),
                ovl_dg_sms,
                ovl_dg_comb_sms,
            )
        )

    leaf_cold_key: tuple[Any, ...] | None = (
        (top_k, hidden, local_experts, ep_size, eff_leaf_tree, has_shared_leaves)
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
    want_fp8_bwd_meta = bool(
        save_state_for_bwd
        and fp8_w8a8
        and fp8_backward
        and use_quack_fwd
        and fp8_align > 0
        and not is_capturing
        and not exact_recv_bounds
        and (
            _is_fp8_weight_wrapper(gate_up_weight)
            or _is_fp8_weight_wrapper(down_weight)
            or _dg_supports_kgrouped_int32_ue8m0(dev)
        )
    )
    eff_fc1_save_mode = int(fc1_save_mode) if (want_fp8_bwd_meta and fp8_align == 128) else 0
    want_exact_bf16_fc1_save = bool(
        save_state_for_bwd
        and exact_recv_bounds
        and fp8_w8a8
        and use_quack_fwd
        and not want_fp8_bwd_meta
        and activation == W13_ACTIVATION_SWIGLU
        and float(gate_softcap) == 0.0
        and float(up_softcap) == 0.0
        and float(swiglu_limit) == 0.0
        and not is_capturing
        and is_sm100(dev)
    )
    if want_fp8_bwd_meta and int(fc1_save_mode) == 2 and fp8_align != 128:
        record_degradation(
            "ep",
            "fc1_save_align_mismatch",
            (
                f"EP FP8 fc1_save disabled because forward align={fp8_align} != 128 "
                f"(E_local={local_experts}, ep={ep_size}); async bwd_meta_end stays active "
                f"with tight aligned upper bound (zero host sync), GEMM1 recomputes in backward."
            ),
            bucket=f"ep{ep_size}_e{local_experts}_a{fp8_align}",
            severity="info",
            fp8_align=fp8_align,
            local_experts=local_experts,
            ep_size=ep_size,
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
    comm_stream = getattr(ws, "comm_stream", None)
    comm_start_ev = getattr(ws, "comm_start_ev", None)
    comm_done_ev = getattr(ws, "comm_done_ev", None)
    can_check_recomp_skip = bool(
        save_state_for_bwd
        and use_quack_fwd
        and not is_capturing
        and not exact_recv_bounds
        and not is_cold_fwd
        and out is None
        and multi_leaf_count == 0
        and raw_slot_out is None
        and len(waves) > 0
    )
    # Sample rank-synchronized live HBM headroom once in Pass 2 (eff_fc1_save_mode == 2) so
    # fc1_save_cap expands cleanly on shallow/high-headroom runs (e.g. 4L at 262K with ~140 GiB
    # free) without causing Pass-1 vs Pass-2 CheckpointError (fc1_save travels via side-channel).
    fc1_avail_bytes: int | None = None
    if eff_fc1_save_mode == 2:
        local_avail = _query_available_hbm_bytes(dev)
        if ep_size > 1 and getattr(ws, "shm", None) is not None:
            local_mib = -1 if local_avail is None else (int(local_avail) // (1024 ** 2))
            min_avail_mib = min(ws.shm.exchange(local_mib))
            fc1_avail_bytes = (int(min_avail_mib) * (1024 ** 2)) if min_avail_mib >= 0 else None
        elif ep_size <= 1 and local_avail is not None:
            fc1_avail_bytes = int(local_avail)

    expected_base_saves = 0
    if can_check_recomp_skip:
        # fc1_save is passed via _EP_CKPT_FRAME_FC1_BOXES (outside ctx.save_for_backward), so
        # Pass-1 and Pass-2 always save the exact same 10 + (1 if want_fp8_bwd_meta) tensors/wave.
        expected_base_saves = 2 + int(n_shared_tail_base) + len(waves) * (
            10 + (1 if want_fp8_bwd_meta else 0)
        )
        if recompute_remaining_saves is None:
            # Non-checkpoint steady state: every rank has `recompute_remaining_saves is None`
            # (same code path, no data-dependent branch), so `_local_skip`/`_local_probe` are
            # identically False everywhere and the unanimity exchange is pure host overhead
            # (~130 us/step on cross-host NVL72).
            recompute_skip_output = False
            recomp_shared_probe = False
        elif shared_mlp_fn is None or shared_mlp_saved_out is None:
            _local_skip = bool(
                recompute_remaining_saves is not None
                and recompute_remaining_saves == expected_base_saves
            )
            recompute_skip_output = all(v == 1 for v in ws.shm.exchange(1 if _local_skip else 0))
            recomp_shared_probe = False
        else:
            _local_probe = bool(
                recompute_remaining_saves is not None
                and recompute_remaining_saves >= expected_base_saves
            )
            recomp_shared_probe = all(v == 1 for v in ws.shm.exchange(1 if _local_probe else 0))
            recompute_skip_output = False
    else:
        recompute_skip_output = False
        recomp_shared_probe = False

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
    if out_buf is None and not (recomp_shared_probe and use_comm_overlap):
        if recompute_skip_output:
            out_buf = (
                _get_dummy_bf16_1(dev).expand(m_local, hidden)
                if m_local > 0
                else torch.empty((0, hidden), dtype=torch.bfloat16, device=dev)
            )
        else:
            out_buf = torch.empty((m_local, hidden), dtype=torch.bfloat16, device=dev)
    if use_comm_overlap:
        assert comm_stream is not None and comm_start_ev is not None and comm_done_ev is not None
        num_waves = len(waves)
        use_admit_guard = bool(is_sm100(dev) and ws.admit_dev is not None)
        wait_admit_fn = _get_sm100_ep_wait_admit_runner() if use_admit_guard else None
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
        use_pingpong_sorted_out = _should_use_pingpong_sorted_out(
            dev,
            num_waves=num_waves,
            recompute_skip_output=recompute_skip_output,
            use_remote_leaf_combine=use_remote_leaf_combine,
            fp8_w8a8=fp8_w8a8,
            max_sorted_out_rows=max_sorted_out_rows,
            hidden=hidden,
            inter=inter,
            emit_telemetry=True,
        )
        sorted_out_pool_box: list[torch.Tensor | None] = [None, None] if use_pingpong_sorted_out else [None]
        a1_pool_box: list[torch.Tensor | None] = [None]
        y_back_pool: torch.Tensor | None = None
        # Keep transient main_stream-allocated scratch buffers used on comm_stream alive until
        # AFTER main_stream.wait_event(comm_done_ev) in finally (PyTorch FSDP2 wait_event-before-free
        # pattern: 100% GPU-safe with zero record_stream limbo-block Reserved HBM bloat!).
        pending_comm_bufs: list[torch.Tensor] = []
        pending_leaf_bufs: list[torch.Tensor] = []
        row_bytes_fp8_preq = _fp8_packed_row_layout(hidden)[1] if use_prequant_dispatch else 0
        tail_comb_rb = leaves_per_rank * hidden * 2 if use_remote_leaf_combine else hidden * 2
        # Always use strict complementary SM budgets (e.g. 46 P2P + 102 DG = 148 on B200):
        # static-persistent DeepGEMM CTAs split work equally 1/num_sms, so oversubscribing SMs
        # (e.g. 46 + 124 = 170 > 148) delays the extra 22 CTAs until P2P finishes and serializes
        # the full GEMM tail behind P2P (+1.55 ms/call on Wave-3 fc1, +0.8 ms/call on dW13).
        tail_shared_dg_sms = (
            _compute_overlap_dg_sms(ep_size, dev, tail_comb_rb)
            if (fp8_w8a8 and shared_mlp_fn is not None)
            else 0
        )
        disp0_shared_dg_sms = (
            _compute_overlap_dg_sms(ep_size, dev, row_bytes_fp8_preq if use_prequant_dispatch else hidden * 2)
            if (fp8_w8a8 and recomp_shared_probe)
            else 0
        )

        comm_used = False
        comm_joined = False
        shared_joined_on_comm = False
        shared_mlp_applied = False
        sh_out_deferred: torch.Tensor | None = None
        try:
            hidden_states.record_stream(comm_stream)
            topk_weights.record_stream(comm_stream)
            topk_ids.record_stream(comm_stream)
            if out_buf is not None and not recompute_skip_output and (num_waves > 1 or shared_mlp_fn is not None):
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
                record_admit_box: list[int | None] | None = None,
                async_x_copy_box: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
            ) -> dict[str, Any]:
                lo_i, hi_i, m_wt_i = waves[w_idx]
                m_wi = hi_i - lo_i
                is_full_i = lo_i == 0 and hi_i == m_local
                x_wi = hidden_states if is_full_i else hidden_states[lo_i:hi_i].contiguous()
                wts_wi = topk_weights if is_full_i else topk_weights[lo_i:hi_i].contiguous()
                ids_wi = topk_ids if is_full_i else topk_ids[lo_i:hi_i].contiguous()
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
                    record_admit_box=record_admit_box,
                    vmm_disp=(vmm_disp_1w if (num_waves == 1 and w_idx == 0) else None),
                    async_x_copy_box=async_x_copy_box,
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
                record_admit: bool = False,
            ) -> int | None:
                nonlocal shared_joined_on_comm
                comm_stream.wait_event(comb_bundle["ev_y_ready"])
                y_src_cur = comb_bundle["y_src"]
                admit_comb: int | None = None
                if use_remote_leaf_combine:
                    admit_comb = _launch_p2p_stream_transfer(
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
                        record_admit=record_admit,
                    )
                    if record_p2p_done_ev is not None:
                        record_p2p_done_ev.record(comm_stream)
                    if y_src_cur is not None:
                        pending_leaf_bufs.append(y_src_cur)
                    comb_bundle["y_src"] = None
                else:
                    admit_comb = _launch_p2p_stream_transfer(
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
                        record_admit=record_admit,
                    )
                    if record_p2p_done_ev is not None:
                        record_p2p_done_ev.record(comm_stream)
                    if y_src_cur is not None and (
                        y_src_cur.untyped_storage().data_ptr()
                        not in {
                            b.untyped_storage().data_ptr()
                            for b in sorted_out_pool_box
                            if b is not None
                        }
                    ):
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
                        ep_tree_leaves=eff_leaf_tree,
                        leaves_per_rank=leaves_per_rank,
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
                return admit_comb

            # Opt B (C -> M launch order on Wave 0): enqueue Wave 0 dispatch (+ optional sort0)
            # on high-priority comm_stream FIRST so dedup/barrier/P2P CTAs claim SMs cleanly
            # with zero straggler skew or persistent-CTA starvation, then launch FP8 expert
            # weight quantizations (w13_q + w2_q) or Pass-2 shared_mlp_fn on main_stream.
            # Pre-init 1-hop VMM pool on main_stream before Wave 0 enters comm_stream so dispatch[0]
            # (x_uniq) uses direct 1-hop NVLink VMM-P2P instead of 2-hop mailbox staging (zero host
            # sync; safe because dist.barrier runs collectively on main_stream).
            vmm_disp_1w: _Train1HopVmmPool | None = None
            if (
                num_waves == 1
                and not is_capturing
                and not exact_recv_bounds
                and ep_size in (2, 4, 8)
                and is_sm100(dev)
                and ((row_bytes_fp8_preq if use_prequant_dispatch else hidden * 2) % 32 == 0)
            ):
                _max_m_d = max(1, max(m_per_rank))
                _s0_d = max(1, _max_m_d * top_k) * (hidden * 2)
                _dy_rb_d = max(hidden * 2, _fp8_packed_row_layout(hidden)[1]) if (hidden % 128 == 0) else (hidden * 2)
                _s1_d = max(1, sum(m_per_rank)) * _dy_rb_d
                vmm_disp_1w = _get_or_init_train_1hop_vmm(ws, _s0_d, _s1_d)

            sort0_state: tuple[Any, ...] | None = None
            async_x0_box: list[tuple[torch.Tensor, torch.Tensor] | None] | None = (
                [None] if (vmm_disp_1w is not None and num_waves == 1) else None
            )
            async_x0_pending = False
            x_uniq_fwd_view: torch.Tensor | None = None
            pre_0 = _alloc_dispatch_main_stream(0)
            disp0_admit_box: list[int | None] | None = [None] if (recomp_shared_probe and use_admit_guard) else None
            w0_ovl_p2p = bool((fp8_w8a8 and num_waves > 1 and not prequant_w) or recomp_shared_probe)
            comm_start_ev.record(main_stream)
            with torch.cuda.stream(comm_stream):
                comm_used = True
                comm_stream.wait_event(comm_start_ev)
                cur_bundle = _enqueue_dispatch_on_cur_stream(
                    0,
                    overlap_p2p=w0_ovl_p2p,
                    prealloc=pre_0,
                    record_admit_box=disp0_admit_box,
                    async_x_copy_box=async_x0_box,
                )
                if sort0_on_comm and not recomp_shared_probe:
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
                if async_x0_box is not None and async_x0_box[0] is not None:
                    vmm_x_s, dst_x_s = async_x0_box[0]
                    d0_t = cur_bundle["disp"][0]
                    x_uniq_fwd_view = vmm_x_s.view(d0_t.dtype).view(d0_t.shape)
                    if save_state_for_bwd:
                        d0_t.record_stream(comm_stream)
                        pending_comm_bufs.append(d0_t)
                        dst_x_s.copy_(vmm_x_s)
                        async_x0_pending = True
            del pre_0

            if recomp_shared_probe:
                assert shared_mlp_fn is not None
                if (
                    disp0_admit_box is not None
                    and disp0_admit_box[0] is not None
                    and wait_admit_fn is not None
                    and ws.admit_dev is not None
                ):
                    wait_admit_fn(ws.admit_dev, disp0_admit_box[0])
                with _scoped_dg_num_sms(disp0_shared_dg_sms):
                    sh_out_probe, sh_saved_probe = _unpack_shared_mlp_result(shared_mlp_fn())
                _local_skip_sh = bool(
                    recompute_remaining_saves is not None
                    and recompute_remaining_saves == expected_base_saves + len(sh_saved_probe)
                )
                recompute_skip_output = all(v == 1 for v in ws.shm.exchange(1 if _local_skip_sh else 0))
                if shared_mlp_saved_out is not None and sh_saved_probe:
                    shared_mlp_saved_out.extend(sh_saved_probe)
                shared_mlp_applied = True
                if recompute_skip_output:
                    del sh_out_probe
                    out_buf = (
                        _get_dummy_bf16_1(dev).expand(m_local, hidden)
                        if m_local > 0
                        else torch.empty((0, hidden), dtype=torch.bfloat16, device=dev)
                    )
                else:
                    sh_out_deferred = sh_out_probe
                    out_buf = torch.empty((m_local, hidden), dtype=torch.bfloat16, device=dev)
                    if num_waves > 1 or shared_mlp_fn is not None:
                        out_buf.record_stream(comm_stream)

            assert out_buf is not None
            if fp8_w8a8:
                need_w13_fp8 = (not recompute_skip_output) or (
                    eff_fc1_save_mode == 2
                    and any(
                        _compute_fc1_save_cap(
                            max(1, w_i[2] * top_k),
                            local_experts,
                            ep_size,
                            inter,
                            num_waves,
                            device=dev,
                            available_memory_bytes=fc1_avail_bytes,
                        ) > 0
                        for w_i in waves
                    )
                )
                if need_w13_fp8:
                    w13_fp8, w13_scale = _prepare_single_fp8_weight(
                        gate_up_weight, use_ue8m0=fp8_use_ue8m0,
                    )
                else:
                    w13_fp8, w13_scale = None, None
                if not recompute_skip_output:
                    w2_fp8, w2_scale = _prepare_single_fp8_weight(
                        down_weight, use_ue8m0=fp8_use_ue8m0,
                    )
                else:
                    w2_fp8, w2_scale = None, None
                fp8_weights = [w13_fp8, w13_scale, w2_fp8, w2_scale]
                del w13_fp8, w13_scale, w2_fp8, w2_scale

            # Launch deferred shared_leaves_fn AFTER dispatch[0] is queued on GPU so dispatch[0]
            # starts immediately with zero CPU launch delay or barrier skew across ranks!
            if (not recompute_skip_output) and shared_leaves is None and shared_leaves_fn is not None and m_local > 0:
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

                if w_idx == 0 and sort0_on_comm and sort0_state is not None:
                    main_stream.wait_event(ev_sort0_done)
                    sort_state: tuple[Any, ...] = sort0_state
                    sort0_state = None
                    if not use_remote_leaf_combine or recompute_skip_output:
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
                    if not use_remote_leaf_combine or recompute_skip_output:
                        del recv_slot_meta_i32
                        recv_slot_meta_i32 = None  # type: ignore[assignment]
                    cur_bundle["disp"] = None
                    main_stream.wait_event(ev_x[w_idx])
                if num_waves == 1 and not async_x0_pending:
                    # Wave 0 dispatch on comm_stream has completed; release s_meta / x_fp8_packed eagerly!
                    comm_joined = True
                    pending_comm_bufs.clear()

                # Opt B (C -> M launch order): enqueue prev combine + next dispatch on comm_stream
                # BEFORE launching W13+W2 on main_stream. Keep combine[w-1] FIRST (ev_y_ready[w-1]
                # is already complete before ev_alloc[w], so P2P_combine[w-1] streams immediately
                # during W13[w]+SiTU[w] without delaying the last-wave admit barrier or pushing
                # combine into W2[w]), followed immediately by dispatch[w+1].
                next_bundle: dict[str, Any] | None = None
                wait_w2_ev: torch.cuda.Event | None = None
                w13_admit_target: int | None = None
                has_prev_comb = prev_comb is not None
                last_wave_comb_only = bool(
                    has_prev_comb
                    and (w_idx + 1 == num_waves)
                    and (not recompute_skip_output)
                    and use_admit_guard
                    and ovl_dg_comb_sms > 0
                )
                if has_prev_comb or (w_idx + 1 < num_waves):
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
                            if (not use_remote_leaf_combine) and (not use_pingpong_sorted_out):
                                wait_w2_ev = p2p_done_ev
                            w13_admit_target = _enqueue_combine_on_cur_stream(
                                prev_comb,
                                y_b_prev,
                                overlap_p2p=True,
                                record_p2p_done_ev=p2p_done_ev,
                                record_admit=last_wave_comb_only,
                            )
                            prev_comb = None
                        if pre_next is not None:
                            next_bundle = _enqueue_dispatch_on_cur_stream(
                                w_idx + 1, overlap_p2p=True, prealloc=pre_next,
                            )
                    del y_b_prev, pre_next
                if (
                    w13_admit_target is not None
                    and wait_admit_fn is not None
                    and ws.admit_dev is not None
                ):
                    wait_admit_fn(ws.admit_dev, w13_admit_target)

                # Reuse sorted_out_pool & a1_pool across multi-wave runs without segment splits.
                # With use_pingpong_sorted_out=True (L=0 FP8, 2*I<=H), alternating slots [w & 1]
                # eliminate wait_before_w2_ev stalls and enable gate_up/out2 + a2/a1 aliasing
                # at zero extra peak HBM (waiting only on ev_y_p2p_done[w-2] when w >= 2).
                use_sorted_out_pool = bool(
                    num_waves > 1
                    and (
                        not recompute_skip_output
                        or (fp8_w8a8 and eff_fc1_save_mode != 1 and 2 * inter <= hidden)
                    )
                )
                pool_slot_w = (w_idx & 1) if use_pingpong_sorted_out else 0
                if use_pingpong_sorted_out and w_idx >= 2:
                    main_stream.wait_event(ev_y_p2p_done[w_idx - 2])
                cur_pool = sorted_out_pool_box[pool_slot_w] if use_sorted_out_pool else None
                cur_pool_slot_box: list[torch.Tensor | None] | None = (
                    [None] if (use_sorted_out_pool and cur_pool is None) else None
                )
                need_out_rows = (
                    _fp8_padded_rows_bound(n_recv_slot_buf, local_experts, fp8_align)
                    if fp8_w8a8 else n_recv_slot_buf
                )
                x_uniq_in = x_uniq_fwd_view if (w_idx == 0 and x_uniq_fwd_view is not None) else x_uniq
                x_uniq_box: list[torch.Tensor | None] | None = None
                if fp8_w8a8 and saved_waves is None:
                    x_uniq_box = [x_uniq_in]
                    if w_idx == 0 and x_uniq_fwd_view is not None:
                        x_uniq_fwd_view = None
                    else:
                        x_uniq = None  # type: ignore[assignment]
                fc1_cap_w = (
                    _compute_fc1_save_cap(
                        n_recv_slot_buf,
                        local_experts,
                        ep_size,
                        inter,
                        num_waves,
                        device=dev,
                        available_memory_bytes=fc1_avail_bytes,
                    )
                    if eff_fc1_save_mode == 2
                    else 0
                )
                if eff_fc1_save_mode == 2:
                    _maybe_record_fc1_save_degradation(
                        fc1_cap_w,
                        n_recv_slot_buf=n_recv_slot_buf,
                        local_experts=local_experts,
                        ep_size=ep_size,
                        inter=inter,
                        num_waves=num_waves,
                        path="overlap",
                    )
                fc1_out_box_w: list[torch.Tensor | None] | None = [None] if fc1_cap_w > 0 else None
                fc1_end_cpu_w: torch.Tensor | None = None
                fc1_end_slot_w: tuple[torch.Tensor, torch.cuda.Event] | None = None
                if want_fp8_bwd_meta:
                    if eff_fc1_save_mode == 1:
                        fc1_end_cpu_w = _CPU_NEG1_META_I64
                    else:
                        fc1_end_view_w, fc1_end_ev_w, fc1_end_cpu_w = ws.alloc_bwd_meta_slot()
                        fc1_end_slot_w = (fc1_end_view_w, fc1_end_ev_w)
                if recompute_skip_output:
                    w13_ovl_sms = ovl_dg_sms if (w_idx + 1 < num_waves) else 0
                elif num_waves > 1:
                    w13_ovl_sms = ovl_dg_comb_sms if has_prev_comb else ovl_dg_sms
                else:
                    w13_ovl_sms = 0
                # Wave 0 only runs P2P_x[1] (already done during W13[0]+SiTU[0]) and last wave has
                # no next dispatch -> both run W2 at full 148 SMs; interior waves run combine[w-1]
                # first during W13[w]+SiTU[w], so at most narrow P2P_x[w+1] overlaps W2[w].
                w2_ovl_sms = (
                    0
                    if (recompute_skip_output or w_idx == 0 or w_idx + 1 == num_waves)
                    else ovl_dg_sms
                )
                y_src, y_src_idx, bwd_inverse, used_quack, local_meta = _stream_local_moe_forward_sorted(
                    x_uniq_in,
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
                    sorted_out_pool_box=cur_pool_slot_box,
                    sorted_out_pool_rows=max_sorted_out_rows,
                    a1_pool_box=(a1_pool_box if (num_waves > 1 and fp8_w8a8) else None),
                    wait_before_w2_ev=wait_w2_ev,
                    fp8_weights=fp8_weights,
                    fp8_use_ue8m0=fp8_use_ue8m0,
                    fp8_align=fp8_align,
                    fp8_swq_bm=fp8_swq_bm,
                    fp8_prequant_x=use_prequant_dispatch,
                    hidden_override=hidden,
                    x_uniq_box=x_uniq_box,
                    release_fp8_weights=(w_idx == num_waves - 1),
                    overlap_dg_sms=w13_ovl_sms,
                    overlap_dg_w2_sms=w2_ovl_sms,
                    activation=activation,
                    gate_softcap=gate_softcap,
                    up_softcap=up_softcap,
                    swiglu_limit=swiglu_limit,
                    save_fc1_mode=eff_fc1_save_mode,
                    fc1_save_cap=fc1_cap_w,
                    fc1_out_box=fc1_out_box_w,
                    fc1_end_host_slot=fc1_end_slot_w,
                    skip_w2=recompute_skip_output,
                )
                if cur_pool_slot_box is not None and cur_pool_slot_box[0] is not None:
                    sorted_out_pool_box[pool_slot_w] = cur_pool_slot_box[0]
                del cur_pool_slot_box
                fc1_saved_w = fc1_out_box_w[0] if fc1_out_box_w is not None else None
                del cur_pool, sort_state, x_uniq_box, fc1_out_box_w, fc1_end_slot_w
                if w_idx == num_waves - 1:
                    fp8_weights = None

                if not recompute_skip_output:
                    out_w_cur = out_buf if cur_bundle["is_full_slice"] else out_buf[cur_bundle["lo"] : cur_bundle["hi"]]
                    y_leaf_uniq: torch.Tensor | None = None
                    if use_remote_leaf_combine:
                        assert recv_slot_meta_i32 is not None and y_src_idx is not None
                        tb_leaf = local_meta[3]
                        assert tb_leaf is not None
                        y_leaf_uniq = _run_remote_leaf_reduce(
                            y_src,
                            y_src_idx,
                            recv_slot_meta_i32,
                            tb_leaf,
                            recv_totals,
                            top_k=top_k,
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
                        # Single-wave FP8: overlap tail combine with shared_mlp_fn when present,
                        # otherwise run combine directly on main_stream (zero stream-switch latency!).
                        run_tail_sh_1w = bool(shared_mlp_fn is not None and not shared_mlp_applied)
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
                            if run_tail_sh_1w:
                                assert shared_mlp_fn is not None
                                pending_comm_bufs.append(y_leaf_back)
                                pending_comm_bufs.append(y_leaf_uniq)
                                ev_y_ready[0].record(main_stream)
                                with torch.cuda.stream(comm_stream):
                                    comm_used = True
                                    comm_joined = False
                                    comm_stream.wait_event(ev_y_ready[0])
                                    tail_admit_1w = _launch_p2p_stream_transfer(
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
                                        record_admit=use_admit_guard,
                                    )
                                    if m_w0 > 0:
                                        _run_home_leaf_combine_k10(
                                            y_leaf_back,
                                            tok_inv_perm,
                                            shared_leaves,
                                            out_w_cur,
                                            lo=cur_bundle["lo"],
                                            m_w=m_w0,
                                            m_local=m_local,
                                            hidden=hidden,
                                            ep_size=ep_size,
                                            ep_tree_leaves=eff_leaf_tree,
                                            leaves_per_rank=leaves_per_rank,
                                            cold_sync=bool(need_cold_leaf_sync and not is_capturing),
                                        )
                                    elif need_cold_leaf_sync and not is_capturing:
                                        _run_home_leaf_combine_k10(
                                            y_leaf_back,
                                            tok_inv_perm,
                                            shared_leaves,
                                            out_w_cur,
                                            lo=cur_bundle["lo"],
                                            m_w=0,
                                            m_local=m_local,
                                            hidden=hidden,
                                            ep_size=ep_size,
                                            ep_tree_leaves=eff_leaf_tree,
                                            leaves_per_rank=leaves_per_rank,
                                            cold_sync=True,
                                        )
                                    comm_done_ev.record(comm_stream)
                                del y_leaf_uniq, y_leaf_back
                                if tail_admit_1w is not None and wait_admit_fn is not None and ws.admit_dev is not None:
                                    wait_admit_fn(ws.admit_dev, tail_admit_1w)
                                with _scoped_dg_num_sms(tail_shared_dg_sms):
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
                                        out_w_cur,
                                        lo=cur_bundle["lo"],
                                        m_w=m_w0,
                                        m_local=m_local,
                                        hidden=hidden,
                                        ep_size=ep_size,
                                        ep_tree_leaves=eff_leaf_tree,
                                        leaves_per_rank=leaves_per_rank,
                                        cold_sync=bool(need_cold_leaf_sync and not is_capturing),
                                    )
                                elif need_cold_leaf_sync and not is_capturing:
                                    _run_home_leaf_combine_k10(
                                        y_leaf_back,
                                        tok_inv_perm,
                                        shared_leaves,
                                        out_w_cur,
                                        lo=cur_bundle["lo"],
                                        m_w=0,
                                        m_local=m_local,
                                        hidden=hidden,
                                        ep_size=ep_size,
                                        ep_tree_leaves=eff_leaf_tree,
                                        leaves_per_rank=leaves_per_rank,
                                        cold_sync=True,
                                    )
                                del y_leaf_back
                        else:
                            n_send_slot_buf = max(
                                1,
                                cur_bundle["wave_send_cap"]
                                if cur_bundle["wave_send_cap"] is not None
                                else cur_bundle["m_w"] * top_k,
                            )
                            vmm_1w: _Train1HopVmmPool | None = None
                            if (
                                num_waves == 1
                                and not is_capturing
                                and not exact_recv_bounds
                                and (hidden * 2) % 32 == 0
                                and ep_size in (2, 4, 8)
                                and is_sm100(dev)
                                and int(meta_buf.shape[0]) >= 12 * ep_size + 2
                                and y_src is not None
                                and (y_src.numel() == 0 or (y_src.data_ptr() & 31) == 0)
                            ):
                                max_m_g = max(1, max(m_per_rank))
                                slot0_need = max(1, max_m_g * top_k) * (hidden * 2)
                                dy_rb_est = (
                                    max(hidden * 2, _fp8_packed_row_layout(hidden)[1])
                                    if (hidden % 128 == 0)
                                    else (hidden * 2)
                                )
                                slot1_need = max(1, sum(m_per_rank)) * dy_rb_est
                                vmm_1w = _get_or_init_train_1hop_vmm(ws, slot0_need, slot1_need)
                            if (
                                vmm_1w is not None
                                and vmm_1w.slot_u8[0] is not None
                                and vmm_1w.slot_caps[0] >= n_send_slot_buf * hidden * 2
                            ):
                                y_back = (
                                    vmm_1w.slot_u8[0][: n_send_slot_buf * hidden * 2]
                                    .view(torch.bfloat16)
                                    .view(n_send_slot_buf, hidden)
                                )
                                peer_send_slot_st = meta_buf[11 * ep_size + 2 : 12 * ep_size + 2]
                            else:
                                vmm_1w = None
                                y_back = torch.empty((n_send_slot_buf, hidden), dtype=torch.bfloat16, device=dev)
                                peer_send_slot_st = None
                            if run_tail_sh_1w:
                                assert shared_mlp_fn is not None
                                if vmm_1w is None:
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
                                    if vmm_1w is not None and peer_send_slot_st is not None:
                                        tail_admit_1w = _launch_p2p_1hop_vmm_transfer(
                                            ws,
                                            vmm_1w,
                                            0,
                                            y_src,
                                            recv_slot_counts,
                                            recv_slot_starts,
                                            peer_send_slot_st,
                                            row_bytes=hidden * 2,
                                            src_idx=y_src_idx,
                                            overlap_mode=True,
                                            record_admit=use_admit_guard,
                                        )
                                    else:
                                        tail_admit_1w = _launch_p2p_stream_transfer(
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
                                            record_admit=use_admit_guard,
                                        )
                                    if cur_bundle["m_w"] > 0:
                                        _run_stream_wave_combine(
                                            y_back,
                                            cur_bundle["wts_w"],
                                            cur_bundle["ids_w"],
                                            inv_perm,
                                            out_w_cur,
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
                                if tail_admit_1w is not None and wait_admit_fn is not None and ws.admit_dev is not None:
                                    wait_admit_fn(ws.admit_dev, tail_admit_1w)
                                eff_tail_sh_sms = (
                                    _train_1hop_overlap_dg_sms(ep_size, dev)
                                    if vmm_1w is not None
                                    else tail_shared_dg_sms
                                )
                                with _scoped_dg_num_sms(eff_tail_sh_sms):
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
                                if vmm_1w is not None and peer_send_slot_st is not None:
                                    _launch_p2p_1hop_vmm_transfer(
                                        ws,
                                        vmm_1w,
                                        0,
                                        y_src,
                                        recv_slot_counts,
                                        recv_slot_starts,
                                        peer_send_slot_st,
                                        row_bytes=hidden * 2,
                                        src_idx=y_src_idx,
                                        overlap_mode=False,
                                    )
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
                                        out_w_cur,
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
                            "out_w": out_w_cur,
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
                            fc1_saved_w,
                            fc1_end_cpu_w,
                        )
                    )
                else:
                    del x_uniq, bwd_inverse, local_meta, send_tok_ids, tok_inv_perm, fc1_saved_w, fc1_end_cpu_w
                if next_bundle is not None:
                    cur_bundle = next_bundle

            # Tail combine (last wave gets full solo CTA grid on comm_stream, or overlaps shared_mlp_fn).
            if prev_comb is not None:
                y_b_tail = _get_y_back_view(prev_comb)
                run_tail_sh = bool(shared_mlp_fn is not None and not shared_mlp_applied)
                ev_tail_alloc.record(main_stream)
                tail_admit: int | None = None
                with torch.cuda.stream(comm_stream):
                    comm_stream.wait_event(ev_tail_alloc)
                    tail_admit = _enqueue_combine_on_cur_stream(
                        prev_comb,
                        y_b_tail,
                        overlap_p2p=run_tail_sh,
                        record_admit=bool(run_tail_sh and use_admit_guard),
                    )
                    if run_tail_sh:
                        comm_done_ev.record(comm_stream)
                del y_b_tail
                if run_tail_sh:
                    assert shared_mlp_fn is not None
                    if tail_admit is not None and wait_admit_fn is not None and ws.admit_dev is not None:
                        wait_admit_fn(ws.admit_dev, tail_admit)
                    with _scoped_dg_num_sms(tail_shared_dg_sms):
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
            a1_pool_box.clear()
            del y_back_pool
            if shared_pending:
                _join_deferred_shared_leaves(shared_leaves, shared_overlap_ctx, main_stream)
                shared_pending = False
        if sh_out_deferred is not None:
            if m_local > 0:
                out_buf.add_(sh_out_deferred)
            del sh_out_deferred
        elif shared_mlp_fn is not None and not shared_mlp_applied:
            sh_out, sh_saved = _unpack_shared_mlp_result(shared_mlp_fn())
            if (not recompute_skip_output) and m_local > 0:
                out_buf.add_(sh_out)
            del sh_out
            if shared_mlp_saved_out is not None and sh_saved:
                shared_mlp_saved_out.extend(sh_saved)
        return out_buf, saved_waves

    assert out_buf is not None
    need_cold_any = bool(
        not ws.cold_fwd_synced or need_cold_fp8_sync or need_cold_leaf_sync or need_cold_combine_sync
    )
    vmm_exact: _Train1HopVmmPool | None = None
    if (
        exact_recv_bounds
        and not is_capturing
        and len(waves) == 1
        and ep_size in (2, 4, 8)
        and is_sm100(dev)
        and (hidden * 2) % 32 == 0
    ):
        _max_m_ex = max(1, max(m_per_rank))
        _s0_ex = max(1, _max_m_ex * top_k) * (hidden * 2)
        _dy_rb_ex = (
            max(hidden * 2, _fp8_packed_row_layout(hidden)[1])
            if (hidden % 128 == 0)
            else (hidden * 2)
        )
        _s1_ex = max(1, sum(m_per_rank)) * _dy_rb_ex
        vmm_exact = _get_or_init_train_1hop_vmm(ws, _s0_ex, _s1_ex)

    if fp8_w8a8 and len(waves) > 0:
        w13_fp8, w13_scale = _prepare_single_fp8_weight(
            gate_up_weight, use_ue8m0=fp8_use_ue8m0,
        )
        if not recompute_skip_output:
            w2_fp8, w2_scale = _prepare_single_fp8_weight(
                down_weight, use_ue8m0=fp8_use_ue8m0,
            )
        else:
            w2_fp8, w2_scale = None, None
        fp8_weights = [w13_fp8, w13_scale, w2_fp8, w2_scale]
        del w13_fp8, w13_scale, w2_fp8, w2_scale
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
            wave_fp8_align = _select_fp8_ep_alignment(n_recv_slot_buf, local_experts)
            wave_fp8_swq_bm = _select_fp8_swq_bm(n_recv_slot_buf)

        empty_recv = actual_recv_slot == 0
        x_uniq_box_s: list[torch.Tensor | None] | None = None
        if fp8_w8a8 and saved_waves is None and not empty_recv:
            x_uniq_box_s = [x_uniq]
            x_uniq = None  # type: ignore[assignment]
        fc1_cap_s = (
            _compute_fc1_save_cap(
                n_recv_slot_buf,
                local_experts,
                ep_size,
                inter,
                len(waves),
                device=dev,
                available_memory_bytes=fc1_avail_bytes,
            )
            if (eff_fc1_save_mode == 2 and wave_fp8_align == 128)
            else 0
        )
        if eff_fc1_save_mode == 2 and wave_fp8_align == 128:
            _maybe_record_fc1_save_degradation(
                fc1_cap_s,
                n_recv_slot_buf=n_recv_slot_buf,
                local_experts=local_experts,
                ep_size=ep_size,
                inter=inter,
                num_waves=len(waves),
                path="sync",
            )
        save_fc1_mode_s = (
            3
            if (want_exact_bf16_fc1_save and not empty_recv and n_recv_slot_buf > 0)
            else (eff_fc1_save_mode if wave_fp8_align == 128 else 0)
        )
        fc1_out_box_s: list[torch.Tensor | None] | None = (
            [None] if (fc1_cap_s > 0 or save_fc1_mode_s == 3) else None
        )
        fc1_end_cpu_s: torch.Tensor | None = None
        fc1_end_slot_s: tuple[torch.Tensor, torch.cuda.Event] | None = None
        if want_fp8_bwd_meta:
            if eff_fc1_save_mode == 1:
                fc1_end_cpu_s = _CPU_NEG1_META_I64
            elif empty_recv:
                fc1_end_cpu_s = _CPU_ZERO_META_I64
            else:
                fc1_end_view_s, fc1_end_ev_s, fc1_end_cpu_s = ws.alloc_bwd_meta_slot()
                fc1_end_slot_s = (fc1_end_view_s, fc1_end_ev_s)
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
            # Warm the complementary overlapped DeepGEMM SM budget(s) on the cold sync pass
            # so subsequent overlapped waves hit cached cubins with zero cold JIT skew.
            overlap_dg_sms=(
                ovl_dg_comb_sms
                if (ovl_dg_comb_sms > 0 and w_idx == 1)
                else (ovl_dg_sms if (ovl_dg_sms > 0 and ovl_dg_sms != ovl_dg_comb_sms and w_idx == 0) else 0)
            ),
            overlap_dg_w2_sms=(ovl_dg_sms if (ovl_dg_sms > 0 and w_idx == 1) else 0),
            activation=activation,
            gate_softcap=gate_softcap,
            up_softcap=up_softcap,
            swiglu_limit=swiglu_limit,
            save_fc1_mode=save_fc1_mode_s,
            fc1_save_cap=fc1_cap_s,
            fc1_out_box=fc1_out_box_s,
            fc1_end_host_slot=fc1_end_slot_s,
            skip_w2=recompute_skip_output,
        )
        fc1_saved_s = fc1_out_box_s[0] if fc1_out_box_s is not None else None
        del x_uniq_box_s, fc1_out_box_s, fc1_end_slot_s
        if w_idx == len(waves) - 1:
            fp8_weights = None
        if recompute_skip_output:
            del recv_slot_meta_i32
        else:
            if use_remote_leaf_combine:
                assert y_src_idx is not None
                tb_leaf = local_meta[3]
                assert tb_leaf is not None
                y_leaf_uniq = _run_remote_leaf_reduce(
                    y_src,
                    y_src_idx,
                    recv_slot_meta_i32,
                    tb_leaf,
                    recv_totals,
                    top_k=top_k,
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
                        ep_tree_leaves=eff_leaf_tree,
                        leaves_per_rank=leaves_per_rank,
                        cold_sync=bool(need_cold_leaf_sync and not is_capturing),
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
                    ep_tree_leaves=eff_leaf_tree,
                    leaves_per_rank=leaves_per_rank,
                    cold_sync=True,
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
                    fc1_saved_s,
                    fc1_end_cpu_s,
                )
            )
        else:
            del x_uniq, bwd_inverse, local_meta, meta_buf, fc1_saved_s, fc1_end_cpu_s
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


def _build_send_slots_from_inv_perm(inv_perm: torch.Tensor, num_slots: int) -> torch.Tensor:
    """Invert ``inv_perm`` (with ``-1`` invalid entries) into ``send_slots`` without clobbering index 0."""
    dev = inv_perm.device
    if num_slots <= 0:
        return torch.zeros((1,), dtype=torch.int32, device=dev)
    # Allocate 1 trailing sentinel slot at index ``num_slots`` so all ``-1`` invalid
    # entries scatter harmlessly into the discarded sentinel without clobbering slot 0
    # and without triggering host-syncing boolean indexing.
    send_slots_ext = torch.zeros((num_slots + 1,), dtype=torch.int32, device=dev)
    valid_inv = inv_perm >= 0
    sentinel = torch.full_like(inv_perm, num_slots)
    safe_pos = torch.where(valid_inv, inv_perm, sentinel).to(torch.int64)
    slot_arange = torch.arange(num_slots, device=dev, dtype=torch.int32)
    send_slots_ext.scatter_(0, safe_pos, slot_arange)
    return send_slots_ext[:num_slots].contiguous()


def _launch_comm_stream_dx(
    ws: _SymmEPWorkspace,
    comm_stream: torch.cuda.Stream,
    main_stream: torch.cuda.Stream,
    ev_dx_ready: torch.cuda.Event,
    ev_dx_p2p_done: torch.cuda.Event | None,
    comm_done_ev: torch.cuda.Event,
    dx_uniq: torch.Tensor,
    recv_tok_counts: torch.Tensor,
    recv_tok_starts: torch.Tensor,
    send_tok_counts_l: torch.Tensor,
    send_tok_starts_l: torch.Tensor,
    tok_inv_perm: torch.Tensor,
    dx_w_out: torch.Tensor | None,
    *,
    dx_tok_back: torch.Tensor,
    m_wi: int,
    hidden: int,
    ep_size: int,
    block_h_comb: int,
    unmasked_h_comb: bool,
    overlap_mode: bool,
    pending_bufs: list[torch.Tensor],
    record_admit: bool = False,
    deferred_droute: list[tuple[Any, ...]] | None = None,
    droute_back_pool: torch.Tensor | None = None,
    dx_fp8_row_bytes: int = 0,
    dx_fp8_send_buf: torch.Tensor | None = None,
    dx_recv_totals: torch.Tensor | None = None,
    dx_n_recv_tok_buf: int = 0,
    vmm_1hop: _Train1HopVmmPool | None = None,
    peer_send_tok_starts: torch.Tensor | None = None,
) -> int | None:
    """Overlap ``dx_tok_back`` quant + P2P (+ optional tail ``droute`` flush) + home combine on ``comm_stream`` with ``dw13``."""
    # Pin dx_uniq (and optional quantized send buf) until ev_dx_p2p_done / comm_done_ev joins on main_stream.
    pending_bufs.append(dx_uniq)
    if dx_fp8_send_buf is not None:
        pending_bufs.append(dx_fp8_send_buf)
    ev_dx_ready.record(main_stream)
    tok_inv_perm.record_stream(comm_stream)
    if dx_w_out is not None:
        dx_w_out.record_stream(comm_stream)
    admit_target: int | None = None
    succeeded = False
    try:
        with torch.cuda.stream(comm_stream):
            comm_stream.wait_event(ev_dx_ready)
            if dx_fp8_send_buf is not None and dx_recv_totals is not None:
                p2p_src = _quant_pack_dx_fp8_active(
                    dx_uniq,
                    dx_recv_totals,
                    n_recv_tok_buf=dx_n_recv_tok_buf,
                    hidden=hidden,
                    out_u8=dx_fp8_send_buf,
                )
            else:
                p2p_src = dx_uniq
            rb_dx = dx_fp8_row_bytes if dx_fp8_row_bytes > 0 else hidden * 2
            if (
                vmm_1hop is not None
                and peer_send_tok_starts is not None
                and (rb_dx % 32 == 0)
                and (p2p_src.numel() == 0 or (p2p_src.data_ptr() & 31) == 0)
            ):
                admit_target = _launch_p2p_1hop_vmm_transfer(
                    ws,
                    vmm_1hop,
                    0,
                    p2p_src,
                    recv_tok_counts,
                    recv_tok_starts,
                    peer_send_tok_starts,
                    row_bytes=rb_dx,
                    src_idx=None,
                    overlap_mode=overlap_mode,
                    record_admit=record_admit,
                )
            else:
                admit_target = _launch_p2p_stream_transfer(
                    ws,
                    p2p_src,
                    dx_tok_back,
                    recv_tok_counts,
                    recv_tok_starts,
                    send_tok_counts_l,
                    send_tok_starts_l,
                    row_bytes=rb_dx,
                    src_idx=None,
                    overlap_mode=overlap_mode,
                    record_admit=record_admit,
                )
            if ev_dx_p2p_done is not None:
                ev_dx_p2p_done.record(comm_stream)
            if deferred_droute:
                # All ranks exit P2P_dx[last] in lockstep -> flush all deferred droute waves in 1 fused
                # P2P transfer on comm_stream while dw13[last] runs on main_stream (0 ms tail barrier).
                _flush_deferred_droute_p2p(
                    ws,
                    deferred_droute,
                    droute_back_pool=droute_back_pool,
                    overlap_mode=overlap_mode,
                )
            if m_wi > 0 and dx_w_out is not None:
                if dx_fp8_row_bytes > 0:
                    _combine_home_dx_dedup_fp8(
                        dx_tok_back,
                        tok_inv_perm,
                        dx_w_out,
                        m_wi=m_wi,
                        hidden=hidden,
                        ep_size=ep_size,
                    )
                else:
                    _ep_combine_home_dx_dedup_kernel[(m_wi,)](
                        dx_tok_back,
                        tok_inv_perm,
                        dx_w_out,
                        H=hidden,
                        EP_SIZE=ep_size,
                        BLOCK_H=block_h_comb,
                        UNMASKED_H=unmasked_h_comb,
                        max_dx_rows=int(dx_tok_back.shape[0]),
                        num_warps=4,
                        enable_fp_fusion=False,
                    )
            succeeded = True
    finally:
        if not succeeded:
            comm_done_ev.record(comm_stream)
            main_stream.wait_event(comm_done_ev)
    return admit_target


def _p2p_stream_backward_waves(
    ws: _SymmEPWorkspace,
    grad_output: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    saved_waves: list[Any] | None,
    recompute_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, ...]] | None,
    m_local: int,
    top_k: int,
    hidden: int,
    weights_shape: tuple[int, ...],
    weights_dtype: torch.dtype,
    hidden_shape: tuple[int, ...],
    needs: tuple[bool, bool, bool, bool],
    exact_recv_bounds: bool = False,
    max_send_slots_hint: int | None = None,
    valid_slots_per_rank: tuple[int, ...] | None = None,
    act: str = "swiglu",
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_limit: float = 0.0,
    fp8_w8a8: bool = False,
    fp8_backward: bool = False,
    fp8_use_ue8m0: bool = True,
    on_dy0_enqueued: Callable[[int | None], None] | None = None,
):
    dev = grad_output.device
    ep_size = ws.ep_size
    local_experts = int(gate_up_weight.shape[0])
    inter = int(down_weight.shape[2])
    is_capturing = torch.cuda.is_current_stream_capturing()

    ws.ensure_mode(2)
    dy_local = grad_output.reshape(m_local, hidden)
    if not dy_local.is_contiguous():
        dy_local = dy_local.contiguous()

    dx_out = torch.empty((m_local, hidden), dtype=torch.bfloat16, device=dev) if needs[0] else None
    droute_out = torch.empty(weights_shape, dtype=weights_dtype, device=dev) if needs[3] else None

    if saved_waves is not None:
        num_waves = len(saved_waves)
    else:
        assert recompute_inputs is not None
        _, _, _, m_per_rank = recompute_inputs
        waves_plan = _stream_wave_plan(
            m_per_rank, ws.rank, top_k, valid_slots_per_rank=valid_slots_per_rank, device=dev,
        )
        num_waves = len(waves_plan)

    w13_grad_dtype = _weight_grad_dtype(gate_up_weight)
    w2_grad_dtype = _weight_grad_dtype(down_weight)
    if num_waves == 0:
        dw13 = _zero_weight_grad(gate_up_weight, w13_grad_dtype) if needs[1] else None
        dw2 = _zero_weight_grad(down_weight, w2_grad_dtype) if needs[2] else None
        return (
            None if dx_out is None else dx_out.view(hidden_shape),
            dw13,
            dw2,
            droute_out,
        )

    has_fp8_w = _is_fp8_weight_wrapper(gate_up_weight) or _is_fp8_weight_wrapper(down_weight)
    use_fp8_bwd = bool(
        fp8_backward
        and is_sm100(dev)
        and (hidden % 128 == 0)
        and (inter % 128 == 0)
        and (has_fp8_w or _dg_supports_kgrouped_int32_ue8m0(dev))
    )
    if has_fp8_w and not use_fp8_bwd:
        raise ValueError(
            "FP8 expert weight wrappers in EP backward require fp8_backward=True on SM100 "
            f"with H, I multiples of 128 (got fp8_backward={fp8_backward}, H={hidden}, I={inter})"
        )
    if swiglu_limit > 0.0 and not use_fp8_bwd:
        raise ValueError(
            "EP streaming backward with swiglu_limit > 0 requires fp8_backward=True on SM100 "
            f"with H, I multiples of 128 (got swiglu_limit={swiglu_limit}, fp8_backward={fp8_backward}, "
            f"H={hidden}, I={inter})"
        )
    use_fp8_dy_prequant = bool(use_fp8_bwd and fp8_use_ue8m0)
    a1_s_cols_bwd, row_bytes_fp8_bwd, row_i32_fp8_bwd = (
        _fp8_packed_row_layout(hidden) if use_fp8_dy_prequant else (0, hidden * 2, 0)
    )
    use_fp8_dx_combine = bool(
        (use_fp8_bwd or (fp8_backward and is_sm100(dev)))
        and fp8_use_ue8m0
        and (hidden % 128 == 0)
        and (os.environ.get("EP_FP8_DX_COMBINE", "1") != "0")
    )
    _, row_bytes_dx_fp8, _ = (
        _fp8_dx_packed_row_layout(hidden) if use_fp8_dx_combine else (0, hidden * 2, 0)
    )

    # Native BF16 dw accumulation for <=4 waves preserves cos>=0.999998 vs FP32 while saving
    # ~0.9 ms and 0.6-1.2 GiB HBM; promote to FP32 above 4 waves (e.g. 6+ wave 320K).
    use_fp32_acc = num_waves > 4
    acc_dtype_13 = torch.float32 if (use_fp32_acc and needs[1]) else w13_grad_dtype
    acc_dtype_2 = torch.float32 if (use_fp32_acc and needs[2]) else w2_grad_dtype
    dw13_acc: torch.Tensor | None = None
    dw2_acc: torch.Tensor | None = None

    block_h_comb = 512 if hidden % 512 == 0 else min(512, max(16, triton.next_power_of_2(hidden)))
    unmasked_h_comb = (hidden % block_h_comb) == 0

    recompute_prequant_x = bool(
        saved_waves is None
        and fp8_w8a8
        and _can_use_direct_quack_dedup(dev, hidden, inter, local_experts)
    )
    has_packed_x = bool(
        (saved_waves is not None and any(w[7].dtype == torch.uint8 for w in saved_waves))
        or recompute_prequant_x
    )
    bwd_cold_done = (
        bool(getattr(ws, "cold_bwd_fp8_synced", False))
        if use_fp8_bwd
        else bool(getattr(ws, "cold_bwd_synced", False))
    )
    dequant_cold_done = (
        True
        if (use_fp8_bwd or not has_packed_x)
        else bool(getattr(ws, "cold_bwd_dequant_synced", False))
    )
    need_cold_bwd_sync = not (bwd_cold_done and dequant_cold_done)

    bwd_fwd_align = 128
    if use_fp8_bwd and saved_waves is not None and not exact_recv_bounds and len(saved_waves) > 0:
        _bwd_max_wave_slots = max(1, max(int(w[2]) * top_k for w in saved_waves))
        _bwd_est_local = max(1, _bwd_max_wave_slots // ep_size)
        bwd_fwd_align = _select_fp8_ep_alignment(_bwd_est_local, local_experts)

    comm_stream = getattr(ws, "comm_stream", None)
    comm_start_ev = getattr(ws, "comm_start_ev", None)
    comm_done_ev = getattr(ws, "comm_done_ev", None)
    local_ovl_ok = bool(
        not is_capturing
        and saved_waves is not None
        and not need_cold_bwd_sync
        and comm_stream is not None
        and comm_start_ev is not None
        and comm_done_ev is not None
        and all(w[3] and w[6] != 0 for w in saved_waves)
        and (num_waves > 1 or (saved_waves[0][2] * top_k >= 8192))
    )
    # Rank-consistent gate when exact_recv_bounds=True so one empty rank cannot deadlock comm_stream.
    if exact_recv_bounds and saved_waves is not None and not is_capturing and not need_cold_bwd_sync:
        use_comm_overlap = all(v == 1 for v in ws.shm.exchange(1 if local_ovl_ok else 0))
    else:
        use_comm_overlap = (not exact_recv_bounds) and local_ovl_ok

    if use_comm_overlap:
        assert (
            saved_waves is not None
            and comm_stream is not None
            and comm_start_ev is not None
            and comm_done_ev is not None
        )
        main_stream = torch.cuda.current_stream(dev)
        evs = ws.ensure_comm_events(4 * num_waves)
        ev_dy_ready = evs[0:num_waves]
        ev_dx_ready = evs[num_waves : 2 * num_waves]
        ev_dy_alloc = evs[2 * num_waves : 3 * num_waves]
        ev_dx_p2p_done = evs[3 * num_waves : 4 * num_waves]
        use_admit_guard = bool(is_sm100(dev) and ws.admit_dev is not None)
        wait_admit_fn = _get_sm100_ep_wait_admit_runner() if use_admit_guard else None
        vmm_bwd_cand: _Train1HopVmmPool | None = getattr(ws, "_train_1hop_vmm", None)
        dy_rb_bwd = row_bytes_fp8_bwd if use_fp8_dy_prequant else (hidden * 2)
        dx_rb_bwd = row_bytes_dx_fp8 if use_fp8_dx_combine else (hidden * 2)
        use_1hop_bwd = bool(
            num_waves == 1
            and not is_capturing
            and ep_size in (2, 4, 8)
            and is_sm100(dev)
            and (dy_rb_bwd % 32 == 0)
            and (dx_rb_bwd % 32 == 0)
            and vmm_bwd_cand is not None
            and not vmm_bwd_cand.failed
            and vmm_bwd_cand.slot_u8[0] is not None
            and vmm_bwd_cand.slot_u8[1] is not None
            and int(saved_waves[0][10].shape[0]) >= 12 * ep_size + 2
            and vmm_bwd_cand.slot_caps[1] >= int(saved_waves[0][4]) * dy_rb_bwd
            and vmm_bwd_cand.slot_caps[0] >= max(1, int(saved_waves[0][2])) * dx_rb_bwd
        )
        vmm_bwd: _Train1HopVmmPool | None = vmm_bwd_cand if use_1hop_bwd else None
        if use_1hop_bwd:
            dg_1hop_sms = _train_1hop_overlap_dg_sms(ep_size, dev) if use_fp8_bwd else 0
            ovl_dg_dy_sms = dg_1hop_sms
            ovl_dg_dx_sms = dg_1hop_sms
        else:
            ovl_dg_dy_sms = (
                _compute_overlap_dg_sms(ep_size, dev, row_bytes_fp8_bwd)
                if use_fp8_bwd
                else 0
            )
            ovl_dg_dx_sms = (
                _compute_overlap_dg_sms(
                    ep_size, dev, row_bytes_dx_fp8 if use_fp8_dx_combine else hidden * 2
                )
                if use_fp8_bwd
                else 0
            )
        ovl_dg_dact_sms = ovl_dg_dy_sms if use_fp8_bwd else 0
        fp8_bwd_dedup_fn = _get_fp8_moe_backward_dedup() if use_fp8_bwd else None

        # Single reusable comm scratch pools + wait_event-before-free pinning (0 limbo-block bloat!).
        sum_send_slot_bwd = max(
            1,
            sum(
                (
                    min((w[1] - w[0]) * top_k, int(max_send_slots_hint))
                    if max_send_slots_hint is not None
                    else (w[1] - w[0]) * top_k
                )
                for w in saved_waves
            ),
        )
        max_send_tok_bwd = max(
            1,
            max(
                min(
                    (w[1] - w[0]) * ep_size,
                    min((w[1] - w[0]) * top_k, int(max_send_slots_hint))
                    if max_send_slots_hint is not None
                    else (w[1] - w[0]) * top_k,
                )
                for w in saved_waves
            ),
        )
        # Defer tiny droute (~0.5 MB/wave) out of the epi -> dw2 critical path so 148-CTA QuACK dw2
        # never locks out droute across ranks; flush all waves immediately after P2P_dx[last] on
        # comm_stream (while dw13[last] runs -> 0 ms tail barrier), or solo after join if !needs[0].
        droute_back_pool: torch.Tensor | None = None
        dx_tok_back_pool: torch.Tensor | None = None
        pending_dx_bufs: list[torch.Tensor] = []
        pending_dy_bufs: list[torch.Tensor | None] = [None] * num_waves
        deferred_droute: list[tuple[Any, ...]] = []
        droute_flushed = [False]
        wt_cache_ovl: list[Any] | None = [None, None] if (use_fp8_bwd and num_waves > 1) else None

        comm_used = [False]
        try:
            dy_local.record_stream(comm_stream)
            if dx_out is not None:
                dx_out.record_stream(comm_stream)
            if droute_out is not None:
                droute_out.record_stream(comm_stream)

            def _unpack_wave_bwd(w_i: int) -> dict[str, Any]:
                entry = saved_waves[w_i]
                saved_waves[w_i] = None  # release wave activations eagerly
                if len(entry) >= 16:
                    (
                        lo_i, hi_i, _m_wt, _uq, n_tok_i, n_slot_i, act_i,
                        x_u_i, inv_i, lmeta_i, mbuf_i, s_tok_ids_i, inv_p_i, tok_inv_p_i,
                        fc1_s_i, fc1_end_i,
                    ) = entry
                else:
                    (
                        lo_i, hi_i, _m_wt, _uq, n_tok_i, n_slot_i, act_i,
                        x_u_i, inv_i, lmeta_i, mbuf_i, s_tok_ids_i, inv_p_i, tok_inv_p_i,
                    ) = entry
                    fc1_s_i, fc1_end_i = None, None
                mbuf_i.record_stream(comm_stream)
                s_tok_ids_i.record_stream(comm_stream)
                tok_inv_p_i.record_stream(comm_stream)
                m_wi = hi_i - lo_i
                w_cap_i = (
                    None
                    if max_send_slots_hint is None
                    else min(m_wi * top_k, int(max_send_slots_hint))
                )
                return {
                    "lo": lo_i,
                    "hi": hi_i,
                    "m_w": m_wi,
                    "n_recv_tok_buf": n_tok_i,
                    "n_recv_slot_buf": n_slot_i,
                    "actual_recv_slot": act_i,
                    "x_uniq": x_u_i,
                    "inverse": inv_i,
                    "local_meta": lmeta_i,
                    "meta_buf": mbuf_i,
                    "send_tok_ids": s_tok_ids_i,
                    "inv_perm": inv_p_i,
                    "tok_inv_perm": tok_inv_p_i,
                    "fc1_save": fc1_s_i,
                    "fc1_end_cpu": fc1_end_i,
                    "send_tok_counts_l": mbuf_i[0 * ep_size : 1 * ep_size],
                    "send_slot_counts_l": mbuf_i[1 * ep_size : 2 * ep_size],
                    "send_tok_starts_l": mbuf_i[2 * ep_size : 3 * ep_size],
                    "send_slot_starts_l": mbuf_i[3 * ep_size : 4 * ep_size],
                    "recv_tok_counts": mbuf_i[4 * ep_size : 5 * ep_size],
                    "recv_tok_starts": mbuf_i[5 * ep_size : 6 * ep_size],
                    "recv_slot_counts": mbuf_i[6 * ep_size : 7 * ep_size],
                    "recv_slot_starts": mbuf_i[7 * ep_size : 8 * ep_size],
                    "recv_totals": mbuf_i[8 * ep_size : 8 * ep_size + 2],
                    "peer_recv_tok_starts": (
                        mbuf_i[8 * ep_size + 2 : 9 * ep_size + 2]
                        if int(mbuf_i.shape[0]) >= 12 * ep_size + 2
                        else None
                    ),
                    "peer_send_tok_starts": (
                        mbuf_i[10 * ep_size + 2 : 11 * ep_size + 2]
                        if int(mbuf_i.shape[0]) >= 12 * ep_size + 2
                        else None
                    ),
                    "wave_send_cap": w_cap_i,
                }

            def _alloc_and_prep_dy_main(
                w_b: dict[str, Any],
                w_i: int,
                *,
                defer_quant_to_comm: bool = False,
            ) -> tuple[torch.Tensor, torch.Tensor | None]:
                n_dy_rows = int(w_b["n_recv_tok_buf"])
                if use_fp8_dy_prequant:
                    if vmm_bwd is not None and vmm_bwd.slot_u8[1] is not None:
                        dy_u = vmm_bwd.slot_u8[1][: n_dy_rows * row_bytes_fp8_bwd].view(
                            n_dy_rows, row_bytes_fp8_bwd
                        )
                    else:
                        dy_u = torch.empty(
                            (n_dy_rows, row_bytes_fp8_bwd),
                            dtype=torch.uint8,
                            device=dev,
                        )
                    lo_i, hi_i = w_b["lo"], w_b["hi"]
                    m_wi = hi_i - lo_i
                    if m_wi > 0:
                        dy_fp8_p = torch.empty((m_wi, row_bytes_fp8_bwd), dtype=torch.uint8, device=dev)
                        if not defer_quant_to_comm:
                            dy_wi = dy_local if (lo_i == 0 and hi_i == m_local) else dy_local[lo_i:hi_i]
                            _quant_pack_local_fp8_rows(
                                ws,
                                dy_wi,
                                dy_fp8_p,
                                m_w=m_wi,
                                hidden=hidden,
                                row_bytes_fp8=row_bytes_fp8_bwd,
                                row_i32_fp8=row_i32_fp8_bwd,
                                a1_s_cols_fp8=a1_s_cols_bwd,
                                cold_sync=False,
                                is_capturing=False,
                                amax_floor=_FP8_EP_BWD_AMAX_FLOOR,
                            )
                        pending_dy_bufs[w_i] = dy_fp8_p
                        return dy_u, dy_fp8_p
                    return dy_u, ws.dummy_u8
                if vmm_bwd is not None and vmm_bwd.slot_u8[1] is not None:
                    dy_u_bf16 = (
                        vmm_bwd.slot_u8[1][: n_dy_rows * hidden * 2]
                        .view(torch.bfloat16)
                        .view(n_dy_rows, hidden)
                    )
                    return dy_u_bf16, None
                return torch.empty((n_dy_rows, hidden), dtype=torch.bfloat16, device=dev), None

            def _enqueue_dy_on_cur_stream(
                w_b: dict[str, Any],
                w_i: int,
                dy_u: torch.Tensor,
                dy_src: torch.Tensor | None,
                *,
                overlap_p2p: bool,
                record_admit: bool = False,
                quant_on_cur_stream: bool = False,
            ) -> int | None:
                if dy_src is not None:
                    if quant_on_cur_stream:
                        lo_i, hi_i = w_b["lo"], w_b["hi"]
                        m_wi = hi_i - lo_i
                        if m_wi > 0:
                            dy_wi = dy_local if (lo_i == 0 and hi_i == m_local) else dy_local[lo_i:hi_i]
                            _quant_pack_local_fp8_rows(
                                ws,
                                dy_wi,
                                dy_src,
                                m_w=m_wi,
                                hidden=hidden,
                                row_bytes_fp8=row_bytes_fp8_bwd,
                                row_i32_fp8=row_i32_fp8_bwd,
                                a1_s_cols_fp8=a1_s_cols_bwd,
                                cold_sync=False,
                                is_capturing=False,
                                amax_floor=_FP8_EP_BWD_AMAX_FLOOR,
                            )
                    src_t = dy_src
                    row_b = row_bytes_fp8_bwd
                else:
                    lo_i, hi_i = w_b["lo"], w_b["hi"]
                    # dy_local is contiguous 2D [m_local, hidden], so row slice [lo_i:hi_i] is zero-copy contiguous.
                    src_t = dy_local if (lo_i == 0 and hi_i == m_local) else dy_local[lo_i:hi_i]
                    row_b = hidden * 2
                peer_rt_st = w_b["peer_recv_tok_starts"]
                if (
                    vmm_bwd is not None
                    and peer_rt_st is not None
                    and (row_b % 32 == 0)
                    and (src_t.numel() == 0 or (src_t.data_ptr() & 31) == 0)
                ):
                    admit_t = _launch_p2p_1hop_vmm_transfer(
                        ws,
                        vmm_bwd,
                        1,
                        src_t,
                        w_b["send_tok_counts_l"],
                        w_b["send_tok_starts_l"],
                        peer_rt_st,
                        row_bytes=row_b,
                        src_idx=w_b["send_tok_ids"],
                        overlap_mode=overlap_p2p,
                        record_admit=record_admit,
                    )
                else:
                    admit_t = _launch_p2p_stream_transfer(
                        ws,
                        src_t,
                        dy_u,
                        w_b["send_tok_counts_l"],
                        w_b["send_tok_starts_l"],
                        w_b["recv_tok_counts"],
                        w_b["recv_tok_starts"],
                        row_bytes=row_b,
                        src_idx=w_b["send_tok_ids"],
                        overlap_mode=overlap_p2p,
                        record_admit=record_admit,
                    )
                ev_dy_ready[w_i].record(comm_stream)
                return admit_t

            # Overlap Wave 0 dy_uniq P2P on comm_stream directly with fc1 / shared_bwd on sh_stream!
            # When fc1_save is already present and there is no shared_bwd overlap, main_stream only
            # transposes weights before blocking on ev_dy_ready[0] -> run P2P_dy[0] at full solo CTAs!
            cur_w = _unpack_wave_bwd(0)
            cur_dy_uniq, cur_dy_src = _alloc_and_prep_dy_main(cur_w, 0)
            has_pre_fc1_w0 = bool(cur_w["fc1_save"] is not None and (use_fp8_bwd or exact_recv_bounds))
            dy0_ovl_p2p = bool((not has_pre_fc1_w0) or (on_dy0_enqueued is not None))
            comm_start_ev.record(main_stream)
            dy_admit_target: int | None = None
            with torch.cuda.stream(comm_stream):
                comm_used[0] = True
                comm_stream.wait_event(comm_start_ev)
                dy_admit_target = _enqueue_dy_on_cur_stream(
                    cur_w,
                    0,
                    cur_dy_uniq,
                    cur_dy_src,
                    overlap_p2p=dy0_ovl_p2p,
                    record_admit=bool(use_admit_guard and dy0_ovl_p2p),
                )
            del cur_dy_src
            if on_dy0_enqueued is not None:
                on_dy0_enqueued(dy_admit_target)

            for w_idx in range(num_waves):
                if w_idx > 0:
                    # Release previous wave's dx_uniq once its P2P_dx_back finished (already done
                    # during prev wave's dw13 -> 0 ms wait, frees 640 MiB before next sorted_dx!).
                    if pending_dx_bufs:
                        main_stream.wait_event(ev_dx_p2p_done[w_idx - 1])
                        pending_dx_bufs.clear()

                # Opt B (C -> M launch order): enqueue next wave's dy_uniq on comm_stream BEFORE
                # launching Wave w_idx's fc1 + epi_fn on main_stream!
                next_w: dict[str, Any] | None = None
                next_dy_uniq: torch.Tensor | None = None
                if w_idx + 1 < num_waves:
                    next_w = _unpack_wave_bwd(w_idx + 1)
                    next_dy_uniq, next_dy_src = _alloc_and_prep_dy_main(
                        next_w, w_idx + 1, defer_quant_to_comm=True
                    )
                    ev_dy_alloc[w_idx].record(main_stream)
                    with torch.cuda.stream(comm_stream):
                        comm_used[0] = True
                        comm_stream.wait_event(ev_dy_alloc[w_idx])
                        next_admit = _enqueue_dy_on_cur_stream(
                            next_w,
                            w_idx + 1,
                            next_dy_uniq,
                            next_dy_src,
                            overlap_p2p=True,
                            record_admit=(use_admit_guard and dy_admit_target is None),
                            quant_on_cur_stream=True,
                        )
                        if dy_admit_target is None:
                            dy_admit_target = next_admit
                    del next_dy_src

                # Bounded C->M admission guard: wait ~5 us on main_stream until comm_stream's
                # 2-CTA-clustered P2P_dy CTAs enter SMs so 148-CTA QuACK fc1 never locks them out.
                if dy_admit_target is not None and wait_admit_fn is not None and ws.admit_dev is not None:
                    wait_admit_fn(ws.admit_dev, dy_admit_target)
                    dy_admit_target = None

                cu, rows, sorted_scores, tok_bounds = cur_w["local_meta"]
                inverse = cur_w["inverse"]
                assert inverse is not None and sorted_scores is not None and tok_bounds is not None

                # Defer tiny droute (~0.5 MB/wave) to flush solo after dw13/dx join (eliminates
                # 148-CTA dw2 lockout & multi-ms cross-rank spin-wait cascade).
                droute_cb = None
                if needs[3] and droute_out is not None:
                    lo_d, hi_d, m_wd = cur_w["lo"], cur_w["hi"], cur_w["m_w"]
                    dr_w_out = droute_out if (lo_d == 0 and hi_d == m_local) else droute_out[lo_d:hi_d]
                    n_send_slot_d = max(
                        1,
                        cur_w["wave_send_cap"] if cur_w["wave_send_cap"] is not None else m_wd * top_k,
                    )
                    r_sc_d = cur_w["recv_slot_counts"]
                    r_ss_d = cur_w["recv_slot_starts"]
                    s_sc_d = cur_w["send_slot_counts_l"]
                    s_ss_d = cur_w["send_slot_starts_l"]
                    inv_p_d = cur_w["inv_perm"]
                    inv_d = inverse

                    def droute_cb(dscore_t: torch.Tensor) -> None:
                        ds_f32 = (
                            dscore_t
                            if (dscore_t.dtype == torch.float32 and dscore_t.is_contiguous())
                            else dscore_t.to(torch.float32).contiguous()
                        )
                        deferred_droute.append(
                            (ds_f32, inv_d, r_sc_d, r_ss_d, s_sc_d, s_ss_d, inv_p_d, dr_w_out, n_send_slot_d, m_wd * top_k)
                        )

                # Opt A2: right after reduce_dedup_dx emits dx_uniq, launch P2P_dx_back + home
                # combine on comm_stream (C -> M) concurrently with dw13 on main_stream! Works on
                # BOTH 1-wave AND every wave (including tail wave) of multi-wave!
                dx_cb = None
                if needs[0] and dx_out is not None:
                    lo_x, hi_x, m_wx = cur_w["lo"], cur_w["hi"], cur_w["m_w"]
                    dx_w_out_x = dx_out if (lo_x == 0 and hi_x == m_local) else dx_out[lo_x:hi_x]
                    max_send_tok_x = max(
                        1,
                        min(
                            m_wx * ep_size,
                            cur_w["wave_send_cap"] if cur_w["wave_send_cap"] is not None else m_wx * top_k,
                        ),
                    )
                    ev_dx_w = ev_dx_ready[w_idx]
                    ev_dx_done_w = ev_dx_p2p_done[w_idx] if (w_idx + 1 < num_waves) else None
                    r_tc_x = cur_w["recv_tok_counts"]
                    r_ts_x = cur_w["recv_tok_starts"]
                    s_tc_x = cur_w["send_tok_counts_l"]
                    s_ts_x = cur_w["send_tok_starts_l"]
                    tok_inv_x = cur_w["tok_inv_perm"]
                    recv_tot_x = cur_w["recv_totals"]
                    n_tok_buf_x = cur_w["n_recv_tok_buf"]
                    peer_st_x = cur_w["peer_send_tok_starts"]
                    dx_ovl_x = bool(needs[1])
                    is_last_w = (w_idx == num_waves - 1)

                    def dx_cb(dx_u_t: torch.Tensor) -> None:
                        nonlocal dx_tok_back_pool, droute_back_pool
                        use_vmm_dx = bool(
                            vmm_bwd is not None
                            and vmm_bwd.slot_u8[0] is not None
                            and peer_st_x is not None
                            and vmm_bwd.slot_caps[0] >= max_send_tok_x * dx_rb_bwd
                        )
                        if use_fp8_dx_combine:
                            dx_send_buf = torch.empty(
                                (max(1, n_tok_buf_x), row_bytes_dx_fp8), dtype=torch.uint8, device=dev
                            )
                            if use_vmm_dx:
                                assert vmm_bwd is not None and vmm_bwd.slot_u8[0] is not None
                                dx_back_view = vmm_bwd.slot_u8[0][: max_send_tok_x * row_bytes_dx_fp8].view(
                                    max_send_tok_x, row_bytes_dx_fp8
                                )
                            else:
                                if dx_tok_back_pool is None:
                                    dx_tok_back_pool = torch.empty(
                                        (max_send_tok_bwd, row_bytes_dx_fp8), dtype=torch.uint8, device=dev
                                    )
                                dx_back_view = dx_tok_back_pool[:max_send_tok_x]
                            dx_fp8_rb = row_bytes_dx_fp8
                        else:
                            dx_send_buf = None
                            if use_vmm_dx:
                                assert vmm_bwd is not None and vmm_bwd.slot_u8[0] is not None
                                dx_back_view = (
                                    vmm_bwd.slot_u8[0][: max_send_tok_x * hidden * 2]
                                    .view(torch.bfloat16)
                                    .view(max_send_tok_x, hidden)
                                )
                            else:
                                if dx_tok_back_pool is None:
                                    dx_tok_back_pool = torch.empty(
                                        (max_send_tok_bwd, hidden), dtype=torch.bfloat16, device=dev
                                    )
                                dx_back_view = dx_tok_back_pool[:max_send_tok_x]
                            dx_fp8_rb = 0
                        tail_dr = None
                        if is_last_w and deferred_droute:
                            if droute_back_pool is None:
                                droute_back_pool = torch.empty((sum_send_slot_bwd,), dtype=torch.float32, device=dev)
                            tail_dr = deferred_droute
                            droute_flushed[0] = True
                        comm_used[0] = True
                        dx_admit = _launch_comm_stream_dx(
                            ws,
                            comm_stream,
                            main_stream,
                            ev_dx_w,
                            ev_dx_done_w,
                            comm_done_ev,
                            dx_u_t,
                            r_tc_x,
                            r_ts_x,
                            s_tc_x,
                            s_ts_x,
                            tok_inv_x,
                            dx_w_out_x,
                            dx_tok_back=dx_back_view,
                            m_wi=m_wx,
                            hidden=hidden,
                            ep_size=ep_size,
                            block_h_comb=block_h_comb,
                            unmasked_h_comb=unmasked_h_comb,
                            overlap_mode=dx_ovl_x,
                            pending_bufs=pending_dx_bufs,
                            record_admit=(use_admit_guard and dx_ovl_x),
                            deferred_droute=tail_dr,
                            droute_back_pool=droute_back_pool,
                            dx_fp8_row_bytes=dx_fp8_rb,
                            dx_fp8_send_buf=dx_send_buf,
                            dx_recv_totals=recv_tot_x,
                            dx_n_recv_tok_buf=n_tok_buf_x,
                            vmm_1hop=(vmm_bwd if use_vmm_dx else None),
                            peer_send_tok_starts=(peer_st_x if use_vmm_dx else None),
                        )
                        if dx_admit is not None and wait_admit_fn is not None and ws.admit_dev is not None:
                            wait_admit_fn(ws.admit_dev, dx_admit)

                x_u_cur = cur_w["x_uniq"]
                cur_w["x_uniq"] = None
                fc1_s_cur = cur_w["fc1_save"]
                cur_w["fc1_save"] = None
                fc1_end_cur = cur_w["fc1_end_cpu"]
                cur_w["fc1_end_cpu"] = None
                if use_fp8_bwd:
                    assert fp8_bwd_dedup_fn is not None
                    x_is_packed = bool(x_u_cur.dtype == torch.uint8)
                    x_uniq_box: list[torch.Tensor | None] = [x_u_cur]
                    dy_uniq_box: list[torch.Tensor | None] = [cur_dy_uniq]
                    del x_u_cur, cur_dy_uniq
                    end_row_cur = ws.resolve_bwd_meta_end(fc1_end_cur)
                    t_pad_ov_cur = _resolve_fp8_bwd_t_pad_cap_override(
                        end_row_cur,
                        is_capturing=is_capturing,
                        actual_recv_slot=cur_w["actual_recv_slot"],
                        recv_totals=cur_w["recv_totals"],
                        local_experts=local_experts,
                        n_recv_slot_buf=cur_w["n_recv_slot_buf"],
                        fwd_align=bwd_fwd_align,
                    )
                    pre_fc1_box: list[torch.Tensor | None] | None = None
                    if (
                        fc1_s_cur is not None
                        and not exact_recv_bounds
                        and end_row_cur is not None
                        and t_pad_ov_cur is not None
                    ):
                        if t_pad_ov_cur <= int(fc1_s_cur.shape[0]):
                            pre_fc1_box = [fc1_s_cur]
                        else:
                            record_degradation(
                                "ep",
                                "fc1_save_spilled",
                                (
                                    f"EP FP8 fc1_save overflowed due to routing skew: "
                                    f"t_pad={t_pad_ov_cur} > fc1_cap={int(fc1_s_cur.shape[0])} "
                                    f"(ep={ep_size}, waves={num_waves}); recomputing GEMM1 in backward."
                                ),
                                bucket=f"ep{ep_size}_w{num_waves}",
                                severity="warning",
                                t_pad=int(t_pad_ov_cur),
                                fc1_cap=int(fc1_s_cur.shape[0]),
                                ep_size=ep_size,
                                num_waves=num_waves,
                            )
                    del fc1_s_cur, fc1_end_cur
                    _, dw13_acc, dw2_acc, _ = fp8_bwd_dedup_fn(
                        x_uniq_box,
                        dy_uniq_box,
                        gate_up_weight,
                        down_weight,
                        cu,
                        rows,
                        inverse,
                        sorted_scores,
                        tok_bounds,
                        cur_w["recv_totals"],
                        n_recv_tok_buf=cur_w["n_recv_tok_buf"],
                        n_recv_slot_buf=cur_w["n_recv_slot_buf"],
                        ep_size=ep_size,
                        top_k=top_k,
                        needs=needs,
                        dw13_acc=dw13_acc,
                        dw2_acc=dw2_acc,
                        overwrite_acc=(dw13_acc is None and dw2_acc is None),
                        dw13_dtype=acc_dtype_13,
                        dw2_dtype=acc_dtype_2,
                        wait_before_epi_ev=ev_dy_ready[w_idx],
                        on_dscore_ready=droute_cb,
                        on_dx_ready=dx_cb,
                        hidden=hidden,
                        x_uniq_prequant_packed=x_is_packed,
                        dy_uniq_prequant_packed=use_fp8_dy_prequant,
                        overlap_dg_sms=ovl_dg_dy_sms,
                        overlap_dg_dw13_sms=(ovl_dg_dx_sms if needs[0] else 0),
                        dx_dtype=torch.bfloat16,
                        use_ue8m0=fp8_use_ue8m0,
                        precomputed_fc1_box=pre_fc1_box,
                        t_pad_cap_override=t_pad_ov_cur,
                        wt_cache=wt_cache_ovl,
                        overlap_dg_dact_sms=(ovl_dg_dact_sms if (pre_fc1_box is not None and w_idx + 1 < num_waves) else 0),
                        overlap_x_col_before_dy=False,
                        gate_softcap=gate_softcap,
                        up_softcap=up_softcap,
                        swiglu_limit=swiglu_limit,
                    )
                    del pre_fc1_box
                else:
                    pre_fc1_bf16 = fc1_s_cur if (exact_recv_bounds and fc1_s_cur is not None) else None
                    del fc1_s_cur, fc1_end_cur
                    if x_u_cur.dtype == torch.uint8:
                        x_u_bf16 = _dequant_packed_fp8_to_bf16(
                            x_u_cur,
                            cur_w["recv_totals"],
                            n_recv_tok_buf=cur_w["n_recv_tok_buf"],
                            hidden=hidden,
                        )
                        del x_u_cur
                        x_u_cur = x_u_bf16
                    x_uniq_box = [x_u_cur]
                    dy_uniq_box = [cur_dy_uniq]
                    del x_u_cur, cur_dy_uniq
                    _, dw13_acc, dw2_acc, _ = _stream_local_moe_backward_dedup(
                        x_uniq_box,
                        dy_uniq_box,
                        gate_up_weight,
                        down_weight,
                        cu,
                        rows,
                        inverse,
                        sorted_scores,
                        tok_bounds,
                        cur_w["recv_totals"],
                        n_recv_tok_buf=cur_w["n_recv_tok_buf"],
                        n_recv_slot_buf=cur_w["n_recv_slot_buf"],
                        ep_size=ep_size,
                        top_k=top_k,
                        needs=needs,
                        dw13_acc=dw13_acc,
                        dw2_acc=dw2_acc,
                        overwrite_acc=(dw13_acc is None and dw2_acc is None),
                        dw13_dtype=acc_dtype_13,
                        dw2_dtype=acc_dtype_2,
                        wait_before_epi_ev=ev_dy_ready[w_idx],
                        on_dscore_ready=droute_cb,
                        on_dx_ready=dx_cb,
                        act=act,
                        gate_softcap=gate_softcap,
                        up_softcap=up_softcap,
                        n_recv_slot_is_exact=(int(cur_w["actual_recv_slot"]) >= 0),
                        precomputed_fc1=pre_fc1_bf16,
                    )
                    del pre_fc1_bf16
                if pending_dy_bufs[w_idx] is not None:
                    main_stream.wait_event(ev_dy_ready[w_idx])
                    pending_dy_bufs[w_idx] = None
                del x_uniq_box, dy_uniq_box, cu, rows, sorted_scores, tok_bounds
                cur_w["local_meta"] = None

                if next_w is not None:
                    assert next_dy_uniq is not None
                    cur_w = next_w
                    cur_dy_uniq = next_dy_uniq

            if comm_used[0]:
                comm_done_ev.record(comm_stream)
                main_stream.wait_event(comm_done_ev)
                comm_used[0] = False
            pending_dy_bufs.clear()
            pending_dx_bufs.clear()
            dx_tok_back_pool = None
            if deferred_droute and not droute_flushed[0]:
                if droute_back_pool is None:
                    droute_back_pool = torch.empty((sum_send_slot_bwd,), dtype=torch.float32, device=dev)
                _flush_deferred_droute_p2p(
                    ws,
                    deferred_droute,
                    droute_back_pool=droute_back_pool,
                    overlap_mode=False,
                )
            deferred_droute.clear()
            droute_back_pool = None
        finally:
            if wt_cache_ovl is not None:
                wt_cache_ovl[0] = None
                wt_cache_ovl[1] = None
            if comm_used[0]:
                comm_done_ev.record(comm_stream)
                main_stream.wait_event(comm_done_ev)
            pending_dy_bufs.clear()
            pending_dx_bufs.clear()
            deferred_droute.clear()
            del droute_back_pool, dx_tok_back_pool

        if needs[1] and dw13_acc is None:
            dw13_acc = _zero_weight_grad(gate_up_weight, acc_dtype_13)
        if needs[2] and dw2_acc is None:
            dw2_acc = _zero_weight_grad(down_weight, acc_dtype_2)
        dw13_final = (
            None
            if dw13_acc is None
            else (dw13_acc if dw13_acc.dtype == w13_grad_dtype else dw13_acc.to(w13_grad_dtype))
        )
        dw2_final = (
            None
            if dw2_acc is None
            else (dw2_acc if dw2_acc.dtype == w2_grad_dtype else dw2_acc.to(w2_grad_dtype))
        )
        return (
            None if dx_out is None else dx_out.view(hidden_shape),
            dw13_final,
            dw2_final,
            droute_out,
        )

    fp8_bwd_dedup_fn_cold = _get_fp8_moe_backward_dedup() if use_fp8_bwd else None
    wt_cache_cold: list[Any] | None = [None, None] if (use_fp8_bwd and num_waves > 1) else None
    try:
      for w_idx in range(num_waves):
        fc1_save_w: torch.Tensor | None = None
        fc1_end_w: torch.Tensor | None = None
        if saved_waves is not None:
            entry_w = saved_waves[w_idx]
            saved_waves[w_idx] = None  # release wave activations eagerly
            if len(entry_w) >= 16:
                (
                    lo,
                    hi,
                    m_wave_total,
                    used_quack,
                    n_recv_tok_buf,
                    n_recv_slot_buf,
                    actual_recv_slot,
                    x_uniq,
                    inverse,
                    local_meta,
                    meta_buf,
                    send_tok_ids,
                    inv_perm,
                    tok_inv_perm,
                    fc1_save_w,
                    fc1_end_w,
                ) = entry_w
            else:
                (
                    lo,
                    hi,
                    m_wave_total,
                    used_quack,
                    n_recv_tok_buf,
                    n_recv_slot_buf,
                    actual_recv_slot,
                    x_uniq,
                    inverse,
                    local_meta,
                    meta_buf,
                    send_tok_ids,
                    inv_perm,
                    tok_inv_perm,
                ) = entry_w
            del entry_w
            send_tok_counts_l = meta_buf[0 * ep_size : 1 * ep_size]
            send_slot_counts_l = meta_buf[1 * ep_size : 2 * ep_size]
            send_tok_starts_l = meta_buf[2 * ep_size : 3 * ep_size]
            send_slot_starts_l = meta_buf[3 * ep_size : 4 * ep_size]
            recv_tok_counts = meta_buf[4 * ep_size : 5 * ep_size]
            recv_tok_starts = meta_buf[5 * ep_size : 6 * ep_size]
            recv_slot_counts = meta_buf[6 * ep_size : 7 * ep_size]
            recv_slot_starts = meta_buf[7 * ep_size : 8 * ep_size]
            recv_totals = meta_buf[8 * ep_size : 8 * ep_size + 2]
            m_w = hi - lo
            dy_w = dy_local if (lo == 0 and hi == m_local) else dy_local[lo:hi].contiguous()
            wave_send_cap = (
                None
                if max_send_slots_hint is None
                else min(m_w * top_k, int(max_send_slots_hint))
            )
        else:
            assert recompute_inputs is not None
            hidden_states, topk_weights, topk_ids_i32, _ = recompute_inputs
            lo, hi, m_wave_total = waves_plan[w_idx]
            m_w = hi - lo
            wave_send_cap = (
                None
                if max_send_slots_hint is None
                else min(m_w * top_k, int(max_send_slots_hint))
            )
            x_w = hidden_states if (lo == 0 and hi == m_local) else hidden_states[lo:hi].contiguous()
            wts_w = topk_weights if (lo == 0 and hi == m_local) else topk_weights[lo:hi].contiguous()
            ids_w = topk_ids_i32 if (lo == 0 and hi == m_local) else topk_ids_i32[lo:hi].contiguous()
            dy_w = dy_local if (lo == 0 and hi == m_local) else dy_local[lo:hi].contiguous()
            used_quack = _can_use_direct_quack_dedup(
                dev, hidden, inter, local_experts,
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
                need_weights=True,
                need_bwd_meta=True,
                is_capturing=is_capturing,
                exact_recv_bounds=exact_recv_bounds,
                max_send_slots_hint=wave_send_cap,
                prequant_fp8=bool(fp8_w8a8 and used_quack),
            )
            if actual_recv_slot == 0:
                if used_quack:
                    dummy_i = torch.zeros((1,), dtype=torch.int32, device=dev)
                    dummy_cu = torch.zeros((local_experts + 1,), dtype=torch.int32, device=dev)
                    dummy_sc = torch.zeros((1,), dtype=torch.float32, device=dev)
                    dummy_tb = torch.zeros((1, 2), dtype=torch.int32, device=dev)
                    inverse = dummy_i
                    local_meta = (dummy_cu, dummy_i, dummy_sc, dummy_tb)
                else:
                    inverse = None
                    local_meta = (
                        torch.empty((1, hidden), dtype=torch.bfloat16, device=dev),
                        torch.full((1,), -1, dtype=torch.int32, device=dev),
                        torch.zeros((1,), dtype=torch.float32, device=dev),
                    )
            elif used_quack:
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
                    store_scores=True,
                )
                local_meta = (cu, rows, sorted_scores, tok_bounds)
            else:
                ep_pow2 = max(2, triton.next_power_of_2(ep_size))
                block_h = min(1024, max(16, triton.next_power_of_2(hidden)))
                grid_h = triton.cdiv(hidden, block_h)
                x_exp = torch.empty((n_recv_slot_buf, hidden), dtype=torch.bfloat16, device=dev)
                eids_exp = torch.empty((n_recv_slot_buf,), dtype=torch.int32, device=dev)
                w_exp = torch.empty((n_recv_slot_buf,), dtype=torch.float32, device=dev)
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
                    HAS_WEIGHT=True,
                    num_warps=4,
                )
                inverse = None
                local_meta = (x_exp, eids_exp, w_exp)
            del recv_slot_meta_i32

        empty_local_recv = (actual_recv_slot == 0)
        if used_quack:
            cu, rows, sorted_scores, tok_bounds = local_meta
            assert inverse is not None and sorted_scores is not None and tok_bounds is not None
            if use_fp8_dy_prequant:
                dy_uniq = torch.empty((n_recv_tok_buf, row_bytes_fp8_bwd), dtype=torch.uint8, device=dev)
                dy_fp8_p = (
                    torch.empty((m_w, row_bytes_fp8_bwd), dtype=torch.uint8, device=dev)
                    if m_w > 0
                    else ws.dummy_u8
                )
                _quant_pack_local_fp8_rows(
                    ws,
                    dy_w,
                    dy_fp8_p,
                    m_w=m_w,
                    hidden=hidden,
                    row_bytes_fp8=row_bytes_fp8_bwd,
                    row_i32_fp8=row_i32_fp8_bwd,
                    a1_s_cols_fp8=a1_s_cols_bwd,
                    cold_sync=bool(need_cold_bwd_sync and not is_capturing),
                    is_capturing=is_capturing,
                    fallback_compile_dst=dy_uniq,
                    amax_floor=_FP8_EP_BWD_AMAX_FLOOR,
                )
                if need_cold_bwd_sync and not is_capturing:
                    torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P cuModuleLoadData serialize guard
                    ws.shm.exchange(0)
                _launch_p2p_stream_transfer(
                    ws,
                    dy_fp8_p,
                    dy_uniq,
                    send_tok_counts_l,
                    send_tok_starts_l,
                    recv_tok_counts,
                    recv_tok_starts,
                    row_bytes=row_bytes_fp8_bwd,
                    src_idx=send_tok_ids,
                )
                del dy_fp8_p
                if need_cold_bwd_sync and not is_capturing:
                    torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P cuModuleLoadData serialize guard
                    ws.shm.exchange(0)
            else:
                if not use_fp8_bwd and x_uniq.dtype == torch.uint8:
                    x_uniq = _dequant_packed_fp8_to_bf16(
                        x_uniq,
                        recv_totals,
                        n_recv_tok_buf=n_recv_tok_buf,
                        hidden=hidden,
                        empty_local_recv=empty_local_recv,
                        cold_sync=bool(need_cold_bwd_sync and not is_capturing),
                    )
                dy_uniq = torch.empty((n_recv_tok_buf, hidden), dtype=torch.bfloat16, device=dev)
                if need_cold_bwd_sync and not is_capturing:
                    torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P cuModuleLoadData serialize guard
                    ws.shm.exchange(0)
                _launch_p2p_stream_transfer(
                    ws,
                    dy_w,
                    dy_uniq,
                    send_tok_counts_l,
                    send_tok_starts_l,
                    recv_tok_counts,
                    recv_tok_starts,
                    row_bytes=hidden * 2,
                    src_idx=send_tok_ids,
                )
                if need_cold_bwd_sync and not is_capturing:
                    torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P cuModuleLoadData serialize guard
                    ws.shm.exchange(0)

            if not empty_local_recv:
                if use_fp8_bwd:
                    assert fp8_bwd_dedup_fn_cold is not None
                    x_is_packed = bool(x_uniq.dtype == torch.uint8)
                    x_uniq_box: list[torch.Tensor | None] = [x_uniq]
                    dy_uniq_box: list[torch.Tensor | None] = [dy_uniq]
                    del x_uniq, dy_uniq
                    end_row_c = None if is_capturing else ws.resolve_bwd_meta_end(fc1_end_w)
                    t_pad_ov_c = _resolve_fp8_bwd_t_pad_cap_override(
                        end_row_c,
                        is_capturing=is_capturing,
                        actual_recv_slot=actual_recv_slot,
                        recv_totals=recv_totals,
                        local_experts=local_experts,
                        n_recv_slot_buf=n_recv_slot_buf,
                        fwd_align=bwd_fwd_align,
                    )
                    pre_fc1_box_c: list[torch.Tensor | None] | None = None
                    if (
                        fc1_save_w is not None
                        and not exact_recv_bounds
                        and end_row_c is not None
                        and t_pad_ov_c is not None
                    ):
                        if t_pad_ov_c <= int(fc1_save_w.shape[0]):
                            pre_fc1_box_c = [fc1_save_w]
                        else:
                            record_degradation(
                                "ep",
                                "fc1_save_spilled",
                                (
                                    f"EP FP8 fc1_save overflowed due to routing skew: "
                                    f"t_pad={t_pad_ov_c} > fc1_cap={int(fc1_save_w.shape[0])} "
                                    f"(ep={ep_size}, waves={num_waves}); recomputing GEMM1 in backward."
                                ),
                                bucket=f"ep{ep_size}_w{num_waves}",
                                severity="warning",
                                t_pad=int(t_pad_ov_c),
                                fc1_cap=int(fc1_save_w.shape[0]),
                                ep_size=ep_size,
                                num_waves=num_waves,
                            )
                    del fc1_save_w, fc1_end_w
                    dx_uniq, dw13_acc, dw2_acc, dscore_sorted = fp8_bwd_dedup_fn_cold(
                        x_uniq_box,
                        dy_uniq_box,
                        gate_up_weight,
                        down_weight,
                        cu,
                        rows,
                        inverse,
                        sorted_scores,
                        tok_bounds,
                        recv_totals,
                        n_recv_tok_buf=n_recv_tok_buf,
                        n_recv_slot_buf=n_recv_slot_buf,
                        ep_size=ep_size,
                        top_k=top_k,
                        needs=needs,
                        dw13_acc=dw13_acc,
                        dw2_acc=dw2_acc,
                        overwrite_acc=(dw13_acc is None and dw2_acc is None),
                        dw13_dtype=acc_dtype_13,
                        dw2_dtype=acc_dtype_2,
                        hidden=hidden,
                        x_uniq_prequant_packed=x_is_packed,
                        dy_uniq_prequant_packed=use_fp8_dy_prequant,
                        overlap_dg_sms=0,
                        overlap_dg_dw13_sms=0,
                        dx_dtype=torch.bfloat16,
                        use_ue8m0=fp8_use_ue8m0,
                        precomputed_fc1_box=pre_fc1_box_c,
                        t_pad_cap_override=t_pad_ov_c,
                        wt_cache=wt_cache_cold,
                        gate_softcap=gate_softcap,
                        up_softcap=up_softcap,
                        swiglu_limit=swiglu_limit,
                    )
                    del x_uniq_box, dy_uniq_box, pre_fc1_box_c
                else:
                    pre_fc1_bf16_c = fc1_save_w if (exact_recv_bounds and fc1_save_w is not None) else None
                    del fc1_save_w, fc1_end_w
                    x_uniq_box = [x_uniq]
                    dy_uniq_box = [dy_uniq]
                    del x_uniq, dy_uniq
                    dx_uniq, dw13_acc, dw2_acc, dscore_sorted = _stream_local_moe_backward_dedup(
                        x_uniq_box,
                        dy_uniq_box,
                        gate_up_weight,
                        down_weight,
                        cu,
                        rows,
                        inverse,
                        sorted_scores,
                        tok_bounds,
                        recv_totals,
                        n_recv_tok_buf=n_recv_tok_buf,
                        n_recv_slot_buf=n_recv_slot_buf,
                        ep_size=ep_size,
                        top_k=top_k,
                        needs=needs,
                        dw13_acc=dw13_acc,
                        dw2_acc=dw2_acc,
                        overwrite_acc=(dw13_acc is None and dw2_acc is None),
                        dw13_dtype=acc_dtype_13,
                        dw2_dtype=acc_dtype_2,
                        act=act,
                        gate_softcap=gate_softcap,
                        up_softcap=up_softcap,
                        n_recv_slot_is_exact=(int(actual_recv_slot) >= 0),
                        precomputed_fc1=pre_fc1_bf16_c,
                    )
                    del x_uniq_box, dy_uniq_box, pre_fc1_bf16_c
            else:
                del x_uniq, dy_uniq, fc1_save_w, fc1_end_w
                dx_uniq = torch.empty((n_recv_tok_buf, hidden), dtype=torch.bfloat16, device=dev) if needs[0] else None
                dscore_sorted = torch.zeros((1,), dtype=torch.float32, device=dev) if needs[3] else None
            del cu, rows, sorted_scores, tok_bounds

            if needs[0]:
                assert dx_uniq is not None and dx_out is not None
                max_send_tok = max(
                    1,
                    min(
                        m_w * ep_size,
                        wave_send_cap if wave_send_cap is not None else m_w * top_k,
                    ),
                )
                if use_fp8_dx_combine:
                    dx_send_cold = _quant_pack_dx_fp8_active(
                        dx_uniq,
                        recv_totals,
                        n_recv_tok_buf=n_recv_tok_buf,
                        hidden=hidden,
                        empty_local_recv=empty_local_recv,
                        cold_sync=bool(need_cold_bwd_sync and not is_capturing),
                    )
                    del dx_uniq
                    dx_tok_back = torch.empty((max_send_tok, row_bytes_dx_fp8), dtype=torch.uint8, device=dev)
                    if need_cold_bwd_sync and not is_capturing:
                        torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P cuModuleLoadData serialize guard
                        ws.shm.exchange(0)
                    _launch_p2p_stream_transfer(
                        ws,
                        dx_send_cold,
                        dx_tok_back,
                        recv_tok_counts,
                        recv_tok_starts,
                        send_tok_counts_l,
                        send_tok_starts_l,
                        row_bytes=row_bytes_dx_fp8,
                        src_idx=None,
                    )
                    del dx_send_cold
                    if need_cold_bwd_sync and not is_capturing:
                        torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P cuModuleLoadData serialize guard
                        ws.shm.exchange(0)
                    if m_w > 0:
                        dx_w_out = dx_out if (lo == 0 and hi == m_local) else dx_out[lo:hi]
                        _combine_home_dx_dedup_fp8(
                            dx_tok_back,
                            tok_inv_perm,
                            dx_w_out,
                            m_wi=m_w,
                            hidden=hidden,
                            ep_size=ep_size,
                        )
                    elif need_cold_bwd_sync and not is_capturing:
                        _dummy_dx_out = torch.empty((1, hidden), dtype=torch.bfloat16, device=dev)
                        _dummy_tok_inv = torch.full((ep_size,), -1, dtype=torch.int32, device=dev)
                        _combine_home_dx_dedup_fp8(
                            dx_tok_back,
                            _dummy_tok_inv,
                            _dummy_dx_out,
                            m_wi=1,
                            hidden=hidden,
                            ep_size=ep_size,
                        )
                        del _dummy_dx_out, _dummy_tok_inv
                    del dx_tok_back
                else:
                    dx_tok_back = torch.empty((max_send_tok, hidden), dtype=torch.bfloat16, device=dev)
                    if need_cold_bwd_sync and not is_capturing:
                        torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P cuModuleLoadData serialize guard
                        ws.shm.exchange(0)
                    _launch_p2p_stream_transfer(
                        ws,
                        dx_uniq,
                        dx_tok_back,
                        recv_tok_counts,
                        recv_tok_starts,
                        send_tok_counts_l,
                        send_tok_starts_l,
                        row_bytes=hidden * 2,
                        src_idx=None,
                    )
                    del dx_uniq
                    if need_cold_bwd_sync and not is_capturing:
                        torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P cuModuleLoadData serialize guard
                        ws.shm.exchange(0)
                    if m_w > 0:
                        dx_w_out = dx_out if (lo == 0 and hi == m_local) else dx_out[lo:hi]
                        _ep_combine_home_dx_dedup_kernel[(m_w,)](
                            dx_tok_back,
                            tok_inv_perm,
                            dx_w_out,
                            H=hidden,
                            EP_SIZE=ep_size,
                            BLOCK_H=block_h_comb,
                            UNMASKED_H=unmasked_h_comb,
                            max_dx_rows=int(dx_tok_back.shape[0]),
                            num_warps=4,
                            enable_fp_fusion=False,
                        )
                    del dx_tok_back

            if needs[3]:
                assert dscore_sorted is not None and droute_out is not None
                n_send_slot_buf = max(1, wave_send_cap if wave_send_cap is not None else m_w * top_k)
                droute_back = torch.empty((n_send_slot_buf,), dtype=torch.float32, device=dev)
                dscore_f32 = (
                    dscore_sorted
                    if (dscore_sorted.dtype == torch.float32 and dscore_sorted.is_contiguous())
                    else dscore_sorted.to(torch.float32).contiguous()
                )
                if need_cold_bwd_sync and not is_capturing:
                    torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P cuModuleLoadData serialize guard
                    ws.shm.exchange(0)
                _launch_p2p_stream_transfer(
                    ws,
                    dscore_f32,
                    droute_back,
                    recv_slot_counts,
                    recv_slot_starts,
                    send_slot_counts_l,
                    send_slot_starts_l,
                    row_bytes=4,
                    src_idx=inverse,
                )
                del dscore_sorted
                if need_cold_bwd_sync and not is_capturing:
                    torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P cuModuleLoadData serialize guard
                    ws.shm.exchange(0)
                num_slots_w = m_w * top_k
                if num_slots_w > 0:
                    dr_w_out = droute_out if (lo == 0 and hi == m_local) else droute_out[lo:hi]
                    _ep_scatter_droute_kernel[(triton.cdiv(num_slots_w, 256),)](
                        droute_back,
                        inv_perm,
                        dr_w_out.view(-1),
                        num_slots_w,
                        BLOCK=256,
                        max_back_rows=int(droute_back.numel()),
                    )
                del droute_back
            del inverse
        else:
            # Fallback for non-QuACK geometry in streaming regime.
            x_exp, eids_exp, w_exp = local_meta
            assert w_exp is not None
            dy_uniq = torch.empty((n_recv_tok_buf, hidden), dtype=torch.bfloat16, device=dev)
            if need_cold_bwd_sync and not is_capturing:
                torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P cuModuleLoadData serialize guard
                ws.shm.exchange(0)
            _launch_p2p_stream_transfer(
                ws,
                dy_w,
                dy_uniq,
                send_tok_counts_l,
                send_tok_starts_l,
                recv_tok_counts,
                recv_tok_starts,
                row_bytes=hidden * 2,
                src_idx=send_tok_ids,
            )
            # Re-expand dy_uniq via slot metadata? For fallback, simply use non-dedup slot transfer of dy_w:
            del dy_uniq
            # Build slot-level send_tok_for_slot from inv_perm on home rank or simply send dy_w slot-wise:
            # (Only reached for tiny non-QuACK test geometries with H < 512.)
            dy_slot_src = dy_w.unsqueeze(1).expand(m_w, top_k, hidden).reshape(m_w * top_k, hidden).contiguous()
            # Map send_slot order via inverse of inv_perm (sentinel slot protects index 0):
            send_slots_fb = _build_send_slots_from_inv_perm(inv_perm, m_w * top_k)
            dy_exp = torch.empty((n_recv_slot_buf, hidden), dtype=torch.bfloat16, device=dev)
            if need_cold_bwd_sync and not is_capturing:
                torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P cuModuleLoadData serialize guard
                ws.shm.exchange(0)
            _launch_p2p_stream_transfer(
                ws,
                dy_slot_src,
                dy_exp,
                send_slot_counts_l,
                send_slot_starts_l,
                recv_slot_counts,
                recv_slot_starts,
                row_bytes=hidden * 2,
                src_idx=send_slots_fb,
            )
            if need_cold_bwd_sync and not is_capturing:
                torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P cuModuleLoadData serialize guard
                ws.shm.exchange(0)
            del dy_slot_src, send_slots_fb
            if empty_local_recv:
                dx_exp = torch.zeros((n_recv_slot_buf, hidden), dtype=torch.bfloat16, device=dev) if needs[0] else None
                dw13_w = None
                dw2_w = None
                droute_exp = torch.zeros((n_recv_slot_buf,), dtype=torch.float32, device=dev) if needs[3] else None
            else:
                bwd_act_kw = (
                    dict(act=act, gate_softcap=gate_softcap, up_softcap=up_softcap)
                    if act != "swiglu"
                    else {}
                )
                dx_exp, dw13_w, dw2_w, droute_exp = sm100_swiglu_moe_backward(
                    x_exp,
                    gate_up_weight,
                    down_weight,
                    w_exp.view(n_recv_slot_buf, 1),
                    dy_exp,
                    eids_exp.view(n_recv_slot_buf, 1),
                    needs=needs,
                    dw13_dtype=acc_dtype_13,
                    dw2_dtype=acc_dtype_2,
                    **bwd_act_kw,
                )
            del dy_exp, x_exp, eids_exp, w_exp
            if needs[1] and dw13_w is not None:
                dw13_acc = dw13_w if dw13_acc is None else (dw13_acc + dw13_w)
            if needs[2] and dw2_w is not None:
                dw2_acc = dw2_w if dw2_acc is None else (dw2_acc + dw2_w)
            if needs[0] and dx_exp is not None and dx_out is not None:
                dx_back = torch.empty((max(1, wave_send_cap if wave_send_cap is not None else m_w * top_k), hidden), dtype=torch.bfloat16, device=dev)
                if need_cold_bwd_sync and not is_capturing:
                    torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P cuModuleLoadData serialize guard
                    ws.shm.exchange(0)
                _launch_p2p_stream_transfer(
                    ws,
                    dx_exp,
                    dx_back,
                    recv_slot_counts,
                    recv_slot_starts,
                    send_slot_counts_l,
                    send_slot_starts_l,
                    row_bytes=hidden * 2,
                    src_idx=None,
                )
                if need_cold_bwd_sync and not is_capturing:
                    torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P cuModuleLoadData serialize guard
                    ws.shm.exchange(0)
                if m_w > 0:
                    dx_w_c = _combine_home_dx(dx_back, inv_perm, m_w, top_k, hidden)
                    dx_out[lo:hi].copy_(dx_w_c)
            if needs[3] and droute_exp is not None and droute_out is not None:
                droute_back = torch.empty((max(1, wave_send_cap if wave_send_cap is not None else m_w * top_k),), dtype=torch.float32, device=dev)
                if need_cold_bwd_sync and not is_capturing:
                    torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P cuModuleLoadData serialize guard
                    ws.shm.exchange(0)
                _launch_p2p_stream_transfer(
                    ws,
                    droute_exp.view(-1).to(torch.float32).contiguous(),
                    droute_back,
                    recv_slot_counts,
                    recv_slot_starts,
                    send_slot_counts_l,
                    send_slot_starts_l,
                    row_bytes=4,
                    src_idx=None,
                )
                if need_cold_bwd_sync and not is_capturing:
                    torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P cuModuleLoadData serialize guard
                    ws.shm.exchange(0)
                if m_w * top_k > 0:
                    _ep_scatter_droute_kernel[(triton.cdiv(m_w * top_k, 256),)](
                        droute_back,
                        inv_perm,
                        droute_out[lo:hi].view(-1),
                        m_w * top_k,
                        BLOCK=256,
                        max_back_rows=int(droute_back.numel()),
                    )

    finally:
        if wt_cache_cold is not None:
            wt_cache_cold[0] = None
            wt_cache_cold[1] = None

    if need_cold_bwd_sync and not is_capturing:
        torch.cuda.current_stream(dev).synchronize()  # host-sync-ok: one-time cold P2P cuModuleLoadData serialize guard
        ws.shm.exchange(0)
        if use_fp8_bwd:
            ws.cold_bwd_fp8_synced = True
        else:
            ws.cold_bwd_synced = True
            if has_packed_x:
                ws.cold_bwd_dequant_synced = True
    if is_capturing:
        ws.pool.barrier(channel=2)

    if needs[1] and dw13_acc is None:
        dw13_acc = _zero_weight_grad(gate_up_weight, acc_dtype_13)
    if needs[2] and dw2_acc is None:
        dw2_acc = _zero_weight_grad(down_weight, acc_dtype_2)

    dw13_final = (
        None
        if dw13_acc is None
        else (dw13_acc if dw13_acc.dtype == w13_grad_dtype else dw13_acc.to(w13_grad_dtype))
    )
    dw2_final = (
        None
        if dw2_acc is None
        else (dw2_acc if dw2_acc.dtype == w2_grad_dtype else dw2_acc.to(w2_grad_dtype))
    )
    return (
        None if dx_out is None else dx_out.view(hidden_shape),
        dw13_final,
        dw2_final,
        droute_out,
    )


# ---------------------------------------------------------------------------
# NCCL Fallback Helpers
# ---------------------------------------------------------------------------


def _dispatch_slots(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    local_experts: int,
    ep_size: int,
    ep_group: dist.ProcessGroup,
    need_weights: bool,
):
    dev = hidden_states.device
    m_local, hidden = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    top_k = int(topk_ids.shape[1])
    num_slots = m_local * top_k
    e_total = ep_size * local_experts
    ep_bins = max(4, triton.next_power_of_2(ep_size + 1))

    inv_perm = torch.empty((num_slots,), dtype=torch.int32, device=dev)
    single_tile = 0 < num_slots <= 512
    if single_tile:
        send_counts = torch.empty((ep_size,), dtype=torch.int64, device=dev)
        send_slots_buf = torch.empty((num_slots,), dtype=torch.int32, device=dev)
        slots_pow2 = max(64, triton.next_power_of_2(num_slots))
        _ep_bucket_single_tile_kernel[(1,)](
            topk_ids.view(-1), send_counts, inv_perm, send_slots_buf, num_slots,
            E_local=local_experts, E_total=e_total, ep_size=ep_size,
            SLOTS_POW2=slots_pow2, EP_BINS=ep_bins, num_warps=4,
        )
        tile_counts = None
        rank_starts = None
        spb = 0
        n_tiles = 1
    elif num_slots > 0:
        send_counts = torch.zeros((ep_size,), dtype=torch.int64, device=dev)
        send_slots_buf = None
        spb = 256 if num_slots <= 16384 else 512
        n_tiles = triton.cdiv(num_slots, spb)
        ep_pow2 = max(2, triton.next_power_of_2(ep_size))
        tile_counts = torch.empty((n_tiles, ep_size), dtype=torch.int32, device=dev)
        rank_starts = torch.empty((ep_size,), dtype=torch.int32, device=dev)
        block_t = min(64, max(2, triton.next_power_of_2(n_tiles)))
        _ep_bucket_hist_kernel[(n_tiles,)](
            topk_ids.view(-1), tile_counts, num_slots,
            E_local=local_experts, E_total=e_total, ep_size=ep_size,
            SLOTS_PER_TILE=spb, EP_BINS=ep_bins,
        )
        _ep_bucket_scan_kernel[(1,)](
            tile_counts, rank_starts, send_counts, n_tiles,
            ep_size=ep_size, EP_POW2=ep_pow2, BLOCK_T=block_t, num_warps=4,
        )
    else:
        send_counts = torch.zeros((ep_size,), dtype=torch.int64, device=dev)
        send_slots_buf = None
        tile_counts = None
        rank_starts = None
        spb = 0
        n_tiles = 0

    recv_counts = torch.empty((ep_size,), dtype=torch.int64, device=dev)
    dist.all_to_all_single(recv_counts, send_counts, group=ep_group)  # p2p-exempt: NCCL fallback when dist_p2p SymmP2PPool is ineligible or disabled
    counts_cpu = torch.stack((send_counts, recv_counts), dim=0).cpu().tolist()  # host-sync-ok: NCCL all_to_all_single requires dynamic host split sizes
    in_splits: list[int] = [int(v) for v in counts_cpu[0]]
    out_splits: list[int] = [int(v) for v in counts_cpu[1]]
    n_send = sum(in_splits)
    n_recv = sum(out_splits)

    packed_stride_bf16 = hidden + 8
    packed_stride_32b = packed_stride_bf16 // 2
    block_h = min(1024, max(16, triton.next_power_of_2(hidden)))
    grid_h = triton.cdiv(hidden, block_h)

    if single_tile:
        assert send_slots_buf is not None
        send_slots = send_slots_buf[:n_send]
    elif num_slots > 0:
        assert tile_counts is not None and rank_starts is not None
        send_slots = torch.empty((n_send,), dtype=torch.int32, device=dev)
        _ep_bucket_scatter_kernel[(n_tiles,)](
            topk_ids.view(-1), tile_counts, rank_starts, inv_perm, send_slots, num_slots,
            E_local=local_experts, E_total=e_total, ep_size=ep_size, SLOTS_PER_BLOCK=spb,
        )
        del tile_counts, rank_starts
    else:
        send_slots = torch.empty((0,), dtype=torch.int32, device=dev)

    packed_send = torch.empty((n_send, packed_stride_bf16), dtype=torch.bfloat16, device=dev)
    if n_send > 0:
        _ep_pack_dispatch_kernel[(n_send, grid_h)](
            hidden_states, topk_ids.view(-1), topk_weights.view(-1), send_slots,
            packed_send, packed_send.view(torch.int32), packed_send.view(torch.float32),
            n_send, H=hidden, K_TOP=top_k, E_local=local_experts,
            PACKED_STRIDE_BF16=packed_stride_bf16, PACKED_STRIDE_32B=packed_stride_32b,
            BLOCK_H=block_h, HAS_WEIGHT=need_weights, num_warps=4,
        )

    packed_recv = torch.empty((n_recv, packed_stride_bf16), dtype=torch.bfloat16, device=dev)
    dist.all_to_all_single(  # p2p-exempt: NCCL fallback when dist_p2p SymmP2PPool is ineligible or disabled
        packed_recv, packed_send,
        output_split_sizes=out_splits, input_split_sizes=in_splits, group=ep_group,
    )
    del packed_send

    if n_recv > 0:
        x_recv = torch.empty((n_recv, hidden), dtype=torch.bfloat16, device=dev)
        local_eids_recv = torch.empty((n_recv,), dtype=torch.int32, device=dev)
        w_recv = torch.empty((n_recv,), dtype=torch.float32, device=dev) if need_weights else None
        _ep_unpack_dispatch_kernel[(n_recv, grid_h)](
            packed_recv, packed_recv.view(torch.int32), packed_recv.view(torch.float32),
            x_recv, local_eids_recv, w_recv if w_recv is not None else local_eids_recv,
            n_recv, H=hidden, PACKED_STRIDE_BF16=packed_stride_bf16,
            PACKED_STRIDE_32B=packed_stride_32b, BLOCK_H=block_h,
            UNPACK_WEIGHT=need_weights, num_warps=4,
        )
    else:
        x_recv = torch.empty((0, hidden), dtype=torch.bfloat16, device=dev)
        local_eids_recv = torch.empty((0,), dtype=torch.int32, device=dev)
        w_recv = torch.empty((0,), dtype=torch.float32, device=dev) if need_weights else None
    del packed_recv

    return (
        x_recv, local_eids_recv, w_recv, send_slots, inv_perm,
        in_splits, out_splits, n_send, n_recv,
    )


def _combine_home_dx(dx_back: torch.Tensor, inv_perm: torch.Tensor, m_local: int, top_k: int, hidden: int) -> torch.Tensor:
    dev = dx_back.device
    dx_out = torch.empty((m_local, hidden), dtype=dx_back.dtype, device=dev)
    if m_local == 0:
        return dx_out
    block_h = min(1024, max(16, triton.next_power_of_2(hidden)))
    if top_k == 8:
        _gather_combine_k8_1d[(m_local,)](
            dx_back, inv_perm, dx_out, hidden, block_h, num_warps=4, enable_fp_fusion=False,
        )
    elif top_k == 10:
        if hidden % 512 == 0:
            k10_bh, k10_warps, unmasked_h = 512, 2, True
        else:
            k10_bh, k10_warps, unmasked_h = min(512, block_h), 4, (hidden % min(512, block_h) == 0)
        _gather_combine_k10_1d[(m_local,)](
            dx_back, inv_perm, dx_out, hidden, k10_bh,
            UNMASKED_H=unmasked_h, num_warps=k10_warps, enable_fp_fusion=False,
        )
    else:
        _ep_combine_dx_generic_kernel[(m_local, triton.cdiv(hidden, block_h))](
            dx_back,
            inv_perm,
            dx_out,
            hidden,
            top_k,
            block_h,
            max_back_rows=int(dx_back.shape[0]),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return dx_out


# ---------------------------------------------------------------------------
# Public Forward & Autograd Entry Points
# ---------------------------------------------------------------------------


def _validate_custom_combine_and_shared_args(
    *,
    ep_tree_leaves: int,
    shared_leaves: torch.Tensor | None,
    shared_leaves_fn: Callable[[], torch.Tensor] | None,
    combine_fn: Callable[..., torch.Tensor] | None,
    shared_mlp_fn: Callable[[], Any] | None,
) -> None:
    if shared_leaves is not None and shared_leaves_fn is not None:
        raise ValueError("Pass at most one of shared_leaves and shared_leaves_fn")
    if combine_fn is not None and (
        ep_tree_leaves != 0 or shared_leaves is not None or shared_leaves_fn is not None
    ):
        raise ValueError(
            "combine_fn is mutually exclusive with ep_tree_leaves, shared_leaves, and shared_leaves_fn"
        )
    if shared_mlp_fn is not None and (shared_leaves is not None or shared_leaves_fn is not None):
        raise ValueError("shared_mlp_fn is mutually exclusive with shared_leaves and shared_leaves_fn")


def ep_all2all_moe_forward(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    ep_group: dist.ProcessGroup | None = None,
    out: torch.Tensor | None = None,
    max_recv_slots: int | None = None,
    use_symm_p2p: bool = True,
    ep_tree_leaves: int = 0,
    shared_leaves: torch.Tensor | None = None,
    shared_leaves_fn: Callable[[], torch.Tensor] | None = None,
    shared_overlap_ctx: tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event] | None = None,
    fp8_w8a8: bool = False,
    fp8_use_ue8m0: bool = True,
    combine_fn: Callable[..., torch.Tensor] | None = None,
    shared_mlp_fn: Callable[[], Any] | None = None,
    activation: int | str = "swiglu",
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    """Execute topology-invariant All-to-All EP SwiGLU/SiTU MoE forward (0-ULP vs EP=1)."""
    act_id, gc, uc = _resolve_w13_activation(activation, gate_softcap, up_softcap)
    lim = _validate_ep_swiglu_limit(
        swiglu_limit,
        fp8_w8a8=bool(fp8_w8a8),
        activation=act_id,
        gate_softcap=gc,
        up_softcap=uc,
    )
    act_kw: dict[str, Any] = (
        dict(activation=act_id, gate_softcap=gc, up_softcap=uc)
        if act_id != W13_ACTIVATION_SWIGLU
        else {}
    )
    fp8_act_kw: dict[str, Any] = dict(act_kw, swiglu_limit=lim) if lim > 0.0 else act_kw
    _validate_custom_combine_and_shared_args(
        ep_tree_leaves=ep_tree_leaves,
        shared_leaves=shared_leaves,
        shared_leaves_fn=shared_leaves_fn,
        combine_fn=combine_fn,
        shared_mlp_fn=shared_mlp_fn,
    )
    if fp8_w8a8 and (_is_fp8_weight_wrapper(gate_up_weight) or _is_fp8_weight_wrapper(down_weight)):
        m_local, hidden, inter, local_experts, top_k, topk_ids = _validate_ep_inputs(
            hidden_states, gate_up_weight, down_weight, topk_weights, topk_ids,
            allow_fp8_weights=True,
        )
    else:
        m_local, hidden, inter, local_experts, top_k, topk_ids = _validate_ep_inputs(
            hidden_states, gate_up_weight, down_weight, topk_weights, topk_ids,
        )
    _validate_ep_fp8_args(fp8_w8a8, fp8_use_ue8m0, hidden, inter)
    if out is not None and (
        out.shape != (m_local, hidden)
        or out.dtype != torch.bfloat16
        or out.device != hidden_states.device
        or not out.is_contiguous()
    ):
        raise ValueError("EP All-to-All MoE out must match contiguous [M, H] CUDA BF16 tensor")

    rank, ep_size = _resolve_ep_rank_world(ep_group)
    leaves = _validate_ep_tree_args(
        ep_tree_leaves,
        shared_leaves,
        m_local=m_local,
        hidden=hidden,
        top_k=top_k,
        e_total=ep_size * local_experts,
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    if ep_size == 1:
        if shared_leaves is None and shared_leaves_fn is not None:
            shared_leaves = shared_leaves_fn()
            _validate_ep_tree_args(
                leaves, shared_leaves, m_local=m_local, hidden=hidden, top_k=top_k,
                e_total=local_experts, device=hidden_states.device, dtype=hidden_states.dtype,
            )
        if fp8_w8a8:
            _, fp8_fwd_fn, fp8_routed_fn = _get_fp8_moe_ops()
            w13_fp8, w13_scale = _prepare_single_fp8_weight(
                gate_up_weight, use_ue8m0=fp8_use_ue8m0,
            )
            w2_fp8, w2_scale = _prepare_single_fp8_weight(
                down_weight, use_ue8m0=fp8_use_ue8m0,
            )
            if combine_fn is None and top_k in (6, 8, 10):
                out_buf = fp8_fwd_fn(
                    hidden_states,
                    w13_fp8,
                    w13_scale,
                    w2_fp8,
                    w2_scale,
                    topk_weights,
                    topk_ids,
                    use_ue8m0=fp8_use_ue8m0,
                    ep_tree_leaves=leaves,
                    shared_leaves=shared_leaves,
                    out=out,
                    **fp8_act_kw,
                )
            else:
                routed = fp8_routed_fn(
                    hidden_states,
                    w13_fp8,
                    w13_scale,
                    w2_fp8,
                    w2_scale,
                    topk_ids,
                    use_ue8m0=fp8_use_ue8m0,
                    mask_invalid=False,
                    **fp8_act_kw,
                )
                if combine_fn is not None:
                    out_buf = combine_fn(
                        routed.view(-1, hidden),
                        None,
                        topk_ids,
                        topk_weights,
                        out,
                        num_experts=local_experts,
                    )
                elif top_k == 6:
                    out_buf = _get_fp8_combine_k6_ep_tree()(
                        routed.view(-1, hidden),
                        None,
                        topk_ids,
                        topk_weights,
                        out,
                        num_experts=local_experts,
                        ep_tree_leaves=leaves,
                        shared_leaves=shared_leaves,
                    )
                else:
                    out_buf = sm100_swiglu_moe_combine_slots(
                        routed, topk_weights, topk_ids, local_experts, out=out,
                        ep_tree_leaves=leaves, shared_leaves=shared_leaves,
                    )
        elif combine_fn is None and top_k in (8, 10):
            out_buf = sm100_swiglu_moe_forward(
                hidden_states, gate_up_weight, down_weight, topk_weights, topk_ids,
                ep_tree_leaves=leaves, shared_leaves=shared_leaves, out=out,
                **act_kw,
            )
        else:
            routed = sm100_swiglu_moe_forward_routed(
                hidden_states, gate_up_weight, down_weight, topk_ids, mask_invalid=False,
                **act_kw,
            )
            if combine_fn is not None:
                out_buf = combine_fn(
                    routed.view(-1, hidden),
                    None,
                    topk_ids,
                    topk_weights,
                    out,
                    num_experts=local_experts,
                )
            elif top_k == 6:
                out_buf = _get_fp8_combine_k6_ep_tree()(
                    routed.view(-1, hidden),
                    None,
                    topk_ids,
                    topk_weights,
                    out,
                    num_experts=local_experts,
                    ep_tree_leaves=leaves,
                    shared_leaves=shared_leaves,
                )
            else:
                out_buf = sm100_swiglu_moe_combine_slots(
                    routed, topk_weights, topk_ids, local_experts, out=out,
                    ep_tree_leaves=leaves, shared_leaves=shared_leaves,
                )
        if shared_mlp_fn is not None:
            sh_out, _ = _unpack_shared_mlp_result(shared_mlp_fn())
            if m_local > 0:
                out_buf.add_(sh_out)
        return out_buf

    assert ep_group is not None
    dev = hidden_states.device
    ws = (
        _get_or_init_symm_workspace(ep_group, dev, ep_size, rank, hidden=hidden)
        if use_symm_p2p
        else None
    )
    if ws is not None:
        m_per_rank = ws.shm.exchange(m_local)
        m_total = sum(m_per_rank)
        if m_total == 0:
            return torch.empty((0, hidden), dtype=torch.bfloat16, device=dev) if out is None else out

        total_slots = m_total * top_k
        max_single = _max_single_shot_slots(hidden)
        is_capturing = torch.cuda.is_current_stream_capturing()

        if total_slots <= max_single and combine_fn is None:
            with torch.cuda.device(dev):
                main_stream = torch.cuda.current_stream(dev)
                shared_pending = False
                try:
                    if shared_leaves is None and shared_leaves_fn is not None and m_local > 0:
                        shared_leaves, shared_pending = _launch_deferred_shared_leaves(
                            shared_leaves_fn, shared_overlap_ctx, main_stream,
                        )
                        _validate_ep_tree_args(
                            leaves, shared_leaves, m_local=m_local, hidden=hidden, top_k=top_k,
                            e_total=ep_size * local_experts, device=dev, dtype=hidden_states.dtype,
                        )
                    if is_capturing:
                        ws.ensure_mode(3)
                        disp_slot, comb_slot = 1, 2
                    else:
                        ws.ensure_mode(1)
                        disp_slot = ws.next_single_slot()
                        comb_slot = ws.next_single_slot()
                    n_buf = min(max_single, total_slots if max_recv_slots is None else int(max_recv_slots))
                    x_recv, local_eids_recv, _, inv_perm = _p2p_single_dispatch_forward(
                        ws,
                        disp_slot,
                        comb_slot,
                        hidden_states,
                        topk_weights,
                        topk_ids,
                        local_experts=local_experts,
                        ep_size=ep_size,
                        need_weights=False,
                        n_buf=n_buf,
                        own_outputs=False,
                    )
                    if n_buf > 0:
                        comb_view = (
                            ws.payload_u8[comb_slot][: n_buf * hidden * 2]
                            .view(torch.bfloat16)
                            .view(n_buf, 1, hidden)
                        )
                        if fp8_w8a8:
                            _, _, fp8_routed_fn = _get_fp8_moe_ops()
                            w13_fp8, w13_scale = _prepare_single_fp8_weight(
                                gate_up_weight, use_ue8m0=fp8_use_ue8m0,
                            )
                            w2_fp8, w2_scale = _prepare_single_fp8_weight(
                                down_weight, use_ue8m0=fp8_use_ue8m0,
                            )
                            fp8_routed_fn(
                                x_recv,
                                w13_fp8,
                                w13_scale,
                                w2_fp8,
                                w2_scale,
                                local_eids_recv.view(n_buf, 1),
                                out=comb_view,
                                use_ue8m0=fp8_use_ue8m0,
                                mask_invalid=False,
                                **fp8_act_kw,
                            )
                        else:
                            sm100_swiglu_moe_forward_routed(
                                x_recv,
                                gate_up_weight,
                                down_weight,
                                local_eids_recv.view(n_buf, 1),
                                out=comb_view,
                                mask_invalid=False,
                                **act_kw,
                            )
                    ws.pool.barrier(channel=1)
                    if shared_pending:
                        _join_deferred_shared_leaves(shared_leaves, shared_overlap_ctx, main_stream)
                        shared_pending = False
                    out_buf = torch.empty((m_local, hidden), dtype=torch.bfloat16, device=dev) if out is None else out
                    _launch_p2p_combine(
                        ws,
                        comb_slot,
                        topk_ids,
                        topk_weights,
                        inv_perm,
                        ws.send_starts_i32[disp_slot],
                        out_buf,
                        m_local=m_local,
                        hidden=hidden,
                        top_k=top_k,
                        local_experts=local_experts,
                        ep_size=ep_size,
                        combine_off=_WS_DISPATCH_OFF,
                        use_weight=True,
                        ep_tree_leaves=leaves,
                        shared_leaves=shared_leaves,
                    )
                    if is_capturing:
                        ws.ring.quiesce_graph_slot(channel=2)
                    if shared_mlp_fn is not None:
                        sh_out, _ = _unpack_shared_mlp_result(shared_mlp_fn())
                        if m_local > 0:
                            out_buf.add_(sh_out)
                    return out_buf
                finally:
                    if shared_pending:
                        _join_deferred_shared_leaves(shared_leaves, shared_overlap_ctx, main_stream)

        with torch.cuda.device(dev):
            out_buf, _ = _p2p_stream_forward_waves(
                ws,
                hidden_states,
                gate_up_weight,
                down_weight,
                topk_weights,
                topk_ids,
                m_per_rank=m_per_rank,
                ep_tree_leaves=leaves,
                shared_leaves=shared_leaves,
                out=out,
                save_state_for_bwd=False,
                is_capturing=is_capturing,
                shared_leaves_fn=shared_leaves_fn,
                shared_overlap_ctx=shared_overlap_ctx,
                fp8_w8a8=fp8_w8a8,
                fp8_use_ue8m0=fp8_use_ue8m0,
                combine_fn=combine_fn,
                shared_mlp_fn=shared_mlp_fn,
                activation=act_id,
                gate_softcap=gc,
                up_softcap=uc,
                swiglu_limit=lim,
            )
            return out_buf

    if use_symm_p2p and combine_fn is None and lim == 0.0 and top_k != 6:
        from .ep_hier_all2all import (
            get_or_init_hier_context,
            hier_ep_all2all_moe_forward,
        )

        hier_ctx = get_or_init_hier_context(
            ep_group, dev, ep_size, rank, hidden=hidden,
        )
        if hier_ctx is not None:
            with torch.cuda.device(dev):
                if shared_leaves is None and shared_leaves_fn is not None and m_local > 0:
                    shared_leaves = shared_leaves_fn()
                    _validate_ep_tree_args(
                        leaves, shared_leaves, m_local=m_local, hidden=hidden, top_k=top_k,
                        e_total=ep_size * local_experts, device=dev, dtype=hidden_states.dtype,
                    )
                out_buf = hier_ep_all2all_moe_forward(
                    hier_ctx,
                    hidden_states,
                    gate_up_weight,
                    down_weight,
                    topk_weights,
                    topk_ids,
                    local_experts=local_experts,
                    leaves=leaves,
                    shared_leaves=shared_leaves,
                    out=out,
                    fp8_w8a8=fp8_w8a8,
                    fp8_use_ue8m0=fp8_use_ue8m0,
                    activation=act_id,
                    gate_softcap=gc,
                    up_softcap=uc,
                )
                if shared_mlp_fn is not None:
                    sh_out, _ = _unpack_shared_mlp_result(shared_mlp_fn())
                    if m_local > 0:
                        out_buf.add_(sh_out)
                return out_buf

    with torch.cuda.device(dev):
        (
            x_recv, local_eids_recv, _, _, inv_perm,
            in_splits, out_splits, n_send, n_recv,
        ) = _dispatch_slots(
            hidden_states, topk_weights, topk_ids,
            local_experts=local_experts, ep_size=ep_size, ep_group=ep_group, need_weights=False,
        )

        if n_recv > 0:
            if fp8_w8a8:
                _, _, fp8_routed_fn = _get_fp8_moe_ops()
                w13_fp8, w13_scale = _prepare_single_fp8_weight(
                    gate_up_weight, use_ue8m0=fp8_use_ue8m0,
                )
                w2_fp8, w2_scale = _prepare_single_fp8_weight(
                    down_weight, use_ue8m0=fp8_use_ue8m0,
                )
                y_recv = fp8_routed_fn(
                    x_recv,
                    w13_fp8,
                    w13_scale,
                    w2_fp8,
                    w2_scale,
                    local_eids_recv.view(n_recv, 1),
                    use_ue8m0=fp8_use_ue8m0,
                    mask_invalid=False,
                    **fp8_act_kw,
                ).view(n_recv, hidden)
            else:
                y_recv = sm100_swiglu_moe_forward_routed(
                    x_recv, gate_up_weight, down_weight, local_eids_recv.view(n_recv, 1),
                    mask_invalid=False,
                    **act_kw,
                ).view(n_recv, hidden)
        else:
            y_recv = torch.empty((0, hidden), dtype=torch.bfloat16, device=dev)
        del x_recv, local_eids_recv

        main_stream = torch.cuda.current_stream(dev)
        shared_pending = False
        launch_shared_now = shared_leaves is None and shared_leaves_fn is not None and m_local > 0
        if launch_shared_now and shared_overlap_ctx is not None:
            shared_overlap_ctx[1].record(main_stream)
        y_back = torch.empty((n_send, hidden), dtype=torch.bfloat16, device=dev)
        dist.all_to_all_single(  # p2p-exempt: NCCL fallback when dist_p2p SymmP2PPool is ineligible or disabled
            y_back, y_recv,
            output_split_sizes=in_splits, input_split_sizes=out_splits, group=ep_group,
        )
        del y_recv
        try:
            if launch_shared_now:
                assert shared_leaves_fn is not None
                shared_leaves, shared_pending = _launch_deferred_shared_leaves(
                    shared_leaves_fn,
                    shared_overlap_ctx,
                    main_stream,
                    start_ev_recorded=(shared_overlap_ctx is not None),
                )
                _validate_ep_tree_args(
                    leaves, shared_leaves, m_local=m_local, hidden=hidden, top_k=top_k,
                    e_total=ep_size * local_experts, device=dev, dtype=hidden_states.dtype,
                )
            if shared_pending:
                _join_deferred_shared_leaves(shared_leaves, shared_overlap_ctx, main_stream)
                shared_pending = False
            if combine_fn is not None:
                out_buf = combine_fn(
                    y_back,
                    inv_perm,
                    topk_ids,
                    topk_weights,
                    out,
                    num_experts=ep_size * local_experts,
                )
            elif top_k == 6:
                out_buf = _get_fp8_combine_k6_ep_tree()(
                    y_back,
                    inv_perm,
                    topk_ids,
                    topk_weights,
                    out,
                    num_experts=ep_size * local_experts,
                    ep_tree_leaves=leaves,
                    shared_leaves=shared_leaves,
                )
            else:
                out_buf = sm100_swiglu_moe_combine_slots(
                    y_back, topk_weights, topk_ids, ep_size * local_experts,
                    inverse=inv_perm, out=out, ep_tree_leaves=leaves, shared_leaves=shared_leaves,
                )
            if shared_mlp_fn is not None:
                sh_out, _ = _unpack_shared_mlp_result(shared_mlp_fn())
                if m_local > 0:
                    out_buf.add_(sh_out)
            return out_buf
        finally:
            if shared_pending:
                _join_deferred_shared_leaves(shared_leaves, shared_overlap_ctx, main_stream)


def _pack_saved_waves(
    saved_waves: list[Any],
) -> tuple[list[tuple[int, int, int, bool, int, int, int, bool, bool]], list[torch.Tensor]]:
    """Flatten wave tensors for ``ctx.save_for_backward`` (saved_tensors_hooks safe)."""
    schemas: list[tuple[int, int, int, bool, int, int, int, bool, bool]] = []
    flat: list[torch.Tensor] = []
    for entry in saved_waves:
        if len(entry) >= 16:
            (
                lo, hi, m_wave_total, used_quack, n_recv_tok_buf, n_recv_slot_buf, actual_recv_slot,
                x_uniq, inverse, local_meta, meta_buf, send_tok_ids, inv_perm, tok_inv_perm,
                fc1_save, fc1_end_cpu,
            ) = entry
        else:
            (
                lo, hi, m_wave_total, used_quack, n_recv_tok_buf, n_recv_slot_buf, actual_recv_slot,
                x_uniq, inverse, local_meta, meta_buf, send_tok_ids, inv_perm, tok_inv_perm,
            ) = entry
            fc1_save, fc1_end_cpu = None, None
        has_fc1 = fc1_save is not None
        has_fc1_end = fc1_end_cpu is not None
        schemas.append(
            (lo, hi, m_wave_total, used_quack, n_recv_tok_buf, n_recv_slot_buf, actual_recv_slot, has_fc1, has_fc1_end)
        )
        flat.extend((x_uniq, meta_buf, send_tok_ids, inv_perm, tok_inv_perm))
        if used_quack:
            cu, rows, sorted_scores, tok_bounds = local_meta
            assert inverse is not None and sorted_scores is not None and tok_bounds is not None
            flat.extend((inverse, cu, rows, sorted_scores, tok_bounds))
        else:
            x_exp, eids_exp, w_exp = local_meta
            assert w_exp is not None
            flat.extend((x_exp, eids_exp, w_exp))
        if has_fc1:
            assert fc1_save is not None
            flat.append(fc1_save)
        if has_fc1_end:
            assert fc1_end_cpu is not None
            flat.append(fc1_end_cpu)
    return schemas, flat


def _unpack_saved_waves(
    schemas: list[tuple[Any, ...]],
    flat: tuple[torch.Tensor, ...],
) -> list[Any]:
    waves: list[Any] = []
    off = 0
    for sch in schemas:
        if len(sch) >= 9:
            lo, hi, m_wave_total, used_quack, n_recv_tok_buf, n_recv_slot_buf, actual_recv_slot, has_fc1, has_fc1_end = sch
        else:
            lo, hi, m_wave_total, used_quack, n_recv_tok_buf, n_recv_slot_buf, actual_recv_slot = sch
            has_fc1, has_fc1_end = False, False
        x_uniq, meta_buf, send_tok_ids, inv_perm, tok_inv_perm = flat[off : off + 5]
        off += 5
        if used_quack:
            inverse, cu, rows, sorted_scores, tok_bounds = flat[off : off + 5]
            off += 5
            local_meta: Any = (cu, rows, sorted_scores, tok_bounds)
        else:
            x_exp, eids_exp, w_exp = flat[off : off + 3]
            off += 3
            inverse = None
            local_meta = (x_exp, eids_exp, w_exp)
        fc1_save: torch.Tensor | None = None
        fc1_end_cpu: torch.Tensor | None = None
        if has_fc1:
            fc1_save = flat[off]
            off += 1
        if has_fc1_end:
            fc1_end_cpu = flat[off]
            off += 1
        waves.append(
            (
                lo, hi, m_wave_total, used_quack, n_recv_tok_buf, n_recv_slot_buf, actual_recv_slot,
                x_uniq, inverse, local_meta, meta_buf, send_tok_ids, inv_perm, tok_inv_perm,
                fc1_save, fc1_end_cpu,
            )
        )
    return waves


def _run_ep_routed_backward(
    ctx: Any,
    grad_output: torch.Tensor,
    needs: tuple[bool, bool, bool, bool],
    routed_saved_box: list[tuple[torch.Tensor, ...] | None],
    *,
    on_dy0_enqueued: Callable[[int | None], None] | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Execute routed EP All-to-All backward on the current stream across all transport modes."""
    bwd_act = str(getattr(ctx, "bwd_act", "swiglu"))
    gc = float(getattr(ctx, "gate_softcap", 0.0))
    uc = float(getattr(ctx, "up_softcap", 0.0))
    lim = float(getattr(ctx, "swiglu_limit", 0.0))
    bwd_act_kw: dict[str, Any] = (
        dict(act=bwd_act, gate_softcap=gc, up_softcap=uc)
        if bwd_act != "swiglu"
        else {}
    )
    routed_saved = routed_saved_box[0]
    assert routed_saved is not None
    routed_saved_box[0] = None
    mode = ctx.p2p_mode
    fp8_backward = bool(getattr(ctx, "fp8_backward", False))
    fp8_use_ue8m0 = bool(getattr(ctx, "fp8_use_ue8m0", True))
    if mode == "ep1":
        hidden_states, gate_up_weight, down_weight, topk_weights, topk_ids_i32 = routed_saved
        w13_dt = _weight_grad_dtype(gate_up_weight)
        w2_dt = _weight_grad_dtype(down_weight)
        if fp8_backward and (
            _is_fp8_weight_wrapper(gate_up_weight)
            or _is_fp8_weight_wrapper(down_weight)
            or _dg_supports_kgrouped_int32_ue8m0(hidden_states.device)
        ):
            fp8_ep1_fn = _get_fp8_moe_backward_ep1()
            if fp8_ep1_fn is not None:
                return fp8_ep1_fn(
                    hidden_states,
                    gate_up_weight,
                    down_weight,
                    topk_weights,
                    grad_output.contiguous(),
                    topk_ids_i32,
                    needs=needs,
                    dw13_dtype=w13_dt,
                    dw2_dtype=w2_dt,
                    use_ue8m0=fp8_use_ue8m0,
                    gate_softcap=gc,
                    up_softcap=uc,
                    swiglu_limit=lim,
                )
            if _is_fp8_weight_wrapper(gate_up_weight) or _is_fp8_weight_wrapper(down_weight):
                raise RuntimeError(
                    "EP=1 FP8 backward with FP8 weight wrappers requires sm100_fp8_swiglu_moe_backward"
                )
        return sm100_swiglu_moe_backward(
            hidden_states,
            gate_up_weight,
            down_weight,
            topk_weights,
            grad_output.contiguous(),
            topk_ids_i32,
            needs=needs,
            dw13_dtype=w13_dt,
            dw2_dtype=w2_dt,
            **bwd_act_kw,
        )

    if mode == "empty":
        gate_up_weight, down_weight = routed_saved
        dev = grad_output.device
        return (
            torch.empty(ctx.hidden_shape, dtype=torch.bfloat16, device=dev) if needs[0] else None,
            _zero_weight_grad(gate_up_weight) if needs[1] else None,
            _zero_weight_grad(down_weight) if needs[2] else None,
            torch.empty(ctx.weights_shape, dtype=ctx.weights_dtype, device=dev) if needs[3] else None,
        )

    if mode == "single":
        (
            x_recv, gate_up_weight, down_weight, local_eids_recv, w_recv,
            inv_perm, topk_ids_i32, send_counts_saved, send_starts_saved,
        ) = routed_saved
        ws: _SymmEPWorkspace = ctx.ws
        m_local = ctx.m_local
        top_k = ctx.top_k
        hidden = ctx.hidden
        local_experts = ctx.local_experts
        ep_size = ctx.ep_size
        n_buf = ctx.n_buf
        dev = grad_output.device
        packed_stride_bf16 = ((hidden + 7) // 8) * 8 + 8
        packed_stride_32b = packed_stride_bf16 // 2
        block_h = min(1024, max(16, triton.next_power_of_2(hidden)))
        grid_h = triton.cdiv(hidden, block_h)
        ep_pow2 = max(2, triton.next_power_of_2(ep_size))

        is_capturing = torch.cuda.is_current_stream_capturing()
        with torch.cuda.device(dev):
            if is_capturing:
                ws.ensure_mode(3)
                bwd_disp_slot, bwd_comb_slot = 1, 2
            else:
                ws.ensure_mode(1)
                bwd_disp_slot = ws.next_single_slot()
                bwd_comb_slot = ws.next_single_slot()
            disp_ptrs_dev = ws.slot_ptrs_dev[bwd_disp_slot]
            comb_ptrs_dev = ws.slot_ptrs_dev[bwd_comb_slot]

            ws.send_counts_i32[bwd_disp_slot][:ep_size].copy_(send_counts_saved)
            ws.send_starts_i32[bwd_disp_slot][:ep_size].copy_(send_starts_saved)
            if m_local > 0:
                dy_local = grad_output.reshape(m_local, hidden)
                if not dy_local.is_contiguous():
                    dy_local = dy_local.contiguous()
                num_slots = m_local * top_k
                disp_bytes = num_slots * packed_stride_bf16 * 2
                disp_bf16 = (
                    ws.payload_u8[bwd_disp_slot][:disp_bytes]
                    .view(torch.bfloat16)
                    .view(num_slots, packed_stride_bf16)
                )
                _ep_p2p_pack_from_inv_kernel[(m_local, grid_h)](
                    dy_local, topk_ids_i32.view(-1), dy_local, inv_perm,
                    disp_bf16, disp_bf16.view(torch.int32), disp_bf16.view(torch.float32),
                    m_local, H=hidden, K_TOP=top_k, E_local=local_experts,
                    PACKED_STRIDE_BF16=packed_stride_bf16, PACKED_STRIDE_32B=packed_stride_32b,
                    BLOCK_H=block_h, HAS_META=False, HAS_WEIGHT=False, num_warps=4,
                )
            ws.pool.barrier(channel=0)

            droute_off_rel = align_up(n_buf * hidden * 2, 256)
            droute_off_abs = _WS_DISPATCH_OFF + droute_off_rel
            if n_buf > 0:
                dy_recv = torch.empty((n_buf, hidden), dtype=torch.bfloat16, device=dev)
                _ep_p2p_gather_dispatch_kernel[(n_buf, grid_h)](
                    disp_ptrs_dev,
                    ws.recv_starts_symm_i32[bwd_comb_slot],
                    local_eids_recv,
                    dy_recv,
                    local_eids_recv,
                    n_buf,
                    H=hidden,
                    MY_RANK=ws.rank,
                    EP_SIZE=ep_size,
                    EP_POW2=ep_pow2,
                    SEND_COUNTS_OFF=_META_SEND_COUNTS_OFF,
                    SEND_STARTS_OFF=_META_SEND_STARTS_OFF,
                    DISPATCH_OFF=_WS_DISPATCH_OFF,
                    PACKED_STRIDE_BF16=packed_stride_bf16,
                    PACKED_STRIDE_32B=packed_stride_32b,
                    BLOCK_H=block_h,
                    UNPACK_META=False,
                    UNPACK_WEIGHT=False,
                    num_warps=4,
                )
                w13_dt_s = _weight_grad_dtype(gate_up_weight)
                w2_dt_s = _weight_grad_dtype(down_weight)
                fp8_ep1_s = _get_fp8_moe_backward_ep1() if fp8_backward else None
                if fp8_ep1_s is not None:
                    dx_recv, dw13, dw2, droute_recv = fp8_ep1_s(
                        x_recv, gate_up_weight, down_weight, w_recv.view(n_buf, 1),
                        dy_recv, local_eids_recv.view(n_buf, 1), needs=needs,
                        dw13_dtype=w13_dt_s, dw2_dtype=w2_dt_s, use_ue8m0=fp8_use_ue8m0,
                        gate_softcap=gc, up_softcap=uc, swiglu_limit=lim,
                    )
                else:
                    dx_recv, dw13, dw2, droute_recv = sm100_swiglu_moe_backward(
                        x_recv, gate_up_weight, down_weight, w_recv.view(n_buf, 1),
                        dy_recv, local_eids_recv.view(n_buf, 1), needs=needs,
                        dw13_dtype=w13_dt_s, dw2_dtype=w2_dt_s,
                        **bwd_act_kw,
                    )
                del dy_recv
                if needs[0] and dx_recv is not None:
                    (
                        ws.payload_u8[bwd_comb_slot][: n_buf * hidden * 2]
                        .view(torch.bfloat16)
                        .view(n_buf, hidden)
                        .copy_(dx_recv)
                    )
                if needs[3] and droute_recv is not None:
                    (
                        ws.payload_u8[bwd_comb_slot][droute_off_rel : droute_off_rel + n_buf * 4]
                        .view(torch.float32)
                        .copy_(droute_recv.view(-1).to(torch.float32))
                    )
            else:
                dw13 = _zero_weight_grad(gate_up_weight) if needs[1] else None
                dw2 = _zero_weight_grad(down_weight) if needs[2] else None
            ws.pool.barrier(channel=1)

            dx_out = None
            droute_out = None
            if needs[0]:
                dx_out = torch.empty(ctx.hidden_shape, dtype=torch.bfloat16, device=dev)
                _launch_p2p_combine(
                    ws,
                    bwd_comb_slot,
                    topk_ids_i32,
                    topk_ids_i32,
                    inv_perm,
                    send_starts_saved,
                    dx_out.view(m_local, hidden),
                    m_local=m_local,
                    hidden=hidden,
                    top_k=top_k,
                    local_experts=local_experts,
                    ep_size=ep_size,
                    combine_off=_WS_DISPATCH_OFF,
                    use_weight=False,
                )
            if needs[3]:
                droute_out = torch.empty(ctx.weights_shape, dtype=ctx.weights_dtype, device=dev)
                num_slots = m_local * top_k
                if num_slots > 0:
                    _ep_p2p_gather_droute_kernel[(triton.cdiv(num_slots, 256),)](
                        comb_ptrs_dev,
                        topk_ids_i32.view(-1),
                        inv_perm,
                        send_starts_saved,
                        droute_out.view(-1),
                        num_slots,
                        droute_off_abs,
                        E_local=local_experts,
                        E_total=ep_size * local_experts,
                        MY_RANK=ws.rank,
                        RECV_STARTS_OFF=_META_RECV_STARTS_OFF,
                        BLOCK=256,
                    )
            if is_capturing:
                ws.ring.quiesce_graph_slot(channel=2)
        return dx_out, dw13, dw2, droute_out

    if mode == "stream":
        ws = ctx.ws
        wave_schemas = ctx.wave_schemas
        if wave_schemas is not None:
            gate_up_weight, down_weight, *flat_wave_tensors = routed_saved
            saved_waves = _unpack_saved_waves(wave_schemas, tuple(flat_wave_tensors))
            del flat_wave_tensors
            fc1_side_box = getattr(ctx, "_ep_fc1_side_box", None)
            fc1_side_list = _ep_ckpt_fc1_consume_backward(
                fc1_side_box,
                expected_waves=len(saved_waves),
            )
            if fc1_side_list is not None:
                saved_waves = [
                    (*w[:14], fc1_side_list[i], *w[15:])
                    if (len(w) >= 16 and w[14] is None)
                    else w
                    for i, w in enumerate(saved_waves)
                ]
            recompute_inputs = None
        else:
            hidden_states, gate_up_weight, down_weight, topk_weights, topk_ids_i32 = routed_saved
            saved_waves = None
            recompute_inputs = (hidden_states, topk_weights, topk_ids_i32, ctx.m_per_rank)
        with torch.cuda.device(grad_output.device):
            return _p2p_stream_backward_waves(
                ws,
                grad_output,
                gate_up_weight,
                down_weight,
                saved_waves=saved_waves,
                recompute_inputs=recompute_inputs,
                m_local=ctx.m_local,
                top_k=ctx.top_k,
                hidden=ctx.hidden,
                weights_shape=ctx.weights_shape,
                weights_dtype=ctx.weights_dtype,
                hidden_shape=ctx.hidden_shape,
                needs=needs,
                act=bwd_act,
                gate_softcap=gc,
                up_softcap=uc,
                swiglu_limit=lim,
                fp8_w8a8=bool(getattr(ctx, "fp8_w8a8", False)),
                fp8_backward=fp8_backward,
                fp8_use_ue8m0=fp8_use_ue8m0,
                on_dy0_enqueued=on_dy0_enqueued,
            )

    if mode == "hier":
        from .ep_hier_all2all import hier_ep_all2all_moe_autograd_backward

        with torch.cuda.device(grad_output.device):
            return hier_ep_all2all_moe_autograd_backward(
                ctx, grad_output, needs, saved_tensors=routed_saved,
            )

    ep_group = ctx.ep_group
    assert ep_group is not None
    x_recv, gate_up_weight, down_weight, local_eids_recv, w_recv, send_slots, inv_perm = routed_saved
    m_local = ctx.m_local
    top_k = ctx.top_k
    hidden = ctx.hidden
    n_send = ctx.n_send
    n_recv = ctx.n_recv
    in_splits = ctx.in_splits
    out_splits = ctx.out_splits
    dev = grad_output.device
    block_h = min(1024, max(16, triton.next_power_of_2(hidden)))
    grid_h = triton.cdiv(hidden, block_h)

    with torch.cuda.device(dev):
        dy_local = grad_output.reshape(m_local, hidden)
        if not dy_local.is_contiguous():
            dy_local = dy_local.contiguous()
        dy_send = torch.empty((n_send, hidden), dtype=torch.bfloat16, device=dev)
        if n_send > 0:
            _ep_gather_rows_by_slot_kernel[(n_send, grid_h)](
                dy_local, send_slots, dy_send, n_send,
                H=hidden, K_TOP=top_k, BLOCK_H=block_h, num_warps=4,
            )
        dy_recv = torch.empty((n_recv, hidden), dtype=torch.bfloat16, device=dev)
        dist.all_to_all_single(  # p2p-exempt: NCCL fallback when dist_p2p SymmP2PPool is ineligible or disabled
            dy_recv, dy_send,
            output_split_sizes=out_splits, input_split_sizes=in_splits, group=ep_group,
        )
        del dy_send

        if n_recv > 0:
            w13_dt_n = _weight_grad_dtype(gate_up_weight)
            w2_dt_n = _weight_grad_dtype(down_weight)
            fp8_ep1_n = (
                _get_fp8_moe_backward_ep1()
                if (
                    fp8_backward
                    and (
                        _is_fp8_weight_wrapper(gate_up_weight)
                        or _is_fp8_weight_wrapper(down_weight)
                        or _dg_supports_kgrouped_int32_ue8m0(dev)
                    )
                )
                else None
            )
            if fp8_ep1_n is not None:
                dx_recv, dw13, dw2, droute_recv = fp8_ep1_n(
                    x_recv,
                    gate_up_weight,
                    down_weight,
                    w_recv.view(n_recv, 1),
                    dy_recv,
                    local_eids_recv.view(n_recv, 1),
                    needs=needs,
                    dw13_dtype=w13_dt_n,
                    dw2_dtype=w2_dt_n,
                    use_ue8m0=fp8_use_ue8m0,
                    gate_softcap=gc,
                    up_softcap=uc,
                    swiglu_limit=lim,
                )
            else:
                if _is_fp8_weight_wrapper(gate_up_weight) or _is_fp8_weight_wrapper(down_weight):
                    raise RuntimeError(
                        "NCCL EP FP8 backward with FP8 weight wrappers requires sm100_fp8_swiglu_moe_backward"
                    )
                dx_recv, dw13, dw2, droute_recv = sm100_swiglu_moe_backward(
                    x_recv,
                    gate_up_weight,
                    down_weight,
                    w_recv.view(n_recv, 1),
                    dy_recv,
                    local_eids_recv.view(n_recv, 1),
                    needs=needs,
                    dw13_dtype=w13_dt_n,
                    dw2_dtype=w2_dt_n,
                    **bwd_act_kw,
                )
        else:
            dx_recv = torch.empty((0, hidden), dtype=torch.bfloat16, device=dev) if needs[0] else None
            dw13 = _zero_weight_grad(gate_up_weight) if needs[1] else None
            dw2 = _zero_weight_grad(down_weight) if needs[2] else None
            droute_recv = torch.empty((0, 1), dtype=torch.float32, device=dev) if needs[3] else None
        del dy_recv

        dx_out = None
        droute_out = None
        if needs[0] and needs[3]:
            assert dx_recv is not None and droute_recv is not None
            packed_stride_bf16 = hidden + 8
            packed_stride_32b = packed_stride_bf16 // 2
            bwd_send = torch.empty((n_recv, packed_stride_bf16), dtype=torch.bfloat16, device=dev)
            if n_recv > 0:
                _ep_pack_bwd_kernel[(n_recv, grid_h)](
                    dx_recv, droute_recv.view(-1),
                    bwd_send, bwd_send.view(torch.float32),
                    n_recv, H=hidden,
                    PACKED_STRIDE_BF16=packed_stride_bf16,
                    PACKED_STRIDE_32B=packed_stride_32b,
                    BLOCK_H=block_h, num_warps=4,
                )
            bwd_back = torch.empty((n_send, packed_stride_bf16), dtype=torch.bfloat16, device=dev)
            dist.all_to_all_single(  # p2p-exempt: NCCL fallback when dist_p2p SymmP2PPool is ineligible or disabled
                bwd_back, bwd_send,
                output_split_sizes=in_splits, input_split_sizes=out_splits, group=ep_group,
            )
            del bwd_send
            dx_back = torch.empty((n_send, hidden), dtype=torch.bfloat16, device=dev)
            droute_back = torch.empty((n_send,), dtype=torch.float32, device=dev)
            if n_send > 0:
                _ep_unpack_bwd_kernel[(n_send, grid_h)](
                    bwd_back, bwd_back.view(torch.float32), dx_back, droute_back,
                    n_send, H=hidden,
                    PACKED_STRIDE_BF16=packed_stride_bf16,
                    PACKED_STRIDE_32B=packed_stride_32b,
                    BLOCK_H=block_h, num_warps=4,
                )
            del bwd_back
        elif needs[0]:
            assert dx_recv is not None
            dx_back = torch.empty((n_send, hidden), dtype=torch.bfloat16, device=dev)
            dist.all_to_all_single(  # p2p-exempt: NCCL fallback when dist_p2p SymmP2PPool is ineligible or disabled
                dx_back, dx_recv,
                output_split_sizes=in_splits, input_split_sizes=out_splits, group=ep_group,
            )
            droute_back = None
        elif needs[3]:
            assert droute_recv is not None
            droute_recv_f32 = droute_recv.view(-1).to(torch.float32).contiguous()
            droute_back = torch.empty((n_send,), dtype=torch.float32, device=dev)
            dist.all_to_all_single(  # p2p-exempt: NCCL fallback when dist_p2p SymmP2PPool is ineligible or disabled
                droute_back, droute_recv_f32,
                output_split_sizes=in_splits, input_split_sizes=out_splits, group=ep_group,
            )
            dx_back = None
        else:
            dx_back = None
            droute_back = None

        if needs[0]:
            assert dx_back is not None
            dx_out = _combine_home_dx(dx_back, inv_perm, m_local, top_k, hidden).view(ctx.hidden_shape)
            del dx_back

        if needs[3]:
            assert droute_back is not None
            droute_out = torch.empty(ctx.weights_shape, dtype=ctx.weights_dtype, device=dev)
            num_slots = m_local * top_k
            if num_slots > 0:
                _ep_scatter_droute_kernel[(triton.cdiv(num_slots, 256),)](
                    droute_back,
                    inv_perm,
                    droute_out.view(-1),
                    num_slots,
                    BLOCK=256,
                    max_back_rows=int(droute_back.numel()),
                )
            del droute_back

    return dx_out, dw13, dw2, droute_out


class _EPAllToAllSwiGLUMoEFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        gate_up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        ep_group: dist.ProcessGroup | None,
        use_symm_p2p: bool = True,
        ep_tree_leaves: int = 0,
        shared_leaves: torch.Tensor | None = None,
        shared_leaves_fn: Callable[[], torch.Tensor] | None = None,
        shared_overlap_ctx: tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event] | None = None,
        shared_bwd_vjp_fn: Callable[..., tuple[torch.Tensor | None, ...]] | None = None,
        shared_bwd_overlap_ctx: tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event] | None = None,
        fp8_w8a8: bool = False,
        fp8_use_ue8m0: bool = True,
        combine_fn: Callable[..., torch.Tensor] | None = None,
        shared_mlp_fn: Callable[[], Any] | None = None,
        fp8_backward: bool = False,
        activation: int | str | tuple[int | str, float] = "swiglu",
        gate_softcap: float | None = None,
        up_softcap: float | None = None,
        *shared_bwd_params: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(activation, tuple) and len(activation) == 2:
            act_raw, swiglu_limit = activation
        else:
            act_raw, swiglu_limit = activation, 0.0
        act_id, gc, uc = _resolve_w13_activation(act_raw, gate_softcap, up_softcap)
        lim = _validate_ep_swiglu_limit(
            swiglu_limit,
            fp8_w8a8=bool(fp8_w8a8),
            activation=act_id,
            gate_softcap=gc,
            up_softcap=uc,
            fp8_backward=bool(fp8_backward),
        )
        bwd_act, _, _ = _resolve_bwd_activation(
            act_id,
            gc if gc > 0.0 else None,
            uc if uc > 0.0 else None,
        )
        act_kw: dict[str, Any] = (
            dict(activation=act_id, gate_softcap=gc, up_softcap=uc)
            if act_id != W13_ACTIVATION_SWIGLU
            else {}
        )
        fp8_act_kw: dict[str, Any] = dict(act_kw, swiglu_limit=lim) if lim > 0.0 else act_kw
        _validate_custom_combine_and_shared_args(
            ep_tree_leaves=ep_tree_leaves,
            shared_leaves=shared_leaves,
            shared_leaves_fn=shared_leaves_fn,
            combine_fn=combine_fn,
            shared_mlp_fn=shared_mlp_fn,
        )
        if fp8_w8a8 and (_is_fp8_weight_wrapper(gate_up_weight) or _is_fp8_weight_wrapper(down_weight)):
            m_local, hidden, inter, local_experts, top_k, topk_ids_i32 = _validate_ep_inputs(
                hidden_states, gate_up_weight, down_weight, topk_weights, topk_ids,
                allow_fp8_weights=True,
            )
        else:
            m_local, hidden, inter, local_experts, top_k, topk_ids_i32 = _validate_ep_inputs(
                hidden_states, gate_up_weight, down_weight, topk_weights, topk_ids,
            )
        _validate_ep_fp8_args(fp8_w8a8, fp8_use_ue8m0, hidden, inter)
        rank, ep_size = _resolve_ep_rank_world(ep_group)
        leaves = _validate_ep_tree_args(
            ep_tree_leaves,
            shared_leaves,
            m_local=m_local,
            hidden=hidden,
            top_k=top_k,
            e_total=ep_size * local_experts,
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        ctx.ep_group = ep_group
        ctx.ep_size = ep_size
        ctx.ep_tree_leaves = leaves
        ctx.m_local = m_local
        ctx.top_k = top_k
        ctx.hidden = hidden
        ctx.local_experts = local_experts
        ctx.weights_dtype = topk_weights.dtype
        ctx.weights_shape = topk_weights.shape
        ctx.hidden_shape = hidden_states.shape
        ctx.fp8_w8a8 = bool(fp8_w8a8)
        ctx.fp8_use_ue8m0 = bool(fp8_use_ue8m0)
        ctx.fp8_backward = bool(fp8_backward)
        ctx.shared_bwd_vjp_fn = shared_bwd_vjp_fn
        ctx.shared_bwd_overlap_ctx = shared_bwd_overlap_ctx
        ctx.num_shared_bwd_params = len(shared_bwd_params)
        ctx.activation_id = act_id
        ctx.bwd_act = bwd_act
        ctx.gate_softcap = gc
        ctx.up_softcap = uc
        ctx.swiglu_limit = lim
        shared_tail: tuple[torch.Tensor, ...] = (
            (hidden_states, *shared_bwd_params) if shared_bwd_vjp_fn is not None else ()
        )
        ctx.n_shared_tail = len(shared_tail)

        def _append_shared_saved(sh_saved: tuple[torch.Tensor, ...] | list[torch.Tensor]) -> None:
            nonlocal shared_tail
            if shared_bwd_vjp_fn is not None and sh_saved:
                shared_tail = (*shared_tail, *sh_saved)
                ctx.n_shared_tail = len(shared_tail)

        if ep_size == 1:
            if shared_leaves is None and shared_leaves_fn is not None:
                shared_leaves = shared_leaves_fn()
                _validate_ep_tree_args(
                    leaves, shared_leaves, m_local=m_local, hidden=hidden, top_k=top_k,
                    e_total=local_experts, device=hidden_states.device, dtype=hidden_states.dtype,
                )
            if fp8_w8a8:
                _, fp8_fwd_fn, fp8_routed_fn = _get_fp8_moe_ops()
                w13_fp8, w13_scale = _prepare_single_fp8_weight(
                    gate_up_weight, use_ue8m0=fp8_use_ue8m0,
                )
                w2_fp8, w2_scale = _prepare_single_fp8_weight(
                    down_weight, use_ue8m0=fp8_use_ue8m0,
                )
                if combine_fn is None and top_k in (6, 8, 10):
                    out_buf = fp8_fwd_fn(
                        hidden_states,
                        w13_fp8,
                        w13_scale,
                        w2_fp8,
                        w2_scale,
                        topk_weights,
                        topk_ids_i32,
                        use_ue8m0=fp8_use_ue8m0,
                        ep_tree_leaves=leaves,
                        shared_leaves=shared_leaves,
                        **fp8_act_kw,
                    )
                else:
                    routed = fp8_routed_fn(
                        hidden_states,
                        w13_fp8,
                        w13_scale,
                        w2_fp8,
                        w2_scale,
                        topk_ids_i32,
                        use_ue8m0=fp8_use_ue8m0,
                        mask_invalid=False,
                        **fp8_act_kw,
                    )
                    if combine_fn is not None:
                        out_buf = combine_fn(
                            routed.view(-1, hidden),
                            None,
                            topk_ids_i32,
                            topk_weights,
                            None,
                            num_experts=local_experts,
                        )
                    elif top_k == 6:
                        out_buf = _get_fp8_combine_k6_ep_tree()(
                            routed.view(-1, hidden),
                            None,
                            topk_ids_i32,
                            topk_weights,
                            None,
                            num_experts=local_experts,
                            ep_tree_leaves=leaves,
                            shared_leaves=shared_leaves,
                        )
                    else:
                        out_buf = sm100_swiglu_moe_combine_slots(
                            routed, topk_weights, topk_ids_i32, local_experts,
                            ep_tree_leaves=leaves, shared_leaves=shared_leaves,
                        )
            elif combine_fn is None and top_k in (8, 10):
                out_buf = sm100_swiglu_moe_forward(
                    hidden_states, gate_up_weight, down_weight, topk_weights, topk_ids_i32,
                    ep_tree_leaves=leaves, shared_leaves=shared_leaves,
                    **act_kw,
                )
            else:
                routed = sm100_swiglu_moe_forward_routed(
                    hidden_states, gate_up_weight, down_weight, topk_ids_i32, mask_invalid=False,
                    **act_kw,
                )
                if combine_fn is not None:
                    out_buf = combine_fn(
                        routed.view(-1, hidden),
                        None,
                        topk_ids_i32,
                        topk_weights,
                        None,
                        num_experts=local_experts,
                    )
                elif top_k == 6:
                    out_buf = _get_fp8_combine_k6_ep_tree()(
                        routed.view(-1, hidden),
                        None,
                        topk_ids_i32,
                        topk_weights,
                        None,
                        num_experts=local_experts,
                        ep_tree_leaves=leaves,
                        shared_leaves=shared_leaves,
                    )
                else:
                    out_buf = sm100_swiglu_moe_combine_slots(
                        routed, topk_weights, topk_ids_i32, local_experts,
                        ep_tree_leaves=leaves, shared_leaves=shared_leaves,
                    )
            if shared_mlp_fn is not None:
                sh_out, sh_saved = _unpack_shared_mlp_result(shared_mlp_fn())
                if m_local > 0:
                    out_buf.add_(sh_out)
                _append_shared_saved(sh_saved)
            ctx.p2p_mode = "ep1"
            ctx.save_for_backward(
                hidden_states, gate_up_weight, down_weight, topk_weights, topk_ids_i32, *shared_tail,
            )
            return out_buf

        assert ep_group is not None
        dev = hidden_states.device
        ws = (
            _get_or_init_symm_workspace(ep_group, dev, ep_size, rank, hidden=hidden)
            if use_symm_p2p
            else None
        )
        if ws is not None:
            m_per_rank = ws.shm.exchange(m_local)
            m_total = sum(m_per_rank)
            if m_total == 0:
                if shared_mlp_fn is not None and shared_bwd_vjp_fn is not None:
                    _, sh_saved = _unpack_shared_mlp_result(shared_mlp_fn())
                    _append_shared_saved(sh_saved)
                ctx.p2p_mode = "empty"
                ctx.save_for_backward(gate_up_weight, down_weight, *shared_tail)
                return torch.empty((0, hidden), dtype=torch.bfloat16, device=dev)

            total_slots = m_total * top_k
            max_single = _max_single_shot_slots(hidden)
            is_capturing = torch.cuda.is_current_stream_capturing()

            if total_slots <= max_single and combine_fn is None and not fp8_backward:
                with torch.cuda.device(dev):
                    main_stream = torch.cuda.current_stream(dev)
                    shared_pending = False
                    try:
                        if shared_leaves is None and shared_leaves_fn is not None and m_local > 0:
                            shared_leaves, shared_pending = _launch_deferred_shared_leaves(
                                shared_leaves_fn, shared_overlap_ctx, main_stream,
                            )
                            _validate_ep_tree_args(
                                leaves, shared_leaves, m_local=m_local, hidden=hidden, top_k=top_k,
                                e_total=ep_size * local_experts, device=dev, dtype=hidden_states.dtype,
                            )
                        if is_capturing:
                            ws.ensure_mode(3)
                            disp_slot, comb_slot = 1, 2
                        else:
                            ws.ensure_mode(1)
                            disp_slot = ws.next_single_slot()
                            comb_slot = ws.next_single_slot()
                        n_buf = min(max_single, total_slots)
                        x_recv, local_eids_recv, w_recv, inv_perm = _p2p_single_dispatch_forward(
                            ws,
                            disp_slot,
                            comb_slot,
                            hidden_states,
                            topk_weights,
                            topk_ids_i32,
                            local_experts=local_experts,
                            ep_size=ep_size,
                            need_weights=True,
                            n_buf=n_buf,
                            own_outputs=True,
                        )
                        assert w_recv is not None
                        send_counts_saved = ws.send_counts_i32[disp_slot][:ep_size].clone()
                        send_starts_saved = ws.send_starts_i32[disp_slot][:ep_size].clone()
                        if n_buf > 0:
                            comb_view = (
                                ws.payload_u8[comb_slot][: n_buf * hidden * 2]
                                .view(torch.bfloat16)
                                .view(n_buf, 1, hidden)
                            )
                            if fp8_w8a8:
                                _, _, fp8_routed_fn = _get_fp8_moe_ops()
                                w13_fp8, w13_scale = _prepare_single_fp8_weight(
                                    gate_up_weight, use_ue8m0=fp8_use_ue8m0,
                                )
                                w2_fp8, w2_scale = _prepare_single_fp8_weight(
                                    down_weight, use_ue8m0=fp8_use_ue8m0,
                                )
                                fp8_routed_fn(
                                    x_recv,
                                    w13_fp8,
                                    w13_scale,
                                    w2_fp8,
                                    w2_scale,
                                    local_eids_recv.view(n_buf, 1),
                                    out=comb_view,
                                    use_ue8m0=fp8_use_ue8m0,
                                    mask_invalid=False,
                                    **fp8_act_kw,
                                )
                            else:
                                sm100_swiglu_moe_forward_routed(
                                    x_recv,
                                    gate_up_weight,
                                    down_weight,
                                    local_eids_recv.view(n_buf, 1),
                                    out=comb_view,
                                    mask_invalid=False,
                                    **act_kw,
                                )
                        ws.pool.barrier(channel=1)
                        if shared_pending:
                            _join_deferred_shared_leaves(shared_leaves, shared_overlap_ctx, main_stream)
                            shared_pending = False
                        out_buf = torch.empty((m_local, hidden), dtype=torch.bfloat16, device=dev)
                        _launch_p2p_combine(
                            ws,
                            comb_slot,
                            topk_ids_i32,
                            topk_weights,
                            inv_perm,
                            send_starts_saved,
                            out_buf,
                            m_local=m_local,
                            hidden=hidden,
                            top_k=top_k,
                            local_experts=local_experts,
                            ep_size=ep_size,
                            combine_off=_WS_DISPATCH_OFF,
                            use_weight=True,
                            ep_tree_leaves=leaves,
                            shared_leaves=shared_leaves,
                        )
                        if is_capturing:
                            ws.ring.quiesce_graph_slot(channel=2)
                        if shared_mlp_fn is not None:
                            sh_out, sh_saved = _unpack_shared_mlp_result(shared_mlp_fn())
                            if m_local > 0:
                                out_buf.add_(sh_out)
                            _append_shared_saved(sh_saved)
                    finally:
                        if shared_pending:
                            _join_deferred_shared_leaves(shared_leaves, shared_overlap_ctx, main_stream)
                ctx.p2p_mode = "single"
                ctx.ws = ws
                ctx.n_buf = n_buf
                ctx.save_for_backward(
                    x_recv, gate_up_weight, down_weight, local_eids_recv, w_recv,
                    inv_perm, topk_ids_i32, send_counts_saved, send_starts_saved, *shared_tail,
                )
                return out_buf

            need_any_bwd = any(ctx.needs_input_grad[:4])
            save_uniq_cap = _effective_stream_max_save_uniq_tokens(
                fp8_w8a8=fp8_w8a8,
                fp8_backward=bool(fp8_backward),
                top_k=top_k,
                hidden=hidden,
                ep_size=ep_size,
                device=dev,
                total_memory_bytes=(ws.group_total_memory_bytes or None),
                exact_recv_bounds=False,
            )
            save_x_uniq = need_any_bwd and (m_total <= save_uniq_cap)
            # `save_x_uniq` is a pure deterministic function of the already-exchanged
            # `m_per_rank` (identical `m_total` on every rank) and the rank-synchronized
            # `ws.group_total_memory_bytes`, so every rank agrees without an extra cross-rank
            # host exchange on the steady-state critical path (saves ~130 us/step on NVL72).
            if need_any_bwd and not save_x_uniq:
                record_degradation(
                    "ep",
                    "save_x_uniq_disabled",
                    (
                        f"EP streaming save_x_uniq disabled: m_total={m_total} > cap={save_uniq_cap} "
                        f"(H={hidden}, K={top_k}, EP={ep_size}, fp8_w8a8={fp8_w8a8}, "
                        f"fp8_backward={bool(fp8_backward)}); falls back to backward P2P recompute "
                        f"and serializes backward comm."
                    ),
                    bucket=f"ep{ep_size}_h{hidden}_k{top_k}",
                    severity="warning",
                    m_total=m_total,
                    save_uniq_cap=save_uniq_cap,
                    hidden=hidden,
                    top_k=top_k,
                    ep_size=ep_size,
                )
            ckpt_mode_nr, ckpt_frame = (
                active_checkpoint_frame()
                if (save_x_uniq and fp8_w8a8 and fp8_backward and not is_capturing)
                else (0, None)
            )
            fc1_save_mode = (
                _detect_checkpoint_fc1_mode()
                if (save_x_uniq and fp8_w8a8 and fp8_backward and not is_capturing)
                else 0
            )
            ctx._ep_fc1_side_box = None
            recomp_rem = _inspect_recompute_remaining_saves() if (save_x_uniq and not is_capturing) else None
            sh_saved_list: list[torch.Tensor] | None = (
                [] if (shared_mlp_fn is not None and shared_bwd_vjp_fn is not None) else None
            )
            with torch.cuda.device(dev):
                out_buf, saved_waves = _p2p_stream_forward_waves(
                    ws,
                    hidden_states,
                    gate_up_weight,
                    down_weight,
                    topk_weights,
                    topk_ids_i32,
                    m_per_rank=m_per_rank,
                    ep_tree_leaves=leaves,
                    shared_leaves=shared_leaves,
                    out=None,
                    save_state_for_bwd=save_x_uniq,
                    is_capturing=is_capturing,
                    shared_leaves_fn=shared_leaves_fn,
                    shared_overlap_ctx=shared_overlap_ctx,
                    fp8_w8a8=fp8_w8a8,
                    fp8_use_ue8m0=fp8_use_ue8m0,
                    combine_fn=combine_fn,
                    shared_mlp_fn=shared_mlp_fn,
                    shared_mlp_saved_out=sh_saved_list,
                    activation=act_id,
                    gate_softcap=gc,
                    up_softcap=uc,
                    swiglu_limit=lim,
                    fp8_backward=bool(fp8_backward),
                    fc1_save_mode=fc1_save_mode,
                    recompute_remaining_saves=recomp_rem,
                    n_shared_tail_base=len(shared_tail),
                )
            if sh_saved_list:
                _append_shared_saved(sh_saved_list)
            ctx.p2p_mode = "stream"
            ctx.ws = ws
            ctx.m_per_rank = m_per_rank
            if save_x_uniq:
                assert saved_waves is not None
                # Register Pass-1 or deliver Pass-2 fc1_save via _CheckpointFrame side-channel
                # IMMEDIATELY BEFORE ctx.save_for_backward so Pass-1 weak_holders length matches
                # Pass-2 recomp_counter[gid] identically (safe against early_stop
                # _StopRecomputationError and immune to Pass-1 vs Pass-2 shape-mismatch
                # CheckpointError under live HBM scaling).
                if fc1_save_mode == 1 and ckpt_mode_nr == 1 and ckpt_frame is not None:
                    ctx._ep_fc1_side_box = _ep_ckpt_fc1_register_pass1(
                        ckpt_frame,
                        num_waves=len(saved_waves),
                    )
                elif fc1_save_mode == 2:
                    fc1_side_list: list[torch.Tensor | None] = [
                        w[14] if len(w) >= 16 else None for w in saved_waves
                    ]
                    saved_waves = [
                        (*w[:14], None, *w[15:]) if len(w) >= 16 else w
                        for w in saved_waves
                    ]
                    if ckpt_mode_nr == 2 and ckpt_frame is not None:
                        _ep_ckpt_fc1_deliver_pass2(ckpt_frame, fc1_side_list)
                    else:
                        ctx._ep_fc1_side_box = _EpCkptFc1Box(
                            ordinal=0,
                            num_waves=len(saved_waves),
                            saved_start_idx=None,
                            any_gid=True,
                            by_gid={None: fc1_side_list},
                        )
                wave_schemas, flat_wave_tensors = _pack_saved_waves(saved_waves)
                ctx.wave_schemas = wave_schemas
                ctx.save_for_backward(gate_up_weight, down_weight, *flat_wave_tensors, *shared_tail)
            else:
                ctx.wave_schemas = None
                if need_any_bwd:
                    ctx.save_for_backward(
                        hidden_states, gate_up_weight, down_weight, topk_weights, topk_ids_i32, *shared_tail,
                    )
                elif shared_tail:
                    ctx.save_for_backward(*shared_tail)
            return out_buf

        if use_symm_p2p and combine_fn is None and lim == 0.0 and top_k != 6:
            from .ep_hier_all2all import (
                get_or_init_hier_context,
                hier_ep_all2all_moe_autograd_forward,
            )

            hier_ctx = get_or_init_hier_context(
                ep_group, dev, ep_size, rank, hidden=hidden,
            )
            if hier_ctx is not None:
                with torch.cuda.device(dev):
                    if shared_leaves is None and shared_leaves_fn is not None and m_local > 0:
                        shared_leaves = shared_leaves_fn()
                        _validate_ep_tree_args(
                            leaves, shared_leaves, m_local=m_local, hidden=hidden, top_k=top_k,
                            e_total=ep_size * local_experts, device=dev, dtype=hidden_states.dtype,
                        )
                    sh_out_hier: torch.Tensor | None = None
                    if shared_mlp_fn is not None:
                        sh_out_hier, sh_saved = _unpack_shared_mlp_result(shared_mlp_fn())
                        _append_shared_saved(sh_saved)
                    out_buf = hier_ep_all2all_moe_autograd_forward(
                        ctx,
                        hier_ctx,
                        hidden_states,
                        gate_up_weight,
                        down_weight,
                        topk_weights,
                        topk_ids_i32,
                        local_experts=local_experts,
                        leaves=leaves,
                        shared_leaves=shared_leaves,
                        extra_saved_tensors=shared_tail,
                        fp8_w8a8=fp8_w8a8,
                        fp8_use_ue8m0=fp8_use_ue8m0,
                        activation=act_id,
                        gate_softcap=gc,
                        up_softcap=uc,
                        fp8_backward=bool(fp8_backward),
                    )
                    if sh_out_hier is not None and m_local > 0:
                        out_buf.add_(sh_out_hier)
                    return out_buf

        if use_symm_p2p and ep_size > 1:
            record_degradation(
                "ep",
                "hier_nccl_fallback",
                (
                    f"EP={ep_size} bypassed SymmP2P & 2-level hier_ep_all2all "
                    f"(K={top_k}, swiglu_limit={lim}, has_combine_fn={combine_fn is not None}); "
                    f"falling back to un-deduplicated NCCL all_to_all_single."
                ),
                bucket=f"ep{ep_size}_k{top_k}",
                severity="warning",
                ep_size=ep_size,
                top_k=top_k,
                swiglu_limit=float(lim),
                has_combine_fn=bool(combine_fn is not None),
            )

        ctx.p2p_mode = "nccl"
        with torch.cuda.device(dev):
            (
                x_recv, local_eids_recv, w_recv, send_slots, inv_perm,
                in_splits, out_splits, n_send, n_recv,
            ) = _dispatch_slots(
                hidden_states, topk_weights, topk_ids_i32,
                local_experts=local_experts, ep_size=ep_size, ep_group=ep_group, need_weights=True,
            )
            if n_recv > 0:
                if fp8_w8a8:
                    _, _, fp8_routed_fn = _get_fp8_moe_ops()
                    w13_fp8, w13_scale = _prepare_single_fp8_weight(
                        gate_up_weight, use_ue8m0=fp8_use_ue8m0,
                    )
                    w2_fp8, w2_scale = _prepare_single_fp8_weight(
                        down_weight, use_ue8m0=fp8_use_ue8m0,
                    )
                    y_recv = fp8_routed_fn(
                        x_recv,
                        w13_fp8,
                        w13_scale,
                        w2_fp8,
                        w2_scale,
                        local_eids_recv.view(n_recv, 1),
                        use_ue8m0=fp8_use_ue8m0,
                        mask_invalid=False,
                        **fp8_act_kw,
                    ).view(n_recv, hidden)
                else:
                    y_recv = sm100_swiglu_moe_forward_routed(
                        x_recv, gate_up_weight, down_weight, local_eids_recv.view(n_recv, 1),
                        mask_invalid=False,
                        **act_kw,
                    ).view(n_recv, hidden)
            else:
                y_recv = torch.empty((0, hidden), dtype=torch.bfloat16, device=dev)

            main_stream = torch.cuda.current_stream(dev)
            shared_pending = False
            launch_shared_now = shared_leaves is None and shared_leaves_fn is not None and m_local > 0
            if launch_shared_now and shared_overlap_ctx is not None:
                shared_overlap_ctx[1].record(main_stream)
            y_back = torch.empty((n_send, hidden), dtype=torch.bfloat16, device=dev)
            dist.all_to_all_single(  # p2p-exempt: NCCL fallback when dist_p2p SymmP2PPool is ineligible or disabled
                y_back, y_recv,
                output_split_sizes=in_splits, input_split_sizes=out_splits, group=ep_group,
            )
            del y_recv
            try:
                if launch_shared_now:
                    assert shared_leaves_fn is not None
                    shared_leaves, shared_pending = _launch_deferred_shared_leaves(
                        shared_leaves_fn,
                        shared_overlap_ctx,
                        main_stream,
                        start_ev_recorded=(shared_overlap_ctx is not None),
                    )
                    _validate_ep_tree_args(
                        leaves, shared_leaves, m_local=m_local, hidden=hidden, top_k=top_k,
                        e_total=ep_size * local_experts, device=dev, dtype=hidden_states.dtype,
                    )
                if shared_pending:
                    _join_deferred_shared_leaves(shared_leaves, shared_overlap_ctx, main_stream)
                    shared_pending = False
                if combine_fn is not None:
                    out_buf = combine_fn(
                        y_back,
                        inv_perm,
                        topk_ids_i32,
                        topk_weights,
                        None,
                        num_experts=ep_size * local_experts,
                    )
                elif top_k == 6:
                    out_buf = _get_fp8_combine_k6_ep_tree()(
                        y_back,
                        inv_perm,
                        topk_ids_i32,
                        topk_weights,
                        None,
                        num_experts=ep_size * local_experts,
                        ep_tree_leaves=leaves,
                        shared_leaves=shared_leaves,
                    )
                else:
                    out_buf = sm100_swiglu_moe_combine_slots(
                        y_back, topk_weights, topk_ids_i32, ep_size * local_experts,
                        inverse=inv_perm, ep_tree_leaves=leaves, shared_leaves=shared_leaves,
                    )
                if shared_mlp_fn is not None:
                    sh_out, sh_saved = _unpack_shared_mlp_result(shared_mlp_fn())
                    if m_local > 0:
                        out_buf.add_(sh_out)
                    _append_shared_saved(sh_saved)
            finally:
                if shared_pending:
                    _join_deferred_shared_leaves(shared_leaves, shared_overlap_ctx, main_stream)

        ctx.in_splits = in_splits
        ctx.out_splits = out_splits
        ctx.n_send = n_send
        ctx.n_recv = n_recv
        ctx.save_for_backward(
            x_recv, gate_up_weight, down_weight, local_eids_recv, w_recv, send_slots, inv_perm, *shared_tail,
        )
        return out_buf

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        needs = (
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[1],
            ctx.needs_input_grad[2],
            ctx.needs_input_grad[3],
        )
        need_shared = bool(ctx.needs_input_grad[8])
        shared_bwd_vjp_fn = getattr(ctx, "shared_bwd_vjp_fn", None)
        num_shared_params = int(getattr(ctx, "num_shared_bwd_params", 0))
        n_shared_tail = int(getattr(ctx, "n_shared_tail", 0))
        needs_shared_bwd = (
            (bool(ctx.needs_input_grad[0]), *(bool(v) for v in ctx.needs_input_grad[21 : 21 + num_shared_params]))
            if shared_bwd_vjp_fn is not None
            else ()
        )
        run_shared_bwd = bool(shared_bwd_vjp_fn is not None and any(needs_shared_bwd))

        saved_all = ctx.saved_tensors
        if n_shared_tail > 0:
            routed_saved = saved_all[:-n_shared_tail]
            shared_saved = saved_all[-n_shared_tail:]
            x_shared: torch.Tensor | None = shared_saved[0]
            shared_params: tuple[torch.Tensor, ...] = shared_saved[1:]
        else:
            routed_saved = saved_all
            x_shared = None
            shared_params = ()

        if not any(needs):
            dshared = (
                _broadcast_shared_grad(grad_output, ctx.ep_tree_leaves, ctx.m_local, ctx.hidden)
                if need_shared
                else None
            )
            if run_shared_bwd:
                assert shared_bwd_vjp_fn is not None and x_shared is not None
                shared_grads = shared_bwd_vjp_fn(
                    x_shared, *shared_params, grad_output, needs_shared_bwd,
                )
                shared_param_grads = tuple(shared_grads[1:])
            else:
                shared_param_grads = (None,) * num_shared_params
            return (
                None, None, None, None, None, None, None, None, dshared,
                None, None, None, None, None, None, None, None, None,
                None, None, None,
                *shared_param_grads,
            )

        shared_overlap_ctx = getattr(ctx, "shared_bwd_overlap_ctx", None)
        overlap_shared = (
            run_shared_bwd
            and shared_overlap_ctx is not None
            and grad_output.is_cuda
            and x_shared is not None
            and x_shared.shape[0] > 0
        )

        shared_grads = None
        if overlap_shared:
            assert shared_overlap_ctx is not None and shared_bwd_vjp_fn is not None and x_shared is not None
            sh_stream, start_ev, done_ev = shared_overlap_ctx
            main_stream = torch.cuda.current_stream(grad_output.device)
            defer_sh_after_dy0 = bool(
                getattr(ctx, "p2p_mode", None) == "stream"
                and getattr(ctx, "fp8_backward", False)
                and int(getattr(ctx, "ep_size", 1)) > 1
                and is_sm100(grad_output.device)
            )
            sh_dg_sms = (
                _compute_overlap_dg_sms(
                    int(ctx.ep_size),
                    grad_output.device,
                    _fp8_packed_row_layout(int(ctx.hidden))[1],
                )
                if defer_sh_after_dy0
                else 0
            )
            ws_bwd = getattr(ctx, "ws", None) if defer_sh_after_dy0 else None
            wait_admit_sh = (
                _get_sm100_ep_wait_admit_runner()
                if (ws_bwd is not None and getattr(ws_bwd, "admit_dev", None) is not None)
                else None
            )
            sh_launched = [False]
            done_recorded = [False]

            def _launch_sh_on_stream(admit_target: int | None) -> None:
                nonlocal shared_grads
                sh_launched[0] = True
                start_ev.record(main_stream)
                for t in (grad_output, x_shared, *shared_params):
                    local_t = t.to_local() if hasattr(t, "to_local") else t
                    if _is_fp8_weight_wrapper(local_t):
                        for attr in ("qdata", "scale_packed", "scale_req", "_tile_words"):
                            sub = getattr(local_t, attr, None)
                            if isinstance(sub, torch.Tensor) and sub.is_cuda:
                                sub.record_stream(sh_stream)
                    elif local_t.is_cuda:
                        local_t.record_stream(sh_stream)
                sh_failed = True
                try:
                    with torch.cuda.stream(sh_stream):
                        sh_stream.wait_event(start_ev)
                        if (
                            admit_target is not None
                            and wait_admit_sh is not None
                            and ws_bwd is not None
                            and ws_bwd.admit_dev is not None
                        ):
                            wait_admit_sh(ws_bwd.admit_dev, admit_target)
                        with _scoped_dg_num_sms(sh_dg_sms):
                            shared_grads = shared_bwd_vjp_fn(
                                x_shared, *shared_params, grad_output, needs_shared_bwd,
                            )
                    sh_failed = False
                finally:
                    done_ev.record(sh_stream)
                    done_recorded[0] = True
                    if sh_failed:
                        main_stream.wait_event(done_ev)

            try:
                if not defer_sh_after_dy0:
                    _launch_sh_on_stream(None)
                routed_saved_box: list[tuple[torch.Tensor, ...] | None] = [routed_saved]
                dx_out, dw13, dw2, droute_out = _run_ep_routed_backward(
                    ctx,
                    grad_output,
                    needs,
                    routed_saved_box,
                    on_dy0_enqueued=(_launch_sh_on_stream if defer_sh_after_dy0 else None),
                )
            finally:
                if sh_launched[0]:
                    if not done_recorded[0]:
                        done_ev.record(sh_stream)
                    main_stream.wait_event(done_ev)
                    if shared_grads is not None:
                        for g in shared_grads:
                            if g is not None:
                                local_g = g.to_local() if hasattr(g, "to_local") else g
                                if local_g.is_cuda:
                                    local_g.record_stream(main_stream)
            if not sh_launched[0]:
                shared_grads = shared_bwd_vjp_fn(
                    x_shared, *shared_params, grad_output, needs_shared_bwd,
                )
        else:
            routed_saved_box = [routed_saved]
            dx_out, dw13, dw2, droute_out = _run_ep_routed_backward(
                ctx, grad_output, needs, routed_saved_box,
            )
            if run_shared_bwd:
                assert shared_bwd_vjp_fn is not None and x_shared is not None
                shared_grads = shared_bwd_vjp_fn(
                    x_shared, *shared_params, grad_output, needs_shared_bwd,
                )

        if shared_grads is not None:
            dx_s = shared_grads[0]
            shared_param_grads = tuple(shared_grads[1:])
            if needs[0]:
                if dx_out is not None and dx_s is not None:
                    dx_out = dx_out + dx_s
                elif dx_s is not None:
                    dx_out = dx_s
        else:
            shared_param_grads = (None,) * num_shared_params

        # Broadcast dshared AFTER routed backward frees sorted_dx/dfc1 so dshared (640-1280 MiB)
        # never sits live across peak routed backward HBM!
        dshared = (
            _broadcast_shared_grad(grad_output, ctx.ep_tree_leaves, ctx.m_local, ctx.hidden)
            if need_shared
            else None
        )
        return (
            dx_out, dw13, dw2, droute_out, None, None, None, None, dshared,
            None, None, None, None, None, None, None, None, None,
            None, None, None,
            *shared_param_grads,
        )


def ep_all2all_moe(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    ep_group: dist.ProcessGroup | None = None,
    use_symm_p2p: bool = True,
    ep_tree_leaves: int = 0,
    shared_leaves: torch.Tensor | None = None,
    shared_leaves_fn: Callable[[], torch.Tensor] | None = None,
    shared_overlap_ctx: tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event] | None = None,
    shared_bwd_vjp_fn: Callable[..., tuple[torch.Tensor | None, ...]] | None = None,
    shared_bwd_overlap_ctx: tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event] | None = None,
    shared_bwd_params: tuple[torch.Tensor, ...] = (),
    fp8_w8a8: bool = False,
    fp8_use_ue8m0: bool = True,
    fp8_backward: bool = False,
    combine_fn: Callable[..., torch.Tensor] | None = None,
    shared_mlp_fn: Callable[[], Any] | None = None,
    activation: int | str = "swiglu",
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    """Differentiable topology-invariant All-to-All EP SwiGLU/SiTU MoE (0-ULP forward)."""
    act_arg: int | str | tuple[int | str, float] = (
        (activation, swiglu_limit) if swiglu_limit != 0.0 else activation
    )
    return _EPAllToAllSwiGLUMoEFunction.apply(
        hidden_states,
        gate_up_weight,
        down_weight,
        topk_weights,
        topk_ids,
        ep_group,
        use_symm_p2p,
        ep_tree_leaves,
        shared_leaves,
        shared_leaves_fn,
        shared_overlap_ctx,
        shared_bwd_vjp_fn,
        shared_bwd_overlap_ctx,
        fp8_w8a8,
        fp8_use_ue8m0,
        combine_fn,
        shared_mlp_fn,
        fp8_backward,
        act_arg,
        gate_softcap,
        up_softcap,
        *shared_bwd_params,
    )


__all__ = [
    "ep_all2all_moe",
    "ep_all2all_moe_forward",
]
